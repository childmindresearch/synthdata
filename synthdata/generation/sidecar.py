"""Run a generator that lives in its own environment (``envs/<name>``) as a subprocess.

Some generators pin library versions that clash with this repo's (torch,
psutil, Python itself), so each gets its own uv project under ``envs/`` with a
runner script that imports nothing from the synthdata package (TabularARGN's
loads one standard-library-only file of it, ``helper_processes.py``, by its
path). :func:`run_in_env` writes
the train rows to parquet and a JSON spec, runs
``uv run --project <env> --no-sync python <runner> --train ... --spec ... --out ...``,
streams its output to the log, and reads the synthetic rows back.

The parquet is a copy of real rows, so the pipeline writes it under the data
folder (:func:`scratch_dir_for`, ``<data_dir>/scratch/``), next to the splits
it was read from and under the same access rules, not in the system temp
folder. It is removed when the fit ends, also on an error. A run that is
killed outright (out of memory, a cluster time limit) cannot remove it, so
each fit first removes what dead runs on this machine left behind
(:func:`remove_stale_scratch`).

Parquet needs one type per column, so categorical columns travel as strings:
:func:`encode_categories` writes them, :func:`decode_categories` maps them
back to the train values and casts numeric columns back to their train dtypes.
"""

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from synthdata.utils import get_logger

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Folder under the dataset's data folder for the train copies handed to a runner.
SCRATCH_DIRNAME = "scratch"
_SCRATCH_PREFIX = "synthdata_"
_OWNER_FILENAME = "owner.json"
#: A scratch folder this young with no owner record is a fit that is starting, not a leftover.
_OWNER_GRACE_SECONDS = 60


def scratch_dir_for(data_dir: str | Path) -> Path:
    """``<data_dir>/scratch``: where a runner's copy of the train rows is written."""
    return Path(data_dir) / SCRATCH_DIRNAME


def _process_is_alive(pid: int) -> bool:
    # psutil rather than os.kill(pid, 0), which sends a real signal on Windows.
    import psutil

    return psutil.pid_exists(pid)


def _age_seconds(folder: Path) -> float:
    try:
        return time.time() - folder.stat().st_mtime
    except OSError:
        return 0.0


def remove_stale_scratch(scratch_dir: str | Path) -> list[Path]:
    """Remove the scratch folders of runs that are no longer alive; return them.

    Each scratch folder records the machine and process that made it. One is
    removed only when it was made on this machine by a process that no longer
    exists. A folder from another machine (a shared drive), or with no
    readable owner record, is left alone and reported, since a run may still
    be using it. This assumes that runs sharing a data folder under one host
    name also share its process table, which holds for cluster jobs on a node
    and for Apptainer; two containers given the same host name but separate
    process tables would not see each other's processes.
    """
    root = Path(scratch_dir)
    removed = []
    if not root.is_dir():
        return removed
    for folder in sorted(root.glob(f"{_SCRATCH_PREFIX}*")):
        if not folder.is_dir():
            continue
        try:
            owner = json.loads((folder / _OWNER_FILENAME).read_text(encoding="utf-8"))
            host, pid = owner["host"], int(owner["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            if _age_seconds(folder) < _OWNER_GRACE_SECONDS:
                continue  # another fit has just made it and is about to write its record
            logger.warning(
                "Scratch folder %s holds a copy of train rows and has no owner record; "
                "remove it by hand if no run is using it",
                folder,
            )
            continue
        if host != socket.gethostname():
            logger.warning(
                "Scratch folder %s holds a copy of train rows left by a run on %s; remove "
                "it by hand if that run has ended",
                folder,
                host,
            )
            continue
        if _process_is_alive(pid):
            continue
        shutil.rmtree(folder, ignore_errors=True)
        removed.append(folder)
        logger.warning(
            "Removed %s: a copy of train rows left behind by a run that was killed", folder
        )
    return removed


def resolve_env_dir(env_dir: str | Path) -> Path:
    """``env_dir`` as an absolute path (relative paths are from the repo root)."""
    path = Path(env_dir)
    return path if path.is_absolute() else REPO_ROOT / path


def encode_categories(train_df: pd.DataFrame, categorical: list) -> tuple[pd.DataFrame, dict]:
    """Categorical columns as strings, plus the map from each string back to its train value."""
    out = train_df.copy()
    value_maps = {}
    for col in categorical:
        values = train_df[col].dropna().unique()
        value_maps[col] = {str(v): v for v in values}
        out[col] = train_df[col].map(lambda v: None if pd.isna(v) else str(v)).astype(object)
    return out, value_maps


def decode_categories(
    synthetic: pd.DataFrame, train_df: pd.DataFrame, value_maps: dict, model: str
) -> pd.DataFrame:
    """Undo :func:`encode_categories`: train values for categories, train dtypes for numbers."""
    missing = [c for c in train_df.columns if c not in synthetic]
    if missing:
        raise ValueError(f"{model} output lacks columns {missing[:5]}")
    out = synthetic[list(train_df.columns)].copy()
    for col in train_df.columns:
        if col in value_maps:
            mapping = value_maps[col]
            unknown = set(out[col].dropna().astype(str)) - set(mapping)
            if unknown:
                raise ValueError(
                    f"{model} made categories of {col!r} not in train: {sorted(unknown)[:5]}"
                )
            out[col] = out[col].map(lambda v, m=mapping: np.nan if pd.isna(v) else m[str(v)])
            if not out[col].isna().any():
                out[col] = out[col].astype(train_df[col].dtype)
        else:
            values = pd.to_numeric(out[col], errors="coerce")
            dtype = train_df[col].dtype
            if pd.api.types.is_integer_dtype(dtype) and not values.isna().any():
                values = values.round().astype(dtype)
            out[col] = values
    return out.reset_index(drop=True)


def run_in_env(
    env_dir: str | Path,
    runner: str,
    train_df: pd.DataFrame,
    spec: dict,
    model: str,
    scratch_dir: str | Path | None = None,
    report_name: str | None = None,
) -> pd.DataFrame:
    """Run ``<env_dir>/<runner>`` on ``train_df`` with ``spec`` and return its synthetic rows.

    The train rows are written under ``scratch_dir`` (the pipeline passes
    :func:`scratch_dir_for` of the data folder) in a folder only this user can
    read, removed when the fit ends. With no ``scratch_dir`` the system temp
    folder is used, which suits tests and data that is not sensitive. With
    ``report_name``, the JSON file of that name the runner wrote next to its
    output is returned as ``df.attrs["report"]``.
    """
    env = resolve_env_dir(env_dir)
    script = env / runner
    if not script.exists():
        raise FileNotFoundError(f"{model} runner not found at {script}")
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError(f"{model} runs through uv (uv run --project {env_dir})")

    if scratch_dir is not None:
        scratch_dir = Path(scratch_dir)
        try:
            scratch_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=scratch_dir):
                pass
        except OSError as exc:
            raise RuntimeError(
                f"{model} runs in its own environment and needs to write a copy of the train "
                f"rows to {scratch_dir} (under data.data_dir, so real rows never go to the "
                f"system temp folder), which is not writable: {exc}"
            ) from exc
        remove_stale_scratch(scratch_dir)
    with tempfile.TemporaryDirectory(prefix=f"{_SCRATCH_PREFIX}{model}_", dir=scratch_dir) as tmp:
        tmp = Path(tmp)
        (tmp / _OWNER_FILENAME).write_text(
            json.dumps({"host": socket.gethostname(), "pid": os.getpid()}), encoding="utf-8"
        )
        train_df.to_parquet(tmp / "train.parquet", index=False)
        (tmp / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        cmd = [
            uv,
            "run",
            "--project",
            str(env),
            # Never install mid-run; the environment is set up once beforehand.
            "--no-sync",
            "python",
            str(script),
            "--train",
            str(tmp / "train.parquet"),
            "--spec",
            str(tmp / "spec.json"),
            "--out",
            str(tmp / "synthetic.parquet"),
        ]
        # The parent's virtualenv must not leak into the child's interpreter.
        child_env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        # Progress bars redraw many times a second; one log line per minute is enough.
        child_env.setdefault("TQDM_MININTERVAL", "60")
        logger.info("[%s] running %s", model, " ".join(cmd))
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=child_env,
        )
        tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                logger.info("[%s] %s", model, line)
                tail = (tail + [line])[-20:]
        if proc.wait() != 0:
            raise RuntimeError(
                f"{model} subprocess failed (exit {proc.returncode}); if its packages are "
                f"missing, run `uv sync --project {env_dir}` first:\n" + "\n".join(tail)
            )
        synthetic = pd.read_parquet(tmp / "synthetic.parquet")
        if report_name is not None:
            synthetic.attrs["report"] = json.loads((tmp / report_name).read_text(encoding="utf-8"))
        return synthetic
