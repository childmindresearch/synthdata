"""Shared low-level helpers: seeding, device selection, logging, simple CSV/JSON caching."""

import contextlib
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthdata import layout

_LOGGERS: dict = {}


def get_logger(name: str = "synthdata") -> logging.Logger:
    """Return a module-level logger with a simple stream handler (idempotent)."""
    if name in _LOGGERS:
        return _LOGGERS[name]
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(name)s %(levelname)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    _LOGGERS[name] = logger
    return logger


def set_global_seed(seed: int) -> None:
    """Seed python/numpy/torch (if available) RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


#: Separates a model name from its replicate index in synthetic dataset names.
REPLICATE_SEPARATOR = "__rep"


def replicate_name(name: str, replicate: int) -> str:
    """Dataset name for replicate ``replicate`` (counted from 0) of ``name``: ``ctgan__rep1``, ``ctgan__rep2``, ..."""
    return f"{name}{REPLICATE_SEPARATOR}{replicate + 1}"


def split_replicate_name(name: str) -> tuple[str, int]:
    """Inverse of :func:`replicate_name`: ``"ctgan__rep2"`` -> ``("ctgan", 1)``.

    A name without the suffix (a dataset from before every replicate carried
    one) counts as the first replicate.
    """
    base, sep, index = str(name).rpartition(REPLICATE_SEPARATOR)
    if sep and base and index.isdigit() and int(index) >= 1:
        return base, int(index) - 1
    return str(name), 0


def model_sort_key(name: str) -> tuple:
    """Order of models in every figure and table: generators by name, each tuned
    model right after its untuned one, baselines last; replicates in turn.

    ``sorted(models, key=model_sort_key)`` gives the same order whatever
    order the models were scored or ranked in, so a model sits in the same
    place in every plot.
    """
    base, replicate = split_replicate_name(str(name))
    tuned = base.endswith("_hpo")
    family = base.removesuffix("_hpo")
    return (family.startswith("baseline_"), family, tuned, replicate)


def _category_label(value) -> str:
    if pd.isna(value):
        return "nan"
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value)


def category_labels(series: pd.Series) -> pd.Series:
    """Category codes as text, with ``1.0`` and ``1`` the same label.

    A categorical column can hold integer codes on one side of a comparison
    and the same codes as floats on the other (a generator, or a CSV column
    with one empty cell, turns ``1`` into ``1.0``). Compared as plain text
    those are different categories. Whole-valued floats are written without
    the decimal part, missing values as ``"nan"``; everything else is
    ``str(value)``. Integer, boolean and float columns take a vectorised path.
    """
    kind = series.dtype.kind if isinstance(series.dtype, np.dtype) else "O"
    if kind in "iub":
        return series.astype(str)
    if kind == "f":
        values = series.to_numpy(dtype=float)
        whole = np.isfinite(values) & (values == np.floor(values))
        fits = whole & (np.abs(values) < 2.0**53)  # exact as int64
        labels = series.astype(str).to_numpy(dtype=object)
        labels[np.isnan(values)] = "nan"  # explicit: pandas 3 keeps a missing value missing
        labels[fits] = values[fits].astype(np.int64).astype(str)
        for i in np.flatnonzero(whole & ~fits):
            labels[i] = _category_label(values[i])
        return pd.Series(labels, index=series.index, name=series.name)
    return series.map(_category_label)


def resolve_device(device: str = "auto") -> str:
    """Resolve "auto" to the best available torch device string ("cuda"/"mps"/"cpu").

    Note: several synthcity metrics require float64 support, which is not available
    on MPS, so callers that need those metrics should force "cpu" explicitly even if
    "mps" is available (see notebooks' HPO cells).
    """
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def git_commit() -> str | None:
    """Best-effort short git commit hash of the current working tree (None if unavailable)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


#: Packages whose versions decide metric values; recorded with every run.
_PROVENANCE_PACKAGES = (
    "synthcity",
    "syntheval",
    "torch",
    "xgboost",
    "scikit-learn",
    "tabpfn",
    "anonymeter",
    "numpy",
    "pandas",
)


def _git_output(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


#: Environment variables that change results or their reproducibility.
_PROVENANCE_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _torch_build() -> dict | None:
    """torch's version and the CUDA/cuDNN it was built with.

    Read without creating a CUDA context (no ``torch.cuda`` call that
    initializes the device), so worker processes forked later are unaffected.
    """
    try:
        import torch
    except ImportError:
        return None
    try:
        cudnn = torch.backends.cudnn.version()
    except (RuntimeError, AttributeError, OSError):
        cudnn = None
    return {"version": torch.__version__, "cuda": torch.version.cuda, "cudnn": cudnn}


def _gpus() -> list | None:
    """``nvidia-smi``'s GPU name, driver and memory per device (None without it)."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip().splitlines() if result.returncode == 0 else None


def provenance() -> dict:
    """Best-effort record of the code, packages and machine a run used.

    The root commit alone does not pin a run: the submodule checkouts or the
    working tree can differ from it, and goldens differ by platform and CUDA
    build. ``git_diff_sha256`` fingerprints uncommitted changes to tracked
    files, so two dirty runs can be told apart. ``lockfile_sha256`` pins the
    resolved dependency set (``uv.lock``, and ``envs/*/uv.lock`` for the
    generators in their own environments); ``all_packages`` lists what was
    actually installed, which can differ from the lock. Every field is
    ``None`` when it cannot be read (no git, not a checkout, package or tool
    missing); this never raises.
    """
    from importlib.metadata import PackageNotFoundError, distributions, version

    status = _git_output("status", "--porcelain", "--untracked-files=no")
    submodules = _git_output("submodule", "status")
    diff = _git_output("diff", "HEAD", "--submodule=diff") if status else None
    root = _git_output("rev-parse", "--show-toplevel")
    versions = {}
    for package in _PROVENANCE_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    installed = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        if name:
            installed[name.lower()] = dist.version
    return {
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "git_diff_sha256": None if diff is None else hashlib.sha256(diff.encode()).hexdigest(),
        # One line per submodule: "<sha> <path> (<describe>)"; a leading "+"
        # means the checkout differs from the commit the root repo pins.
        "submodules": None if submodules is None else submodules.splitlines(),
        "lockfile_sha256": None if root is None else _sha256(Path(root) / "uv.lock"),
        # TabularARGN, CDTD and Desbordante run in their own environments
        # (``envs/<name>``, see ``generation.sidecar``), pinned by their own locks.
        "env_lockfiles_sha256": None
        if root is None
        else {p.parent.name: _sha256(p) for p in sorted(Path(root).glob("envs/*/uv.lock"))},
        "packages": versions,
        "all_packages": dict(sorted(installed.items())),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": _torch_build(),
        "gpus": _gpus(),
        "env": {name: os.environ.get(name) for name in _PROVENANCE_ENV},
    }


def cached_csv(
    path: str | Path,
    build_fn: Callable[[], pd.DataFrame],
    use_cache: bool = True,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load a DataFrame from ``path`` if it exists (and use_cache), else build+save it."""
    p = Path(path)
    if use_cache and p.exists():
        return pd.read_csv(p, **read_csv_kwargs)
    df = build_fn()
    ensure_dir(p.parent)
    df.to_csv(p, index=False)
    return df


def cached_json(
    path: str | Path,
    build_fn: Callable[[], dict],
    use_cache: bool = True,
) -> dict:
    """Load a dict from a JSON file if it exists (and use_cache), else build+save it."""
    p = Path(path)
    if use_cache and p.exists():
        with open(p) as f:
            return json.load(f)
    data = build_fn()
    ensure_dir(p.parent)
    with open(p, "w") as f:
        json.dump(data, f, indent=2)
    return data


#: End of :func:`shareable_error`'s text, by which a stored one is recognised.
SEE_THE_LOG = "see the log for its message"
#: What stands in a report or card for a message an earlier version stored.
ERROR_LEFT_OUT = "the error's message is left out because it can quote a real value"


def shareable_error(exc: BaseException) -> str:
    """What a shareable (``aggregate``) output says about an error: its type, not its text.

    The text can quote a real value. Log it where the error is caught.
    """
    return f"{type(exc).__name__}; {SEE_THE_LOG}"


def load_json(path: str | Path, default: dict | None = None) -> dict:
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    with open(p) as f:
        return json.load(f)


def save_json(path: str | Path, data: dict) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w") as f:
        json.dump(data, f, indent=2)


#: Characters some libraries reject in column names, each with a readable
#: stand-in: LightGBM refuses ``[ ] { } " : ,`` (SynthEval's MIA fits it) and
#: XGBoost refuses ``[ ] <``.
_UNSAFE_NAME_CHARACTERS = {
    "[": "(",
    "]": ")",
    "{": "(",
    "}": ")",
    '"': "'",
    ":": " -",
    ",": ";",
    "<": "lt",
}


def library_safe_names(columns) -> dict:
    """``{name: safe name}`` for the columns whose names a library would reject.

    Each unsafe character becomes a readable stand-in (``"BP [mmHg]"`` ->
    ``"BP (mmHg)"``), so the renamed column is still recognisable. A safe name
    that would collide with another column, or with another renamed one, gets
    a ``__2``, ``__3``... suffix, so the mapping is always one to one and can be
    inverted. Columns that need no change are left out.
    """
    names = [str(c) for c in columns]
    taken = set(names)
    mapping = {}
    for name in names:
        safe = name
        for char, stand_in in _UNSAFE_NAME_CHARACTERS.items():
            safe = safe.replace(char, stand_in)
        if safe == name:
            continue
        candidate, k = safe, 2
        while candidate in taken:
            candidate, k = f"{safe}__{k}", k + 1
        taken.add(candidate)
        mapping[name] = candidate
    return mapping


#: Folder (inside an output folder) that keeps what a later run replaced or no longer produces.
SUPERSEDED_DIRNAME = "superseded"
#: Carries one archive time to every process of a stage (its model workers inherit it).
_ARCHIVE_STAMP_ENV = "SYNTHDATA_ARCHIVE_STAMP"
#: Files this process wrote through :func:`versioned_write`: writing one again in the
#: same run (the report, once before and once after the plots) replaces this run's own
#: draft, not an earlier run's output.
_WRITTEN_BY_THIS_RUN: set[str] = set()
#: True while a command wrapped in :func:`one_archive_run` is running in this process.
_IN_COMMAND = False


def archive_stamp() -> str:
    """The UTC time that names this stage run's ``superseded/<UTC time>/`` folders.

    Fixed at first use and passed on through the environment, so everything a
    stage and its worker processes archive lands in one folder per output folder.
    """
    from datetime import UTC, datetime

    stamp = os.environ.get(_ARCHIVE_STAMP_ENV)
    if not stamp:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        os.environ[_ARCHIVE_STAMP_ENV] = stamp
    return stamp


def start_archive_run() -> str:
    """Begin a stage run: a new archive time, and no file counts as written by it yet.

    Called by each stage's entry function, so two stages run from one process
    (a notebook, a test) archive into separate folders. Inside a command
    wrapped in :func:`one_archive_run` it changes nothing: the command is the
    run, and everything it archives in one output folder lands in one folder.
    """
    if _IN_COMMAND:
        return archive_stamp()
    os.environ.pop(_ARCHIVE_STAMP_ENV, None)
    _WRITTEN_BY_THIS_RUN.clear()
    return archive_stamp()


def one_archive_run(command):
    """Decorator for a command's ``main``: the whole command is one archive run.

    A command loads the data and then calls a stage function that starts its
    own run (:func:`start_archive_run`); without this, what the two archive in
    the same output folder would be split over two ``superseded/<UTC time>/``
    folders. The command gets its own archive time, whatever its caller's.
    """
    import functools

    @functools.wraps(command)
    def wrapper(*args, **kwargs):
        global _IN_COMMAND
        outer = _IN_COMMAND
        _IN_COMMAND = False
        start_archive_run()
        _IN_COMMAND = True
        try:
            return command(*args, **kwargs)
        finally:
            _IN_COMMAND = outer

    return wrapper


def superseded_folders(root: str | Path) -> list[Path]:
    """The folders this stage run archived into under ``root`` (empty when it archived nothing)."""
    return sorted((layout.archive_root(root) / SUPERSEDED_DIRNAME).glob(f"{archive_stamp()}*"))


def _same_bytes(first: Path, second: Path) -> bool:
    # Not filecmp.cmp: it remembers results by path, size and modification
    # time, and the draft of a file has the same path on every write.
    if first.stat().st_size != second.stat().st_size:
        return False
    with open(first, "rb") as a, open(second, "rb") as b:
        while True:
            chunk = a.read(1 << 20)
            if chunk != b.read(1 << 20):
                return False
            if not chunk:
                return True


def archive_superseded(paths, root, reason: str, *, copy: bool = False) -> "Path | None":
    """Move ``paths`` (files or folders under ``root``) to ``root/superseded/<UTC time>/``.

    ``root`` is an output folder; for a stage folder of an experiment the
    archive is the experiment's (:func:`synthdata.layout.archive_root`), so
    the paths below are relative to the experiment folder.

    Outputs are evidence: what a rerun replaces or no longer produces is kept
    for audit, not deleted or overwritten, but moved out of the place where it
    would be read as a result of the current run. Each path keeps its place
    relative to ``root``; ``reason`` goes to the log and to the ``README.txt``
    of the archive folder, which lists every batch. All batches of one stage
    run share one folder (:func:`archive_stamp`).

    ``copy=True`` leaves the original in place: for a file the run goes on to
    update (a record, a cache it can still reuse), so the archive holds it as
    it was. A copy is skipped when the folder already holds that path, so it
    keeps the state from before the run's first change. Nothing in an archive
    is ever overwritten: a move whose place is taken goes to a sibling folder
    ``<UTC time>-2`` (and so on). Returns the archive folder, or None when no
    listed path exists.
    """
    import shutil
    from datetime import UTC, datetime

    from filelock import FileLock

    # One archive per experiment (and one for the data-level outputs): a
    # stage folder's files are kept under the folder they share.
    root = layout.archive_root(root)
    archive_root = root / SUPERSEDED_DIRNAME
    present = []
    for path in dict.fromkeys(Path(p) for p in paths):
        if path.exists() and archive_root not in (path, *path.parents):
            present.append(path)
    if not present:
        return None
    stamp = archive_stamp()
    folder = archive_root / stamp
    archive_root.mkdir(parents=True, exist_ok=True)
    done: dict[Path, list[str]] = {}
    # Model processes of one stage archive into the same folder.
    with FileLock(str(archive_root / ".lock")):
        for path in present:
            relative = path.relative_to(root)
            target_folder, number = folder, 1
            if copy:
                if (folder / relative).exists():
                    continue
            else:
                while (target_folder / relative).exists():
                    number += 1
                    target_folder = archive_root / f"{stamp}-{number}"
            target = target_folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # Written before the file moves, so nothing is left unexplained by a failure.
            readme = target_folder / "README.txt"
            if not readme.exists():
                readme.write_text(
                    "Outputs of an earlier run of this folder, kept as evidence. A later run "
                    "replaced them or no longer produces them, so they were taken out of the "
                    "place where they would be read as its results. Each keeps its path "
                    f"relative to {root.resolve()}. They describe the run that wrote them: links "
                    "in an archived report are relative to the folder it was written in, and "
                    "the files they point to may have been archived or replaced as well.\n"
                )
            with open(readme, "a") as f:
                f.write(
                    f"\n[{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}] "
                    f"{'copied' if copy else 'moved'} {relative.as_posix()}: {reason}\n"
                )
            if not copy:
                os.replace(path, target)
            elif path.is_dir():
                shutil.copytree(path, target)
            else:
                shutil.copy2(path, target)
            done.setdefault(target_folder, []).append(relative.as_posix())
    for target_folder, names in done.items():
        get_logger(__name__).info(
            "[archive] %s %s to %s: %s",
            "copied" if copy else "moved",
            ", ".join(names),
            target_folder,
            reason,
        )
    return folder if folder in done else next(iter(done), None)


@contextlib.contextmanager
def versioned_write(path, root=None, reason: str = "a later run wrote it with other content"):
    """Write ``path`` without losing what an earlier run left there.

    Yields a temporary path next to ``path`` for the caller to write. On a
    clean exit: when ``path`` already holds the same bytes, it is left as it
    is (nothing to archive, and the file keeps its time); when it holds other
    bytes from an earlier run, that file is moved to
    ``root/superseded/<UTC time>/`` (:func:`archive_superseded`; ``root``
    defaults to the file's folder) before the new one takes its place. The new
    file appears whole or not at all. A file this process already wrote is
    replaced without archiving (see :data:`_WRITTEN_BY_THIS_RUN`).
    """
    path = Path(path)
    ensure_dir(path.parent)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    key = str(path.resolve())
    try:
        yield temporary
        if not temporary.exists():
            return
        if path.exists() and key not in _WRITTEN_BY_THIS_RUN:
            if _same_bytes(path, temporary):
                # Still the earlier run's file: a later write of this run that
                # differs must archive it, so it does not count as written.
                return
            archive_superseded([path], path.parent if root is None else root, reason)
        os.replace(temporary, path)
        _WRITTEN_BY_THIS_RUN.add(key)
    finally:
        # Only ever this call's own unfinished temporary file.
        temporary.unlink(missing_ok=True)
