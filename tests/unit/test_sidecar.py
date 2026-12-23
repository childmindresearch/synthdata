"""Unit tests for synthdata.generation.sidecar."""

import json
import stat
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthdata.generation import sidecar

pytestmark = pytest.mark.unit


def _train():
    return pd.DataFrame(
        {
            "age": [30.5, 41.0, 52.25, 63.0, 25.0, 38.0],
            "visits": np.array([1, 2, 3, 4, 5, 6], dtype="int64"),
            "smoker": [0, 1, 0, 1, 1, 0],
            "site": ["a", "b", "a", "c", "b", "a"],
            "target": [0, 1, 2, 0, 1, 0],
        }
    )


def test_category_round_trip_restores_values_and_dtypes():
    train = _train()
    engine_df, maps = sidecar.encode_categories(train, ["smoker", "site", "target"])
    assert engine_df["smoker"].tolist() == ["0", "1", "0", "1", "1", "0"]
    # The engine returns categories as strings and numbers as floats.
    returned = engine_df.copy()
    returned["visits"] = returned["visits"].astype(float) + 0.4
    back = sidecar.decode_categories(returned[list(reversed(train.columns))], train, maps, "m")
    assert list(back.columns) == list(train.columns)
    assert back["visits"].tolist() == [1, 2, 3, 4, 5, 6]
    for col in ["smoker", "site", "target", "visits", "age"]:
        assert back[col].dtype == train[col].dtype, col
    pd.testing.assert_frame_equal(back, train)


def test_decode_rejects_unknown_categories():
    train = _train()
    engine_df, maps = sidecar.encode_categories(train, ["site", "target"])
    engine_df.loc[0, "site"] = "_RARE_"
    with pytest.raises(ValueError, match="not in train"):
        sidecar.decode_categories(engine_df, train, maps, "m")


# The fake `uv` is a shebang script, which Windows cannot execute.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang stand-in for uv")
def test_run_in_env_runs_the_env_script(tmp_path, monkeypatch):
    """The subprocess contract: train parquet + spec in, synthetic parquet out."""
    env = tmp_path / "env"
    env.mkdir()
    (env / "run.py").write_text(
        textwrap.dedent(
            """
            import argparse, json
            import pandas as pd
            p = argparse.ArgumentParser()
            for a in ("--train", "--spec", "--out"):
                p.add_argument(a)
            a = p.parse_args()
            spec = json.load(open(a.spec))
            print("fitting")
            df = pd.read_parquet(a.train).head(spec["n_samples"])
            df.to_parquet(a.out, index=False)
            """
        )
    )
    # Stands in for `uv run --project <env> --no-sync python <script> ...`.
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}] + sys.argv[6:])\n"
    )
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sidecar.shutil, "which", lambda name: str(fake_uv))
    out = sidecar.run_in_env(env, "run.py", _train(), {"n_samples": 3}, "m")
    assert len(out) == 3

    (env / "run.py").write_text("import sys\nprint('boom')\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match="exit 3"):
        sidecar.run_in_env(env, "run.py", _train(), {"n_samples": 3}, "m")


def _fake_uv(tmp_path, monkeypatch, body: str):
    """An env whose runner is ``body``, and a stand-in for ``uv run``."""
    env = tmp_path / "env"
    env.mkdir()
    (env / "run.py").write_text(textwrap.dedent(body))
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}] + sys.argv[6:])\n"
    )
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sidecar.shutil, "which", lambda name: str(fake_uv))
    return env


_ECHO_RUNNER = """
    import argparse, json, os, pathlib
    import pandas as pd
    p = argparse.ArgumentParser()
    for a in ("--train", "--spec", "--out"):
        p.add_argument(a)
    a = p.parse_args()
    marker = json.load(open(a.spec)).get("marker")
    if marker:
        pathlib.Path(marker).write_text(os.path.dirname(a.train))
    pd.read_parquet(a.train).to_parquet(a.out, index=False)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang stand-in for uv")
def test_train_copy_goes_to_the_given_scratch_folder_and_is_removed(tmp_path, monkeypatch):
    """The real rows are written under the data folder, not the system temp folder."""
    env = _fake_uv(tmp_path, monkeypatch, _ECHO_RUNNER)
    scratch = sidecar.scratch_dir_for(tmp_path / "data" / "data_v_1")
    assert scratch == tmp_path / "data" / "data_v_1" / "scratch"
    marker = tmp_path / "where.txt"
    out = sidecar.run_in_env(
        env, "run.py", _train(), {"marker": str(marker)}, "m", scratch_dir=scratch
    )
    assert len(out) == len(_train())
    used = Path(marker.read_text())
    assert used.parent == scratch and used.name.startswith("synthdata_m_")
    # Removed after the fit, and after a failed one.
    assert list(scratch.iterdir()) == []
    (env / "run.py").write_text("import sys\nsys.exit(3)\n")
    with pytest.raises(RuntimeError, match="exit 3"):
        sidecar.run_in_env(env, "run.py", _train(), {}, "m", scratch_dir=scratch)
    assert list(scratch.iterdir()) == []


def _leftover(scratch, name, owner):
    folder = scratch / name
    folder.mkdir(parents=True)
    (folder / "train.parquet").write_bytes(b"rows")
    if owner is not None:
        (folder / "owner.json").write_text(json.dumps(owner))
    return folder


def test_stale_scratch_of_a_dead_run_is_removed_and_a_live_one_is_kept(tmp_path, caplog):
    import os
    import socket
    import subprocess

    scratch = tmp_path / "scratch"
    host = socket.gethostname()
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    dead = _leftover(scratch, "synthdata_cdtd_dead", {"host": host, "pid": finished.pid})
    alive = _leftover(scratch, "synthdata_cdtd_live", {"host": host, "pid": os.getpid()})
    elsewhere = _leftover(scratch, "synthdata_cdtd_other", {"host": host + "-x", "pid": 1})
    unknown = _leftover(scratch, "synthdata_cdtd_unknown", None)
    unrelated = _leftover(scratch, "notes", None)
    with caplog.at_level("WARNING"):
        removed = sidecar.remove_stale_scratch(scratch)
    assert removed == [dead] and not dead.exists()
    assert alive.exists() and elsewhere.exists() and unknown.exists() and unrelated.exists()
    assert "left behind by a run that was killed" in caplog.text
    assert "remove it by hand" in caplog.text
    assert sidecar.remove_stale_scratch(tmp_path / "missing") == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang stand-in for uv")
def test_a_new_fit_clears_what_a_killed_run_left(tmp_path, monkeypatch):
    import socket
    import subprocess

    env = _fake_uv(tmp_path, monkeypatch, _ECHO_RUNNER)
    scratch = tmp_path / "scratch"
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    dead = _leftover(
        scratch, "synthdata_m_dead", {"host": socket.gethostname(), "pid": finished.pid}
    )
    sidecar.run_in_env(env, "run.py", _train(), {}, "m", scratch_dir=scratch)
    assert not dead.exists() and list(scratch.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shebang stand-in for uv")
def test_the_runners_own_files_go_next_to_the_train_copy(tmp_path, monkeypatch):
    """TabularARGN's libraries copy the rows to the temp folder and Hugging Face's cache."""
    body = """
        import argparse, json, os, pathlib, tempfile
        import pandas as pd
        p = argparse.ArgumentParser()
        for a in ("--train", "--spec", "--out"):
            p.add_argument(a)
        a = p.parse_args()
        where = [tempfile.gettempdir(), os.environ["HF_DATASETS_CACHE"], os.environ["JOBLIB_TEMP_FOLDER"]]
        pathlib.Path(json.load(open(a.spec))["marker"]).write_text(json.dumps(where))
        pd.read_parquet(a.train).to_parquet(a.out, index=False)
    """
    env = _fake_uv(tmp_path, monkeypatch, body)
    marker, scratch = tmp_path / "where.json", tmp_path / "data" / "scratch"
    sidecar.run_in_env(env, "run.py", _train(), {"marker": str(marker)}, "m", scratch_dir=scratch)
    for folder in map(Path, json.loads(marker.read_text())):
        assert folder.is_relative_to(scratch), folder
        assert not folder.exists()
