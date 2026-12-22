"""Temporary files stay under the data folder, whoever writes them and however a run ends."""

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from synthdata import scratch

pytestmark = pytest.mark.unit


@pytest.fixture
def system_temp(tmp_path, monkeypatch):
    """A stand-in for the system temp folder, with no scratch folder set yet."""
    folder = tmp_path / "system_temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    for name in (*scratch.temp_env(""), scratch.SYSTEM_TEMP_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(scratch, "_own", [])
    return folder


def _python(code: str, system_temp: Path, *args, **kwargs):
    env = {k: v for k, v in os.environ.items() if k not in scratch.temp_env("")}
    env |= {"TMPDIR": str(system_temp), "LOKY_MAX_CPU_COUNT": "2"}
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(code), *map(str, args)],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        **kwargs,
    )


def test_temp_files_go_under_the_data_folder_and_are_private(tmp_path, system_temp):
    folder = scratch.confine_temp_files(tmp_path / "data")
    assert folder.parent == (tmp_path / "data" / "scratch").resolve()
    assert folder.stat().st_mode & 0o077 == 0 or os.name == "nt"
    with tempfile.NamedTemporaryFile() as handle:
        assert Path(handle.name).parent == folder
    # The same data keeps the folder, other data gets its own.
    assert scratch.confine_temp_files(tmp_path / "data") == folder
    other = scratch.confine_temp_files(tmp_path / "other")
    assert other.parent.parent == (tmp_path / "other").resolve()
    scratch.remove_own_scratch()
    assert not folder.exists() and not other.exists()
    assert list(system_temp.iterdir()) == []


def test_an_unwritable_data_folder_stops_the_run(tmp_path, system_temp):
    (tmp_path / "data").write_text("a file where the folder should be")
    with pytest.raises(RuntimeError, match=r"data\.data_dir"):
        scratch.confine_temp_files(tmp_path / "data")
    assert tempfile.gettempdir() == str(system_temp)


def test_load_dataset_confines_before_it_reads_a_row(make_config, system_temp, monkeypatch):
    from synthdata import data

    seen = []

    def read(cfg):
        seen.append(Path(tempfile.gettempdir()))
        raise RuntimeError("stop here")

    monkeypatch.setattr(data, "_load_local_file", read)
    cfg = make_config()
    cfg.data.data_dir = str(system_temp.parent / "data")
    with pytest.raises(RuntimeError, match="stop here"):
        data.load_dataset(cfg)
    assert seen[0].is_relative_to(system_temp.parent / "data")
    scratch.remove_own_scratch()


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="needs /dev/shm")
def test_joblib_keeps_large_arrays_out_of_shared_memory(tmp_path, system_temp):
    """joblib passes an array over 1 MB to its workers as a file, by default in /dev/shm."""
    code = """
        import sys
        import numpy as np
        from joblib import Parallel, delayed
        from synthdata.scratch import confine_temp_files

        def where(array):
            return str(array.filename)

        confine_temp_files(sys.argv[1])
        print(Parallel(2)(delayed(where)(np.ones((400, 1000))) for _ in range(2))[0])
    """
    process = _python(code, system_temp, tmp_path / "data")
    out, _ = process.communicate(timeout=120)
    assert process.returncode == 0
    assert Path(out.strip()).is_relative_to((tmp_path / "data" / "scratch").resolve())
    assert list((tmp_path / "data" / "scratch").iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_the_next_run_removes_what_a_killed_run_left(tmp_path, system_temp):
    code = """
        import sys, tempfile, time
        from synthdata.scratch import confine_temp_files

        confine_temp_files(sys.argv[1])
        fd, name = tempfile.mkstemp()
        print(name, flush=True)
        time.sleep(120)
    """
    process = _python(code, system_temp, tmp_path / "data")
    assert process.stdout is not None
    left = Path(process.stdout.readline().strip())
    scratch.confine_temp_files(tmp_path / "data")
    assert left.exists()  # its run is still going
    process.send_signal(signal.SIGKILL)
    process.communicate()
    assert left.exists() and left.is_relative_to((tmp_path / "data").resolve())
    assert scratch.remove_stale_scratch((tmp_path / "data" / "scratch").resolve()) == [left.parent]
    assert not left.exists()
    scratch.remove_own_scratch()
    assert list(system_temp.iterdir()) == []


def test_a_reused_process_number_does_not_keep_a_leftover(tmp_path):
    folder = tmp_path / "synthdata_tmp_x"
    folder.mkdir()
    owner = {"host": socket.gethostname(), "pid": os.getpid(), "started": "an earlier boot:1"}
    (folder / scratch.OWNER_FILENAME).write_text(json.dumps(owner))
    assert scratch.remove_stale_scratch(tmp_path) == [folder]


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")
def test_a_corrected_clock_does_not_make_a_running_process_look_dead(tmp_path, monkeypatch):
    folder = tmp_path / "synthdata_tmp_x"
    folder.mkdir()
    scratch.write_owner(folder)
    monkeypatch.setattr(scratch.psutil.Process, "create_time", lambda self: 0.0)
    assert scratch.remove_stale_scratch(tmp_path) == [] and folder.exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows has no defunct processes")
def test_a_defunct_owner_counts_as_ended(tmp_path):
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)  # ended, not collected
    folder = tmp_path / "synthdata_tmp_x"
    folder.mkdir()
    owner = {"host": socket.gethostname(), "pid": process.pid}
    (folder / scratch.OWNER_FILENAME).write_text(json.dumps(owner))
    assert scratch.remove_stale_scratch(tmp_path) == [folder]
    process.wait()


def test_what_cannot_be_removed_yet_is_tried_again(tmp_path, monkeypatch, caplog):
    folder = tmp_path / "synthdata_tmp_x"
    (folder / "busy").mkdir(parents=True)
    owner = {"host": socket.gethostname(), "pid": os.getpid(), "started": "an earlier boot:1"}
    (folder / scratch.OWNER_FILENAME).write_text(json.dumps(owner))
    with monkeypatch.context() as patch:
        patch.setattr(scratch.shutil, "rmtree", lambda *args, **kwargs: None)
        assert scratch.remove_stale_scratch(tmp_path) == []
    assert "could not be removed" in caplog.text
    assert scratch.remove_stale_scratch(tmp_path) == [folder]


def _partitions(monkeypatch, *mounts):
    found = [SimpleNamespace(mountpoint=str(m), fstype=kind) for m, kind in mounts]
    monkeypatch.setattr(scratch.psutil, "disk_partitions", lambda all: found)


def test_lock_files_leave_a_network_drive_only(tmp_path, system_temp, monkeypatch):
    folder = scratch.confine_temp_files(tmp_path / "data")
    root = Path(folder.anchor)
    _partitions(monkeypatch, (root, "ext4"))
    assert scratch.folder_for_locks() == str(folder)
    _partitions(monkeypatch, (root, "ext4"), (tmp_path.resolve() / "data", "nfs4"))
    assert scratch.folder_for_locks() == str(system_temp)
    scratch.remove_own_scratch()
