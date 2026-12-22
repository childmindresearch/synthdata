"""No process of the pipeline leaves a helper process behind when it ends.

Each case runs in a process that adopts orphans, as the first process of a
container does. It waits for every one of them, so the count is exact.
"""

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from synthdata import helper_processes

REPO = Path(__file__).resolve().parents[2]
TABULARARGN_RUNNER = REPO / "envs" / "tabularargn" / "run_tabularargn.py"

#: Runs the command in argv, then waits for and prints the orphans it left.
COUNT_ORPHANS = """
import ctypes, os, subprocess, sys
PR_SET_CHILD_SUBREAPER = 36
assert ctypes.CDLL(None).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
code = subprocess.run(sys.argv[1:], stdout=sys.stderr).returncode
orphans = 0
while True:
    try:
        os.wait()
    except ChildProcessError:
        break
    orphans += 1
print(code, orphans)
"""

#: Starts both trackers: multiprocessing's (a semaphore) and loky's (a pool).
USE_BOTH_TRACKERS = """
import multiprocessing
from joblib import Parallel, delayed

def use_both_trackers():
    lock = multiprocessing.get_context("spawn").Lock()
    with lock:
        return sum(Parallel(n_jobs=2)(delayed(abs)(i) for i in range(4)))
"""

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="adopting orphans is a Linux feature"
)


def _exit_code_and_orphans(command: list[str], **env: str) -> tuple[int, int, str]:
    done = subprocess.run(
        [sys.executable, "-c", COUNT_ORPHANS, *command],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **env},
    )
    assert done.returncode == 0, done.stderr
    code, orphans = done.stdout.split()
    return int(code), int(orphans), done.stderr


def _script(tmp_path: Path, body: str) -> list[str]:
    path = tmp_path / "case.py"
    path.write_text(USE_BOTH_TRACKERS + textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(path)]


@linux_only
def test_the_count_sees_the_helpers_of_a_plain_python_process(tmp_path):
    """Without the cleanup both trackers are orphaned, so a zero below means something."""
    command = _script(tmp_path, 'if __name__ == "__main__":\n    use_both_trackers()\n')
    code, orphans, _ = _exit_code_and_orphans(command)
    assert (code, orphans) == (0, 2)


@linux_only
def test_a_pipeline_process_leaves_no_helper_behind(tmp_path):
    command = _script(
        tmp_path, 'if __name__ == "__main__":\n    import synthdata\n    use_both_trackers()\n'
    )
    code, orphans, stderr = _exit_code_and_orphans(command, PYTHONPATH=str(REPO))
    assert (code, orphans) == (0, 0), stderr
    assert "Traceback" not in stderr and "leaked" not in stderr


@linux_only
def test_per_model_workers_leave_no_helper_behind(tmp_path):
    command = _script(
        tmp_path,
        """
        if __name__ == "__main__":
            from synthdata.compute import run_per_model
            from synthdata.config import ComputeConfig

            run = run_per_model(
                use_both_trackers,
                {"a": (), "b": ()},
                ComputeConfig(workers=2, cores_per_worker=1),
                n_columns=1,
                label="test",
            )
            assert run.results == {"a": 6, "b": 6}, run.failures
        """,
    )
    code, orphans, stderr = _exit_code_and_orphans(command, PYTHONPATH=str(REPO))
    assert (code, orphans) == (0, 0), stderr
    assert "Traceback" not in stderr and "leaked" not in stderr


@linux_only
def test_a_queue_thread_still_releasing_a_semaphore_starts_no_new_helper(tmp_path):
    """The queue thread of a stopped pool can still be at work when the process ends.

    Here it is held in the middle of releasing a semaphore until the cleanup
    has had its turn, and the process then waits for it. So without the wait in
    the cleanup, its report always comes after the tracker was stopped.
    """
    command = _script(
        tmp_path,
        """
        if __name__ == "__main__":
            import atexit, importlib, threading, time

            # Registered before synthdata's cleanup, so it runs after it.
            atexit.register(lambda: thread.join())
            import synthdata

            # joblib.externals.loky.backend.synchronize as an attribute is multiprocessing's.
            synchronize = importlib.import_module("joblib.externals.loky.backend.synchronize")

            releasing = threading.Event()
            sem_unlink = synchronize.sem_unlink

            def slow_sem_unlink(name):
                sem_unlink(name)
                releasing.set()
                time.sleep(1)

            synchronize.sem_unlink = slow_sem_unlink
            # The lock is dropped, and so released, as soon as it is made.
            thread = threading.Thread(
                target=synchronize.Lock, name="QueueFeederThread", daemon=True
            )
            thread.start()
            assert releasing.wait(60)
        """,
    )
    code, orphans, stderr = _exit_code_and_orphans(command, PYTHONPATH=str(REPO))
    assert (code, orphans) == (0, 0), stderr
    assert "Traceback" not in stderr and "leaked" not in stderr


def _run_tabularargn(tmp_path: Path, runner: Path) -> tuple[int, int, str]:
    """Run the real runner script, with a stand-in for the library it runs."""
    package = tmp_path / "mostlyai"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "engine.py").write_text(
        USE_BOTH_TRACKERS
        + textwrap.dedent(
            """
            import contextlib, pandas

            class TabularARGN(contextlib.nullcontext):
                def __init__(self, **kwargs):
                    super().__init__(self)
                def fit(self, train):
                    use_both_trackers()
                def sample(self, n_samples):
                    return pandas.DataFrame({"x": range(n_samples)})
            """
        ),
        encoding="utf-8",
    )
    import pandas as pd

    pd.DataFrame({"x": [1, 2]}).to_parquet(tmp_path / "train.parquet")
    spec = {"encoding_types": {}, "params": {}, "sample_params": {}, "seed": 0, "device": "cpu"}
    (tmp_path / "spec.json").write_text(json.dumps({**spec, "n_samples": 3}), encoding="utf-8")
    command = [
        sys.executable,
        str(runner),
        *("--train", str(tmp_path / "train.parquet")),
        *("--spec", str(tmp_path / "spec.json")),
        *("--out", str(tmp_path / "out.parquet")),
    ]
    code, orphans, stderr = _exit_code_and_orphans(command, PYTHONPATH=str(tmp_path))
    assert code == 0, stderr
    assert len(pd.read_parquet(tmp_path / "out.parquet")) == 3
    return code, orphans, stderr


@linux_only
def test_the_tabularargn_runner_leaves_no_helper_behind(tmp_path):
    _, orphans, stderr = _run_tabularargn(tmp_path, TABULARARGN_RUNNER)
    assert orphans == 0, stderr


@linux_only
def test_the_tabularargn_runner_still_fits_outside_the_repository(tmp_path):
    """``env_dir`` may point elsewhere, where the runner cannot find the cleanup."""
    runner = tmp_path / "envs" / "tabularargn" / "run_tabularargn.py"
    runner.parent.mkdir(parents=True)
    runner.write_text(TABULARARGN_RUNNER.read_text(encoding="utf-8"), encoding="utf-8")
    _run_tabularargn(tmp_path, runner)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process handling")
def test_a_helper_that_does_not_end_is_not_waited_for_forever():
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    read_end, write_end = os.pipe()
    try:
        started = time.monotonic()
        tracker = SimpleNamespace(_fd=write_end, _pid=helper.pid)
        assert helper_processes._stop_tracker(tracker, timeout=0.1) is False
        assert time.monotonic() - started < 10
    finally:
        os.close(read_end)
        helper.kill()
        helper.wait()


def test_a_helper_inherited_from_the_parent_is_left_alone():
    """A spawned worker knows its parent's tracker by its pipe only, without a process id."""
    read_end, write_end = os.pipe()
    try:
        tracker = SimpleNamespace(_fd=write_end, _pid=None)
        assert helper_processes._stop_tracker(tracker, timeout=0.1) is False
        assert tracker._fd == write_end
        os.fstat(write_end)  # still open
    finally:
        os.close(read_end)
        os.close(write_end)
