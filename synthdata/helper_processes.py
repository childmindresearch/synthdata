"""Stop Python's own helper processes before this process ends.

``multiprocessing`` and joblib's loky each start a "resource tracker", a small
Python process that removes shared memory and semaphores its parent forgot.
Neither waits for it: the tracker ends just after its parent, and by then its
parent can no longer collect its exit status. That falls to the system's first
process (PID 1). In a container whose first process is not an init system
(``docker run`` or ``podman run`` without ``--init``) nobody does, and every
finished pipeline process leaves a defunct ("zombie") entry in the process
table until the container restarts. Zombies use no memory or CPU, but each
holds a process number, and a container's number of processes is limited.

Python 3.11 has no public call to stop a tracker, so this reads two private
attributes that both trackers share. An unexpected layout is left alone: the
helper then ends by itself, as before.

Keep this file to the standard library: ``envs/tabularargn/run_tabularargn.py``
loads it by its path in an environment without this package's dependencies.
"""

import atexit
import contextlib
import os
import sys
import threading
import time

#: Modules that hold a ``_resource_tracker``. loky's is in a copy inside joblib.
_TRACKER_MODULES = (
    "joblib.externals.loky.backend.resource_tracker",
    "loky.backend.resource_tracker",
    "multiprocessing.resource_tracker",
)

#: Seconds to wait for a tracker to end. It ends once the last process that
#: shares its pipe is gone, normally within milliseconds; a worker that is
#: still running must not hold up the end of this process.
STOP_TIMEOUT_SECONDS = 5.0

#: Name multiprocessing gives the background thread of a queue (loky's too).
_QUEUE_THREAD_NAME = "QueueFeederThread"


def _join_queue_threads(timeout: float) -> None:
    """Wait for the background threads of closed queues to end.

    As its last act such a thread may release a semaphore and report that to
    the tracker. If the tracker were already gone, the report would start a new
    one. Python does not wait for these threads itself, as they are daemons.
    """
    deadline = time.monotonic() + timeout
    for thread in threading.enumerate():
        if thread.name == _QUEUE_THREAD_NAME:
            thread.join(max(0.0, deadline - time.monotonic()))


def _stop_tracker(tracker, timeout: float) -> bool:
    """End ``tracker``'s process and collect its exit status; True once collected.

    A tracker this process only inherited from its parent has no ``_pid`` and
    is left to the parent.
    """
    fd, pid = getattr(tracker, "_fd", None), getattr(tracker, "_pid", None)
    if fd is None or pid is None:
        return False
    # A tracker runs until every copy of this pipe is closed.
    os.close(fd)
    tracker._fd = tracker._pid = None
    deadline = time.monotonic() + timeout
    while True:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


def stop_resource_trackers(timeout: float = STOP_TIMEOUT_SECONDS) -> None:
    """Stop the resource trackers this process started. Only for its very end."""
    if os.name != "posix":  # Windows has no zombies
        return
    # multiprocessing's own exit step comes first (it runs once, whoever calls
    # it): it joins children and releases semaphores through the tracker, and
    # would start a new tracker if this one were already gone.
    if (util := sys.modules.get("multiprocessing.util")) is not None:
        with contextlib.suppress(Exception):
            util._exit_function()
    with contextlib.suppress(Exception):
        _join_queue_threads(timeout)
    for name in _TRACKER_MODULES:
        tracker = getattr(sys.modules.get(name), "_resource_tracker", None)
        with contextlib.suppress(Exception):  # never turn a finished run into a failed one
            _stop_tracker(tracker, timeout)


def register() -> None:
    """Stop the trackers when this process ends (also in spawned workers)."""
    atexit.register(stop_resource_trackers)
