"""Log every file or folder a Python process creates outside the run's own folder.

Python imports ``sitecustomize`` by itself at start-up when its folder is on
``PYTHONPATH``, so the integration harness (``conftest.stage_env``) audits each
stage, its worker processes and the separate-environment generators without a
change to any of them. A file that is written and removed again within a run,
which no look at the folders afterwards would find, is still logged.

Standard library only: it also runs in the generators' own environments. It
sees what goes through Python's ``open`` and ``os``, not a file opened inside a
C or C++ library (``tests/integration/README.md`` says how to look for those).

Each line of the log: what the process was doing at that moment
(``confined`` once temporary files go to the data folder, else ``free``), the
event, and the path.
"""

import os
import sys
import threading

_LOG = os.environ.get("SYNTHDATA_WRITE_AUDIT")
_ROOT = os.path.realpath(os.environ.get("SYNTHDATA_WRITE_AUDIT_ROOT", "/nonexistent"))
#: Stands in for the system temp folder. It is in the run's folder, but counts as outside.
_SYSTEM_TEMP = os.path.join(_ROOT, "system_temp")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT
#: Position of the created path in each event's arguments.
_CREATES = {"os.mkdir": 0, "os.rename": 1, "os.link": 1, "os.symlink": 1}


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder + os.sep)


def _record(event: str, args) -> None:
    if event == "open":
        path, mode, flags = args
        writes = bool((flags or 0) & _WRITE_FLAGS)
        kind = "write" if writes else "read"
    elif event in _CREATES:
        path, writes, kind = args[_CREATES[event]], True, event
    else:
        return
    if isinstance(path, int) or path is None:
        return
    path = os.path.realpath(os.fsdecode(path))
    outside = not _inside(path, _ROOT) or _inside(path, _SYSTEM_TEMP)
    confined = "JOBLIB_TEMP_FOLDER" in os.environ
    # Reading a table before the process is confined is as wrong as a stray write.
    table = path.endswith((".csv", ".parquet")) and "schema" not in os.path.basename(path)
    early = not writes and not confined and table and _inside(path, os.path.join(_ROOT, "data"))
    if (writes and outside) or early:
        line = f"{'confined' if confined else 'free'}\t{kind}\t{path}\n".encode()
        fd = os.open(_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)


_busy = threading.local()


def _hook(event: str, args) -> None:
    if (event != "open" and event not in _CREATES) or getattr(_busy, "on", False):
        return
    _busy.on = True  # the lines below open files themselves
    try:
        _record(event, args)
    except Exception:  # noqa: BLE001 - an audit hook that raises would change the audited run
        pass
    finally:
        _busy.on = False


if _LOG:
    sys.addaudithook(_hook)
