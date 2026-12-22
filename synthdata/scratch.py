"""Keep every temporary file next to the data, never in the system temp folder.

Libraries write temporary files on their own, and some of them hold real rows:
TabularARGN keeps its whole workspace (the train rows, split and encoded) in
one and a second copy in Hugging Face's cache under the home folder, joblib hands large arrays to its worker processes through files (under
``/dev/shm`` when that exists, else the system temp folder), and
:mod:`synthdata.compute` passes each worker's results back in one. On a
shared machine those places are outside the data folder's access rules, a run
that is killed leaves its files there for good, and the Hugging Face copy
stayed even after a run that finished.

So :func:`confine_temp_files`, called by ``data.load_dataset`` before it reads
the first row, makes one folder for this process under
``<data_dir>/scratch/`` and points Python, joblib, Hugging Face's dataset cache and
every process started from here at it. The folder is readable by this user only and removed when
the process ends. A process that is killed cannot remove it, so the next one
that works on the same data does (:func:`remove_stale_scratch`).

Two things stay outside, and neither holds data: named semaphores
(``/dev/shm/sem.*``, which the C library always puts there) and, only when the
data folder is on a network drive, the GPU slot table (:mod:`synthdata.gpu_slots`).
"""

import contextlib
import json
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path

import psutil

from synthdata.utils import get_logger

logger = get_logger(__name__)

#: Folder under the dataset's data folder for temporary files that may hold real rows.
SCRATCH_DIRNAME = "scratch"
SCRATCH_PREFIX = "synthdata_"
OWNER_FILENAME = "owner.json"
#: A scratch folder this young with no owner record is just being made, not a leftover.
_OWNER_GRACE_SECONDS = 60

#: What Python (and most C and C++ libraries) and joblib read to place temporary
#: files. joblib's own variable is needed: without it, it prefers ``/dev/shm``.
TEMP_ENV_VARS = ("TMPDIR", "TEMP", "TMP", "JOBLIB_TEMP_FOLDER")
#: Hugging Face ``datasets`` copies every table it loads here (by default under
#: the home folder) and never removes it. Downloaded model weights are elsewhere
#: (``HF_HOME``) and stay shared.
HF_DATASETS_ENV_VAR = "HF_DATASETS_CACHE"
#: The system temp folder as it was before :func:`confine_temp_files`.
SYSTEM_TEMP_ENV_VAR = "SYNTHDATA_SYSTEM_TEMP"

#: File systems on a local disk or in memory, where file locks are reliable.
_LOCAL_FILE_SYSTEMS = frozenset(
    [
        "apfs",
        "btrfs",
        "ext2",
        "ext3",
        "ext4",
        "f2fs",
        "hfs",
        "ntfs",
        "overlay",
        "tmpfs",
        "xfs",
        "zfs",
    ]
)

#: The folders this process made, and the process that made them (a forked
#: child inherits these values and must not remove its parent's folders).
_own: list[tuple[Path, int]] = []


def scratch_dir_for(data_dir: str | Path) -> Path:
    """``<data_dir>/scratch``: where temporary files that may hold real rows go."""
    return Path(data_dir) / SCRATCH_DIRNAME


def temp_env(folder: str | Path) -> dict[str, str]:
    """The environment variables that send a process's temporary files to ``folder``."""
    return {
        **dict.fromkeys(TEMP_ENV_VARS, str(folder)),
        HF_DATASETS_ENV_VAR: str(Path(folder) / "hf_datasets"),
    }


def on_local_disk(folder: str | Path) -> bool:
    """Whether ``folder`` is on a local disk; False for a network drive or when unknown."""
    folder = Path(folder).resolve()
    best, kind = -1, ""
    for partition in psutil.disk_partitions(all=True):
        mount = Path(partition.mountpoint)
        # The last mount wins when one covers another at the same place.
        if folder.is_relative_to(mount) and len(mount.parts) >= best:
            best, kind = len(mount.parts), partition.fstype.lower()
    return kind in _LOCAL_FILE_SYSTEMS


def folder_for_locks() -> str:
    """Where a file that needs reliable file locks goes; only for files without data.

    The scratch folder, unless that is on a network drive, where locks and
    just-written files are not reliably seen by other processes; then the
    system temp folder.
    """
    current = tempfile.gettempdir()
    system = os.environ.get(SYSTEM_TEMP_ENV_VAR)
    return system if system and not on_local_disk(current) else current


def _process_start(pid: int) -> str | None:
    """What tells process ``pid`` from another one given the same number; None if unknown.

    The kernel's own start count and boot id (Linux). A start time in seconds
    would shift whenever the system clock is corrected, and a running process
    would then look like another one.
    """
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        # The second field, the command in parentheses, may itself hold spaces and ")".
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        return f"{boot}:{fields[19]}"
    except (OSError, IndexError):
        return None


def write_owner(folder: Path) -> None:
    """Record which process made ``folder``, for :func:`remove_stale_scratch`."""
    owner = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started": _process_start(os.getpid()),
    }
    (folder / OWNER_FILENAME).write_text(json.dumps(owner), encoding="utf-8")


def _owner_is_alive(pid: int, started: str | None) -> bool:
    """Whether the process that made a folder still runs.

    Process numbers are reused, often within hours in a container, so the
    recorded start must match too, where both are known (records written
    before 0.53.2 have none). A defunct process has ended.
    """
    # psutil rather than os.kill(pid, 0), which sends a real signal on Windows.
    try:
        if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            return False
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        pass  # it exists, but may not be inspected
    now = _process_start(pid)
    return started is None or now is None or now == started


def _remove_folder(folder: Path) -> bool:
    """Remove ``folder``, its owner record last; whether it is gone.

    What cannot be removed yet (a file still open on a network drive) keeps
    its record, so that a later run tries again.
    """
    with contextlib.suppress(OSError):
        for entry in folder.iterdir():
            if entry.name == OWNER_FILENAME:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    entry.unlink()
        if [entry.name for entry in folder.iterdir()] in ([], [OWNER_FILENAME]):
            shutil.rmtree(folder, ignore_errors=True)
    return not folder.exists()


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
    for folder in sorted(root.glob(f"{SCRATCH_PREFIX}*")):
        if not folder.is_dir():
            continue
        try:
            owner = json.loads((folder / OWNER_FILENAME).read_text(encoding="utf-8"))
            host, pid = owner["host"], int(owner["pid"])
            started = owner.get("started")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            if _age_seconds(folder) < _OWNER_GRACE_SECONDS:
                continue  # another process has just made it and is about to write its record
            logger.warning(
                "Scratch folder %s may hold a copy of train rows and has no owner record; "
                "remove it by hand if no run is using it",
                folder,
            )
            continue
        if host != socket.gethostname():
            logger.warning(
                "Scratch folder %s may hold a copy of train rows left by a run on %s; remove "
                "it by hand if that run has ended",
                folder,
                host,
            )
            continue
        if _owner_is_alive(pid, started):
            continue
        if not _remove_folder(folder):
            logger.warning(
                "Scratch folder %s may hold train rows of a run that was killed and could not be "
                "removed; the next run tries again",
                folder,
            )
            continue
        removed.append(folder)
        logger.warning(
            "Removed %s: temporary files (possibly train rows) left behind by a run that was "
            "killed",
            folder,
        )
    return removed


def confine_temp_files(data_dir: str | Path) -> Path:
    """Send the temporary files of this process and its children to ``data_dir``'s scratch folder.

    Call it before real rows are read. A second call for the same data keeps
    the folder; one for other data moves to a new folder there. Raises if the
    folder cannot be made: falling back to the system temp folder is what this
    prevents.
    """
    root = scratch_dir_for(data_dir).resolve()
    current = Path(tempfile.gettempdir())
    if (
        current.parent == root
        and current.is_dir()
        and all(os.environ.get(var) == value for var, value in temp_env(current).items())
    ):
        return current  # set here before, or by the process that started this one
    try:
        root.mkdir(parents=True, exist_ok=True)
        remove_stale_scratch(root)
        # mkdtemp makes it readable by this user only.
        folder = Path(tempfile.mkdtemp(prefix=f"{SCRATCH_PREFIX}tmp_", dir=root))
        write_owner(folder)
    except OSError as exc:
        raise RuntimeError(
            f"Temporary files can hold real rows, so they are kept in {root} (under "
            f"data.data_dir) and never in the system temp folder, but it is not writable: {exc}"
        ) from exc
    _own.append((folder, os.getpid()))
    os.environ.setdefault(SYSTEM_TEMP_ENV_VAR, str(current))
    os.environ.update(temp_env(folder))
    # Python reads the variables once, on first use; this replaces what it kept.
    tempfile.tempdir = str(folder)
    return folder


def remove_own_scratch() -> None:
    """Remove the folders :func:`confine_temp_files` made in this process, if any.

    ``synthdata/__init__.py`` registers it to run as the last step of the
    process, after the worker pools that keep files in them have stopped.
    """
    while _own:
        folder, pid = _own.pop()
        if pid == os.getpid():
            _remove_folder(folder)
