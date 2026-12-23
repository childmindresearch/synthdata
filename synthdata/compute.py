"""Run one process per model, as many at once as the ``compute`` config allows.

Generation (each synthcity model's search, final fit and replicates) and
evaluation (each synthetic dataset's SynthEval, synthcity, TSTR and privacy
scores) both go through :func:`run_per_model`, so one config section decides
how the machine's cores and memory are used.
"""

import contextlib
import dataclasses
import io
import logging
import multiprocessing
import os
import pickle
import re
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from synthdata.utils import get_logger

logger = get_logger(__name__)


def usable_cpus() -> int:
    """CPUs this process may run on: its affinity mask, else the machine's count.

    A SLURM job (or a container) is often bound to fewer CPUs than the node
    has; ``os.cpu_count()`` would still report the whole node. ``SLURM_CPUS_PER_TASK``
    caps the count on clusters that allocate CPUs without binding them.
    """
    # sched_getaffinity exists only on Linux (looked up at call time so tests can patch it).
    affinity = getattr(os, "sched_getaffinity", None)
    cpus = len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if slurm.isdigit() and int(slurm) > 0:
        cpus = min(cpus, int(slurm))
    return max(1, cpus)


def _cgroup_memory_headroom_gib(
    proc_cgroup: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")
) -> float | None:
    """Memory left under this process's cgroup limit (cgroup v2 or v1), or None if unlimited.

    SLURM enforces a job's ``--mem`` through its cgroup; the node's
    MemAvailable knows nothing of that limit.
    """
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        hierarchy, controllers, path = (line.split(":", 2) + ["", ""])[:3]
        relative = path.lstrip("/")
        if hierarchy == "0" and controllers == "":  # v2 unified hierarchy
            limit_file, usage_file = "memory.max", "memory.current"
            base = root / relative
        elif "memory" in controllers.split(","):  # v1
            limit_file, usage_file = "memory.limit_in_bytes", "memory.usage_in_bytes"
            base = root / "memory" / relative
        else:
            continue
        # The tightest limit on the path from this cgroup up to the root applies.
        headroom = None
        for directory in (base, *base.parents):
            if not str(directory).startswith(str(root)):
                break
            try:
                limit = (directory / limit_file).read_text().strip()
                usage = int((directory / usage_file).read_text().strip())
            except (OSError, ValueError):
                continue
            # "max" (v2) or a huge number (v1) means no limit at this level.
            if limit.isdigit() and int(limit) < 2**60:
                free = max(0, int(limit) - usage) / 1024**3
                headroom = free if headroom is None else min(headroom, free)
        if headroom is not None:
            return headroom
    return None


def available_memory_gib() -> float | None:
    """RAM (GiB) this process can still use: Linux MemAvailable, capped by a cgroup limit.

    None where neither can be observed (not Linux).
    """
    available = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) / 1024**2
                break
    except OSError:
        pass
    cgroup = _cgroup_memory_headroom_gib()
    if cgroup is not None:
        available = cgroup if available is None else min(available, cgroup)
    return available


def resolve_workers(compute_cfg, *, n_models: int, n_columns: int) -> int:
    """Resolve a memory- and CPU-bounded number of concurrent model processes.

    CPUs are the ones this process may run on (a SLURM job's allocation, not
    the whole node). Memory is Linux ``MemAvailable``, the kernel's estimate
    of immediately allocatable memory, capped by the job's cgroup limit; the
    node's ``MemTotal`` is never used.
    """
    if not n_models:
        return 0
    requested = compute_cfg.workers
    if requested != "auto":
        return min(requested, compute_cfg.max_workers, n_models)

    cpu_bound = max(1, usable_cpus() // compute_cfg.cores_per_worker)
    per_model_gib = compute_cfg.memory_per_worker_gib or max(6.0, 0.0135 * n_columns)
    available_gib = available_memory_gib()
    if available_gib is None:
        memory_bound = 1
    else:
        budget_gib = max(0.0, available_gib - compute_cfg.memory_reserve_gib)
        memory_bound = max(1, int(budget_gib // per_model_gib))
    return max(1, min(n_models, compute_cfg.max_workers, cpu_bound, memory_bound))


#: Thread-pool sizes read by torch, OpenMP, MKL, OpenBLAS and joblib when a
#: process starts; each model's process gets ``compute.cores_per_worker``.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)

#: Names the model a worker process runs, e.g. ``"generation: ctgan"``; read
#: by :mod:`synthdata.resources`.
TASK_ENV_VAR = "SYNTHDATA_TASK"


class _Prefixed(io.TextIOBase):
    """A text stream that writes whole lines, each starting with a prefix.

    Several models print to one terminal and one log at once; the prefix says
    which model each line, log message or progress bar belongs to. Text is
    held until its line ends and then written in one piece, so lines from
    different models never run into each other. A progress bar's redraw
    (``\\r``) ends its line too, so each update is a line of its own.
    """

    def __init__(self, stream, prefix: str):
        self._stream = stream
        self._prefix = prefix
        self._pending = ""

    def write(self, text: str) -> int:
        out = []
        for piece in re.split(r"(\r\n|[\r\n])", text):
            if piece in ("\n", "\r\n") or (piece == "\r" and self._pending):
                out.append(f"{self._prefix}{self._pending}\n")
                self._pending = ""
            elif piece != "\r":
                self._pending += piece
        if out:
            self._stream.write("".join(out))
        return len(text)

    def close_line(self) -> None:
        """Write a last line that never ended (the process is finishing)."""
        if self._pending:
            self._stream.write(f"{self._prefix}{self._pending}\n")
            self._pending = ""
        self._stream.flush()

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()

    # typeshed declares TextIOBase.encoding writable; at runtime it is read-only.
    @property
    def encoding(self):  # ty: ignore[incompatible-property-override]
        return getattr(self._stream, "encoding", "utf-8")


def _prefix_output(task: str) -> list[_Prefixed]:
    """Prefix this process's stdout, stderr and logging handlers with ``[task]``."""
    prefix = f"[{task}] "
    swaps = {}
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None:
            swaps[id(stream)] = _Prefixed(stream, prefix)
            setattr(sys, name, swaps[id(stream)])
    # Handlers created on import (before this ran) still hold the raw streams.
    loggers = [logging.getLogger(), *logging.Logger.manager.loggerDict.values()]
    for log in loggers:
        for handler in getattr(log, "handlers", []):
            stream = getattr(handler, "stream", None)
            if isinstance(handler, logging.StreamHandler) and id(stream) in swaps:
                handler.setStream(swaps[id(stream)])
    return list(swaps.values())


def _usage(cpu_start: float) -> dict:
    """This process's peak RAM, CPU seconds and peak GPU memory so far, with its children's.

    The resource monitor samples once a minute and misses a model that
    finishes between two samples; the process's own counters never do. Peak
    RAM is this process's peak plus the largest of its finished children's
    (a sidecar environment), an upper bound like the monitor's.
    """
    usage: dict = {}
    times = os.times()
    usage["cpu_s"] = times.user + times.system + times.children_user + times.children_system
    usage["cpu_s"] -= cpu_start
    try:
        import resource

        # ru_maxrss is in KiB on Linux, in bytes on macOS.
        scale = 1 if sys.platform == "darwin" else 1024
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak += resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        usage["ram_gib"] = peak * scale / 1024**3
    except (ImportError, OSError):  # Windows has no resource module
        with contextlib.suppress(Exception):
            import psutil

            info = psutil.Process().memory_info()
            usage["ram_gib"] = getattr(info, "peak_wset", info.rss) / 1024**3
    torch = sys.modules.get("torch")
    if torch is not None:
        with contextlib.suppress(Exception):
            if torch.cuda.is_initialized():
                usage["vram_gib"] = (
                    sum(torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count()))
                    / 1024**3
                )
    return usage


def _usage_text(usage: dict, seconds: float) -> str:
    """``" (peak RAM 1.2 GiB, CPU 3.1 cores on average, peak GPU memory 0.5 GiB)"``."""
    parts = []
    if usage.get("ram_gib") is not None:
        parts.append(f"peak RAM {usage['ram_gib']:.2f} GiB")
    if usage.get("cpu_s") is not None and seconds > 0:
        parts.append(f"CPU {usage['cpu_s'] / seconds:.2f} cores on average")
    if usage.get("vram_gib") is not None:
        parts.append(f"peak GPU memory {usage['vram_gib']:.2f} GiB")
    return f" ({', '.join(parts)})" if parts else ""


def _rss_peak_gib() -> float | None:
    """This process's peak resident memory (GiB) since the last :func:`_reset_rss_peak`."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024**2
    except (OSError, ValueError, IndexError):
        pass
    return None


def _reset_rss_peak() -> None:
    """Restart the peak-memory count (Linux; elsewhere the peak is the process's)."""
    with contextlib.suppress(OSError):
        Path("/proc/self/clear_refs").write_text("5")


def _gpu_peak_gib(reset: bool = False) -> float | None:
    """GPU memory this process reserved at most (all devices), or None without CUDA."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    with contextlib.suppress(Exception):
        if torch.cuda.is_initialized():
            devices = range(torch.cuda.device_count())
            if reset:
                for i in devices:
                    torch.cuda.reset_peak_memory_stats(i)
                return 0.0
            return sum(torch.cuda.max_memory_reserved(i) for i in devices) / 1024**3
    return None


@contextlib.contextmanager
def logged_usage(name: str, what: str):
    """Log what one phase of a model (``"fit"``, ``"HPO search"``) used when it ends.

    ``[ctgan__rep1] fit took 42 s (peak RAM 1.20 GiB, CPU 2.10 cores on
    average, peak GPU memory 0.50 GiB)``: the run dashboard lists each fit
    and search of a generation worker as a row of its own. Peak RAM is this
    process's (plus a sidecar process's, if one ran and grew), counted from
    the phase's start on Linux.
    """
    from synthdata import gpu_slots

    _reset_rss_peak()
    _gpu_peak_gib(reset=True)
    gpu_slots.reset_seen_peak()
    times = os.times()
    cpu_start = times.user + times.system + times.children_user + times.children_system
    children_start = _children_peak_gib()
    started = time.monotonic()
    try:
        yield
    finally:
        seconds = time.monotonic() - started
        times = os.times()
        usage: dict = {
            "cpu_s": times.user
            + times.system
            + times.children_user
            + times.children_system
            - cpu_start
        }
        ram = _rss_peak_gib()
        children = _children_peak_gib()
        if ram is not None:
            usage["ram_gib"] = ram + (
                children if children and children > (children_start or 0) else 0
            )
        gpu = _gpu_peak_gib()
        if gpu is not None or gpu_slots.seen_peak_gib():
            usage["vram_gib"] = max(gpu or 0.0, gpu_slots.seen_peak_gib())
        logger.info(
            "[%s] %s took %s%s", name, what, _duration(seconds), _usage_text(usage, seconds)
        )


def _children_peak_gib() -> float | None:
    """The largest peak RAM (GiB) of this process's finished children, or None."""
    try:
        import resource
    except ImportError:
        return None
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale / 1024**3


def _stop_idle_pools() -> None:
    """Shut down joblib's reusable process pool, if this process started one.

    Its idle workers live on for 300 s and kept a finished model's process
    from exiting for those 5 minutes (synthcity's Bayesian network did, removed in 0.57.0).
    """
    if "joblib" not in sys.modules:
        return
    with contextlib.suppress(Exception):
        from joblib.externals.loky import reusable_executor

        executor = getattr(reusable_executor, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=True, kill_workers=True)


def _child(fn, args, result_path: str, cores: int) -> None:
    """Run ``fn(*args)`` in a spawned process and pickle its outcome to ``result_path``."""
    times = os.times()
    cpu_start = times.user + times.system + times.children_user + times.children_system
    streams = _prefix_output(task) if (task := os.environ.get(TASK_ENV_VAR)) else []
    try:
        import torch

        torch.set_num_threads(cores)
    except ImportError:
        pass
    outcome: dict
    try:
        outcome = {"result": fn(*args)}
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        outcome = {
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    _stop_idle_pools()
    outcome["usage"] = _usage(cpu_start)
    for stream in streams:
        stream.close_line()
    # Written whole, then renamed: the parent takes the file's appearance as
    # the model's end, even if this process is slow to exit.
    with open(f"{result_path}.tmp", "wb") as f:
        pickle.dump(outcome, f)
    os.replace(f"{result_path}.tmp", result_path)


#: Attempts at reading the result of a worker that ended normally, one second apart.
RESULT_READ_ATTEMPTS = 5


def _read_outcome(result_path: str, exitcode: int | None) -> dict:
    """The outcome a worker wrote.

    The file is in the data folder, which can be a network drive, where a
    file just written can be missing or cut short for a moment. A worker that
    ended normally did write it, so that is retried before hours of training
    are given up; a killed one is not waited for.
    """
    for attempt in range(1, RESULT_READ_ATTEMPTS + 1):
        try:
            with open(result_path, "rb") as f:
                return pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            if exitcode != 0 or attempt == RESULT_READ_ATTEMPTS:
                raise
            time.sleep(1)
    raise AssertionError("unreachable")


#: Seconds a worker may take to exit after writing its result before it is stopped.
EXIT_GRACE_SECONDS = 30


def _duration(seconds: float) -> str:
    """``"42 s"``, ``"12.5 min"`` or ``"3.2 h"``."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


@dataclasses.dataclass
class PerModelRun:
    """Outcome of :func:`run_per_model`: results and failures, keyed by model."""

    results: dict
    #: ``{model: "ExceptionType: message"}``; a killed process (for example by
    #: the out-of-memory killer) reports its exit code.
    failures: dict


def run_per_model(
    fn: Callable,
    tasks: dict[str, tuple],
    compute_cfg,
    *,
    n_columns: int,
    label: str,
    isolate: bool = False,
) -> PerModelRun:
    """Call ``fn(*tasks[model])`` for every model, ``compute.workers`` at a time.

    With more than one worker, each call runs in a fresh spawned process (no
    state, CUDA context or memory carried over from another model) whose
    numeric libraries are limited to ``compute.cores_per_worker`` threads.
    One model's failure, even a killed process, never stops the others.
    With one worker the calls run in this process, one after another (in one
    fresh process at a time with ``isolate``), and failures are collected the
    same way. Results come back in task order.
    """
    n_workers = resolve_workers(compute_cfg, n_models=len(tasks), n_columns=n_columns)
    results, failures = {}, {}
    if n_workers <= 1 and not isolate:
        for name, args in tasks.items():
            try:
                results[name] = fn(*args)
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                logger.error("[%s] %s failed: %s", label, name, exc)
                failures[name] = f"{type(exc).__name__}: {exc}"
        return PerModelRun(results, failures)

    cores = compute_cfg.cores_per_worker
    logger.info(
        "[%s] %d models, %d at a time with %d CPU threads each",
        label,
        len(tasks),
        n_workers,
        cores,
    )
    context = multiprocessing.get_context("spawn")
    pending = iter(enumerate(tasks.items()))
    active: dict[str, tuple] = {}
    outcomes: dict[str, dict] = {}
    # Spawned processes inherit the environment, so thread limits set here
    # take effect before their numeric libraries load.
    if os.name != "nt":
        # multiprocessing's helper process starts with the first worker and
        # would inherit that worker's task name; start it before naming any.
        from multiprocessing import resource_tracker

        resource_tracker.ensure_running()
    saved_env = {
        var: os.environ.get(var) for var in (*THREAD_ENV_VARS, TASK_ENV_VAR, "TQDM_MININTERVAL")
    }
    os.environ.update({var: str(cores) for var in THREAD_ENV_VARS})
    # Each progress bar update is a line of its own in a worker (see
    # _Prefixed): one every 30 s keeps the terminal and the log readable.
    os.environ.setdefault("TQDM_MININTERVAL", "30")
    try:
        with tempfile.TemporaryDirectory(prefix="synthdata-") as scratch:

            def start_next() -> None:
                item = next(pending, None)
                if item is None:
                    return
                index, (name, args) = item
                result_path = str(Path(scratch) / f"{index}.pkl")
                process = context.Process(
                    target=_child, args=(fn, args, result_path, cores), name=f"{label}-{name}"
                )
                # The spawned process inherits this name, so the resource
                # monitor of synthdata-run can attribute its use to the model.
                os.environ[TASK_ENV_VAR] = f"{label}: {name}"
                process.start()
                active[name] = (process, result_path, time.monotonic(), None)
                logger.info(
                    "[%s] started %s (pid %s; %d of %d)",
                    label,
                    name,
                    process.pid,
                    index + 1,
                    len(tasks),
                )

            for _ in range(max(n_workers, 1)):
                start_next()
            while active:
                now = time.monotonic()
                done = []
                for name, (process, result_path, _, written) in active.items():
                    if not process.is_alive():
                        done.append(name)
                    elif written is None and os.path.exists(result_path):
                        active[name] = (*active[name][:3], now)
                    elif written is not None and now - written > EXIT_GRACE_SECONDS:
                        # The result is in; something left behind (a thread
                        # or pool) keeps the process from exiting.
                        logger.warning(
                            "[%s] %s wrote its result but did not exit within %d s; stopping it",
                            label,
                            name,
                            EXIT_GRACE_SECONDS,
                        )
                        process.terminate()
                        done.append(name)
                if not done:
                    time.sleep(0.2)
                    continue
                for name in done:
                    process, result_path, started, written = active.pop(name)
                    process.join()
                    try:
                        outcomes[name] = _read_outcome(result_path, process.exitcode)
                    except (OSError, EOFError, pickle.UnpicklingError):
                        outcomes[name] = {
                            "error": f"process exited with code {process.exitcode} "
                            "without a result (killed, possibly out of memory)"
                        }
                    start_next()
                    seconds = (written or time.monotonic()) - started
                    logger.info(
                        "[%s] %s %s after %s%s; %d of %d done%s",
                        label,
                        name,
                        "failed" if "error" in outcomes[name] else "finished",
                        _duration(seconds),
                        _usage_text(outcomes[name].get("usage") or {}, seconds),
                        len(outcomes),
                        len(tasks),
                        f", running: {', '.join(active)}" if active else "",
                    )
                    if "error" in outcomes[name]:
                        # Now, not once the whole pool is done: a long run
                        # shows why a model failed while the others go on.
                        outcome = outcomes[name]
                        logger.error(
                            "[%s] %s failed: %s\n%s",
                            label,
                            name,
                            outcome["error"],
                            outcome.get("traceback", ""),
                        )
    finally:
        for var, value in saved_env.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value

    for name in tasks:
        outcome = outcomes[name]
        if "error" in outcome:
            failures[name] = outcome["error"]
        else:
            results[name] = outcome["result"]
    return PerModelRun(results, failures)
