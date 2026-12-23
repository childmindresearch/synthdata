"""Check, before a run starts, that every enabled model can run, and install what is missing.

Most models run in the main environment. A model whose libraries clash with
it has its own uv project under ``envs/`` (see
:mod:`synthdata.generation.sidecar`), and the runner calls that one with
``uv run --no-sync`` so nothing is installed mid-run. Nobody has to know which
model is which: :func:`check_generators` goes through the enabled generators
and, for each,

1. fetches the source checkouts it needs (git submodules) when they are empty;
2. brings its environment in line with the lock file (``uv sync --frozen``),
   with uv's progress on screen, unless it already matches, which needs no
   internet access;
3. imports torch in the environment's own Python, to report whether it sees CUDA;
4. asks the generator what else is missing, such as a token, and downloads
   the files its first fit would need, such as TabPFN's weights.

Every problem is collected and reported at once, so a run with many models
does not stop at one missing piece after another. ``synthdata-run`` and
``synthdata-generate`` do this by themselves; ``synthdata-setup`` does it ahead
of a run. ``compute.sync_envs: false`` leaves out the fetching in 1, 2 and 4.
"""

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from synthdata.config import GenerationConfig
from synthdata.generation.generator import Generator, SidecarEnv
from synthdata.generation.registry import enabled_generators
from synthdata.generation.sidecar import REPO_ROOT, resolve_env_dir


class EnvPreflightError(RuntimeError):
    """A model cannot run: its environment, a source checkout or a token is missing."""


def _child_env() -> dict:
    # The runner's own virtualenv must not leak into the environment's uv calls.
    return {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


def _tail(text: str, lines: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def _fetch_source(path: Path) -> None:
    """Check out the empty git submodule at ``path``; a failure shows as a folder still empty."""
    if (REPO_ROOT / ".git").exists() and path.is_relative_to(REPO_ROOT) and shutil.which("git"):
        relative = str(path.relative_to(REPO_ROOT))
        subprocess.run(["git", "submodule", "update", "--init", relative], cwd=REPO_ROOT)


def _is_empty(path: Path) -> bool:
    return not path.is_dir() or not any(path.iterdir())


def _sync(env: SidecarEnv, uv: str, log: Callable[[str], None]) -> None:
    """Install ``env`` from its lock file unless it already matches it."""
    command = [uv, "sync", "--frozen", "--project", str(resolve_env_dir(env.env_dir))]
    current = subprocess.run(
        [*command, "--check"], capture_output=True, text=True, env=_child_env()
    )
    if current.returncode == 0:
        return
    log(f"{env.label}: installing {env.env_dir} (several GB the first time)")
    # Not captured: uv shows its download progress on the terminal.
    done = subprocess.run(command, env=_child_env())
    if done.returncode != 0:
        raise EnvPreflightError(
            f"{env.label}: `uv sync --frozen --project {env.env_dir}` failed (exit "
            f"{done.returncode}; uv's messages are above). On a machine without internet "
            "access, run synthdata-setup first from one that has it and shares this folder"
        )


def check_env(
    env: SidecarEnv,
    *,
    sync: bool = True,
    uv: str | None = None,
    log: Callable[[str], None] = print,
) -> str:
    """Check one environment; return a one-line status or raise :class:`EnvPreflightError`."""
    env_dir = resolve_env_dir(env.env_dir)
    if not (env_dir / "pyproject.toml").exists():
        raise EnvPreflightError(
            f"{env.label}: no uv project at {env_dir} (generation.{env.model}.env_dir)"
        )
    for source in env.sources:
        path = resolve_env_dir(source)
        if _is_empty(path) and sync:
            _fetch_source(path)
        if _is_empty(path):
            raise EnvPreflightError(
                f"{env.label}: {path} is missing or empty; fetch it with "
                f"`git submodule update --init {source}`"
            )
    uv = uv or shutil.which("uv")
    if uv is None:
        raise EnvPreflightError(f"{env.label} runs through uv, which is not on PATH")
    if sync:
        _sync(env, uv, log)
    probe = subprocess.run(
        [uv, "run", "--project", str(env_dir), "--no-sync", "python", "-c", env.probe],
        capture_output=True,
        text=True,
        env=_child_env(),
    )
    if probe.returncode != 0:
        if not sync and "ModuleNotFoundError" in probe.stderr:
            raise EnvPreflightError(
                f"{env.label}: {env.env_dir} is not installed yet, or not completely; "
                "install it with synthdata-setup"
            )
        # Without a sync the last line of the traceback says enough.
        hint = "" if sync else " (install them with synthdata-setup)"
        raise EnvPreflightError(
            f"{env.label}: cannot import its packages in {env.env_dir}{hint}:\n"
            f"{_tail(probe.stderr or probe.stdout, lines=15 if sync else 1)}"
        )
    try:
        info = json.loads(probe.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise EnvPreflightError(
            f"{env.label}: unexpected torch check output: {_tail(probe.stdout)}"
        ) from exc
    cuda = f"CUDA available ({info['devices']} GPU)" if info["cuda"] else "no CUDA (runs on CPU)"
    return f"{env.label}: {env.env_dir} ready, torch {info['torch']}, {cuda}"


def _check_one(
    generator: Generator,
    gen_cfg: GenerationConfig,
    sync: bool,
    log: Callable[[str], None],
) -> str:
    env = generator.environment(gen_cfg)
    status = (
        f"{generator.label(gen_cfg)}: ready, main environment"
        if env is None
        else check_env(env, sync=sync, log=log)
    )
    problem = generator.setup_problem(gen_cfg, may_download=sync)
    if problem:
        raise EnvPreflightError(problem)
    if sync:
        try:
            generator.download(gen_cfg, log)
        except (RuntimeError, OSError) as exc:
            raise EnvPreflightError(
                f"{generator.label(gen_cfg)}: a download failed: {exc}"
            ) from exc
    return status


def check_generators(
    gen_cfg: GenerationConfig,
    *,
    sync: bool = True,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Check every enabled generator of ``gen_cfg`` and install what it lacks.

    With ``sync`` off nothing is installed or downloaded, and what is missing
    is a problem. Returns one status line per generator, or raises one
    :class:`EnvPreflightError` that names every problem.
    """
    statuses, problems = [], []
    for generator in enabled_generators(gen_cfg):
        try:
            status = _check_one(generator, gen_cfg, sync, log)
        except EnvPreflightError as exc:
            problems.append(str(exc))
            continue
        log(status)
        statuses.append(status)
    if problems:
        count = "1 generator is" if len(problems) == 1 else f"{len(problems)} generators are"
        raise EnvPreflightError(
            f"{count} not ready:\n"
            + "\n".join(f"- {problem}" for problem in problems)
            + "\nFix this, or take the model out of generation.models."
        )
    return statuses


def run_preflight(cfg, log: Callable[[str], None] = print, command: str = "synthdata-run"):
    """:func:`check_generators` for a run of ``command`` with the config ``cfg``."""
    return check_generators(
        cfg.generation, sync=cfg.compute.sync_envs, log=lambda line: log(f"{command}: {line}")
    )
