"""Stop hook: run the static checks before an agent's turn ends.

Claude Code runs this each time the agent is about to stop (see
``.claude/settings.json``). If files changed since the checks last passed, it
runs ``scripts/check.sh --static`` (ruff, the wording and data-file checks, the
type check) and, when a check fails, sends the agent back to fix it with the
output of each check that failed; the log keeps the output of all of them. The
unit tests are not run here: the agent runs those that cover its change while it
works, and the ``verify`` skill runs all of them once before a push. That list
and the GPU checks are still needed before a push.

Rules that keep it from getting in the way:

* **Only when something changed.** The working tree (tracked and new files,
  not ignored ones) is hashed; a tree that already passed, or that is as it
  was when this session started (recorded by the SessionStart hook, which
  runs this file with ``--session-start`` for new sessions only, not after a
  resume or a compaction), is not checked. A question-only turn
  therefore costs nothing, and a failure that was there before the session is
  not handed to the agent.
* **Where the work is.** Sessions on the GPU box start in a worktree but often
  edit the main clone, so both are looked at. A checkout without a ``.venv``
  cannot run the checks; a changed one is reported to the person instead of
  being skipped silently.
* **One run at a time.** Sessions that stop together take turns per checkout
  (a lock file in its git folder), so their logs and records do not mix.
* **No endless loop.** The agent is sent back at most ``MAX_BLOCKS`` times per
  turn, and never twice for the same tree (a tree that failed is not run
  again until a file changes). After that the turn ends and the person is told
  the checks still fail.
* **Not in cloud sessions**, whose containers cannot install the pinned
  environment (``CLAUDE_CODE_REMOTE``), and not when the person sets
  ``SYNTHDATA_SKIP_STOP_CHECK=1`` before starting Claude Code.

Standard library only. ``tests/unit/test_agent_hooks.py`` checks the logic and
``tests/unit/test_stop_check_output.py`` what a failure shows.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_BLOCKS = 3
TAIL_LINES = 60  # of the log in a message, shared by the checks that failed
STATE_FILE = "claude-stop-check.json"
LOG_FILE = "claude-stop-check.log"
LOCK_FILE = "claude-stop-check.lock"
MAX_SESSIONS = 50  # session starts remembered per checkout
TY_WARNING = re.compile(r"\S.*:\d+:\d+: warning\[")  # as `ty --output-format concise` prints it


def _run_git(checkout: Path, *args: str, env: dict[str, str] | None = None) -> tuple[bool, str]:
    """Run git; (succeeded, output). A git that cannot start or hangs has failed."""
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), *args],
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False, ""
    return result.returncode == 0, result.stdout.strip()


def _git(checkout: Path, *args: str, env: dict[str, str] | None = None) -> str:
    ok, out = _run_git(checkout, *args, env=env)
    return out if ok else ""


def git_dir(checkout: Path) -> Path | None:
    """This checkout's own git folder (per worktree), where the state is kept."""
    out = _git(checkout, "rev-parse", "--absolute-git-dir")
    return Path(out) if out else None


def tree_hash(checkout: Path) -> str:
    """Hash of the working tree as it would be committed with ``git add -A``.

    Uses a throwaway copy of the index, so the real index is not touched.
    """
    index = _git(checkout, "rev-parse", "--path-format=absolute", "--git-path", "index")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "index"
        if index and Path(index).is_file():
            # copy2 keeps the index's timestamp, which git needs to notice a
            # file edited in the same second the index was written.
            shutil.copy2(index, copy)
        env = {**os.environ, "GIT_INDEX_FILE": str(copy)}
        # Worktrees of other sessions (.claude/worktrees) are git-ignored and
        # so left out; they are separate checkouts, looked at on their own.
        added, _ = _run_git(checkout, "add", "-A", env=env)
        # Without a complete `add` the hash would describe an older state.
        return _git(checkout, "write-tree", env=env) if added else ""


def baseline_tree(checkout: Path) -> str:
    """Tree assumed to pass when nothing at all is recorded: main as fetched."""
    return _git(checkout, "rev-parse", "origin/main^{tree}")


class _locked:
    """Hold the checkout's lock file for the length of a ``with`` block."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / LOCK_FILE

    def __enter__(self) -> None:
        self.handle = self.path.open("w")
        fcntl.flock(self.handle, fcntl.LOCK_EX)

    def __exit__(self, *exc: object) -> None:
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


def _save_state(path: Path, state: dict) -> None:
    """Write the record in one step, so a reader never sees half of it."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    os.replace(temporary, path)


def record_session_start(checkout: Path, session: str) -> None:
    """Remember the tree a session starts from, so only later changes are checked.

    Kept per session: another session starting in the same checkout must not
    make this one's unfinished edits look like the starting point.
    """
    folder = git_dir(checkout)
    tree = tree_hash(checkout)
    if folder is None or not tree:
        return
    with _locked(folder):
        state = load_state(folder / STATE_FILE)
        starts = {k: v for k, v in dict(state.get("starts") or {}).items() if k != session}
        starts = dict(list(starts.items())[-(MAX_SESSIONS - 1) :])
        starts[session] = tree
        state["starts"] = starts
        _save_state(folder / STATE_FILE, state)


def candidate_checkouts(project_dir: Path) -> list[Path]:
    """The session's checkout and the repository's main clone, without repeats."""
    found: list[Path] = []
    top = _git(project_dir, "rev-parse", "--show-toplevel")
    if top:
        found.append(Path(top).resolve())
    listing = _git(project_dir, "worktree", "list", "--porcelain")
    if listing.startswith("worktree "):
        main = Path(listing.splitlines()[0][len("worktree ") :]).resolve()
        if main not in found and main.is_dir():
            found.append(main)
    return found


def load_state(path: Path) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def run_checks(checkout: Path, log: Path) -> bool:
    """Run ``scripts/check.sh --static`` in ``checkout``; True when every check passes."""
    # The environment is used as it is: a hook must not reinstall packages in
    # the middle of a session. One line per type-check finding, so that
    # `failure_output` can tell errors from warnings.
    env = {**os.environ, "UV_NO_SYNC": "1", "TY_OUTPUT_FORMAT": "concise"}
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            ["bash", "scripts/check.sh", "--static"],
            cwd=checkout,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    return result.returncode == 0


def failure_output(log_text: str) -> str:
    """The part of a ``scripts/check.sh`` log that says what to fix.

    Each check that failed gets an equal share of ``TAIL_LINES``, from its first
    line on. Type-check warnings are left out: they do not fail the check, and
    there are hundreds. Every cut is stated. A log that does not name its failed
    checks (the script broke off) is shown by its last lines.
    """
    lines = log_text.splitlines()
    plain_tail = "\n".join(lines[-TAIL_LINES:])
    summary = next((line for line in reversed(lines) if line.startswith("== FAILED: ")), "")
    failed = summary.removeprefix("== FAILED: ").split(",") if summary else []
    sections: dict[str, list[str]] = {}
    current: list[str] = []
    for line in lines:
        name = line.removeprefix("== ")
        if name != line and name in failed and name not in sections:
            current = sections[name] = []
        elif name != line and not line.endswith("="):  # the next check; "== ... ==" is pytest's
            current = []
        else:
            current.append(line)
    if not failed or set(sections) != set(failed):
        return plain_tail
    share = TAIL_LINES // len(failed)
    parts = [summary]
    for name, output in sections.items():
        kept = [line for line in output if not TY_WARNING.match(line)]
        parts += [f"== {name}", *kept[:share]]
        if len(kept) > share:
            parts.append(f"({len(kept) - share} more lines in the log)")
        if len(kept) < len(output):
            parts.append(
                f"({len(output) - len(kept)} warnings left out, they do not fail the check)"
            )
    return "\n".join(parts)


def review(checkout: Path, new_turn: bool, runner=run_checks, session: str = "") -> tuple[str, str]:
    """Check one checkout. Returns (outcome, message).

    Outcomes: ``ok`` (nothing to do or checks pass), ``block`` (send the agent
    back), ``warn`` (let the turn end but tell the person).
    """
    folder = git_dir(checkout)
    if folder is None or not (checkout / "scripts" / "check.sh").is_file():
        return "ok", ""
    with _locked(folder):
        return _review_locked(checkout, folder, new_turn, runner, session)


def _review_locked(
    checkout: Path, folder: Path, new_turn: bool, runner, session: str
) -> tuple[str, str]:
    state_path = folder / STATE_FILE
    state = load_state(state_path)
    tree = tree_hash(checkout)
    if not tree:
        return "warn", f"The fast checks did not run in {checkout}: git could not read its files."
    start = dict(state.get("starts") or {}).get(session)
    known = {state.get("passed"), start} - {None, ""}
    if tree in (known or {baseline_tree(checkout)}):
        return "ok", ""
    if not (checkout / ".venv").is_dir():
        return "warn", (
            f"{checkout} has changes but no .venv, so the fast checks did not run there. "
            "Run scripts/check.sh from a checkout with the environment before pushing."
        )
    blocks = 0 if new_turn else int(state.get("blocks", 0))
    if tree == state.get("failed"):
        return "warn", (
            f"The fast checks still fail in {checkout} and nothing changed since the last run. "
            f"See {folder / LOG_FILE}."
        )
    log = folder / LOG_FILE
    if runner(checkout, log):
        _save_state(state_path, {"passed": tree, "starts": state.get("starts") or {}})
        return "ok", ""
    output = failure_output(log.read_text(encoding="utf-8", errors="replace"))
    state["failed"] = tree
    if blocks >= MAX_BLOCKS:
        state["blocks"] = blocks
        _save_state(state_path, state)
        return "warn", (
            f"The fast checks still fail in {checkout} after {MAX_BLOCKS} rounds of fixes. "
            f"See {log}."
        )
    state["blocks"] = blocks + 1
    _save_state(state_path, state)
    return "block", (
        f"scripts/check.sh --static fails in {checkout}. Fix the cause (do not skip, mark or loosen a "
        "test to get a pass; a test that is itself wrong may be corrected, with the reason "
        "stated), then finish. If the failure is not caused by your change, say so and stop.\n"
        f"What failed (full log: {log}):\n{output}"
    )


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except ValueError:
        event = {}
    if os.environ.get("CLAUDE_CODE_REMOTE") == "true":
        return 0
    if os.environ.get("SYNTHDATA_SKIP_STOP_CHECK") == "1":
        return 0
    project_dir = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ".")
    session = str(event.get("session_id") or "")
    if "--session-start" in sys.argv[1:]:
        for checkout in candidate_checkouts(project_dir):
            record_session_start(checkout, session)
        return 0
    new_turn = not event.get("stop_hook_active", False)
    warnings = []
    for checkout in candidate_checkouts(project_dir):
        outcome, message = review(checkout, new_turn, session=session)
        if outcome == "block":
            print(json.dumps({"decision": "block", "reason": message}))
            return 0
        if outcome == "warn":
            warnings.append(message)
    if warnings:
        print(json.dumps({"systemMessage": "\n".join(warnings)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
