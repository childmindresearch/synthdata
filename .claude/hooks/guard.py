"""PreToolUse hook: refuse the actions the repository rules call "never".

Claude Code runs this before every Bash, Edit, Write and NotebookEdit call
(see ``.claude/settings.json``) with the call as JSON on stdin. It answers on
stdout with a decision (deny or ask) or with nothing, which leaves the call to
the normal permission flow.

Refused commands (AGENTS.md, "Rules" and "Guardrails"):

* a forced push in any spelling (``--force``, ``-f``, ``--force-with-lease``,
  a ``+refspec``),
* any push that names ``feat/final-release-evaluation`` or is made while that
  branch is checked out,
* ``git reset --hard``,
* merging a pull request (``gh pr merge``, or the merge call of ``gh api``).

Guarded files, in any checkout or worktree of this repository:

* refused: the agent settings, hooks and skills, the CI workflows and
  CODEOWNERS, the check scripts, the pre-commit config, the review rules and
  the golden references (re-record those with the documented command),
* asks the person first: everything else under ``tests/``.

Both file rules also apply to shell commands that plainly write a file
(a redirection, ``sed -i``, ``tee``, ``mv``, ``rm``, ``cp``,
``git checkout -- path``).

Why this exists next to the deny rules in the settings file: a deny rule
matches the command text from its start, so ``git -C . push --force`` or
``bash -c "git push -f"`` passes it, and a path rule is anchored at the folder
the session started in, so it does not cover the main clone when the session
runs in a worktree. This hook reads the command word by word and resolves each
file to its own checkout. It is still a guard against mistakes, not a security
boundary: a command can be hidden from it (inside a script file or a shell
variable, for example), and it does not follow ``cd``.

Standard library only, so it runs before the project environment exists.
``tests/unit/test_agent_hooks.py`` checks the decisions.
"""

from __future__ import annotations

import fnmatch
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

FROZEN_BRANCH = "feat/final-release-evaluation"

# Repository paths (fnmatch patterns, ``*`` also crosses ``/``) agents may not edit.
DENY_PATHS = (
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".claude/hooks/*",
    ".claude/skills/*",
    ".github/*",
    ".pre-commit-config.yaml",
    "REVIEW.md",
    "scripts/check.sh",
    "scripts/check_wording.py",
    "tests/integration/fixtures/golden/*",
)
# Paths whose edits need the person's approval each time.
ASK_PATHS = ("tests/*",)

# Words that can stand in front of the program that really runs.
_PREFIX_WORDS = {
    "command", "builtin", "exec", "nohup", "time", "nice", "stdbuf", "sudo", "env", "timeout",
    "xargs", "setsid", "ionice", "flock", "watch",
    "if", "then", "else", "elif", "do", "while", "until", "{", "!",
}  # fmt: skip
_SHELLS = {"sh", "bash", "zsh", "dash"}
_CHECKED_PROGRAMS = {"git", "gh", "eval"} | _SHELLS
# git options that take their value as the next word.
_GIT_VALUE_OPTIONS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}
_SEPARATORS = set("();|&\n")
# Programs that change the files named on their command line.
_FILE_WRITERS = {"tee", "mv", "rm", "truncate", "touch"}
# Programs that write only their last argument.
_DESTINATION_WRITERS = {"cp", "install", "ln"}
_MERGE_REASON = "Merging a pull request is the maintainer's step, not an agent's."


def _strip_heredocs(command: str) -> str:
    """Drop the bodies of here-documents: they are text, not commands.

    A body fed to a shell (``bash <<EOF``) is a script and is kept. A ``<<``
    with no closing line (a here-string, a bit shift) drops nothing.
    """
    command = re.sub(r"\\\n", " ", command)  # a line continued with a backslash
    lines = command.split("\n")
    kept: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        kept.append(line)
        index += 1
        for match in re.finditer(r"(?<!<)<<(?!<)-?\s*['\"]?([A-Za-z_][\w-]*)['\"]?", line):
            closing = next(
                (n for n in range(index, len(lines)) if lines[n].strip() == match.group(1)), None
            )
            if closing is None:
                continue
            feeds_shell = re.search(r"(^|[\s;|&(/])(bash|sh|zsh|dash)\b[^|;&]*<<", line)
            if feeds_shell:
                kept.extend(lines[index:closing])
            index = closing + 1
    return "\n".join(kept)


def _basename(word: str) -> str:
    return word.rsplit("/", 1)[-1]


def split_commands(command: str) -> list[list[str]]:
    """Split a shell command line into the word lists of its simple commands.

    Quotes are honoured, so words inside a quoted string (a commit message
    that mentions a forbidden command) stay one argument. Raises ValueError
    when the quotes do not balance.
    """
    # `2>&1` and `&>` are redirections, not the `&` that separates commands.
    command = re.sub(r"\d*[<>]&\d*-?|&>>?", " ", command)
    lexer = shlex.shlex(command, posix=True, punctuation_chars="();|&\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    commands: list[list[str]] = [[]]
    for token in lexer:
        if token and set(token) <= _SEPARATORS:
            commands.append([])
        else:
            commands[-1].append(token)
    return [words for words in commands if words]


def _split_loosely(command: str) -> list[list[str]]:
    """Fallback for text whose quotes do not balance: split on separators and blanks."""
    chunks = re.split(r"[();|&\n]+", command)
    return [[w.strip("'\"") for w in chunk.split()] for chunk in chunks if chunk.strip()]


def _strip_prefixes(words: list[str]) -> list[str]:
    """Drop leading ``VAR=value`` words, shell keywords and wrappers.

    After a wrapper such as ``env -u X`` or ``nice -n 10`` the options and
    their values are skipped by moving on to the next program this guard
    checks; a command with none is of no interest here.
    """
    words = list(words)
    while words:
        head = words[0]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", head):
            words = words[1:]
        elif _basename(head) in _PREFIX_WORDS:
            index = 1
            while index < len(words) and _basename(words[index]) not in _CHECKED_PROGRAMS:
                index += 1
            if index == len(words):
                # No checked program follows: keep what the wrapper runs, for
                # the file rules (`sudo rm ...`, `timeout 5 rm ...`).
                rest = words[1:]
                for position, word in enumerate(rest):
                    if _basename(word) in _FILE_WRITERS | _DESTINATION_WRITERS | {"sed", "dd"}:
                        return rest[position:]
                return [w for w in rest if not w.startswith("-")]
            words = words[index:]
        else:
            break
    return words


def _git_parts(words: list[str]) -> tuple[str, list[str], str | None]:
    """git's subcommand, its arguments and the ``-C`` folder, skipping global options."""
    rest = words[1:]
    folder = None
    while rest and rest[0].startswith("-"):
        if rest[0] == "-C" and len(rest) > 1:
            folder = rest[1]
        rest = rest[2:] if rest[0] in _GIT_VALUE_OPTIONS else rest[1:]
    return (rest[0], rest[1:], folder) if rest else ("", [], folder)


def _current_branch(cwd: str | None) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd or None,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def _check_git(words: list[str], cwd: str | None, frozen_checked_out: bool) -> str | None:
    subcommand, args, folder = _git_parts(words)
    if subcommand == "push":
        for arg in args:
            forced = (
                arg in {"--force", "--mirror"}
                or arg.startswith("--force-with-lease")
                or re.fullmatch(r"-[A-Za-z]*f[A-Za-z]*", arg) is not None
                or arg.startswith("+")
            )
            if forced:
                return "Forced pushes are never allowed here: merge instead of rewriting history."
            if FROZEN_BRANCH in arg:
                return f"{FROZEN_BRANCH} is a frozen reference branch and is never pushed to."
        where = str(Path(cwd or ".") / folder) if folder else cwd
        if frozen_checked_out or _current_branch(where) == FROZEN_BRANCH:
            return f"{FROZEN_BRANCH} is checked out; it is a frozen reference and is never pushed."
    if subcommand == "reset" and "--hard" in args:
        return (
            "git reset --hard discards work that may not be saved anywhere else. "
            "Use git stash, or git restore on the files you mean."
        )
    return None


def _check_gh(words: list[str]) -> str | None:
    args = [word for word in words[1:] if not word.startswith("-")]
    # `merge` within two words of `pr` allows for an option value in between
    # (`gh pr --repo o/r merge 12`).
    if "pr" in args and "merge" in args[args.index("pr") + 1 :][:2]:
        return _MERGE_REASON
    if "api" in args:
        joined = " ".join(words[1:])
        if re.search(r"mergePullRequest|enablePullRequestAutoMerge", joined):
            return _MERGE_REASON
        writes = re.search(r"(-X\s*|--method[ =])(PUT|POST)", joined, re.IGNORECASE)
        if writes and re.search(r"pulls/[^/\s]+/merge\b", joined):
            return _MERGE_REASON
    return None


def _shell_script(words: list[str]) -> str | None:
    """The command string of ``bash -c '...'`` (also ``-lc``, ``-ce``), if any."""
    for index, word in enumerate(words[1:-1], start=1):
        if re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", word):
            return words[index + 1]
    return None


def written_paths(command: str, _depth: int = 0) -> list[str]:
    """Paths a command line plainly writes: redirection targets and the
    arguments of ``sed -i``, ``tee``, ``mv``, ``rm``, ``cp`` and the like, and
    of ``git checkout/restore/rm/mv``. Other ways of writing a file (a script,
    an editor) are not seen; the Edit rules in the settings file and review
    cover those.
    """
    text = _strip_heredocs(command)

    def mask(match: re.Match[str]) -> str:
        # A quoted string is text, unless it is the target of a redirection.
        before = text[: match.start()].rstrip()
        return match.group(0) if before.endswith(">") else " "

    visible = re.sub(r"'[^']*'|\"[^\"]*\"", mask, text)
    target = r"(?<![<>\d])\d?>>?\|?\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s;|&()<>'\"]+))"
    paths = [next(g for g in m.groups() if g) for m in re.finditer(target, visible)]
    try:
        commands = split_commands(text)
    except ValueError:
        commands = _split_loosely(text)
    for raw in commands:
        words = _strip_prefixes(raw)
        if not words:
            continue
        program = _basename(words[0])
        args = [w for w in words[1:] if not w.startswith("-")]
        if program in _FILE_WRITERS:
            paths.extend(args)
        elif program in _DESTINATION_WRITERS:
            paths.extend(args[-1:])
        elif program == "dd":
            paths.extend(w[3:] for w in words[1:] if w.startswith("of="))
        elif program == "sed" and any(re.match(r"-[a-zA-Z]*i|--in-place", w) for w in words[1:]):
            paths.extend(args[1:])
        elif program == "git":
            subcommand, git_args, _ = _git_parts(words)
            if subcommand in {"checkout", "restore", "rm", "mv"}:
                paths.extend(w for w in git_args if not w.startswith("-"))
        elif program in _SHELLS and _depth < 3:
            script = _shell_script(words)
            if script:
                paths.extend(written_paths(script, _depth + 1))
        elif program == "eval" and _depth < 3:
            paths.extend(written_paths(" ".join(words[1:]), _depth + 1))
    return paths


def check_command(command: str, cwd: str | None = None, _depth: int = 0) -> str | None:
    """Reason to refuse ``command``, or None when nothing in it is forbidden."""
    command = _strip_heredocs(command)
    if _depth < 3:
        # $(...) and `...` run a command even inside double quotes, where the
        # word splitter below keeps them as part of one argument. Inside
        # single quotes they are plain text.
        outside_single_quotes = re.sub(r"'[^']*'", " ", command)
        for inner in re.findall(r"\$\(([^()]*)\)|`([^`]*)`", outside_single_quotes):
            reason = check_command(inner[0] or inner[1], cwd, _depth + 1)
            if reason:
                return reason
    try:
        commands = split_commands(command)
    except ValueError:
        # Unbalanced quotes (an apostrophe in a comment, say): read the text
        # loosely instead of letting everything through.
        commands = _split_loosely(command)
    frozen_checked_out = False
    for raw in commands:
        words = _strip_prefixes(raw)
        if not words:
            continue
        program = _basename(words[0])
        reason = None
        if program == "git":
            subcommand, args, _ = _git_parts(words)
            if subcommand in {"checkout", "switch"} and FROZEN_BRANCH in args:
                frozen_checked_out = True
            reason = _check_git(words, cwd, frozen_checked_out)
        elif program == "gh":
            reason = _check_gh(words)
        elif program in _SHELLS and _depth < 3:
            script = _shell_script(words)
            if script:
                reason = check_command(script, cwd, _depth + 1)
        elif program == "eval" and _depth < 3:
            reason = check_command(" ".join(words[1:]), cwd, _depth + 1)
        if reason:
            return reason
    return None


def _toplevel(path: Path) -> Path | None:
    """The checkout that holds ``path``: the nearest parent with a ``.git`` entry."""
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _common_dir(checkout: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def classify_path(relative: str) -> str | None:
    """ "deny", "ask" or None for a path relative to the repository root.

    Case is ignored, because macOS file systems ignore it too. A folder counts
    like the guarded files in or below it (``rm -r tests``, ``mv .claude x``).
    """
    lowered = relative.lower().strip("/")
    if lowered in {"", "."}:
        return "deny"

    def matches(patterns: tuple[str, ...]) -> bool:
        return any(
            fnmatch.fnmatchcase(lowered, pattern.lower())
            or pattern.lower().startswith(lowered + "/")
            for pattern in patterns
        )

    if matches(DENY_PATHS):
        return "deny"
    # Caches pytest and Python write next to the tests are not tests.
    if {"__pycache__", ".pytest_cache"} & set(lowered.split("/")):
        return None
    return "ask" if matches(ASK_PATHS) else None


def check_path(
    file_path: str, own_checkout: Path, cwd: str | None = None
) -> tuple[str, str] | None:
    """Decision and reason for editing ``file_path``, or None when it is not guarded.

    Only files in a checkout or worktree of this repository are guarded.
    """
    try:
        path = Path(file_path.replace("\\", "/")).expanduser()
        path = (path if path.is_absolute() else Path(cwd or Path.cwd()) / path).resolve()
    except (OSError, RuntimeError, ValueError):
        # Not a path this machine can resolve (`~nouser/x`): nothing to guard.
        return None
    checkout = _toplevel(path)
    if checkout is None:
        return None
    if checkout != own_checkout:
        common = _common_dir(checkout)
        if not common or common != _common_dir(own_checkout):
            return None
    relative = path.relative_to(checkout).as_posix()
    decision = classify_path(relative)
    if decision == "deny":
        return decision, (
            f"{relative} is one of the files that check agents' work (settings, hooks, CI, "
            "check scripts, golden references), so agents do not edit it. Describe the change "
            "you need and let the maintainer make it; re-record golden references with the "
            "command in tests/integration/README.md."
        )
    if decision == "ask":
        return decision, (
            f"{relative} is a test. Tests are only changed with the maintainer's approval, so "
            "a failing test is never loosened to make it pass."
        )
    return None


def decide(event: dict, own_checkout: Path) -> tuple[str, str] | None:
    """Decision and reason for one PreToolUse event, or None."""
    tool = event.get("tool_name", "")
    tool_input = event.get("tool_input") or {}
    if tool == "Bash":
        command = str(tool_input.get("command", ""))
        cwd = event.get("cwd")
        reason = check_command(command, cwd)
        if reason:
            return "deny", reason
        results = [check_path(path, own_checkout, cwd) for path in written_paths(command)]
        found = [result for result in results if result]
        # The strictest answer wins: a refusal before a question.
        return min(found, key=lambda result: result[0] != "deny") if found else None
    if tool in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
        target = tool_input.get("file_path") or tool_input.get("notebook_path")
        return check_path(str(target), own_checkout) if target else None
    return None


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except ValueError:
        return 0
    try:
        result = decide(event, Path(__file__).resolve().parents[2])
    except Exception as error:  # noqa: BLE001 - a broken guard must not wave calls through
        result = ("ask", f"The guard hook failed on this call ({error!r}); approve it by hand.")
    if result:
        decision, reason = result
        answer = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": decision,
                "permissionDecisionReason": reason,
            }
        }
        print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
