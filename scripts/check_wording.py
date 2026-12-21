"""Fail when wording or files the repository rules forbid are present.

AGENTS.md ("Rules") says the repository must never say where the target
dataset comes from, and must never hold the scripts that build the simulated
data. This script makes both rules a check instead of a habit:

* **Wording**: every tracked or new text file, every path, and (on request)
  commit messages and pull request text are searched, ignoring case, for the
  terms in ``PUBLIC_TERMS``.
* **Files**: no tracked or new path may match ``FORBIDDEN_PATHS``.

The terms are stored in pieces so this file, its tests and the workflow that
runs it pass their own check. Never write a term out in full here.

A machine can add private terms (for example names that would give away the
dataset's structure) in ``.repo-rules-local.txt`` at the repository root, one
case-insensitive regular expression per line, ``#`` for comments. That file is
git-ignored: the terms themselves must not be published either.

Why custom code: codespell, typos and pre-commit's ``pygrep`` hooks all need
the forbidden term written out in a tracked file, which is what the rule
forbids. The logic is a regex search; ``tests/unit/test_check_wording.py``
checks it against planted text.

Usage::

    python scripts/check_wording.py                       # files and paths
    python scripts/check_wording.py --commits A..B        # + commit messages
    python scripts/check_wording.py --env PR_TITLE        # + text in a variable
    python scripts/check_wording.py --message-file FILE   # one commit message
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_TERMS_FILE = ".repo-rules-local.txt"

# (label shown in the report, pattern). The term is joined from pieces at run
# time to keep it out of this file (a formatter merges adjacent literals).
PUBLIC_TERMS: tuple[tuple[str, str], ...] = (
    ("origin of the target dataset", "".join(["compet", "ition"])),
)

# Paths that must never be committed: builders of the simulated data and the
# local folder they live in.
FORBIDDEN_PATHS: tuple[tuple[str, str], ...] = (
    ("simulated-data build script", r"(^|/)build_sim[^/]*$"),
    ("simulated-data folder", r"(^|/)data/simulated/"),
)


@dataclass(frozen=True)
class Finding:
    """One place where a rule is broken. The matched text is never stored."""

    where: str
    label: str

    def __str__(self) -> str:
        return f"{self.where}: {self.label}"


def compile_terms(terms: Iterable[tuple[str, str]]) -> list[tuple[str, re.Pattern[str]]]:
    """Compile (label, pattern) pairs, ignoring case."""
    return [(label, re.compile(pattern, re.IGNORECASE)) for label, pattern in terms]


def _main_clone(root: Path) -> Path | None:
    """The repository's main clone when ``root`` is one of its worktrees."""
    try:
        common = _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return Path(common).parent if common else None


def load_local_terms(root: Path) -> list[tuple[str, str]]:
    """Read the machine's private terms; none when the file is absent.

    The file is git-ignored, so a worktree does not have its own copy: the
    main clone's file is read as well.
    """
    folders = [root]
    main = _main_clone(root)
    if main is not None and main.resolve() != root.resolve():
        folders.append(main)
    terms = []
    for folder in folders:
        path = folder / LOCAL_TERMS_FILE
        if not path.is_file():
            continue
        for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if line and not line.startswith("#"):
                terms.append((f"local term on line {number} of {LOCAL_TERMS_FILE}", line))
    return terms


def scan_text(text: str, where: str, terms: Sequence[tuple[str, re.Pattern[str]]]) -> list[Finding]:
    """Findings for every line of ``text`` that holds a term."""
    findings = []
    for number, line in enumerate(text.splitlines(), start=1):
        for label, pattern in terms:
            if pattern.search(line):
                findings.append(Finding(f"{where}:{number}", f"forbidden wording ({label})"))
    return findings


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    )
    return result.stdout


def list_files(root: Path) -> list[str]:
    """Tracked files plus new files git does not ignore, as repository paths."""
    out = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    return sorted({name for name in out.split("\0") if name})


def scan_files(
    root: Path, names: Iterable[str], terms: Sequence[tuple[str, re.Pattern[str]]]
) -> list[Finding]:
    """Check each path's name and, for regular files, its contents."""
    path_rules = compile_terms(FORBIDDEN_PATHS)
    findings = []
    for name in names:
        for label, pattern in path_rules:
            if pattern.search(name):
                findings.append(Finding(name, f"forbidden file ({label})"))
        for label, pattern in terms:
            if pattern.search(name):
                findings.append(Finding(name, f"forbidden wording in the path ({label})"))
        path = root / name
        # Submodules are listed as directories and deleted files are gone;
        # neither has contents of this repository to read.
        if path.is_symlink() or not path.is_file():
            continue
        # Every file is read, binary ones included: undecodable bytes are
        # replaced, so an ASCII term inside any file is still found.
        text = path.read_bytes().decode("utf-8", errors="replace")
        findings.extend(scan_text(text, name, terms))
    return findings


def scan_commits(
    root: Path, revision_range: str, terms: Sequence[tuple[str, re.Pattern[str]]]
) -> list[Finding]:
    """Check the messages of every commit in ``revision_range``."""
    findings = []
    out = _git(root, "log", "--format=%H%x00%B%x01", revision_range)
    for entry in out.split("\x01"):
        sha, _, message = entry.strip("\n").partition("\0")
        if sha:
            findings.extend(scan_text(message, f"commit {sha[:10]} message", terms))
    return findings


def scan_message_file(path: Path, terms: Sequence[tuple[str, re.Pattern[str]]]) -> list[Finding]:
    """Check a commit message file.

    Lines starting with ``#`` are checked too: git removes them only when the
    message was written in an editor, not when it came from ``-m`` or ``-F``.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    return scan_text(text, "commit message", terms)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--files", action="store_true", help="check files and paths (default with no other option)"
    )
    parser.add_argument(
        "--commits", metavar="RANGE", help="also check commit messages in this git range"
    )
    parser.add_argument(
        "--env", metavar="VAR", action="append", default=[], help="also check the text in VAR"
    )
    parser.add_argument("--message-file", metavar="FILE", help="check one commit message file")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    terms = compile_terms([*PUBLIC_TERMS, *load_local_terms(root)])
    findings: list[Finding] = []
    if args.files or not (args.commits or args.env or args.message_file):
        findings.extend(scan_files(root, list_files(root), terms))
    if args.commits:
        findings.extend(scan_commits(root, args.commits, terms))
    for variable in args.env:
        findings.extend(scan_text(os.environ.get(variable, ""), f"${variable}", terms))
    if args.message_file:
        findings.extend(scan_message_file(Path(args.message_file), terms))

    if not findings:
        return 0
    for finding in findings:
        print(finding, file=sys.stderr)
    print(
        f"{len(findings)} problem(s). See the Rules section of AGENTS.md: reword, or remove the "
        "file. A commit message cannot be fixed afterwards without rewriting history, "
        "so fix it before pushing.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
