"""The wording and forbidden-file check (scripts/check_wording.py).

The forbidden term is assembled from pieces here too, so this file passes the
check it tests.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import check_wording as cw

TERM = "compet" + "ition"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """An empty git repository with one clean committed file."""

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "README.md").write_text("A simulated clinical dataset.\n")
    git("add", "README.md")
    git("commit", "-q", "-m", "docs: add readme")
    return tmp_path


def _commit(repo: Path, message: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", message],
        check=True,
        capture_output=True,
    )


def test_the_source_never_spells_the_term_out() -> None:
    for path in (Path(cw.__file__), Path(__file__)):
        assert TERM not in path.read_text(encoding="utf-8").lower()


def test_clean_repository_passes(repo: Path) -> None:
    assert cw.main(["--root", str(repo)]) == 0


@pytest.mark.parametrize("text", [TERM, TERM.upper(), TERM.capitalize() + "s", f"pre{TERM}post"])
def test_term_in_a_tracked_file_fails_in_any_case(
    repo: Path, text: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "README.md").write_text(f"line one\nfrom the {text}\n")
    assert cw.main(["--root", str(repo)]) == 1
    err = capsys.readouterr().err
    assert "README.md:2" in err
    # The report names the place, never the text it found.
    assert TERM not in err.lower()


def test_term_in_a_new_untracked_file_fails_but_ignored_files_are_skipped(repo: Path) -> None:
    (repo / ".gitignore").write_text("data/\n")
    (repo / "data").mkdir()
    (repo / "data" / "notes.txt").write_text(TERM)
    assert cw.main(["--root", str(repo)]) == 0
    (repo / "notes.txt").write_text(TERM)
    assert cw.main(["--root", str(repo)]) == 1


def test_term_in_a_binary_file_or_a_path_fails(repo: Path) -> None:
    (repo / "blob.bin").write_bytes(b"\xff\xfe\x00" + TERM.encode() + b"\x00\xff")
    assert cw.main(["--root", str(repo)]) == 1
    (repo / "blob.bin").unlink()
    (repo / f"{TERM}_notes.md").write_text("nothing here\n")
    assert cw.main(["--root", str(repo)]) == 1


def test_similar_words_pass(repo: Path) -> None:
    (repo / "README.md").write_text("competing risks, competitive baselines, a competitor\n")
    assert cw.main(["--root", str(repo)]) == 0


@pytest.mark.parametrize(
    ("name", "forbidden"),
    [
        ("scripts/build_sim_v9.py", True),
        ("build_sim.py", True),
        ("data/simulated/readme.txt", True),
        ("scripts/rebuild_simple.py", False),
        ("configs/config_sim.yaml", False),
    ],
)
def test_simulated_data_builders_are_forbidden_files(
    repo: Path, name: str, forbidden: bool
) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x = 1\n")
    assert cw.main(["--root", str(repo)]) == (1 if forbidden else 0)


def test_commit_messages_in_a_range_are_checked(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _commit(repo, "fix: tidy")
    assert cw.main(["--root", str(repo), "--commits", "HEAD~1..HEAD"]) == 0
    _commit(repo, f"feat: something\n\nBody mentions the {TERM}.")
    assert cw.main(["--root", str(repo), "--commits", "HEAD~1..HEAD"]) == 1
    assert "message:3" in capsys.readouterr().err
    # The earlier, clean commit alone still passes.
    assert cw.main(["--root", str(repo), "--commits", "HEAD~2..HEAD~1"]) == 0


def test_commits_option_does_not_also_scan_files_unless_asked(repo: Path) -> None:
    (repo / "notes.txt").write_text(TERM)
    _commit(repo, "fix: tidy")
    assert cw.main(["--root", str(repo), "--commits", "HEAD~1..HEAD"]) == 0
    assert cw.main(["--root", str(repo), "--files", "--commits", "HEAD~1..HEAD"]) == 1


def test_environment_text_is_checked(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PR_TITLE", "feat: new metric")
    monkeypatch.setenv("PR_BODY", f"Results for the {TERM} data")
    monkeypatch.delenv("PR_MISSING", raising=False)
    assert cw.main(["--root", str(repo), "--env", "PR_TITLE", "--env", "PR_MISSING"]) == 0
    assert cw.main(["--root", str(repo), "--env", "PR_TITLE", "--env", "PR_BODY"]) == 1


def test_commit_message_file_is_checked_on_every_line(repo: Path, tmp_path: Path) -> None:
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text("fix: tidy\n\n# Please enter the commit message\n")
    assert cw.main(["--root", str(repo), "--message-file", str(message)]) == 0
    message.write_text(f"fix: {TERM} tidy\n")
    assert cw.main(["--root", str(repo), "--message-file", str(message)]) == 1
    # git keeps a line starting with # when the message comes from -m.
    message.write_text(f"fix: tidy\n\n#12 {TERM} data\n")
    assert cw.main(["--root", str(repo), "--message-file", str(message)]) == 1


def test_local_terms_file_adds_private_patterns(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / ".gitignore").write_text(f"{cw.LOCAL_TERMS_FILE}\n")
    (repo / "README.md").write_text("the column secret_score is ordinal\n")
    assert cw.main(["--root", str(repo)]) == 0
    (repo / cw.LOCAL_TERMS_FILE).write_text("# private names\n\nsecret_[a-z]+\n")
    assert cw.main(["--root", str(repo)]) == 1
    err = capsys.readouterr().err
    assert "README.md:1" in err
    assert "secret" not in err


def test_local_terms_of_the_main_clone_apply_in_its_worktrees(repo: Path, tmp_path: Path) -> None:
    (repo / ".gitignore").write_text(f"{cw.LOCAL_TERMS_FILE}\n")
    (repo / cw.LOCAL_TERMS_FILE).write_text("secret_[a-z]+\n")
    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", str(worktree), "-b", "session"],
        check=True,
        capture_output=True,
    )
    assert not (worktree / cw.LOCAL_TERMS_FILE).exists()
    assert cw.main(["--root", str(worktree)]) == 0
    (worktree / "README.md").write_text("the column secret_score is ordinal\n")
    assert cw.main(["--root", str(worktree)]) == 1


def test_this_repository_passes() -> None:
    """The real repository holds no forbidden wording or file."""
    assert cw.main([]) == 0
