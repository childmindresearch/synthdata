"""Claude Code hooks in .claude/hooks: the command and file guard, the Stop check."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOKS = REPO_ROOT / ".claude" / "hooks"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"agent_hook_{name}", HOOKS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


guard = _load("guard")
stop_check = _load("stop_check")

FROZEN = guard.FROZEN_BRANCH


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A small repository shaped like this one, with a commit on ``main``."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "scripts").mkdir()
    (root / "scripts" / "check.sh").write_text("exit 0\n")
    (root / "module.py").write_text("x = 1\n")
    (root / ".gitignore").write_text(".venv/\n.claude/worktrees/\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    _git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    return root


# --- commands -----------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "git push --force",
        "git push -f origin main",
        "git push origin main --force-with-lease",
        "git push --force-with-lease=main origin main",
        "git push -uf origin topic",
        "git push origin +main",
        "git push origin +HEAD:main",
        "git -C /work/synthdata push --force origin topic",
        "git -c push.default=current push -f",
        "/usr/bin/git push --force",
        "cd /work/synthdata && git push --force",
        "git fetch origin; git push -f",
        "git status\ngit push --force",
        'echo "$(git push --force)"',
        "FOO=bar git push --force",
        "timeout 60 git push --force",
        "bash -c 'git push --force'",
        'sh -c "cd x && git push -f origin y"',
        f"git push origin {FROZEN}",
        f"git push origin HEAD:{FROZEN}",
        f"git push origin :{FROZEN}",
        f"git push origin --delete {FROZEN}",
        f"git push origin HEAD:refs/heads/{FROZEN}",
        "git reset --hard",
        "git reset --hard HEAD~1",
        "git reset HEAD~1 --hard",
        "git -C sub reset --hard origin/main",
        "gh pr merge 12",
        "gh pr merge --squash 12",
        "gh -R childmindresearch/synthdata pr merge 12",
        "gh api -X PUT repos/o/r/pulls/12/merge",
        "gh api repos/o/r/pulls/12/merge --method PUT -f merge_method=merge",
        'gh api -X PUT "repos/o/r/pulls/$PR/merge"',
        "gh api graphql -f query='mutation{mergePullRequest(input:{})}'",
        "bash -lc 'git push --force'",
        "sh -ec 'git push -f'",
        "if true; then git push --force; fi",
        "{ git push -f; }",
        "! git push -f",
        "for r in a b; do git push -f $r; done",
        "echo x | xargs git push -f",
        "env -u FOO git push -f",
        "nice -n 10 git push -f",
        "sudo -u bob git reset --hard",
        "git push --mirror",
        "git push origin main 2>&1 --force",
        "echo hi # don't\ngit push --force",
        "cat <<EOF\nit's\nEOF\ngit -C . push --force",
        'git commit -m "see `git reset --hard`"',
        f"git checkout {FROZEN} && git commit -am x && git push",
        f"git switch {FROZEN}; git push",
        "cat <<< hello\ngit push --force",
        'jq . <<< "abc"\ngit reset --hard',
        "echo $((1 << bits))\ngit reset --hard HEAD~1",
        "bash <<EOF\ngit push --force\nEOF",
        "git push origin topic \\\n  --force",
        "git reset \\\n  --hard HEAD~1",
        "gh pr \\\n merge 12",
        "bash -ce 'git push -f'",
        "gh pr --repo o/r merge 12",
        'gh api graphql -f query="mutation{enablePullRequestAutoMerge(input:{})}"',
    ],
)
def test_forbidden_commands_are_refused(command: str) -> None:
    assert guard.check_command(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "git push",
        "git push -u origin topic",
        "git push origin topic --follow-tags",
        "git push fork topic",
        "git reset HEAD~1",
        "git reset --soft HEAD~1",
        "git reset -- file.py",
        "git commit -m 'never run git push --force or git reset --hard'",
        'git commit -m "docs: say gh pr merge is the maintainer\'s step"',
        "echo 'git push --force'",
        "grep -rn 'reset --hard' docs",
        "gh pr view 12",
        "gh pr create --draft --title x",
        "gh api repos/o/r/pulls/12/merge",
        "gh api repos/o/r/pulls/12",
        "git log --oneline -5 | head",
        "uv run pytest -q 2>&1 | tail -5",
        "git stash && git pull --ff-only",
        "echo 'unbalanced",
        "git commit -m 'never run `git reset --hard` here'",
        "git commit -m 'never $(git push --force)'",
        "cat > notes.md <<'EOF'\ngit reset --hard\ngit push --force\nEOF",
        "gh pr create --body \"$(cat <<'EOF'\nDo not `git reset --hard`.\ngit push --force is refused\nEOF\n)\"",
        "git push origin main 2>&1 | tail -2",
        "if git diff --quiet; then git push; fi",
        "env FOO=1 nice -n 5 uv run pytest",
        "git checkout main && git push",
        "",
    ],
)
def test_ordinary_commands_pass(command: str) -> None:
    assert guard.check_command(command) is None


def test_push_from_a_folder_named_with_dash_c_reads_that_folder(repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "frozen"
    _git(repo, "worktree", "add", "-q", str(other), "-b", FROZEN)
    assert guard.check_command(f"git -C {other} push", str(repo)) is not None
    assert guard.check_command(f"git -C {repo} push", str(other)) is None


def test_plain_push_is_refused_while_the_frozen_branch_is_checked_out(repo: Path) -> None:
    assert guard.check_command("git push", str(repo)) is None
    _git(repo, "checkout", "-q", "-b", FROZEN)
    assert guard.check_command("git push", str(repo)) is not None
    assert guard.check_command("git push origin HEAD", str(repo)) is not None
    assert guard.check_command("git status", str(repo)) is None


# --- files --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        (".claude/settings.json", "deny"),
        (".claude/settings.local.json", "deny"),
        (".claude/hooks/guard.py", "deny"),
        (".claude/hooks/new_hook.py", "deny"),
        (".claude/skills/verify/SKILL.md", "deny"),
        (".github/workflows/ci.yml", "deny"),
        (".github/CODEOWNERS", "deny"),
        (".pre-commit-config.yaml", "deny"),
        ("REVIEW.md", "deny"),
        ("scripts/check.sh", "deny"),
        ("scripts/check_wording.py", "deny"),
        ("tests/integration/fixtures/golden/baseline_run_linux_cuda.csv", "deny"),
        ("tests/unit/test_tstr.py", "ask"),
        ("tests/conftest.py", "ask"),
        ("tests/integration/fixtures/clinic.csv", "ask"),
        ("synthdata/config.py", None),
        ("scripts/run_pipeline.py", None),
        ("docs/verification.md", None),
        ("AGENTS.md", None),
        ("synthdata/tests_helper.py", None),
        ("docs/REVIEW.md", None),
    ],
)
def test_guarded_paths(relative: str, expected: str | None) -> None:
    assert guard.classify_path(relative) == expected


def test_files_are_guarded_in_the_checkout_and_in_its_worktrees(repo: Path, tmp_path: Path) -> None:
    worktree = repo / ".claude" / "worktrees" / "session"
    _git(repo, "worktree", "add", "-q", str(worktree), "-b", "session")
    # The hook runs from the worktree; the edit lands in the main clone.
    for own, other in ((worktree, repo), (repo, worktree)):
        assert guard.check_path(str(other / "tests" / "unit" / "test_x.py"), own)[0] == "ask"
        assert guard.check_path(str(other / ".github" / "workflows" / "ci.yml"), own)[0] == "deny"
        assert guard.check_path(str(own / "scripts" / "check.sh"), own)[0] == "deny"
        assert guard.check_path(str(other / "synthdata" / "data.py"), own) is None
    # A file in the worktree is judged by its path inside the worktree, not by
    # the .claude/worktrees folder it sits in.
    assert guard.check_path(str(worktree / "synthdata" / "data.py"), repo) is None


def test_guarded_paths_ignore_case_and_caches() -> None:
    assert guard.classify_path("TESTS/unit/test_x.py") == "ask"
    assert guard.classify_path(".GitHub/workflows/ci.yml") == "deny"
    # The folder holds the golden references, which are refused.
    assert guard.classify_path("tests") == "deny"
    assert guard.classify_path("tests/unit") == "ask"
    assert guard.classify_path(".github/") == "deny"
    assert guard.classify_path("tests/unit/__pycache__") is None
    assert guard.classify_path("tests/.pytest_cache/x") is None
    assert guard.classify_path(".claude/skills/__pycache__/SKILL.md") == "deny"
    assert guard.classify_path(".claude") == "deny"
    assert guard.classify_path("tests/integration") == "deny"
    assert guard.classify_path("synthdata") is None


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("sed -i 's/assert x == 1/assert x/' tests/unit/test_tstr.py", "ask"),
        ("sed -i.bak -e s/a/b/ tests/unit/test_tstr.py", "ask"),
        ("git checkout main -- tests/", "deny"),
        ("git restore --source=main tests/unit/test_tstr.py", "ask"),
        ("rm tests/unit/test_tstr.py", "ask"),
        ("mv tests/unit/test_tstr.py /tmp/", "ask"),
        ("echo x >> tests/unit/test_tstr.py", "ask"),
        ("echo '{}' > .claude/settings.json", "deny"),
        ("echo x | tee .github/workflows/ci.yml", "deny"),
        ("cd . && sudo rm -f scripts/check.sh", "deny"),
        ("rm tests/unit/test_tstr.py .claude/hooks/guard.py", "deny"),
        ("git rm REVIEW.md", "deny"),
        ("truncate -s 0 tests/integration/fixtures/golden/baseline_run_linux_cpu.csv", "deny"),
        ('echo x > ".claude/settings.json"', "deny"),
        ("echo x > 'tests/unit/test_a.py'", "ask"),
        ("echo x &> .claude/settings.json", "deny"),
        ("rm -rf .claude", "deny"),
        ("mv .claude /tmp/x", "deny"),
        ("rm -rf tests/integration/fixtures", "deny"),
        ("rm -rf .", "deny"),
        ("rm -rf tests", "deny"),
        ("timeout 5 rm tests/unit/test_a.py", "ask"),
        ("env FOO=1 rm tests/unit/test_a.py", "ask"),
        ("nice -n 10 tee .github/workflows/ci.yml", "deny"),
        ("cp /tmp/s.json .claude/settings.json", "deny"),
        ("bash -c 'rm tests/unit/test_a.py'", "ask"),
        ("dd if=/tmp/x of=REVIEW.md", "deny"),
        ("bash <<EOF\nrm REVIEW.md\nEOF", "deny"),
        ("rm -f \\\n  tests/unit/test_a.py", "ask"),
        ("rm ~nouser/x .claude/settings.json", "deny"),
        ("echo x > .github/workflows/__pycache__.yml", "deny"),
        ("touch tests/unit/test___pycache__.py", "ask"),
        ("cp tests/integration/fixtures/clinic.csv /tmp/", None),
        ("echo done > /tmp/out.txt 2>&1", None),
        ("sed -n 1,5p tests/unit/test_tstr.py", None),
        ("sed 's/a/b/' tests/unit/test_tstr.py", None),
        ("cat tests/unit/test_tstr.py > /tmp/copy.py", None),
        ("uv run pytest tests/unit -q 2>&1 | tail -5", None),
        ("uv run pytest tests/unit > /tmp/log.txt 2>&1", None),
        ("rm -rf tests/unit/__pycache__", None),
        ("git checkout main", None),
        ("git checkout -b topic", None),
        ("echo 'x > tests/unit/test_tstr.py'", None),
        ("git commit -m 'say rm tests/unit/test_x.py is asked about'", None),
        ("sed -i s/a/b/ synthdata/config.py", None),
    ],
)
def test_shell_commands_that_write_guarded_files(repo: Path, command: str, expected: str) -> None:
    event = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(repo)}
    result = guard.decide(event, repo)
    assert (result[0] if result else None) == expected


def test_files_of_other_repositories_and_outside_any_are_left_alone(
    repo: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q")
    assert guard.check_path(str(other / "tests" / "test_x.py"), repo) is None
    assert guard.check_path(str(tmp_path / "loose" / "tests" / "test_x.py"), repo) is None


def test_decide_reads_the_tool_event(repo: Path) -> None:
    bash = {"tool_name": "Bash", "tool_input": {"command": "git push -f"}, "cwd": str(repo)}
    assert guard.decide(bash, repo)[0] == "deny"
    edit = {"tool_name": "Edit", "tool_input": {"file_path": str(repo / "tests" / "a.py")}}
    assert guard.decide(edit, repo)[0] == "ask"
    write = {"tool_name": "Write", "tool_input": {"file_path": str(repo / "REVIEW.md")}}
    assert guard.decide(write, repo)[0] == "deny"
    notebook = {
        "tool_name": "NotebookEdit",
        "tool_input": {"notebook_path": str(repo / "tests" / "n.ipynb")},
    }
    assert guard.decide(notebook, repo)[0] == "ask"
    assert guard.decide({"tool_name": "Read", "tool_input": {"file_path": "x"}}, repo) is None
    assert guard.decide({"tool_name": "Bash", "tool_input": {"command": "ls"}}, repo) is None


def test_guard_script_answers_in_the_hook_format() -> None:
    event = {"tool_name": "Bash", "tool_input": {"command": "git reset --hard"}}
    result = subprocess.run(
        [sys.executable, str(HOOKS / "guard.py")],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        check=True,
    )
    answer = json.loads(result.stdout)["hookSpecificOutput"]
    assert answer["hookEventName"] == "PreToolUse"
    assert answer["permissionDecision"] == "deny"
    assert answer["permissionDecisionReason"]
    quiet = subprocess.run(
        [sys.executable, str(HOOKS / "guard.py")],
        input=json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert quiet.stdout == ""


def test_a_failure_inside_the_guard_asks_instead_of_letting_the_call_through(
    tmp_path: Path,
) -> None:
    broken = tmp_path / ".claude" / "hooks"
    broken.mkdir(parents=True)
    source = (HOOKS / "guard.py").read_text()
    (broken / "guard.py").write_text(
        source.replace(
            "def decide(", "def decide(*a, **k):\n    raise KeyError('boom')\n\n\ndef _d("
        )
    )
    result = subprocess.run(
        [sys.executable, str(broken / "guard.py")],
        input=json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}}),
        capture_output=True,
        text=True,
        check=True,
    )
    answer = json.loads(result.stdout)["hookSpecificOutput"]
    assert answer["permissionDecision"] == "ask" and "boom" in answer["permissionDecisionReason"]


def test_settings_file_wires_the_hooks_and_the_deny_rules() -> None:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    deny = settings["permissions"]["deny"]
    for needle in (
        "--force",
        FROZEN,
        "reset --hard",
        "gh pr merge",
        "/.github/",
        "/.claude/hooks/",
    ):
        assert any(needle in rule for rule in deny), needle
    assert "Edit(/tests/**)" in settings["permissions"]["ask"]
    hooks = settings["hooks"]
    assert "guard.py" in hooks["PreToolUse"][0]["hooks"][0]["command"]
    assert "stop_check.py" in hooks["Stop"][0]["hooks"][0]["command"]
    assert "--session-start" in hooks["SessionStart"][0]["hooks"][0]["command"]
    # Only a new session sets the starting point; a resume or compaction in
    # the middle of work must not.
    assert hooks["SessionStart"][0]["matcher"] == "startup"
    # Every path the settings deny is also denied by the hook, which covers
    # worktrees the path rules cannot.
    for rule in deny:
        if rule.startswith("Edit(/"):
            path = rule[len("Edit(/") : -1].replace("**", "x")
            assert guard.classify_path(path) == "deny", rule


# --- stop check -----------------------------------------------------------------


class Runner:
    """Stands in for scripts/check.sh: records calls, passes or fails on demand."""

    def __init__(self, passes: bool) -> None:
        self.passes = passes
        self.calls = 0

    def __call__(self, checkout: Path, log: Path) -> bool:
        self.calls += 1
        log.write_text("\n".join(f"line {i}" for i in range(200)) + "\nFAILED test_x\n")
        return self.passes


def test_unchanged_checkout_is_not_checked(repo: Path) -> None:
    (repo / ".venv").mkdir()
    runner = Runner(passes=False)
    assert stop_check.review(repo, True, runner) == ("ok", "")
    assert runner.calls == 0


def test_tree_hash_sees_edits_and_new_files_but_not_ignored_ones(repo: Path) -> None:
    clean = stop_check.tree_hash(repo)
    assert clean == _git(repo, "rev-parse", "HEAD^{tree}")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "x").write_text("ignored")
    assert stop_check.tree_hash(repo) == clean
    (repo / "new.py").write_text("y = 2\n")
    with_new = stop_check.tree_hash(repo)
    assert with_new != clean
    (repo / "module.py").write_text("x = 3\n")
    assert stop_check.tree_hash(repo) not in {clean, with_new}
    # The real index is untouched: nothing is staged.
    assert _git(repo, "diff", "--cached", "--name-only") == ""


def test_changed_checkout_runs_once_then_remembers_the_pass(repo: Path) -> None:
    (repo / ".venv").mkdir()
    (repo / "module.py").write_text("x = 2\n")
    runner = Runner(passes=True)
    assert stop_check.review(repo, True, runner)[0] == "ok"
    assert stop_check.review(repo, True, runner)[0] == "ok"
    assert runner.calls == 1
    (repo / "module.py").write_text("x = 3\n")
    assert stop_check.review(repo, True, runner)[0] == "ok"
    assert runner.calls == 2


def test_committing_in_the_turn_does_not_hide_the_change(repo: Path) -> None:
    (repo / ".venv").mkdir()
    (repo / "module.py").write_text("x = 2\n")
    _git(repo, "commit", "-qam", "change")
    runner = Runner(passes=False)
    assert stop_check.review(repo, True, runner)[0] == "block"


def test_failure_blocks_with_the_end_of_the_log(repo: Path) -> None:
    (repo / ".venv").mkdir()
    (repo / "module.py").write_text("x = 2\n")
    outcome, message = stop_check.review(repo, True, Runner(passes=False))
    assert outcome == "block"
    assert "FAILED test_x" in message
    assert "line 199" in message and "line 10\n" not in message


def test_same_failing_tree_is_not_run_or_blocked_twice(repo: Path) -> None:
    (repo / ".venv").mkdir()
    (repo / "module.py").write_text("x = 2\n")
    runner = Runner(passes=False)
    assert stop_check.review(repo, True, runner)[0] == "block"
    assert stop_check.review(repo, False, runner)[0] == "warn"
    assert stop_check.review(repo, True, runner)[0] == "warn"
    assert runner.calls == 1


def test_blocks_are_capped_per_turn_and_reset_on_a_new_turn(repo: Path) -> None:
    (repo / ".venv").mkdir()
    runner = Runner(passes=False)
    outcomes = []
    for attempt in range(stop_check.MAX_BLOCKS + 1):
        (repo / "module.py").write_text(f"x = {attempt + 10}\n")
        outcomes.append(stop_check.review(repo, attempt == 0, runner)[0])
    assert outcomes == ["block"] * stop_check.MAX_BLOCKS + ["warn"]
    (repo / "module.py").write_text("x = 99\n")
    assert stop_check.review(repo, True, runner)[0] == "block"
    # A pass clears the record.
    runner.passes = True
    (repo / "module.py").write_text("x = 100\n")
    assert stop_check.review(repo, False, runner)[0] == "ok"
    assert stop_check.review(repo, False, runner)[0] == "ok"


def test_feature_branch_is_not_checked_until_something_changes_in_the_session(repo: Path) -> None:
    (repo / ".venv").mkdir()
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "module.py").write_text("x = 2\n")
    _git(repo, "commit", "-qam", "earlier work, differs from main")
    runner = Runner(passes=False)
    stop_check.record_session_start(repo, "a")
    assert stop_check.review(repo, True, runner, session="a") == ("ok", "")
    assert runner.calls == 0
    (repo / "module.py").write_text("x = 3\n")
    # Another session starting now must not turn A's unfinished edit into a
    # starting point for A.
    stop_check.record_session_start(repo, "b")
    assert stop_check.review(repo, True, runner, session="b") == ("ok", "")
    assert stop_check.review(repo, True, runner, session="a")[0] == "block"
    # A later session start does not forget an earlier pass.
    runner.passes = True
    (repo / "module.py").write_text("x = 4\n")
    assert stop_check.review(repo, True, runner, session="a")[0] == "ok"
    state_path = stop_check.git_dir(repo) / stop_check.STATE_FILE
    passed = stop_check.load_state(state_path)["passed"]
    stop_check.record_session_start(repo, "c")
    state = stop_check.load_state(state_path)
    assert state["passed"] == passed
    assert state["starts"]["c"] == passed and set(state["starts"]) == {"a", "b", "c"}


def test_unreadable_tree_warns_instead_of_passing(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repo / ".venv").mkdir()
    monkeypatch.setattr(stop_check, "tree_hash", lambda checkout: "")
    runner = Runner(passes=True)
    assert stop_check.review(repo, True, runner)[0] == "warn"
    assert runner.calls == 0


def test_changed_checkout_without_an_environment_warns_instead_of_running(repo: Path) -> None:
    (repo / "module.py").write_text("x = 2\n")
    runner = Runner(passes=True)
    outcome, message = stop_check.review(repo, True, runner)
    assert outcome == "warn" and ".venv" in message
    assert runner.calls == 0


def test_session_worktree_and_main_clone_are_both_candidates(repo: Path) -> None:
    worktree = repo / ".claude" / "worktrees" / "session"
    _git(repo, "worktree", "add", "-q", str(worktree), "-b", "session")
    assert stop_check.candidate_checkouts(worktree) == [worktree.resolve(), repo.resolve()]
    assert stop_check.candidate_checkouts(repo) == [repo.resolve()]
    # Each keeps its own record, and the worktree folder does not count as a
    # change of the main clone.
    assert stop_check.git_dir(worktree) != stop_check.git_dir(repo)
    (worktree / "module.py").write_text("x = 5\n")
    assert stop_check.tree_hash(repo) == _git(repo, "rev-parse", "HEAD^{tree}")


def _run_stop_hook(project: Path, event: dict, *args: str, **env: str) -> str:
    # The test machine may itself be a cloud session: start from a clean slate.
    switches = {"CLAUDE_CODE_REMOTE", "SYNTHDATA_SKIP_STOP_CHECK"}
    full_env = {k: v for k, v in os.environ.items() if k not in switches}
    full_env.update({"CLAUDE_PROJECT_DIR": str(project), **env})
    result = subprocess.run(
        [sys.executable, str(HOOKS / "stop_check.py"), *args],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        check=True,
        env=full_env,
    )
    return result.stdout


def test_stop_script_end_to_end(repo: Path) -> None:
    (repo / ".venv").mkdir()
    assert _run_stop_hook(repo, {"stop_hook_active": False}) == ""
    (repo / "scripts" / "check.sh").write_text("echo boom; exit 1\n")
    answer = json.loads(_run_stop_hook(repo, {"stop_hook_active": False}))
    assert answer["decision"] == "block" and "boom" in answer["reason"]
    again = json.loads(_run_stop_hook(repo, {"stop_hook_active": True}))
    assert "decision" not in again and "still fail" in again["systemMessage"]
    (repo / "scripts" / "check.sh").write_text("exit 0\n")
    assert _run_stop_hook(repo, {"stop_hook_active": True}) == ""


def test_session_start_mode_records_the_tree_and_prints_nothing(repo: Path) -> None:
    (repo / ".venv").mkdir()
    (repo / "scripts" / "check.sh").write_text("exit 1\n")
    assert _run_stop_hook(repo, {"session_id": "s1"}, "--session-start") == ""
    # The failing check script was there when the session started: not the agent's.
    assert _run_stop_hook(repo, {"session_id": "s1"}) == ""


def test_stop_script_is_off_in_cloud_sessions_and_on_request(repo: Path) -> None:
    (repo / ".venv").mkdir()
    (repo / "scripts" / "check.sh").write_text("exit 1\n")
    assert _run_stop_hook(repo, {}, CLAUDE_CODE_REMOTE="true") == ""
    assert _run_stop_hook(repo, {}, SYNTHDATA_SKIP_STOP_CHECK="1") == ""
    assert json.loads(_run_stop_hook(repo, {}))["decision"] == "block"
