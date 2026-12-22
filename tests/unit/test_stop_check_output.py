"""What the Stop hook shows the agent when scripts/check.sh fails."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOKS = REPO_ROOT / ".claude" / "hooks"

spec = importlib.util.spec_from_file_location("stop_check_output", HOOKS / "stop_check.py")
assert spec is not None and spec.loader is not None
stop_check = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stop_check
spec.loader.exec_module(stop_check)

# Lines as ty 0.0.100 prints them with TY_OUTPUT_FORMAT=concise.
TY_WARNING = "synthdata/a.py:{}:5: warning[invalid-argument-type] Argument to `f` is incorrect"
TY_ERROR = "synthdata/b.py:7:12: error[unresolved-reference] Name `undefined` used when not defined"


def _log(sections: dict[str, list[str]], failed: list[str]) -> str:
    lines = [line for name, output in sections.items() for line in (f"== {name}", *output)]
    return "\n".join([*lines, "== FAILED: " + ",".join(failed)]) + "\n"


def test_error_of_an_early_check_is_shown_despite_later_output() -> None:
    warnings = [TY_WARNING.format(i) for i in range(445)]
    log = _log(
        {
            "ruff check": ["F401 [*] `wave` imported but unused"],
            "ruff format": ["178 files already formatted"],
            "type check (ty)": [*warnings, "Found 445 diagnostics"],
        },
        ["ruff check"],
    )
    shown = stop_check.failure_output(log)
    assert "F401 [*] `wave` imported but unused" in shown
    # Checks that passed take no room.
    assert "already formatted" not in shown and "warning[" not in shown


def test_type_error_is_found_among_the_warnings() -> None:
    warnings = [TY_WARNING.format(i) for i in range(445)]
    output = [*warnings[:200], TY_ERROR, *warnings[200:], "Found 446 diagnostics"]
    shown = stop_check.failure_output(_log({"type check (ty)": output}, ["type check (ty)"]))
    assert TY_ERROR in shown
    assert "warning[" not in shown
    assert "(445 warnings left out" in shown


def test_every_failed_check_gets_a_share_and_cuts_are_stated() -> None:
    log = _log(
        {
            "ruff check": [f"lint {i}" for i in range(500)],
            "no data files": ["a.csv must not be committed"],
            "type check (ty)": [TY_ERROR],
        },
        ["ruff check", "no data files", "type check (ty)"],
    )
    shown = stop_check.failure_output(log)
    share = stop_check.TAIL_LINES // 3
    assert "lint 0" in shown and f"lint {share - 1}\n" in shown and f"lint {share}\n" not in shown
    assert f"({500 - share} more lines in the log)" in shown
    assert "a.csv must not be committed" in shown and TY_ERROR in shown


def test_a_pytest_banner_does_not_end_a_section() -> None:
    banner = (
        "== 1 failed, 1659 passed, 3 skipped, 174 deselected, 42 warnings in 172.53s (0:02:52) =="
    )
    log = _log({"unit tests": ["E   assert 1 == 2", banner, "FAILED test_x"]}, ["unit tests"])
    shown = stop_check.failure_output(log)
    assert "E   assert 1 == 2" in shown and banner in shown and "FAILED test_x" in shown


def test_a_log_that_names_no_failed_check_falls_back_to_its_end() -> None:
    log = "\n".join(["== ruff check", *(f"line {i}" for i in range(200)), "uv: command not found"])
    shown = stop_check.failure_output(log).splitlines()
    assert shown == log.splitlines()[-stop_check.TAIL_LINES :]
    # The same when the names in the summary do not match the headers.
    odd = log + "\n== FAILED: renamed check\n"
    assert stop_check.failure_output(odd).splitlines() == odd.splitlines()[-stop_check.TAIL_LINES :]


def test_check_script_prints_the_headers_and_summary_the_hook_reads() -> None:
    script = (REPO_ROOT / "scripts" / "check.sh").read_text(encoding="utf-8")
    assert 'echo "== $name"' in script and 'echo "== FAILED: $(IFS=,;' in script
    names = re.findall(r'^\s*run "([^"]+)"', script, flags=re.MULTILINE)
    # The summary joins the names with commas, so a name must not hold one.
    assert "ruff check" in names and not [name for name in names if "," in name]
