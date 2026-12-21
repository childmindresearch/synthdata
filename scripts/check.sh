#!/usr/bin/env bash
# Fast checks for work in progress: lint, format, the wording and data-file
# rules, the type check and the unit tests. Run it yourself at any time.
#
#   scripts/check.sh              # from anywhere inside the checkout
#   scripts/check.sh --static     # the same without the unit tests
#
# Claude Code's Stop hook (.claude/hooks/stop_check.py) runs the --static form
# when an agent finishes a turn with changed files.
#
# It is the quick subset, not the gate for a push: CI and the `verify` skill
# (.claude/skills/verify/SKILL.md) also run the CPU integration tier, and the
# GPU, sidecar and golden checks run on the Linux GPU box
# (scripts/scheduled_tests.sh).
#
# Every check runs even after one fails, so one pass shows everything to fix.
# Exit code: 0 when all pass, 1 otherwise.
set -uo pipefail

cd "$(dirname "$0")/.."

failed=()
run() {
  local name="$1"
  shift
  echo "== $name"
  if ! "$@"; then
    failed+=("$name")
  fi
}

run "ruff check" uv run ruff check .
run "ruff format" uv run ruff format --check .
run "wording and forbidden files" uv run --no-project python scripts/check_wording.py
run "no data files" uv run pre-commit run no-data-files --all-files
run "type check (ty)" uv run ty check
if [ "${1:-}" != "--static" ]; then
  run "unit tests" uv run pytest -q -m "not integration and not slow and not network"
fi

if [ "${#failed[@]}" -gt 0 ]; then
  echo "== FAILED: $(IFS=,; echo "${failed[*]}")"
  exit 1
fi
echo "== all fast checks passed"
