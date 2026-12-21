---
name: verify
description: Run the checks CI runs (ruff, ty, unit tests, CPU integration tier) on finished work. Use before every push or hand-off of a commit, and when asked to verify a change.
---

# Verify a change before pushing

The goal is that CI passes on the first push and that a change to pipeline behaviour is seen working end to end, not only in unit tests. Run this on finished work, once, rather than after every edit.

## Checks, cheapest first

These are the commands in `.github/workflows/ci.yml` and `.github/workflows/repo-rules.yml`. If that file and this list disagree, the workflow is right: follow it and fix this file in the same PR.

```bash
uv run ruff check .
uv run ruff format --check .
uv run pre-commit run no-data-files --all-files
uv run python scripts/check_wording.py   # forbidden wording and files; CI also reads commit messages and PR text
uv run ty check                      # only errors fail; warnings are tolerated
uv run pytest -m "not integration and not slow and not network"
uv run --with catboost==1.2.10 pytest tests/integration \
  -m "integration and not slow and not network and not regression"
```

Run all of them for every push, including docs-only changes to code files: the type check and the integration tier are the two that have been skipped and then failed in CI.

`scripts/check.sh` runs all of these except the integration tier, and the Stop hook runs it for you after a turn that changed files. It is the quick subset: the integration tier is still needed before a push.

## When a check fails

- Fix the cause, then re-run only the check that failed. Run the whole list again once at the end if the fix touched code other checks cover.
- Do not skip, mark or loosen a test to get it to pass. A test that is itself wrong, or that a deliberate change makes outdated, may be edited: state the reason in the commit message and the PR text. Also, and do not add `# ty: ignore` without a reason on the same line.
- If the same check still fails after three fix attempts, stop and report what was tried: the approach is probably wrong.
- A test that fails without your change (check on `origin/main`) is not yours to fix here; report it.

## Platform notes

- Results are only comparable within one OS and device. On macOS there is no CUDA, and a unit test that depends on Linux's `/proc` is expected to fail there; report it as such.
- The golden regression check and the sidecar generators run on a Linux GPU box, not in CI: `scripts/scheduled_tests.sh`. Run them when a change touches a metric, a generator, a dependency or a submodule, or say in the PR that they still need to run.
- A change that moves a metric or generator on purpose needs the golden reference re-recorded on the Linux GPU box (see `tests/integration/README.md`) and a row in `docs/verification.md`.

## Report

Say in the PR description which checks ran, on which platform, and which did not run and why.
