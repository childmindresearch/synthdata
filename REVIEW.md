# Review instructions

Results from this pipeline are scientific evidence about clinical data. A review is useful when it finds something that would make a number wrong, leak data, or hide either. It is not useful as a style pass.

## What Important means here

Reserve Important for a change that would do one of these:

- **Leak holdout or tuning data**: holdout rows, their statistics, or which of their columns have gaps reaching imputation, preprocessing, tuning or generation; an imputer or preprocessing step fitted on rows outside the training rows; a patient present in more than one split.
- **Bias a comparison**: a predictive model fitted without class-balanced `sample_weight`; datasets scored on different numbers of rows; a metric that reads synthetic files directly instead of the size-matched datasets; a seed that is not fixed; a rank that uses a metric which cannot tell a copy of the training data from an independent draw.
- **Change a metric or generator without saying so**: behavior that differs from the paper or library with no row in `docs/verification.md`, or custom code where a library function exists, without a stated reason and a test against a reference.
- **Hide a problem in the data**: a threshold, cap, filter or sample added to save compute, with no evidence that it cannot mask an issue.
- **Expose sensitive content**: real rows or small counts written outside their sensitivity tier or outside `data.data_dir`; an output file with no tier; details of the clinical or simulated dataset (names, levels, shares, build steps) or of its origin in code, docs, the changelog or tests; a committed data file; a trained generator saved for release.
- **Weaken a check**: a test skipped, marked expected-to-fail, deleted or loosened to make a run pass; an existing test edited or removed with no reason given in the commit message or the pull request text; a golden reference edited by hand; a change to the golden comparison test or to the tests of the guards (`tests/integration/test_golden_metrics.py`, `tests/unit/test_agent_hooks.py`, `tests/unit/test_check_wording.py`) whose pull request text does not say the maintainer approved that specific change; a change under `.claude/`, `.github/`, `scripts/check.sh` or `scripts/check_wording.py` that makes a rule easier to break.
- **Give wrong results or lose outputs**: incorrect logic, stale cached outputs reused after a setting changed, earlier outputs deleted instead of archived.

Everything else is Nit at most: naming, structure, refactoring ideas, docstring wording, missing type hints.

## Cap the nits

Report at most five Nits per review. If there are more, keep the five that most affect a reader of the results.

## Do not report

- Anything CI already enforces: ruff lint and format, type errors, the data-file check, the wording check.
- `uv.lock` and the lock files under `envs/`, the golden CSVs, `notebooks/`, and code under `submodules/` (reviewed in the forks).
- Missing documentation of a deviation when the change does not alter what a metric or generator computes.

## Always check

- A new metric comes with tests of its known answers and invariants against the reference (paper formula, library or an independent computation), and those tests were written before the implementation.
- A changed metric or generator has its `docs/verification.md` row updated in the same change, and says whether the golden reference must be re-recorded.
- A new or renamed config key, CLI flag or output file is in `docs/user-manual.md`, and a new output file has a sensitivity tier.
- The version is bumped and `CHANGELOG.md` has an entry.
- The pull request text states the assumptions the change relies on.

## Evidence

A claim about leakage, weights or a deviation needs a `file:line` citation of the code path, not an inference from a name. If the path cannot be shown, report it as a question.
