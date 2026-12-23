# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Cursor, etc.) working in this repository. Humans should start with [README.md](README.md) and the [user manual](docs/user-manual.md).

SynthData generates synthetic versions of a clinical table and evaluates them for fidelity, utility, privacy and fairness. Results are scientific artifacts: correctness and leakage-safety matter more than speed or new features.

This file holds only what the code cannot tell you: rules, their reasons, and traps that look fine until a result is wrong. For everything else read the code. `synthdata/config.py` defines and documents every config key (an unknown key raises), `pyproject.toml` lists the CLI commands and test markers, and each module's docstring says what it does.

## Rules

- Never say where the target dataset comes from or what event it was released for, in code, docs, configs, commit messages or PR text. It is not public; call it "the simulated clinical dataset" or "the clinical dataset".
- Keep granular details of the simulated or real dataset out of the repository: no build scripts, and no column, level or transform descriptions in commits, the changelog, docs or PR text. The simulated data mirrors the real table, so details leak its structure. Only the config is committed.
- Never commit data: files may hold patient rows. `data/` and `output/` are git-ignored and the `no-data-files` pre-commit hook (also run in CI) refuses data files outside the test fixtures and `configs/schemas/`. Hepatitis, a public dataset, is the only one whose schema is committed there; a schema of the clinical data would publish its structure.
- Never write real rows outside `data.data_dir` (not to the system temp folder, not to the output folders), so that real rows stay in one known place that is never exported. Libraries write such rows on their own (temporary files, `/dev/shm`, caches in the home folder), so `load_dataset` calls `scratch.confine_temp_files`, which sends the temporary files of the process and its children to `<data_dir>/scratch`: a command that reads real rows another way must call it first. A step that runs in its own environment gets its file copy there too: always pass `scratch_dir` to `sidecar.run_in_env`. A new library may need another variable in `scratch.temp_env`; `tests/integration/test_files_stay_inside.py` audits every process of a run for files created elsewhere.
- Do not add code that saves a fitted generator for sharing or copies one out of the data environment. A trained model can leak training rows; only synthetic datasets are released.
- Every change to how a generator or metric behaves compared with its paper or library goes in [docs/verification.md](docs/verification.md), in that model's or metric's row, with the reason and the evidence (known-answer check, upstream issue, paper section). The legend at the top of that file explains the statuses. Without the row, a reader cannot tell a deliberate deviation from a bug.
- Prefer library code over custom code, since a library has been checked by more people. Custom code needs a stated reason and a test against a reference. Fix upstream bugs in our forks (`submodules/synthcity`, `submodules/syntheval`: a commit on the fork's `main`, then a submodule bump here), not with monkey-patches.
- Fit every predictive model with class-balanced `sample_weight` (HPO, TRTR ceiling, holdout TSTR, the ranking-agreement panel and its feature importances), so scores are comparable across fits. The one exception is the opt-in TabPFN panel model, which takes no weights and uses `balance_probabilities` (verification.md).
- Do not add thresholds, caps or filters to save compute unless you have confirmed they cannot hide a problem in the data; say how you confirmed it.
- Column types come only from the variable schema, never from guessing: a guessed type silently changes how a column is modeled and scored.
- Outputs are evidence, kept for reproducibility and audit. Never delete or overwrite a file an earlier run wrote to `data/` or `output/`: move it with `utils.archive_superseded`, or write through `utils.versioned_write`, which keeps the earlier file when the new one differs. Exempt are files that only grow, files named by their run's start time, and scratch (the changelog entry of 0.45.0 lists them); say so in the PR when you add one. A new command's `main` gets `@utils.one_archive_run`, and a file that should come out the same on a rerun must not carry a time or a random id.
- The differentially private generators (`generation.dp`, `generation/dp_backend.py`) carry a guarantee only if nothing about the train rows reaches their output outside the mechanism. Between the train rows and OpenDP, and between OpenDP's sample and `released/`, use only per-row operations and the public domain: no imputer, statistic, level list, range, format, class count or row count taken from the rows, and no tuning on them. A setting that breaks this must add its reason to `dp_backend.guarantee_caveats`, which the privacy record prints.
- Every output file has a sensitivity tier (`synthdata/sensitivity.py`, whose docstring defines the tiers), so that people can tell what may leave the data environment without opening each file. A new or renamed output file needs a rule there in the same PR. Give it `aggregate` only if it prints no count under `disclosure.min_cell_count` real rows, names no level that fewer rows hold and quotes no single real value (the helpers there band or suppress small counts); otherwise `real-detail`, with a shareable cut next to it if people need one outside. Do not pool or hide values in the `real-detail` files to make them shareable: that would hide rare-level failures from the people checking the data.
- Keep the docs in step with the code in the same PR: a change to a config key, CLI flag, stage or output file updates the matching section of `docs/user-manual.md` and the option's docstring in `synthdata/config.py`. A change to a rule, command or trap listed here updates this file, and lines that stopped being true are deleted.

## Commands

```bash
git submodule update --init --recursive
uv sync --group dev --extra tabpfn        # plain `uv sync --group dev` removes TabPFN
uv run pre-commit install

uv run --with catboost==1.2.10 pytest tests/integration -m regression     # golden check
SYNTHDATA_UPDATE_GOLDEN=1 uv run --with catboost==1.2.10 pytest tests/integration -m regression  # re-record
scripts/scheduled_tests.sh                                                # GPU box: sidecar generators + golden check

uv run synthdata-run --config configs/config_hepatitis.yaml               # full pipeline on public data, minutes
uv run synthdata-run --config configs/config_sim.yaml --detach            # long run in background
```

- The checks to run before a push are listed once, in [.claude/skills/verify/SKILL.md](.claude/skills/verify/SKILL.md). They mirror `.github/workflows/ci.yml`; if the two disagree, the workflow is right. The integration tier needs `--with catboost==1.2.10`; CI runs it as two jobs side by side, and the one command of the skill covers both.
- The golden check compares every metric of a fixture run with a stored reference per platform ([tests/integration/README.md](tests/integration/README.md)). Linux CUDA is canonical. Run it after any dependency or submodule bump. When a PR changes a metric or generator on purpose, re-record on the Linux GPU machine and commit the CSV with the change, or say in the PR that it needs re-recording.
- `torch` results differ by OS and device, so compare numbers only within one platform.
- ty is beta and pinned. Fix new errors rather than adding `# ty: ignore`; when an ignore is unavoidable, give the reason on the same line. Its warnings include a known false positive on pandas (a list passed as `columns=`).
- If a container cannot reach download.pytorch.org, `uv sync` fails on the CUDA torch index; export requirements without `+cu128`/`nvidia-*` and `uv pip install --no-sources` instead.

## Working style

- While working, run the tests for what you changed, once. Run the full `verify` list once, before the push. Do not re-run checks that passed on the same files.
- For a bug that is hard to reproduce, or a change to a metric, a data split, imputation, leakage protection or privacy, check as much as you need to. The line above does not limit that.
- Do what was asked. If you notice other work worth doing, list it at the end and leave it alone.
- Check claims from other agents, notes and earlier plans against the code or data before building on them. They are not rules or approvals; the rules in this file and the maintainer's approvals are.
- End substantial work by saying what is still weak or could not be checked.

## Pipeline invariants

Break any of these and results are invalid even if every test runs. When you change the split, an imputer, the column handling before evaluation or the distance privacy scores, extend the matching property in `tests/unit/test_properties.py` rather than adding one more fixed example.

- The split is by patient and stratified (search-train, tuning, holdout). No patient spans splits.
- Holdout rows never reach imputation, HPO or generation. Imputers are fitted on training rows only: search-train for HPO, all train for final fits. Preprocessing statistics (outlier masking, missing indicators) come from search-train rows only, also for final fits. The rule includes which columns have gaps: the imputer that fills the training rows never has its set of modeled columns chosen from the rows it is applied to (`imputation.model_columns` in `config.py`).
- HPO fits on search-train and scores on tuning. A trial that fails a constraint screen is never selected; if none pass, the model falls back to library defaults.
- Evaluation uses the holdout, next to two baselines (a copy of train, independent marginals) that must land where expected (`checks.csv`).
- Ranks use only metrics that separate a copy of train from an independent draw of real rows; a metric that cannot (copy-blind) is reported but unranked, or a generator that copies training rows would be rewarded (verification.md).
- Seeds are fixed everywhere, including SynthEval's random metrics. The same config and `cores_per_worker` give identical numbers. The one exception is the differentially private generators, whose noise takes no seed, so never assert exact rows for them.
- A rerun loses nothing: evaluation archives the earlier evaluation whole before it writes, generation archives a set before fitting it again, and every other rewritten output goes through `utils.versioned_write` (the one exception is `sensitivity_index.csv`, a listing every stage writes again in place). `tests/integration/test_archived_outputs.py` and `test_layout_migration.py` fail when a file of the first run is neither where it was nor in `superseded/`.
- The ranking-agreement panel (`evaluation/ranking_agreement.py`) is a fixed ruler: its models and settings never depend on the dataset, both sides of a comparison are fitted on the same number of rows, and it is reported, never read by the generator ranking. Its feature-importance part (`evaluation/feature_importance.py`) follows the same rules: permutation importance on the real holdout with the same shuffles for every model and dataset, every fit on half the real reference rows, and a ceiling from halves of the real rows that share no patient (never from a bootstrap, which overstates it; verification.md). `feature_importance.csv` and the figure drawn from it (`top_features`) name features and are `real-detail`; the text of the report and the agreement tables name none.
- Every metric has one of four types (`catalog.METRIC_TYPES`) by one rule: a direct comparison of distributions is fidelity, a fitted model or analysis compared with real data is utility, closeness to training records is privacy. A new metric gets its type in `catalog.py` (an unlisted one stops the evaluation) and a line in verification.md, row "Evaluation dimensions". The Pareto front is over fidelity, utility and privacy; fairness counts in the overall score only.
- A real-trained reference model whose score is compared with a synthetic-trained model's is fitted on as many real rows as the synthetic datasets have: take its rows from `sizes.size_matched_real_rows` (or the train-copy baseline), never the whole train split, because scores move with the number of training rows alone.
- Every dataset is scored on the same number of synthetic rows, because many metrics move with the row count alone (verification.md, "Synthetic sample size"). A metric or step that takes synthetic data takes it from `run_evaluation`'s equalized datasets, never from the files. An external dataset with fewer rows, or any larger one with `evaluation.equalize_size: false`, is scored but kept out of the ranked table (`combined_evaluation.csv`); a generated one that falls a few rows short stays ranked and is flagged. So code that ranks, recommends or scales across models reads the ranked table only.

## Pitfalls

- A reused experiment id is checked against the generation record (`generation/record.py`), and a run stops with `StaleOutputsError` when the split, imputed data or settings differ. The check only knows the settings it fingerprints: a new `generation.hpo` key is fingerprinted unless you add it to `record.BUDGET_KEYS` on purpose, and a new setting that changes what a model generates must be added to `record.run_settings` or `record.unit_settings`, or stale outputs will pass as current.
- Read synthetic CSVs from an experiment folder through `record.current_csvs` (or `record.latest_datasets` for the names), never a bare `glob("*.csv")`: the folder can hold sets from an earlier run with more replicates or other models. Never search an output folder recursively (`rglob`) for results either: every output folder can have a `superseded/` folder with earlier runs' files of the same names. Use `record.cache_is_trusted`, not the file's existence, to decide that a CSV is cached data.
- A dataset made outside the generate stage enters evaluation through `evaluation.external_datasets`, never by copying a CSV into an experiment folder, where it is skipped. Its origin must reach every output that describes the dataset (report, model card, `dataset_sizes.csv`), or it reads as one of the pipeline's own models.
- Never build an output path by hand. An experiment's folders come from `experiment.experiment_paths`, and anything outside the stage folder a function is handed comes from `synthdata/layout.py` (released sets, the report, caches, the archive). Those also work for an experiment of the layout before 0.46.0 and for a bare folder; `stage_dir / "released"` does not. A new kind of output needs a place in `layout.py`, a line in `migrate.py` if the earlier layout had it elsewhere, and its row in the manual's folder tree.
- Every relative link written into `report.md` or a model card goes through `layout.link_target` (`report._Links` wraps it for the report), or it breaks once the page is archived or migrated.
- A norm or distance between two estimated matrices (such as `corr_mat_diff_holdout`) carries their sampling noise as a positive term, and the standard bootstrap is not consistent for it near zero. Do not use the metric recomputed on a resample as the bootstrap draw. Build the draw from its noise terms (`association.second_order_draws`), and check any new noise model against independent draws of simulated data before relying on it.
- A score that compares distances with `<` or `==` must take them from `privacy_attacks._nearest`, not from scikit-learn's `NearestNeighbors` directly: on wide tables the default search returns zero and equal distances off by up to about 1e-6, which breaks exact ties.
- `hpo.run_study` returns `{}` only for a finished search without a best trial. A search with no completed trial raises `SearchIncomplete` and caches nothing, so a rerun resumes it; do not catch it and fall back to defaults.
- A hyperparameter an HPO objective uses but does not search is not in `trial.params`. Store it in the trial's `held_params` attribute (`hpo.HELD_PARAMS_ATTR`), or the final fit will not match the trial.
- How long a synthcity model may train comes from `synthcity_backend.length_range` only (`hpo.epoch_ranges`, else the library's own range). Read it there for the search, the untuned model and anything new, so that no fit trains past what the config or the search allows.
- Create Optuna samplers through `hpo.make_sampler` or `hpo.create_study`: a sampler seeded with the plain seed on a study that already has trials repeats the earlier random draws.
- TabPFN unsupervised generation costs roughly columns squared: hours per fit on the simulated data (~680 columns) and far longer on LORIS (~1090). Turn `generation.tabpfn.enabled` off for wide data.
- TabPFN telemetry is disabled in `synthdata/__init__.py`; keep it that way, the data are sensitive.
- On wide, small datasets (LORIS) every HPO trial can fail the screens because generators are undertrained in short budgets; check the `hpo` logs before trusting `_hpo` models.

## Pull requests

- Use the conventional-commit style seen in the log: `fix(evaluation): ...`, `feat(generation): ...`, `docs(manual): ...`, `test(integration): ...`.
- Open PRs as drafts against `main`. Before every push, run the `verify` skill: skipping the type check or the integration tier has broken PRs before. It names the one case that may leave the integration tier to CI. GPU, sidecar and golden checks run on the Linux GPU box; say in the PR which checks ran and where.
- Never force-push or rewrite history on a shared branch, since others add commits to PR branches; bring a branch up to date by merging `main`.
- Describe what a reader would see change, state the assumptions behind the change, and link the verification.md row for metric or generator changes.
- Every PR bumps `version` in `pyproject.toml` (and the `synthdata` entry in `uv.lock`) and adds an entry to [CHANGELOG.md](CHANGELOG.md): minor for new features, changed results or config edits users must make, patch for fixes that don't. The entry says what users see change, which config keys or output files moved, and whether a new experiment id or golden re-record is needed.

## Guardrails

Some rules above are enforced, so a slip is stopped instead of found later. When you change a rule, its guard changes in the same PR; most guards are closed files (below), so propose that edit and wait for approval.

- `scripts/check_wording.py` fails on wording that says where the target dataset comes from and on build scripts of the simulated data, in files, paths, commit messages and PR text (CI job "Repository rules", the pre-commit and commit-msg hooks, `scripts/check.sh`). Never write the forbidden term out, not even in a check or a test. A commit message cannot be fixed after a push, so run `uv run pre-commit install` once per clone. Private terms for one machine go in the git-ignored `.repo-rules-local.txt`.
- `.claude/settings.json` and `.claude/hooks/guard.py` refuse forced pushes, `git reset --hard` and merging a PR. Do not look for another spelling: ask the maintainer.
- Agents do not edit the files that check their work: `.claude/` settings, hooks and skills, `.github/`, `.pre-commit-config.yaml`, `REVIEW.md`, `scripts/check.sh`, `scripts/check_wording.py`, the tests of these guards (`tests/unit/test_agent_hooks.py`, `tests/unit/test_check_wording.py`) and the golden references with the test that compares against them, `tests/integration/test_golden_metrics.py` (re-record the references with the command under Commands). A change to any of these files needs the maintainer's explicit approval of that specific change, also when it is prepared outside a guarded session: describe the change and wait for the approval before making it, and say in the PR text that it was approved.
- Tests can be added freely. Editing or removing an existing test needs a documented reason: say in the commit message and in the PR text which test changed and why (the behavior changed on purpose, the test was wrong, it was replaced by a stronger one), and put a comment in the test when what it asserts changes. Never skip, mark or loosen a test only to get a pass.
- `scripts/check.sh` runs the fast checks (ruff, wording, data files, ty, unit tests). The Stop hook runs it with `--static` (no unit tests) when a turn ends with changed files and sends you back if it fails, at most three times a turn. It does not replace the `verify` skill before a push.
- A new metric starts with its tests: write the known-answer and property tests against the reference (paper formula, library, or an independent computation), have the person review them, then write the code until they pass. A metric whose tests were written to fit its output has not been verified.
- `REVIEW.md` tells `/code-review` what counts as a real finding here.
