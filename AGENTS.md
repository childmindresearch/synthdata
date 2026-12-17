# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Cursor, etc.) working in this repository. Humans should start with [README.md](README.md) and the [user manual](docs/user-manual.md).

SynthData generates synthetic versions of a clinical table and evaluates them for fidelity, utility, privacy and fairness. Results are scientific artifacts: correctness and leakage-safety matter more than speed or new features.

## Rules

- Never say where the target dataset comes from or what event it was released for, in code, docs, configs, commit messages or PR text. It is not public; call it "the simulated clinical dataset" or "the clinical dataset".
- Keep granular details of the simulated or real dataset out of the repository: no build scripts, and no column, level or transform descriptions in commits, the changelog, docs or PR text. The simulated data mirrors the real table, so details leak its structure. Only the config is committed.
- Never commit data. `data/` and `output/` are git-ignored and the `no-data-files` pre-commit hook (also run in CI) refuses data files. Hepatitis is the only dataset whose schema is committed (`configs/schemas/`).
- Every change to how a generator or metric behaves compared with its paper or library goes in [docs/verification.md](docs/verification.md), in that model's or metric's row, with the reason and the evidence (known-answer check, upstream issue, paper section). Mark it Fixed, Deviation, Open or Unranked as the legend at the top of that file describes.
- Prefer library code over custom code. Fix upstream bugs in the forks (below), not with monkey-patches here. Custom code needs a stated reason and a test against a reference.
- Fit every predictive model with class-balanced `sample_weight` (HPO, TRTR ceiling, holdout TSTR, the ranking-agreement panel), so scores are comparable across fits. The one exception is the opt-in TabPFN panel model, which takes no weights and uses `balance_probabilities` (verification.md).
- Do not add thresholds, caps or filters to save compute unless you have confirmed they cannot hide a problem in the data; say how you confirmed it.
- State the assumptions behind a change in the PR description.
- Outputs are evidence. Never delete or overwrite a file an earlier run wrote to `data/` or `output/`: move it with `utils.archive_superseded` (to `superseded/<UTC time>/` of the experiment, of `dataset/` or of the data folder, with the reason), or write through `utils.versioned_write`, which keeps the earlier file when the new one differs and leaves it alone when it is the same. Exempt are files that only grow, files named by their run's start time, and scratch (the changelog entry of 0.45.0 lists them); say so in the PR when you add one. A new command's `main` gets `@utils.one_archive_run`, and a file that should come out the same on a redraw must not carry a time or a random id.
- Never force-push or rewrite history on shared branches. Never modify `feat/final-release-evaluation` (old refactor, kept only as reference).
- Every output file has a sensitivity tier (`synthdata/sensitivity.py`: `real-rows`, `synthetic-rows`, `real-detail`, `aggregate`, `no-data`). A new or renamed output file needs a rule there in the same PR, or `test_every_output_file_has_a_sensitivity_tier` fails. Give it `aggregate` only if it prints no count under `disclosure.min_cell_count` real rows (use `band_count`, `suppress_small`, `band_share` or `drop_small_groups`), names no level that fewer rows hold and quotes no single real value; otherwise `real-detail`, with a shareable cut next to it if people need one outside. Do not pool or hide values in the `real-detail` files and plots to make them shareable: that would hide rare-level failures from the people checking the data.
- Never write real rows outside `data.data_dir` (not to the system temp folder, not to the output folders). A step that runs in its own environment gets its file copy under `<data_dir>/scratch`: always pass `scratch_dir` to `sidecar.run_in_env`.
- The differentially private generators (`generation.dp`: MST and AIM, OpenDP Library, `generation/dp_backend.py`, `dp_domain.py`, `envs/opendp`) carry a guarantee only if nothing about the train rows reaches their output outside the mechanism. Between the train rows and OpenDP, and between OpenDP's sample and `released/`, use only per-row operations and the public domain: no imputer, statistic, level list, range, format, class count or row count taken from the rows, and no tuning on them. A setting that breaks this must add its reason to `dp_backend.guarantee_caveats`, which the privacy record prints. Their noise takes no seed, so never assert exact rows for them.
- Keep the user manual in step with the code: a change to a config key, CLI flag, stage or output file updates the matching section of `docs/user-manual.md` in the same PR, and the option's docstring in `synthdata/config.py`.

## Layout

- `synthdata/`: the pipeline. `config.py` (every option, with docs), `layout.py` and `experiment.py` (where outputs live: one folder per experiment), `migrate.py` (moves experiments from before 0.46.0), `data.py` (load, clean, patient split), `data_readiness.py`, `imputation/`, `generation/` (`hpo.py`, `record.py`, `synthcity_backend.py`, `tabpfn_backend.py`, `class_quota.py`, `dp_backend.py`, `dp_domain.py`), `evaluation/` (`syntheval_eval.py`, `synthcity_eval.py`, `custom_eval.py`, `tstr.py`, `association.py`, `ranking_agreement.py`, `privacy_attacks.py`, `baselines.py`, `sizes.py`, `external.py`, `checks.py`, `report.py`), `compute.py` and `gpu_slots.py` (parallelism), `sensitivity.py` (tier of every output file, `sensitivity_index.csv`, export), `dashboard.py`, `plotting/`.
- `scripts/`: CLI entry points (`synthdata-impute`, `-generate`, `-evaluate`, `-plot`, `-run`, `-dashboard`, `-export`, `-migrate-layout`), plus `profile_hpo.py`, `hpo_analysis.py`, `gpu_concurrency.py`.
- `configs/`: `config_hepatitis.yaml` (quick, public), `config_sim.yaml` (simulated clinical data, ~680 columns), `config_loris.yaml` (~1090 columns).
- `submodules/synthcity`, `submodules/syntheval`: our forks `alperkent-cmi/synthcity` and `alperkent-cmi/syntheval`, installed editable. A fix there is a commit on the fork's `main`, then a submodule bump here.
- `tests/unit/` (`test_properties.py` holds the Hypothesis property tests of the invariants below and of the imputation cache round trip), `tests/integration/` (real CLIs on the committed fixture `tests/integration/fixtures/clinic.csv`; see its README).
- `notebooks/`: legacy or exploratory, not part of the pipeline. Older legacy code (`apps/presidio`, `scripts/document_pipeline`, the `ydata` notebook) was deleted in 0.8.2 to clear security alerts; restore it from git history (tag `legacy-archive`) rather than re-adding it.

## Commands

```bash
git submodule update --init --recursive
uv sync --group dev --extra tabpfn        # plain `uv sync --group dev` removes TabPFN
uv run pre-commit install

uv run ruff check . && uv run ruff format --check .
uv run pre-commit run no-data-files --all-files                           # refuses data files, as CI
uv run ty check                                                           # type check; CI fails on errors only
uv run pytest -m "not integration and not slow and not network"           # unit, as CI
uv run --with catboost==1.2.10 pytest tests/integration \
  -m "integration and not slow and not network and not regression"        # integration, as CI (needs catboost)
uv run --with catboost==1.2.10 pytest tests/integration -m regression     # golden check
SYNTHDATA_UPDATE_GOLDEN=1 uv run --with catboost==1.2.10 pytest tests/integration -m regression  # re-record
scripts/scheduled_tests.sh                                                # GPU box: sidecar generators + golden check

uv run synthdata-run --config configs/config_hepatitis.yaml               # full pipeline
uv run synthdata-run --config configs/config_sim.yaml --detach            # long run in background
```

- Golden references live in `tests/integration/fixtures/golden/baseline_run_<os>_<device>.csv`. Linux CUDA is canonical, Linux CPU secondary; other platforms skip. When a PR changes a metric or generator on purpose, re-record on the Linux GPU machine and commit the CSV with the change (or say in the PR that it needs re-recording).
- Run the golden check after any dependency or submodule bump.
- ty is beta and pinned in the dev group. Its warnings include a known false positive on pandas (a list passed as `columns=`); fix new errors rather than adding `# ty: ignore`, and when an ignore is unavoidable give the reason on the same line.
- If a container cannot reach download.pytorch.org, `uv sync` fails on the CUDA torch index; export requirements without `+cu128`/`nvidia-*` and `uv pip install --no-sources` instead.

## Config

One YAML file per dataset is the single source of truth; `synthdata/config.py` defines and documents every key, and an unknown or renamed key raises. `output_dir` is the one output root (the per-stage `output_dir` keys only locate experiments from before 0.46.0). Main sections: `data` (paths, target, column roles from the variable schema, split, readiness), `imputation`, `generation` (models, `n_samples` where null = train size, `match_class_prior`, `n_replicates`, `hpo`), `compute` (workers, cores, memory, GPU slots), `evaluation` (metric lists by type, `class_averaging`, `rank_weights` with the four keys `fidelity`, `utility`, `privacy`, `fairness`, `external_datasets`, `equalize_size`, `ranking_agreement`), `plots`, `disclosure` (`min_cell_count`, the smallest real count the shareable files print). Column types come only from the variable schema, never from guessing.

## Pipeline invariants

Break any of these and results are invalid even if every test runs. When you change the split, an imputer, the column handling before evaluation or the distance privacy scores, extend the matching property in `tests/unit/test_properties.py` (derandomized, bounded examples, generated data only) rather than adding one more fixed example:

- Split by patient (60/20/20 search-train, tuning, holdout), stratified. No patient spans splits.
- Imputers are fitted on training rows only: search-train for HPO, all train for final fits. Holdout never reaches imputation, HPO or generation (canary tests in `test_reproducibility_and_leakage.py` check this). That includes which holdout columns have gaps: miceforest and missforest model every feature column they can learn from the fit rows (`imputation.model_columns: all`), or with `needed` fill the other rows with a second imputer; the imputer that fills the training rows never has a model set chosen from the rows it is applied to. Preprocessing statistics (outlier masking, missing indicators) come from search-train rows.
- HPO fits on search-train and scores on tuning with a train-on-synthetic, test-on-real objective of a fixed XGBoost (`generation.hpo.objective`, default `auto`, picked per model from `objective_candidates` by a fixed rule; see `choose_objective` in `generation/hpo.py`). Trials failing constraint screens (copies, missing categories or classes, out-of-range values, `protected_share_gap`) are never selected; if none pass, the model falls back to synthcity defaults.
- Evaluation uses the holdout, next to two baselines (copy of train, independent marginals) that must land where expected (`checks.csv`).
- Seeds are fixed everywhere, including SynthEval's random metrics. Same config and `cores_per_worker` give identical numbers. The one exception is the differentially private generators, whose noise cannot be seeded.
- A rerun loses nothing: evaluation archives the earlier evaluation whole before it writes (`evaluation.archive_previous_evaluation`), generation archives a set before fitting it again and keeps `released/` to the current sets, and every other rewritten output goes through `utils.versioned_write` (the one exception is `sensitivity_index.csv`, a listing every stage writes again in place). `tests/integration/test_archived_outputs.py` reruns an experiment and fails when a file of the first run is neither where it was nor in `superseded/`; `test_layout_migration.py` does the same for `synthdata-migrate-layout`.
- The ranking-agreement panel (`evaluation/ranking_agreement.py`) is a fixed ruler: its models and settings never depend on the dataset, both sides of a comparison are fitted on the same number of rows, and it is reported, never read by the generator ranking.
- Ranks use only metrics that separate a copy of train from an independent draw; copy-blind metrics are reported but unranked (see verification.md).
- Every metric has one of four types (`catalog.METRIC_TYPES`: fidelity, utility, privacy, fairness) by one rule: a direct comparison of distributions is fidelity, a fitted model or analysis compared with real data is utility, closeness to training records is privacy. A new metric gets its type in `catalog.py` (SynthEval results in `SYNTHEVAL_FIDELITY_RESULTS` / `SYNTHEVAL_UTILITY_RESULTS`; an unlisted one stops the evaluation) and a line in verification.md, row "Evaluation dimensions". The Pareto front is over fidelity, utility and privacy (`primary.PARETO_DIMS`); fairness counts in the overall score only.
- A real-trained reference model is fitted on as many real rows as the synthetic datasets have: take its rows from `sizes.size_matched_real_rows` (or the train-copy baseline), never the whole train split, when its score is compared with a synthetic-trained model's.
- Every dataset is scored on the same number of synthetic rows, the reference size (`generation.n_samples`): `evaluation/sizes.py` cuts a larger one to that size before any metric runs; an external one with fewer rows (or any larger one with `evaluation.equalize_size: false`) is scored but kept out of the ranked table (`combined_evaluation.csv`) and written to `unranked_datasets.csv`, so code that ranks, recommends or scales across models must read the ranked table only. Outputs are evidence: new code that must take a file out of an output folder moves it with `utils.archive_superseded` (to `superseded/<UTC time>/`) instead of deleting it, as evaluation does for model cards and for tables a re-evaluation no longer writes. Many metrics move with the row count alone (verification.md, "Synthetic sample size"), so a metric or step that takes synthetic data must take it from `run_evaluation`'s equalised datasets, never from the files.

## Pitfalls

- TabPFN unsupervised generation costs roughly columns squared; hours per fit on the simulated data (~680 columns; 6.5 h with upstream's 3 permutations, the backend uses 1) and very long on LORIS (~1090). Turn `generation.tabpfn.enabled` off for wide data.
- DomiasMIA_prior fails on wide data (singular KDE) and is opt-in only.
- On wide, small datasets (LORIS) HPO trials can all fail screens because generators are undertrained in short budgets; check `hpo` logs before trusting `_hpo` models.
- `torch` results differ by OS and device, so compare numbers only within one platform.
- scikit-learn's default neighbour search on wide tables returns zero and equal distances off by up to about 1e-6. A score that compares distances with `<` or `==` must take them from `privacy_attacks._nearest` (exact), not from `NearestNeighbors` directly.
- A norm or distance between two estimated matrices (such as `corr_mat_diff_holdout`) carries their sampling noise as a positive term, and the standard bootstrap is not consistent for it near zero. Do not use the metric recomputed on a resample as the bootstrap draw: it sits above the point value and has a noise term real sampling lacks. Build the draw from its noise terms (`association.second_order_draws`), and check any new noise model against independent draws of simulated data before relying on it.
- One run per output root: a lock in `<output root>/logs/run.lock` stops a second concurrent run.
- Never build an output path by hand. An experiment's folders come from `experiment.experiment_paths` (an `Experiment` has them), and what belongs outside the stage folder it is handed comes from `synthdata/layout.py`: `released_dir(generation_dir)`, `report_path(evaluation_dir)`, `cache_dir(stage_dir)` for anything recomputable, `archive_root(folder)`. Those work for an experiment of the layout before 0.46.0 and for a bare folder too; `stage_dir / "released"` or `evaluation_dir / "report.md"` does not. A new kind of output needs a place in `layout.py`, a line in `migrate.py` if the earlier layout had it elsewhere, and its row in the manual's folder tree.
- Every relative link written into `report.md` or a model card goes through `layout.link_target` (relative to the folder the page is written in, percent-encoded); `report._Links` wraps it for the report. `tests/integration/test_archived_outputs.py` and `test_layout_migration.py` open every link of the current pages and fail on one that points nowhere.
- A reused experiment id is checked, not trusted: `generation_record.json` (`synthdata/generation/record.py`) fingerprints the split, the imputed data and the settings each cached dataset and HPO study depends on, and generation or evaluation stops with `StaleOutputsError` when they differ. Changing the seed, split, imputation, HPO objective, screens or search space therefore needs a new experiment id. Only the keys in `record.BUDGET_KEYS` (trial and time budgets, storage paths) may change on a resume; a new `generation.hpo` key is fingerprinted unless you add it there on purpose, and a new setting that changes what a model generates must be added to `record.run_settings` or `record.unit_settings`.
- A dataset made outside the generate stage enters evaluation through `evaluation.external_datasets` (`evaluation/external.py`), never by copying a CSV into an experiment folder: the record skips files it does not list. Its origin (`sizes.EXTERNAL`, or `UNRECORDED` for a folder without a record) must reach every output that describes the dataset (report, model card, `dataset_sizes.csv`).
- Anything that reads synthetic CSVs from an experiment folder goes through `record.current_csvs` (or `record.latest_datasets` for the names alone), never a bare `glob("*.csv")`: the folder can hold sets from an earlier run with more replicates or other models. Never search an output folder recursively (`rglob`) for results either: every output folder can have a `superseded/` folder with earlier runs' files of the same names. Generation decides whether a CSV is cached data with `record.cache_is_trusted`, not by the file being there.
- `hpo.run_study` returns `{}` only for a finished search without a best trial (headroom skip, or completed trials that all failed a screen). A search with no completed trial raises `SearchIncomplete` and nothing is cached, so a rerun resumes it.
- A hyperparameter an HPO objective uses but does not search is not in `trial.params`: store it in the trial's `held_params` attribute (`hpo.HELD_PARAMS_ATTR`), which `run_study` returns with the best params, or the final fit will not match the trial.
- Create Optuna samplers through `hpo.make_sampler` / `hpo.create_study`: a sampler seeded with the plain seed on a study that already has trials repeats the earlier random draws.
- TabPFN telemetry is disabled by default (`TABPFN_DISABLE_TELEMETRY=1` in `synthdata/__init__.py`); keep it that way, the data are sensitive.

## Pull requests

- Use the conventional-commit style seen in the log: `fix(evaluation): ...`, `feat(generation): ...`, `docs(manual): ...`, `test(integration): ...`.
- Open PRs as drafts against `main`. Before every push, run what CI runs: `ruff check`, `ruff format --check`, the `no-data-files` pre-commit hook, `ty check`, the unit tests and the CPU integration tier (commands above, or the `verify` skill in `.claude/skills/verify/`). Skipping the type check or the integration tier has broken PRs before. GPU, sidecar and golden checks run on the Linux GPU box; say in the PR which checks ran and where.
- Describe what a reader would see change, and link the verification.md row for metric or generator changes.
- Every PR bumps `version` in `pyproject.toml` (and the `synthdata` entry in `uv.lock`) and adds an entry to [CHANGELOG.md](CHANGELOG.md): minor for new features, changed results or config edits users must make, patch for fixes that don't. The entry says what users see change, which config keys or output files moved, and whether a new experiment id or golden re-record is needed.
