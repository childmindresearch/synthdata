# End-to-end integration tests

These tests run the real pipeline CLIs (`synthdata-impute`, `-generate`, `-evaluate`, `-plot`) on a small committed dataset and check what they write. Unlike `tests/unit`, nothing is mocked.

## The fixture

`fixtures/clinic.csv` is a fully synthetic clinical-style table: 160 patients, 200 rows (a quarter of patients have a second visit), with numeric, binary, nominal and ordinal columns and a binary `target` drawn from a known logistic model. Some features have values missing completely at random; the target is never missing. `fixtures/make_fixture.py` regenerates it, and `fixtures/clinic_schema.csv` is its variable schema.

`fixtures/clinic_config.yaml` is the pipeline config. The harness (`conftest.py`) fills in `{root}` with a per-run scratch folder, so tests never touch `data/` or `output/` and need no network access.

## What runs where

The suite needs eight independent pipeline runs (`RUNS` in `conftest.py`). They start together on a thread pool when the session begins, each stage in its own subprocess limited to one math thread, so the suite takes about as long as the CPU work divided by the cores rather than the sum of the runs.

What a test module does to a finished run before its tests read the result is a follow-up of that run, declared with `@after_run("<run>")` in the test module: the archive test's second generation and evaluation, the migration test's move, evaluation and migration, and the six planted evaluations of the known-answer tests (`planted.py`, each in a process of its own on its own copy of the data folder, because loading a dataset rewrites the manifest in that folder). A follow-up starts on the same pool the moment its run ends. Written as an ordinary fixture it would wait for its module's first test and run alone on one core. When you add a slow step that prepares a run for a module's tests, make it a follow-up; several follow-ups of one run execute side by side, so at most one of them may write in the run's folders.

Only the `baseline` run uses the fixture's two worker processes, which covers the parallel scheduler; `rerun` uses one, and the two must give identical data and metrics. The `archive`, `legacy` and `imputed` runs use one as well: with more, each per-dataset step of an evaluation starts a fresh process, and on this small table the imports of those processes cost more than the work (one evaluation: 211 CPU-seconds with two workers, 78 with one).

| Run | Stages | Used by |
| --- | --- | --- |
| `baseline` | the pipeline defaults where CI can run them: impute (miceforest), generate (ARF, CTGAN, both with HPO, class quotas), evaluate (holdout TSTR with kappa, fairness gaps), plot | `test_pipeline_end_to_end.py`, reproducibility and canary comparisons |
| `rerun` | the same config again, no plots | same-seed reproducibility and cache reuse |
| `holdout_canary` | impute and generate on a copy whose held-out rows were shifted | test rows never reach imputation, HPO or generation |
| `indicator_only` | median/mode imputation, mostly-missing columns kept as indicators, ARF with HPO | CART fill of recorded rows, ARF's fixed `delta` |
| `cart_canary` | `indicator_only` on shifted held-out rows | test rows never reach the CART fill or ARF |
| `archive` | one ARF without a search, two seed replicates, with plots; the test then generates and evaluates the same experiment again with one replicate | `test_archived_outputs.py` |
| `legacy` | one ARF without a search, one replicate, with plots; the test moves its outputs into the layout from before 0.46.0, evaluates and plots again there, then runs `synthdata-migrate-layout` | `test_layout_migration.py` |
| `imputed` | imputation only, with MissForest | `test_metric_known_answers.py`, which scores the planted datasets of `planted.py` on its imputed splits; MissForest's fill |

| File | Marker | What it checks |
| --- | --- | --- |
| `test_pipeline_end_to_end.py` | `integration` | Three-way patient split, the three CPU imputers (miceforest fills with observed train values), missing indicators, generated data, class quotas, HPO (TSTR objective, constraint screens, searched epochs, pruner reports), every metric family in range (SynthCity, SynthEval, class metrics, Anonymeter, DCR/NNDR, holdout fairness gaps, TSTR kappa), ranks, the eight report sections and their links, plots, no stray files |
| `test_reproducibility_and_leakage.py` | `integration` | A second identical run gives identical data and metrics; generation reuses its cache and refuses a rerun with a changed setting; held-out rows don't leak into imputation, tuning or generation |
| `test_archived_outputs.py` | `integration` | A rerun of an experiment loses nothing: every file of the first run is unchanged in place or in a `superseded/<UTC time>/` folder (compared by SHA-256), the earlier evaluation is archived whole, `released/` and the report hold the current sets only, and `manifest.json` names the archive folders. The experiment is one folder with its stage subfolders, `cache/` and one archive, and every link of the current and of the archived report and model cards points to a file. |
| `test_layout_migration.py` | `integration` | An experiment in the layout from before 0.46.0 is evaluated and plotted where it is (archiving into its stage trees), then moved by the real command: no file's bytes are lost (SHA-256), the earlier trees are gone, the result has the folders a new experiment has, report and model card links point to the new places with the original pages kept, the per-tree archives are merged, the manifest records the move, and `synthdata-plot` runs on the moved experiment. |
| `test_metric_known_answers.py` | `integration` | Planted "copy of train" and "column-shuffled" datasets are scored in the right order; SynthEval role metrics are skipped when no sensitive or protected columns are declared |
| `test_files_stay_inside.py` | `integration` | No process of a run creates a file outside the run's folder, not even one it removes again, except listed ones without data. Every process is audited by `write_audit/sitecustomize.py`, which `stage_env` in `conftest.py` puts on `PYTHONPATH`. The audit sees what goes through Python; to look for files opened inside a C or C++ library, run a stage under `strace -f -e trace=openat,creat,mkdir,rename` on Linux. The sidecar tests make the same check for TabularARGN and CDTD |
| `test_run_command.py` | `integration` | `synthdata-run --detach` finishes in its own session after the command returns, and logs to a file (not on Windows) |
| `test_transfer_gap_outputs.py` | `integration` | The transfer gap columns of the `baseline` run follow the formula, put the train copy closer to real data than the marginals, and stay out of the ranking by default |
| `test_golden_metrics.py` | `integration`, `regression` | Every raw metric of the `baseline` run against `fixtures/golden/baseline_run_<platform>_<device>.csv`, within tolerances (tight for the baselines, loose for trained generators). Torch training differs between CPU and CUDA and between operating systems, so each platform keeps its own reference; without one the test is skipped. Linux with CUDA is the canonical reference, Linux CPU a secondary one for machines without a GPU. Opt-in: run it after a dependency or submodule bump; when a change is intended, rewrite the reference with `SYNTHDATA_UPDATE_GOLDEN=1` and commit it |
| `test_full_generators.py` | `integration`, `slow` | Every SynthCity model and TabPFN, with HPO (GPU recommended): every generator ran; a dataset left short by a class the model never made, and a search without a passing trial, are recorded where the manual says (`class_sampling.csv`, `checks.csv`, `dataset_sizes.csv`, the report) instead of failing the test; every scored dataset has the metric families of `test_pipeline_end_to_end.py`, ranks, a model card, and its rows in the per-dataset, ranking-agreement and feature-importance tables |
| `test_sidecar_generators.py` | `integration`, `slow` | TabularARGN and CDTD (on by default, each in its own environment) in one run: class quotas, evaluation and ranking; CDTD's wrapper against the authors' notebook recipe. Skipped without the environments, failed instead with `SYNTHDATA_REQUIRE_SIDECARS=1` |
| `test_dp_generators.py` | `integration`, `slow` | AIM and MST in their own environment: the privacy budget against the published formula, a planted dependence both must find, the release and its privacy record, evaluation and ranking. Skipped or failed without the environment, as above |

On a 4-core machine the non-slow suite takes about 11 minutes in one go. CI runs it as two jobs side by side (`.github/workflows/ci.yml`): `test_archived_outputs.py`, `test_layout_migration.py` and `test_metric_known_answers.py` in one, every other file in the other, about 8 minutes each on a 4-core runner, plus install. The longest chain of stages of one run sets that time, not the number of cores.

`scripts/scheduled_tests.sh` runs what CI leaves out on a Linux GPU box (augur or falco): it syncs the main and sidecar environments, then runs `test_sidecar_generators.py` and `test_dp_generators.py` with `SYNTHDATA_REQUIRE_SIDECARS=1` and the `regression` golden check. The script's header has a weekly cron line.

```bash
# What CI runs (needs catboost for RefiDiff imputation):
uv run --with catboost==1.2.10 pytest tests/integration -m "integration and not slow and not regression"

# Golden run (opt-in): did a dependency bump move any metric?
uv run --with catboost==1.2.10 pytest tests/integration -m regression

# Full-generator run on a GPU machine (needs a TabPFN token in .env):
uv sync
uv run --with catboost==1.2.10 pytest tests/integration -m slow
```

## Known bugs pinned as strict xfails

No test is marked this way at the moment. A test marked `xfail(strict=True)` describes behaviour the pipeline should have but doesn't yet. It fails until then. When the bug is fixed the test passes, `strict=True` turns that into a failure, and the marker must be removed so the test guards the fix from then on. Each marker's `reason` names the bug.
