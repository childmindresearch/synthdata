# Changelog

What changed in each release, for people running the pipeline. Every pull request bumps the version in `pyproject.toml` and adds its entry here, following [Semantic Versioning](https://semver.org/): while the version starts with 0, the middle number goes up for new features or changes that need a config edit or change results, and the last number for fixes that don't.

Each entry says what a user sees change, which config keys or output files are new, renamed or removed, and whether old results stay comparable (a change to a metric or generator needs a new experiment id and a re-recorded golden run).

## 0.61.0 (2026-12-24)

The synthetic data to share has the original labels of ordinal columns again. The pipeline replaces the labels of a column with an `ordinal_order` in the variable schema by their position, counted from 0, and `released/` used to show these codes: an age of `[60-70)` came out as `6`, which reads as six years. An ordinal target is now scored with the quadratic-weighted kappa that the manual describes. **Without an ordinal target** no score or rank changes, no model has to be fitted again, and no new experiment id is needed. **With one**, the kappa scores change, and ranks with them: run `synthdata-evaluate` again before comparing with an earlier run. No config key changes, and no golden re-record is needed.

### Fixed

- **`released/<model>.csv` holds the labels**, for every generator, AIM and MST included, and also in columns that are so often missing that only their indicator is modelled. The CSVs in `generation/`, which evaluation scores, keep the codes. Code of your own that reads the codes from `released/` has to read the labels instead.
- **Existing experiments**: run `synthdata-generate` again with the same config and `--experiment-id`. It reads the cached datasets, puts the labels into the earlier `released/` copies without a new fit, and moves the files with codes to `superseded/`. This also works for an experiment of a version that did not write `generation_record.json`. Copies you have already shared or exported still hold codes.
- **The fairness and privacy tables name the groups of an ordinal protected column by their labels**: `[50-60)` instead of `5` or, with `data.protected_bins`, `5-5`; merged levels read `[0-10) to [40-50)`. This covers `fairness_gaps_by_group.csv`, `privacy_subgroups.csv`, `privacy_subgroups_detail.csv`, the log disparity pages and the report. Run `synthdata-evaluate` again to get the names in an experiment that is already evaluated. A `protected_map` of your own still decides the names in log disparity.
- **Kappa is quadratic-weighted for an ordinal target**, so predicting a class next to the true one costs less than predicting one far away. The manual said so, but a target with an `ordinal_order` was never recognised as ordinal and got the unweighted kappa. This changes every kappa column of `tstr_holdout.csv` (`tstr_kappa`, `tsts_kappa`, the kappa transfer gap and its terms), the ranking that uses them, and the kappa logged by HPO. Kappa does not change for a nominal target or one with two classes, and macro AUPRC, macro-F1 and balanced accuracy do not change for any target.
- **An unfinished search on kappa is not continued across this change.** With an ordinal target of three or more classes and `tstr_kappa` as the HPO `objective` (or added to `objective_candidates`; it is not there by default), `synthdata-generate` stops when it would add trials to a search of an earlier version, whose trials were scored without the weights. Start a new experiment for it. The cached datasets of a finished search can still be reused.

### Changed

- **A dataset without gaps but with such labels now gets a `released/` copy too**; before, only the CSV with codes existed. `imputation.missing_indicators.remask_synthetic: false` still writes none.
- **`evaluation.external_datasets` refuses a file that holds labels where the training data holds codes** and says why: evaluation needs the codes, so a `released/` copy cannot be scored. When number labels could also be codes, it warns.
- **An ordinal target's `ordinal_order` has to list every value in the data**, as for an ordinal feature. A value it lacks stops the load with a message that names it.

## 0.60.1 (2026-12-24)

Documentation only. No metric, score, rank, output file or config key changes, and no new experiment id or golden re-record is needed.

### Added

- **A warning that CDTD can leak its training data**, in the manual, the `CDTDConfig` docstring and `docs/verification.md`. With its default training length it leaked far more than any other generator on the diabetes example. The manual says which metrics to read before sharing CDTD data, and which setting leaked less there. CDTD stays on by default, with the same settings.

## 0.60.0 (2026-12-24)

The repository has two example configs, both on public data that anyone can prepare and run: hepatitis (small, minutes on a CPU) and diabetes (larger, several visits per patient, three classes, for a GPU). No metric, score, rank, output file or config key changes, and no new experiment id or golden re-record is needed.

### Added

- **The diabetes example**: `configs/config_diabetes.yaml`, its variable schema and the public domain for the differentially private generators (`configs/schemas/diabetes_variable_schema.csv`, `diabetes_dp_domain.csv`), and `scripts/prepare_diabetes.py`, which downloads the "Diabetes 130-US hospitals" table (UCI id 296, or its copy on OpenML), checks it against the published counts and writes the sample that the config reads. The manual has the steps under "A larger run (diabetes example)", and explains what the domain file is for under "Why the domain must be public".

### Removed

- **`configs/config_sim.yaml` and `configs/config_loris.yaml`**, whose data were never distributed. A run that uses its own copy of either file is not affected. If you pass one of the two by its path in the repository, copy it out before you update. `config_diabetes.yaml` takes over as the template for data with repeated visits and explains the options that the two files explained; the search budgets for a wide table moved to the manual, "Setting HPO budgets".

## 0.59.3 (2026-12-24)

Cleanup: code that nothing used is gone, and the documentation matches the code again. No metric, score, rank, output file or config key changes, and no new experiment id or golden re-record is needed.

### Removed

- **Internal helpers that no command called**: `cached_csv` and `cached_json` (`utils`), `assess` (`data_readiness`; `assess_with_levels` stays), `g3_error` (`dependencies`; `rule_error` stays), `tstr_and_tsts_scores` (`custom_eval`; `dataset_tstr_scores` stays), `metric_overview_table` (`evaluation_plots`), `recorded_sha256` (`generation.record`), `sizes` and `ColumnDomain.missing_code` (`dp_domain`), and a few unused constants, arguments and loggers. Code of your own that imports one of them needs the function named here.
- **The dependencies `altair` and `openpyxl`**, which nothing imported. The next `uv sync` uninstalls them.

### Fixed

- **The manual** named the wrong place for `report.md` and for archived model cards, the wrong report section for the readiness findings, the older `generation.synthcity.names` where the shipped configs use `generation.models`, and a TabPFN install step that 0.59.0 made unnecessary. Its table of output checks lacked seven checks.
- **The metrics guide** lacked the transfer gap, ranking agreement, feature-importance agreement and two log-disparity columns, and gave the wrong rule for the groups left out of `privacy_subgroups.csv`.
- **Usage texts of the commands** named a config file that does not exist, and an error message and several comments pointed to notes outside the repository.

## 0.59.2 (2026-12-23)

CDTD uses the GPU on machines with drivers for CUDA 12.8, and an imputer that cannot run says so. No config key or output file changes, and no new experiment id or golden re-record is needed.

### Changed

- **CDTD's environment has a PyTorch for CUDA 12.8 on Linux x86_64** (2.11.0 instead of 2.14.1, which needs a driver for CUDA 13). With an older driver CDTD used to train on the CPU, for hours instead of minutes. The next run that includes CDTD downloads the new version; with `compute.sync_envs: false`, run `synthdata-setup --models cdtd` first. On the CPU the rows are the same as before. On a GPU they never repeated exactly (below), and training takes as long as before.

### Fixed

- **`imputation.method: tabimpute` now says that it does not work**, instead of failing with a missing-module error during imputation. The latest `tabimpute` (0.0.4) needs `tabpfn` 6.0.0, and the TabPFN generators need a newer version. `synthdata-run` stops before it starts when the impute stage is selected, and `synthdata-impute` stops with the same message unless it can reuse data that is already imputed; use `miceforest`, the default. Configs that name `tabimpute` still load, so finished experiments stay readable, and `--stages generate evaluate` still continues one from its imputed data. The manual, the shipped configs and docs/verification.md say so too.
- **The documentation said that CDTD repeats exactly with one seed. That holds on the CPU, not on a GPU**: two GPU fits with the same seed give similar datasets with different rows (docs/verification.md has the measurements and the cause). Nothing in the model changed.

## 0.59.1 (2026-12-23)

Rare cases around the training limit of 0.57.0, and DDPM on the CPU of a machine with a GPU. No metric value, score, rank or config key changes, and no new experiment id or golden re-record is needed.

### Fixed

- **A model whose library failed to load once blocked later reruns.** After the installation was repaired, the experiment stopped with `StaleOutputsError`, for every model. Its limit is now recorded as unknown, with a warning, and the other models go on. The model itself gets no new datasets in such a run, also when its library loads later on, because they were not checked against the earlier ones; the next run makes them. An experiment that an earlier version already recorded this way still needs a new id.
- **A tuned model could go missing without a word**: with best params of your own (`generation.hpo.best_params_path`) that hold nothing but a training length above the limit, it was left out as if no trial had passed the screens. It is fitted again, at the limit.
- **A model card could give the limited training length for a tuned dataset made before there was a limit.** Such a dataset is reused as it is. The card now gives the length from the best params and says that fits since 0.57.0 are held to the limit.
- **DDPM stopped with `device: cpu` on a machine that has a GPU**, because part of its network used the GPU all the same. Runs on the GPU, and on machines without one, were not affected and give the same rows.
- `tests/integration/test_dp_generators.py` still looked for the Bayesian network that 0.57.0 removed. CI does not run it, so only `scripts/scheduled_tests.sh` failed.

## 0.59.0 (2026-12-23)

Models are chosen in one list and set themselves up. Results do not change: every remaining model gets the same data, settings and seeds as before, existing experiment ids stay valid, and the golden references need no re-recording for this release. Existing configs keep working, unless they turn on TabPFGen, which is removed.

### Added

- **`generation.models`**: one list of the models to run, for example `[ctgan, arf, tabpfn, cdtd, mst]`. It replaces the on/off switches spread over the sections (`enabled`, `synthcity.names`, `dp.mechanisms`), which still work when the list is not set; a config where the two disagree stops at start-up. A misspelt name is met with the closest match. The shipped configs use the list.
- **`synthdata-setup`** installs what models need ahead of a run (`--config`, `--models` or `--all`): submodules, separate environments and TabPFN's weights. `--check` only reports, and `--list` shows every model. Run it once on a machine with internet access when the machine that trains has none.
- The manual describes how to add a generator (section 7).

### Changed

- **Plain `uv sync` installs everything the main environment needs**, TabPFN included. `--extra tabpfn` still works and adds nothing.
- `synthdata-generate` now makes the same checks as `synthdata-run`, so it no longer fails hours in on a missing environment. Both fetch an empty submodule themselves, show the download progress of a first install, need no internet access once the environments are in place, download TabPFN's weights before the run starts, so a missing `TABPFN_TOKEN` or license shows at once, and list every problem at once instead of stopping at the first.
- `compute.sync_envs: false` also stops TabPFN's weights from being downloaded during a run; get them with `synthdata-setup`.
- Inside the code, every generator implements one interface (`synthdata/generation/generator.py`) and is listed in one place (`registry.py`). The pipeline, setup check, generation record, dashboard and figures no longer name single models.

### Removed

- **TabPFGen** (`generation.tabpfgen`). It was off in every shipped config because its output is near-copies of training rows (docs/verification.md). A section that is switched off is ignored; one that is switched on stops the run at start-up. Finished experiments that hold it stay readable.

## 0.58.1 (2026-12-23)

Documentation only. No code, config key, output file or result changes, so no new experiment id or golden re-record is needed.

### Changed

- **The README is shorter and written in a more formal register**, with a list of references. The development commands and repository layout moved to `docs/development.md`.

## 0.58.0 (2026-12-23)

The privacy score ranks inference risk with a stronger attacker. **Privacy scores and overall ranks change for every run that uses the default `evaluation.primary_metrics`.** The synthetic data does not change, so no new experiment id is needed: evaluate the experiment again, and do not compare its privacy score or overall rank with those of earlier versions. The golden references are re-recorded.

### Added

- **`anonymeter_inference_full_record_risk`**: how much more often an attacker who knows every column of a person except one sensitive column guesses that column for training rows than for unseen ones (worst sensitive column). It needs `sensitive_columns` but no quasi-identifiers, and attacks every available row whatever `n_attacks` says. `privacy_attacks.csv`, the report and the model cards gain its rows (attack `inference_full_record`).

### Changed

- **It replaces `anonymeter_inference_risk` in the default primary metrics and in the shipped configs.** That attacker knows only the quasi-identifiers. When many people share the same values, even a copy of the training data scores near 0, so the metric had no scale and dropped out of the ranking. It is still computed and reported. A config that names it in `evaluation.primary_metrics` runs as before; to get the new ranking, replace the name.
- The README, the report, the metrics guide and the manual explain the two inference attacks.

### Fixed

- **`baseline_rate` and `reliable` of the inference attacks in `privacy_attacks.csv`.** Anonymeter mismatches its random guesses with the targets, so the baseline was far too low and `reliable` was always true. Expect `reliable: false` where one value of a sensitive column is very common. The report no longer warns about an inference attack that does no better than such guesses. The risks do not use this rate and do not change.
- **Inference risk of a numeric sensitive column with negative values.** Anonymeter counted every negative guess as correct, so even a copy of the training data scored near 0. Negative values now follow the same 5% rule as positive ones. `anonymeter_inference_risk` changes only for data with such a column.

## 0.57.0 (2026-12-23)

The config now sets the limit on every model's training length, tuned or not; the Bayesian network is gone; DDPM takes any category codes. **Remove `bayesian_network` from `generation.synthcity.names`**, or the run stops at start-up. **Untuned CTGAN, TVAE, RTVAE and ARF change unless `generation.hpo.epoch_ranges` lists them**, and so can their tuned versions, because the first trial of their search changes. An experiment that holds one of those needs a new experiment id: a rerun stops with `StaleOutputsError`, which names the models. The other models give the same numbers. The golden references are re-recorded, because the fixture's Bayesian network is replaced by ARF.

### Changed

- **One limit on training length per model.** The top of a model's range is the most any fit of it trains for: the search, the tuned fit and the untuned model, with the search on or off. The range is the `generation.hpo.epoch_ranges` entry, else the library's own. The second case did not apply to untuned models before, so without an entry they trained longer than the search allowed: CTGAN 2000 epochs instead of 1000, TVAE and RTVAE 1000 instead of 500, ARF 10 adversarial rounds instead of 5. The first trial of a search is now really the untuned model for these four; its training length was drawn at random before.
- `generation.hpo.epoch_ranges` accepts `arf` (adversarial rounds) and now also caps the untuned TabPFGen variants (off by default).
- **A config that contradicts the limit stops at start-up**: a range whose steps never reach its top (`[25, 140, 25]`), an entry for a model it does not apply to (a misspelt name was ignored before), and a `generation.hpo.final_n_iter_override` above the top of a listed model. Best params read from a file of your own (`generation.hpo.best_params_path`) are held to the top of a listed model, with a warning, and trials taken over by `generation.hpo.warm_start` to the top of this run's range; both could train longer before.

### Removed

- **The Bayesian network** (`bayesian_network`). Its search had nothing to tune, it did not scale to wide tables, and it stopped on a column that is constant in the train rows. Finished experiments that hold it stay readable.

### Fixed

- **DDPM stopped on category columns stored as numbers** with 15 or more distinct values, unless the codes were exactly 0, 1, 2, ... without a gap (codes 1 to 20 failed too). Half-step codes (0, 0.5, 1, ...) did not stop it, but every half was cut to the whole number below. Any codes work now, so they no longer need to be stored as text. Columns that worked before give the same rows. **An experiment with DDPM and such a half-step column needs a new experiment id**: a rerun cannot tell and would reuse the old sets.

## 0.56.0 (2026-12-23)

Real rows no longer reach the system temp folder, shared memory or the home folder. **If you ran an earlier version on sensitive data, look for the copies it left and delete them**: the user manual, section "Where temporary files go", has the commands. No config key, metric value or rank changes, and no new experiment id or golden re-record is needed.

### Fixed

- **TabularARGN left a copy of its training rows in the home folder after every fit.** Its library loads the rows with Hugging Face `datasets`, which copies them to `~/.cache/huggingface/datasets/parquet/` and never removes them, also after a run that finished. The columns had code names and the numbers were split into digits, but the values can be read back. The copy now goes to the data folder's `scratch/` and is removed with the fit.
- **Temporary files with real rows went to `/tmp` and `/dev/shm`.** TabularARGN kept its working folder in `/tmp`, joblib put arrays over 1 MB in `/dev/shm`, and the pipeline's worker processes returned their results through `/tmp`. They were removed at the end, but a killed run left them. Every command now sends the temporary files of its whole process tree to `<data_dir>/data_v_<version>/scratch/`, readable by your user only, before it reads the first row. The next command on the same data removes what a killed run left there.
- A leftover scratch folder is recognized also when its process number has been given to another process since, or when the killed process is still listed as defunct. Both are common in containers.
- `synthdata-export` treated the settings files of the per-class SynthEval passes (`syntheval_ovr_<class>_preset.json`, `syntheval_binary_target_preset.json`) as real rows, because they had no sensitivity rule. They hold the same fixed metric settings as `syntheval_preset.json` and now have its tier, `aggregate`.

### Changed

- Commands override `TMPDIR` for themselves, and the data folder needs room for the temporary files. If it is not writable, a command stops instead of using the system temp folder. The table that shares out the GPUs stays in the system temp folder only when the data folder is on a network drive; it holds no data.

## 0.55.2 (2026-12-22)

Two corrections to files meant for sharing. No metric, score, rank, synthetic dataset or config key changes, so no new experiment id or golden re-record is needed. Run `synthdata-plot` on a finished run to rewrite its report and model cards; they leave out error text that an earlier version stored. Evaluate it again if its `checks.csv` has a `screens_ran` or `data_checks_ran` row, because that file keeps the text until then.

### Fixed

- **The model cards of AIM and MST said "no differential privacy".** They now state the guarantee from `released/<name>_privacy.json`: epsilon, delta, the privacy unit and the rows per patient, that it covers the released file and neither the scored copy nor the card's figures, and that epsilons add up over every released file. A card says so when the guarantee does not hold, with the reasons, and claims none when the record is missing or unreadable. The cards of all other models are unchanged. The report's privacy section points to these records.
- **Error text could reach shareable files.** An error's message can quote a real value. `checks.csv` (`screens_ran`, `data_checks_ran`), the log-disparity table of `report.md` and the experiment's `manifest.json` (`generation_plot_failed`) now give the error's type only, and SynthEval's checkpoint files no longer hold it. The message is in the run log. A `checks.csv`, `report.md`, model card, `manifest.json` or checkpoint of an earlier version that still holds such a message is now listed as `real-detail`, so `synthdata-export` leaves it out by default.

## 0.55.1 (2026-12-22)

The class-share check no longer warns about differentially private models for learning what they were given. Only `checks.csv`, the report and the model cards change, and only for runs with `generation.dp` on data with several rows per patient: no metric value, score, rank or synthetic dataset moves, no config key changes, and no new experiment id or golden re-record is needed. Evaluate an experiment again to get the corrected warnings.

### Fixed

- **`class_shares_match_train` compared MST and AIM with the wrong class shares.** They learn from at most `generation.dp.max_rows_per_patient` rows of each patient, so patients with many rows count for less and the class shares differ from the train split's. The check compared them with the train split all the same and warned about nearly every one of these datasets. It now compares them with the expected class shares of the rows they learn from; the `detail` column says so. A model that misses those shares by more than 2 points still warns. If the shares cannot be worked out, the evaluation goes on: these datasets get a warning that the check could not run, and the report and the model cards say so. All other models are compared with the train split as before.

### Added

- **The report says when these models learned from a different population.** Section 3 (Fidelity) names the models, how many of the training rows they used and how far that alone moves the class shares; each of these models' cards says the same under "Trained on". Every score still compares them with the same real rows as the other models; what that costs was measured on a public table (docs/verification.md, row "mst, aim").

## 0.55.0 (2026-12-22)

`report.md` and the README are easier to digest. No metric, score, rank, config key or output file changes, so no new experiment id or golden re-record is needed. Run `synthdata-plot` on a finished run to rewrite its report; the earlier one moves to `superseded/`.

### Changed

- **Each section of the report opens on its answer.** Explanations, secondary tables, most figures and the file index are in collapsed blocks. Nothing is removed from the file.
- A table at the top says which question each section answers.
- "At a glance" compares the recommended model, the models tied with it and the two baselines in one table, and groups the output-check warnings by check. Run details are collapsed; notes on datasets made outside the experiment, without a generation record, or with another number of rows stay in view.
- The holdout TSTR table shows the main scores first; per-class scores, TSTS and the transfer gap are one click away.
- **The README is reorganized to be easier to scan.** It opens with a diagram and a table of where to find things, and uses short sections and tables in place of long paragraphs. Details of each stage are linked in the user manual. The notes on older and exploratory code moved to `docs/legacy.md`.
- **The README summarizes the privacy attacks**, and the metrics guide has a new section on how each Anonymeter attack works: what it assumes, when it succeeds and how the risk is computed against the holdout.

### Added

- The privacy section explains what each Anonymeter attack assumes, does and counts as success.

### Fixed

- The user manual and the metrics guide now describe Anonymeter's risk as measured against the attack on the holdout, and the manual says that linkability links the quasi-identifiers to every other column, as the code does.

## 0.54.1 (2026-12-22)

Follow-up to the plots of 0.54.0: what a redraw of a full run showed. Only figures and their labels change, no metric value, score or rank. `synthdata-plot` on a finished run redraws them.

### Fixed

- **Slice plots left out trials for categorical hyperparameters.** Trials that failed a sanity screen are drawn in grey, but Optuna's own plot skips them in the panels of categorical settings, so such a panel looked as if fewer trials had run. They are back, and a legend says what the grey trials are (they cannot be chosen).
- **The `performance.*.gt` panels said "higher is better"** although these scores come from models trained on real data. They say "reference: trained on real data" now.
- Long metric names break between their parts, not inside a word, and `top_features` says that it numbers the first 10 places only.

## 0.54.0 (2026-12-22)

The plots are easier to read, and a new figure shows which features predictive models rely on. No metric value changes. No score or rank changes either, unless `evaluation.primary_metrics` lists one of the `priv_loss_*` metrics, which no shipped config does (see Fixed). A new experiment id or golden re-record is not needed. To redraw the plots of a finished run, run `synthdata-plot` on it; the earlier figures move to `superseded/`. Run `uv sync` first: there is one new dependency, `adjustText`, which keeps the model names on a plot from covering each other.

### Added

- **`plots/evaluation/top_features.png`**, embedded in the report under "Do the same features matter?": the features that predictive models rely on when fitted on real rows, next to those they rely on when fitted on each synthetic dataset. It is drawn from `feature_importance.csv`. It names columns, so its sensitivity tier is `real-detail`; the text of the report still names none, and `synthdata-export` leaves the figure out below that tier.
- **The 3D trade-off page covers every combination of three dimensions**, fairness included. `rank_tradeoff_3d.html` has a button per combination (four with all four dimensions), and buttons for which models are named. Hover shows all scores of a point.
- **`metrics_<type>_unranked`**: the metrics reported without a rank have a figure of their own, linked from the report, and `metrics_<type>` keeps the ranked ones.

### Changed

- **Trade-off plots.** A crowded part is enlarged in a second panel, names no longer overlap, the legend is below the plot, and the axes are long enough for every interval. The shade is the overall score; a dotted line joins a tuned model to its untuned version. Names in bold are on the Pareto front (rings before).
- **Metric overviews** show the single seeds instead of a 95% interval of their mean. From three seeds that interval ran past what a share or an AUC can be and flattened the differences between models. The intervals of the scores are still in the report's tables and `ranking_summary.csv`.
- **Distribution figures** (`data/`, `imputation/`, `generation/`). A column with more than 20 levels gets a panel as wide as the figure with every bar named; before, only some bars were, and a bar could be read as its neighbor. Real and synthetic share their bin edges, synthetic values far outside the real range are counted in a note instead of stretching the axis, whole numbers over a short range get one bar per value, numbers inside level names sort by value, and each generation panel gives the column's difference.
- **The report embeds one distribution figure per model** and links those of the other seeds.
- **HPO pages** name the model, the objective and its direction. Slice plots wrap into rows of four.
- **Log-disparity pages** say "No base data", "No info" and "Too few rows" where they showed -8888888, -9999999 and -7777777. This applies to runs evaluated from this version on.

### Fixed

- **Models were in reverse order in some metric overviews.** A figure with an even number of rows was upside down compared with the others; each name still stood next to its own values.
- **The title of `priv_loss_eps` could say "higher is better"**, which made the copy of the training data look like the most private dataset. It and the two other privacy losses say "closer to 0 is better", as SynthEval scores them. `sanity.data_mismatch.score` says "lower" when it is 0 for every model. Both corrections are in `metric_directions.csv` and need a new evaluation to show. The default scores do not read a direction from this file, but a `priv_loss_*` metric listed in `evaluation.primary_metrics` does: if every model's value had the same sign, it was scored as higher (or lower) is better, and now by its distance to 0. Evaluate such a run again before comparing it with a new one.
- **A search whose trials all scored the same lost its slice plot** along with the parameter importances, which cannot be computed for it.

## 0.53.1 (2026-12-22)

A finished run no longer leaves defunct ("zombie") processes behind in a container. Nothing else changes: no config key, output file, metric value or rank moves, and no new experiment id or golden re-record is needed.

### Fixed

- **Pipeline processes stop their own helper processes before they end.** Python and joblib each start a small helper beside a process that uses worker pools, and do not wait for it. A normal Linux system clears such a helper at once. A container started without an init process never does, so each scored dataset, each stage and each TabularARGN fit left one or two zombies until the container restarted. They use no memory or CPU, but each holds a process number, and containers limit those.
- `scripts/profile_hpo.py` waits for the `nvidia-smi` it stops, which had left one zombie per run.

Two cases still need an init process in the container (`docker run --init` or `podman run --init`): a run started with `--detach` leaves one entry, its own, and a process that is killed cannot clean up. A TabularARGN environment kept outside the repository (`generation.tabularargn.env_dir`) also goes without the cleanup. The user manual's troubleshooting table says so.

## 0.53.0 (2026-12-22)

Ordinal protected columns, such as age brackets, now count in the fairness score. **Results change only for a dataset with a protected column that has an `ordinal_order` in the variable schema, more than two levels and no `data.protected_bins` entry.** For such a dataset, evaluate the experiment again to get the corrected fairness scores and ranks; the synthetic data does not change, so no new experiment id is needed. Do not compare its fairness scores or overall ranks with those of earlier versions. Everything else gives the same numbers, and the golden references do not need re-recording: the fixture's protected columns are a nominal one and a binned one.

### Fixed

- **The holdout fairness gaps and the per-group privacy scores left out ordinal protected columns.** Only nominal columns were passed on as having groups, so an ordinal column, stored as integer codes, was taken for a numeric column without bins. `demographic_parity_gap_error` is a primary metric, so the fairness score and the overall ranking ignored the column, and only a log line said so. Each level with at least 5% of the train rows is now a group, as it already was in SynthEval's own gap metrics. The classifiers still read the column as ordered. `fairness_gaps_by_group.csv`, `privacy_subgroups.csv` and `privacy_subgroups_detail.csv` gain the rows of these groups, named by the column's codes (the `ordinal_order` counted from 0).
- A config that worked around this with `data.protected_bins` on the codes keeps its groups and its scores.

### Added

- **A protected column that cannot be used is a warning in the report.** Two new rows in `checks.csv`, listed under "Read with care", name the protected columns that have no scored group: `fairness_gaps_cover_protected_columns` and `subgroup_privacy_covers_protected_columns`. They appear only as warnings, for example when every level of a column holds under 5% of the rows, or when one of the two values of a yes/no column does (no per-group privacy gap then). With `--strict-checks`, such a run now ends with an error, as for any warning.

## 0.52.5 (2026-12-22)

For people working on the code with Claude Code. Nothing in the pipeline changes: no config key, output file, metric value or rank moves, and no new experiment id or golden re-record is needed.

### Fixed

- **The Stop hook shows the agent what failed.** When a check failed, the message held the last 60 lines of the whole log, which were type-check warnings even when the lint check had failed. It now holds the output of each check that failed, without the type-check warnings (they do not fail the check), and says how much was left out. The full log still holds the output of every check, with one line for each type-check finding (`uv run ty check` shows the code around it).

## 0.52.4 (2026-12-21)

Rules for people and coding agents change, so that the same checks do not run several times over. Nothing in the pipeline or the tests changes: no config key, output file, metric value or rank moves, and no new experiment id or golden re-record is needed.

### Changed

- **The Stop hook of Claude Code no longer runs the unit tests.** After a turn that changed files it runs `scripts/check.sh --static` (new option: lint, format, the wording and data-file rules, the type check). Before, it ran every unit test after each such turn, also right after they had passed on the same files. The unit tests that cover a change are run while working, and all of them once before a push. `scripts/check.sh` without the option is unchanged.
- **The `verify` skill runs once before a push**, and a check that passed is not repeated until a file it covers changes.
- **A push that changes only Markdown files and the version number may leave the integration tests to CI**, which still runs them. `scripts/check.sh` is still run before such a push.

### Added

- **`AGENTS.md` has a "Working style" section**: how much to test (with no limit for hard bugs and for changes to metrics, data splits, imputation, leakage protection or privacy), staying in scope, checking the claims of other agents, and reporting what is still weak.

### Fixed

- `AGENTS.md` and the `verify` skill no longer tell agents to edit files that are closed to them; they say to propose the change.

## 0.52.3 (2026-12-21)

Corrects the times stated for 0.52.2. Nothing in the pipeline or the tests changes.

### Fixed

- **The 0.52.2 entry and `tests/integration/README.md` now state the CI times that were measured.** The integration tier in CI takes about 10 minutes instead of 21, not about 8: on the first CI run of 0.52.2 the two jobs took 9 min 23 s and 9 min 44 s, including install. The figures come from that single run.

## 0.52.2 (2026-12-21)

The integration tests run in about half the time. Nothing in the pipeline changes: no config key, output file, metric value or rank moves, and no new experiment id or golden re-record is needed.

### Changed

- **The integration tier in CI takes about 10 minutes instead of 21.** It had grown from about 8 minutes as the evaluation gained steps: the suite runs eleven evaluations, and after the eight parallel pipeline runs ended, about twelve minutes of further stages ran one at a time on one core. Three changes, none of which removes a test or changes an assertion (the 122 tests are the same):
  - The steps that prepare a finished run for one test module (the second generation and evaluation of the archive test, the move and migration of the layout test, the planted evaluations of the known-answer tests) now start when their run ends, beside the runs still going, instead of when their module's first test is reached. The planted evaluations each run in a process of their own (`tests/integration/planted.py`).
  - The `archive`, `legacy` and `imputed` fixture runs use one worker process. With two, every per-dataset step of an evaluation starts a fresh process, whose imports cost more than the work on the small fixture table. The parallel scheduler stays covered by the `baseline` run, whose data and metrics must equal those of the one-worker `rerun`.
  - CI runs the tier as two jobs side by side, "Integration (end-to-end pipeline)" and "Integration (reruns and known answers)". The first keeps the earlier job's name. A branch protection rule that requires the integration check should list both.
- Running the tier locally is the same command as before and takes about 11 minutes on four cores (21 before).

## 0.52.1 (2026-12-21)

Two rules for people and coding agents change. Nothing in the pipeline changes: no config key, output file, metric value or rank moves, and no new experiment id or golden re-record is needed.

### Changed

- **Existing tests may be edited when the reason is documented.** Claude Code no longer asks the person before each edit under `tests/`. Instead, a change to or removal of an existing test says, in the commit message and the pull request text, which test changed and why; `REVIEW.md` treats a test edit without a stated reason as a real finding. Skipping or loosening a test only to get a pass stays forbidden. The golden references, the test that compares against them (`tests/integration/test_golden_metrics.py`) and the tests of the guards themselves (`tests/unit/test_agent_hooks.py`, `tests/unit/test_check_wording.py`) stay closed to agents. A change to any of the closed files needs the maintainer's explicit approval of that specific change.

### Removed

- **The old reference branch is retired.** The branch of the earlier evaluation refactor was kept untouched for comparison; the code has since moved too far from it for that to be useful. The rule that protected it, its entry in the Claude Code settings and guard hook, and the last mention of it in the code are gone. Its last commit stays reachable under the tag `archive/final-release-evaluation`.

## 0.52.0 (2026-12-18)

A new utility metric, the transfer gap. It is reported in every run; no existing metric value, score or rank changes, and no new experiment id is needed. The golden references (Linux CUDA and CPU) are re-recorded with the six new columns; every value they held before is unchanged.

### Added

- **Transfer gap** (`synthdata/evaluation/transfer_gap.py`): how closely predictive modelling on a synthetic dataset behaves like modelling on real data, with the fixed TSTR classifier. `tstr_gap` is |TRTR − TSTR|, `tsts_gap` is |TSTS − the same 80% fit scored on the holdout|, and `transfer_gap` is their sum (0 = behaves like real data, lower is better), each in Cohen's kappa and in macro AUPRC. Holdout TSTR alone does not see a dataset whose target is easier or harder to predict than in real data; the second term does.
- `combined_evaluation.csv` has six new utility columns (`tstr_gap_*`, `tsts_gap_*`, `transfer_gap_*` with `kappa` and `macro_auprc`), outside the composite. `tstr_holdout.csv` has them too, with the values behind them: `trtr_*` (the classifier fitted on as many real train rows as the datasets have), `part_tstr_*` and the signed differences `trtr_minus_tstr_*` and `tsts_minus_part_tstr_*`. The report's TSTR table shows the same columns.
- **Ranking on it is opt-in**: name `transfer_gap_kappa` or `transfer_gap_macro_auprc` in `evaluation.primary_metrics`, in place of `tstr_macro_auprc` (the gap already counts the TSTR shortfall). It is then anchored between the two baselines like every primary metric and has holdout-resampling noise in the ranking bootstrap. The default primary set is unchanged. Changing the list changes the ranking, so use a new experiment id.

### Notes

- A gap is an absolute value of a difference of two noisy scores, so it is a little above 0 even for real rows, and its bootstrap draws are centred on the point value instead of being recomputed on each resample. Both are measured and described in `docs/verification.md`, row "Transfer gap".
- Holdout TSTR now makes two more fits per dataset (the 80% fit is scored on the holdout as well) and one for the real reference. They are small next to the rest of the evaluation.

## 0.51.2 (2026-12-18)

Guardrails for people and coding agents working on the repository. Nothing in the pipeline changes: no config key, output file, metric value or rank moves, and no new experiment id or golden re-record is needed.

### Added

- **A check for forbidden wording and files** (`scripts/check_wording.py`). It fails when a file, a path, a commit message or a pull request's title or text says where the target dataset comes from, or when a build script of the simulated data is committed. It runs in a new CI workflow ("Repository rules", also when a pull request's text is edited), as pre-commit and commit-msg hooks, and in `scripts/check.sh`. A machine can add private terms in the git-ignored `.repo-rules-local.txt`.
- **`scripts/check.sh`**, the fast checks in one command: ruff, the wording and data-file checks, the type check and the unit tests. The integration tier, and the GPU and golden checks, are unchanged and still needed before a push.
- **Claude Code settings and hooks** (`.claude/settings.json`, `.claude/hooks/`). Forced pushes, pushes to `feat/final-release-evaluation`, `git reset --hard` and merging a pull request are refused. Agents cannot edit the files that check their work (agent settings, hooks and skills, CI, the check scripts, the pre-commit config, the review rules, the golden references), and an edit to any other test asks the person first. When an agent's turn ends with changed files, `scripts/check.sh` runs and the agent is sent back to fix a failure. These apply to Claude Code sessions started in a clone; CI remains the check for everything else.
- **`.github/CODEOWNERS`**: changes to agent settings, CI, tests, the check scripts, `REVIEW.md` and `AGENTS.md` request the maintainer's review.
- **`REVIEW.md`**: what a code review should treat as a real finding here (leakage, unbalanced weights, undocumented deviations, hidden data problems, exposed sensitive content, weakened checks), with other remarks capped at five.
- **AGENTS.md, "Guardrails"**: the above in short, and the rule that a new metric's tests against its reference are written and reviewed before its code.

### Changed

- `uv run pre-commit install` now also installs the commit-msg hook. Run it again in an existing clone.
- ruff and ty also cover `.claude/hooks/`.
## 0.51.1 (2026-12-18)

Documentation for coding agents only. No code, config key, output file or result changes; no new experiment id or golden re-record is needed.

### Changed

- **AGENTS.md** is cut to what the code cannot show: rules with their reasons, the pipeline invariants and the traps that give wrong results without failing a test. Every remaining line was checked against the code.
  - Removed the Layout and Config sections (module, script and key lists that the code, `pyproject.toml` and the docstrings of `synthdata/config.py` already give, and that had fallen behind: several modules and four CLI commands were missing). Removed three pitfalls that the pipeline enforces or documents itself (the run lock, the opt-in status of `DomiasMIA_prior`, the legacy notebooks note that README.md carries).
  - The pre-push check commands are no longer repeated: they are listed once, in `.claude/skills/verify/SKILL.md`, and AGENTS.md points there.
  - Each rule now gives its reason in a sentence, and details that a function's docstring already holds (tier definitions, helper names, how the generation record is built, the functions of `synthdata/layout.py`) are replaced by the name of the place to read. The two statements of "outputs are evidence" are one rule.
  - Four rules that were in force but not written down here are added: fitted generators are not saved for sharing or taken out of the data environment; a change to a rule, command or trap updates AGENTS.md in the same PR and stale lines are deleted; a branch is brought up to date by merging `main`, not rebasing; column types come only from the variable schema (moved from the removed Config section).

## 0.51.0 (2026-12-16)

Also in this release: the golden references (Linux CUDA and CPU) are re-recorded for the changes of 0.38.0 to 0.48.0, and the runner of the differentially private generators no longer lets its compiled programs fill the memory on machines with a high `vm.max_map_count` (97 GB at 120 columns before, 16 GB after; no number changes). Timings from the first runs on the Linux GPU box are in `docs/verification.md` (rows "mst, aim", "Model-ranking agreement" and "Feature-importance agreement"). The all-generators test of the slow tier (`tests/integration/test_full_generators.py`) is brought up to date: it no longer asks every generator for a full dataset with both classes and every search for a tuned model, which the pipeline has not promised since short classes stay short and a search without a passing trial gives no tuned model, but that each shortfall is recorded in `class_sampling.csv`, `checks.csv`, `dataset_sizes.csv` and the report, and it now checks the current metric families, the model cards and the ranking-agreement and feature-importance tables for every scored dataset. With `generation.hpo.final_n_iter_override` set, a tuned model whose search had no passing trial was still fitted (at the overridden training length) and then left out of the evaluation, while the report said it was not fitted; it is now not fitted, as without the override. No score changes, since such a set was never evaluated.

The model-ranking agreement step now also reports whether predictive models rely on the same features when they are trained on a synthetic dataset as when they are trained on real data. It is a reported diagnostic: no metric value, score or rank changes. Evaluation takes longer (see Cost). An existing experiment can be evaluated again under the same id; the golden run does not move, as the combined table is unchanged. Reasons and measurements are in `docs/verification.md`, row "Feature-importance agreement".

### Added

- **Feature-importance agreement.** Every model of the 16-model panel is fitted on each dataset, and each feature's permutation importance is measured on the real holdout: the drop in macro AUPRC when that feature's values are shuffled among the holdout rows. The resulting lists of features, ordered by importance, are compared at their top (rank-biased overlap, and the shared share of the top 10 and top 20 features), for the panel's consensus list and model by model.
- **A real-against-real ceiling.** The real training rows are split several times into two halves that share no patient. Every synthetic dataset gives a piece as large as one half and is compared with all the real halves; the agreement between the two halves of a split is the ceiling. All fits therefore use half the rows, so the values are to be read against the ceiling and the chance level printed next to it.
- **Report**: a new part "Do the same features matter?" under "Does the ranking of predictive models carry over?", with the agreement per dataset, the spread between panel models, and the ceiling. It names no feature.
- **Checks** in `checks.csv`: `feature_importance_copy_at_ceiling` and `feature_importance_marginals_below_ceiling`. When the second one warns, the measure cannot tell a dataset without any feature-target relation from real data on this table (a weak signal or few rows), and the report says so above the agreement table.

### Config

- New keys under `evaluation.ranking_agreement`: `feature_importance` (default true), `importance_repeats` (shuffles per feature, default 5) and `importance_splits` (splits of the real rows into halves, default 5). A config without them gets the defaults; the three example configs list them. `feature_importance: false` skips the new part and leaves the rest of the step as it was.

### Output files

- `feature_importance_agreement.csv` and `feature_importance_ceiling.csv` (sensitivity tier `aggregate`): agreement per dataset and readout, and the ceiling with the chance level.
- `feature_importance.csv` (tier `real-detail`): every feature's importance per panel model and dataset, including the real halves and the consensus list. It shows how each real column relates to the target, so it is not in the shareable tier.

### Cost

- For every dataset and each of the `2 x importance_splits` real halves: one panel fit and `features x importance_repeats` predictions of the holdout per panel model. Measured at about 20 to 30 core-minutes per dataset with 350 features and 5,000 to 10,000 rows, and about an hour at 680 features. On the simulated clinical dataset (16 tasks, 6 workers) the part took 48 minutes. It runs through the same workers as the rest of the step.

### Limits

- On test data the measure told a dataset with about a third of its relationships destroyed from a sound one and did not detect a tenth. A first run with three fitted generators is in `docs/verification.md`: one seed and one replicate, so their order is not established. Agreement has not been measured on tables beyond about 350 features (only the cost has).

### Fixed

- **Model-ranking agreement no longer stops for every dataset when one dataset lacks a real column** (possible for an external dataset). That dataset is left out with a warning in the log and the others keep their tables, as in the feature-importance part.

## 0.50.0 (2026-12-15)

Fidelity is now its own evaluation dimension, next to utility, privacy and fairness. Until now every metric that was not privacy or fairness was filed as utility, so "does the data look like the real data" and "does work done on it give the real answer" shared one score. No metric's value changes; the type of about thirty metrics does, and with it every score built from the types. Results need a new experiment id and the golden run needs re-recording. Reasons for each choice are in `docs/verification.md`, row "Evaluation dimensions".

### Changed

- **Four metric types.** A metric that compares the synthetic data with the real data directly, without a task, is fidelity: the correlation and mutual-information differences, column distribution distances, PCA, propensity and detection scores, precision/recall/density/coverage, and the sanity checks. A metric that fits a model or runs an analysis and compares the result with real data stays utility: TSTR, TSTS, the libraries' classifier comparisons, feature-rank distance, augmentation. SynthEval labels all of its non-privacy results as utility, so the pipeline now files each result itself and stops with an error when SynthEval returns one it has no type for.
- **Two metrics moved to privacy**: synthcity's authenticity score (`stats.alpha_precision.authenticity_OC`, ranked in the earlier composite) and its share of exactly copied rows (`sanity.common_rows_proportion`, unranked). Both measure closeness to training records.
- **The ranking has four type scores.** `corr_mat_diff_holdout` is the primary fidelity metric and no longer counts in the utility score, which is now `tstr_macro_auprc` alone with the default primary set. The overall score is the weighted geometric mean of four scores. With the default equal weights privacy now carries a quarter of the weight, not a third, and a copy of the training rows scores 0.316 overall, up from 0.215 (its privacy score is at the 0.01 floor in both cases). To keep privacy at a third, set `rank_weights: {fidelity: 0.5, utility: 0.5, privacy: 1, fairness: 1}`.
- **The Pareto front is three-way**: a model is on it unless another model is at least as good on fidelity, utility and privacy and better on one. More models are on the front than on the earlier utility-privacy front. Fairness is not a front dimension (its primary metric often has no scale on small data, and each added dimension makes the front less selective); it still counts in the overall score. `pareto_share` in `ranking_summary.csv` follows the same definition; a bootstrap draw in which a front dimension has no scale (its baselines swapped) is left out of the share.
- **The earlier composite (`legacy` columns)** also has four types.
- **`report.md` has eight sections**: a new section 3, "Fidelity", holds the real-against-synthetic column comparison, the relationships between columns, the valid-value checks and the plot of every fidelity metric; Utility, Privacy evidence, Fairness, Data and preparation and the File index are now sections 4 to 8. Model cards have a Fidelity section.
- **`combined_evaluation.csv` is read back exactly** (`float_precision="round_trip"`). pandas' default parser can be one unit in the last place off, which was enough for the plot stage to draw a figure that differed from the one evaluation drew from the table in memory and to archive the first as replaced.
- **Config: `evaluation.rank_weights` needs four keys** (`fidelity`, `utility`, `privacy`, `fairness`). A config with the three earlier keys still loads: fidelity gets weight 1 and a warning is logged. Any other set of keys is an error. The three example configs are updated.
- **Config: `categories`** of `evaluation.synthcity`, `evaluation.syntheval` and `evaluation.custom` accepts `fidelity`. A config that lists `utility` without `fidelity` no longer runs the fidelity metrics and logs a warning saying so; an unknown category is an error.
- **A primary metric named with its earlier type** (`custom/utility/corr_mat_diff_holdout`) is refused when the config is loaded, with the new path in the message; the short name keeps working.

### Output files

- `combined_evaluation.csv`: the middle header level of the moved metrics is `fidelity` (or `privacy` for the two above), and there are new `__all__/fidelity/rank` and `legacy/fidelity/rank` columns. Code that reads a column by `(source, "utility", metric)` must use the new type.
- `ranking_summary.csv`: new `fidelity_mean`, `fidelity_ci_low`, `fidelity_ci_high` columns.
- `checks.csv`: new check `train_copy_beats_marginals_on_fidelity`.
- Plots: new `metrics_fidelity.png`; the trade-off plots are now one per pair of the four dimensions (`fidelity_vs_utility.png`, `fidelity_vs_privacy.png`, `fidelity_vs_fairness.png`, next to the three that existed), with the models on the three-way front ringed; the 3D plot's axes are fidelity, utility and privacy.

### Notes

- Evaluations from before this version can still be read (the dashboard and plots take the dimensions a table has), but their scores are not comparable with new ones.
- The HPO objective is unchanged (TSTR on the tuning split).
- The golden reference's column headers carry the metric types, so it needs re-recording on the Linux GPU machine even though no value moves.
## 0.49.0 (2026-12-15)

Two generators with a differential privacy guarantee, MST and AIM. They are off by default and nothing else changes: existing experiments, results and the golden reference stay as they are.

### Added

- **MST and AIM** (`generation.dp`, off by default), from the OpenDP Library, in their own environment `envs/opendp` (`uv sync --project envs/opendp`; `synthdata-run` installs and checks it like the other generator environments). One dataset per mechanism and privacy budget, named `mst_eps1`, `aim_eps0p5` and so on. Keys: `enabled`, `mechanisms`, `epsilons`, `delta` (1e-9), `privacy_unit` (`patient` or `row`), `max_rows_per_patient` (1), `domain` (`schema` or `data`), `domain_path`, `n_bins` (16), `mst_params`, `aim_params`, `env_dir`.
- **A public domain in the variable schema.** The guarantee needs the values each column can take to come from outside the data, so the schema CSV takes five optional fields: `levels`, `min`, `max`, `decimals`, `nullable`. They can go in the schema CSV or in a CSV of their own (`generation.dp.domain_path`). Use a separate file for a dataset that already has experiments: editing the schema file changes its fingerprint, which rebuilds the imputation cache and makes existing experiments need a new id. A run with `generation.dp.enabled` stops before any fit and names the columns that lack the fields. `domain: data` reads them from the training rows instead, for trying the generators out; the result is recorded as carrying no guarantee.
- **Files**: `released/<name>.csv` for these models has the original columns with missing values kept and as many rows as the model's own noisy row count. `released/<name>_privacy.json` (tier `aggregate`) records epsilon, delta, the privacy unit, the budget the mechanism ran at, the library version, and each setting of the run that breaks the guarantee (a domain read from the data, outlier masking, `data.remap_binary_one_two`).

### Notes

- These models are treated differently from the others so that nothing about the private rows bypasses the mechanism: they fit on the training rows before imputation with "missing" as a value, have no hyperparameter search, no class quotas and no numeric format learned from the training rows. The CSV evaluation scores is a second sample of the same fitted model at the size of every other model's; it is not for release.
- Every dataset released from the same rows spends its own epsilon, replicates included. A run logs a warning when `n_replicates` is above 1 and when `delta` is above 1 divided by the square of the training rows.
- **Not repeatable.** The library's noise takes no seed, so two runs of the same settings differ. These models are therefore not part of the golden reference.
- **Pinned to a pre-release build of OpenDP** (`0.16.0a20261213001`): the stable releases up to 0.16.0 stop with "insufficient budget for query" on most tables of more than about ten columns (a rounding error in the library's bookkeeping that raises instead of overspending). The pin moves to the first stable release that passes the new tests.
- Run time grows faster than the square of the number of columns. Measured on generated tables on the Linux GPU box (v0.51.0): MST 6 minutes at 60 columns, 38 minutes at 120 and 5.2 hours with 69 GB of RAM at 240; AIM 39 minutes at 30 columns and not finished after two hours at 60. Time a run before planning on a wide table.
- New tests with the real mechanisms in `tests/integration/test_dp_generators.py` (`-m slow`, run by `scripts/scheduled_tests.sh`). The Hepatitis schema does not have the new fields yet.
- Why this implementation, every difference from the papers, and what the guarantee does not cover are in [docs/verification.md](docs/verification.md), row "mst, aim".

## 0.48.0 (2026-12-14)

Evaluation now checks whether predictive models rank on each synthetic dataset as they do on real data. This is reported next to the generator ranking and does not change it. A second change makes real-trained reference models use as many rows as the synthetic datasets have; it only matters for configs that set `generation.n_samples` below the train size (see Changed).

### Added

- **Model-ranking agreement** (`evaluation.ranking_agreement`, on by default; needs a categorical target and a test split). A fixed panel of 16 classifiers (logistic regression at three strengths, naive Bayes, two decision trees, two random forests, extra trees, histogram gradient boosting, XGBoost at three depths, LightGBM, two neural networks; class-balanced row weights, macro AUPRC) is ranked on real data and on every dataset in two ways: **TSTR** (fitted on the dataset, scored on the holdout) and **synthetic only** (fitted on 80% of the dataset, scored on its other 20%, which is all a user of released data can do). Each is compared with a real ranking fitted on as many rows: Kendall's tau-b, Spearman's rho, the Synthetic Ranking Agreement of Jordon et al. 2018 (share of model pairs in the same order), the selection regret (real score lost by choosing the model that looks best on the dataset) and the optimism (how much better models look on the dataset's own rows than on the holdout), with 95% bootstrap intervals from `evaluation.ranking_bootstrap` draws over the scored rows.
- **A real-against-real ceiling.** The panel is fitted again on real rows `evaluation.ranking_agreement.ceiling_resamples` (default 20) times in two ways: on patient-bootstrap resamples of the training rows (ceiling of the TSTR ranking) and on other 80/20 splits of them (ceiling of the synthetic-only ranking). Their agreement with the real ranking is what a synthetic dataset can be compared against. `0` turns the ceiling off.
- **TabPFN as a seventeenth panel model**, opt-in with `evaluation.ranking_agreement.tabpfn: true` (needs the optional install and a GPU beyond about 1,000 rows). It takes no row weights, so it uses its own `balance_probabilities` option instead.
- **Files** in the evaluation folder, all tiered `aggregate`: `ranking_agreement.csv` (one row per dataset and comparison), `ranking_agreement_models.csv` (macro AUPRC of every panel model per dataset, with any fit error), `ranking_agreement_ceiling.csv`. The report has a new part in section 3, "Does the ranking of predictive models carry over?".
- **Two checks** in `checks.csv`: the train copy's TSTR Kendall tau must reach the lowest value among the ceiling resamples (`ranking_agreement_copy_at_ceiling`), and the independent marginals' must stay below it (`ranking_agreement_marginals_below_ceiling`).

### Changed

- **Real-trained references are fitted on as many rows as the synthetic datasets have.** Only configs with `generation.n_samples` below the train size are affected; with `n_samples: null` nothing changes. In those configs the real classifier behind the holdout fairness gap errors and the HPO real-data ceiling (and its headroom gate) were fitted on every real row while the synthetic-trained models had fewer, so part of each gap was the row count. Both now use a stratified subsample of `n_samples` real rows. For such a config the fairness gap errors and HPO ceiling values move: use a new experiment id. The integration fixture is such a config, so **the golden reference needs re-recording**.
- **New warning in `checks.csv`** (`library_real_reference_rows`) when `n_samples` is below the train size: SynthEval's and synthcity's utility metrics that train on real rows still use the whole training split, which their privacy metrics need. `--strict-checks` stops on it, as on any warning.

### Notes

- Evaluation takes longer: two panel fits per dataset, per ceiling resample and for the real rows. LightGBM in the panel is given the worker's thread limit (`compute.cores_per_worker`): its scikit-learn wrapper does not read `OMP_NUM_THREADS`, and several workers each starting a full set of threads made a sub-second fit take minutes. `enabled: false` skips the step.
- Assumptions and the reasons for each choice are in [docs/verification.md](docs/verification.md), row "Model-ranking agreement".

## 0.47.0 (2026-12-14)

The correlation metric in the ranking is now compared with the holdout and has a noise model. Utility and overall scores change, so results need a new experiment id and the golden run needs re-recording. Reasons, measurements and the alternatives tested are in `docs/verification.md` (row `corr_mat_diff_holdout`, and "Ranking noise").

### Added

- **`corr_mat_diff_holdout`** (custom utility metric, evaluator `holdout_correlation` in `evaluation.custom`, on by default): SynthEval's mixed correlation difference (Pearson, correlation ratio, Cramér's V) with the holdout as the real side. It is computed by a vectorised form of SynthEval's matrix that gives the same numbers and takes well under a second per dataset where SynthEval's own code takes about a minute on a wide table.
- **Noise for the correlation metric in the ranking bootstrap**: each draw recomputes the holdout's association matrix on the resampled patients. The metric recomputed on a resample is not used as the draw: for a squared distance near zero the standard bootstrap is not consistent (it adds the noise floor a second time and a term that real sampling does not have). The draw is built from the resample's quadratic noise term and its linear term around the training data's matrix, centred on the reported value (`association.second_order_draws`; reasons and references in `docs/verification.md`). `primary_metrics.csv` lists the metric with `noise_model` `holdout resample`. The log counts the draws; on a wide table they add a few minutes to an evaluation with the default 1000 draws.

### Changed

- **Default `evaluation.primary_metrics`**: `corr_mat_diff_holdout` replaces `corr_mat_diff`, also in the three example configs. Against the train split a copy of train scores exactly 0, which no generator can reach by sampling the population, so a perfect generator anchored below 1 (0.85 on simulated data) and a generator that repeated the training rows with a little noise scored above it. Against the holdout the copy is a fresh sample too and stays a fair top anchor. **Edit your own config** to get the new behaviour: a config that lists `corr_mat_diff` keeps ranking on it, with seed replicates as its only noise, and the report says so.
- **`corr_mat_diff`** (SynthEval) is still computed and reported as a diagnostic.
- **Legacy composite**: `corr_mat_diff_holdout` joins the custom utility group, so `legacy` columns move slightly.

### Known limits

- Against independent holdouts of simulated data the bootstrap spread of the anchored score was within 7% (1.07 times the truth for a perfect generator, 0.97 to 1.00 for degraded ones; 16 holdouts). The spread of the raw metric itself is up to 1.75 times too wide near the noise floor. Its noise is about 1% of its scale.
- The anchored scale is compressed near the top (a generator at a true relative distance of 0.81 scored 0.88); the order of models is unaffected.
- With missing or infinite values in the holdout or a synthetic dataset (imputation off), every column pair is computed on the rows where both have a value (SynthEval does this for Pearson and Cramér's V but gives no correlation ratio for a numeric column with a missing value, which would count as an association of 0 on one side only). When such a dataset is in the ranking, the metric has no holdout resampling in that run (logged): one dataset frozen at its table value would keep the shared holdout noise in its score.
- A holdout column that holds text and is not listed as categorical makes the metric skip itself with a warning.
- Cost grows with the total number of category levels: a column with thousands of levels makes the bootstrap slow (about 4 s per draw at 4,450 levels) and memory-hungry. Nothing caps this.
- On a very small holdout (a few dozen rows, as in the hepatitis example) the metric may be dropped as not separated beyond noise, which leaves utility on TSTR alone; the report says when that happens. Not checked on that example's real data.
- A config that lists `evaluation.custom.metrics` explicitly without `holdout_correlation` and keeps the default `primary_metrics` ranks utility without a correlation metric (logged, and shown as not computed in `primary_metrics.csv`), as for any other primary metric whose evaluator is switched off. Add `holdout_correlation` to the list, or name `corr_mat_diff` in `primary_metrics`.
- Not measured on real clinical data; on small data only the simulation named above.

## 0.46.0 (2026-12-13)

Everything one experiment produces is now in one folder, `<output_dir>/data_v_<version>/exp_v_<id>/`, with a subfolder per stage. Until now the same experiment was spread over four parallel trees (`synthetic_data/`, `evaluation/`, `plots/`, `experiments/`). No metric or generator changes, no golden re-record. **Existing experiments keep working where they are**; nothing is moved unless you run the new `synthdata-migrate-layout`. Configs written for earlier versions still load.

### Changed

- **Output layout.** New experiments are written as

  ```
  <output_dir>/data_v_<version>/
    latest.json
    dataset/reports/, dataset/plots/, dataset/superseded/     about the data, shared by every experiment
    exp_v_<id>/
      report.md, released/, manifest.json, config/
      generation/, evaluation/, plots/
      cache/generation/, cache/evaluation/
      superseded/<UTC time>/
  ```

  Where files went: `synthetic_data/.../exp_v_<id>/` is `generation/`, with `released/` on top of the experiment folder and `synthcity_workspace/` and `gpu_slots/` in `cache/generation/`. `evaluation/.../exp_v_<id>/` is `evaluation/`, with `report.md` on top and `syntheval_benchmark/` and `synthcity_workspace/` in `cache/evaluation/`. `plots/.../exp_v_<id>/` is `plots/`. `experiments/.../manifest.json` is `manifest.json`, the config snapshots are in `config/`, and `latest.json` is in the data-version folder. `imputation/data_v_<version>/` is `dataset/reports/` and `plots/data_v_<version>/dataset/` is `dataset/plots/`. File names inside the stage folders are unchanged. `data/` and `<output_dir>/logs/` are unchanged.
- **One config key for the output root: `output_dir`** (for example `output/sim`). The three configs in `configs/` use it. `generation.output_dir`, `evaluation.output_dir` and `plots.output_dir` are still read: a config without `output_dir` gets the folder above `generation.output_dir` as its root, which is where such configs put everything. Those three keys now only say where an experiment from before 0.46.0 has its stage trees.
- **One archive per experiment.** `superseded/<UTC time>/` (0.45.0) is now one folder per experiment, one for `dataset/` and one in the data folder, instead of one in every stage tree. What a rerun replaced is together under the paths it had in the experiment folder, so an archived `report.md` sits next to the tables, model cards and evaluation figures it links, and those links open from the archive. The report's file index has one row for it. `manifest.json` lists each folder once.
- **Results and cache are apart.** A stage folder holds results only; scratch and checkpoints are in `cache/`, which can be deleted at the cost of computing again.
- **Model cards link the report by its real relative path** (`../../report.md` in the new layout).
- **Sensitivity tiers (0.43.0) follow the new folders.** `sensitivity_index.csv` is in the experiment folder, next to `manifest.json`. The areas of an experiment are `generation`, `released`, `evaluation`, `plots`, `cache`, `config`, `superseded` and `experiment` (the files directly in the folder: report, manifest, index); the data-level ones are `imputation` (`dataset/reports`), `dataset_plots`, `dataset` and `dataset_superseded`. `synthdata-export` writes `report.md` to `<dest>/experiment/report.md`. A `superseded/` folder is `synthetic-rows` in an experiment and `real-detail` under `dataset/`, and is never exported, like `cache/`.
- The separate archive step of 0.44.0 for single evaluation tables and `unranked_datasets.csv` is covered by archiving the earlier evaluation whole (0.45.0); model cards of models no longer ranked are still archived on a report rewrite.
- The run dashboard, `synthdata-plot`, the report and the model cards find an experiment's folders through one function (`experiment.experiment_paths`), for both layouts.

### Added

- **`synthdata-migrate-layout`** moves experiments from before 0.46.0, and the data-level reports and figures of their data version, into the new layout (`--experiment-id`, `--all`, `--dry-run`). It deletes and overwrites nothing and refuses to run while a `synthdata-run` holds the output root. More than a move, and recorded: links in `report.md` and the model cards are rewritten for the new places, with the pages as the run wrote them kept in `superseded/<UTC time>/`; the archives of the stage trees are merged into the experiment's one archive, each `README.txt` kept and appended to the merged one; every move is listed in `config/layout_migration.json` and the manifest gets a `layout_migration` entry. An interrupted migration leaves `layout_migration.in_progress.json` behind, and the same command finishes it.
- `synthdata/layout.py` describes the tree and answers, from a stage folder alone, where its shareable copies, report, cache and archive are, for either layout.

### Fixed

- **A file written twice in one run could replace an earlier run's file without an archived copy** (0.45.0): when the first write came out identical and a later one did not, as for `column_differences.csv` after one model was refitted. The earlier file is now archived before the write that changes it.
- `synthdata-impute` moved a drift report left in the data folder by an old version over a newer one in the reports folder; the newer one is archived first. `profile_hpo` and `tune_tstr_xgboost` wrote their result files over those of an earlier run; they are archived first.
- Links in `report.md` and the model cards are percent-encoded, so a file name with a space or a parenthesis no longer ends the link early.
- The report's file index showed the `superseded/` row without a tier.
- A config section with nothing under it (`plots:` after its only key was removed) stopped the config from loading with an unrelated error. It now means the section's defaults.
- `verify_native_syntheval_artifacts` (run by `synthdata-plot`) looked for SynthEval's figures only at the absolute path recorded at evaluation time, so an experiment folder that was moved or copied failed the check. It now checks the experiment's current figures folder; the files are still compared by SHA-256.

### Assumptions and limits

- `synthdata-migrate-layout` moves the data-level reports and figures with the first experiment, so it also rewrites the links to them in the reports of the experiments it leaves where they are (the pages as written go to those experiments' `superseded/`). It plans every move before the first one and checks that each experiment belongs to the config's dataset. Study folders of `synthdata-imputation-benchmark` are not moved and do not count as outputs of the earlier layout. Only a running `synthdata-run` is detected; do not migrate while a stage command started by hand is running.
- A config that sets `output_dir` and keeps per-stage keys under another folder finds its earlier experiments, their manifests and data reports next to those per-stage folders, and migrates them into `output_dir`.
- `sensitivity_index.csv` (0.43.0) is a listing of the files that exist now: every stage writes it again in place, without an archived copy. It is the one output file a rerun overwrites; `synthdata-migrate-layout` does archive the one it replaces, because that one names the earlier folders.
- After `synthdata-generate` replaced or dropped a set, `report.md` is the earlier evaluation's report until `synthdata-evaluate` runs again; the generate stage logs a warning.
- An experiment counts as "from before 0.46.0" when its one folder does not exist and its manifest or a non-empty generation or evaluation tree of the earlier layout does. A data version whose reports or figures are in the earlier folders (`imputation/data_v_<version>/`, `plots/data_v_<version>/dataset/`) keeps using them, also for new experiments, until `synthdata-migrate-layout` is run; the report links them where they are.
- Code that builds on `load_config` and then changes `generation.output_dir` to send outputs elsewhere must now set `output_dir`: the output root is fixed when the config is loaded. `profile_hpo` writes to `<output_dir>/profile` by default (it was `output/<name>/profile`). `synthdata-imputation-benchmark` keeps its own `imputation.benchmark.output_dir`.
- The config snapshot and its hash leave out what is derived from other keys (an `output_dir` that equals the folder above `generation.output_dir`), so an experiment from 0.43.0 to 0.45.0 resumed or migrated with its unchanged config gets no second snapshot.
- `<output_dir>/logs/` stays outside the experiments: a log is one `synthdata-run`, starts before the experiment exists and can cover a run that fails before generation.
- Not rewritten by the migration: paths inside earlier `manifest.json` entries, logs, saved dashboard pages and archived reports and model cards. They describe the run that wrote them; `layout_migration.json` maps the earlier places to the new ones.
- The earlier layout's `latest.json` is moved once the experiment it names has moved. If a newer experiment already wrote the new pointer, the earlier file is left where it is.
- The migration needs the config the experiments were run with (same `data.version`, same output folders). It was tested on the integration fixture (an experiment with a second evaluation and its archives), not on a real multi-day experiment; run it with `--dry-run` first.
- A link in an archived report to a file that its run did not replace (a generation figure, the data reports, the data folder) is not inside the archive: it is the same path seen from the experiment folder.

## 0.45.0 (2026-12-13)

Outputs are evidence, so a rerun no longer deletes or overwrites what an earlier run of the same experiment or dataset version wrote. What a run replaces, or no longer produces, is moved to a `superseded/<UTC time>/` folder next to where it was, with a `README.txt` that lists each file and why it was moved. The folders the pipeline and the report read hold the current run's outputs only. No config key changes, no metric changes, no golden re-record. Results of a first run are unchanged; a rerun needs more disk space than before (see "Disk space").

### Changed

- **A second evaluation of an experiment archives the first.** `synthdata-evaluate` wrote `report.md`, every table, the model cards and the plot artifacts over the earlier evaluation's files. Before it writes anything it now moves all of them to `evaluation/.../superseded/<UTC time>/`, and the figures under `plots/.../evaluation/` to `plots/.../superseded/<UTC time>/evaluation/`. SynthEval's checkpoints (`syntheval_benchmark/`) and its own figures are copied instead of moved, because the new evaluation reuses the ones that are still valid; its figures of a set the new evaluation does not score are moved. The move happens after the checks that can stop an evaluation before it starts (imputed splits present, at least one dataset selected). This replaces the 0.40.0 behaviour of deleting optional tables the new evaluation did not write: such a table is in the archive, not in the folder.
- **A synthetic dataset that is fitted again is kept.** With `generation.force_retrain`, or when a cached CSV is unreadable, changed after it was written or not listed in `generation_record.json`, the earlier CSV and its `released/` copy were overwritten or deleted. They now move to `synthetic_data/.../superseded/<UTC time>/`, together with a copy of `generation_record.json` (which holds the SHA-256 of the archived CSV) and of `diagnostics/class_sampling.csv` as they were.
- **`released/` holds the current sets only.** After removing a model, lowering `generation.n_replicates` or turning a search off, the shareable copies of the sets the run no longer asks for stayed in `released/`, the folder the report points to for sharing. The generate stage now moves them to `superseded/`, and their real-against-synthetic figures as well. The scored CSVs of those sets stay in the generation folder as recorded cache (a run that asks for them again does not refit them and writes their shareable copies again); evaluation, plots and the report already left them out.
- **`generation_failures.json` of the earlier run is kept** (moved to `superseded/`) when a run starts its own list. `generation_record.json` and `hpo_best_params.json` are copied to `superseded/` before a run changes a value in them (a new entry alone is not a change).
- **Imputed data and splits that come out different are kept.** When the data is imputed again with other settings, or a reload gives another split under the same `data.version`, the earlier files (with the imputation cache key and the dataset manifest that describe them) move to `data/<name>/data_v_<version>/superseded/<UTC time>/`. Experiments generated from them can still be traced to the exact rows. The same holds for the search-phase imputed CSV of a run that no longer has a search phase, which used to be deleted.
- **Figures, the report, model cards and the data reports are only replaced when they differ.** `synthdata-plot` and the stages' own plotting write each file next to the existing one first: identical bytes leave the file untouched, other bytes move the earlier file to `superseded/` before the new one takes its place. So that the same figure gives the same file, Plotly pages get a fixed element id, PDF and SVG figures no longer carry the time they were saved, and the HPO parameter-importance figure uses a seeded evaluator (Optuna's fANOVA with `seed`; the default one is unseeded, so the figure differed on every redraw). A model card that differs from the one on disk only in the day it was written is left as it is.
- **One archive folder per command and output folder.** `synthdata-generate`, `synthdata-evaluate`, `synthdata-impute`, `synthdata-plot` and the data report commands each archive under one time, the command's start.
- **`manifest.json`** lists, per stage entry, the `superseded` folders that run created. The report's file index has a row for each `superseded/` folder, marked as not this run's results.

### Fixed

- **The report showed one seed's value as the mean for SynthEval's subgroup gap metrics.** In the report written by `synthdata-evaluate`, the table "Subgroup gap metrics" showed the first replicate's value next to a `seeds` count above 1; the report rewritten by `synthdata-plot` showed the mean and interval. Both now show the mean and interval. Found because the two reports are compared byte for byte before one replaces the other.
- **The utility section listed sets that were not evaluated.** The real-against-synthetic table and figures in `report.md` were taken from the figure folder whole, so a replicate or model dropped from the config still appeared there. Only the evaluated datasets are shown.
- `column_differences.csv` changed in the last digit of other models' columns each time one model was redrawn.

### Removed

- **The deletion of HPO trial generator checkpoints.** `run_study` deleted synthcity generator checkpoints of all but the best and the latest trial. The pipeline's own search never writes such files (only synthcity's `Benchmarks.evaluate` does, which is not used), so nothing changes on disk; the code and its two tests are gone, and `run_study` no longer takes `checkpoint_workspace` and `checkpoint_plugin`.

### Disk space

- Moving a file costs no time, but the earlier version stays on disk. An evaluation archive is the size of the evaluation folder without its scratch (tables, report, cards, plot artifacts, a copy of the SynthEval checkpoints). A refitted synthetic dataset keeps one more CSV and shareable copy per refit. Imputed data imputed again keeps the earlier CSVs (about six files the size of the dataset). Nothing is archived when a rerun changes nothing. `superseded/` folders are never read by the pipeline; delete them by hand when the evidence is no longer needed.

### Limits

- Not archived, by design: files that only grow (`manifest.json` entries, `optuna_studies.db` trials, logs, resource CSVs), per-run files named by their start time (logs, dashboard), pointers and bookkeeping rewritten in place (`latest.json`, `untuned_fit_seconds.json`, the load time and commit in `dataset_manifest.json`), scratch (`synthcity_workspace/`, `gpu_slots/`, temporary sidecar folders, RefiDiff's resume checkpoint, which is dropped when training finishes) and the imputation benchmark's study folder (it has its own identity check). SynthEval checkpoints that a later evaluation recomputes are replaced in place; the copy in the archive is the earlier state.
- Links inside an archived `report.md` are relative to the folder it was written in, so links to files outside the archived evaluation folder do not resolve from the archive. The `README.txt` says so; the files they point to are in the experiment's other folders or their `superseded/` folders.
- A second evaluation that fails or is stopped leaves the experiment without a current evaluation: the earlier one is in `superseded/` (the `README.txt` says why), not in the folder `synthdata-plot` reads. Rerun the evaluation; it reuses the checkpoints. Each attempt archives what the one before it wrote.
- SynthEval's checkpoints of sets an evaluation no longer scores stay in `syntheval_benchmark/` as cache; no report or manifest lists them. Static Plotly exports (`png`/`pdf` through kaleido) were not checked for byte stability; a figure that differs is archived, never lost.
- A run that reuses cached imputed data no longer rewrites the label-decoded views (`*_imputed_decoded.csv`) when they exist; it wrote them again from the cached values, which can differ from the written ones in a float's last digit.
- A report rewritten by `synthdata-plot` first mentions a `superseded/` folder created by that same rewrite on the next rewrite.
## 0.44.0 (2026-12-13)

Datasets made outside the pipeline (several models' sets merged into one, another tool's output) can now be evaluated properly, and no dataset is ranked on its number of rows. **Results change only for a dataset whose row count differs from `generation.n_samples`**: it is now scored on a subsample of that size. Datasets the generate stage wrote have that size, or fall a few rows short of it when a class quota could not be filled; those are scored and ranked as before (and now flagged), so a clean run's numbers are unchanged and no golden re-record is needed. Re-running a stage on an existing experiment writes another `config_snapshot_<hash>.json`, because the config has two new keys. Two new config keys, two new output files, one new check.

### Added

- **`evaluation.external_datasets`**: `{name: path}` or `{name: [path, ...]}` (several files are replicates) names CSV files to score next to the experiment's own sets. Since 0.39.0 a CSV copied into an experiment's generation folder is skipped when the folder has a generation record, so this is the supported way. A missing, empty or unreadable file, a file lacking a training column or holding missing values, or a name already used stops the evaluation with a message; columns the training data lacks are ignored with a warning. `evaluation.models` does not filter these datasets. The pipeline cannot check that such a file was made from the experiment's train split: the report names these datasets at the top, their model cards say where they came from instead of describing a generator, and each file's path and SHA-256 go into the `evaluation` entry of `manifest.json`. See "Datasets made outside the pipeline" in the user manual.
- **`evaluation.equalize_size`** (default `true`) and **`dataset_sizes.csv`**: every dataset is scored on the reference number of rows (`generation.n_samples`, the train size by default). A dataset with more rows is replaced, before any metric runs, by a seeded random subsample of that size drawn within each target class. A screen of every metric (on a 2,000-patient test fixture, 57 of 101 metrics moved with the number of synthetic rows alone, four of the six default primary metrics among them, in both directions: more rows raise TSTR and every record-matching privacy risk; after the change none of them moves with the supplied size) is the reason; see the row "Synthetic sample size" in `docs/verification.md`. **The scores then describe the subsample, not the full file**, privacy included: releasing all the rows exposes more than was scored. A dataset made outside the pipeline with fewer rows cannot be brought to size (in the screen 35 metrics differed between half-size and full-size sets): it is scored as supplied but **left out of the ranking** and shown in its own labelled table in the report, with every metric value in the new **`unranked_datasets.csv`**. `dataset_sizes.csv` (evaluation folder) lists each dataset's origin, rows supplied, rows scored and the reference. `equalize_size: false` scores everything as supplied; a larger dataset is then left out of the ranking as well.
- **Check `rows_match_reference`** (`checks.csv`): warns for a dataset supplied with another number of rows than the reference (a generator that returned too few rows included), and when the baselines are smaller than the reference (`generation.n_samples` above the train size, or `imputation.enabled: false` on data with missing values, where the baselines are built from the complete train rows only). With `--strict-checks` such a dataset now fails the evaluation.

- **`superseded/<UTC time>/`** in the evaluation folder: a file an earlier evaluation wrote there and this one no longer produces (the model card of a model that is no longer ranked, an `unranked_datasets.csv` that no longer applies) is moved there with a `README.txt` saying why, not deleted. Before, such model cards stayed in `model_cards/` and were linked from the new report. The archive's sensitivity tier is `real-detail` and `synthdata-export` leaves it behind, since files of an earlier evaluation can predate the suppression of small counts; `dataset_sizes.csv` and `unranked_datasets.csv` are `aggregate`. **This replaces the deletion introduced in 0.40.0**: an optional table (`tstr_holdout.csv`, `privacy_attacks.csv`, `privacy_subgroups.csv` with its detail file, `fairness_gaps.csv`, `fairness_gaps_by_group.csv`, `ovr_per_class.csv`, `primary_metrics.csv`, `checks.csv`) that a re-evaluation has nothing to write for is archived the same way instead of being deleted.
- **Evaluation stops when `generation.n_samples` differs from the value the experiment was generated with** (read from its generation record). Before, only the baselines changed size; now that key also sets the rows every dataset is scored on.

### Fixed

- **The dashboard showed another experiment's results.** In a run without a generate stage (`synthdata-run --stages evaluate --experiment-id X`), the results panel (ranking, output checks, model cards, link to the report) was read from the most recently generated experiment, not from X, unless `experiment.id` was also set in the YAML. The files on disk were right. The page now takes the experiment from the run's own arguments and log.
- **Datasets missing from the dashboard's model list.** The list held the models the config would generate, so a dataset the config does not name (one made elsewhere, a CSV in a folder without a record) appeared only when its first evaluation step started, and seemed to have gone missing after a restart. The page now lists every dataset the evaluation says it will score, from the start.
- **Reused SynthEval results had no bar.** On a rerun of an interrupted evaluation, models whose SynthEval result was reused showed no SynthEval segment and the step counted fewer models than it had. They now show as done (hover: reused from an earlier run).
- **Report and model cards stated the configured row count for every dataset**, also for one supplied with another size, and described a dataset the pipeline did not generate as "untuned: library defaults". The report header and the cards now give the rows supplied and the rows scored, and say when a dataset was made outside the experiment or read from a folder without a generation record.

### Limits

- A hand-made dataset smaller than the reference cannot be corrected: it is left out of the ranking (see above), and its scores in `unranked_datasets.csv` are not comparable with the ranked models'. It gets no model card. On a re-evaluation, model cards of models no longer ranked (and an `unranked_datasets.csv` that no longer applies) are moved to `superseded/<UTC time>/` in the evaluation folder, not deleted.
- Only SynthEval keeps checkpoints: after an interrupted evaluation the synthcity, TSTR, privacy-attack and fairness steps run again for every dataset.
- `synthdata-plot`'s real-against-synthetic column figures cover the experiment's own sets, not external ones.

### Changed

- **AGENTS.md**: the layout lists `evaluation/sizes.py` and `evaluation/external.py`; a new invariant (every dataset scored on the reference number of rows) and a pitfall (external datasets enter through the config key, and their origin must reach every output that describes them).

## 0.43.0 (2026-12-13)

Every output file now has a sensitivity tier, and the files meant to leave the data environment no longer show small counts or rare level names. No metric, rank or synthetic dataset changes; results stay comparable and no golden re-record is needed. A resumed experiment gets a second `config_snapshot_<hash>.json`, because the config has a new section.

### Added

- **Sensitivity tiers** (`synthdata/sensitivity.py`): each kind of output file is `real-rows`, `synthetic-rows`, `real-detail`, `aggregate` or `no-data`. Every stage ends by writing **`sensitivity_index.csv`** (one row per file: area, path, tier, what it holds); after `synthdata-impute` it is in the imputation folder, from generation on next to `manifest.json`. The file index of `report.md` has a tier column. A file no rule covers is listed as `unclassified`, logged and treated as real rows.
- **`synthdata-export`**: copies the files up to a tier (default `aggregate`) into one folder, with `report.md` and the model cards rewritten so that a figure or link whose file stayed behind reads as plain text. `--list` prints every file's tier. Rows are never copied.
- **`disclosure.min_cell_count`** (default 5): the smallest count of real rows the `aggregate` files show exactly. Set it to your data environment's output rule.
- **`data_readiness_levels.csv`**: the levels behind the readiness findings with exact row counts (stays in the data environment).
- **`missing_blocks_summary.csv`**: the missingness patterns without the rules' values or small counts, for sharing. `missing_blocks.csv` has a new `rule_columns` column.
- **`privacy_subgroups_detail.csv`**: every protected group with its exact patient counts (stays in the data environment).

### Changed

- **`data_readiness.csv`** names no level any more: the `action` of `rare_categories`, `unseen_category` and `small_group` rows no longer lists levels or per-level counts, `small_group` shows `<5` for a smaller count, and `near_zero_variance` shows a lower bound when the exact ratio would reveal a count under 5.
- **`data_readiness.csv` and `missing_blocks_summary.csv`** also hide a share that gives a small count away next to its total (2 rows observed out of 1000): the readiness value becomes a bound such as `>0.995`, the summary cell is blank. Exact 0 and 1 are still shown.
- **`privacy_subgroups.csv`** and the report's group list leave out a protected group with fewer than 5 patients in train or in test. Such a group has no AUC, so no score is lost.
- **`missing_blocks.csv`** has two more columns, `whole_rows` and `n_rows` (the exact counts behind its shares), which the summary uses to decide what to blank.
- **`report.md`**: the split table pools levels with fewer than 5 rows in a split into one unnamed line. `split_report.csv` is unchanged.
- **TabularARGN, CDTD and the Desbordante step of `synthdata-profile` and `synthdata-dependencies`** get their copy of the training rows under `<data_dir>/scratch/` instead of the system temp folder, and the next fit removes copies that a killed run on the same machine left behind. These steps now need write access to `data.data_dir`; the error says so when it is missing.
- **Files left by an earlier version**: a `data_readiness.csv`, `privacy_subgroups.csv` or `report.md` written before this version is listed as `real-detail` and not exported until its stage is run again.

### Not changed, on purpose

- Plots of real columns and the log-disparity pages still draw every level, value and count; they are labelled `real-detail` instead of being pooled or masked, since that would hide the rare-level and small-subgroup failures they exist to show.
- Small-count suppression hides the count itself only. A count can sometimes still be worked out from a total, so check an export against your data environment's rules (see the manual, "What is safe to share", and `docs/verification.md`, "Output disclosure").

## 0.42.0 (2026-12-10)

Four imputation fixes from the 2026-12-09 pipeline review. Imputed data changes, so the imputation cache is rebuilt on the next run, results need a new experiment id and the golden run needs re-recording. Reasons and evidence are in `docs/verification.md` (Imputation table).

### Fixed

- **miceforest (default imputer): holdout gaps no longer move training fills.** The kernel got a model for a column that is complete in train only when the tuning or holdout rows had a gap or an unseen category there, and those extra models shifted its random draws, so every imputed training value changed, as with another seed. Every feature column now always gets a model. On the simulated clinical dataset imputation takes about 1.25 times as long and 1.4 times the memory. All miceforest fills change as with a new seed.
- **missforest: gaps in a column that is complete in the fit rows are predicted.** Such gaps in tuning or holdout rows were filled with the column median alone, which for a nominal column with more than two levels meant the alphabetically first level in every gap. Every column now has a forest (scikit-learn's default), which takes longer on tables with many complete columns.
- **Rounding touches imputed cells only.** `imputation.round_rules` and `round_to_int_default` used to round recorded values as well; with the default `round_to_int_default: true`, a continuous column without a rule became whole numbers in every row. Recorded values are now kept as recorded. A warning names columns that get whole-number fills next to recorded decimals. The training rows decide which columns become integer columns. A warning names feature columns that are still missing after imputation. With `tabimpute`, recorded cells are put back after the model returns, as the other imputers do.
- **Outlier masking (`data.outlier_zscore_threshold`, opt-in) uses search-train statistics.** The mean and standard deviation came from all rows before the split, holdout included. They now come from the search-train rows after the split, and the rule is applied to every row. The log reports counts and no longer prints masked values. An outlier column that is also a stratification column is now an error at load, and a column with a single value in the search-train rows is skipped with a warning.

### Added

- **`imputation.model_columns`** (`all` by default, or `needed`): which columns miceforest and missforest fit a model for. `all` is the behaviour described above. `needed` models only the columns with a gap in the fit rows and fits a second imputer for the tuning or holdout rows when they need more models: cheaper on wide tables with few gap columns, at the price that those rows can be filled by a sibling of the imputer that filled the training rows. Neither lets a tuning or holdout row change a training fill. See the user manual, Stage 2.

### Changed

- The imputation cache key has a revision field, so imputed files written by earlier versions are rebuilt.
- `docs/user-manual.md`, `docs/verification.md`, the config docstrings and AGENTS.md describe the behaviour above. No config key or output file was renamed or removed.

### Needs running

- Golden re-record on the Linux GPU box (the default imputer's fills changed).

## 0.41.0 (2026-12-10)

Four fixes to the hyperparameter search, from the 2026-12 pipeline review and the code review of its fixes. **Tuned models (`<model>_hpo`) change for every search run with `objective: auto`, the default**: after the random start-up trials, the sampler now uses their scores (first item below). Untuned models and all metrics are unchanged. Use a new experiment id to compare tuned models with earlier runs; a study started by an earlier version keeps the old behaviour for its start-up trials if resumed. The golden references are not expected to move (the fixture's searches consist of start-up trials only, hold no unsearched values that differ from the plugin defaults and are not resumed); the golden check on the Linux GPU box should confirm it.

### Fixed

- **With `objective: auto`, the search now learns from its start-up trials.** The start-up trials run in a separate study and are copied into the main one. The copies lacked the constraint values Optuna's constrained TPE sampler reads, so it ranked every start-up trial, whatever its score, below any later trial that passed the screens (Optuna warned "Trial N does not have constraint values"). The first guided trials were therefore not drawn towards the best start-up settings. The copies now carry their screen results in the form Optuna stores them. A search with a fixed objective (`tstr_macro_auprc` and the like) was not affected.
- **A tuned model narrowed with `hpo.search_params` is refitted with the settings its best trial was scored with.** Hyperparameters left out of the list are held at the library default during the search, with the training length capped at the top of `hpo.epoch_ranges`. Those held values were not saved with the best settings, so the final fit of `<model>_hpo` fell back to the plugin's own training length (for example 2000 epochs for CTGAN where the trials ran at most 150). The search now stores every held value on the trial (`held_params`) and returns it with the best settings. `hpo_best_params.json` and the model cards therefore also list the values the search always holds (ARF `delta` and `early_stop`, PATE-GAN `generator_n_iter`); these equal the plugin defaults, so those models are unchanged. An entry saved in `hpo_best_params.json` by an earlier version for a model in `search_params` still lacks the held values: use a new experiment id.
- **A resumed search no longer repeats its earlier random trials.** Optuna stores the trials but not the position of the sampler's random stream, and the sampler was created with the config seed on every start. A search that was stopped and resumed (or extended with a larger `n_trials`) drew the first run's random settings again, value for value, so a short search could spend its remaining budget on repeats. On resume the sampler is now seeded from the seed and the number of trials the study already holds. A resumed search is reproducible for the same stopping point but is not the same as an uninterrupted one; the log says so when a search continues a stored study.
- **With `objective: auto`, a failed start-up trial is no longer replaced by a repeat.** The start-up trials run in a separate study whose sampler has the same seed as the main one. When one of them failed, the main search was still short of its start-up count and drew the first start-up settings again. The main search gets a new random stream in that case.

### Tests

- Unit tests for the fixes: copied start-up trials carry constraint values and Optuna no longer warns; the best settings equal what the best trial was fitted with for every tuned synthcity model with and without `search_params`, through the top-k refit too; resumed, twice-resumed and start-up-interrupted searches have no repeated trial, also when the start-up study and the main study hold the same number of trials; an uninterrupted search is checked against plain Optuna with the config seed.

## 0.40.0 (2026-12-10)

Fixes to the ranking and the evaluation stage from the pipeline review of 2026-12-09. No config key changes. Rankings can change (see each item), so use a new experiment id to compare with earlier runs; the golden reference needs re-recording on the Linux GPU machine. Every method change is in `docs/verification.md` (rows "Baseline-anchored scores", "Ranking noise", "Missing metrics in the ranking", "holdout TSTR", "TSTS", "Anonymeter", "Baseline output checks", "Tables left by an earlier evaluation").

### Fixed

- **A failed primary metric could outrank a completed one.** A model that lacked a primary metric scored 0 on it, the worse baseline. Anchored scores can be negative, so a model whose fit failed came out ahead of a model that completed the metric below that baseline. A missing metric now scores the lowest value any dataset of the run obtained on it, and at most 0, in the scores and in every bootstrap draw.
- **The baseline separation test had no noise for the Anonymeter risks.** A primary metric is anchored only when its two baselines differ beyond noise. The Anonymeter risks were not recomputed per bootstrap draw, so with one seed replicate their baseline gap was one fixed number and any gap in the right order passed, however small; the anchored score then divided by it. Each draw now takes new attack and control success counts from binomials at the observed rates and recomputes the risk with Anonymeter's formulas, centred on the reported risk. An Anonymeter metric whose baselines are within that noise is left out of the primary scores, as the other metrics already were, and intervals and ties now include this noise.
- **`synthdata-plot` replaced the bootstrap ranking in `report.md`.** The plot stage rebuilt the report without the saved ranking and recomputed Student-t intervals and Welch ties, so the report disagreed with `ranking_summary.csv`, the model cards and the dashboard. The report now reads `ranking_summary.csv` back (when it matches the evaluation table's models and scores). "Models evaluated" in a rewritten report lists the evaluated datasets, baselines included, not the generation folder.
- **Bootstrap demographic parity error on another scale than its point value.** The bootstrap averaged over the classes up to the highest predicted one, per model; the point estimate averages over every class. When the highest class was never predicted, bootstrap values were larger and models were not comparable. Fairness intervals and ties can change in that case; point scores do not.
- **Tables from an earlier evaluation were shown as the current run's.** Optional tables (`tstr_holdout.csv`, `privacy_attacks.csv`, `privacy_subgroups.csv`, `fairness_gaps.csv`, `fairness_gaps_by_group.csv`, `ovr_per_class.csv`, `primary_metrics.csv`, `checks.csv`) were never removed, so after re-evaluating an experiment with an evaluator off the report and model cards read the old file. An evaluation now deletes each of these files it has nothing to write for.
- **Integer codes stored as floats were read as other categories.** TSTR, the fairness gaps, log disparity and the exact-copy check compared category codes as text or hashes, so `1` and `1.0` did not match and a nominal feature could be lost for the holdout rows. Evaluation now casts synthetic numeric columns to the real dtype when no value changes (and warns about columns it cannot cast), and the TSTR encoder treats `1.0` and `1` as one label. No shipped generator is known to trigger this.
- **A TSTS failure removed the model's TSTR.** One synthetic row with a missing or unseen target made the unranked TSTS step raise, which discarded the already computed holdout TSTR and scored the model's primary utility metric as missing. TSTS now runs on the rows with a valid target, and a failure leaves only TSTS empty. A synthetic dataset collapsed to one class has no TSTS; it used to read as a perfect 1.0.
- **Baseline checks were silent when a baseline was missing.** The three baseline checks in `checks.csv` wrote no row when a baseline or score was absent, and a train copy that no privacy metric had scored passed "lowest privacy" because its missing metrics scored 0. A check that cannot run for a configured baseline now writes a `warn` row saying why.
- **Train copy and Anonymeter targets were drawn from the same random stream.** With `generation.n_samples` below the train size, the first replicate of `baseline_train_copy` contained every attack target, which raised its Anonymeter risks (the privacy anchor). The copy is now drawn from its own stream. Runs with `n_samples: null` keep the same rows in the copy, in another order.

### Added

- **`noise_model` in `primary_metrics.csv`**, and a line under the primary-metric table of the report: which noise each primary metric carries in the bootstrap (`holdout resample`, `attack sampling`, `seed replicates only`, `none`, or `bootstrap off`). The report flags, under "Read with care", a metric whose scale was accepted on the baselines' order alone.
- **Property tests** (`tests/unit/test_properties.py`) for the dtype cast and the category labels.
- **Attack counts in `privacy_attacks.csv`**: `n_attacks`, `n_success`, `n_control_attacks`, `n_control_success`, `confidence_level`.

### Known limit (documented, not changed)

- **`corr_mat_diff` has no noise model of its own.** It compares the synthetic data with the train split, so the holdout resample does not apply, and recomputing it on resampled rows is not feasible on wide data. With one seed replicate its baselines' separation rests on their order. Open item in `docs/verification.md`; the report flags it per run.

## 0.39.0 (2026-12-10)

A reused experiment id can no longer mix outputs made from different data or settings. **A rerun that used to carry on may now stop**: if you changed the seed, the split, the imputation or a generation setting and reran under the same `--experiment-id`, generation stops and names what changed; start a new experiment id. Results of a clean run are unchanged and no golden re-record is needed. No config key changes.

### Fixed

- **Stale cached outputs on a rerun.** Synthetic CSVs, Optuna studies and best params were found again by file name only, so a rerun under the same experiment id after changing the seed, the split, the imputation, `generation.n_samples`, `match_class_prior`, the HPO objective, screens or search space silently reused the old ones next to new ones. The generate stage now writes `generation_record.json` in the experiment's generation folder (fingerprints of the splits and the imputed data, a digest of the column roles, the run-wide settings and each model's fit and search settings) and checks it at the start of every rerun. On a difference it stops with `StaleOutputsError` before fitting anything, lists each difference as recorded -> current, and leaves the folder untouched. Trial and time budgets, the model list, `n_replicates`, `force_retrain`, `compute` and paths may still change between runs. See "What a rerun checks" in the user manual.
- **Evaluation scored every CSV in the folder.** After lowering `n_replicates` or removing a model, the older sets were still evaluated and averaged in; after a failed forced refit, the model's earlier set was scored while the report listed the model as failed. Evaluation, `synthdata-plot` and the report's file index now read only the recorded sets that belong to the latest generation run's models and replicates, and name the ones they skip. Sets an interrupted rerun had not reached yet are still read.
- **Evaluation on a split the synthetic data was not made from.** `synthdata-evaluate` stops when the split or the imputed data it loads differ from those recorded at generation, since a holdout drawn afterwards can contain rows the generators were fitted on.
- **A crashed or timed-out search was cached as "none passed".** A search that ended without one completed trial (every trial crashed or was pruned, or `stage_time_limit_hours` left it no time) stored empty best params, so it was never resumed and the model was reported as if its trials had failed the screens. It now counts as a failed search: `<model>_hpo` is listed in `generation_failures.json` with the reason (`SearchIncomplete`), nothing is cached and a rerun resumes the search (when every trial of the budget ran and failed, the message says to fix the cause and raise `n_trials` instead). A search that is out of time before its first trial stores nothing, so the rerun starts it as a new search, library defaults first. With `generation.continue_on_model_failure: false` the run stops there. The TabPFGen searches are now skipped on failure like the synthcity ones, instead of ending the stage. An empty entry left by an older version is dropped when its study has no completed trial and no headroom skip.
- **Shortened or altered synthetic CSVs.** Each CSV is written to a temporary file and moved into place, so an interrupted run cannot leave a shortened file that reads as a smaller dataset. Its SHA-256 is recorded; generation refits a cached CSV whose bytes changed, and evaluation refuses it. A CSV the record does not list (a set whose refit failed or was interrupted, or a file copied into the folder) is not taken for cached data either: generation fits that set again, with a warning that says why. The exception is a CSV that was already in a folder taken over from an older version (see Limits). The shareable copy in `released/` of a set that is fitted again is removed before the fit, so a failed refit does not leave the earlier copy there.

### Added

- **`generation_record.json`** (generation folder of each experiment; listed in the report's file index and in the `generation` entry of `manifest.json`). It holds fingerprints and settings only: no column names, levels or data values.
- **`search_fingerprint`** attribute on each Optuna study, so a `hpo.storage` shared between experiments is checked too.

### Limits

- An experiment started with an older version has no record: its outputs are reused as they are, with a warning, and the record is marked `unverified`. This covers the CSVs in the folder at that moment (listed under `adopted`), not files added later.
- Resuming with a newer synthdata version is warned about and recorded, not refused.
- A `hpo.best_params_path` you set yourself is used as given, and the device or machine is not part of the check.

### Changed

- **AGENTS.md**: the "stale Optuna studies" pitfall is replaced by the rule the code now enforces, with what to do when adding a setting or reading synthetic CSVs; the layout lists `generation/record.py`.

## 0.38.0 (2026-12-10)

Fix: evaluation looked patients up for the wrong rows whenever it read the imputed data from the cache, which is what `synthdata-evaluate` always does. Only datasets with `data.patient_id_column` set are affected. Metric values computed per row are unchanged; the results listed below change, so reports from earlier versions are not comparable for them. Re-run evaluation (no need to re-run imputation or generation; SynthEval recomputes its cached results once, because the cache is keyed on the frames including their row labels).

### Fixed

- **Row labels of the cached imputed frames** (`data.load_imputed_splits`): the imputed CSVs are saved without their row labels, and on reload only the HPO frame got them back. The train, holdout and full frames came back numbered from 0, so every lookup of `patient_ids` by those labels returned the patients of other rows, without an error. The loader now restores the labels of the split each frame fills (or of its complete cases when `imputation.enabled: false`) and ignores a cache whose row counts fit neither, with a warning. What this corrects:
  - **Ranking bootstrap** (`evaluation.ranking_bootstrap`): holdout rows were resampled in clusters that were not the holdout's patients, so the rank intervals, rank probabilities and score intervals did not reflect the patient-level resampling they are documented to use.
  - **TSTS of `baseline_train_copy`**: the patient-grouped split of the train copy used the wrong patient of each row, so one patient's rows could land on both sides. Its `tsts_*` values change.
  - **`evaluation.privacy_attacks.unit: patient`** (not the default): the one-encounter-per-patient draw for the Anonymeter attacks and for DOMIAS (`domias_mia_auc`), and the per-patient distance membership scores and subgroup gap, used the wrong patients. With the default `unit: row` these are unchanged; the row draws now pick rows by position so that they do not depend on the row labels.
  - **`scripts/tune_tstr_xgboost.py`** on a config without a tuning split: its patient-grouped folds used the wrong patients. Parameters tuned that way should be tuned again.
- The imputation stage now returns the holdout frame in holdout order explicitly, the order the reload relies on.
- **`imputation.enabled: false` with HPO and a tuning split**: the cache recorded an HPO imputation file that is never written when imputation is off, so later stages ignored the cached complete cases and stopped asking for imputation to be run. No such file is expected any more. Found by the new property test.

### Added

- **Property test** (`tests/unit/test_properties.py`): saves and reloads the imputation cache for generated splits with unsorted row labels, with and without imputation, and checks that every reloaded frame has the rows, labels and patients it was saved with.

### Golden reference

- The golden runs hold `baseline_train_copy`'s TSTS values, so they need re-recording on the Linux GPU box (see `tests/integration/README.md`).

## 0.37.0 (2026-12-09)

The distance privacy scores now handle exact ties as their definitions say. Scores change only where rows coincide exactly, or almost, across train, test and synthetic data; elsewhere results stay comparable. No config key or output file changes.

### Fixed

- **Exact ties and zero distances in the distance privacy scores** (`dcr_closer_to_train_share`, `distance_mia_auc`, `dcr_holdout_ratio`, `nndr_holdout_ratio`, the subgroup privacy gap, and the HPO memorization screen): scikit-learn's default neighbour search for wide tables returned distances that should be exactly 0 or exactly equal off by about 1e-8 to 1e-6, so a synthetic row equally near a training and a test row was counted for one side instead of half, tied members and non-members were ranked (an AUC of 0 where 0.5 is correct, on a small table of copies), and a ratio could be infinity where 1 is correct. Every distance is now computed directly on the two rows with scikit-learn's `DistanceMetric`. The default search still proposes the candidates, and any row whose candidates cannot be proven complete is searched directly, so the results equal a fully direct search without its cost on wide tables. One search on 4 cores: 10,000 by 10,000 rows of 3,000 columns about 3 s before, 4.7 s now (52 s fully direct); 8,000 by 8,000 rows of 68 columns 0.1 s before, 0.8 s now. Narrow tables are several times slower than before but still take seconds; a reference made of a few repeated rows (a collapsed generator) is the slow case, at about 5 s for 8,000 rows. Details and the rounding bound: `docs/verification.md`, row "holdout-referenced DCR and NNDR" (Open in 0.36.2, now Fixed).

### Changed

- **Property tests**: `test_distance_scores_match_a_naive_reference` now includes exact and near-exact copies of training rows, and `test_distance_scores_match_a_naive_reference_with_ties` generates tables whose rows repeat within and across the splits. Both fail on the old search. `test_nearest_matches_direct_pairwise_distances` and new unit tests (`TestNearestIsExact`) check the search against scikit-learn's direct pairwise distances, for every candidate-list setting.

### Comparability

- The integration fixture's metrics are unchanged to 6 significant digits on Linux CPU, so that golden reference stands; the Linux CUDA golden check still has to be run on the GPU box. On generated tables where real records repeat across splits, `distance_mia_auc` moved by up to 0.03. Runs on tables with duplicate rows across splits (small or mostly categorical data) should be re-evaluated before comparing these scores with new runs; a new experiment id is only needed for those.

## 0.36.2 (2026-12-09)

Property-based tests of the pipeline invariants. No pipeline behaviour, config key or output changes; results stay comparable and no golden re-record is needed.

### Added

- **`tests/unit/test_properties.py`**: Hypothesis property tests that generate many small tables and try to break four claims: the patient split (no patient in two splits, every row in exactly one, same seed same split, unstratified split sizes within one patient per fold of the requested share); train-only imputation (replacing the holdout rows never changes an imputed training value, for `simple`, `miceforest` and `missforest`, through both imputation fits); column order (a frame with permuted columns comes back identical to the frame in the reference order); and the holdout-referenced distance scores against a loop-based reference. The tests are derandomized with bounded example counts, use generated data only, and add about 20 seconds to the unit tier. Each test's docstring states what the property assumes and what it does not cover.
- **`hypothesis`** in the dev dependency group.
- **README badges**: version (read from `pyproject.toml` on `main`), CI status, Python version, Ruff, stability (experimental) and license.

### Found by the new tests (documented, not changed)

- **Exact ties in the distance privacy scores** (`dcr_closer_to_train_share`, `distance_mia_auc`, `dcr_holdout_ratio`, `nndr_holdout_ratio`): when rows coincide exactly across train, test and synthetic data, the scores can differ from their definition, because scikit-learn's brute-force neighbour search returns exact-zero and exactly equal distances off by about 1e-8. Data without such coincidences is unaffected beyond the sixth digit of the two ratios. Recorded as an Open item in `docs/verification.md` (row "holdout-referenced DCR and NNDR"); the property test covers data without ties or near-zero distances until it is fixed.
- **`missforest` is not bit-reproducible**: two runs on identical input differ in the last bit of some imputed values (about 1e-16), from scikit-learn's threaded forest prediction. Noted in `docs/verification.md`; `missforest` is not the default imputer.
- **Very small stratified splits**: when every stratum has fewer rows than the split has folds, scikit-learn stops with an error instead of splitting. This is a loud stop on degenerate input, not a wrong split.

### Changed

- **AGENTS.md**: the pull-request checklist names the `no-data-files` pre-commit hook among the checks CI runs, and the Commands block lists its command; the TabPFN pitfall says "the backend uses 1" permutation; the layout and invariants sections point to the property tests.

## 0.36.1 (2026-12-09)

Agent instructions brought back in step with the code and with how PRs are checked. No pipeline behaviour, config key or output changes; results stay comparable and no golden re-record is needed.

### Changed

- **AGENTS.md**: the HPO invariant describes the current objective setting (`generation.hpo.objective`, default `auto`) instead of a fixed macro-F1 averaged over seeds; the pull-request section asks for the same checks CI runs (ruff, ty, unit tests, CPU integration tier) before every push; four project rules are added (no granular dataset details in the repository, class-balanced `sample_weight` for every predictive fit, no compute-motivated filters that could hide data problems, assumptions stated in the PR).
- **`synthdata/generation/hpo.py`** module docstring no longer calls macro-F1 the default objective.

### Added

- **`.claude/skills/verify/SKILL.md`**: a skill coding agents load to run the pre-push checks in CI's order, with the platform notes that go with them.

## 0.36.0 (2026-12-04)

Synthetic data with columns in a different order from the real splits is now evaluated correctly. TabPFN's standard mode wrote the target as its last column, so SynthEval's `auroc_diff` failed for `tabpfn_standard_*` models, and metrics that compare columns by position could pair different columns. Results change only for models whose saved columns were out of order (the TabPFN standard mode); use a new experiment id to compare them with older runs. Generated data need not be regenerated: an evaluate-only rerun reorders saved data on load, and SynthEval recomputes only the reordered models (their checkpoint fingerprint includes column order). Golden references are unaffected.

### Fixed

- **Every synthetic dataset and baseline is put in the real train split's column order** before any evaluator (synthcity, SynthEval, custom, privacy) sees it. Columns are matched by name; a missing or extra column is still reported by the `columns_match` output check.
- **TabPFN standard mode returns the real column order** (the target was appended last), and the generate stage saves every model's data in that order.
- **Report ranking table**: the Pareto column says "no" for candidates off the utility-privacy front instead of `NaN`, and is blank for the baselines, which are references rather than candidates.

## 0.35.1 (2026-11-30)

The train copy's TSTS is no longer inflated by patients on both sides of its split. Only `baseline_train_copy`'s `tsts_*` values change, and TSTS is not ranked, so no new experiment id is needed; an evaluate-only rerun recomputes it. The golden references hold the train copy's TSTS, so they may need a re-record.

### Fixed

- **TSTS of `baseline_train_copy` is split by patient** when `data.patient_id_column` is set. Its rows are real encounters, and a row-level 80/20 split put a patient's other encounters on both sides, so the classifier partly recognised patients it had seen. Synthetic rows have no patients and are still split by row.

## 0.35.0 (2026-11-30)

Fixes that let a wide real-data evaluation finish with its privacy results. DOMIAS, `dcr_closer_to_train_share` (and the HPO memorization screen) and synthcity's `data_leakage_*` can give different values than v0.34.0, so use a new experiment id to compare privacy results. Generated data is unchanged: rerunning `synthdata-run --stages evaluate` reuses saved synthetic data; SynthEval results are recomputed once (new checkpoint version). The golden references may need a re-record if their privacy values move.

### Fixed

- **`corr_mat_diff` is finite for synthetic data with a constant numeric column** (a collapsed generator; SynthEval fork). Its correlation ratio divided rounding residue by zero and returned infinity, which stopped the evaluation in SynthEval's legacy rank after every model had finished. A constant column now counts as no association. SynthEval checkpoints move to version 12, so saved SynthEval results are recomputed once on resume.
- **SynthEval no longer aborts on an infinite metric value** (backstop): any infinite value is logged with its model and metric and left out of SynthEval's legacy rank only.
- **DOMIAS works when the test rows vary in directions the synthetic rows do not** (a column constant in train, categories only the test split has, a collapsed generator). Its density fit failed with "not positive definite" for many models, the train copy included. It now uses only directions with variance in both fitted sets.
- **One failing privacy evaluator no longer drops the others.** Distances, DOMIAS and Anonymeter each fail on their own, logged with the model; before, a DOMIAS failure also lost Anonymeter and the distance metrics, and the privacy primary metrics dropped out of the ranking.
- **Test-only categories no longer bias the distance metrics.** The encoder now knows the categories of both train and test; before, a test-only category was coded as all zeros, which made test rows look closer to the synthetic data and pulled `dcr_closer_to_train_share` below 0.5.
- **synthcity `data_leakage_*` handles a constant synthetic secret** (a collapsed generator): the attacker predicts that one value instead of the metric failing (synthcity fork).

### Changed

- **The report names primary scores below 0** under the primary metrics table: worse than `baseline_marginals` for utility and fairness, worse than a copy of the training rows for privacy. They are results, not errors, and are not clipped.

## 0.34.0 (2026-11-19)

Extends TabularARGN's compatibility to CUDA 12.8 drivers. Its environment now uses mostlyai-engine 2.6.2 with PyTorch 2.11, so TabularARGN results can differ slightly from v0.33.0: use a new experiment id when comparing TabularARGN runs. Other generators and all metrics are unchanged, and the golden references still match (Linux CUDA, along with the TabularARGN and CDTD tests), so no re-record is needed.

### Changed

- **TabularARGN on Linux takes the CUDA 12.8 PyTorch build** (`envs/tabularargn`), which runs on drivers for CUDA 12.8 or newer (before: 12.9 or newer) and has kernels for Blackwell GPUs (sm_120). PyTorch publishes no CUDA 12.8 build of torch 2.13, which mostlyai-engine 2.7.x requires, so the environment pins mostlyai-engine 2.6.2 (torch 2.11, torchvision 0.26). The 2.7.x releases mostly upgraded dependencies; see the mostlyai-engine row in `docs/verification.md`. Run `uv sync --project envs/tabularargn` (or let `synthdata-run` sync it) after updating.

## 0.33.0 (2026-11-16)

`missing_blocks.csv` is easier to read. Only the report changes: imputation, generation and evaluation results stay the same, so no new experiment id or golden re-record is needed. Scripts that read the old `rule` text (scikit-learn's tree printout) need updating.

### Changed

- **The `rule` column reads as plain conditions with counts.** Each group of rows the tree finds is one self-contained line, most-missing first, separated by ` | `: `visit_year <= 2019 and stay_days <= 30: 412 of 420 rows missing (98%)`. Before, it was the tree printout with its line breaks replaced by ` | `, which looked the same as the tree's indentation, gave text columns as internal codes (`site <= 3.50`) and showed counts only as `weights: [observed, missing]`.
- Text columns are named by their values (`site in {north, south}`, `site is not north`), 0/1 columns by their value (`flag = 1`) and whole-number columns by whole bounds (`visits 3 to 5`); two splits on one column along a path become one range.
- **Where blank values went is now shown.** The tree sends rows with a blank predictor down whichever side fits best and its printout never said which, so a condition like `count <= 0` could silently include blank counts. Such conditions now read `(count <= 0 or blank)`, and a split on blanks alone reads `column blank` / `column answered` instead of `column <= inf`.
- **New `summary` column**: one or two plain sentences per row saying what the label means there and where most of the gaps are (e.g. "Most gaps (412 of 530) are where ...").
- New `missing_rows` column (the count behind `missing_share`). `label` and `summary` now come right after `kind`; shares and the AUC are rounded to three decimals.
- `synthdata-missing-blocks` prints each row's summary under the table.

## 0.32.0 (2026-11-10)

Two evaluation fixes, a new config check and a TabularARGN environment fix. A config with a numeric protected column and no bins now stops at the start and needs `data.protected_bins` (or the column declared categorical, or removed). One-vs-rest scores change only for models whose synthetic data lacks a target class; use a new experiment id if any of your models do. The golden references (Linux CPU and CUDA) are re-recorded: the old ones predated v0.26.0's metric changes and the DOMIAS and kappa metrics.

### Changed

- **A numeric protected column without bins stops the run when the data is loaded.** Before, it was left out of the fairness metrics with a warning; when it was the only protected column, every model's fairness metrics were skipped and only the log said so. The message names the column and says to set `data.protected_bins`, declare the column categorical in the variable schema, or remove it from `data.protected_columns`. Categorical and two-valued protected columns are unaffected.
- For developers: ty is pinned to 0.0.100, which renamed `unresolved-attribute` to `missing-attribute` and split off `missing-union-attribute`; the test overrides in `pyproject.toml` and the `ty: ignore` comments use the new names, so `uv run ty check` no longer prints rename warnings.

### Fixed

- **Evaluation no longer stops when a model's synthetic data lacks a target class.** In a one-vs-rest pass, SynthEval refuses the AUROC difference when the synthetic target holds one value; with no other metric in that pass, the model had no result and the whole evaluation stage failed after hours of work (seen with collapsed PATE-GAN fits). The model is now kept: the metric is missing for it and it ranks as worst on it, and the per-class values stay in `ovr_per_class.csv`. A model missing any class now gets no macro average for that metric instead of an average over the classes it passed. A pass in which no model gets any result still fails.
- A metric that the first model in a SynthEval pass lacked was dropped for every model; every model now gets a row for every metric any model produced.
- **TabularARGN on Linux takes the CUDA 12.9 PyTorch build** (`envs/tabularargn`). The default PyPI build needs a CUDA 13 driver, so on clusters with older drivers every TabularARGN fit failed with "The NVIDIA driver on your system is too old". The 12.9 build runs on drivers for CUDA 12.9 or newer and, unlike the 12.6 build, has kernels for Blackwell GPUs (sm_120). Run `uv sync --project envs/tabularargn` (or let `synthdata-run` sync it) after updating.

## 0.31.3 (2026-11-06)

A fix to `imputation.method: miceforest`. Runs that worked before give the same numbers; no config edit, new experiment id or golden re-record is needed.

### Fixed

- **Imputation no longer stops with "miceforest has no model for these columns with missing values"** when the holdout (or the tuning split) has a category the training rows lack, the case the `unseen_category` readiness warning reports. The imputer reads such a value as missing when it predicts the other columns, but only fitted models for columns with actual missing values. Those columns now get a model too, and a column constant in training no longer fails on a new value. Observed values, unseen ones included, are still returned unchanged.

## 0.31.2 (2026-11-02)

Documentation only: no pipeline code, config key or output changes, so old results stay comparable.

### Added

- **`notebooks/classification_metrics.py`**, an interactive marimo notebook for entry-level data scientists on the classifier scores the pipeline reports (macro-F1, balanced accuracy, Cohen's kappa unweighted and with inverse-frequency class weights, macro AUROC, macro AUPRC, plus accuracy as a warning). It uses a generic 82% / 13% / 5% three-class readmission example, compares threshold metrics with ranking metrics across nine confusion-matrix scenarios (always the majority class, random guessing, high precision, high sensitivity with many false alarms, near misses and more), works one calculation through by hand, plots per-class ROC and precision-recall curves (for each scenario, the separation slider and the playground), shows a threshold shift moving macro-F1 while AUPRC stays put, and ends with an editable confusion matrix. AUROC and AUPRC need scores, so the notebook simulates class probabilities whose argmax reproduces each matrix, and says so. Run it with `uv run marimo edit notebooks/classification_metrics.py`.

## 0.31.1 (2026-10-29)

A fix to the anchored ranking. Scores change only where a primary metric's baselines were within noise of each other (that metric is now left out, so its type score can disappear); use a new experiment id if that happens on your data. No config edit is needed.

### Fixed

- **A primary metric whose baselines are not told apart beyond noise is left out of the scores.** Anchoring divides by the gap between the two baselines; when that gap is about the size of its noise, the anchored score turns noise into large values of either sign (on the integration fixture the demographic parity gap gave a fairness interval reaching -47). With `evaluation.ranking_bootstrap` above 0, a metric is now anchored only when the bootstrap's one-sided 95% lower bound of the baseline gap is above 0; otherwise it is dropped with a warning, listed in the report, and the scores and intervals are recomputed without it. With `ranking_bootstrap: 0` only the order check applies.
- The dashboard's ranking footnote described the Welch t-test; it now describes the anchored scores and the bootstrap ties.
- A report rewritten by `synthdata-plot` lost the anchored primary-metric table and the list of left-out metrics; it now reads them from `primary_metrics.csv`, which gains a `dropped` column (one row per left-out metric).

## 0.31.0 (2026-10-29)

Two new outputs and a changed check value. No metric or score changes, so results stay comparable and goldens need no re-recording. No config edit is needed.

### Added

- **Model cards** (`evaluation.model_cards`, default `true`): every evaluation writes `model_cards/<model>.md` next to `report.md`, one per candidate model, linked at the top of the report and from the dashboard. A card puts on one page what the model is (generator, tuned settings, seeds, data version, provenance), its intended use, rank, primary metrics next to the baselines, TSTR/TSTS, Anonymeter and fairness-gap results next to the baselines, the output checks it warned on, missing metrics, and caveats. The layout is in `docs/model-card-template.md`; every value comes from the run's own files.
- **Rows breaking any accepted rule**: `dependency_violations.csv` (written when `evaluation.dependency_rules` is set) gains a last `any_rule` row with each model's, and the holdout's, share of all rows that break at least one rule.

### Changed

- The `dependency_rules` check in `checks.csv` now reports that `any_rule` share (it was the mean of the per-rule error rates) and warns when it is more than 1 percentage point above the holdout's. The detail still gives the mean rule error and the rule broken most often.

## 0.30.1 (2026-10-29)

Documentation only; results and configs are unchanged, so old results stay comparable and goldens need no re-recording.

### Documentation

- **Conditional generation for ctgan, tvae and arf** (`docs/verification.md`): checked whether synthcity's native conditioning should replace rejection sampling for the class quotas, and kept rejection sampling. For ctgan and tvae, synthcity's `cond` must be given at fit time and then switches off CTGAN's training-by-sampling, so it would train a different model; arf has no conditional sampling in synthcity or `arfpy`. On the simulated data tvae and arf met every quota and ctgan fell 1-4% short on one class, which `class_sampling.csv` and `checks.csv` already report.

## 0.30.0 (2026-10-29)

The ranking changes: it now reads a short primary metric set, anchored to the baselines, with bootstrap intervals. Metric values are unchanged except two new reported columns, but the overall, utility, privacy and fairness scores, the recommended model and the ties are computed differently, so use a new experiment id. Golden runs need re-recording (new `tstr_kappa`/`tsts_kappa` columns, `legacy` columns, new rank values). No config edit is needed; the example configs list the two new keys.

### Added

- **Primary metric set** (`evaluation.primary_metrics`): the ranking reads `tstr_macro_auprc`, `corr_mat_diff`, `distance_mia_auc`, `anonymeter_linkability_risk`, `anonymeter_inference_risk` and `demographic_parity_gap_error` by default; every other metric is still computed and reported as a diagnostic, including the new `domias_mia_auc` (it matched `distance_mia_auc` on the known-answer checks without beating it). The list is configurable (`framework/type/metric` when a name is not unique); `[]` restores the earlier composite. Needs both baselines.
- **Baseline-anchored scores**: each primary metric is scored between the baselines (utility and fairness: 0 = `baseline_marginals`, 1 = `baseline_train_copy`; privacy the reverse), so scores no longer change when models are added. `primary_metrics.csv` lists every primary metric per replicate with its raw value, anchors and anchored score.
- **Utility-privacy Pareto front**: `pareto_front` and `pareto_share` in `ranking_summary.csv`, listed in the report and drawn on the utility-vs-privacy plot.
- **Bootstrap intervals and paired ties** (`evaluation.ranking_bootstrap`, default 1000): each draw resamples the holdout patients (shared by all models) and each model's seed replicates and recomputes the scores. `ranking_summary.csv` gains `diff_vs_best`, `diff_ci_low`, `diff_ci_high`; intervals are bootstrap percentiles and `tied_with_best` uses the paired difference. `0` keeps the old Student-t intervals and Welch test.

### Changed

- **TSTR scores in the composite**: macro AUPRC and Cohen's kappa are ranked; macro-F1 and balanced accuracy are reported only (they depend on the decision threshold). `tstr_kappa` is now a column of `combined_evaluation.csv`, and `tsts_kappa` of `tstr_holdout.csv`.
- The earlier composite moves to the `legacy` columns of `combined_evaluation.csv` and `legacy_overall_mean` in `ranking_summary.csv`, kept for one release for comparison. The baseline output checks still use it, and `train_copy_beats_marginals_on_tstr` now compares macro AUPRC.
- Trade-off plots say "score" instead of "rank" and widen their axes when an anchored score leaves [0, 1].

## 0.29.0 (2026-10-29)

A new ranked privacy metric changes the privacy scores and ranks, so use a new experiment id. The golden runs need re-recording. No config edits are needed.

### Added

- **DOMIAS membership attack** (custom evaluator `domias`, metric `domias_mia_auc` in the privacy section, on by default). A second membership attack, built differently from `distance_mia_auc`: it asks whether the synthetic data is denser around a training patient than real data from the same population is (van Breugel et al., 2023). Half of the test split is that population sample and the other half are the unseen patients. 0.5 means no leak. It is ranked like `distance_mia_auc`, with no credit below 0.5. A new setting, `evaluation.privacy_attacks.domias.n_components` (default `null`, meaning all components that carry variance), sets the dimensions the densities are estimated in. Why DOMIAS and not another attack, the two deviations from synthcity's version that make it work on wide data, and the known-answer results are in `docs/verification.md`. In short, it matches the distance attack on known answers but does not beat it, so read it as corroboration.

### Changed

- synthcity's `DomiasMIA_prior` stays off by default. It still fails on wide data, and the docs now point to the `domias` evaluator instead.

## 0.28.0 (2026-10-29)

No config edits are needed. Metric values are unchanged, but a search that the new headroom gate skips leaves out that model's `<model>_hpo` row, so use a new experiment id when comparing with earlier runs. Golden runs that include HPO need re-recording only if the gate now skips one of their searches (the metric code is unchanged).

### Added

- **HPO headroom gate** (`generation.hpo.skip_without_headroom`, default `true`). A model's search is skipped when tuning has nothing to gain: (1) no objective the search could optimize has a real-data ceiling at least `min_headroom_z` (2) bootstrap SEs above chance, checked before any trial; or (2) the library defaults, the first trial, are within `min_headroom_z` paired bootstrap SEs of the real-data ceiling on every such objective. The untuned model is still evaluated and ranked; only its tuned copy is left out. Every trial now logs `ceiling_gap`, and the decision is logged as `[hpo_<model>] skipping the search: ...` and stored on the study (`headroom_skip`). Set it to `false` to keep the old behaviour. The rule and why the threshold is not arbitrary are in `docs/verification.md` ("headroom gate").
- **Full provenance in `manifest.json`**: each stage's `provenance` now also has the full git commit, a hash of uncommitted changes, hashes of `uv.lock` and `envs/*/uv.lock`, every installed package version (`all_packages`), the Python version and platform, the torch build with its CUDA and cuDNN versions, the GPUs and driver from `nvidia-smi`, and the environment variables that affect reproducibility. Each entry also records `config_sha256`; a stage run with a different config than the first saves `config_snapshot_<hash>.json` next to `config_snapshot.json`.

### Changed

- The dashboard calls a tuned model that was not fitted "untuned kept" (was "none passed"), since that now also happens when the search was skipped for lack of headroom; the HPO table gives the reason.

## 0.27.0 (2026-10-29)

TabularARGN and CDTD are now on by default. Results of the other models are unchanged, but a run with the default config now also trains these two, so use a new experiment id. The golden runs need re-recording on the Linux GPU machine, because the fixture's baseline run now uses miceforest.

### Changed

- **TabularARGN and CDTD on by default** (`generation.tabularargn.enabled` and `generation.cdtd.enabled` are now `true`), and the example configs list both. `synthdata-run` installs their environments on first use. To run `synthdata-generate` on its own, or on a machine without internet, install them first (`uv sync --project envs/tabularargn`, `uv sync --project envs/cdtd`) or set `enabled: false`.
- **Integration tests follow the current defaults.** The fixture's baseline run now uses miceforest, the default imputer, and new checks cover the class quotas (`diagnostics/class_sampling.csv` and the synthetic class shares), the holdout fairness gaps (`fairness_gaps.csv` and the combined table) and the TSTR kappa in `tstr_holdout.csv`. MissForest stays covered by the imputation-only run. The fixture's DCR screen is set to 0.75: it is measured on about 40 tuning rows there, so the default 0.6 rejected sound trials by chance.
- **One slow test module for the two models with their own environments**, `tests/integration/test_sidecar_generators.py`, which replaces `test_tabularargn.py` and `test_cdtd.py`. It trains both in one run, as the default config does, and checks their class quotas and ranking. With `SYNTHDATA_REQUIRE_SIDECARS=1` a missing environment fails the tests instead of skipping them.
- **`scripts/scheduled_tests.sh`** runs the tiers CI skips on a Linux GPU box: the sidecar tests and the golden check. Its header has a weekly cron line.
- **Leaner unit tests:** config tests that only checked that an accepted value passes are now one table-driven test, two exact duplicates were removed, and two overlapping HPO screen tests were merged (one fewer HPO scorer build).

## 0.26.0 (2026-10-29)

Changes metric values and the ranking, so re-evaluate with a new experiment id (generation is unchanged) and re-record the golden runs on the Linux GPU machine. No config edits are needed. Every verification row that was Open has been re-checked against results and fixed, taken out of the ranking or the defaults, or accepted with a reason; `docs/verification.md` has the checks and numbers.

### Fixed

- **synthcity `max_mean_discrepancy`** gave every synthetic set that was not a copy the same score (about 2/n) on wide data, because its kernel used gamma = 1 on unscaled columns. Columns are now scaled on the real data and the kernel width is the median-distance heuristic (Gretton et al. 2012).
- **synthcity `prdc`** computed its neighbour radii on unscaled columns, so only the widest columns counted; it now uses the same scaling.
- **synthcity `jensenshannon_dist`** gives each category of a categorical column its own bin (codes of columns with more than 10 categories were merged).
- **synthcity performance metrics** use the macro (per-class) AUROC for 3+ classes instead of the micro average, and the XGBoost model gets the intended depth 3.
- **SynthEval `p_mse`** codes categorical columns as indicators, so a change in category shares is seen.
- **SynthEval `corr_diff`** uses the correlation ratio eta (it was eta squared), and a constant synthetic column no longer makes the whole metric blank.
- **SynthEval `mia_precision`**: an attacker that flags no row now scores as no skill instead of the worst privacy, and only precision above chance counts as risk.

### Changed

- **Reported but no longer ranked:** synthcity `ks_test` (SynthEval's ks_test covers it), the synthcity sanity distance scores and `common_rows_proportion`, and SynthEval `mia_recall`.
- **Off by default** (run only when named in `evaluation.synthcity.metrics`; they were already unranked after failing the known-answer checks): the three augmentation metrics, `detection_gmm`, the k-anonymity family (`k-anonymization`, `k-map`, `distinct l-diversity`, `delta-presence`) and `data_leakage_linear`/`data_leakage_mlp`. Evaluation runs fewer model fits.

## 0.25.1 (2026-10-29)

No result or config changes; no golden re-record is needed.

### Fixed

- Loading stopped with `data.ordinal_column_categories[...] does not include observed value(s) ['False', 'True']` for an ordinal True/False column with blanks. Since 0.24.0 such a column is loaded as the text "True"/"False", while its schema order `[false, true]` is read as true/false values; the ordinal encoding now accepts both forms.

## 0.25.0 (2026-10-29)

Changes the fairness score and so the ranking; re-evaluating an existing experiment is enough (generation is unchanged). The golden runs need re-recording on the Linux GPU machine: models that had blank fairness gap errors now have values.

### Changed

- **Every model gets holdout fairness gap errors.** From 0.20.0, a model whose synthetic-trained classifier did not beat chance on the holdout had blank errors and was left out of the fairness score. That gate was not needed: such a classifier predicts much the same for every group, so its errors come out about as large as the real gaps, the score of a dataset that erased the disparities. Leaving those models out let the independent-marginals baseline be ranked on log disparity alone (it came first overall in a simulated-data check) and made models flip between replicates. `fairness_signal` and the balanced-accuracy interval stay in `fairness_gaps.csv`, reported but not ranked.
- **`config_sim.yaml` uses the default TSTR XGBoost** (`evaluation.xgboost_params: null`) instead of parameters a collaborator tuned for another model. A run with this config needs a new experiment id.

### Added

- **`scripts/tune_tstr_xgboost.py`** tunes the TSTR XGBoost on the real train rows outside the tuning split (Optuna, macro AUPRC, patient-grouped stratified folds), scores the defaults and the configured parameters on the same folds with the gain's standard error, and prints the `evaluation.xgboost_params` line to paste. See the user manual, "Utility: holdout TSTR".

## 0.24.0 (2026-10-29)

Changes the default generators and the raw data for some columns, so use a new experiment id. No golden re-record is needed: the golden runs use neither PATE-GAN nor True/False columns with blanks.

### Changed

- **PATE-GAN is off by default.** It is no longer in the default `generation.synthcity.names` or in the shipped `config_sim.yaml`, `config_loris.yaml` and `config_hepatitis.yaml`. Its output currently collapses: most columns hold a single value, and some are blank in every row. Add `pategan` back to the list to run it.

### Fixed

- **True/False columns with blanks now match across stages.** pandas reads such a column as Python bools, but every CSV the pipeline writes and reads back holds the text `"True"`/`"False"`. The raw split and the imputed and synthetic data therefore had different labels, so `column_differences.csv` scored the column 1 for every model, the column topped every `<model>_top_columns` figure with real and synthetic bars side by side, and a run that imputed in the same process saw other labels than a resumed one. These columns are now read as `"True"`/`"False"` text from the start.

## 0.23.2 (2026-10-28)

No config changes and no golden re-record needed. Imputed values change only for binary columns where the imputation model is certain (a predicted probability of exactly 0 or 1), which used to stop the run.

### Fixed

- miceforest imputation no longer stops with `ValueError: data must be finite, check for nan or inf values` on a binary column with a very rare level. LightGBM then predicts a probability of exactly 0 or 1, and miceforest's log-odds for mean matching became infinite. The probabilities are now clipped to [1e-12, 1 - 1e-12] before the log-odds, which keeps their order.

## 0.23.1 (2026-10-28)

No result or config changes; old results stay comparable and no golden re-record is needed.

### Fixed

- miceforest imputation no longer stops with `LightGBMError: Do not support special JSON characters in feature name` when a column name contains `"`, `,`, `:`, brackets or braces. The imputer now gives LightGBM positional names (`c0`, `c1`, ...) and maps the results back, so output column names are unchanged.

## 0.23.0 (2026-10-28)

`configs/config_sim.yaml` now uses simulated dataset v1.3 (experiment id 1.3); results are not comparable with v1.2 runs.

## 0.22.1 (2026-10-28)

Dashboard and log only; results stay comparable with 0.22.0 and no golden re-record is needed.

### Changed

- **Models timeline labels say where a model is.** While the run goes on, the label names the step: *synthcity running*, or *generation done* between steps. Only once the run has ended does it say *done*, and it is green only when nothing failed. Failed metrics turn it amber (*done, 12 metrics failed*), and a failed step turns it red (*synthcity failed*). Before, PATEGAN showed a green *done* after its synthcity and SynthEval metrics failed.
- **HPO search table:** the median trial time stays after the search ends, and the last column shows the search's total time (first trial's start to last trial's end) instead of the time left once it is over. With `objective: auto` the main study's trials are copies of the probe's, stamped at copy time, so the median was lost once the search finished. It is now read from the probe study.
- **Resources by task:** each generation fit and each HPO search logs what it used (`[ctgan__rep2] fit took 42 s (peak RAM ..., CPU ... cores on average, peak GPU memory ...)`, `[ctgan_hpo] HPO search took ...`). Once a generation worker has ended, these rows replace its single row, so replicates (×3) and tuned fits (`ctgan_hpo`) show apart, and the search shows under *HPO search*, as they already did for the evaluation steps.

## 0.22.0 (2026-10-28)

Renames synthetic datasets, so use a new experiment id: cached sets under the old names are not reused. The generated data and the metrics are otherwise unchanged (same seeds per replicate). The golden runs need re-recording on the Linux GPU machine for the new row names (`ctgan` is now `ctgan__rep1`) and because tuned models whose search found no passing trial are no longer rows.

### Changed

- **Replicates are named `<model>__rep1`, `<model>__rep2`, `<model>__rep3`.** The first replicate used to keep the plain model name next to `__rep1` and `__rep2`, which read as one replicate too many. Even a single replicate is now `<model>__rep1`.
- **The TabPFN variant fitted on data with missing values is `tabpfn_standard_raw` / `tabpfn_custom_raw`** (was `tabpfn_standard` / `tabpfn_custom`), next to `tabpfn_standard_imputed` / `tabpfn_custom_imputed`. The config value (`generation.tabpfn.data_variants: [raw]`) is unchanged.
- **All generation runs in parallel.** TabPFN (each variant and data variant), TabPFGen, TabularARGN and CDTD now get a process of their own in the same pool as the synthcity models, instead of running one after another in the main process after them. TabPFN starts first, since its fits take longest on wide data. TabPFN picks its GPU itself and does not take a GPU slot, so watch its memory on a small GPU.
- **A tuned model whose HPO search found no passing trial is no longer fitted or evaluated.** It would only repeat the untuned model (same settings, same seeds); before, its datasets were saved as copies and every metric was computed twice. The report lists it as *Not ranked* with the reason, and evaluation skips `<model>_hpo` sets an earlier version saved for such a model.
- **Metric overview figures** (`metrics_utility`, `metrics_privacy`, `metrics_fairness`): no figure title (it overlapped the first row of panels; report.md explains the panels), metrics ordered by importance (TSTR and detection first for utility, Anonymeter and distance MIA first for privacy, the holdout fairness gap errors first for fairness; see `METRIC_PRIORITY` in `synthdata/plotting/evaluation_plots.py`), and models in one fixed order (generators by name, each tuned model after its untuned one, baselines last) in these and the rank trade-off plots. The report now embeds all three however tall they are, instead of linking them.
- **Run dashboard, Models timeline:** every model the config will produce is listed from the start, each tuned model on its own row under its untuned one. The untuned row shows the untuned fits, the tuned row the HPO search and the tuned fits, or *none passed*. Fits in the main process count as *generation* (no separate *generation (main process)* step), the baselines' generation shows where evaluation draws them, and SynthEval's main and one-vs-rest or binary-target passes are one *syntheval* step with the later passes shaded. How many models run at once and with how many threads is one line above the timeline rather than repeated per step.
- **Run dashboard, Resources:** tasks are no longer shown as running once the run has ended, and every model is listed with its peak use. Each worker process now logs its own peak RAM, average CPU and peak GPU memory when it finishes (`... finished after 42 s (peak RAM 1.20 GiB, CPU 2.10 cores on average, peak GPU memory 0.50 GiB); ...`), so models that finished between two once-a-minute samples are no longer missing.

### Fixed

- A worker process that had written its result but did not exit (synthcity's Bayesian network: joblib's idle process pool lingers for 300 s) held its slot and showed as still generating for 5 minutes. Workers now shut that pool down, and the parent stops a worker that has not exited 30 s after writing its result.

## 0.21.1 (2026-10-28)

No code or config changes; results stay comparable with 0.21.0.

### Changed

- The golden reference runs (`tests/integration/fixtures/golden/baseline_run_linux_cuda.csv` and `baseline_run_linux_cpu.csv`) are re-recorded on Linux for 0.21.0. They now include the fairness gap-error columns and `fairness_signal` (0.20.0), the detection metrics without `depth` ignored (0.19.0), and generator outputs rounded to the train number format (0.19.0). The CUDA reference had last been recorded before 0.12.0, so it also picks up the subgroup privacy gap columns.

## 0.21.0 (2026-10-27)

No result changes; old results stay comparable and no golden re-record is needed.

### Added

- **`synthdata-run` sets up and checks the separate generator environments first.** When the generate stage is selected and TabularARGN or CDTD is enabled, it checks the needed submodule checkout (`submodules/cdtd_simple`), runs `uv sync --frozen --project envs/<name>` (a no-op once installed) and imports PyTorch in that environment, printing whether it sees CUDA. Any failure stops the run before imputation, with the command to fix it, instead of failing when generation reaches that model hours later. You no longer need to run `uv sync --project envs/<name>` by hand.
- New config key `compute.sync_envs` (default `true`); `false` skips the `uv sync` for offline machines whose environments are already installed.

## 0.20.0 (2026-10-27)

Changes the fairness score and so the overall ranking: rankings from earlier versions are not comparable. Generated data is unchanged, so re-evaluating an existing experiment is enough (no new experiment id needed for generation). The golden runs need re-recording on the Linux GPU machine (new columns and fairness ranks).

### Changed

- **New ranked fairness metrics: holdout fairness gaps** (custom evaluator `fairness_gaps`, on by default). The holdout TSTR classifier is fitted on each synthetic dataset and on the real train split, and both predict the holdout. Per class and protected group, fairlearn gives the demographic parity, equal opportunity and equalized odds gaps, and each score (`demographic_parity_gap_error`, `equal_opportunity_gap_error`, `equalized_odds_gap_error`) is the average distance between the synthetic and the real gap: 0 keeps the real disparities, while erasing or inverting them scores high. When the synthetic-trained classifier does not beat chance on the holdout (bootstrap 95% interval of balanced accuracy), the scores are blank, `fairness_signal` is 0, and the model is left out of the fairness score instead of being scored worst.
- **SynthEval's statistical parity, equalized odds and equal opportunity are reported but no longer ranked.** Their classifier is fitted and scored inside the synthetic data, so a dataset with no class signal predicted one class and scored a perfect 0. On the simulated clinical dataset, ARF, TabularARGN, DDPM and the marginals baseline did, and CDTD, the one generator with a learnable signal, ranked last on fairness. With the new scores, TabularARGN keeps the real gaps best (demographic parity error 0.056), then ARF (0.077) and CDTD (0.110); DDPM and the marginals baseline are gated.
- New output files `fairness_gaps.csv` (per model) and `fairness_gaps_by_group.csv` (every gap per class and group), a new report subsection, and new `combined_evaluation.csv` columns under `custom/fairness`.
- New dependency: `fairlearn`.

## 0.19.0 (2026-10-27)

Changes generated data and the ranking: use a new experiment id, since cached synthetic sets keep their old format and old rankings counted detection. The golden runs need re-recording on the Linux GPU machine (detection values and rounded generator output move).

### Changed

- **Synthetic numbers get the train format.** Every numeric (non-categorical) column of every generator's output is clipped to the train min and max and rounded to the train column's decimal places, as SDV does by default (rdt's `FloatFormatter` rules, reimplemented in `synthdata/generation/numeric_format.py` and checked against rdt 2.0.0). Counts that are whole numbers in train stay whole numbers: ARF wrote decimals into them in about 95% of rows. No config key; categorical columns are not touched.
- **XGBoost and MLP detection are reported but no longer ranked.** On the simulated clinical dataset XGBoost detection was 1.000 for every generator and the marginals baseline (so it rewarded only the copy of train), and MLP detection scored the marginals baseline like a copy. Both stay in `combined_evaluation.csv`; the linear detector stays ranked.

### Fixed

- synthcity fork: `detection_xgb` passed `depth: 3`, which XGBoost ignores, so its trees grew to depth 6. It now passes `max_depth: 3`.

## 0.18.0 (2026-10-27)

Default generator list and a TabularARGN default change. Runs that keep the default `generation.synthcity.names` or TabularARGN params produce different models, so use a new experiment id; the golden runs do not use ddpm or TabularARGN and stay valid.

### Changed

- **ddpm is off by default.** It is no longer in the default `generation.synthcity.names` or in the shipped `config_sim.yaml`, `config_loris.yaml` and `config_hepatitis.yaml`. In the untuned simulated-data comparison it still learned the columns independently (its correlation and mutual-information errors matched the independent-marginals baseline, and its TSTR was below it). Add `ddpm` to `generation.synthcity.names` to run it. CDTD (`generation.cdtd`) is the diffusion model to use instead.
- **TabularARGN value protection is off by default** (`generation.tabularargn.params: {value_protection: false}`). With it on, mostlyai-engine 2.7.3 can still write its `_RARE_` token even with `rare_category_replacement_method: sample`, and the run then stops with "tabularargn made categories ... not in train". The reason and the repro are in `docs/verification.md`.

## 0.17.0 (2026-10-22)

Imputed values change, so results are not comparable with earlier runs: use a new experiment id and re-record the golden runs.

### Changed

- New default imputer `imputation.method: miceforest`: MICE with LightGBM forests and predictive mean matching (the `miceforest` library, new dependency; LightGBM capped below 4.7). Each gap gets a real observed value from a row with a close prediction, so filled columns keep their spread and category shares instead of MissForest's narrow spikes and single-class fills. Settings in `imputation.miceforest` (`iterations`, `mean_match_candidates`, `num_threads`). `missforest` is still available. The example configs now use `miceforest`. Run `uv sync` to install it.
- Real-vs-synthetic figures (`plots/generation/<model>.png`, `<model>_top_columns.png`) and `column_differences.csv` now compare the real train values that were recorded with the synthetic values as released (blanked where the synthetic missing indicator is 1), so imputed values appear on neither side. Panel titles show each side's share of blanks. The old filled-vs-filled view, which is what the metrics score, is `<model>_filled.png` (written when there are missing indicators).

### Added

- `missing_blocks.csv` (written by `synthdata-impute`, or on its own by the new `synthdata-missing-blocks --config ...`): columns that go missing together, and a candidate label for each missingness pattern (every column with a gap) (`skip_logic_candidate`, `form_not_given_candidate`, `item_missing`) with the decision-tree rule behind it, to review against the codebook.
- `imputation.missing_indicators.blocks` (`{name: [columns]}` or `"auto"`, default `{}`) and `block_min_jaccard` (default 0.9): one `<name>__missing` flag per block, 1 where the whole block is missing; the released copy blanks the whole block there. Column flags then count only the gaps outside whole-block rows.
- `dependencies.csv` from the new `synthdata-dependencies --config ...`: to help slim the dataset, an exact search over every column pair, with no cutoffs and nothing dropped. It covers functional dependencies, with a chance-corrected score so identifier-like columns are labelled `id_like` instead of passing as rules. It covers one-condition rules, which catch skip logic, kept when a Bonferroni-corrected binomial test says chance can't explain them. It also covers hierarchies, every identifying set of role columns (Desbordante's HyUCC) and every numeric column's linear R². Each finding has a suggested action. `--max-error` (default 1%) only picks the readable shortlist; `dependencies_pairs.parquet` and `dependencies_rules.parquet` hold everything. `--max-lhs 2` (opt-in, hours) adds two-column rules. Desbordante runs in its own environment (`uv sync --project envs/desbordante`; Linux or macOS, AGPL-licensed, so synthdata never imports it).
- `synthdata-profile --config ...` writes `missing_blocks.csv`, `dependencies.csv` and `skip_logic_comparison.csv` (skip logic found by the blocks report's tree and by conditional FDs, side by side). It needs `envs/desbordante` (Linux; WSL on Windows) and stops with an error without it; `--blocks-only` skips the Desbordante part.
- `evaluation.dependency_rules` (default `null`): a file of accepted rules (rows of `dependencies.csv` or `missing_blocks.csv` with a `check_rule`). Evaluation writes `dependency_violations.csv` and adds a `dependency_rules` row per model to `checks.csv`, warning when a model breaks the rules more often than the real holdout (plus 1 percentage point).

### Fixed

- Categorical axes in the plots sort labels that read as numbers by value (1, 2, ..., 10), even when they are stored as text; before, they sorted as text (1, 10, 11, 2). Schema `ordinal_order` still wins.

## 0.16.2 (2026-10-22)

No result or config changes; old results stay comparable and no golden re-record is needed.

### Fixed

- A config that turns on no generator now stops at once with an error that names the keys to turn on. `synthdata-run` checks before any stage starts (so imputation is not run for nothing) whenever the `generate` stage is selected, and `synthdata-generate` checks before loading data. Before, such a run did all of imputation first and only stopped after logging `Generated/loaded 0 synthetic datasets: []` (on versions before 0.9.0 it went on to evaluation and failed on an empty experiment folder). Runs with only the `impute` or `evaluate` stage are unaffected.

## 0.16.1 (2026-10-21)

No result or config changes; old results stay comparable and no golden re-record is needed.

### Fixed

- Security update in `uv.lock`: certifi 2026.2.25 to 2026.10.19 (GHSA-6q48-6c7w-9gw2).
- Still open, because a fix needs a pinned package to move: torch 2.7.1 and monai 1.5.2 (torch pin), pyarrow 21 (anonymeter needs pyarrow below 22, fix is 23.0.1), transformers 4.57 (be-great and mamba-ssm need 4.x, fixes are in 5.x) and datasets 2.14 (be-great pin, fix is 5.0.1). The `envs/cdtd` and `envs/tabularargn` lock files have no known vulnerabilities.

## 0.16.0 (2026-10-20)

A new optional generator; nothing changes unless you turn it on, so existing results and golden runs stay comparable.

### Added

- CDTD (continuous diffusion for mixed-type tabular data, ICLR 2025) as `generation.cdtd` (`enabled`, `env_dir`, `source_dir`, `params`, `fit_params`, `sample_params`, `pool_factor`; off by default). The authors' `cdtd_simple` code is the new submodule `submodules/cdtd_simple` (run `git submodule update --init`); it needs Python 3.13 and a newer torch, so it has its own environment (`uv sync --project envs/cdtd`) and runs as a subprocess. Writes `cdtd.csv` (plus replicates). A reference test checks that our runner reproduces the authors' notebook row for row; deviations are in `docs/verification.md`.

### Changed

- The subprocess plumbing TabularARGN used is now shared (`synthdata/generation/sidecar.py`), and progress bars from these subprocesses are logged at most once a minute.

## 0.15.0 (2026-10-20)

A new optional generator; nothing changes unless you turn it on, so existing results and golden runs stay comparable.

### Added

- TabularARGN (MOSTLY AI's autoregressive generator, `mostlyai-engine==2.7.3`) as `generation.tabularargn` (`enabled`, `env_dir`, `params`, `sample_params`; off by default). Its package pins torch 2.13 and `psutil<6`, which clash with this project's, so it lives in its own environment (`uv sync --project envs/tabularargn`) and runs as a subprocess. It fits on the imputed train split, writes `tabularargn.csv` (plus replicates), has no HPO, and fills class quotas by fixing the target as seed data. See the user manual (Generators) and `docs/verification.md`.

## 0.14.0 (2026-10-20)

TabPFN results change: use a new experiment id for runs with `generation.tabpfn.enabled`. No golden re-record is needed (the golden run has no TabPFN models). No config key changes.

### Changed

- TabPFN generation averages 1 permutation per column instead of tabpfn-extensions' default 3. Upstream's 3 permutations are 3 identical fits (the permuted column order is dropped and the seed is fixed), so this changes no results in distribution and cuts TabPFN generation time to about a third. A Hepatitis comparison, including 3 seeded permutations with the order fixed, found no metric difference beyond chance: `docs/verification.md`, row "tabpfn permutations".
- TabPFN's classifier and regressor, and the standard variant's label classifier, are seeded with each replicate's seed instead of TabPFN's fixed `random_state=0`, so replicates no longer share their fitted models and the replicate spread covers the model's own randomness.

## 0.13.0 (2026-10-20)

The simulated and LORIS configs change HPO selection: use a new experiment id for them (old Optuna studies are stale). The hepatitis config, and so the golden run, is unchanged; no re-record is needed.

### Added

- `generation.hpo.constraints.enforce` (default `true`). With `false`, every HPO screen is still measured, stored on each trial (`screens`, `screen_details`, and the new `screens_enforced`) and logged (`trial N fails screens [...] (logged, not enforced)`), but no trial is marked infeasible, so the best score wins and no search falls back to the default settings. The dashboard shows failed screens in the trial tooltip and counts only enforced failures as infeasible.
- `checks.csv` gains `screen_missing_classes`, `screen_category_coverage`, `screen_protected_coverage`, `screen_protected_share_gap` and `screen_dcr_closer_to_train` rows: the HPO screens measured on every final dataset, with train as the fitted data and the holdout as the unseen rows, whether or not the search enforced them.

### Changed

- `configs/config_sim.yaml` and `configs/config_loris.yaml`: `hpo.constraints.enforce: false`, and `hpo.objective: tstr_macro_auprc` for every model instead of `auto` (which chose three different objectives on the sim run). The sim config also sets `hpo.tstr_seeds: 3`, since its `evaluation.xgboost_params` make one TSTR fit seed-dependent. Why AUPRC rather than macro-F1, with evidence from the sim run's study database: `docs/verification.md`, HPO objective section. The sim config also sets `hpo.min_delta: 0.01` (about 1.5 bootstrap SEs, since seed noise matched the bootstrap SE on the sim run) and raises the TVAE and RTVAE epoch ranges to 25-300 (their untuned models now train 300 epochs) with timeouts raised to match.
- Class quotas: a short class the generator makes too rarely for the remaining batches to fill a tenth of it no longer sizes the top-up batches, and top-ups stop once every short class is like that (logged with each class's rate). Before, such a class drove batches of up to 10x the train size for nothing (PATE-GAN on the simulated data).
## 0.12.0 (2026-10-20)

Existing metrics and ranks are unchanged; two new reported (unranked) columns appear, so the golden runs gain those columns (Linux CPU golden updated; the Linux CUDA golden needs a re-record). No new experiment id is needed; old evaluations simply lack the new columns.

### Added

- Subgroup privacy gap (fairness of privacy): the holdout distance membership attack (`distance_mia_auc`) is now also run inside each protected group, using the same groups as SynthEval's fairness metrics (each category or `data.protected_bins` bin with at least 5% of the train rows). `combined_evaluation.csv` gains `subgroup_distance_mia_auc_gap` (largest AUC difference between groups of one protected column; 0 = equally exposed) and `subgroup_distance_mia_auc_max` (the most exposed group's AUC) under custom fairness. Both are reported, not ranked: a copy of train leaks equally in every group, so the gap cannot tell it from a fresh draw. It runs whenever `holdout_distance` is selected and protected columns are declared; there is no new config key.
- `report.md`: a new **Privacy by protected group** subsection under Fairness explains the two columns and shows each group's AUC per model and its patient counts; the privacy section links to it.
- `privacy_subgroups.csv` in the evaluation folder: each model x protected group with its train and test patient counts, AUC and standard error (Hanley & McNeil). Groups with fewer than 10 patients on either side get no AUC.

## 0.11.0 (2026-10-20)

ddpm results change: use a new experiment id for runs that include ddpm. No golden re-record is needed (the golden run has no ddpm).

### Fixed

- ddpm no longer collapses. Its sampler (the TabDDPM reference code, which synthcity ports) never clipped the predicted clean numeric values, so small denoiser errors grew at every reverse step until numeric values were in the thousands on a scale where real ones lie within about ±5. The inverse transform hid this by piling those values on each column's minimum or maximum, and the categorical part, fed them, produced a few categories only (the simulated run's ddpm trials covered 23% of a column's common categories and missed protected-group shares by 0.81). The fork now clips the predicted values to each column's training range at every sampling step. On a test table the fix took the per-column category share error from 0.28-0.47 to 0.04 (sampling noise 0.02). Details in `docs/verification.md`, ddpm row.
- ddpm's learning rate now decays per optimizer step, as in the TabDDPM reference, instead of per epoch.
- The synthcity fork also carries its `wasserstein_dist` fix (runs without KeOps).

## 0.10.1 (2026-10-20)

Results stay comparable: no new experiment id is needed, and a run can be resumed with its own experiment id. No golden re-record is needed (the fixture is far below the size where geomloss switched to KeOps, so its Wasserstein value is unchanged).

### Fixed

- `stats.wasserstein_dist` (synthcity fork) runs on geomloss's plain-torch backend instead of switching to KeOps above 5000 x 5000 points, so it works where KeOps cannot compile. When it does fail, it no longer leaves autograd off for the worker, which used to make `alpha_precision`, `identifiability_score`, `detection_mlp` and `data_leakage_mlp` fail too. Configs that dropped `wasserstein_dist` from `evaluation.synthcity.metrics` as a workaround can put it back.
- Generation refits a cached synthetic CSV that has no rows, no target column or cannot be read, with a warning, instead of passing it to evaluation. Evaluation skips an empty CSV with an error naming it rather than failing every metric on it.
- When no HPO trial passes the screens, `<model>_hpo` is saved as a copy of the untuned sets instead of being refitted with the same settings and seeds (about 2 h per replicate for ddpm on the clinical data). With `hpo.final_n_iter_override` set, the training length differs, so it is still refitted.

## 0.10.0 (2026-10-19)

Results are unchanged with the default config. A config that sets the new key changes the HPO objective and holdout TSTR: use a new experiment id. No golden re-record is needed (the golden config does not set it).

### Added

- `evaluation.xgboost_params`: your own `XGBClassifier` parameters for the classifier that predicts the target in holdout TSTR/TSTS, the HPO objective and its real-data ceiling, for example the parameters of a baseline model tuned on the real data. Keys you leave out keep the defaults; `random_state`, `seed`, `objective` and `num_class` are refused, and class-balanced weights still apply. SynthEval's and synthcity's utility metrics, `fid_detection_auc` and the privacy attacks keep their own classifiers. `configs/config_sim.yaml` sets it to a collaborator's tuned baseline parameters as an example.
- `manifest.json`: the evaluation entry (and the generation entry when HPO runs) records the classifier parameters used as `xgboost_params`.

## 0.9.0 (2026-10-19)

Results stay comparable and the golden run is unchanged: no new experiment id is needed, and a failed run can be resumed with its own experiment id. The one change to generated rows: a class top-up that asks for more than 10,000 rows at once is now drawn in chunks with their own seeds, so a model that needed one draws different (equally valid) rows than before.

### Added

- `generation.continue_on_model_failure` (default `true`): when one model's search, fit or sampling fails, the others carry on and evaluation runs on every model that finished. Before, one failed model (a PATE-GAN out-of-memory error after 36 h on the simulated data) stopped the run before evaluation. Failed models are listed in the new `<generation dir>/generation_failures.json` and under **Read with care** in `report.md`; the generate stage fails only if no synthetic dataset is left. Set it to `false` for the old behaviour.
- GPU memory is shared by measurement: a fit starts on a GPU only when the memory its model needs (its largest measured peak plus a margin, or a quarter of the GPU before its first fit) fits next to the fits already there. This applies with `compute.fits_per_gpu: auto` and with a number. `gpu_slots/fits.csv` gains a `peak_vram_gib` column (new files only).
- Dashboard: each HPO study that stopped short says why (*no gain in N trials*, *time budget*, *stage time limit*, *generation failed*); the objective and its range sit under each trial plot and in each trial's tooltip (the separate Objective column is gone); hovering a generation bar lists its phases (untuned fits, HPO search, tuned fits) with their lengths instead of repeating the model name.
- HPO logs `search ended at its time budget` when a study's timeout ends it.

### Fixed

- A model's process now hands its cached GPU memory back after every fit. Before, PyTorch kept each worker's highest use for the rest of its search (TVAE and RTVAE held 20 GiB each between trials), which left too little for the other models.
- Sampling draws at most 10,000 rows per call, and a fit or chunk that runs out of GPU memory is retried up to 3 times with the same seeds after the GPU frees up.
- Dashboard: hovering a hollow dot (a trial that failed a screen) now shows its tooltip; only the dot's outline reacted before, so models where no trial passed showed nothing.

## 0.8.2 (2026-10-19)

Results are unchanged: no new experiment id or golden re-record is needed (no numerical library moved).

### Removed

- Legacy code that was not part of the pipeline, was no longer maintained and caused most of the security alerts. The tag `legacy-archive` marks the last commit that has it; restore a path with `git checkout legacy-archive -- <path>`.
- `scripts/document_pipeline/` (old PII and Markdown-parsing scripts). This closes both CodeQL alerts.
- `apps/presidio/` (the Presidio PII Streamlit app) and the `presidio` extra, which pulled in an old `transformers` and `sqlitedict`. `uv sync --extra presidio` no longer works.
- The `ydata` extra and `notebooks/ydata-test.py`. `ydata-synthetic` 1.4.0 pins TensorFlow 2.15, Keras 2, an old `requests`, `pytest<8` and old Jupyter, and caused most of the Dependabot alerts. `uv sync --extra ydata` no longer works.

### Fixed

- Security updates in `uv.lock` for packages with known vulnerabilities, among them aiohttp, pillow, gitpython, cryptography, urllib3, tornado, jupyterlab, notebook, jupyter-server, starlette, protobuf and pytest (7 to 9). numpy, pandas, scipy, scikit-learn, xgboost, torch and the generators stay at their old versions.
- `python-dotenv` is now a direct dependency: `synthdata/__init__.py` imports it, but it was only installed through other packages.

## 0.8.1 (2026-10-16)

### Fixed

- TabPFN no longer refits to top up a class that fell short of its quota (`generation.match_class_prior`). Each top-up was a whole new fit, about 10 h on wide data. The class now stays short, recorded in `diagnostics/class_sampling.csv` and flagged by `checks.csv`, as for any other model after its last batch. Other models are unchanged.

## 0.8.0 (2026-10-16)

Results are not comparable with 0.7.x: use a new experiment id.

### Added

- `data.protected_bins`: bin edges for numeric protected columns, `{column: [edges]}`. The fairness gap metrics compare each bin with the rest, and log disparity and the HPO protected-group screens use the same bins (the screens fall back to train quartiles without them).
- SynthEval's fairness gap metrics (`statistical_parity`, `equal_opportunity`, `equalized_odds`) now run when a protected column has more than two groups: each group with at least 5% of the rows is compared with the rest and the gaps are averaged. Before, they failed on every model unless a protected column had exactly two values.
- TSTS (train on synthetic, test on synthetic) columns `tsts_macro_f1`, `tsts_balanced_accuracy`, `tsts_macro_auprc` in `tstr_holdout.csv`; reported, not ranked.
- `evaluation/metric_directions.csv` and `evaluation/metrics_{utility,privacy,fairness}.png`: every metric with its mean and 95% interval per model, whether higher, lower or closer to an ideal value is better, and the ideal value.
- `docs/metrics-guide.md`: what every metric means, in plain language.

### Changed

- `report.md` shows one row per model (mean and 95% interval over replicates) instead of one row per replicate, and embeds the metric plots.
- Trade-off plots show one labelled point per model with its interval; replicates are faint unlabelled dots.
- The dashboard shows the one-vs-rest SynthEval passes as one step.
- Data readiness checks leave out the `__missing` indicator columns.
- `evaluation.log_disparity.protected_bins` defaults to `data.protected_bins`; set it only to use different bins for log disparity.

### Removed

- TRTR (train on real, test on real) rows in `tstr_holdout.csv`: they equalled TSTR on `baseline_train_copy`, which stays.
- The median split of numeric protected columns: a numeric protected column without `data.protected_bins` is left out of the gap metrics, with a warning.

### Fixed

- HPO under `generation.hpo.stage_time_limit_hours` now leaves time for the refits of each model's top trials (`refit_top_k` x `refit_seeds`) as well as its final fits; before, the refits ran after the search's own deadline and could push the stage past the limit. Refits that would not finish in time are skipped.
- HPO `patience` no longer counts the random start-up trials, so a study can't stop right after them; the stop message reports the true best value.
- `report.md` said data readiness and imputation validation had not run when they had (it looked in the wrong folder).

Changes before 0.8.0 are in the pull requests and git history.
