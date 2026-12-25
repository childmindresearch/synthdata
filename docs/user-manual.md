# SynthData user manual

This guide walks you through the SynthData pipeline from installation to reading the final report. It is written for someone who knows Python and basic machine learning but has not used this repository before. Read it once from top to bottom; afterwards, the section headings work as a reference.

Two other documents complete this one:

- [`synthdata/config.py`](../synthdata/config.py) documents every configuration option with its default. This manual covers the options you will actually change.
- [`docs/verification.md`](verification.md) records how each generator and metric was checked against its paper or reference implementation, and every place where we deliberately deviate from it.

## Contents

1. [What the pipeline does](#1-what-the-pipeline-does)
2. [Install](#2-install)
3. [Your first run (Hepatitis example)](#3-your-first-run-hepatitis-example)
4. [The config file](#4-the-config-file)
5. [Stage 1: load and split the data](#5-stage-1-load-and-split-the-data)
6. [Stage 2: imputation](#6-stage-2-imputation)
7. [Stage 3: generation and hyperparameter search](#7-stage-3-generation-and-hyperparameter-search)
8. [Stage 4: evaluation](#8-stage-4-evaluation)
9. [Stage 5: plots and the report](#9-stage-5-plots-and-the-report)
10. [Reading report.md](#10-reading-reportmd)
11. [Experiments, caching and reproducibility](#11-experiments-caching-and-reproducibility)
12. [Setting up your own dataset](#12-setting-up-your-own-dataset)
13. [Troubleshooting](#13-troubleshooting)
14. [Glossary](#14-glossary)

## 1. What the pipeline does

You give SynthData a real tabular dataset (for example, one row per hospital visit) with a target column you care about predicting. It produces synthetic datasets from several generative models, then scores each one on four questions:

- **Fidelity**: does the synthetic data look like the real data, column by column and in the relationships between columns?
- **Utility**: does work done on the synthetic data give the answer real data would give? Can a model trained on it predict well on real data?
- **Privacy**: does the synthetic data leak information about the real people in the training data?
- **Fairness**: does the synthetic data distort outcomes for protected groups, such as sex or age bands?

It then ranks the models and writes one page, `report.md`, with the recommendation and all the evidence behind it.

The pipeline runs as four commands, `synthdata-impute`, `-generate`, `-evaluate` and `-plot`, with two more around them:

| Command | What it does | Main outputs |
| --- | --- | --- |
| `synthdata-impute` | Loads the data, splits it by patient into train, tuning and holdout, fills missing values | Split CSVs under `data_dir`, each imputation run in its own subfolder, validation and drift reports under `output/<name>/data_v_<version>/dataset/reports/` |
| `synthdata-setup` | Optional: installs what the chosen models need ahead of a run, and lists the models | Environments under `envs/`, TabPFN's weights |
| `synthdata-generate` | Tunes and trains each generator, writes synthetic datasets | One CSV per model in the experiment's `generation/` folder, the copies to share in `released/` |
| `synthdata-evaluate` | Scores every synthetic dataset on the holdout, ranks them | `combined_evaluation.csv`, `report.md` |
| `synthdata-plot` | Draws every figure and rewrites `report.md` with them embedded | PNG/HTML figures in the experiment's `plots/` folder |
| `synthdata-export` | Copies the output files that may leave the data environment into one folder (see [What is safe to share](#what-is-safe-to-share)) | A folder with the shareable files and their `sensitivity_index.csv` |

Every command takes the same `--config path/to/config.yaml`. That single YAML file is the source of truth for a run.

## 2. Install

You need [uv](https://docs.astral.sh/uv/) (the Python package manager this project uses) and git.

```bash
git clone https://github.com/childmindresearch/synthdata.git
cd synthdata
git submodule update --init --recursive   # our pinned forks of synthcity and SynthEval, and CDTD
uv sync
```

- That is the whole installation. A generator whose libraries conflict with the main environment has one of its own, which is installed the first time a run needs it. To have the downloads done ahead of a run, use `uv run synthdata-setup --config path/to/config.yaml` ([Setting models up](#setting-models-up)).
- The TabPFN generators run locally, but their model weights download only after your Prior Labs account has accepted the weights' license, so create a file named `.env` in the repository root containing `TABPFN_TOKEN=<your API key>` (see [TabPFN model license](#tabpfn-model-license)). If you do not have a key, leave `tabpfn` out of `generation.models`.
- On Linux x86-64, PyTorch is installed with CUDA 12.8 support, so an NVIDIA GPU is used automatically. `device: auto` picks the GPU when there is one.
- Run every command from the repository root. Relative paths in the config are resolved from the folder you run the command in.
- If you will commit to the repository, run `uv run pre-commit install` once. Besides formatting, it refuses to commit any data file (CSV, Parquet, Excel and similar) outside the test fixture and `configs/schemas/`, so patient data cannot reach git by accident. CI runs the same check.

### TabPFN model license

The `tabpfn` Python package and the TabPFN model weights are licensed separately. The weights come under a Prior Labs non-commercial license per model version, which you accept once per account on the Licenses tab at [ux.priorlabs.ai](https://ux.priorlabs.ai); your API key from the same site goes in `TABPFN_TOKEN`. The pipeline loads the version set in `generation.tabpfn.model_version` (default `v3.5`). TabPFN-3 License v1.0 (24 March 2026) and TabPFN-3.5 License v1.0 (9 September 2026) have the same terms. This summary is not legal advice; the license text governs.

Who it affects: anyone who runs the `tabpfn_*` generators, or uses their outputs. The terms cover outputs, so they apply to every synthetic table those generators write, including the labels TabPFN assigns.

| Term | What it means here |
| --- | --- |
| Non-commercial use only (sections 1c, 2a, 2b) | Testing, evaluation and research not tied to commercial gain, on public or private data. No production systems, revenue-generating work, client deliverables or commercial decision-making. |
| Outputs (2d) | Synthetic data from TabPFN may be used only for non-commercial purposes, and not to train a model that rivals TabPFN. Prior Labs claims no ownership of outputs. |
| Releasing synthetic data | Before sharing TabPFN-generated data outside your team, for example as a non-commercial research release, make sure the release terms keep recipients to non-commercial use. A release under terms that allow commercial reuse (such as CC BY or CC0) conflicts with 2d; release synthetic data from the other generators instead, or get a commercial license. |
| Who accepts (preamble) | You accept as a professional. Accept on behalf of your employer only if you are authorized to bind it; otherwise ask whoever handles licensing there. |
| Data protection (2e, 4a) | Inputs and outputs must comply with GDPR, the EU AI Act and similar rules, with safeguards suited to the data. Clinical data needs the usual approvals regardless of the model. |
| Weights (3, 4) | This repository does not ship weights. Copying them to others requires the license text and Prior Labs' attribution notice; hosting the model as a service needs a commercial license. |
| Revocation (7b, 7d) | Prior Labs can end the license by notice, after which the model and its copies must be deleted. The generation log records which weights each run used (`[tabpfn] using model weights ...`). |

Commercial use needs a separate license from Prior Labs.

Check the install with the fast test suite:

```bash
uv run pytest tests/unit
```

## 3. Your first run (Hepatitis example)

[`configs/config_hepatitis.yaml`](../configs/config_hepatitis.yaml) uses the public UCI Hepatitis dataset (155 patients). It downloads automatically and runs on a laptop CPU. Run the four stages:

```bash
uv run synthdata-impute   --config configs/config_hepatitis.yaml --plot
uv run synthdata-generate --config configs/config_hepatitis.yaml --plot
uv run synthdata-evaluate --config configs/config_hepatitis.yaml --plot
uv run synthdata-plot     --config configs/config_hepatitis.yaml
```

`--plot` draws that stage's figures as it goes, and the evaluate stage rewrites the report with them, so `synthdata-plot` is only needed to redraw figures later (after changing `plots` settings, or for a stage run without `--plot`). `uv run synthdata-run --config configs/config_hepatitis.yaml` runs the first three commands in one go, with `--plot`, and keeps a log; see [Long runs and remote machines](#long-runs-and-remote-machines). When the last command finishes, open:

```
output/hepatitis/data_v_1.0/exp_v_0.1/report.md
```

`data_v_1.0` comes from `data.version` and `exp_v_0.1` from `experiment.id`; everything that experiment produced is in that one folder ([section 11](#11-experiments-caching-and-reproducibility)). Read [section 10](#10-reading-reportmd) to understand what you see. To make the first run faster, set `generation.hpo.enabled: false` (models train with library defaults) or shorten `generation.models` to two or three models.

### A larger run (diabetes example)

[`configs/config_diabetes.yaml`](../configs/config_diabetes.yaml) is the second example: 7,910 hospital stays of 5,600 patients, 37 features and a target with three classes (not readmitted, readmitted after 30 days, readmitted within 30 days). It is a sample of the public [Diabetes 130-US hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) table. Use it to check what the small example cannot: several rows per patient, more than two classes, and hyperparameter searches with enough data to tell trials apart. It is meant for a machine with an NVIDIA GPU.

Prepare the data once, then start the run in the background:

```bash
uv run python -m scripts.prepare_diabetes          # add --source openml if the UCI site is down
uv run synthdata-run --config configs/config_diabetes.yaml --detach
```

The first command downloads the table and writes `data/diabetes/source/diabetes_sample.csv`; the rules it applies are listed at the top of [the script](../scripts/prepare_diabetes.py). The report ends up in `output/diabetes/data_v_1.1/exp_v_0.1/report.md`.

Two columns are ordered brackets, `age` (`[0-10)` to `[90-100)`) and `weight`. The pipeline works with their position in that order, counted from 0: age 6 means 60 to 69 years. The synthetic data in `released/` and the group names in the fairness and privacy tables show the original brackets again; the scored copies in `generation/`, the splits and the split report hold the codes. The order is in the [variable schema](../configs/schemas/diabetes_variable_schema.csv).

Plan for most of a day: a longer list of 17 models took 14.5 hours on one RTX PRO 6000 (100 minutes of it evaluation; imputation was already done), with each model's search capped at 6 hours. For a quick look, set `generation.hpo.enabled: false`, or list only `[tvae, arf]` under `generation.models`.

## 4. The config file

A config has a few top-level keys and one section per stage. The example configs list only the settings worth reviewing; anything you leave out takes the default from [`synthdata/config.py`](../synthdata/config.py). A misspelled or unknown key stops the run and prints the list of valid keys, so a typo never fails silently.

```yaml
name: hepatitis       # short name used in default paths
seed: 42              # every random step derives from this
device: auto          # auto | cpu | cuda | mps

experiment:           # which experiment folder results go to (section 11)
data:                 # stage 1: source, schema, column roles, split
imputation:           # stage 2
generation:           # stage 3: models, HPO, number of rows, replicates
evaluation:           # stage 4: metrics, baselines, privacy attacks, ranking weights
plots:                # stage 5
disclosure:           # smallest count the shareable output files show (section 12)
```

The settings you will most often change, by section:

| Setting | What it controls | Example values |
| --- | --- | --- |
| `seed` | Split, imputation, model training and metrics | `42` |
| `experiment.id` | Folder name of this run; reusing it resumes the run | `"1.2"`, `null` (new id each run) |
| `data.source`, `data.path` | Where the data comes from | `csv`, `data/my.csv` |
| `data.version` | Label for this version of the data; change it when the data changes | `"1.0"` |
| `data.variable_schema_path` | CSV that says which columns are categorical or continuous | see [section 12](#12-setting-up-your-own-dataset) |
| `data.target_column` | The outcome column | `target` |
| `data.patient_id_column` | Groups rows by patient so no patient is in two splits | `patient_nbr` |
| `data.quasi_identifier_columns`, `sensitive_columns`, `protected_columns`, `protected_bins` | Column roles for privacy and fairness, and the groups of a numeric protected column | see [section 5](#5-stage-1-load-and-split-the-data) |
| `data.stratify_columns`, `stratify_bins` | What the split keeps balanced | `[target, gender, age]` |
| `imputation.method` | How missing values are filled | `miceforest`, `missforest`, `simple` |
| `generation.n_samples` | Synthetic rows per model | `null` (the real train size) |
| `generation.n_replicates` | Times each model is retrained with a new seed | `1`, or `3` for confidence intervals |
| `generation.models` | Which models run | `[ctgan, tvae, arf, tabpfn, cdtd]`; `synthdata-setup --list` shows all |
| `generation.hpo.*` | Hyperparameter search budgets | see [section 7](#7-stage-3-generation-and-hyperparameter-search) |
| `compute.workers`, `compute.cores_per_worker` | How many models generation and evaluation process at once, and the CPU threads each gets | `auto`, `4`; see [Using the machine's cores](#using-the-machines-cores) |
| `evaluation.baselines` | Reference rows scored next to the models | `[train_copy, marginals]` |
| `evaluation.external_datasets` | Datasets made outside the pipeline to score next to the experiment's own | `{ensemble: path/to/ensemble.csv}`; see [Datasets made outside the pipeline](#datasets-made-outside-the-pipeline) |
| `evaluation.equalize_size` | Score a dataset with more rows than `generation.n_samples` on a subsample of that size | `true`; see [Dataset size](#dataset-size) |
| `evaluation.primary_metrics` | The short, pre-registered metric set the ranking reads; every other metric is a diagnostic | the default six, see [Ranking](#ranking) |
| `evaluation.ranking_bootstrap` | Bootstrap draws behind the ranking's intervals and ties | `1000`; `0` = t-intervals over seeds only |
| `evaluation.ranking_agreement.*` | Whether predictive models rank on synthetic data as on real data, and whether they rely on the same features: on or off, ceiling resamples, TabPFN in the panel, feature importance on or off with its shuffles and splits | `{enabled: true, ceiling_resamples: 20, tabpfn: false, feature_importance: true, importance_repeats: 5, importance_splits: 5}`; see [Does model ranking carry over?](#utility-does-model-ranking-carry-over) |
| `evaluation.rank_weights` | How much fidelity, utility, privacy and fairness count in the overall score. All four keys are required; a config from before 0.50.0 with three keys still loads, with fidelity at 1 and a warning | `{fidelity: 1, utility: 1, privacy: 1, fairness: 1}` |
| `disclosure.min_cell_count` | Smallest count of real rows that the output files meant for sharing show exactly; see [What is safe to share](#what-is-safe-to-share) | `5` (default), `10`, `11` |

The two example configs are templates, not defaults for your data:

- [`config_hepatitis.yaml`](../configs/config_hepatitis.yaml): small, one row per patient, CPU-friendly.
- [`config_diabetes.yaml`](../configs/config_diabetes.yaml): larger, several visits per patient, three classes, for a GPU. Start here for real clinical data. It also shows the options that the small example leaves at their defaults.

### Long runs and remote machines

`synthdata-run` runs impute, generate and evaluate in order, each in its own process and each drawing its own figures, and stops at the first one that fails. Add `plot` to `--stages` to redraw every figure at the end as well. Only one run at a time may use an output root: a second `synthdata-run` on the same one stops at once with the first run's process id and log, since both would write the same experiment, HPO studies and GPU slot table. Everything the stages print goes to the terminal and to a log file:

```
<output root>/logs/<UTC time>_run.log      for example output/diabetes/logs/20261010T080000Z_run.log
```

`<output root>` is `output_dir` in the config. Logs sit next to the data-version folders, not inside an experiment, so a run that fails before generation still has its log.

Next to the log, `<UTC time>_resources.csv` records once a minute how much the run uses, and the log gets one line per stage with that stage's peaks (for example `peak use during generate: RAM 52.3 GiB, CPU 21.4 cores, GPU memory 43.6 GiB (43.5 GiB by this run)`). Use these to size a machine or a cluster job (see [Using the machine's cores](#using-the-machines-cores)). All times are UTC. The columns:

| Column | What it measures |
| --- | --- |
| `time_utc`, `stage` | When, and which stage was running |
| `pipeline_ram_gib` | Memory held by the run and all its worker processes. Memory shared between processes counts once per process, so this is an upper bound |
| `pipeline_cpu_cores` | CPU cores the run kept busy since the previous row (4.0 = four cores) |
| `system_ram_used_gib`, `system_ram_total_gib` | The whole machine, including other users |
| `gpu_util_pct`, `gpu_mem_used_mib` | All GPUs as `nvidia-smi` reports them, including other users; empty without an NVIDIA GPU |
| `pipeline_vram_mib` | GPU memory held by this run's processes |
| `gpu_mem_total_mib` | Combined memory of all GPUs (the limit line on the dashboard's GPU memory chart) |

A second file, `<UTC time>_resources_by_task.csv`, splits `pipeline_ram_gib`, `pipeline_cpu_cores` and `pipeline_vram_mib` by task, one row per task per sample (columns `time_utc`, `stage`, `task`, `ram_gib`, `cpu_cores`, `vram_mib`). A task is one model in one parallel step, named like `generation: ctgan`, `syntheval full: tvae`, `synthcity: ddpm` or `privacy attacks: arf`, and includes any process the model starts. `main` is the runner and the stage process, which also runs the models itself when `compute.workers` is 1. After each stage, the log names the three heaviest tasks by peak RAM, CPU and GPU memory. Use this to see which model needs the most memory. Individual metrics run one after another inside a model's process, so their use is not split out further. A generation worker also logs each fit and each HPO search with what it used (`[ctgan__rep2] fit took 42 s (peak RAM ..., CPU ... cores on average, peak GPU memory ...)`), so the dashboard lists replicates and tuned fits (`ctgan_hpo`) as rows of their own, and the search under *HPO search*.

`--monitor-interval 10` samples every 10 seconds; `--monitor-interval 0` turns both files off.

On a remote machine, add `--detach`. The run moves to the background in its own session, so closing the terminal or losing the SSH connection does not stop it. The command prints the log path and the process id and returns at once:

```bash
uv run synthdata-run --config configs/config_diabetes.yaml --experiment-id diabetes_full --detach
# Running in the background (pid 41237).
#   Log:    output/diabetes/logs/20261010T080000Z_run.log
#   Follow: tail -f output/diabetes/logs/20261010T080000Z_run.log
#   Status: output/diabetes/logs/20261010T080000Z_dashboard.html (open in a browser)
#   Stop:   kill -- -41237
```

`Stop` ends the whole run, including the stage and its worker processes. To resume after a stop, a crash or a reboot, run the same command with the same `--experiment-id`: finished models, HPO trials and evaluation checkpoints are reused, and what the earlier run already wrote is kept ([What a rerun keeps](#what-a-rerun-keeps)). Other options: `--stages generate evaluate` runs only those stages, `--no-plot` skips the figures drawn during each stage, and `--tag`, `--dataset-version` and `--strict-checks` are passed to the stages that take them. On Windows, `Follow` and `Stop` print the PowerShell and `taskkill` equivalents.

#### The live status page

While it runs, `synthdata-run` rewrites `<UTC time>_dashboard.html` next to the log every 30 seconds. Open it in a browser and it reloads itself; it needs no server or internet connection. One page shows:

- whether the run is running, finished, failed or stopped (the runner process is gone without logging an end), with elapsed time and a note when the log has been quiet for 20 minutes;
- each stage's status, duration and peak resource use;
- a timeline with one bar per model, every model the config will produce listed from the start (*waiting* until it begins) and, once an evaluation has named what it scores, every other dataset it found (one from `evaluation.external_datasets`, say), each tuned model (`_hpo`) under its untuned one and the baselines last: each step (generation, SynthEval, synthcity, TSTR, privacy attacks) is a colored segment on it, replicates folded together, with clock-time ticks, the pipeline stages above and the error of a failed model. The untuned model's generation segment is its untuned fits; the tuned model's is the HPO search (light) and the tuned fits (dark). When no trial passes the screens, the tuned model says *none passed* and has no evaluation segments, since it is not fitted or evaluated. SynthEval is one segment: plain for its main pass, shaded for the one-vs-rest or binary-target passes. The baselines' generation shows at the start of evaluation, where they are drawn. How many models ran at once, and with how many CPU threads, is one line above the timeline. A model whose step finished but lost some metrics has an amber outline and lists the failed-metric count per step;
- each HPO study's status (*running* only while its own generation worker is; *stopped* when it ended short of its trial count, with the reason under it: *no gain in N trials* for patience, *time budget*, *stage time limit* or *generation failed*; *none passed, defaults used* when no trial passed the screens), its trials against its budget, how many trials failed each sanity screen, best score so far (trials that fail a screen don't count), a plot of every trial's score and the best so far, with the objective it scores and its range written under it (hover a dot, filled or hollow, to see the trial's score and which screens it failed, with the value and the limit), median trial time, and the time left while it runs or its total time once it ended;
- RAM, CPU, GPU utilization and GPU memory over time, and use by model, grouped by step or by model;
- errors and warnings from the log, repeated ones folded together, each with its traceback; a metric that synthcity or SynthEval caught and left out of its results counts as an error, and so does a model whose worker failed; the same failure on several models folds into one entry that lists them;
- once evaluation is done, the ranking of the experiment the run worked on (the one given with `--experiment-id`, also in a run with only the evaluate stage) with each model's 95% interval drawn as a bar, whether it is statistically tied with the best, how many output checks passed and a link to `report.md`;
- the whole log (up to 20,000 lines), filterable by model and by text.

A rerun of an interrupted evaluation starts a new log and a new page. SynthEval results an earlier run finished are reused and show as a short finished segment (hover: *reused from an earlier run*); the other evaluation steps (synthcity, TSTR, privacy attacks, fairness gaps) keep no checkpoints and run again for every dataset.

When its output goes to a file rather than a terminal (always with `--detach`), `synthdata-run` turns off progress bars (`TQDM_DISABLE=1`), since each redraw would be a line of its own in the log. Set `TQDM_DISABLE=0` to keep them.

With `compute.workers: 1` every model runs in the stage's own process: generation fits still show (each fit logs its start), but the evaluation steps do not. `--dashboard-interval 60` rewrites the page every minute, and `--dashboard-interval 0` turns it off.

To watch a run on a remote machine from your own computer, serve the page there and forward the port over SSH:

```bash
ssh -L 8765:localhost:8765 augur          # on your computer
uv run synthdata-dashboard --config configs/config_diabetes.yaml --serve   # on augur
# then open http://localhost:8765/ on your computer
```

`--serve` builds the page fresh for each request from the newest run log and serves only that page, on `127.0.0.1` (this machine) unless you pass `--bind`. Don't bind to a public address on a shared machine: the page shows log lines and scores. Without `--serve`, `synthdata-dashboard --config ... [--log <file>_run.log]` writes the page once, for example for a finished run or one started with `--dashboard-interval 0`. On a cluster, the page is a file on the shared disk, so you can open it from a login node or copy it to your computer.

### Using the machine's cores

Generation and evaluation both process several models at once, each in its own process. One top-level section decides how many:

```yaml
compute:
  workers: auto            # models at once; 1 = one at a time
  max_workers: 8           # upper limit for auto
  cores_per_worker: 4      # CPU threads each model's process may use
  memory_reserve_gib: 16   # RAM kept free for everything else
  memory_per_worker_gib: 14  # RAM one model needs; leave out to estimate from the column count
  fits_per_gpu: auto       # each fit on the least busy GPU, no limit; a number caps fits per GPU
  sync_envs: true          # install what the enabled models lack before generation
```

With `workers: auto`, the count is the CPU cores divided by `cores_per_worker`, then lowered to fit free memory, `max_workers` and the number of models. A 24-core machine with 125 GB runs 6 models at once. Each model sets its own seeds, so the results are the same as running one model at a time with the same `cores_per_worker`; the integration tests check this byte for byte. Changing `cores_per_worker` can change results in the last digits on the CPU, because the order of floating-point sums depends on the thread count, so keep it fixed across runs you compare.

On a cluster, `auto` counts only what the job was given: the CPUs the job is bound to (capped by `SLURM_CPUS_PER_TASK`), and the memory left under the job's limit, not the whole node's. To size a SLURM request, work backwards from the workers you want:

```bash
#SBATCH --cpus-per-task=26        # workers x cores_per_worker (6 x 4), plus 2 for the main process
#SBATCH --mem=100G                # memory_reserve_gib + workers x memory_per_worker_gib (16 + 6 x 14)
#SBATCH --gres=gpu:2              # fits spread over every GPU the job gets; one works too, just slower
#SBATCH --time=3-00:00:00         # generation takes about as long as the slowest model's HPO timeout
uv run synthdata-run --config configs/config_diabetes.yaml --experiment-id diabetes_full
```

The memory and GPU figures above are starting points; after a first run, set `--mem` and the GPU size from the peaks in the log (`peak use during generate: ...`), with some headroom. A batch job is stopped at its `--time` limit, even in the middle of a model's hyperparameter search. To end cleanly instead, set a time limit for the generation stage a little under the job's:

```yaml
generation:
  hpo:
    stage_time_limit_hours: 48   # for --time=3-00:00:00: 72 h minus imputation and evaluation
```

The limit covers the generation stage only, so subtract what imputation and evaluation need from the job's time. Evaluation grows with the number of synthetic sets (models x 2 with HPO, for the untuned and tuned versions, x `n_replicates`, plus the baselines) and with the number of columns: on the clinical dataset (about 620 columns, 6,400 train rows) it took about 25 min per set with 3 workers, mostly SynthEval, so 42 sets need about 16 h. Imputation took about 30 min there.

Every model's search then stops starting new trials early enough to leave time for the refits of its best trials (`refit_top_k` x `refit_seeds`, each counted as long as its longest trial) and for its tuned fit and replicates. The fit margin is taken from how long the model's untuned fits took, which uses the same training-length cap. A trial is also not started when it and those refits would run past that point, and refits that would are skipped (the best of the refitted trials is taken). Give generation at least one worker per model when a limit is set (`compute.workers`, or enough CPUs and memory for `auto` to choose that many): a model waiting for a free worker starts only when another finishes, by which time the searches running before it have used the time, so it gets few or no trials. The models that run out of time keep the best trial found so far, and the log says so (`stopping the search at the stage time limit`). The limit counts from the start of the generation stage and is off by default (`null`). It only cuts trials and makes nothing faster, so leave it off when there is no hard limit. Each finished trial is logged with its score, its duration, how many trials are done, the best so far and, with a limit set, the time left for the search:

```
[hpo_ddpm] trial 12 tstr_macro_f1=0.3121 after 24 min (13 of 40 done); best 0.3254 (trial 7); search stops in 5.2 h
```

Leave out `--detach` inside a batch job: the job is already detached, and its output goes to the SLURM log as well as `<output root>/logs/`.

## 5. Stage 1: load and split the data

Stage 1 runs inside `synthdata-impute`. It loads the data, cleans it, assigns column roles and splits it.

### Loading and cleaning

- `data.source` is `uci` (download by `uci_id`), `csv` or `parquet` (read `data.path`).
- `data.drop_columns` removes columns no model should see, such as free text or encounter numbers.
- `data.drop_rows_missing_target: true` drops rows with no target value. Every later stage needs a known target.
- `data.outlier_zscore_threshold` with `data.outlier_columns` turns sentinel codes (such as a lone 999 in a 0 to 30 scale) into missing values. List only columns you know contain such codes. The mean and standard deviation that define "far" come from the search-train rows only, after the split; the same rule then masks tuning and holdout cells, which are imputed like any other gap. The log counts masked cells and does not print their values. An outlier column cannot also be a stratification column (the load stops with an error), and a column with a single value in the search-train rows is skipped with a warning.
- The variable schema (`data.variable_schema_path`) must list every remaining feature and the target exactly once. The run stops if a column is missing, duplicated or no longer in the data.

### Data readiness check

Before imputation, `synthdata-impute` checks the train split (all training rows, tuning rows included, before any imputation) for columns that tend to give weak synthetic data, break metrics or leak identity. It writes `data_readiness.csv` to `output/<name>/data_v_<version>/dataset/reports/`, with one row per finding: the check, the column, its value, the threshold, `warn` or `info`, and a suggested change. It also logs one line per check, and report.md section 7 summarizes the findings. Missingness indicators (`<column>__missing`) are left out: they are derived from columns the check already covers, and columns missing together would show up as duplicates. `data_readiness.csv` is written to be shared: it names columns but no level, and a count under `disclosure.min_cell_count` rows reads `<5` (a share that would give such a count away, like 2 observed rows out of 1000, reads as a bound such as `>0.995`). The levels behind the `rare_categories`, `unseen_category` and `small_group` findings, with their exact row counts, are in `data_readiness_levels.csv` next to it (columns `check`, `column`, `split`, `level`, `n_rows`), which stays in the data environment. Nothing is changed automatically. If a run's results are weak, start here: drop constant, duplicate or identifier-like columns with `data.drop_columns`, merge rare or numerous categories in your data, and expect deep generators to underfit when there are few rows per column. The checks and their thresholds (`data.readiness`; set one to `null` to turn its check off, or `enabled: false` for all) are listed with their sources in [verification.md](verification.md#data-readiness).

### Column roles

Privacy and fairness metrics need to know what each column means. Three lists in `data` hold this:

| Role | Meaning | Used by | Example |
| --- | --- | --- | --- |
| `quasi_identifier_columns` | Public attributes an attacker could already know and use to link a record to a person | Anonymeter linkability (linked to the rest of the record) and inference attacks (as attacker knowledge). The whole-record inference attack needs none | age, sex, region |
| `sensitive_columns` | Secrets an attacker would try to learn | Anonymeter inference attacks (as targets); synthcity data_leakage and distinct l-diversity; SynthEval att_discl | a diagnosis, income |
| `protected_columns` | Groups whose fair treatment you want to check | Fairness metrics | sex, ethnicity, age band |

A column can be both a quasi-identifier and protected, or sensitive and protected, but never both a quasi-identifier and sensitive. None of the lists may contain the target or the patient ID. If you set `sensitive_columns`, you must also set `protected_columns` (even to `[]`).

A numeric protected column, such as age or birth year, has no groups of its own: give it bin edges in `protected_bins`, for example `protected_bins: {age: [0, 18, 30, 45, 60, 200]}`. Each bin includes its upper edge (the first bin also its lower edge), so these edges give the groups 0-18, 19-30, 31-45, 46-60 and 61-200; a value outside every bin belongs to no group. The fairness gap metrics and log disparity both use these bins. A numeric protected column with more than two values and no bins stops the run when the data is loaded, with a message naming the column, so a long run does not finish without its fairness metrics. Give it bins, declare it categorical in the variable schema if its values are already groups, or remove it from `protected_columns`.

A categorical protected column needs no bins, whether or not it has an `ordinal_order`: each level holding at least 5% of the train rows is a group. To merge levels of an ordinal column, such as sparse age brackets, give `protected_bins` edges on its codes, which count the `ordinal_order` from 0: `{age_bracket: [0, 2, 4, 9]}` gives the groups 0-2, 3-4 and 5-9. The holdout fairness gaps, log disparity and the privacy per group name an ordinal column's groups by their labels: a level by its own, merged levels as `<lowest> to <highest>` (`[0-10) to [20-30)`). The scores do not depend on the names. A protected column whose groups are all too small to score is a warning in the report (see [Output checks](#output-checks)).

Only Anonymeter reads the quasi-identifiers. synthcity and SynthEval have no quasi-identifier setting: their attribute attacks assume the attacker knows every other column and have no holdout control, so treat them as a worst-case screen and `anonymeter_inference_risk` as the evidence for your declared threat model. `anonymeter_inference_full_record_risk` also assumes that attacker, but has the holdout control. The full table is in [verification.md, Column roles](verification.md#column-roles).

### The patient-level split

The data is split into three parts. The default shares are 60/20/20:

| Split | Share | Used for |
| --- | --- | --- |
| **search-train** | 60% | Fits the imputer and every HPO candidate model |
| **tuning** | 20% | Scores HPO candidates, so the search never sees the holdout |
| **holdout** (test) | 20% | Touched only by evaluation |

After the search, the final models are refitted on search-train plus tuning (80%), which the code and output files call **train**. So `train.csv` contains the tuning rows, and `test.csv` is the holdout.

Two rules keep the evaluation honest:

1. **Whole patients go to one split.** If `data.patient_id_column` is set, all visits of a patient land in the same split, so a model is never tested on a patient it was trained on. The ID column is then dropped before any model sees it. Leave it unset only when every row is a different person.
2. **The split is stratified.** `data.stratify_columns` lists columns whose joint distribution each split should match, most important first (put the target first). The default is the target alone. `data.stratify_bins` bins continuous columns, for example `[null, null, [30, 60]]` turns age into under 30, 30 to 60 and 60 or over. Groups too small to spread over the folds fall back to the first column alone.

The shares must sum to 1 and each must be a multiple of 1/k for some k up to 20, because the split takes whole folds of scikit-learn's `StratifiedGroupKFold` (0.6/0.2/0.2 uses 5 folds). `tuning_fraction` may be 0 only when HPO is off.

Output: `split_report.csv` in the data folder lists the rows, patients and class balance of each split. Check that the class shares are similar across splits.

## 6. Stage 2: imputation

Most generators cannot handle missing values, so `synthdata-impute` fills them. The target is never imputed.

### Methods

| `imputation.method` | What it is | When to use |
| --- | --- | --- |
| `miceforest` (default) | MICE with LightGBM forests and predictive mean matching (the `miceforest` library): each gap gets a real observed value from a row whose prediction is close | Most datasets |
| `missforest` | Iterative random-forest imputation (scikit-learn `IterativeImputer`), as in Stekhoven and Bühlmann | Comparison with older runs |
| `simple` | Median for continuous columns, most frequent value for categorical ones | Quick tests, CI |
| `tabimpute` | TabPFN-based imputation (the `tabimpute` library) | Not usable at present: it needs `tabpfn` 6.0.0, and the TabPFN generators need a newer version. A run with it stops with a message that says so |
| `refidiff` | Predictive plus diffusion hybrid; needs `uv sync --extra refidiff` | Experimental |

Why `miceforest` is the default: MissForest fills each gap with the forests' average prediction. Averages shrink toward the middle, so continuous columns get a narrow spike, ordinal columns lose their extremes, and a categorical column whose other columns say little about it gets its most common class in every gap. Generators then learn those artifacts. `miceforest` predicts in the same way but copies the value from one of the `mean_match_candidates` observed rows with the closest prediction, so filled values are real values and keep the observed spread and category shares. Each filled cell is less likely to be exactly right, which is the price of a realistic distribution. No imputer can recover values that are missing for a reason the other columns don't show.

`imputation.miceforest` sets the number of rounds (`iterations`, default 5), the donors per gap (`mean_match_candidates`, default 5) and LightGBM threads (`num_threads`, 0 = all cores). `imputation.missforest` sets the number of trees and rounds; the defaults are smaller than the paper's so a 20,000 by 400 table imputes in minutes.

`imputation.model_columns` decides which columns these two imputers fit a model for. It exists because tuning or holdout rows can have a gap in a column that has none in the rows the imputer is fitted on, and choosing the models by looking at those rows would let them change the training fills.

| Value | What is fitted | Cost | Choose it when |
| --- | --- | --- | --- |
| `all` (default) | A model for every feature column, with or without a gap. One imputer fills every row. | Time and memory grow with the number of columns. On the simulated clinical dataset: 1.25 times the time and 1.4 times the memory of `needed`. | Always, unless imputation does not fit in memory or time. |
| `needed` | Models only for the columns with a gap in the fit rows (what each library does on its own table). If the tuning or holdout rows need a model for another column, a second imputer is fitted on the same rows with the same settings and seed, and it fills those rows only. | Nothing extra when no second imputer is needed. When it is: up to twice the time for `miceforest`; for `missforest` the second imputer has a forest for every column. Memory stays at one imputer. | The table is wide, few columns have gaps, and `all` is too heavy. |

With either value no tuning or holdout row changes a training fill. The difference is that with `needed` the tuning or holdout rows can be filled by a sibling of the imputer that filled the training rows (same rows, settings and seed, different random draws), and the log says for how many columns that happened. The two values give different, equally valid fills, so switching needs a new experiment id. In both, a column with no recorded value in the fit rows cannot be learned and stays missing (a warning names such columns), and `miceforest` fills a categorical column with a single recorded level with that level.

The `imputation/observed_vs_imputed` figure compares each column's observed values with its filled ones. Expect filled values to differ when the missing rows really differ from the rest (for example, a diagnosis missing for patients who were never assessed).

### No leakage from held-out rows

The imputer is fitted twice:

1. On search-train only, then used to fill search-train and tuning. HPO uses these. Written to `imputation_initial/` (only when HPO is on).
2. On all of train, then used to fill train and the holdout. The final models and evaluation use these. Written to `imputation_final/`.

In both cases the rows being scored never influence how values are filled. `imputation_drift.csv` (in `output/<name>/data_v_<version>/dataset/reports/`) compares the two fills of the cells both phases imputed; a column above `drift_warn_threshold` gets a warning, which usually means the column has very few observed values.

### Rounding

`round_to_int_default: true` rounds every imputed value to a whole number unless `round_rules` gives its column a number of decimals (for example `{BILIRUBIN: 2}`). Only the cells the imputer filled are rounded; recorded values are never changed. Set it to `false` when your features are genuinely continuous: with `true`, a column whose recorded values have decimals gets whole-number fills and a warning.

### Missingness indicators

Whether a value is missing often carries information (a test that was not ordered). `imputation.missing_indicators` handles this:

- Columns missing in at least `min_missing_fraction` (default 5%) of search-train rows get an extra binary column `<column>__missing`. Generators learn these like any other column.
- After generation, synthetic values whose indicator is 1 are blanked again. The result is written to `released/<model>.csv` in the experiment folder, the copy you would share, where columns with an `ordinal_order` also have their original labels again. The CSV of the same name in `generation/` is the imputed version that evaluation scores, with position codes in those columns. With no gaps to blank and no such labels to put back, the two would be the same and only the one in `generation/` is written. `remask_synthetic: false` writes no `released/` copy.
- Columns missing in at least `indicator_only_fraction` (default 80%) of rows keep only their indicator. Their values are neither imputed nor generated; in the released copy, synthetic rows marked as recorded get values sampled from a CART model fitted on the observed train values (the synthpop method). Set it to `null` to impute and generate every column. List columns you always want generated in `keep_values_columns`.
- Columns that go missing together (a form that was not given, items skipped by design) can share one flag. `blocks` names them, either as `{name: [column, ...]}` or as `"auto"` (columns whose missing rows overlap by at least `block_min_jaccard`, default 0.9, named `block_1`, `block_2`, ...). The flag `<name>__missing` is 1 where every column of the block is missing, and the released copy blanks the whole block there. A block column still gets its own flag for its other gaps if those reach `min_missing_fraction`. Indicator-only columns cannot be in a block. The default `{}` keeps one flag per column.

#### Finding blocks: `missing_blocks.csv`

`synthdata-impute` also writes `missing_blocks.csv` next to `data_readiness.csv` (advisory; nothing changes automatically). To get it without imputing, run `uv run synthdata-missing-blocks --config configs/config_diabetes.yaml`, which prints the table and a `blocks:` snippet to paste into the config. It uses the search-train rows. One row per block and per other column with any missing value (not only those that get a flag, since a rare gap can still be skip logic):

| Column | Meaning |
| --- | --- |
| `label` | `skip_logic_candidate` (`rule_auc` at least 0.95: a rule such as "no substance use" may decide it), `form_not_given_candidate` (a block missing as a whole in at least 80% of its missing rows, no clear rule), or `item_missing` (ordinary missing answers) |
| `summary` | The row in one or two plain sentences: what the label means here and where most of the gaps are. Start reading here |
| `columns`, `n_columns` | The columns of the pattern |
| `missing_rows`, `missing_share` | Rows missing any of them, as a count and a share |
| `whole_share` | Of those, the share missing all of them |
| `whole_rows`, `n_rows` | The exact counts behind the two shares: rows missing all of the columns, and all rows checked |
| `rule_auc`, `rule` | How well a depth-2 decision tree on the other columns predicts the missingness (cross-validated ROC AUC), and the tree's groups of rows. The target and any column blank in more than 10% of the pattern's missing rows are left out, so another form missing in the same rows cannot pass for a rule |
| `rule_columns` | The columns the tree's splits use, by name only |
| `indicator_only` | The column is missing so often that only its flag is kept; such columns are never put in a block |
| `check_rule` | For blocks: the rule "the first column is blank, so the others are too", for checking synthetic data (below) |

Reading `rule`: the tree splits the rows into up to four groups, listed most-missing first and separated by ` | `. Each group reads `<condition>: <missing> of <rows> rows missing (<share>%)`, for example

```
visit_year <= 2019 and stay_days <= 30: 412 of 420 rows missing (98%) | visit_year >= 2020 and diagnosis = no: 51 of 60 rows missing (85%) | ...
```

Text columns are named by their values (`site in {north, south}`, or `site is not north` when that is shorter), 0/1 columns by their value and whole-number columns by whole bounds (`visits 3 to 5`). `(visits >= 3 or blank)` means rows with a blank `visits` fell in that group too: the tree sends blanks down whichever side fits best. `visits blank` / `visits answered` is a split on whether the column is filled in at all. The counts are of the rows the report uses, so they add up to `missing_rows` and to the number of rows. A group that is 100% (or 0%) missing names a clean rule; look for it in the codebook before treating the gaps as "not assessed".

`missing_blocks.csv` quotes real values and exact row counts in `rule` and `summary`, so it stays in the data environment. `missing_blocks_summary.csv`, written next to it, is the cut to share: the same rows without `rule` and `summary`, and with `missing_rows`, `missing_share` and `whole_share` left blank for a pattern missing in fewer than `disclosure.min_cell_count` rows. A share is also blank when it, or the rest, comes to fewer rows than that (but more than none).

The labels are guesses to check against the codebook: the data cannot show why a value is missing. Blocks labelled skip logic or form not given are candidates for treating as "not assessed" rather than imputing.

#### Redundant columns and hierarchies: `dependencies.csv`

`uv run synthdata-profile --config configs/config_diabetes.yaml` writes `missing_blocks.csv`, `dependencies.csv` and `skip_logic_comparison.csv` to the same folder (advisory; nothing changes). It needs the Desbordante environment below and stops with an error if it is missing; `--blocks-only` writes just `missing_blocks.csv`, which needs nothing extra. `synthdata-dependencies` writes only the dependencies files.

Every column pair is scored exactly, and nothing is dropped to save time: `dependencies_pairs.parquet` has every ordered pair X -> Y of columns (continuous ones included) with its error on search-train and holdout, and `dependencies_rules.parquet` every significant one-condition rule. `dependencies.csv` is the readable shortlist: rules within `--max-error` (default 1%) on search-train, plus every UCC and every numeric column. Thresholds only pick the shortlist and the suggested action. On about 450 columns and 17,000 rows it takes roughly 15 to 30 minutes on one CPU core and little memory. With `--max-lhs 2` it also scores every pair of columns against every other column (`dependencies_pairs2.parquet`, rules within `--max-error` only, since all scores would be over 100 million rows at about 700 columns); that takes hours. Rules with three or more determining columns are not searched: no exhaustive search is feasible on wide data.

[Desbordante](https://github.com/Desbordante/desbordante-core) finds the identifying sets (`ucc`). It is AGPL-licensed, so it runs in its own environment that synthdata never imports. Set it up once with `uv sync --project envs/desbordante`. Desbordante, and so this report, supports Linux (and macOS); on Windows, run it in WSL. Each row is one finding:

| `kind` | Meaning | `action` |
| --- | --- | --- |
| `fd` | Knowing `lhs` (one column, or two with `--max-lhs 2`) fixes `rhs` in all but `train_error` of the search-train rows where `lhs` is answered (g3 error: the share of rows to remove for the rule to hold exactly; `lhs_answered` is the share of such rows). `holdout_error` is the same on the holdout. Counting only answered rows keeps two mostly blank columns from "fixing" each other through shared blanks; what a blank implies is in the one-condition rules and the blocks report. Each pair is also scored on rows where both columns are answered (`value_error`, `value_score`, `both_answered` in the pairs file), so a hierarchy still shows when the parent or child is often missing at random; `rows` says which view a listed row reports (`both answered` wins when both views hold), and its `check_rule` checks the same rows. `score` corrects for chance: an `lhs` with nearly one row per value fixes anything by accident. It compares the error with the error after shuffling `rhs`, scaled by the error of always guessing `rhs`'s most common value, so 1 is a real dependency and 0 is chance. Blanks count as a value | `id_like` (`score` below 0.5: holds by chance, `lhs` is close to an identifier), `merge_hierarchy` (exact on both splits, two categorical columns where `lhs` has more values, like city and country: candidates to model as one column), `derive` (exact on both splits: could be dropped and recomputed after generation), `review` (holds up to a few rows, or only on search-train: maybe data errors) |
| `cfd` | A one-condition rule `lhs` → `rhs` (`column=value`): in the `support` rows with that `lhs` value, `rhs` takes that value in all but `train_error` of them (also on the holdout: `holdout_error`). A rule counts only if chance cannot explain it: a binomial test against `rhs`'s overall share of that value, with `p_value` at most `--alpha` (default 0.05) divided by the number of rules tested. A value seen in only a few rows cannot pass, however clean it looks. For an answered `lhs` value the chance level is `rhs`'s share where `lhs` is answered. Rules of a column pair already listed as an `fd` row, and blank → blank rules (columns missing together, tens of thousands on wide data, grouped by the blocks report), are not repeated here; `dependencies_rules.parquet` has them all | `skip_logic` (the rule blanks `rhs` on an answered `lhs`, e.g. `uses_substances=no` → `freq=<NA>`), else `review` |
| `ucc` | The `lhs` role columns (quasi-identifiers, sensitive, protected) single out every row | `privacy_review` |
| `numeric` | Every continuous column, with the cross-validated `r2` of a linear model on the other continuous columns; `lhs` names the main predictors. Linear only: a nonlinear formula (BMI) can score lower than it should | `derive` (R² at least 0.99, e.g. a total of its items), `review` (at least `--min-r2`, default 0.95), else `none` |

Skip logic is found two ways: the decision tree of `missing_blocks.csv` (`skip_logic_candidate`) and the one-condition rules of `dependencies.csv` (`skip_logic`). `skip_logic_comparison.csv` lines them up, one row per tree candidate and per rule the tree missed, with `found_by` set to `both`, `blocks only` or `cfd only`. The tree also finds gates that combine two columns or a range of a numeric column; the rules give an exact, checkable statement for single answers.

Use it to decide what to drop or merge in your data preparation.

#### Checking synthetic data against accepted rules

Rows of `dependencies.csv` (`fd`, `cfd`) and of `missing_blocks.csv` (blocks: "the first column is blank, so the others are too") carry a `check_rule`. Copy the file, delete the rows you don't accept (or add an `accept` column set to `false` for them), and point `evaluation.dependency_rules` at the copy. Evaluation then scores each synthetic dataset, as released (blanked by its missing flags), against those rules: `dependency_violations.csv` gives each rule's share of breaking rows (of the rows it applies to) per model and for the real holdout, and a last `any_rule` row with the share of all rows that break at least one rule. A row breaks a rule with a fixed right side when it lacks that value, and an "X fixes Y" rule when its Y is not the most common Y for its X, so a rule's share is its g3 error. `checks.csv` gets a `dependency_rules` row per model whose value is that `any_rule` share; it warns when it is more than 1 percentage point above the holdout's, and the detail names the rule broken most often. The model cards list the warning. This needs no Desbordante, so it runs anywhere. A column is only safe to drop if the rule is exact and you recompute it after generation.

### Caching

Each imputation run is cached in its own folder:

```
data/<name>/data_v_<version>/
  full.csv, train.csv, test.csv, split_report.csv   the split, before imputation
  imputation_initial/train_imputed.csv              phase 1: search-train and tuning rows
  imputation_final/                                 phase 2: full_, train_ and test_imputed.csv
                                                    (+ *_decoded.csv with ordinal labels)
output/<name>/data_v_<version>/dataset/reports/
  imputation_validation_report.csv                  per column: are imputed values inside the observed range or categories?
  imputation_drift.csv                              per column: how much the two phases' fills differ
```

`synthdata-impute` prints a one-line summary of the validation report (how many imputed values are plausible, and which columns are not) and saves the full table. Caches from older versions, with every imputed CSV directly in `data_v_<version>/`, are moved into these folders automatically the next time a stage loads them. The cached CSVs are reused only if the data, split and imputation settings are unchanged; changing any of them refits the imputer. Set `imputation.cache: false` to always refit. A refit that gives other values does not overwrite the earlier files: they move to `data/<name>/data_v_<version>/superseded/<UTC time>/`, with the cache key that says what they were made from, because experiments generated from them were trained and scored on exactly those rows (see [What a rerun keeps](#what-a-rerun-keeps)). The same holds for the split files when a reload gives other rows under the same `data.version`.

## 7. Stage 3: generation and hyperparameter search

`synthdata-generate` needs the imputed data from stage 2. It runs a hyperparameter search per model (if enabled), refits each model with its best settings, and writes synthetic data.

### Generators

| Name in config | Family | Notes |
| --- | --- | --- |
| `ctgan` | GAN | Conditional tabular GAN |
| `tvae` | Variational autoencoder | Often strong and fast |
| `rtvae` | Variational autoencoder | Robust TVAE variant |
| `adsgan` | GAN | Adds an identifiability penalty for privacy |
| `pategan` | GAN with differential privacy | Off by default: its output currently collapses (one value per column, or blank columns) |
| `ddpm` | Diffusion model (TabDDPM) | Off by default: on wide data it learns the columns independently. Use CDTD as the diffusion model instead, but read its leakage warning first (below) |
| `arf` | Adversarial random forests | CPU only |
| `tabpfn`, variant `standard` | Foundation model | Generates features, then assigns labels from TabPFN's predicted class probabilities |
| `tabpfn`, variant `custom` | Foundation model | Generates features and target jointly |
| `tabularargn` | Autoregressive network (MOSTLY AI's TabularARGN) | On by default; among the strongest models on the simulated clinical data. Runs in its own environment; no HPO (see below) |
| `cdtd` | Diffusion model (CDTD) | On by default; high utility, but **it can generate near-copies of training rows** (see the warning below). Runs in its own environment; no HPO |
| `mst`, `aim` | Noisy marginals with a graphical model (MST, AIM), with a differential privacy guarantee | Off by default; need the public domain in the variable schema. Run in their own environment; no HPO (see [below](#differentially-private-generators-aim-and-mst)) |

List the models to run under `generation.models`; models you leave out are off:

```yaml
generation:
  models: [ctgan, tvae, arf, tabpfn, tabularargn, cdtd]
  tabpfn:
    data_variants: [raw]      # a model's own settings stay in its section
```

Without `generation.models`, each section's own switch decides, as before version 0.59.0: `enabled` (on by default for `synthcity`, `tabpfn`, `tabularargn` and `cdtd`), `synthcity.names` and `dp.mechanisms`. A config where the list and a switch disagree stops at start-up. A synthcity plugin that is not in the table can only be run through `synthcity.names`.

For TabPFN, `variants` picks `standard` and/or `custom`, and `data_variants` picks whether it learns from the `raw` data (TabPFN handles missing values itself) or the `imputed` data. Outputs are named by the data they learned from: `tabpfn_custom_raw` (with its missing values) and `tabpfn_custom_imputed`. `model_version` picks the TabPFN weights (default `v3.5`, which did slightly better than `v3` on Hepatitis and runs faster). Each version works only after you accept its non-commercial license on ux.priorlabs.ai with the account behind your `TABPFN_TOKEN`.

TabularARGN ([MOSTLY AI 2025](https://arxiv.org/abs/2501.12012)) comes from MOSTLY AI's `mostlyai-engine` package. That package pins its own PyTorch version and an old `psutil`, which clash with this project's, so it is installed into a separate environment (`envs/tabularargn`) and the pipeline runs it as a subprocess. It learns from the imputed data, like the synthcity models, and is fitted once per replicate (output `tabularargn.csv`). It has no hyperparameter search: the library stops training early on its own validation split. `generation.tabularargn.params` passes arguments to `TabularARGN()` (for example `model: MOSTLY_AI/Large`, `max_epochs`, or `max_training_time` in minutes), and `sample_params` passes arguments to its `sample()`. For a categorical target, the class quotas are given to the model as fixed target values, so each class gets exactly its share. Its value protection is off by default (`params: {value_protection: false}`): in mostlyai-engine 2.7.3 (the release tested before 2.6.2 was pinned), turning it on can still write a `_RARE_` token, which is not a value of the column, even with `rare_category_replacement_method: sample`, and the run then stops. `env_dir` points to the environment if you keep it elsewhere.

CDTD ([Mueller, Gruber & Fok, ICLR 2025](https://arxiv.org/abs/2312.10431)) is a diffusion model built for tables with many categorical columns. Its code is the authors' `cdtd_simple`, pinned as the submodule `submodules/cdtd_simple`, and it needs Python 3.13 and a newer PyTorch than this project, so it too has its own environment (`envs/cdtd`). On Linux x86_64 its PyTorch is the CUDA 12.8 build, for drivers that support CUDA 12.8 or newer. Without a usable GPU it trains on the CPU, which takes hours on wide tables: 5.4 hours on 4 cores against 12 minutes on a GPU for 15,000 rows and 350 columns (the CPU time extrapolated from 400 steps). It learns from the imputed data and has no hyperparameter search (output `cdtd.csv`). `fit_params` sets the training length (`num_steps_train`, default 30000 steps of 4096 rows, the authors' default), `params` the network, and `sample_params` the sampling steps (`num_steps`, default 200). CDTD cannot be told which class to generate, so for class quotas one fit draws `pool_factor` (default 3) times the rows needed and fills each class from that pool; a class the model makes too rarely stays short and is listed in `diagnostics/class_sampling.csv`. With the same seed CDTD repeats exactly on the CPU but not on a GPU: a second GPU fit gives a similar dataset, not the same rows, so keep the generated files.

> **Warning: CDTD can leak its training data.** With the default training length it can learn a small table by heart. On the diabetes example (6,328 training rows) it leaked far more than any other generator: a membership attack told its training rows from unseen ones with an AUC of 0.79 (0.5 is a guess; the next generator had 0.56), the whole-record inference risk was 0.53 (next: 0.08), and the linkability risk was 0.07 (next: 0.01). Read `distance_mia_auc`, `anonymeter_inference_full_record_risk` and `anonymeter_linkability_risk` for `cdtd` before you share its data, whatever its overall rank.
>
> A shorter and smaller model leaks less. `fit_params: {num_steps_train: 8000, num_steps_warmup: 267}` with `params: {mlp_n_units: 256}` gave 0.61, 0.13 and 0.03 there (same order), still the highest of all generators. Utility fell slightly (macro AUPRC 0.448 to 0.437), but the correlation error rose from 1.52 to 1.89, so CDTD was no longer the best generator on it. This was measured on one table, and the right training length probably depends on the number of rows, so check it on your data: with 4,000 steps or fewer, most fits made too few rows of the rarest class, or none. [docs/verification.md](verification.md), row `cdtd`, has the numbers.

Generators with their own environment run as a separate process, which reads the training rows from a file. That copy is written to `scratch/` under the dataset's data folder (next to the splits, not in the system temp folder) and removed when the fit ends, so the data folder must be writable. The files that the generator's own libraries write go to the same place (see [Where temporary files go](#where-temporary-files-go)). The Desbordante step of `synthdata-profile` and `synthdata-dependencies` does the same. A run that is killed outright cannot remove it, so the next fit removes what dead runs on the same machine left there and logs a warning; a leftover from another machine is reported and left for you to remove.

### Setting models up

You do not have to install anything per model. Before they start any work, `synthdata-run` (when the generate stage is selected) and `synthdata-generate` go through the enabled models and get each one ready:

1. The source a model needs is checked out (CDTD's `submodules/cdtd_simple`).
2. Its environment is installed exactly as its lock file says, with the download progress on screen. The first time this takes several GB per environment; after that nothing is installed, no internet access is needed, and the check takes about 10 seconds per environment, most of it the PyTorch import.
3. The environment's own Python imports PyTorch, and the command prints whether it sees CUDA, for example `synthdata-run: cdtd: envs/cdtd ready, torch 2.11.0+cu128, CUDA available (1 GPU)`. A CPU-only PyTorch is reported but does not stop the run.
4. TabPFN's weights are downloaded, which needs a `TABPFN_TOKEN` the first time.

If something is missing that the command cannot fix, it stops before any model is trained and lists every problem at once, each with what to do. It never skips a model silently.

To do this ahead of a run, use `synthdata-setup`:

```bash
uv run synthdata-setup --list                         # the models, their environments, and which are tuned
uv run synthdata-setup --config path/to/config.yaml   # the models a config turns on
uv run synthdata-setup --models tabpfn cdtd           # these models
uv run synthdata-setup --all --check                  # report what is missing, install nothing
```

On a cluster whose compute nodes have no internet access, run it once on the login node; the jobs then find everything in place if they use the same repository folder and home folder. `compute.sync_envs: false` keeps a run from installing or downloading anything; the checks still run, and what is missing stops the run.

### Adding a generator

A generator is one backend file and a few declarations. Nothing in the pipeline, the setup check, the generation record, the dashboard or the figures names a model.

1. **Choose the environment.** If the library's dependencies resolve in the main environment without changing a locked version, add them to `dependencies` in `pyproject.toml`. If not, give it a uv project of its own: `envs/<name>/pyproject.toml`, its `uv.lock`, and a runner script that reads `--train`, `--spec` and writes `--out` (copy `envs/cdtd`).
2. **Add its settings** as a dataclass in `synthdata/config.py` with an `enabled` field, a field of `GenerationConfig`, an entry in `_NESTED_DATACLASSES` and `_GENERATOR_SECTIONS`, and its name in `GENERATOR_MODELS`.
3. **Write the backend**, `synthdata/generation/<name>_backend.py`, with a subclass of `Generator` (`synthdata/generation/generator.py`). The simplest one sets `section` and defines `run`, which calls `ctx.build(name, fn)`; `fn(seed, count)` returns the synthetic rows. Caching, replicates, class quotas, number formats, archiving and failure handling come with `ctx.build`. A generator with its own environment also returns it from `environment` and calls `sidecar.run_in_env` with `ctx.scratch_dir`. `cdtd_backend.py` is a complete example.
4. **List it** in `synthdata/generation/registry.py`. `tests/unit/test_generator_registry.py` then checks it like every other generator.
5. **Document it**: its row in the table above and in [verification](verification.md), and a test against the library's own behavior.

### Differentially private generators (AIM and MST)

MST ([McKenna, Miklau & Sheldon 2021](https://arxiv.org/abs/2108.04978)) and AIM ([McKenna, Mullins, Sheldon & Miklau 2022](https://arxiv.org/abs/2201.12677)) are the only generators here that come with a formal privacy guarantee, (epsilon, delta) differential privacy: whatever a patient's rows hold, the chance of any output changes by at most a factor of e^epsilon (plus delta) when that patient is taken out. They count how often values, and pairs of values, occur, add noise to the counts, and fit a model to the noisy counts. The code is the [OpenDP Library](https://docs.opendp.org)'s, in its own environment (`envs/opendp`):

```yaml
generation:
  models: [mst, aim]           # next to any others
  dp:
    epsilons: [1.0, 5.0]       # one dataset per mechanism and epsilon: mst_eps1, mst_eps5, aim_eps1, aim_eps5
    delta: 1.0e-9
    privacy_unit: patient      # or row
    max_rows_per_patient: 1
    domain: schema             # or data (no guarantee, for trying out only)
    domain_path: null          # a CSV of its own for the domain fields; null reads them from the variable schema
    n_bins: 16
```

The guarantee only holds if nothing else about the private rows reaches the output, so these models are handled differently from every other one:

- **The domain must be public** ([why](#why-the-domain-must-be-public)). The values each column can take come from the variable schema, not from the data. Add these optional fields (columns of the schema CSV) for every feature and the target: `levels` (a JSON list of a categorical column's values, such as `["F", "M"]`; an ordinal column's `ordinal_order` serves), `min` and `max` (a continuous column's range), `decimals` (digits after the point; `0` for whole numbers), and `nullable` (`false` for a column that is never missing; default `true`). Take them from a codebook or from what is plausible for the measure, never from the rows. Write levels as the values read after loading: the text `"1"` and the number `1` are different levels. The fields can also go in a CSV of their own (`generation.dp.domain_path`, with a `column` field and the five above): editing the schema file itself changes its fingerprint, so the imputation cache is rebuilt and an existing experiment needs a new id, while a separate file leaves both alone. A value outside the declared range is clipped to it, and a level that is not declared stops the run. The run also stops before any model is fitted, naming the columns, when a field is missing. `domain: data` reads all of it from the training rows instead; that voids the guarantee, and the privacy record says so.
- **A continuous column is cut into `n_bins` equal-width bins** over its declared range (each value its own level when the range holds at most that many). More bins keep more detail but spread the noise over more cells. A generated value is drawn evenly inside its bin.
- **The privacy unit is the patient.** At most `max_rows_per_patient` rows of each patient are used, picked at random. With more rows per patient the noise grows in proportion, so 1 is usually best unless most of your rows would be dropped. When patients have several rows, these models therefore learn a slightly different population from the other models: patients with many rows count for less, which can shift the class shares and other columns. Every score still compares them with the whole train split or the holdout, like every other model, and the report's fidelity section and these models' cards say how many rows per patient they used and how far the class shares move, or that this could not be worked out. `privacy_unit: row` uses every row and protects a single row; with several rows per patient that protects a patient less than epsilon says.
- **They learn from the training rows before imputation**, with "missing" as one more value of a column, since an imputer fitted on the rows is outside the guarantee. There is no hyperparameter search, no class quota (`match_class_prior` does not apply: the classes come out in the model's own noisy shares) and no numeric format learned from the training rows.
- **Two files per model.** `released/<name>.csv` is the dataset to share: original columns and labels, missing values kept, and as many rows as the model's own noisy estimate of the row count (the real count is private too). Next to it, `released/<name>_privacy.json` records epsilon, delta, the privacy unit, the budget the mechanism ran at, the library version and every setting of the run that breaks the guarantee (`end_to_end_guarantee: false` with the reasons in `caveats`: a domain read from the data, `data.outlier_zscore_threshold`, `data.remap_binary_one_two`). `notes` lists what you should know that does not break it. The CSV in the generation folder is a second sample of the same fitted model with as many rows as every other model's, completed the way the metrics need; it is what evaluation scores and it is not for release, because its row count is the real one.
- **Budgets add up.** Every dataset released from the same rows spends its epsilon: two mechanisms at epsilon 1 and 5 are 12 in total if you release all four, and each replicate (`generation.n_replicates`) is a new fit. Fit several to compare them, then release one.
- **Runs are not repeatable.** The library draws its noise from the operating system's secure random source, which takes no seed, so a rerun of the same settings gives a different dataset.

What epsilon to choose is a policy question, not a technical one; values from 1 to 10 are common in published releases, and smaller is stronger. `delta` should be far below 1 divided by the square of the number of patients, and a run warns when it is not. `mst_params` and `aim_params` pass arguments to the library's `MST` and `AIM` (the defaults are the papers' budget splits; see [verification](verification.md)). MST takes minutes on tens of columns; AIM takes several times longer, and both score every pair of columns, so the time grows with the square of the number of columns. Time a run on your own table before planning on it; nothing is capped for you.

#### Why the domain must be public

The domain is the list of values each column can take: the levels of a categorical column, the range of a numeric one. MST and AIM add noise to how often each value occurs, but not to the list itself. If the list is read from the private rows, it gives something away before any noise is added:

- a level that only one patient has is in the list only because that patient is in the data,
- the highest value of a column is often one patient's exact value.

The guarantee promises that taking one patient out hardly changes the output, and a list that changes with that patient breaks the promise, however small epsilon is. This has been shown in practice: with the domain read from the data, a membership attack on MST told almost perfectly whether an outlying record had been in the training data; with a domain given from outside, it did no better than guessing in nearly all settings ([Ganev et al. 2025](https://arxiv.org/abs/2504.08254); one dataset and one attack, aimed at a worst-case record outside the range of all others).

So the domain is written down beforehand, from a source that does not depend on who is in the data, such as a codebook. [`configs/schemas/diabetes_dp_domain.csv`](../configs/schemas/diabetes_dp_domain.csv) is a complete example, one row per column, which the diabetes config reads through `generation.dp.domain_path`; `age` and `weight` are blank there because their order in the variable schema already lists their levels. Its values are those of the whole published table. That is acceptable only because that table is public: do not build the file for private data this way. Keep the file for private data out of the repository as well, since it describes the dataset's structure.

### Rows, class balance and replicates

- `generation.n_samples` is the number of synthetic rows per model. `null` (the default) draws as many rows as the model was fitted on: the train rows for the final models, the search-train rows for HPO candidates. This is the usual convention (synthpop does the same): it keeps TSTR comparable with the real-data ceiling (the `baseline_train_copy` row), and rows beyond the real count carry no new signal from the real data but give a model that memorized records more chances to emit them. An integer fixes the count instead, for example to cap a slow generator such as TabPFN on a large dataset; `baseline_train_copy` then holds that many random train rows, so the gap between a model and that ceiling is not a sample-size effect.
- `generation.match_class_prior: true` gives every synthetic dataset the class shares of the real train data. Each class gets its share of `n_samples` rows (with 2500 rows and shares 70/20/10%, that is 1750/500/250). DDPM is given those labels and generates them directly. Every other model is sampled again until each class has its rows, at most 10 batches in all. Each later batch asks for about 1.5 times the rows the shortest class is expected to need, not a full `n_samples`. A class the model makes so rarely that the batches left could not fill a tenth of what it lacks no longer sizes the batches, and when every short class is like that, sampling stops and the log gives each class's rate. TabPFN gets only its first batch: it refits for every batch, hours each on wide data, so a short class stays short and its dataset can have fewer rows. Rows are never repeated to fill a class. A class still short after the last batch stays short, so the dataset can have fewer than `n_samples` rows. `diagnostics/class_sampling.csv` in the generation folder lists, per model and class, the rows wanted (`quota`), the rows kept (`filled`), the class share of the model's first batch (`raw_share`) and the batches drawn. A `raw_share` far from the train share means the model gets the class balance wrong on its own. Without this setting, a generator that produces too many minority-class rows can look better on macro-F1 without being more faithful.
- Every numeric (non-categorical) column of every synthetic dataset is given the format of the train column, as SDV does by default: values are clipped to the train minimum and maximum, then rounded to the fewest decimal places that hold every train value (whole numbers for counts). Without it, ARF wrote decimals into whole-number counts in about 95% of rows. A column whose train values need more than 15 significant digits is clipped but not rounded. There is no option to turn this off; categorical columns are not touched.
- `generation.n_replicates` retrains every model that many times with seeds `seed`, `seed+1`, and so on. Replicates are saved as `<model>__rep1`, `<model>__rep2`, and so on (even a single one carries `__rep1`). With 2 or more, the report gives every score a 95% confidence interval and says which models cannot be told apart from the best. HPO runs only once per model.

### Training models in parallel

All models are trained side by side, each in its own process that runs the model's whole chain: the untuned fit, its hyperparameter search, the tuned fit and every replicate. Each TabPFN variant (for example `tabpfn_standard_raw`), TabularARGN and CDTD is a process of its own too. The top-level `compute` section sets how many run at once (see [Using the machine's cores](#using-the-machines-cores)). TabPFN starts first (its fits grow with the square of the column count), then the models with the longest search budget, so the stage takes about as long as the slowest model rather than the sum of all of them. TabPFN picks its GPU itself and does not wait for a GPU slot, so on a small GPU keep an eye on its memory next to the synthcity fits. GPU memory per model varies widely: on the simulated clinical dataset, six models sharing one 48 GB GPU held between 1 and 21 GB each, so check `nvidia-smi` or the resource log ([Long runs and remote machines](#long-runs-and-remote-machines)) on a smaller GPU. If one model fails, the others still finish and are cached, and rerunning with the same experiment id redoes only the failed one. Within a model, HPO trials still run one at a time, because running them in parallel would make the search depend on timing.

#### How the GPUs are shared (auto mode)

Every fit (an HPO trial, the untuned fit, the tuned fit or a replicate) runs on whichever GPU is training the fewest fits at that moment. A model uses the GPU only while it trains and samples, and leaves it for its CPU work (scoring a trial, screens, saving). With two GPUs, the work spreads over both as it goes; nothing is assigned in advance, so a model can run its trials on either GPU.

With `compute.fits_per_gpu: auto` (the default), there is no limit on how many fits share a GPU. Measured on a 1,090-column clinical table with one GPU (`scripts/gpu_concurrency.py`), CTGAN fits got 1.33 times as much done in total at two at once and 1.72 times at six. A DDPM fit shared with five CTGAN fits ran about 9 times slower, but the GPU got as much done in total, and DDPM runs at full speed again once the others finish. Holding fits back would only leave part of the GPU idle. On the larger simulated clinical table, sharing gained nothing (six fits each ran about 6 times slower), but it did not lose anything either.

Set a number to cap the fits per GPU, for example when the GPU's memory is small: six models on one GPU held 1 to 21 GB each on the simulated data. Fits then wait for a place, and the model with the most estimated work left goes first: its remaining epochs times its seconds per epoch, from a rough table until its first fit finishes and from its own fits after that. `fits_per_gpu: 0` (or `null`) turns this off and keeps each model on one GPU, assigned in turn. To choose for a new dataset or GPU, run the script on an idle GPU:

```bash
uv run python scripts/gpu_concurrency.py --csv <train_imputed.csv> --model ctgan --epochs 20
uv run python scripts/gpu_concurrency.py --csv <train_imputed.csv> --model ddpm --epochs 100 \
    --background ctgan --background-epochs 40
```

#### GPU memory

In both modes a fit also waits until its GPU has the memory for it. The pipeline does not try to predict a model's memory from the config: it depends on the data, the network and batch sizes, and on what PyTorch keeps cached, so a formula would be either loose or wrong. It measures instead. Each fit's peak is recorded, and a fit's need is the largest peak measured for its model so far, plus 20% and 0.6 GiB. Until a model has a measured fit, it is assumed to need a quarter of the GPU (a tenth for DDPM). A fit starts only if the needs of the fits on the GPU, its own included, stay within 90% of the GPU's memory, or if the GPU is empty. A fit that has been kept out for memory for more than 10 minutes goes before newer fits, so a large model is not starved by small ones.

After each fit the process gives its cached GPU memory back, so a model scoring a trial on the CPU holds none. Before, a model's memory only grew over its search (TVAE and RTVAE held 20 GiB each between trials on the 9,000-row simulated data). Sampling draws at most 10,000 rows per call: a class top-up can ask for ten times the train size, which ran out of memory in one call. A fit or a chunk of rows that still runs out of memory is retried up to 3 times with the same seeds, after a minute's wait and with the model's estimate raised by half, so the rows do not depend on how busy the GPU was.

None of this changes what a fit computes (same seeds and settings), only when and on which GPU it runs. Every fit is listed in the experiment's `cache/generation/gpu_slots/fits.csv` (not copied by `synthdata-export`, like everything in `cache/`) (model, kind, GPU, epochs, when it started, seconds it waited and seconds it trained, and its peak GPU memory in GiB as `peak_vram_gib`), and a fit that waited more than a minute for a place is logged. The table of who holds which GPU lives in a temporary folder on local disk (under `TMPDIR`), not in the output folder, because file locks are unreliable on network drives.

### How the hyperparameter search works

For each model, [Optuna](https://optuna.org/) tries a number of settings ("trials"):

1. Fit the model on search-train with the trial's settings.
2. Generate synthetic rows, class by class, to the search-train class shares (as described above).
3. Train a fixed XGBoost classifier on the synthetic rows and test it on the real tuning rows (**TSTR**, train on synthetic, test on real). The classifier weights rows by inverse class frequency, so every class counts equally in training, here and in evaluation. Every trial logs macro AUPRC, macro AUROC, macro-F1 and Cohen's kappa, each with a bootstrap standard error (how much the score would move with a different sample of tuning rows), plus the same scores for the classifier trained on real rows (**TRTR**, the ceiling). It also logs the worst protected group's AUPRC and three fidelity scores (`fid_marginal`, `fid_association`, `fid_detection_auc`; lower is closer to the real data), which are never optimized.
4. Check the screens in `hpo.constraints`. A trial that copies training rows (`copy_margin`), drops categories (`min_category_coverage`, the worst categorical column) or classes, produces out-of-range values (`max_out_of_range`), leaves a class short (`max_class_share_gap`), drops a protected group (`min_protected_coverage`, 1.0 = every gender, age and ethnicity group with at least 1% of the rows; a numeric column is grouped by its `data.protected_bins`), shifts the protected group shares by more than the same number of real rows would (`max_protected_share_gap`), or sits closer to the training rows than to unseen rows (`max_dcr_closer_to_train`; 0.5 means no memorization) is marked infeasible and cannot be chosen as best. With `constraints.enforce: false` (for data on which the screens reject nearly every trial, as happened on wide clinical tables) every screen is still measured and stored on the trial (`screens`, `screen_details`), the log says which ones a trial failed, and the dashboard shows them in the trial's tooltip, but no trial is marked infeasible: the best score wins, and a search never falls back to the default settings for want of a passing trial. The final datasets are checked against the same screens in `checks.csv` either way (see Output checks).

**Which score is optimized** (`hpo.objective`). The default, `auto`, decides per model with a rule fixed in advance, so the choice can't be tuned to the results:

1. Before any trial, it compares each candidate's real-data ceiling with chance. A candidate whose ceiling is less than `min_headroom_z` (2) bootstrap standard errors above chance is dropped: if even real data can't beat chance on that score, no synthetic data can be ranked by it. On the simulated data, macro-F1 failed this test (ceiling 0.305, always predicting the majority class 0.303).
2. The first `n_startup_trials` (10) trials are random settings. Among the remaining candidates, it picks the score whose spread across those trials is largest compared to its noise (its reliability). Ties go to the first in `objective_candidates`.

The choice and the table behind it are logged and stored in the study. Set `objective` to one score, such as `tstr_macro_auprc`, to fix it instead. You then get a warning if that score has no headroom. The diabetes config fixes it to `tstr_macro_auprc`: with `auto` each model can optimize a different score, so the gains of different models' searches can't be compared.

**How the search proceeds.** The first trial is the library's default settings (`enqueue_defaults`), followed by the best settings from an earlier run on similar data if you point `warm_start.storage` at its `optuna_studies.db`. After the start-up trials, Optuna's multivariate TPE sampler picks settings likely to score better. A study stops early when `patience` (10) trials in a row after the start-up trials bring no gain larger than the score's bootstrap standard error (`min_delta: null`). The trial and time budgets stay as upper limits.

**When the search is skipped** (`skip_without_headroom`, on by default). Tuning costs hours per model, so it is skipped when it has nothing to gain, by a rule fixed in advance that reuses `min_headroom_z` (2): (1) before any trial, if no score the search could optimize has a real-data ceiling clearly above chance; or (2) after the first trial, if the library defaults are already within 2 standard errors of the real-data ceiling on every such score. Synthetic data made from the training rows can't teach a classifier more than those rows do, so a tuned model could only beat the defaults by noise. The untuned model is still evaluated and ranked; only `<model>_hpo`, which would repeat it, is left out. The log says `[hpo_<model>] skipping the search: ...` with the numbers, and the dashboard shows "untuned kept". The gate does not skip when the defaults fail an enforced screen. Set it to `false` to always run the search. See `docs/verification.md`, "headroom gate".

**Choosing the winner.** The best of many noisy trials looks better than it is. So the `refit_top_k` (3) best feasible trials are refitted with `refit_seeds` (2) new seeds, and the one with the best mean wins. The final model is refitted with those settings on all of train. The best settings are saved in `hpo_best_params.json`, and every trial is stored in `optuna_studies.db`, so an interrupted search resumes where it stopped when you rerun with the same experiment id. The resumed part draws new settings (its random stream is seeded from the seed and the number of trials already done), so it never repeats earlier trials, but the result is not the same as that of a search that ran through.

**Looking at a finished search.** `scripts/hpo_analysis.py` reads `optuna_studies.db`:

```bash
uv run python scripts/hpo_analysis.py summary    <path>/optuna_studies.db  # best trial, trials after it, ties
uv run python scripts/hpo_analysis.py compare    <path>/optuna_studies.db --composite tstr_macro_auprc=1,fid_marginal=0.5
uv run python scripts/hpo_analysis.py importance <path>/optuna_studies.db --metric tstr_macro_auprc
```

`compare` shows which trial each logged score, or a weighted mix of them, would have picked, so you can judge a different or composite objective without a new run. `importance` ranks how much each hyperparameter moved the score. Only narrow a model's search (`hpo.search_params: {tvae: [encoder_n_units_hidden, n_iter]}`; the rest stay at library defaults, with the training length capped at the top of `hpo.epoch_ranges`, in the search and in the final fit) when a parameter's importance is stable across the bootstrap resamples and the score's spread across trials is clearly larger than its bootstrap standard error.

### Setting HPO budgets

Each model's search stops at its trial count or its time limit, whichever comes first:

| Setting | Meaning |
| --- | --- |
| `hpo.n_trials`, `hpo.timeout_seconds` | Defaults for models not listed below |
| `hpo.n_trials_per_model` | Trials per model, e.g. `{ctgan: 40, arf: 25}`; `0` skips the search for that model |
| `hpo.timeout_seconds_per_model` | Seconds per model |
| `hpo.epoch_ranges` | Training length per model, as `[low, high, step]`, e.g. `{ctgan: [25, 150, 25]}`: epochs, or adversarial rounds for `arf`. The top is the limit for every fit of the model, tuned or not, with the search on or off: an untuned model whose library default is longer trains for the top instead. A model without an entry gets its library's own range (CTGAN and ADS-GAN 100-1000, TVAE and RTVAE 100-500, PATE-GAN 1-500, DDPM 1000-10000, ARF 1-5), whose top is a limit in the same way, except that a longer length you ask for yourself (`hpo.final_n_iter_override`, a `hpo.best_params_path` file) is used as it is. A top the steps never reach, a misspelt model or a `hpo.final_n_iter_override` above the top of a listed model stops the run |
| `hpo.patience`, `hpo.min_delta` | Stops a study after `patience` trials without a gain above `min_delta` (null: the score's bootstrap standard error) |
| `hpo.pruner: median` | Off by default. Stops a CTGAN or ADS-GAN trial early when its GAN detection score is below the median of earlier trials; on the simulated data that score was 1.000 for every trial, so it pruned on noise |

A good way to set budgets for a new dataset:

1. Time a few trials per model at your data's size on the machine you will run on:

   ```bash
   uv run python -m scripts.profile_hpo --config configs/<your_config>.yaml --impute
   ```

   This runs two real HPO trials per synthcity model in your config (fit on search-train, generate, score on tuning) with training fixed at 50 epochs (PATE-GAN 6 iterations, DDPM 100 epochs), and nothing else. Re-running the same command resumes. It writes timings only, no data rows, to `output/<name>/profile/`. Its `summary.csv` gives, per model, the time per epoch (or per tree for ARF), the peak GPU memory, and `default_fit_h_est`, the time the untuned default model will take (the library's length, capped at the top of `hpo.epoch_ranges`).
2. Time per trial: time per epoch × the middle of the model's `hpo.epoch_ranges` (for CTGAN 25-150, 87.5 epochs).
3. Choose trials: about 10 plus 10 per hyperparameter the model tunes, capped by how long you can wait.
4. Set the timeout to trials × time per trial × 1.5, so one slow model cannot eat into another's budget.
5. Check the whole run fits your time: the timeouts, plus `default_fit_h_est` for every model, plus one final fit per tuned model.

The diabetes config keeps the libraries' own training lengths with a cap of 6 hours per model; in a full run on it, only the CTGAN and DDPM searches reached the cap. On a wide table that does not work. For a search-train table of 12,600 rows by 682 columns on one GPU, the steps above gave:

```yaml
generation:
  hpo:
    min_delta: 0.01 # about 1.5 bootstrap SEs there; gains of one SE were mostly seed noise
    n_trials_per_model:
      { ctgan: 40, tvae: 40, adsgan: 40, rtvae: 40, pategan: 40, ddpm: 40, arf: 25 }
    timeout_seconds_per_model:
      { ctgan: 155000, tvae: 160000, adsgan: 95500, rtvae: 188000, pategan: 19500,
        ddpm: 103000, arf: 42000 }
    epoch_ranges:
      { ctgan: [25, 150, 25], tvae: [25, 300, 25], adsgan: [25, 150, 25],
        rtvae: [25, 300, 25], pategan: [2, 10, 2], ddpm: [100, 1000, 100] }
```

That is up to 52 hours per GAN or VAE and roughly 3.5 to 5 days in total. The timings behind it, and those of a smaller but wider table, are in [verification.md, HPO budgets](verification.md#hpo-budgets). For a quick look at a new dataset, turn HPO off or use a handful of trials.

### Outputs

In the experiment folder `output/<name>/data_v_<version>/exp_v_<id>/`:

- `generation/<model>.csv`: synthetic data, imputed (what evaluation scores).
- `released/<model>.csv`: synthetic data with missing values and the original labels of ordinal columns put back (what you would share).
- `released/<model>_privacy.json` (AIM and MST only): the privacy guarantee of that file and what it assumes. The model's card states it under "Caveats", or says that it does not hold or cannot be confirmed.
- `generation/hpo_best_params.json`, `generation/optuna_studies.db`: search results. The other files named below are in `generation/` too.
- `generation_failures.json`: the models whose generation failed in this run, with the error. It is only there when something failed.
- `generation_record.json`: what the folder's contents were made from (see below), and the SHA-256 of every synthetic CSV. It holds fingerprints and settings only, no column names or data values.

A rerun of the same experiment skips models whose CSV already exists. A cached CSV with no rows, no target column or that cannot be read is refitted, with a warning, and so is one whose bytes no longer match the SHA-256 recorded when it was written, or that the record does not list at all (a set whose earlier refit failed, or a file copied into the folder: its name alone does not show what it was made from). Each CSV is written whole or not at all, so an interrupted run cannot leave a shortened one. Set `generation.force_retrain: true` to retrain them all. A `released/` copy written by a version before 0.61.0 holds position codes in place of the labels of ordinal columns: a rerun of `synthdata-generate` on that experiment puts the labels in, without a new fit, and moves the earlier file to `superseded/`. A set that is fitted again is not overwritten: the earlier CSV and its `released/` copy move to the experiment's `superseded/<UTC time>/`, next to a copy of `generation_record.json` as it was (it holds the SHA-256 of the archived CSV). Evaluation skips an empty CSV with an error naming it rather than letting every metric fail on it.

### What a rerun checks

Cached datasets, HPO trials and best settings are found again by file name, so the stage first checks that they were made from what you are running now. `generation_record.json` stores fingerprints of the train, tuning and holdout splits and of the imputed data, a digest of the column roles, the run-wide settings (`seed`, `generation.n_samples`, `generation.match_class_prior`, `imputation.missing_indicators.remask_synthetic`) and, per model, the settings its fits and its search depend on. If any of these differs on a rerun, `synthdata-generate` stops with `StaleOutputsError` before fitting anything, and lists each difference as recorded value -> current value. Nothing in the folder is changed. Start a new experiment (leave out `--experiment-id`, or pass a new one), or put the data and settings back.

What you may change between runs of one experiment:

- the search budgets: `hpo.n_trials`, `hpo.timeout_seconds`, their per-model versions and `hpo.stage_time_limit_hours`, and turning `hpo.enabled` on or off;
- the model list and `generation.n_replicates`;
- `generation.force_retrain`, `generation.continue_on_model_failure`, the `compute` section, the paths of the sidecar environments and everything under `evaluation` and `plots` except `evaluation.xgboost_params` (it scores the HPO trials).

Every other `generation.hpo` key (objective, screens, search space, training lengths, refits, patience, warm start) is part of a model's search fingerprint. A model's own settings (for example `generation.cdtd.fit_params` or `generation.tabpfn.model_version`) only stop a rerun that still includes that model.

Evaluation and `synthdata-plot` read the recorded sets that belong to the latest generation run's models and replicates, not every CSV in the folder (to score a dataset made elsewhere, see [Datasets made outside the pipeline](#datasets-made-outside-the-pipeline)). Their shareable copies do not stay in `released/`: the generate stage moves them (and their figures) to `superseded/`, so `released/` holds the current sets only. If you configure such a set again later, it is read from cache and its shareable copy is written again. So after you lower `n_replicates`, remove a model or turn its search off, the older sets stay on disk but are left out, with a warning naming them, and so is a set whose forced refit failed. Sets a rerun loaded from cache, or had not reached when it was interrupted, are still read. Evaluation also stops with `StaleOutputsError` when the split or the imputed data it loads differ from what the synthetic data was generated from (scoring a model on a holdout drawn afterwards could test it on rows it was trained on), or when a CSV changed after generation wrote it.

Four limits to know. An experiment started with an older version has no record: its outputs are reused as they are, with a warning, and the record written then is marked `unverified` (the CSVs that were in the folder at that moment are still read from cache without an entry; a file added later, or one whose refit failed, is not). The fingerprint of an imputed table is only compared once it exists, so imputing later (for example the search-phase imputation that turning `hpo.enabled` on adds) does not stop a rerun. A newer synthdata version resuming an experiment is logged as a warning and listed in the record, not refused, so a bug-fix release does not strand a long run. And a `hpo.best_params_path` you set yourself is trusted as given: only the default file in the experiment folder is covered by the record (a shared `hpo.storage` is covered, because each study stores its search fingerprint).

### When a model fails

If one model's search, fit or sampling fails (for example out of GPU memory), the others carry on. The failure is logged as an error and listed in `generation_failures.json` (the list of an earlier run of the experiment moves to `superseded/`), and evaluation then runs on every model that finished; `report.md` names the failed models under **Read with care**. A failed search only drops the tuned model (`<model>_hpo`); the untuned one is kept. A search that ends without a single completed trial (every trial crashed or was pruned, or the stage time limit left it no time) counts as failed too: it is listed as `<model>_hpo` with the reason, no best settings are saved for it, and a rerun takes the search up again. This differs from a search whose trials completed but all failed a screen, which is a result (*none passed*) and is kept. The generate stage itself fails only if no synthetic dataset is left. A long unattended run therefore no longer stops at the first failure. To fill in the gaps, rerun the same experiment (`--experiment-id <id> --stages generate evaluate`): finished models are read from their CSVs and only the failed ones are generated again. Set `generation.continue_on_model_failure: false` to stop the run at the first failed model instead.

## 8. Stage 4: evaluation

`synthdata-evaluate` scores every synthetic dataset of the latest experiment (or `--experiment-id`) against the **holdout**, which no generator, imputer or HPO trial has seen.

### Baselines

Two fixed reference datasets are scored next to the generators, so every run has the same anchors. They are never recommended.

| Baseline | What it is | What it tells you |
| --- | --- | --- |
| `baseline_train_copy` | The real training rows, released as is | The best fidelity and utility possible and the worst privacy possible |
| `baseline_marginals` | Each column sampled independently from its real distribution | The fidelity and utility of data with no relationships between columns |

A useful generator beats `baseline_marginals` on fidelity and utility and stays well above `baseline_train_copy` on privacy.

### Datasets made outside the pipeline

Evaluation scores the sets the generate stage recorded for this experiment. To score a dataset you made yourself next to them (several models' sets merged into one, or the output of another tool), name its file in the config instead of copying it into the experiment's folder:

```yaml
evaluation:
  external_datasets:
    ensemble: output/diabetes/handmade/ensemble.csv        # one file
    other_tool: [runs/a.csv, runs/b.csv]              # several files = seed replicates of one model
```

Then run `synthdata-evaluate` (or `synthdata-run --stages evaluate`) on the experiment whose models you want it compared with. Each file must be a CSV with the columns of the training data, and with position codes counted from 0, not labels, in a column that has an `ordinal_order` (as in the experiment's `generation/` CSVs, not the `released/` ones). A name is made of letters, digits, `_`, `-` and `.`, and cannot repeat a model of the experiment, start with `baseline_` or end in `_hpo`. A missing, empty or unreadable file, one that lacks a training column, or one with missing values (evaluation scores complete rows, so supply the data before missing values are put back, not a `released/` copy) stops the evaluation with a message naming it. Columns the training data does not have (a saved row index, say) are ignored with a warning. These datasets are scored whatever `evaluation.models` lists: that key filters the experiment's own sets only.

Three things to know:

- **The pipeline cannot check where such a file comes from.** It must be made from this experiment's train split. A dataset made from other rows, or from rows that are in the holdout here, gets scores that mean nothing, and nothing can warn you. The report says at the top which datasets were made outside the experiment, their model cards say so instead of describing a generator, and each file's path and SHA-256 are written to the `evaluation` entry of `manifest.json`.
- **A CSV copied into an experiment's generation folder is not scored.** With a `generation_record.json` in the folder, any CSV the record does not list is skipped with a warning (see [What a rerun checks](#what-a-rerun-checks)). A folder that holds only CSVs and no record is still read whole, with a warning and with every dataset labelled "no generation record", but `external_datasets` is the supported way.
- Plots that compare synthetic with real columns (`synthdata-plot`) cover the experiment's own sets only.

### Dataset size

Every dataset is scored on the same number of rows: the reference size, `generation.n_samples` (the train size by default), which is what each generator draws and what the baselines are built with. Many metrics move with the number of synthetic rows alone, whatever the quality of the data: a classifier trained on more synthetic rows scores higher, record-matching privacy scores rise with every extra row, and tests on more rows find more significant differences (the screen behind this is in [verification.md](verification.md), "Synthetic sample size"). A dataset with twice the rows would be ranked on its size as much as on its quality.

So when a dataset has more rows than the reference (only possible for one made outside the pipeline: the generate stage never writes more), evaluation draws a random subsample of the reference size before any metric runs, within each target class so the class shares stay as supplied (a plain random draw when the target is continuous or a class has a single row; the note in `dataset_sizes.csv` says which), with a fixed seed so a rerun draws the same rows. Know what this means:

- **Every score, privacy included, describes that subsample, not the full file.** Releasing all the rows exposes more than what was scored. If you intend to release the dataset, release a file of the reference size, or evaluate what you will release with `evaluation.equalize_size: false` and read its size-dependent scores with that in mind.
- A dataset made outside the pipeline with **fewer** rows than the reference cannot be brought to size (that would need its generator), and its size-dependent metrics are not comparable with the others'. It is scored as supplied but **left out of the ranking**: it has no rank, interval or model card, is never recommended, and does not change any other model's score. The report shows it in its own table, "Scored but not ranked", at the end of the ranking section, and `unranked_datasets.csv` holds every metric value with its anchored scores (same baselines and primary metrics as the ranking, not comparable with it). A model with several replicate files is left out whole when one of them is short. In the report its values appear in that table only, not in the per-model tables of the later sections; the per-metric files (`tstr_holdout.csv` and the like) still hold every scored dataset. If no dataset at all can be ranked (no baselines and every dataset off size), evaluation stops before the metrics with a message. To have such a dataset ranked, supply it with at least the reference number of rows.
- A dataset the generate stage wrote can be a little short as well: with `generation.match_class_prior`, a generator that cannot fill a class's share leaves it short instead of repeating rows (see the sampling diagnostics). That is the model's own output on this data, so it **stays ranked** and is flagged by `rows_match_reference`; read its size-dependent metrics with the shortfall in mind when it is more than a few rows.
- `evaluation.equalize_size: false` scores every dataset as supplied. A larger one is then not scored on the reference number of rows either, so it is left out of the ranking in the same way. Use it to see what the full file scores, not to rank it.

`dataset_sizes.csv` lists every scored dataset with its origin (`generated`, `external`, `unrecorded` or `baseline`), the rows supplied, the rows scored and the reference. A dataset off the reference size gets a `rows_match_reference` warning in `checks.csv` and a line under "Read with care" in the report; one scored on a subsample has both row counts on its model card. Model cards are written for ranked models only. A card left by an earlier evaluation for a model that is no longer ranked is not deleted, since it is evidence of that evaluation: it is moved to the experiment's archive, `superseded/<UTC time>/evaluation/model_cards/`, with a `README.txt` saying why, so it is no longer read as a result of the current run. The archive is tiered `real-detail` and is not exported (see [What is safe to share](#what-is-safe-to-share)): a file of an earlier evaluation can predate the suppression of small counts. An `unranked_datasets.csv` from an earlier evaluation is archived the same way when every dataset is now ranked, and so is any optional table (`privacy_attacks.csv`, `tstr_holdout.csv` and the like) that this evaluation has nothing to write for. Evaluate an experiment with the `generation.n_samples` it was generated with: with another value evaluation stops, since that key sets the number of rows every dataset is scored on. Setting `generation.n_samples` below the train size is handled for the pipeline's own scores: the real-trained models that synthetic-trained ones are compared with (train copy, fairness gaps, HPO ceiling, ranking agreement) are fitted on that many real rows. SynthEval's and synthcity's utility metrics that train on real rows still use the whole train split, and `checks.csv` warns (`library_real_reference_rows`; with `--strict-checks` such a config therefore stops, as any warning does). Setting `generation.n_samples` above the train size makes the train-copy baseline (which cannot have more rows than the train split) smaller than the generators' sets; that is flagged the same way. So is a run with `imputation.enabled: false` on data with missing values: the baselines are built from the complete train rows while each generator draws as many rows as the whole train split.

### Output checks

Every evaluation also checks that its output looks the way it must, and writes the result to `checks.csv` (one row per check and model, `pass` or `warn`, with the value and the limit). The report counts them at the top and lists every warning under "Read with care". A baseline check that cannot run, because a configured baseline has no score of that type (it failed every evaluator, for example), is a warning that says so, not a missing row.

| Check | Warns when |
| --- | --- |
| `columns_match` | The synthetic data lacks a training column or has an extra one. |
| `exact_copies_of_train_rows` | More synthetic rows repeat a training row than real holdout rows do, by more than 2 points. Copied rows are real patients. |
| `unseen_categories` | Over 1% of categorical cells hold a value that never occurs in train. |
| `out_of_train_range` | Over 1% of continuous cells lie outside the training minimum and maximum. |
| `class_shares_match_train` | A class's share differs from train by more than 2 points (only with `generation.match_class_prior`). The differentially private models are compared with the class shares of the rows they learn from, at most `generation.dp.max_rows_per_patient` per patient, not of the whole train split; the `detail` column says so. If those shares cannot be worked out, each of these datasets gets a warning that the check could not run, without a value. |
| `screen_missing_classes`, `screen_category_coverage`, `screen_protected_coverage`, `screen_protected_share_gap`, `screen_dcr_closer_to_train` | The final dataset fails the HPO screen of that name (`generation.hpo.constraints`), measured with train as the fitted data and the holdout as the unseen rows. Reported whether or not the search enforced the screens. |
| `rows_match_reference` | A dataset was supplied with another number of rows than the reference (`generation.n_samples`): it was scored on a subsample, or its size-dependent metrics are not comparable (see [Dataset size](#dataset-size)). Also when the train-copy baseline is smaller than the reference. |
| `fairness_gaps_cover_protected_columns` | The holdout fairness gaps have no score for some protected column, so the fairness score says nothing about it. A column needs one group with at least 5% of the train rows and 30 holdout rows, and 30 holdout rows outside that group. The row appears only as a warning. |
| `subgroup_privacy_covers_protected_columns` | The same for the privacy gap between groups: a column needs two groups with at least 5% of the train rows and 10 patients in train and in test. |
| `train_copy_has_the_lowest_privacy` | Some model scores lower on privacy than the copy of the real rows. |
| `train_copy_beats_marginals_on_fidelity`, `..._on_utility`, `..._on_tstr` | The copy of the real rows does not beat independently sampled columns on fidelity, utility or holdout TSTR. |
| `ranking_agreement_copy_at_ceiling`, `ranking_agreement_marginals_below_ceiling` | Predictive models trained on the copy of the real rows rank less like the real ranking than any resample of the real rows does, or models trained on independently sampled columns rank as well as one ([Does model ranking carry over?](#utility-does-model-ranking-carry-over)). |
| `feature_importance_copy_at_ceiling`, `feature_importance_marginals_below_ceiling` | The same for the features the models rely on, against halves of the real rows. |
| `library_real_reference_rows` | The datasets have fewer rows than the train split, which some library metrics still train on in full (see [Dataset size](#dataset-size)). The row appears only as a warning. |
| `screens_ran`, `data_checks_ran` | The HPO screens, or the checks of one dataset, stopped with an error, so their rows are missing. The row appears only as a warning; the message is in the log. |

The limits match the HPO screens, so a model the search picked with the screens enforced should pass the first five and the `screen_` rows unless its final training drifted, and every generated dataset passes `rows_match_reference`. The checks on the train copy and the marginals test the metrics rather than the generators: the two baselines have known places, and a baseline in the wrong place means a metric is broken (or, for TSTR, that the target carries no signal in this data). Investigate before trusting the ranking.

Checks never stop the run. Add `--strict-checks` to `synthdata-evaluate` to exit with an error when any check warns (useful in scripts), or set `evaluation.run_checks: false` to skip them.

### Metric families

Metrics come from three sources, each switched on in `evaluation.synthcity`, `evaluation.syntheval` and `evaluation.custom`. Each takes `categories` (any of `fidelity`, `utility`, `privacy`, `fairness`; an unknown name stops the run, and `utility` without `fidelity` logs a warning, because before 0.50.0 `utility` also selected the fidelity metrics) or an exact list of `metrics`; `null` runs everything. Metric names are listed in [`synthdata/evaluation/catalog.py`](../synthdata/evaluation/catalog.py).

| Source | Examples |
| --- | --- |
| [synthcity](https://github.com/vanderschaarlab/synthcity) | Distribution distances (Wasserstein, KL, PRDC), detection AUC (can a classifier tell real from synthetic?), identifiability (synthcity's DOMIAS only when named in `metrics`; it fails on wide data, so the custom `domias` evaluator runs instead, see [verification.md](verification.md#synthcity-metrics)) |
| [SynthEval](https://github.com/schneiderkamplab/syntheval) | Correlation and distribution differences, classifier accuracy and AUROC difference, nearest-neighbour adversarial accuracy, epsilon risk, statistical parity and other subgroup gaps |
| Custom (this project) | Holdout TSTR, the holdout correlation difference (`holdout_correlation`), Anonymeter attacks, holdout distance checks, holdout fairness gaps (`fairness_gaps`), log disparity, equalized odds and equal opportunity |

Both libraries run from our pinned forks, which fix the bugs listed in [verification.md](verification.md). What every metric measures and which values are good is explained in [metrics-guide.md](metrics-guide.md).

### Fidelity and utility

Fidelity metrics compare the synthetic data with the real data directly (column distributions, relationships between columns, the joint distribution); utility metrics fit a model or run an analysis on the synthetic data and compare the result with real data. Each has its own score in the ranking. The split follows one rule, applied to every metric of the three sources (`synthdata/evaluation/catalog.py`; [verification.md](verification.md), row "Evaluation dimensions"): a direct comparison of distributions is fidelity, a fitted model is utility, closeness to training records is privacy. SynthEval labels all its non-privacy results as utility, so the pipeline files each of them itself and stops when SynthEval returns a result it has no type for. The values of the metrics are the same as before 0.50.0; only their type, and so the scores built from them, changed.

### Utility: holdout TSTR

The same XGBoost classifier used in HPO, with the same class-balanced row weights, is trained on each synthetic dataset and tested on the holdout. `tstr_holdout.csv` reports macro-F1, balanced accuracy, macro AUPRC, Cohen's kappa (agreement beyond chance: 0 = chance, 1 = perfect; quadratic-weighted for an ordinal target, so a near miss costs less than a far one) and per-class F1. The `baseline_train_copy` rows are the ceiling: the same classifier trained on real train rows and tested on the holdout (train on real, test on real). The `tsts_*` columns fit and score the classifier inside each synthetic dataset (80/20 split, **TSTS**). They are reported, not ranked: TSTS far above TSTR means the synthetic data holds a signal that real rows do not share; TSTS near chance means the generator lost the target.

The **transfer gap** puts that comparison into numbers, in Cohen's kappa and in macro AUPRC (`<term>_kappa`, `<term>_macro_auprc`):

| Column | What it is | Reads |
| --- | --- | --- |
| `tstr_gap_*` | \|TRTR − TSTR\|, where TRTR is the classifier trained on as many real train rows as the datasets have (`trtr_*`) | What the dataset fails to teach, or over-teaches |
| `tsts_gap_*` | \|TSTS − the same 80% fit scored on the holdout\| (`part_tstr_*`) | How far a score validated inside the dataset is from that model's score on real rows |
| `transfer_gap_*` | The sum of the two | 0 = modelling on the dataset behaves like modelling on real data; lower is better |

The absolute values count both directions; `trtr_minus_tstr_*` and `tsts_minus_part_tstr_*` in `tstr_holdout.csv` show which one (positive: the dataset teaches less than real rows; validating on the dataset is optimistic). Two things to keep in mind when reading small values. A gap is never exactly 0 for a finite holdout: even real rows scored as a dataset show a `tsts_gap` of a few hundredths, so compare a model with the `baseline_train_copy` row, not with 0. The train copy itself has a `tstr_gap` of exactly 0 (it is the reference's training data), which no generator can reach: a perfect one differs from the reference by a few hundredths through sampling alone, so an anchored score a few points below 1 means "no worse than real data". And the gap uses one 80/20 split of each dataset. A dataset with a single class, or too few rows to split, has no `tsts_gap` and no total. The gap is reported in every run and is not part of the default ranking; to rank on it, put `transfer_gap_kappa` or `transfer_gap_macro_auprc` in `evaluation.primary_metrics` in place of `tstr_macro_auprc` (see [Ranking](#ranking)). Details and its known limits: [verification.md](verification.md), row "Transfer gap".

The classifier's settings are fixed so that a TSTR score measures the data, not the classifier: 80 trees, depth 4, learning rate 0.08, no row or column subsampling. To use your own, for example the parameters you tuned for a baseline model on the real data, set `evaluation.xgboost_params` to `XGBClassifier` arguments; keys you leave out keep the defaults:

```yaml
evaluation:
  xgboost_params:
    { n_estimators: 300, max_depth: 5, learning_rate: 0.01, subsample: 0.8,
      colsample_bytree: 0.6, min_child_weight: 1, gamma: 0.1 }
```

The same parameters are used by the HPO objective and its real-data ceiling, so the search tunes generators against the classifier that evaluation scores them with; change them only with a new experiment id. The pipeline still sets the seeds, the multi-class objective and the class-balanced row weights (`random_state`, `seed`, `objective` and `num_class` are refused). With `subsample` or `colsample_bytree` below 1 each seed gives a different fit, so `evaluation.tstr_seeds` (3) averages over them; `generation.hpo.tstr_seeds` is 1 by default and can be raised at the cost of a longer trial. Parameters tuned on one dataset fit that dataset: on another, keep the defaults or tune again. SynthEval's and synthcity's own utility metrics, the `fid_detection_auc` score and the privacy attacks keep their own classifiers. The parameters used are recorded in `manifest.json` (`xgboost_params`).

To tune them on your data, run imputation and then `python -m scripts.tune_tstr_xgboost --config <config>` (options `--trials 60`, `--folds 5`, `--device cuda`). It searches the parameters with Optuna on the train rows outside the tuning split, scoring macro AUPRC over patient-grouped, stratified folds; the tuning split and the holdout are never read, so the HPO objective and the final scores stay out of sample. It also scores the defaults and your current `xgboost_params` on the same folds, with the best trial's gain over each and its standard error: a gain within about two standard errors is noise, so keep the simpler setting. It writes `trials.csv` and `summary.json` to `output/<name>/xgboost_tuning/data_v_<version>/` and prints the line to paste under `evaluation:`. The best of many trials is optimistic on the folds it was picked on; the train copy's holdout TSTR in the next run is the honest check.

Every classifier a metric trains to predict the target uses the same balanced class weights: SynthEval's `cls_acc`, `auroc_diff` and fairness metrics, and synthcity's performance metrics, on the real and the synthetic side alike. Privacy attacks keep their own classifiers unweighted, since they model an attacker.

For a target with 3 or more classes, metrics that need two classes (AUROC difference, subgroup gaps) run once per class against the rest and are averaged with equal weight (`evaluation.class_averaging: ovr_macro`, per-class values in `ovr_per_class.csv`). Alternatively, set `class_averaging: binary` and define which classes count as positive in `evaluation.binary_target` (`config_diabetes.yaml` has an example, switched off).

### Utility: does model ranking carry over?

Holdout TSTR asks how good one fixed classifier becomes when trained on synthetic data. A user of the synthetic data usually asks something else: *if model A beats model B on the synthetic data, does it also win on real data?* The ranking agreement step (`evaluation.ranking_agreement`, on by default) answers that.

A fixed **panel** of 16 classifiers is used as a ruler: logistic regression at three regularisation strengths, naive Bayes, two decision trees, two random forests, extra trees, histogram gradient boosting, XGBoost at depth 2, 4 and 8, LightGBM and two neural networks. None is tuned, all get class-balanced row weights, and all are scored by macro AUPRC. The panel is ranked three ways:

| Ranking | Fitted on | Scored on |
| --- | --- | --- |
| Real (the reference) | real training rows | holdout |
| TSTR | the synthetic dataset | holdout |
| Synthetic only | 80% of the synthetic dataset | its other 20% |

The synthetic-only ranking is the one a user of the released data can compute, so it is the one that could mislead them. Each ranking is compared with a real ranking **fitted on as many rows** (all real training rows for TSTR, 80% of them, split by patient, for synthetic only), because the number of training rows changes a ranking by itself: flexible models gain more from more rows. If `generation.n_samples` is below the train size, the real reference is a patient-level subsample of that size; a dataset with another number of rows is marked `size_matched = False`.

`ranking_agreement.csv` has one row per dataset and comparison:

| Column | Meaning |
| --- | --- |
| `kendall_tau`, `spearman_rho` | Rank correlations with the real ranking: 1 = same order, 0 = unrelated, -1 = reversed |
| `ranking_agreement` | Share of model pairs in the same order (Jordon et al. 2018): 1 = all, about 0.5 = unrelated |
| `selection_regret` | Real macro AUPRC lost by choosing the model that looks best on this ranking; 0 = it picks the real winner |
| `mean_gap_to_real` | Mean holdout macro AUPRC of models fitted on the dataset minus fitted on real rows |
| `optimism` | (synthetic only) mean score on the dataset's own held-back rows minus the same fits' holdout score; positive = the dataset flatters models |
| `*_low`, `*_high` | 95% bootstrap interval (`evaluation.ranking_bootstrap` draws over the holdout patients and the dataset's held-back rows) |
| `n_models`, `fit_rows`, `reference_fit_rows`, `size_matched` | Panel models scored on both sides, and the training sizes compared |

**The ceiling.** Even a second real sample would not reproduce the real ranking exactly, least of all between models that perform alike. So the panel is also fitted on real rows `ceiling_resamples` (default 20) more times in two ways: on bootstrap resamples of the training patients (rows named `real_resample_<i>`, the ceiling of the TSTR ranking) and on other 80/20 splits of the training rows (`real_resplit_<i>`, the ceiling of the synthetic-only ranking). `ranking_agreement_ceiling.csv` gives the median, lowest and highest agreement of those with the real ranking. A synthetic dataset inside that range ranks models about as well as real data would. Two baseline checks in `checks.csv` use it: the train copy must reach the range and the independent marginals must stay below it.

`ranking_agreement_models.csv` holds every panel model's scores per dataset, and an `error` column (the kind of error; the message is in the log) for a model that could not be fitted on a dataset. Such a model is left out of every dataset's comparison, so that all datasets are ranked on the same models, and `n_models` drops for all. A dataset that lacks a real column is left out of the step with a warning in the log; the output checks name the columns. The step is reported, not ranked: it does not change any generator's score.

**TabPFN in the panel.** `tabpfn: true` adds TabPFN's classifier as a seventeenth model. Beyond about 1,000 rows it needs a GPU. Every evaluation worker loads it on the GPU at once: at about 10,000 rows and 360 features each held 13 to 15 GB, so six workers need a 96 GB card; on a smaller one lower `compute.max_workers`. TabPFN takes no row weights, so it uses its own `balance_probabilities` option instead; it is the one panel model for which that differs. It is off by default so that the panel is the same on every machine.

**Cost.** Two panel fits for the real rows and for each dataset, and two for each of the `ceiling_resamples`. `enabled: false` skips the step; `ceiling_resamples: 0` skips the ceiling and its two checks.

#### Do the same features matter?

The second part of the step (`feature_importance: true`, the default) asks a related question: *would a user of the synthetic data come to the same conclusion about which features drive the prediction?*

**What is measured.** Each panel model is fitted on a dataset. Then, for every feature, that feature's values are shuffled among the holdout rows, so the feature no longer carries information, and the model's macro AUPRC on the holdout is measured again. The drop is the feature's **permutation importance** for that model (the mean over `importance_repeats` shuffles, default 5). A nominal feature is shuffled as a whole. This gives one list of features, ordered by importance, per panel model and dataset. The **consensus** list averages the importances over the panel, after scaling each model's importances to sum to 1.

**How two lists are compared.** Only the top of a list means something: on a wide table most features have an importance of about zero and their order is noise. So the comparison uses measures that count the top:

| Column | Meaning |
| --- | --- |
| `rank_biased_overlap` | 1 = the two lists are in the same order; falls toward the chance level when they are unrelated. The first ten places carry 86% of the weight |
| `top10_overlap`, `top20_overlap` | Share of the 10 (20) most important features the two lists have in common; empty when the table has no more features than that |

**What a dataset is compared with.** Two samples of real patients do not give the same list either. The real training rows are therefore split `importance_splits` times (default 5) into two halves that share no patient, and the panel's importances are measured on each half. Each synthetic dataset gives a random piece as large as one half, and its lists are compared with those of every real half. The agreement between the two real halves of a split is the **ceiling**: what a fresh sample of real patients reaches at that size. Because every fit uses half the rows, the values are lower than they would be at full size; read them against the ceiling, not as absolute numbers.

`feature_importance_agreement.csv` has one row per dataset and `scope`:

| `scope` | Meaning |
| --- | --- |
| `consensus` | The dataset's consensus list against each real half's consensus list. The readout to look at first |
| `single_model_mean` | Each panel model's list against the same model's list on a real half, averaged over the models. Lower, but steadier |
| a panel model's name | That model alone |

Its other columns: `rank_biased_overlap_sd`, `rank_biased_overlap_min` and `rank_biased_overlap_max` (standard deviation, lowest and highest value over the real halves), `n_comparisons` (real halves compared with), `between_models` (mean rank-biased overlap between two different panel models fitted on the same rows: how much the choice of model alone moves the list), `fit_rows`, and `size_matched` (false for a dataset with fewer rows than a real half). Rows named `real_half_split_<k>` are the ceiling splits themselves.

`feature_importance_ceiling.csv` gives the mean, lowest and highest agreement over the splits for the two summary scopes, next to `chance`: the mean for two unrelated lists of as many features. A dataset near the ceiling points its users to the same features as real data would. The floor to read a low value against is the **independent-marginals baseline**, not `chance`: models fitted on data without any relation to the target are still measured on real rows, where a feature they happen to use can carry a real effect, so that baseline sits above `chance`. Two checks in `checks.csv` use the ceiling: the train copy must reach its lowest value and the independent marginals must stay below it. When the marginals reach the ceiling, the measure cannot tell a dataset without any feature-target relation from real data (a weak signal or few rows); the check warns and the report says "No resolution on this data" above the table.

A dataset that lacks a real column, or whose piece holds fewer than two target classes, is left out with a warning in the log; the other datasets are not affected.

`feature_importance.csv` holds every feature's importance and its standard error over the shuffles, per panel model and dataset (`real_half_<k>_a` and `_b` are the real halves; model `consensus` is the consensus list). `plots/evaluation/top_features.png`, embedded in the report, is the quick way to read it: a heatmap of the 15 features that matter most on the real data (first column, the mean over the real halves), and of any other feature that a generator's data puts in its first five, with each feature's place in each dataset's consensus list (the first 10 places, and none for a feature without any importance). Datasets kept out of the ranking are not in it. In the file itself, the `consensus` rows are shares (they average importances scaled to sum to 1), while a panel model's rows are drops in macro AUPRC. It shows how each real column relates to the target, so the file and the figure have the sensitivity tier `real-detail`; the two agreement tables name no feature and are `aggregate`.

**How much it can tell.** On test data the measure separated a dataset with about a third of its relationships destroyed from a sound one, and did not detect a tenth (`docs/verification.md`, row "Feature-importance agreement"). It is a diagnostic to read next to the ranking, and it does not change any generator's score. Permutation importance also has a known blind spot: when two features carry the same information, shuffling one costs the model little, so both look less important than they are together.

**Cost.** This is the longest part of the step on a wide table: for every dataset and for each of the `2 x importance_splits` real halves, one panel fit and `features x importance_repeats` predictions of the holdout per panel model (about 20 to 30 core-minutes per dataset at 350 features and 5,000 to 10,000 rows, and about an hour at 680 features; on the simulated clinical dataset the whole part took 48 minutes with 6 workers). `feature_importance: false` skips it and leaves the ranking agreement as it is. The optional TabPFN panel model takes no part in it.

### Privacy: evidence, not a verdict

Privacy is reported as evidence next to the baselines. There is no pass/fail gate, because no fixed threshold can certify that a dataset is private. The checks are:

- **Anonymeter** (Giomi et al., 2023): three kinds of attack, each scored as how much more often it succeeds against the training rows than against the holdout, which the generator never saw (the control set).
  - *Singling out*: can the attacker find a rule that matches exactly one real person?
  - *Linkability*: can the attacker use the synthetic data to link a person's quasi-identifiers to the rest of their record (every other column), when the two are held separately?
  - *Inference*: can the attacker guess a person's sensitive columns? It runs for two attackers. One knows the quasi-identifiers (`anonymeter_inference_risk`, a diagnostic). The other knows every column except the one being guessed (`anonymeter_inference_full_record_risk`, ranked), which is a worst case. The first depends on how detailed the quasi-identifiers are: when many people share the same values, the attacker cannot tell whose row they found, and even a copy of the training data scores near 0. The second finds a copied row whatever the quasi-identifiers are, so it always has a scale to rank on. It attacks every available row; `n_attacks` limits the other attacks.
  - `reliable` in `privacy_attacks.csv` is false when an attack does no better than guessing with the value of a random synthetic row. For a sensitive column where one value is very common, that guess is often right, so expect false there.
- **Holdout distance checks**: are synthetic rows closer to training rows than to unseen real rows? (`dcr_*`, `nndr_*`, `distance_mia_auc`).
- **DOMIAS** (van Breugel et al., 2023): a second membership attack. Is the synthetic data denser around a training patient than real data from the same population is? (`domias_mia_auc`). Half of the test split serves as that population sample, the other half as the unseen patients. Settings are under `evaluation.privacy_attacks.domias`.

With `evaluation.privacy_attacks.unit: row` (the default), every row counts as an individual, since each synthetic row is released as a record of its own. With `unit: patient`, each patient counts once, even if they had many visits. Settings for the attacks are under `evaluation.privacy_attacks.anonymeter`.

Singling-out risk reads low even for `baseline_train_copy`. Anonymeter compares the attack on the training rows with the same attack on the test split, and the two must be the same size, so the targets are a random subsample of train as large as the test split (a quarter of train with the default split). A copy of train holds every training row, so most of the records it singles out are not targets and don't count. Read singling out as a lower bound; linkability, whole-record inference and the holdout distance checks are what catch a copy. Details: [verification.md](verification.md).

### Fairness

- **Holdout fairness gaps** (custom `fairness_gaps`, ranked): does a model trained on the synthetic data treat protected groups the way a model trained on the real data does? The holdout TSTR classifier (the same fixed, class-balanced XGBoost) is fitted once on each synthetic dataset and once on the real train split, and both predict the holdout. For each target class against the rest, and each protected group against everyone else, [fairlearn](https://fairlearn.org) gives each side's selection rate, true-positive rate and false-positive rate. A gap is the group's rate minus the rest's, so it has a sign. Each score is the average distance between the synthetic-trained gap and the real-trained gap:
  - `demographic_parity_gap_error`: selection rate (who gets predicted into a class).
  - `equal_opportunity_gap_error`: true-positive rate (who is correctly found).
  - `equalized_odds_gap_error`: the larger of the true- and false-positive differences.

  0 means the synthetic data keeps the real data's disparities, no more and no less. Erasing a real disparity, or turning it around, scores high. Groups or rests with fewer than 30 holdout rows are skipped.

  **Models with no class signal.** `fairness_signal` is 0 when the synthetic-trained classifier's holdout balanced accuracy has a bootstrap 95% interval that reaches chance (1 / number of classes): it learned almost nothing about the target. Such a classifier predicts much the same for every group, so its errors come out about as large as the real gaps, the score of a dataset that erased the disparities. That is a fair score, so these models are ranked like any other; `fairness_signal` is reported, not ranked, to show which ones they are. `fairness_gaps.csv` gives each model's balanced accuracy, its interval and the three scores; `fairness_gaps_by_group.csv` gives every synthetic and real gap per class and group.
- **Subgroup gaps** (SynthEval, custom; reported, not ranked): the same three gaps, but computed by SynthEval with a classifier fitted and scored inside the synthetic data. When that data has no class signal, the classifier predicts one class for everyone and every gap is exactly 0, which looked perfectly fair: on the simulated clinical dataset, ARF, TabularARGN, DDPM and the marginals baseline all scored 0 this way. They compare two groups at a time, so a protected column with more groups is compared one group against the rest (each group with at least 5% of the train rows), and the gaps are averaged, as the one-vs-rest passes do for target classes. A numeric protected column, such as birth year, is compared bin by bin, using the bins in `data.protected_bins` (see [section 5](#5-stage-1-load-and-split-the-data)). The holdout fairness gaps use the same groups.
- **Log disparity** (Bhanot et al., 2021): how far each protected subgroup's outcome share drifts from the real data. Continuous protected columns use the bins in `data.protected_bins` (`evaluation.log_disparity.protected_bins` overrides them for this metric only); `target_map` and `protected_map` give readable labels; an ordinal column without a `protected_map` shows the labels of its `ordinal_order`.
- **Privacy per group** (custom, needs the `holdout_distance` check): the distance membership attack (`distance_mia_auc`) run separately inside each protected group, using the same groups as the subgroup gaps. `subgroup_distance_mia_auc_gap` is the largest difference between two groups of one protected column (0 = every group is equally exposed) and `subgroup_distance_mia_auc_max` is the most exposed group's AUC (0.5 = no leak). Both are reported, not ranked. `privacy_subgroups.csv` lists each group with its patient counts, AUC and standard error, leaving out groups with fewer than `disclosure.min_cell_count` patients in train or in test; `privacy_subgroups_detail.csv` lists every group and stays in the data environment. Groups with fewer than 10 train or test patients get no AUC, and a gap smaller than about two standard errors is likely noise.

### Ranking

The pipeline computes dozens of metrics, many of them measuring nearly the same thing. If they all fed the ranking, the number of metrics of a kind would act as a hidden weight. So the ranking reads a short **primary set**, chosen before seeing results (`evaluation.primary_metrics`), and every other metric is reported as a diagnostic:

| Type | Primary metric | What it asks |
| --- | --- | --- |
| Utility | `tstr_macro_auprc` | Does a classifier trained on the synthetic data rank real holdout patients by outcome? Threshold-free, one score per class averaged. |
| Fidelity | `corr_mat_diff_holdout` | Are the pairwise associations between columns kept (Pearson, correlation ratio, Cramér's V)? The distance between the association matrix of the synthetic data and that of the holdout. |
| Privacy | `distance_mia_auc` | Can an attacker tell training patients from unseen ones by how close they are to a synthetic row? |
| Privacy | `anonymeter_linkability_risk`, `anonymeter_inference_full_record_risk` | Can the synthetic data link two halves of a training record, or reveal a sensitive value to someone who knows the rest of it, more often than for unseen rows? |
| Fairness | `demographic_parity_gap_error` | Does a model trained on the synthetic data treat protected groups as one trained on real data does? |

The correlation metric is compared with the holdout, not with the train split as SynthEval's `corr_mat_diff` is (still reported). Against train, a copy of train scores a perfect 0 while a perfect generator, which can only produce a fresh sample of the population, scores the sampling noise of two matrices; a generator that repeats the training rows then looks better than a perfect one. Against the holdout the copy is a fresh sample too, so it is a fair top of the scale. The holdout is smaller than train, so even the copy scores well above 0; read the anchored score, not the raw value. A config written for an earlier version that lists `corr_mat_diff` still runs and ranks on it as before.

There is no marginal-fidelity metric in the set: both baselines reproduce every column's distribution, so such a metric cannot be placed on the baseline scale below (it stays a diagnostic, for example `ks_tvd_stat`). The team can change the list after reviewing the metrics on the clinical data; use a new experiment id when you do. `[]` brings back the earlier composite of every metric. Two utility metrics are computed in every run and can be named in place of `tstr_macro_auprc`: `tstr_kappa`, and the transfer gap (`transfer_gap_kappa` or `transfer_gap_macro_auprc`, see [Utility: holdout TSTR](#utility-holdout-tstr)), which also asks whether a score validated inside the synthetic data matches the score on real rows.

1. **Anchored to the baselines.** Each primary metric is placed on the scale the two baselines span. For fidelity, utility and fairness, 0 is `baseline_marginals` (each column kept, every relationship lost) and 1 is `baseline_train_copy` (real rows). For privacy it is the other way round: 0 is the train copy and 1 the marginals. A utility score of 0.6 reads "recovers 60% of what separates the real data from the marginals", and it does not change when you add or remove models. Scores can go below 0 (worse than a baseline) or above 1 (better than the train copy). Privacy values past the no-leak point earn nothing extra (an attack AUC below 0.5 counts as 0.5). A metric whose baselines are not in the expected order, or whose baselines differ by no more than noise (the bootstrap's one-sided 95% bound of their gap reaches 0), has no scale in that run; it is left out with a warning in the log and the report, and the scores are computed without it. On small data this can remove a whole type (often fairness): read its diagnostics instead.
2. The anchored metrics of a type are averaged into the fidelity, utility, privacy and fairness scores. A metric that failed for one model scores, for that model, the lowest value any dataset of the run obtained on it, and never more than 0 (the worse baseline): anchored scores can be negative, so a plain 0 would put a failed fit ahead of one that completed below the baseline. This is the one case where a model's score depends on the other datasets of the run.
3. The overall score is the weighted geometric mean of the four, each clipped to [0.01, 1], with weights from `evaluation.rank_weights`. A near-zero score on one dimension cannot be made up by the others.
4. **Pareto front.** The report lists the models no other model beats on fidelity, utility and privacy together: a model is on the front unless another is at least as good on all three and better on one. The overall score picks one point on that front with your weights; read the front first when the weights are in question. Fairness is not a front dimension: its primary metric often has no scale on small data (the baselines are not separated), and every further dimension puts more models on the front, so it would stop narrowing the choice. Fairness still counts in the overall score. When a run has no fidelity or no utility score, the front uses the dimensions it has.

The earlier composite (every ranked metric min-max scaled across the run's models) is kept for one release as the `legacy` columns of `combined_evaluation.csv` and `legacy_overall_mean` in `ranking_summary.csv`, so the team can compare the two after the clinical run. `primary_metrics.csv` lists every primary metric per replicate with its raw value, the two anchors, the anchored score and `noise_model`, the noise that metric carries in the bootstrap below (`holdout resample`, `attack sampling`, `seed replicates only`, `none`, or `bootstrap off` with `ranking_bootstrap: 0`).

In the TSTR scores, macro AUPRC and Cohen's kappa feed the composite; macro-F1 and balanced accuracy are reported only. Under class-balanced weights those two depend on where the classifier's decision threshold falls, so they can move without the model ranking patients any better (see [verification.md](verification.md#custom-metrics-and-scoring)).

A few reported metrics are left out of the ranking because they cannot tell a copy of the training data from a fresh draw (synthcity's k-anonymization, the subgroup privacy gap, k-map, distinct l-diversity, delta-presence, alpha-precision coverage, data_leakage linear and mlp, DomiasMIA accuracy, and the augmentation scores), cannot tell generators apart on wide data (synthcity's XGBoost and MLP detection: on the simulated clinical dataset XGBoost detection was 1.000 for every generator, and MLP detection scored the independent-marginals baseline like a copy; GMM detection ignores its labels), reward a dataset with no class signal (SynthEval's statistical parity, equalized odds and equal opportunity; the holdout fairness gaps are ranked instead), or only qualify another score (the feat_rank_distance p-value). They still appear in `combined_evaluation.csv`; [verification.md](verification.md) says why.

**Noise.** Each score is the mean over seed replicates. Its 95% interval comes from a bootstrap (`evaluation.ranking_bootstrap` draws): each draw resamples the holdout patients, the same patients for every model, and each model's seed replicates, then recomputes every score, including the baseline anchors. The holdout TSTR AUPRC, the distance membership attack and the demographic parity gap error are recomputed on the resampled patients, and so is the correlation metric `corr_mat_diff_holdout`: the holdout's association matrix is recomputed on each resample (the log counts these draws; on a wide table this is the slowest part of the bootstrap, a few minutes for 1000 draws). Its draws are not the metric recomputed on the resample, which is biased upward and too variable for a distance between two estimated matrices; they are built from the resampled matrix's noise terms around the reported value, with the training data's matrix as the population reference (the spread of the score matched independent holdouts of simulated data within about 7%, see [verification.md](verification.md#syntheval-metrics)). The Anonymeter risks are redrawn from their attack counts: each attack is a number of trials with a number of successes, and each draw takes new success counts at the observed rates (the noise Anonymeter's own interval describes), and the draws are centred on the reported risk. A primary metric without a noise model of its own (SynthEval's train-referenced `corr_mat_diff`, if you list it) varies with the seeds only; the report says so under the primary-metric table, and with one seed it warns that this metric's scale was accepted on the order of the two baselines alone. So the interval covers both "another seed would give a different dataset" and "another holdout would give a different score". "Behind best" is the best candidate's overall score minus a model's, from the same draws, so the shared holdout noise cancels (a paired comparison); a model is "tied with best" when the one-sided 95% bound of that difference reaches 0. With one seed the intervals still cover the holdout. `ranking_bootstrap: 0` falls back to t-intervals over seeds and a Welch t-test. [verification.md](verification.md#custom-metrics-and-scoring) explains the choice. When no HPO trial of a model passes the screens, the tuned model would get the untuned settings and the same seeds and only repeat the untuned one, so it is neither fitted nor evaluated: the ranking lists it under *Not ranked*, and the dashboard marks it *none passed*. Check the `hpo` log lines for why every trial failed. (If `hpo.final_n_iter_override` changes its training length, it is a different model and is fitted and ranked as usual.)

### Running on large data

Evaluation scores several synthetic datasets at once, each in its own process, using the same `compute` section as generation (see [Using the machine's cores](#using-the-machines-cores)). This covers the SynthEval, synthcity, holdout TSTR and privacy-attack metrics; log-disparity is quick and runs in the main process. A model whose process fails or is killed is reported and the others still finish. SynthEval keeps a checkpoint per model, so a rerun with the same experiment id scores only the models that are missing.

## 9. Stage 5: plots and the report

`synthdata-plot` redraws all figures for the sections in `plots.sections` (`data`, `imputation`, `generation`, `hpo`, `evaluation`) and then rewrites `report.md` with every figure embedded. It never reruns earlier stages, so it is safe to run any time. A figure, the report or a model card that comes out byte for byte the same is left untouched; one that comes out different replaces the earlier file only after that file has moved to `superseded/<UTC time>/` ([What a rerun keeps](#what-a-rerun-keeps)). The rewritten report reads the ranking (intervals, ties, Pareto front) from `ranking_summary.csv` as the evaluation saved it, so its numbers are the ones the evaluation reported. Formats and resolution are set with `plots.formats` and `plots.dpi`.

## 10. Reading report.md

`report.md` sits at the top of the experiment folder and is the one page to read after a run. Every table and figure it mentions is linked. A figure taller than 3000 pixels, such as a per-column grid of a wide dataset, is linked instead of shown so the page stays readable.

The page opens with a table of the questions each section answers. Each section shows its main result first. Explanations, secondary tables, most figures and the file index are in collapsed blocks: click a ▸ line to open one (GitHub and the VS Code Markdown preview support this). Nothing is left out of the file, so searching its text still finds everything. Its eight sections:

1. **At a glance.** The recommended model and its overall score, a table of it and the models tied with it next to the two baselines, the [output checks](#output-checks) count, and a "Read with care" list of warnings (for example, a single seed, a failed output check, a metric that failed for a model and is scored as its worst value, or a reliable Anonymeter attack whose 95% interval is above 0). Output checks get one line each, with values and limits folded below. Dataset, experiment, seed and models are under "Run details". Datasets made outside the experiment, without a generation record, or with another number of rows are named in view at the top.
2. **Ranking.** One row per model with overall, fidelity, utility, privacy and fairness scores, their intervals, the gap to the best model, "tied with best" and the Pareto front, then the anchored primary metrics, the earlier composite for comparison, and the trade-off plots. There is one per pair of dimensions (`fidelity_vs_utility.png`, `fidelity_vs_privacy.png`, `utility_vs_privacy.png` and the three with fairness): a point per model at its mean over seeds, darker for a higher overall score, a diamond for a tuned model with a dotted line to its untuned version, a grey square for a baseline, and the name in bold when the model is on the three-way front. When most models crowd one part of a plot, a second panel enlarges it. `rank_tradeoff_3d.html` is an interactive 3D view with a button for every combination of three dimensions (four, fairness included); hover shows all scores of a point, a second row of buttons picks which models are named, and a click on a legend entry hides that kind of point. A model without one of a plot's scores is left out of that plot and named on it.
3. **Fidelity.** How far each model's columns are from the real ones (a table with each model's median and mean difference and its three worst columns; total variation distance for categorical columns, Kolmogorov-Smirnov statistic for continuous ones), a figure per model (its first seed; the other seeds are linked) of its 12 columns that differ most, a link to its every-column figure and to `column_differences.csv` (every column and model). These compare the real values that were recorded with the synthetic values as released (blanked where the synthetic missing indicator says missing), so imputed values are on neither side; each panel title gives the difference and both sides' share of blanks. In these figures a column with more than 20 levels gets a panel as wide as the page, below the others, so that every bar has its name, and a whole-number column over a short range has one bar per value. Synthetic values further from the real range than its own width are counted under the panel, with the furthest one, instead of drawn. `plots/generation/<model>_filled` shows the filled data the metrics score. Then come the relationships between columns (the correlation difference against the holdout next to the baselines), the valid-value checks, and a plot of every fidelity metric.
4. **Utility.** The main holdout TSTR scores (the `baseline_train_copy` rows are the real-data ceiling; per-class scores, TSTS and the transfer gap are folded below), model-ranking agreement when it is on, the features predictive models rely on (`top_features.png`), and a plot of every ranked utility metric.
5. **Privacy evidence.** What each Anonymeter attack assumes and does, the attack and distance results next to the baselines, how to read each column, and a plot of every privacy metric.
6. **Fairness.** Subgroup gap metrics, log disparity (with links to sunburst pages that show which subgroups are over- or under-represented), privacy by protected group (the gap and worst-group columns, each group's membership AUC and its patient counts), and a plot of every fairness metric.
7. **Data and preparation.** The split table, missingness, imputation checks and the HPO results.
8. **File index.** Every output file with its [sensitivity tier](#what-is-safe-to-share) and a one-line description.

With seed replicates, every table shows one row per model with the mean and its 95% interval (`seeds` counts the replicates). The `metrics_fidelity`, `metrics_utility`, `metrics_privacy` and `metrics_fairness` plots, embedded in the report, show every ranked metric in its own panel, most important first (the order is `METRIC_PRIORITY` in `synthdata/plotting/evaluation_plots.py`), with the models in the same order in every figure: the large mark is the mean over seeds (a diamond for a tuned model), the small dots are the single seeds, the title says whether higher, lower or closer to 0 is better, and a green dashed line marks the ideal value where one exists. Metrics reported without a rank, such as the per-group fairness gaps, are in `metrics_<type>_unranked`, linked from the report. `metric_directions.csv` lists the direction and ideal of every metric; [metrics-guide.md](metrics-guide.md) explains what each one measures.

Next to it, `model_cards/<model>.md` holds one model card per candidate model, linked at the top of the report and from the dashboard. A card puts on one page what the model is (generator, tuned or not and the tuned settings, seeds, data version, code and package versions), what the synthetic data is for and not for, its rank, its primary metrics next to the two baselines, its TSTR/TSTS, Anonymeter and fairness-gap results next to the baselines, the output checks it warned on and the metrics it is missing, and caveats. It is the page to hand someone who asks "can we use this model's data?". Every value comes from the run's own files; the layout is in [model-card-template.md](model-card-template.md). Set `evaluation.model_cards: false` to skip the cards.

How to interpret it:

- **Start with the baselines.** A generator with fidelity or utility close to `baseline_marginals` has not learned the relationships between columns. A generator with privacy close to `baseline_train_copy` is close to releasing the real rows.
- **Look at real numbers, not only ranks.** The anchored scores are relative to the baselines; the earlier composite is relative to this run. Check the TSTR table: a generator's macro AUPRC near the real-data ceiling means a model trained on it predicts real outcomes nearly as well as one trained on real data.
- **Treat small gaps with suspicion.** With one seed there are no intervals. Use `n_replicates: 3` or more before choosing between close models.
- **Privacy results are not a guarantee.** A low risk means these attacks, with these settings, did not find a leak. Any flagged attack deserves a closer look, and any real release needs a privacy review.
- **Check the HPO plots.** Each page names the objective its model was tuned on; grey points are trials that failed a sanity screen and cannot be chosen. With `objective: auto` that differs between models, so do not compare the values of two models' pages. If the best trial is at the edge of an epoch range, or the score is still rising at the last trial, the budget may be too small.

## 11. Experiments, caching and reproducibility

Outputs are organized by dataset version, then experiment. Everything one experiment produces is in one folder, so it can be copied, shared within the team, backed up or removed with one path:

```
data/<name>/data_v_<version>/            splits, split_report.csv, imputation_initial/, imputation_final/ (real rows)
  scratch/                               temporary files of a run (can hold real rows; empty when none is going)
output/<name>/                           output_dir in the config
  logs/                                  run logs and dashboards, one set per synthdata-run
  data_v_<version>/
    latest.json                          the experiment commands use when none is named
    dataset/                             about the data, shared by every experiment
      reports/                           readiness, missing blocks, dependencies, imputation validation and drift
      plots/                             data and imputation figures
      superseded/<UTC time>/             earlier versions of these (see "What a rerun keeps")
    exp_v_<id>/
      report.md                          the page to open
      released/                          the synthetic datasets to share
      manifest.json                      what each stage ran and produced
      sensitivity_index.csv              every file of the experiment with its sensitivity tier
      config/                            config_snapshot.json (and one per changed config)
      generation/                        synthetic CSVs as scored, generation_record.json, search files, diagnostics/
      evaluation/                        tables, model_cards/, plot artifacts
      plots/                             generation/, hpo/, evaluation/
      cache/generation/, cache/evaluation/   scratch and checkpoints: can be deleted, costs recomputing
      superseded/<UTC time>/             what a rerun of any stage replaced
```

The config names one folder, `output_dir` (for example `output/diabetes`). The keys `generation.output_dir`, `evaluation.output_dir` and `plots.output_dir` of configs written before 0.46.0 are still read: without `output_dir`, the output root is the folder above `generation.output_dir`, which is where those configs put everything.

- **`data.version`**: change it whenever the source data changes, so old and new results never mix.
- **`experiment.id`**: with a fixed id, rerunning resumes and extends that experiment (finished models and HPO trials are reused), provided the data and the settings they depend on are unchanged; otherwise generation stops (see [What a rerun checks](#what-a-rerun-checks)). With `id: null`, `synthdata-generate` makes a new id from the time and `experiment.tag`. Evaluation and plotting use the latest experiment unless you pass `--experiment-id`.
- Every command accepts `--dataset-version` to override `data.version`; `synthdata-generate` also accepts `--tag` and `--experiment-id`.
- `manifest.json` records what each stage ran and produced, and `config/config_snapshot.json` holds the full configuration. Keep both with any result you report. Each stage's entry also has its `config_sha256` and a `provenance` block: the full git commit, whether the working tree had uncommitted changes (and a hash of them), each submodule's commit, hashes of `uv.lock` and `envs/*/uv.lock`, every installed package version, the Python version and platform, the torch build with its CUDA and cuDNN versions, the GPUs and driver (`nvidia-smi`), and the environment variables that affect reproducibility. If a later stage runs with a different configuration, its copy is saved as `config_snapshot_<hash>.json`.
- A run with the same config, seed and machine reproduces the same data and metrics; the integration tests check this. Two kinds of model are exceptions: the differentially private generators, whose noise takes no seed, and CDTD on a GPU ([docs/verification.md](verification.md), row `cdtd`). GPU training can still differ slightly between machines or library versions.

Use a fresh experiment id for new work, and do not edit a config between stages of the same experiment. Generation and evaluation refuse the edits that would mix results ([What a rerun checks](#what-a-rerun-checks)); edits to evaluation settings are not checked, so a second evaluation with other metric settings replaces the first as the experiment's current result. The first is not lost (next section).

### Where temporary files go

Many libraries write temporary files or caches without saying so, and some of those hold real rows. By default they would land in the system temp folder (`/tmp`), in shared memory (`/dev/shm`) or in your home folder, outside the data folder's access rules. Every command therefore sends them to `data/<name>/data_v_<version>/scratch/` before it reads the first row, in a folder only your user can open, and removes that folder when it ends. This needs no setting, and it overrides `TMPDIR`. The data folder must be writable and have room for these files; if it is not writable, the command stops.

A run that is killed (out of memory, a cluster time limit, `kill`) cannot clean up. What it leaves stays inside `scratch/`, and the next command that works on the same data removes it and logs a warning. If you will not run anything on that data again, delete `scratch/` yourself once no run is using it.

What is still written elsewhere holds no data: compiled code and font lists in `~/.cache`, downloaded model weights, named semaphores in `/dev/shm`, and, only when the data folder is on a network drive, the table that shares out the GPUs (model names, process numbers and memory sizes), because network drives do not lock files reliably.

**Runs made before v0.56.0 did leave real rows outside.** Look for them on every machine and account that ran the pipeline on sensitive data, and delete them once no run is going:

```bash
ls -d ~/.cache/huggingface/datasets/parquet/default-*          # TabularARGN: a copy of the train rows per fit, kept after every run
# Only after a killed run:
ls -d /tmp/mostlyai_* /tmp/synthdata-* /tmp/synthdata_* /tmp/joblib_memmapping_folder_* /dev/shm/joblib_memmapping_folder_*
```

The first folder can also hold tables that you loaded with Hugging Face `datasets` for other work. If `HF_HOME`, `HF_DATASETS_CACHE` or `TMPDIR` was set, look there instead. On a cluster, `/tmp` and `/dev/shm` are on the node that ran the job.

### What a rerun keeps

Outputs are evidence of what was run and reported, so no stage deletes or overwrites a file an earlier run wrote. What a run replaces, or no longer produces, is moved to a `superseded/<UTC time>/` folder, keeping its relative path, and the `README.txt` there lists every file with the reason. There is one archive per experiment (`exp_v_<id>/superseded/`), one for the data-level reports and figures (`dataset/superseded/`) and one for the data (`data/<name>/data_v_<version>/superseded/`). One command makes at most one folder in each, named by the time the command started, so what a rerun replaced in an experiment is together: the earlier report next to the tables and figures it links, under the paths they had.

| When | What moves to `superseded/<UTC time>/` | Where |
| --- | --- | --- |
| `synthdata-evaluate` runs again on an experiment | The whole earlier evaluation: `report.md`, every table, `model_cards/`, the plot artifacts, and the evaluation figures. SynthEval's checkpoints and its own figures are copied, since the new evaluation reuses the valid ones. | `exp_v_<id>/superseded/<UTC time>/`: `report.md`, `evaluation/`, `plots/evaluation/`, `cache/evaluation/` |
| A synthetic dataset is fitted again (`force_retrain`, or a cached CSV that is unreadable, changed or unrecorded) | The earlier CSV and its `released/` copy, with copies of `generation_record.json` and `diagnostics/class_sampling.csv` as they were | `exp_v_<id>/superseded/<UTC time>/`: `generation/`, `released/` |
| A model, a replicate or a search is taken out of the config | The `released/` copies and figures of the sets the run no longer asks for (their scored CSVs stay as cache) | `exp_v_<id>/superseded/<UTC time>/`: `released/`, `plots/generation/` |
| A generate run starts | The earlier run's `generation_failures.json`; a copy of `generation_record.json` or `hpo_best_params.json` when the run changes a value in it | `exp_v_<id>/superseded/<UTC time>/generation/` |
| The data is imputed again and comes out different, or a reload gives another split | The earlier imputed CSVs with their cache key, the earlier split files with their manifest | `data/<name>/data_v_<version>/` |
| A figure, report, model card or data report (readiness, missing blocks, dependencies, validation, drift) is written again and differs | The earlier file | the archive of its experiment, or `dataset/superseded/<UTC time>/` |

So the folders you normally read (`report.md`, `released/`, `evaluation/`, the figures) hold the latest run's outputs only, and everything earlier is one folder away with a note. The report's file index lists the `superseded/` folder of its experiment, marked as not this run's results, and each stage's entry in `manifest.json` names the folders it created. The pipeline never reads from `superseded/`.

After `synthdata-generate` replaced or dropped a set, `report.md` is still the report of the earlier evaluation until you run `synthdata-evaluate` again: it describes the earlier sets, and its links to figures that were archived do not open (the generate stage logs a warning). `sensitivity_index.csv` is a listing of the files that exist now and is written again by every stage without an archived copy; `synthdata-export --list` rebuilds it at any time.

A rerun that changes nothing archives nothing. Moving takes no time, but the earlier files stay on disk: an evaluation archive is about the size of the evaluation folder, a refitted dataset keeps one more CSV, re-imputed data keeps the earlier CSVs. Delete a `superseded/` folder by hand once you no longer need that evidence; nothing depends on it. Not archived are files that only grow (`manifest.json`, the Optuna database, logs), files named by their run's start time, and the `cache/` folder. An archived `report.md` was written in the experiment folder, and its archive keeps the paths files had there: a link to something that run's stage replaced (its tables, model cards and evaluation figures) opens from the archive. A link to a file that was not replaced then (a generation figure, the data reports) is the same path seen from the experiment folder, where the file still is unless a later run archived it in turn.

### Experiments from before 0.46.0

Until 0.46.0 an experiment was spread over one tree per stage (`synthetic_data/`, `evaluation/`, `plots/` and `experiments/`, each with `data_v_<version>/exp_v_<id>/` below it, and the data reports in `imputation/`). Such an experiment keeps working where it is: every command finds it by its id, resumes it, evaluates it and archives into its trees as before. New experiments get one folder. Nothing is moved on its own.

To bring earlier outputs into the new layout, with the config they were run with:

```bash
uv run synthdata-migrate-layout --config configs/config_diabetes.yaml --dry-run          # list the moves
uv run synthdata-migrate-layout --config configs/config_diabetes.yaml --experiment-id <id>
uv run synthdata-migrate-layout --config configs/config_diabetes.yaml --all              # every experiment of this data version
```

The command moves files; it deletes and overwrites nothing. It plans every move before the first one, so a move that cannot be done (a target that already exists, an experiment of another dataset) stops it with every file where it was. It refuses to run while a `synthdata-run` holds the output root; a stage command started by hand (`synthdata-generate`, `-evaluate`, `-plot`) takes no lock, so do not migrate while one is running. It also moves the data-level reports and figures of that data version into `dataset/`. These are more than a move, and each is recorded:

- `report.md` and the model cards link other outputs by relative path, so their links are rewritten for the new places. The pages as the run wrote them are kept in `superseded/<UTC time>/`. Because the data-level reports and figures move with the first migration, the reports of the experiments that stay behind (in either layout) get their links to those rewritten too, and are kept as written in their own `superseded/`.
- Study folders of `synthdata-imputation-benchmark` (`benchmark_<id>/`) are not moved: that command resumes them where they are.
- The archives the earlier layout kept per stage tree are merged into the experiment's one archive, each file under the path it would have had in the experiment folder. Each archive's `README.txt` is kept (`README.<tree>.txt`) and its text is appended to the merged `README.txt`. Pages inside an archive are not rewritten.
- The data-level reports and figures move first, because the report links them. If the command is interrupted, a `layout_migration.in_progress.json` file stays in the experiment's `config/` folder (or in `dataset/`); run the same command again and it finishes the move and removes that file.
- `sensitivity_index.csv` of a moved experiment and of `dataset/reports/` is written again for the new places, with the earlier one kept in `superseded/`. The index of an experiment that stays behind still lists the data-level files at their earlier folders until its next stage runs or `synthdata-export --list` rebuilds it.
- Every move is listed in `config/layout_migration.json` (and `dataset/layout_migration.json`), and `manifest.json` gets a `layout_migration` entry. Paths in earlier manifest entries, in the logs and in a dashboard page saved by an earlier run are the places of the earlier layout.

After updating dependencies or the synthcity and SynthEval submodules, run the golden test. It reruns the integration fixture and compares every metric with a stored reference, listing any metric that moved beyond its tolerance:

```bash
uv run --with catboost==1.2.10 pytest tests/integration -m regression
```

Each operating system and device (CPU or CUDA) keeps its own reference, because torch-trained generators and metrics give different numbers on each. The repository keeps two: Linux with an NVIDIA GPU (the canonical one) and Linux CPU. On a machine without a reference the test is skipped, so record one on a known-good commit with `SYNTHDATA_UPDATE_GOLDEN=1` in front of the same command. If a later change is intended, rewrite the reference the same way and commit it with the change. To compare two runs on your own data, put their `combined_evaluation.csv` files side by side.

## 12. Setting up your own dataset

1. **Copy a config.** Start from `configs/config_diabetes.yaml` for data with several visits per patient, or `config_hepatitis.yaml` for small one-row-per-person data. Change `name`, `output_dir` and `data_dir`, `data.source`, `data.path` and `data.version`.
2. **Write the variable schema.** One row per feature and the target:

   ```csv
   column,kind,ordinal_order
   Age,continuous,
   Sex,categorical,
   Severity,categorical,"[0, 1, 2, 3]"
   target,categorical,
   ```

   `kind` is `categorical` or `continuous`. For an ordered categorical column, `ordinal_order` lists its values from lowest to highest; leave it blank for unordered categories. This holds for the target too: its order decides whether Cohen's kappa is quadratic-weighted. Columns in `drop_columns` and the patient ID are left out.
3. **Set the target and patient ID.** `data.target_column` and, if a person can have several rows, `data.patient_id_column`. Add `drop_rows_missing_target: true` if some targets are missing.
4. **Assign column roles** ([section 5](#column-roles)). Decide with someone who knows the data what an attacker could plausibly know (quasi-identifiers) and what must stay secret (sensitive).
5. **Choose stratification.** Target first, then the most important protected columns, with bins for continuous ones.
6. **Run `synthdata-impute --plot`** and check `split_report.csv`, the missingness plot, the validation summary it prints and `imputation_drift.csv`.
7. **Do a quick generation run** with HPO off and two or three fast models (`tvae`, `arf`) to check everything works end to end.
8. **Profile and set HPO budgets** ([section 7](#setting-hpo-budgets)), then run the full search under a new experiment id.
9. **Set `n_replicates` to 3 or more** for the run whose results you will report.

The data-readiness check (`identifier_like` in `data_readiness.csv`) flags any feature column that looks like a direct identifier: a name such as `mrn`, `dob`, `zip`, `patient_id` or `patient_name` (a column called just `name` counts, but `location_name` does not), or a categorical or text column that is unique on almost every row. A generator can copy such values into synthetic rows. Drop them with `data.drop_columns` (and put the patient ID in `data.patient_id_column`) unless you mean to model them.

### What is safe to share

The output folders mix real rows, synthetic rows, tables that quote real values and tables of model-level metrics. So that you do not have to open a file to know which it is, every file has one of five sensitivity tiers:

| Tier | What such a file holds | How far it may travel |
| --- | --- | --- |
| `real-rows` | Real patient rows: the source cache, the splits, the imputed data, the temporary files in `scratch/` | Never leaves the data environment. Treat it like the source data. |
| `synthetic-rows` | Synthetic rows | `released/<model>.csv` is the release candidate, after you have read the privacy section of the report. The other synthetic CSVs (imputed, as scored) stay with the project team. |
| `real-detail` | No rows, but a real value, the name of a level that few rows hold, an exact count that can be small, or one column's real distribution: the data and generation plots, the log-disparity pages, `split_report.csv`, `missing_blocks.csv`, `data_readiness_levels.csv`, the imputation reports, `released/*_recorded_values.csv` (exact shares of rows with a value), `optuna_studies.db` and the run log (both can hold error text that quotes a value; an `aggregate` file gives only an error's type) | Stays, unless a person has reviewed that file. |
| `aggregate` | Model-level metrics, column names and what you typed into the config (including the rules in `evaluation.dependency_rules`): the metric tables, `report.md` as text, the model cards, the metric overview figures, `data_readiness.csv`, `missing_blocks_summary.csv` | Collaborators outside the data environment. Not public: these files name the dataset's columns. |
| `no-data` | Timings, resource use, package versions, locks | Anywhere. |

A `superseded/` folder holds what earlier runs wrote, of unknown age: an experiment's is listed as `synthetic-rows` (it can hold the sets a refit replaced), the one under `dataset/` as `real-detail`, and the one in the data folder holds real rows. None of them is exported. Do not share a `superseded/` copy of synthetic data in place of the current `released/` set: the current report does not describe it.

A tier belongs to a kind of file and is the worst case of what that kind can hold; the pipeline does not scan a file's content. The rules are in [`synthdata/sensitivity.py`](../synthdata/sensitivity.py).

**Where to see the tiers.** Every stage ends by writing `sensitivity_index.csv`: one row per file with its `area` (data, imputation, generation, evaluation, plots, ...), its path inside that area, its `tier`, what it `holds`, and the area's `folder` relative to the index. After `synthdata-impute` it is in `output/<name>/data_v_<version>/dataset/reports/`; from generation on it is in the experiment folder, next to `manifest.json`, and covers the whole experiment. The areas of an experiment are its folders: `generation`, `released`, `evaluation`, `plots`, `cache`, `config`, `superseded`, and `experiment` for the files directly in it (the report, the manifest, the index). The file index at the end of `report.md` shows the same tiers. A file no rule covers is listed as `unclassified`, logged as a warning and treated as real rows.

**What `aggregate` promises.** These files show no count of fewer than `disclosure.min_cell_count` real rows or patients (default 5; set it to your data environment's output rule, often 10 or 11) and name no level that fewer than that many rows hold. A small count reads `<5` or is left blank, a share that would give one away next to its total reads as a bound or is left blank, a protected group that small is left out, and the levels of a split that are too small are pooled into one unnamed line in the report. The exact values are kept in the `real-detail` files, so nothing is lost inside the data environment. Two limits: only the small count itself is hidden, so it can sometimes be worked out by subtracting other printed counts from a total; and exact 0% and 100% are shown. Check what you take out against your data environment's own output rules.

A `data_readiness.csv`, `privacy_subgroups.csv` or `report.md` written by a version before 0.43.0 can still name rare levels and small counts. Such a file is listed as `real-detail` and is not exported until you run its stage again (`synthdata-impute`, `synthdata-evaluate`, or `synthdata-plot` for the report). The same goes for a `checks.csv`, `report.md`, model card, `manifest.json` or SynthEval checkpoint in which a version before 0.55.2 stored an error's message, since it can quote a real value. `synthdata-evaluate` writes a clean `checks.csv` and `synthdata-plot` a clean report and cards; a manifest keeps its earlier entries, so have a person read it first.

**Taking files out.** `synthdata-export` copies the files up to a tier into one folder:

```bash
uv run synthdata-export --config configs/config_diabetes.yaml --dest /path/to/export        # aggregate and no-data
uv run synthdata-export --config configs/config_diabetes.yaml --list                        # print every file's tier, copy nothing
uv run synthdata-export --config configs/config_diabetes.yaml --dest /path/to/review --max-tier real-detail
```

It takes the latest experiment (or `--experiment-id`), lays the files out as `<dest>/<area>/<file>` and writes a `sensitivity_index.csv` of what it copied. `report.md` and the model cards are rewritten on the way: a figure whose file stayed behind becomes the line "Figure not exported", and a link to a file that stayed behind keeps its label with "(not exported)". At the default tier that gives the report without the plots of real columns, with the metric overview figures still embedded. Caches, checkpoints and lock files are left behind, and so is any `unclassified` file. `--dest` must be an empty or new folder outside the data and output folders. Rows are never copied, whatever the tier; share synthetic data from `released/`. `--max-tier real-detail` is for a review inside the data environment, not for sending.

All training runs locally: the pipeline downloads the TabPFN weights and, for `data.source: uci`, the UCI data, and uploads nothing. TabPFN's own usage reporting (row and column counts, library versions) is switched off by default; set `TABPFN_DISABLE_TELEMETRY=0` in `.env` to allow it.

## 13. Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `Unknown config key 'x' for ...` | Typo or a key in the wrong section. The message lists the valid keys; check `synthdata/config.py`. |
| `... was replaced by ...` or `evaluation.privacy_gate was removed` | The config uses an option from an older version. Follow the message; delete `privacy_gate` entirely. |
| Schema errors (missing, duplicate or stale columns) | The variable schema does not match the data after `drop_columns` and the patient ID are removed. Add or remove rows in the schema. |
| `data.sensitive_columns now lists the secret columns ...` | Set `data.protected_columns` (even to `[]`) to confirm the column-role meaning. |
| `... cannot be both a quasi-identifier ... and sensitive` | Put the column in only one of those lists. |
| `data.protected_columns lists numeric column(s) ... with no bin edges` | Add bin edges for each named column to `data.protected_bins` (see [section 5](#5-stage-1-load-and-split-the-data)), declare it categorical in the variable schema if its values are groups, or remove it from `data.protected_columns`. |
| `data split fractions ... must each be a multiple of 1/k` | Use shares like 0.6/0.2/0.2 or 0.5/0.2/0.3. |
| `... generators are not ready` before any stage starts | A model lacks something the command could not fetch; each line says what and how to fix it ([Setting models up](#setting-models-up)). `uv sync ... failed`: no internet access or a package index that cannot be reached; run `synthdata-setup` from a machine that has access and shares the folder. `cannot import its packages`: the environment is broken; delete `envs/<name>/.venv` and run again. |
| `generation.hpo.enabled needs a tuning split` | Set `data.tuning_fraction` above 0, or turn HPO off. |
| Stratified split error about NaN in the target | Set `data.drop_rows_missing_target: true`. |
| `No imputed data found. Run synthdata-impute ... first.` | Run stage 2 first, with the same config and `data.version`. |
| TabPFN authentication errors | Add `TABPFN_TOKEN` to `.env` in the repository root, or leave `tabpfn` out of `generation.models`. |
| `TabPFNLicenseError: ... one-time license acceptance` | Your key is fine but your account has not accepted the license for the weights in `generation.tabpfn.model_version`. Accept it on the Licenses tab at ux.priorlabs.ai ([TabPFN model license](#tabpfn-model-license)), or switch to a version you have accepted. |
| Float overflow or NaN errors in TabPFN or imputation | A column has sentinel codes (999) or corrupt extremes. List it in `data.outlier_columns` with `outlier_zscore_threshold`. |
| `tabularargn` fails with "The NVIDIA driver on your system is too old" | Its environment has a PyTorch build for a newer CUDA than the driver supports. Since v0.34.0 Linux x86_64 takes the CUDA 12.8 build (driver for CUDA 12.8 or newer); run `uv sync --project envs/tabularargn` again after updating the repository. |
| `cdtd` is very slow, and the check before the run says `no CUDA (runs on CPU)` for `envs/cdtd` on a machine with a GPU | The driver is older than the CUDA its PyTorch is built for. Since v0.59.2 Linux x86_64 takes the CUDA 12.8 build (before, CUDA 13), which the next run installs by itself; `uv run synthdata-setup --models cdtd` does it ahead of a run. |
| A model's AUROC difference (or another one-vs-rest metric) is empty and the model ranks last on it | Its synthetic data has no rows of at least one target class (the log says the metric "did not run, synthetic data is monotonic"). This is a generator failure, usually a collapsed model: the per-class values are in `ovr_per_class.csv`, and the generation log warns that class quotas were not met. |
| A model is missing from the evaluation | Its generation failed; check the `synthdata-generate` log. Rerun with the same experiment id to retry only the missing models. |
| Many defunct ("zombie") processes in a container (`ps` shows state `Z`) | The container has no init process, so nothing clears finished processes whose parent has ended. The pipeline stops its own helpers since v0.53.1, but a killed process, a `--detach` run (one entry), a TabularARGN environment kept outside the repository and other tools still leave some. Start the container with `docker run --init` or `podman run --init`; recreating it also clears the existing ones. They use no memory or CPU, only process numbers. |
| `StaleOutputsError` from `synthdata-generate` or `synthdata-evaluate` | The experiment's cached outputs were made from other data or settings than the current ones; the message lists each difference. Start a new experiment id, or restore what changed ([What a rerun checks](#what-a-rerun-checks)). |
| `<model>_hpo` is listed as failed with `SearchIncomplete` | Its search ended without one completed trial (crashes, or no time left under `stage_time_limit_hours`). Check the log for the trial errors, then rerun the same experiment: the search resumes. If every trial of the budget already ran and failed, raise `n_trials` or fix the cause. |
| HPO finishes far below `n_trials` | The timeout was reached first. Raise `timeout_seconds_per_model` or shorten `epoch_ranges`. |
| Every HPO trial is infeasible | The generator copies rows, drops categories or produces out-of-range values. Look at the trial table in `optuna_studies.db`; a longer training range often helps. |
| DDPM is extremely slow | Expected on wide data; take it out of `generation.models` for hundreds of columns. |
| `'bayesian_network' was removed` | The Bayesian network is no longer part of the pipeline (since 0.57.0). Take it out of `generation.models` (or `generation.synthcity.names` in a config without that list). |
| A detached run stopped | The last lines of its log in `<output root>/logs/` say which stage failed and why. Rerun the same `synthdata-run` command with the same `--experiment-id` to resume. |
| Generation or evaluation is killed, the machine runs out of memory, or the GPU runs out of memory | Lower `compute.workers` (or `max_workers`), or raise `compute.memory_per_worker_gib`. |
| Warning that singling out stopped short | Anonymeter could not find enough unique predicates within `singling_out_max_attempts`; the risk may be underestimated. Raise the limit if time allows. |
| Report says a figure is "not rendered yet" | Run `synthdata-plot` with the same config (and `--experiment-id` if needed). |
| `... feature column(s) look like direct identifiers` | See [Setting up your own dataset](#12-setting-up-your-own-dataset): drop the column, or ignore the warning if you meant to model it (for example, a ZIP code declared as a quasi-identifier). |
| `[checks] ...` warnings, or "Check ... on ..." in the report | See [Output checks](#output-checks). A generator check points at that model; a baseline check means a metric is not working on this data. |
| `git commit` fails with "Data files must not be committed" | The pre-commit hook found a data file in your commit. Unstage it (`git restore --staged <file>`) and keep data under `data/` or outside the repository. |
| Results changed unexpectedly between runs | The data, `data.version` or config changed and the cache was refreshed, or a different experiment id was picked up. Compare `config_snapshot.json` and `manifest.json`. |

To run the tests after changing code:

```bash
uv run pytest tests/unit                                            # fast
uv run --with catboost==1.2.10 pytest tests/integration -m "integration and not slow and not regression"   # full pipeline on a small fixture, about 11 minutes on 4 cores
scripts/scheduled_tests.sh                                          # Linux GPU box: TabularARGN, CDTD, AIM, MST and the golden check
```

## 14. Glossary

- **Baseline**: a fixed reference dataset (`train_copy`, `marginals`) scored next to the generators.
- **Holdout (test)**: the 20% of patients used only by evaluation.
- **HPO**: hyperparameter optimization, the search for each model's best settings.
- **Macro-F1**: the F1 score computed per class and averaged with equal weight, so rare classes count fully.
- **Quasi-identifier**: a public attribute that could help link a record to a person.
- **Replicate**: a retraining of the same model with a different seed, used to measure run-to-run variation.
- **Search-train**: the 60% of patients that HPO candidates and the first imputer are fitted on.
- **Sensitive column**: an attribute an attacker should not be able to learn.
- **Train**: search-train plus tuning (80%), used to fit the final models.
- **TSTR**: train on synthetic, test on real. A classifier is trained on synthetic data and scored on real data.
- **Tuning**: the 20% of patients that score HPO candidates.
