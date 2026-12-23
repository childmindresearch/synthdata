# SynthData

[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fchildmindresearch%2Fsynthdata%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=blue)](CHANGELOG.md)
[![CI](https://github.com/childmindresearch/synthdata/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/childmindresearch/synthdata/actions/workflows/ci.yml?query=branch%3Amain)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![stability-experimental](https://img.shields.io/badge/stability-experimental-orange.svg)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

SynthData makes synthetic copies of a tabular dataset and tells you how good and how safe each one is. You give it **your own CSV or Parquet file** and one YAML config. It fills missing values, trains several generative models, scores what they produce, and writes a one-page report that ranks them.

```mermaid
flowchart LR
    A[Your data] --> B[1. Impute] --> C[2. Generate] --> D[3. Evaluate] --> E[4. Plot]
    D --> R[report.md]
    E --> R
```

## Find what you need

| I want to | Go to |
| --- | --- |
| Run it for the first time | [Quick start](#quick-start) |
| Understand what each stage does | [How it works](#how-it-works) |
| Judge a synthetic dataset | [How datasets are judged](#how-datasets-are-judged) |
| Use my own dataset | [Configuring your dataset](#configuring-your-dataset) |
| Read every detail of every stage | [User manual](docs/user-manual.md) |
| Look up one metric | [Metrics guide](docs/metrics-guide.md) |
| Check how a method was verified, and where it deviates from its paper | [Verification record](docs/verification.md) |
| Look up a config option | [`synthdata/config.py`](synthdata/config.py) |

## Quick start

**1. Install** (needs [uv](https://docs.astral.sh/uv/) and git):

```bash
git clone https://github.com/childmindresearch/synthdata.git
cd synthdata
git submodule update --init --recursive
uv sync
```

List the models to run under `generation.models` in the config (`uv run synthdata-setup --list` shows them). Models whose libraries conflict with the main environment get one of their own, installed on first use. TabPFN needs a `TABPFN_TOKEN` in a `.env` file at the repository root. Add `--extra refidiff` only if you set `imputation.method: refidiff`.

> [!IMPORTANT]
> The TabPFN model weights are for **non-commercial use only, and so are their outputs**. Read the [TabPFN model license](docs/user-manual.md#tabpfn-model-license) before sharing data they generated.

**2. Configure.** Copy [`configs/config_hepatitis.yaml`](configs/config_hepatitis.yaml) (small, runs on a CPU) or [`configs/config_sim.yaml`](configs/config_sim.yaml) (wide, several visits per patient) and edit its `data:` section. See [Configuring your dataset](#configuring-your-dataset).

**3. Run** all stages at once, in the background if you like:

```bash
uv run synthdata-run --config path/to/your-config.yaml           # impute, generate, evaluate, with figures and a log
uv run synthdata-run --config path/to/your-config.yaml --detach  # same, keeps running after you disconnect
```

Or run them one at a time:

```bash
uv run synthdata-impute   --config path/to/your-config.yaml --plot
uv run synthdata-generate --config path/to/your-config.yaml --plot
uv run synthdata-evaluate --config path/to/your-config.yaml --plot
uv run synthdata-plot     --config path/to/your-config.yaml        # only to redraw figures
```

**4. Read the results.**

- `report.md` in the experiment folder is the one page to open: recommendation, warnings, scores and figures.
- `<output root>/logs/<UTC time>_dashboard.html` is a [live status page](docs/user-manual.md#the-live-status-page) for a `synthdata-run`.

**5. Share safely.** Every output file has a sensitivity tier. This copies only the files that may leave the data environment (see [What is safe to share](docs/user-manual.md#what-is-safe-to-share)):

```bash
uv run synthdata-export --config path/to/your-config.yaml --dest path/to/empty-folder
```

## How it works

| Stage | What happens | Read more |
| --- | --- | --- |
| **1. Impute** | Splits the data by patient, then fills missing feature values (miceforest by default) | [Split](docs/user-manual.md#5-stage-1-load-and-split-the-data), [imputation](docs/user-manual.md#6-stage-2-imputation) |
| **2. Generate** | Tunes and trains each model, writes one or more synthetic datasets per model | [Generation and HPO](docs/user-manual.md#7-stage-3-generation-and-hyperparameter-search) |
| **3. Evaluate** | Scores every dataset on patients no model has seen, ranks the models, checks its own output | [Evaluation](docs/user-manual.md#8-stage-4-evaluation) |
| **4. Plot** | Draws figures from saved results without rerunning anything, and updates the report | [Plots and report](docs/user-manual.md#9-stage-5-plots-and-the-report) |

### Keeping the test honest

- Patients are split into **search-train (60%), tuning (20%) and holdout (20%)**, stratified by the target and any columns you choose. All visits of one patient stay in one part.
- **The holdout never reaches imputation, tuning or generation.** The imputer is fitted on training rows only.
- Hyperparameter search fits on search-train and scores on tuning. The final models are then refitted on both together.
- Seeds are fixed, so the same config on the same machine reproduces the same results. The exception is the differentially private generators, whose noise takes no seed.

### Generating data

- [Several model families](docs/user-manual.md#generators) are available: GANs, variational autoencoders, diffusion models, forests, autoregressive networks, TabPFN, and two generators with a [differential privacy guarantee](docs/user-manual.md#differentially-private-generators-aim-and-mst) (MST and AIM, off by default).
- Where a model is tuned, the [search](docs/user-manual.md#how-the-hyperparameter-search-works) maximizes how well a fixed classifier trained on its synthetic rows predicts real tuning rows. Trials that fail basic screens (such as copying training rows or losing categories) can be rejected.
- By default each synthetic dataset gets the same class shares as the real training data (differentially private generators excepted).

## How datasets are judged

Every dataset is scored next to two fixed **baselines**, which give the numbers their meaning:

- `baseline_train_copy`: the real training rows. Best possible usefulness, worst possible privacy.
- `baseline_marginals`: every column sampled on its own. No real patient is in it, and no relationship survives.

| Question | Primary metric (decides the ranking) |
| --- | --- |
| **Fidelity:** does it look like the real data? | Difference between its column associations and the holdout's (`corr_mat_diff_holdout`) |
| **Utility:** can a model trained on it predict real outcomes? | Holdout macro AUPRC (`tstr_macro_auprc`) |
| **Privacy:** can it expose a training patient? | `distance_mia_auc`, `anonymeter_linkability_risk`, `anonymeter_inference_full_record_risk` |
| **Fairness:** are protected groups treated as with real data? | Difference in the gaps between groups' prediction rates (`demographic_parity_gap_error`) |

- **Scores are placed between the two baselines**, then combined into one [weighted ranking](docs/user-manual.md#ranking). A metric whose baselines cannot be told apart is left out and reported.
- Many other metrics are computed as **diagnostics** and do not decide the ranking.
- With two or more replicates, scores come with **confidence intervals** and the report says which models are tied.
- [Ranking agreement](docs/user-manual.md#utility-does-model-ranking-carry-over) asks whether a comparison of models made on synthetic data would come out the same on real data.
- [Output checks](docs/user-manual.md#output-checks) flag problems such as copied rows, invented categories or a baseline landing in the wrong place.

### The privacy attacks

[Anonymeter](https://petsymposium.org/popets/2023/popets-2023-0055.php) plays an attacker who holds the synthetic data. It attacks the training data and, the same way, holdout data the generator never saw. The **risk** is only the extra success against the training data: 0 is none, 1 is the worst.

| Attack | The question | In the ranking |
| --- | --- | --- |
| **Singling out** | Can a rule such as "this age, sex and test result" pick out exactly one real person? Reads low even for a copy of the training data. | No |
| **Linkability** | Given two separate halves of a person's record, can they be joined again? | Yes |
| **Inference** | Knowing a person's quasi-identifiers, can a sensitive value be guessed? Reads near 0 when many people share them. | No |
| **Inference, whole record** | Knowing everything about a person except one sensitive value, can that value be guessed? A worst case. | Yes |

The fourth privacy score in the ranking, `distance_mia_auc`, asks whether training patients can be told from unseen ones by how close they are to a synthetic row (0.5 = no). [How each attack works](docs/metrics-guide.md#how-the-anonymeter-attacks-work).

> [!CAUTION]
> These results are evidence, not a certificate. No score or threshold proves a synthetic dataset is private; a low number means **this attack** found little.

## Configuring your dataset

One YAML file drives every stage, with sections `data`, `imputation`, `generation`, `evaluation`, `compute`, `plots` and `experiment`. Options you leave out take their defaults, and a misspelled key stops the run with the list of valid ones. [`synthdata/config.py`](synthdata/config.py) documents all of them.

Check these first:

| Setting | Why it matters |
| --- | --- |
| `data.target_column` | What utility is measured on |
| `data.patient_id_column` | Keeps repeat visits of one patient from crossing the train/test boundary |
| `data.stratify_columns` | What the split should balance |
| `data.quasi_identifier_columns`, `data.sensitive_columns` | Define the privacy attacks |
| `data.protected_columns` | Defines the fairness groups |
| `generation.n_samples`, `generation.hpo`, `generation.n_replicates` | Dataset size, tuning budget, and confidence intervals (2 or more replicates) |

You also provide a **variable schema**, a CSV with one row per feature and the target. Column types are never guessed:

```csv
column,kind,ordinal_order
Age,continuous,
Sex,categorical,
Severity,categorical,"[0, 1, 2, 3]"
target,categorical,
```

> [!TIP]
> The files in [`configs/`](configs/) are templates, not defaults for your data. Besides Hepatitis (public, UCI), there are configs for a simulated clinical dataset and for LORIS; those two datasets are not distributed with the repository. See [Setting up your own dataset](docs/user-manual.md#12-setting-up-your-own-dataset).

## Reproducibility

Results are scientific artifacts.

- Outputs are organized by dataset version and experiment ID, such as `data_v_1.2/exp_v_0.4/`.
- Use a **new experiment ID** for new work, and keep the run's `manifest.json` and config snapshot with any result you report.
- Reruns [do not delete earlier results](docs/user-manual.md#what-a-rerun-keeps): replaced files move to `superseded/`.
- More in [Experiments, caching and reproducibility](docs/user-manual.md#11-experiments-caching-and-reproducibility).

## Development

```bash
uv sync --group dev
uv run pre-commit install   # once: formatting, and refuses to commit data files
uv run pytest -m "not integration"
uv run --with catboost==1.2.10 pytest tests/integration -m "integration and not slow and not regression"
uv run ruff check .
uv run ruff format --check .
uv run ty check             # type check; only errors fail, see [tool.ty] in pyproject.toml
```

- [ty](https://docs.astral.sh/ty/) is also a language server: its editor extension (VS Code: "ty" by Astral) shows type errors as you type.
- After a dependency or submodule bump, run the golden test (`pytest tests/integration -m regression`), which flags any metric that moved. See the [integration test guide](tests/integration/README.md).
- Tests are under [`tests/`](tests/). `pyproject.toml` lists the test markers and dependency extras.

## Repository layout

| Folder | Contents |
| --- | --- |
| [`synthdata/`](synthdata/) | Pipeline implementation |
| [`scripts/`](scripts/) | Command-line entry points |
| [`configs/`](configs/) | Example configurations (Hepatitis, simulated data, LORIS) |
| [`docs/`](docs/) | [User manual](docs/user-manual.md), [metrics guide](docs/metrics-guide.md), [verification record](docs/verification.md) |
| [`tests/`](tests/) | Unit and integration tests |
| [`notebooks/`](notebooks/) | Optional exploratory work |

Older notebooks, an exploratory imputation benchmark and notes on removed code are listed in [older and exploratory code](docs/legacy.md). They are not part of the supported pipeline.
