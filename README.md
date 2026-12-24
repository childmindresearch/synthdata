# SynthData

[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fchildmindresearch%2Fsynthdata%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=blue)](CHANGELOG.md)
[![CI](https://github.com/childmindresearch/synthdata/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/childmindresearch/synthdata/actions/workflows/ci.yml?query=branch%3Amain)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![stability-experimental](https://img.shields.io/badge/stability-experimental-orange.svg)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

SynthData is a configuration-driven pipeline for generating and evaluating synthetic tabular data. Given a CSV or Parquet dataset and a single YAML file, it imputes missing values, trains several generative models, and evaluates each synthetic dataset for fidelity, utility, privacy and fairness against records withheld from every model. The results are summarized in a ranked report.

```mermaid
flowchart LR
    A[Source data] --> B[Imputation] --> C[Generation] --> D[Evaluation] --> E[Figures]
    D --> R[report.md]
    E --> R
```

**Documentation:** [user manual](docs/user-manual.md) (all stages and options) · [metrics guide](docs/metrics-guide.md) (metric definitions) · [verification record](docs/verification.md) (validation, and deviations from the original methods) · [development guide](docs/development.md)

## Installation

[uv](https://docs.astral.sh/uv/) and git are required.

```bash
git clone https://github.com/childmindresearch/synthdata.git
cd synthdata
git submodule update --init --recursive
uv sync
```

The generators to run are listed under `generation.models` in the configuration; `uv run synthdata-setup --list` shows those available. Generators whose dependencies conflict with the main environment are given an environment of their own, installed on first use. TabPFN requires a `TABPFN_TOKEN` in a `.env` file at the repository root. The `refidiff` extra is needed only for `imputation.method: refidiff`.

> [!IMPORTANT]
> The TabPFN model weights are licensed for **non-commercial use only, and the restriction extends to their outputs**. Consult the [TabPFN model license](docs/user-manual.md#tabpfn-model-license) before sharing data generated with them.

## Usage

Copy [`configs/config_hepatitis.yaml`](configs/config_hepatitis.yaml) (small; runs on a CPU) or [`configs/config_diabetes.yaml`](configs/config_diabetes.yaml) (larger, with repeated visits per patient; for a GPU) and adapt its `data` section, or run either as it is: both use public data. The diabetes table is prepared once with `uv run python -m scripts.prepare_diabetes`; hepatitis downloads by itself. Then run the pipeline:

```bash
uv run synthdata-run --config path/to/config.yaml           # all stages
uv run synthdata-run --config path/to/config.yaml --detach  # continues after disconnection
```

Stages may also be run individually (`synthdata-impute`, `synthdata-generate`, `synthdata-evaluate`, `synthdata-plot`). The principal output is `report.md` in the experiment folder. Each output file is assigned a sensitivity tier, and `synthdata-export` copies only the files that [may leave the data environment](docs/user-manual.md#what-is-safe-to-share):

```bash
uv run synthdata-export --config path/to/config.yaml --dest path/to/empty-folder
```

### Configuration

The YAML file controls every stage; omitted options take defaults and unrecognized keys are rejected. All options are documented in [`synthdata/config.py`](synthdata/config.py), and [adapting the pipeline to a new dataset](docs/user-manual.md#12-setting-up-your-own-dataset) is described in the manual. The settings with the greatest influence on validity are:

| Setting | Role |
| --- | --- |
| `data.target_column` | Prediction task used to measure utility |
| `data.patient_id_column` | Prevents one patient's records from spanning training and test sets |
| `data.stratify_columns` | Variables balanced across the splits |
| `data.quasi_identifier_columns`, `data.sensitive_columns` | Define the privacy attacks |
| `data.protected_columns` | Define the fairness groups |
| `generation.n_samples`, `generation.hpo`, `generation.n_replicates` | Synthetic dataset size, tuning budget and replication (two or more replicates give confidence intervals) |

Column types are never inferred. They are declared in a variable schema, a CSV file with one row per feature and target:

```csv
column,kind,ordinal_order
Age,continuous,
Sex,categorical,
Severity,categorical,"[0, 1, 2, 3]"
target,categorical,
```

## Methods

**Data partitioning.** Patients are divided into search-training (60%), tuning (20%) and holdout (20%) sets, stratified by the target (and any further columns listed in `data.stratify_columns`). The holdout set is excluded from imputation, tuning and generation, and the imputer is fitted on training records only. During hyperparameter search, candidate models are fitted on the search-training set and scored on the tuning set; final models are then refitted on both. [Details](docs/user-manual.md#5-stage-1-load-and-split-the-data).

**Generation.** The [available generators](docs/user-manual.md#generators) include adversarial networks, variational autoencoders, diffusion models, forests, autoregressive networks, TabPFN, and two [differentially private methods](docs/user-manual.md#differentially-private-generators-aim-and-mst) (MST and AIM; disabled by default).

**Evaluation.** Each synthetic dataset is scored alongside two reference baselines: a copy of the real training records (maximal utility, minimal privacy) and independent sampling of each column (no real records and no associations). Scores are placed between these baselines and combined into a [weighted ranking](docs/user-manual.md#ranking) based on the following primary metrics. Further metrics are reported as diagnostics only.

| Dimension | Primary metrics |
| --- | --- |
| **Fidelity** | Deviation of column associations from those of the holdout set (`corr_mat_diff_holdout`) |
| **Utility** | Macro-averaged AUPRC on the holdout set of a classifier trained on synthetic data (`tstr_macro_auprc`) |
| **Privacy** | Distance-based membership inference (`distance_mia_auc`); linkability risk and whole-record attribute-inference risk (a worst-case attacker) under [Anonymeter](docs/metrics-guide.md#how-the-anonymeter-attacks-work) |
| **Fairness** | Change, relative to real data, in the between-group differences in prediction rates (`demographic_parity_gap_error`) |

> [!CAUTION]
> Privacy results are empirical evidence, not a guarantee. No score or threshold establishes that a synthetic dataset is private; a low risk indicates only that the attacks performed found little.

## Reproducibility

Outputs are organized by dataset version and experiment identifier (for example, `data_v_1.2/exp_v_0.4/`). Random seeds are fixed, so a configuration reproduces its results on the same machine; the exceptions are the differentially private generators, whose noise is unseeded, and CDTD on a GPU. Assign a new experiment identifier to new work, and retain `manifest.json` and the configuration snapshot with any reported result. Reruns move replaced files to `superseded/` rather than deleting them. See [experiments, caching and reproducibility](docs/user-manual.md#11-experiments-caching-and-reproducibility).

## References

SynthData builds on the following work, among others:

- Qian, Z., Cebere, B.-C. and van der Schaar, M. (2023). [Synthcity: facilitating innovative use cases of synthetic data in different data modalities](https://arxiv.org/abs/2301.07573).
- Lautrup, A. D. et al. (2024). [SynthEval: a framework for detailed utility and privacy evaluation of tabular synthetic data](https://arxiv.org/abs/2404.15821).
- Giomi, M. et al. (2023). [A unified framework for quantifying privacy risk in synthetic data](https://petsymposium.org/popets/2023/popets-2023-0055.php). *Proceedings on Privacy Enhancing Technologies*.
- van Breugel, B. et al. (2023). [Membership inference attacks against synthetic data through overfitting detection](https://proceedings.mlr.press/v206/breugel23a.html). *AISTATS*.
