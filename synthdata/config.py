"""Config schema and YAML loader for the synthdata pipeline.

This module is the reference for every configuration option: each field below
carries its default and an explanation. A run is driven by one YAML file (see
``configs/``) whose sections mirror these dataclasses (``data``, ``imputation``,
``generation``, ``evaluation``, ``plots``, ``experiment``). The YAML files list
only the options most worth reviewing; anything left out takes the default
defined here. Unknown keys fail loudly, so a typo never falls back silently.
All four CLI commands (``synthdata-impute``, ``-generate``, ``-evaluate``,
``-plot``) load the same :class:`Config` via :func:`load_config`.

Relative paths in the config are resolved against the current working directory
at the time the scripts are invoked (i.e. run commands from the repository root,
or pass absolute paths).
"""

import dataclasses
import difflib
import importlib.util
import re
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DataReadinessConfig:
    """Thresholds of the data-readiness check (synthdata.data_readiness).

    The check runs on the train split at the start of ``synthdata-impute`` and
    only advises: it writes ``data_readiness.csv`` and logs warnings, it never
    drops or changes a column. Each threshold's source is in
    docs/verification.md (Data readiness); null turns that check off.
    """

    #: Run the check.
    enabled: bool = True
    #: Near-zero variance (caret ``nearZeroVar``): the most common value is at
    #: more than this many times as frequent as the second (caret's 95/5)...
    near_zero_freq_ratio: float | None = 95 / 5
    #: ...and at most this percent of the values are distinct (caret's 10).
    near_zero_unique_percent: float = 10.0
    #: Two continuous columns with abs(Spearman) at or above this are flagged
    #: as near-duplicates (caret ``findCorrelation`` uses 0.90; stricter here
    #: so only near-redundant pairs are flagged).
    max_abs_correlation: float | None = 0.95
    #: Columns missing in at least this share of the train rows.
    max_missing_fraction: float | None = 0.5
    #: Categories with fewer train rows than this (the "5 expected counts"
    #: rule, also the floor of the HPO coverage screens).
    min_category_rows: int | None = 5
    #: Nominal columns with more levels than this.
    max_levels: int | None = 50
    #: Continuous columns with abs(skewness) above this (West, Finch & Curran).
    max_abs_skew: float | None = 2.0
    #: Continuous columns with at least this share of zeros.
    max_zero_fraction: float | None = 0.5
    #: Fewer train rows per modelled column than this.
    min_rows_per_column: float | None = 10.0
    #: Target classes and protected groups with fewer rows than this in the
    #: tuning or test split.
    min_group_rows: int | None = 5


@dataclasses.dataclass
class DataConfig:
    """Where the raw dataset comes from and how columns should be interpreted."""

    #: "uci" to fetch+cache from the UCI ML repository, or "csv"/"parquet" for a
    #: local file (the actual reader used is auto-detected from ``path``'s file
    #: extension -- ".csv" vs. ".parquet"/".pq" -- regardless of which of the two
    #: local values is set here, so either works so long as it matches ``path``).
    source: str = "uci"
    #: UCI dataset id (only used when source == "uci").
    uci_id: int | None = None
    #: Path to a local CSV or Parquet file (only used when source == "csv"/"parquet").
    path: str | None = None

    #: Freeform dataset version label (e.g. "v1", "2024-06-01"). If set, cached
    #: raw/imputed/split CSVs are nested under `data_dir/data_v_<version>/` and every
    #: experiment manifest records which version was used, so results stay
    #: traceable when the underlying dataset changes over time.
    version: str | None = None

    #: Name of the outcome/label column.
    target_column: str = "target"
    #: If the source data uses a different name for the target column, set this
    #: to have it renamed to `target_column` on load (e.g. UCI's "CLASS" -> "target").
    raw_target_column: str | None = None
    #: Column roles in statistical disclosure control terms. Quasi-identifiers
    #: are public, linkable attributes an attacker may already know (age,
    #: sex, region). Sensitive columns are the secrets an attacker tries to
    #: infer (a diagnosis, income); privacy metrics that infer attributes
    #: target these. Protected columns define the groups fairness metrics
    #: compare. A column may be both a quasi-identifier and protected, or
    #: sensitive and protected, but never a quasi-identifier and sensitive.
    #: Set protected_columns (even to []) whenever sensitive_columns is set,
    #: so a config written for the old meaning of sensitive_columns (the
    #: fairness groups) fails instead of silently changing meaning.
    quasi_identifier_columns: list = dataclasses.field(default_factory=list)
    #: Secret attributes privacy metrics try to infer (see above).
    sensitive_columns: list = dataclasses.field(default_factory=list)
    #: Fairness groups (see above); also the default for
    #: ``evaluation.log_disparity.protected_columns``. SynthEval's gap
    #: metrics and the holdout fairness gaps compare each group holding at
    #: least 5% of the rows with the rest. Each level of a categorical column,
    #: nominal or ordinal, is a group. A numeric column (e.g. age, birth year)
    #: needs its groups set in ``protected_bins``; without them the run stops
    #: when the data is loaded.
    protected_columns: list | None = None
    #: Bin edges that turn a numeric protected column into groups,
    #: ``{column: [edges]}`` in ascending order, e.g.
    #: ``{age: [0, 18, 30, 45, 60, 200]}``. Bins include their upper edge
    #: (the first also its lower edge); values outside every bin belong to
    #: no group. Edges on an ordinal column's codes (its ``ordinal_order``
    #: counted from 0) merge its levels; the output names each group by its
    #: labels. Used by the fairness and per-group
    #: privacy metrics, the HPO protected-group
    #: screens (which fall back to train quartiles without bins) and, unless
    #: ``evaluation.log_disparity.protected_bins`` is set, by log disparity.
    protected_bins: dict = dataclasses.field(default_factory=dict)
    #: Columns to drop entirely before any modeling (e.g. free-text/ID columns).
    drop_columns: list = dataclasses.field(default_factory=list)
    #: Column identifying the patient (or other independent unit) each row
    #: belongs to. When set, the train/test split assigns whole patients, so
    #: repeat encounters of one patient never end up on both sides, and the
    #: column is then removed so no model ever sees it. Leave unset only when
    #: every row is a different patient.
    patient_id_column: str | None = None
    #: Drop rows where target_column is null before splitting/imputing. Every
    #: downstream stage assumes a fully-observed target (imputation only fills
    #: feature_columns; the target is passed through as-is), so datasets whose
    #: label is only sometimes assessed (e.g. an optional clinical scale) need
    #: this set to True -- otherwise stratified train_test_split raises on NaN.
    drop_rows_missing_target: bool = False

    #: Path to a CSV that explicitly defines how every retained feature and the
    #: target are modeled. It must contain ``column`` and ``kind`` columns;
    #: ``kind`` is ``categorical`` or ``continuous``. An optional
    #: ``ordinal_order`` uses square brackets to give the lowest-to-highest
    #: order for an ordinal categorical variable; a blank value means nominal.
    #: The pipeline works with the position in that order, counted from 0; the
    #: synthetic data in ``released/`` has the labels again.
    #:
    #: The schema is intentionally mandatory for new datasets. The loader validates exact
    #: coverage after source cleanup and fails on missing, duplicate, or stale declarations.
    variable_schema_path: str | None = None

    #: Transitional compatibility for existing configurations. New configs must
    #: use ``variable_schema_path``; these fields are only used if no schema path
    #: is supplied. ``"auto"`` is no longer accepted, so heuristics are never a
    #: default data-typing policy. Legacy support will be removed in the next
    #: breaking schema release.
    #: Legacy: categorical columns without an order.
    nominal_columns: list | None = None
    #: Legacy: categorical columns with an order.
    ordinal_columns: list = dataclasses.field(default_factory=list)
    #: Legacy: ``{column: [lowest, ..., highest]}`` category order per ordinal column.
    ordinal_column_categories: dict = dataclasses.field(default_factory=dict)

    #: Uppercase all column names on load (matches the hepatitis notebook convention).
    uppercase_columns: bool = False
    #: Dataset-specific quirk: remap columns whose only non-null values are {1, 2} to {0, 1}.
    remap_binary_one_two: bool = False

    #: If set (together with a non-empty ``outlier_columns``), numeric values in
    #: those columns further than this many std-devs from their column mean are
    #: treated as missing (NaN) rather than passed through as-is. Catches both
    #: "not administered" sentinel codes (e.g. a lone 999 among otherwise 0-30
    #: values) and corrupt outlier rows (e.g. a derived metric blown up by a
    #: division artifact), either of which can otherwise cause float32 overflow
    #: inside TabPFN/TabImpute. The mean and std-dev come from the train rows
    #: outside the tuning split; the rule is then applied to every row, so
    #: sentinel codes in tuning and holdout rows are masked (and imputed) too.
    #: None (default) disables this check entirely.
    outlier_zscore_threshold: float | None = None
    #: Explicit list of columns to apply ``outlier_zscore_threshold`` to (no
    #: effect if that's None). Deliberately opt-in per-column rather than
    #: "all numeric columns": a blanket z-score check false-positives heavily
    #: on zero-/mode-inflated ordinal/Likert-style columns common in survey
    #: data (e.g. a 0-3 severity scale where 0 is the overwhelming majority --
    #: confirmed empirically, legitimate 2s/3s got flagged as "outliers" with
    #: z-scores >10), so only list columns confirmed to have genuine
    #: sentinel/corrupted values, not just a skewed distribution.
    outlier_columns: list = dataclasses.field(default_factory=list)

    #: Data-readiness check run before imputation (see DataReadinessConfig).
    readiness: DataReadinessConfig = dataclasses.field(default_factory=DataReadinessConfig)

    #: Patient-level three-way split, as approximate shares of rows: whole
    #: patients are assigned while the folds balance encounter counts. ``train`` fits the imputer and the HPO
    #: candidates, ``tuning`` scores the candidates, and ``holdout`` is touched
    #: only by evaluation. Final models are refitted on train + tuning. The
    #: three shares must sum to 1 and be multiples of 1/k for some k <= 20,
    #: because the split takes whole folds of
    #: :class:`sklearn.model_selection.StratifiedGroupKFold` with k folds
    #: (0.6/0.2/0.2 uses 5 folds). ``tuning_fraction`` may be 0 without HPO.
    train_fraction: float = 0.6
    tuning_fraction: float = 0.2
    holdout_fraction: float = 0.2
    #: Columns whose joint distribution the split keeps balanced, most
    #: important first (put the target first). None stratifies on the target
    #: alone; an empty list turns stratification off. Missing values form
    #: their own stratum. A joint stratum with fewer patients than folds is
    #: merged into the stratum of the first column alone.
    stratify_columns: list | None = None
    #: Optional bin edges per ``stratify_columns`` entry (null for none), e.g.
    #: ``[null, null, [30, 60]]`` bins age into <30, 30-60 and >=60.
    stratify_bins: list | None = None

    #: Where cached/derived CSVs (raw, imputed, train/test splits) are written.
    data_dir: str = "data/dataset"
    #: Subfolder of ``data_dir`` where a UCI download is cached.
    raw_cache_subdir: str = "raw"


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RefiDiffConfig:
    """Hyperparameters for the RefiDiff imputation backend (arXiv:2505.14451).

    Only used when ``ImputationConfig.method == "refidiff"``. Requires the
    `refidiff` extra (`uv sync --extra refidiff`); see
    synthdata/imputation/refidiff_backend.py for the ported algorithm.
    """

    #: Denoiser hidden width (diamond up/down-sampling network width).
    hidden_dim: int = 32
    #: Max training epochs (early stopping usually halts well before this).
    epochs: int = 10001
    #: Stop training if val loss hasn't improved for this many epochs.
    early_stopping_patience: int = 500
    #: Training mini-batch size (rows).
    batch_size: int = 8192
    #: Number of reverse-diffusion (EDM/VE-SDE) sampling steps.
    num_steps: int = 50
    #: Number of independent reverse-diffusion trajectories averaged together.
    num_trials: int = 10
    #: "auto" (use mamba-ssm if importable, else fall back to the MLP
    #: denoiser), "mamba" (require mamba-ssm, error if unavailable), or "mlp"
    #: (always use the plain residual-MLP denoiser, e.g. for CPU-only runs).
    denoiser: str = "auto"
    #: Save a training checkpoint every N epochs so an interrupted run
    #: (shared-GPU preemption/OOM) can resume instead of retraining from
    #: scratch.
    checkpoint_every: int = 1000
    #: Number of CatBoost boosting rounds used during each categorical
    #: warm-up/polishing refinement fit. ``100`` is the established practical
    #: default; the upstream RefiDiff reference uses CatBoost's default
    #: budget (normally 1000), which should be selected explicitly for a
    #: reproduction profile.
    catboost_warmup_iterations: int = 100
    #: How binary categorical codes that do not map to an observed category
    #: are repaired. ``clip`` preserves the historical local port behavior;
    #: ``nearest_valid`` projects to the valid binary code with minimum Hamming
    #: distance (ties resolve to the lower category index); ``error`` aborts
    #: rather than silently repairing, for strict diagnostic comparisons.
    categorical_decode_policy: str = "clip"


IMPUTATION_METHODS = ("miceforest", "missforest", "simple", "tabimpute", "refidiff")


@dataclasses.dataclass
class MiceForestConfig:
    """Settings for ``imputation.method: miceforest`` (MICE with LightGBM and mean matching).

    The defaults are miceforest's own (48-tree LightGBM random forests per
    column) plus 5 rounds, the usual MICE choice (van Buuren 2018, section 6.5).
    """

    #: Imputation rounds over all incomplete columns.
    iterations: int = 5
    #: Each filled value is copied from one of this many observed rows whose
    #: predictions are closest (predictive mean matching). 0 turns matching
    #: off and keeps the raw prediction, which shrinks toward the mean.
    mean_match_candidates: int = 5
    #: LightGBM threads; 0 uses every core.
    num_threads: int = 0


@dataclasses.dataclass
class MissForestConfig:
    """Settings for ``imputation.method: missforest`` (scikit-learn ``IterativeImputer``).

    Stekhoven & Buehlmann's MissForest uses 100 trees and at most 10 rounds;
    the smaller defaults keep a 20k x 400 table in minutes on a CPU, and the
    rounds stop early once imputations stop changing.
    """

    #: Trees per random forest.
    n_estimators: int = 50
    #: Maximum imputation rounds over all incomplete columns.
    max_iter: int = 5
    #: Predict each column from only this many most-correlated other columns
    #: (``None`` = all of them); lowers run time on very wide tables.
    n_nearest_features: int | None = None


@dataclasses.dataclass
class MissingIndicatorConfig:
    """Binary ``<column>__missing`` features so generators learn missingness.

    Indicators come from the raw data (1 where the value is missing), so both
    imputation phases see the same ones. Synthetic values whose indicator is 1
    are blanked again in the released copy of each synthetic dataset.
    """

    #: Add indicators. Turning this off makes generators see only imputed
    #: values, so synthetic data cannot reproduce the missingness pattern.
    enabled: bool = True
    #: Columns missing in at least this share of the train rows outside the
    #: tuning split get an indicator; rarer missingness gets none.
    min_missing_fraction: float = 0.05
    #: Write ``released/<model>.csv`` with values blanked where the synthetic
    #: indicator is 1, the indicator columns dropped and the labels of
    #: ordinal columns in place of their codes. False writes no such copy
    #: (except for the differentially private models, which always have one).
    remask_synthetic: bool = True
    #: Columns missing in at least this share of those rows keep only their
    #: indicator: their values are neither imputed nor generated, and the
    #: released copy fills "recorded" synthetic rows by CART leaf sampling
    #: fitted on observed train values (synthpop's two-step method).
    #: ``null`` turns this off, so every column is imputed and generated.
    indicator_only_fraction: float | None = 0.8
    #: Columns to keep imputing and generating whatever their missingness.
    #: The target, stratification and role columns are always kept.
    keep_values_columns: list = dataclasses.field(default_factory=list)
    #: Columns that go missing together (a form not given, skip logic) and
    #: share one ``<block>__missing`` flag, 1 where every column of the block
    #: is missing; the released copy blanks the whole block there. Columns
    #: still get their own flag for gaps outside whole-block rows when those
    #: reach ``min_missing_fraction``. ``{name: [columns]}``, ``"auto"`` (found
    #: by ``synthdata.missing_blocks.find_blocks`` on the indicator-fit rows,
    #: named ``block_1``, ...; see ``missing_blocks.csv``) or ``{}`` (off).
    #: Indicator-only columns cannot be in a block.
    blocks: dict | str = dataclasses.field(default_factory=dict)
    #: Auto blocks group columns whose missing rows overlap by at least this
    #: Jaccard similarity (on average over pairs). Also used by the
    #: ``missing_blocks.csv`` report.
    block_min_jaccard: float = 0.9


@dataclasses.dataclass
class RefiDiffBenchmarkHPOConfig:
    """Narrow, staged search space for masked-cell RefiDiff validation.

    Exploratory and not used by the main pipeline; each list is the set of
    values the search may pick for the matching :class:`RefiDiffConfig` field.
    """

    #: Run an Optuna search instead of one fixed-parameter benchmark.
    enabled: bool = False
    #: Trials per study.
    n_trials: int = 12
    #: Wall-clock limit per study in seconds (None = no limit).
    timeout_seconds: int | None = None
    hidden_dims: list = dataclasses.field(default_factory=lambda: [16, 32, 64])
    num_steps: list = dataclasses.field(default_factory=lambda: [10, 25, 50])
    num_trials: list = dataclasses.field(default_factory=lambda: [1, 3, 5])
    epochs: list = dataclasses.field(default_factory=lambda: [1000, 3000])
    early_stopping_patience: list = dataclasses.field(default_factory=lambda: [100, 250])


@dataclasses.dataclass
class RefiDiffBenchmarkConfig:
    """Append-only masked-cell validation for RefiDiff candidates.

    Benchmarking is deliberately separate from ordinary imputation caching:
    it creates artificial masks only in the training split and writes studies
    beneath ``output/<dataset>/imputation/data_v_<version>/benchmark_<study-id>/``.
    Exploratory and not validated end to end; run only through the separate
    ``synthdata-imputation-benchmark`` command, never by the main pipeline.
    """

    #: Must be True for ``synthdata-imputation-benchmark`` to run.
    enabled: bool = False
    #: Root folder for benchmark studies.
    output_dir: str = "output/dataset/imputation"
    #: Share of observed training cells in each scored column that is hidden.
    mask_fraction: float = 0.3
    #: Independent random masks per study (results are averaged over them).
    n_masks: int = 3
    #: Missingness mechanisms to simulate: "mcar", "mar" and/or "mnar".
    mechanisms: list = dataclasses.field(default_factory=lambda: ["mcar"])
    #: Optional feature columns eligible for artificial masking/scoring. All
    #: feature columns remain visible to the imputer as context. ``None`` uses
    #: every non-sensitive feature; a small explicit panel is appropriate for
    #: an affordable screening study on a very wide dataset.
    score_columns: list | None = None
    #: Optional search over RefiDiff settings (see above).
    hpo: RefiDiffBenchmarkHPOConfig = dataclasses.field(default_factory=RefiDiffBenchmarkHPOConfig)


@dataclasses.dataclass
class ImputationConfig:
    """How missing feature values are filled before generation.

    The target is never imputed. Imputers are fitted on training rows only,
    so no information from the tuning or holdout rows leaks into the fill.
    """

    #: Run imputation. When False, generators that cannot handle missing
    #: values will fail; keep it on unless the data has no missing values.
    enabled: bool = True
    #: "miceforest" (default; MICE with LightGBM forests and predictive mean
    #: matching, so filled values follow the observed distribution),
    #: "missforest" (iterative random-forest imputation; fills conditional
    #: means, which shrink toward the middle and the mode), "simple"
    #: (median for continuous columns, most frequent value for categorical
    #: ones; fast, used by CI), "tabimpute" (TabPFN-based; does not work with
    #: the installed TabPFN version, so a run with it stops) or "refidiff"
    #: (predictive+diffusion hybrid -- see synthdata/imputation/refidiff_backend.py).
    #: Every method is fitted twice: on train minus tuning for HPO, then on
    #: all of train for the final models and the holdout.
    method: str = "miceforest"
    #: "auto" | "cpu" | "cuda" | "mps"
    device: str = "auto"
    #: Optional per-column rounding precision (decimal places) for imputed values.
    #: Only the cells the imputer filled are rounded; recorded values are kept
    #: as recorded.
    round_rules: dict = dataclasses.field(default_factory=dict)
    #: If True (default, matches the hepatitis notebook), the imputed values of
    #: feature columns not listed in round_rules are rounded to the nearest
    #: integer. Recorded values are never rounded; a column whose recorded
    #: values have decimals gets a warning, because whole-number fills next to
    #: them are rarely wanted. Set to False for datasets with genuinely
    #: continuous features that shouldn't be integer-snapped.
    round_to_int_default: bool = True
    #: Which columns miceforest and missforest fit a model for.
    #: "all" (default): every feature column, also those without a gap in the
    #: rows the imputer is fitted on, so one imputer fills the training rows
    #: and the tuning or holdout rows whatever gaps those have. Costs time and
    #: memory in proportion to the number of columns (on the simulated
    #: clinical dataset 1.25 times the time and 1.4 times the memory of
    #: "needed").
    #: "needed": only the columns with a gap in the fit rows, which is each
    #: library's behaviour on a table imputed by itself. When the rows the
    #: imputer is applied to have a gap or an unseen category in another
    #: column, a second imputer is fitted on the same rows with the same
    #: settings and seed plus the missing models (miceforest) or a model for
    #: every column (missforest), and fills those rows only. No extra cost
    #: when that does not happen, up to twice the time (miceforest) when it
    #: does; the applied rows are then filled by a sibling of the imputer
    #: that filled the training rows.
    #: With either value, no tuning or holdout row changes a training fill.
    #: The two give different (equally valid) fills, so changing it needs a
    #: new experiment id. Ignored by the other methods.
    model_columns: str = "all"
    #: Reuse previously cached imputed CSVs if present *and* still valid: validity
    #: is determined by comparing a hash of the resolved schema/config fields
    #: (categorical roles, ordinal orders, method, model_columns, round_rules,
    #: round_to_int_default, the method's own params) and exact source/full/train/test
    #: fingerprints against the sidecar ``.imputation_cache_key.json`` written
    #: alongside the cached CSVs. Editing e.g. ``data.nominal_columns``/
    #: ``data.ordinal_columns`` or refreshing source/split membership therefore
    #: retrains instead of silently reusing stale imputed data (see
    #: synthdata.imputation.pipeline.run_imputation).
    cache: bool = True
    #: Fractional margin used when validating imputed continuous values fall within range.
    validation_margin: float = 0.2
    #: Warn when a column's imputed values differ between the two fits by more
    #: than this (see ``imputation_drift.csv``).
    drift_warn_threshold: float = 0.1
    #: Only used when method == "miceforest".
    miceforest: MiceForestConfig = dataclasses.field(default_factory=MiceForestConfig)
    #: Only used when method == "missforest".
    missforest: MissForestConfig = dataclasses.field(default_factory=MissForestConfig)
    #: ``<column>__missing`` indicator features (see MissingIndicatorConfig).
    missing_indicators: MissingIndicatorConfig = dataclasses.field(
        default_factory=MissingIndicatorConfig
    )
    #: Only used when method == "refidiff".
    refidiff: RefiDiffConfig = dataclasses.field(default_factory=RefiDiffConfig)
    #: Optional train-only artificial-masking benchmark/HPO for RefiDiff
    #: (exploratory; used only by ``synthdata-imputation-benchmark``).
    benchmark: RefiDiffBenchmarkConfig = dataclasses.field(default_factory=RefiDiffBenchmarkConfig)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SynthcityModelsConfig:
    """Generators from the synthcity library."""

    #: Train synthcity generators at all.
    enabled: bool = True
    #: synthcity plugin names to train: "ctgan", "tvae", "rtvae", "adsgan",
    #: "pategan" (differentially private GAN), "ddpm" and "arf".
    #: DDPM scales poorly to hundreds of columns. It is left out by default:
    #: on the wide simulated data it still learns the columns independently
    #: (correlation and MI errors equal the independent-marginals baseline);
    #: add "ddpm" to try it. CDTD (``generation.cdtd``) is the diffusion model
    #: to use instead. PATE-GAN is left out by default too: its output
    #: collapses (a single value per column, or columns left blank) until that
    #: is fixed.
    names: list = dataclasses.field(
        default_factory=lambda: [
            "ctgan",
            "tvae",
            "adsgan",
            "rtvae",
            "arf",
        ]
    )


@dataclasses.dataclass
class TabPFNConfig:
    """TabPFN unsupervised generation (needs a ``TABPFN_TOKEN`` in ``.env`` to
    download its weights)."""

    #: Train TabPFN generators at all.
    enabled: bool = True
    #: "standard" (features only, label assigned post-hoc) and/or
    #: "custom" (features + target modeled jointly).
    variants: list = dataclasses.field(default_factory=lambda: ["standard", "custom"])
    #: Which train split(s) to fit on: "raw" (original data, pre-imputation --
    #: TabPFN handles missing values natively) and/or "imputed" (same imputed
    #: split used by every other model). Include both to compare how TabPFN
    #: performs with vs. without imputation; imputed-variant outputs are
    #: cached as e.g. "tabpfn_standard_imputed", raw ones as "tabpfn_standard_raw".
    data_variants: list = dataclasses.field(default_factory=lambda: ["raw"])
    #: TabPFN weights to load ("v2", "v2.5", "v2.6", "v3", "v3.5"). Pinned so a
    #: tabpfn upgrade cannot change the model silently. Each version has its
    #: own non-commercial license to accept on ux.priorlabs.ai (see the user
    #: manual).
    model_version: str = "v3.5"


@dataclasses.dataclass
class TabularARGNConfig:
    """MOSTLY AI's TabularARGN (``mostlyai-engine``), run in its own environment.

    mostlyai-engine's torch and psutil pins clash with this repo's, so it is
    installed separately (``uv sync --project envs/tabularargn``) and run as a
    subprocess; see ``synthdata/generation/tabularargn_backend.py``. It fits on
    the imputed train split, like the synthcity models. No HPO: the library
    stops training early on its own validation split.
    """

    #: On by default (among the strongest models on the simulated clinical
    #: data); the environment above is installed on first use.
    enabled: bool = True
    #: The environment's folder (relative paths are from the repo root).
    env_dir: str = "envs/tabularargn"
    #: Arguments for ``TabularARGN()`` (e.g. ``model: MOSTLY_AI/Large``,
    #: ``max_epochs``, ``max_training_time`` in minutes). Value protection is
    #: off by default: mostlyai-engine 2.7.3 (tested before the pin moved to
    #: 2.6.2) still writes its ``_RARE_`` token
    #: with ``rare_category_replacement_method: sample``, and that token is not
    #: a value of the column, so the run stops (see docs/verification.md).
    params: dict = dataclasses.field(default_factory=lambda: {"value_protection": False})
    #: Arguments for ``TabularARGN.sample()``. With value protection turned on,
    #: ``sample`` is meant to draw a common category in place of a rare one
    #: instead of the ``_RARE_`` token.
    sample_params: dict = dataclasses.field(
        default_factory=lambda: {"rare_category_replacement_method": "sample"}
    )


@dataclasses.dataclass
class CDTDConfig:
    """CDTD (Mueller, Gruber & Fok, ICLR 2025), run in its own environment.

    The authors' ``cdtd_simple`` code is the submodule ``submodules/cdtd_simple``;
    it needs Python 3.13 and a newer torch, so it is installed separately
    (``uv sync --project envs/cdtd``) and run as a subprocess; see
    ``synthdata/generation/cdtd_backend.py``. It fits on the imputed train
    split, like the synthcity models. No HPO.

    Warning: with the default training length it can memorize a small table.
    On the diabetes example it leaked far more than any other generator; read
    the warning in the user manual ("Generators") before sharing its data.
    """

    #: On by default (among the strongest models on the simulated clinical
    #: data, but read the leakage warning above first); the environment above
    #: is installed on first use.
    enabled: bool = True
    #: The environment's folder (relative paths are from the repo root).
    env_dir: str = "envs/cdtd"
    #: The cdtd_simple checkout.
    source_dir: str = "submodules/cdtd_simple"
    #: Arguments for ``CDTD()`` (e.g. ``mlp_n_units``, ``cat_emb_dim``). Empty
    #: keeps the authors' defaults.
    params: dict = dataclasses.field(default_factory=dict)
    #: Arguments for ``CDTD.fit()``: ``num_steps_train`` (default 30000),
    #: ``num_steps_warmup`` (1000), ``batch_size`` (4096, capped at the train
    #: rows), ``lr`` (1e-3). The default length leaked on a small table (see the
    #: warning above).
    fit_params: dict = dataclasses.field(default_factory=dict)
    #: Arguments for ``CDTD.sample()``: ``num_steps`` (default 200), ``batch_size``.
    sample_params: dict = dataclasses.field(default_factory=dict)
    #: CDTD cannot condition on the label, so for class quotas one fit draws
    #: this many times the rows needed and the quotas are filled from them.
    pool_factor: float = 3.0


@dataclasses.dataclass
class HPOConstraintsConfig:
    """Lenient sanity screens for HPO trials, passed to Optuna as constraints.

    A trial that fails a screen keeps its objective value but is marked
    infeasible, so it can't be chosen as best and the sampler learns to avoid
    its region (constrained TPE). ``null`` turns a screen off.
    With ``enforce: false`` every screen is still measured and logged on each
    trial (and in the evaluation's ``checks.csv``), but no trial is marked
    infeasible for failing one.
    """

    #: Hold trials to the screens below. False: measure and log them only, so
    #: the best objective value wins whatever its screens say, and a search
    #: never falls back to the untuned defaults for want of a passing trial.
    enforce: bool = True

    #: Copies: the share of synthetic rows that exactly match a search-train
    #: row may exceed the same share for the real tuning rows by at most this.
    copy_margin: float | None = 0.02
    #: Mode collapse: for every categorical column, the share of its train
    #: categories with at least 1% frequency that the synthetic data contains.
    #: Every target class must also be present.
    #: The minimum over all categorical columns, so one rare level anywhere
    #: fails the trial; the protected screens below hold the fairness-relevant
    #: columns to a stricter standard.
    min_category_coverage: float | None = 0.8
    #: Implausible values: the share of numeric values outside the train
    #: [min, max] range may exceed the same share for the real tuning rows by
    #: at most this.
    max_out_of_range: float | None = 0.01
    #: Class shortfall (with ``generation.match_class_prior``): the total
    #: variation distance between the candidate's class shares and the
    #: search-train shares may be at most this. Candidates are drawn to those
    #: shares, so a gap means a class fell short of its quota.
    max_class_share_gap: float | None = 0.02
    #: Protected groups present: for every ``data.protected_columns`` column,
    #: the share of its groups (at least 1% frequency in train; numeric
    #: columns in ``data.protected_bins``, or train quartiles without them)
    #: the synthetic data contains.
    min_protected_coverage: float | None = 1.0
    #: Protected groups in proportion: the largest total variation distance,
    #: over the protected columns, between the synthetic and search-train
    #: group shares may exceed that of as many real tuning rows by at most this.
    max_protected_share_gap: float | None = 0.1
    #: Memorization: the share of synthetic rows nearer to a search-train row
    #: than to any tuning row, against a search-train sample as large as the
    #: tuning split (0.5 = no memorization; Platzer & Reutterer, 2021).
    max_dcr_closer_to_train: float | None = 0.6


@dataclasses.dataclass
class HPOConfig:
    """Optuna hyperparameter search, one study per model.

    Every trial fits on train minus tuning and is scored on the tuning split;
    the final model is refitted with the best parameters on all of train.
    Studies are stored on disk, so an interrupted search resumes. On a resume
    only the budgets and paths may differ (``n_trials``, ``timeout_seconds``,
    their per-model versions, ``stage_time_limit_hours``, ``storage``,
    ``best_params_path``, ``enabled``); a change to any other key stops the
    rerun, since old and new trials would not be comparable (see
    ``synthdata.generation.record``).
    """

    #: Run the search. When False, models train with their library defaults.
    enabled: bool = True
    #: What a trial optimizes, scored on the tuning split by a fixed XGBoost
    #: trained on the synthetic rows (train on synthetic, test on real):
    #: "tstr_macro_auprc", "tstr_macro_auroc", "tstr_macro_f1", "tstr_kappa"
    #: (Cohen's kappa, quadratic-weighted for an ordinal target); all are
    #: logged on every trial. The XGBoost weights rows by inverse class frequency, as
    #: in every predictive fit of the pipeline.
    #: "auto" (default) picks one of ``objective_candidates`` per model by a
    #: fixed rule (see ``synthdata.generation.hpo.choose_objective``): drop
    #: candidates whose real-data headroom over chance is under
    #: ``min_headroom_z`` bootstrap standard errors, then take the one whose
    #: scores across the random start-up trials vary most beyond their noise.
    #: "synthcity_composite": the older average of ``metric_config``.
    objective: str = "auto"
    #: Candidates of ``objective: auto``, in order of preference (ties go to
    #: the first).
    objective_candidates: list = dataclasses.field(
        default_factory=lambda: [
            "tstr_macro_auprc",
            "tstr_macro_auroc",
            "tstr_macro_f1",
        ]
    )
    #: Headroom a candidate needs: (TRTR - chance) / bootstrap SE of TRTR.
    #: A fixed objective under it only gets a warning, unless
    #: ``skip_without_headroom`` skips the search.
    min_headroom_z: float = 2.0
    #: Skip a model's search when tuning has nothing to gain, judged with
    #: ``min_headroom_z`` (see docs/verification.md, "HPO headroom gate"):
    #: (1) no objective the search could optimize has headroom over chance on
    #: the real data, or (2) the library defaults (the first, enqueued trial)
    #: are already within ``min_headroom_z`` paired bootstrap SEs of the
    #: real-data ceiling (TRTR) on every such objective. The untuned model
    #: then stands for the tuned one (no ``<model>_hpo`` fit) and the reason is
    #: logged and stored on the study. Needs ``enqueue_defaults`` for (2).
    skip_without_headroom: bool = True
    #: XGBoost seeds averaged per TSTR score. The classifier is deterministic
    #: (no row or column subsampling), so more seeds only repeat the fit.
    tstr_seeds: int = 1
    #: Bootstrap resamples of the tuning rows behind each score's standard
    #: error (logged as ``tstr_boot_se``; used by ``objective: auto`` and
    #: ``min_delta``). 0 = off.
    n_bootstrap: int = 200
    #: Log cheap fidelity scores on every trial (marginal distance, pairwise
    #: association difference, detection AUC against the tuning rows), so a
    #: composite objective can be compared afterwards without a new run
    #: (``scripts/hpo_analysis.py compare``). Never part of the objective.
    log_fidelity: bool = True
    #: Sanity screens a trial must pass to be chosen (see HPOConstraintsConfig).
    constraints: HPOConstraintsConfig = dataclasses.field(default_factory=HPOConstraintsConfig)
    #: Trials and wall-clock seconds per study, for models not listed in the
    #: per-model budgets below.
    n_trials: int = 10
    #: None = no time limit.
    timeout_seconds: int | None = 300
    #: Trials per model (keys: synthcity plugin names). 0 skips the search; the model keeps its defaults.
    n_trials_per_model: dict = dataclasses.field(default_factory=dict)
    #: Seconds per model study; set from a profiling run as trials x measured
    #: trial time x 1.5, so one slow model can't use up another's budget.
    timeout_seconds_per_model: dict = dataclasses.field(default_factory=dict)
    #: Wall-clock hours for the whole generation stage, counted from its start
    #: (None = no limit). Every model's search stops starting trials early
    #: enough to leave time for the refits of its top trials (``refit_top_k``
    #: x ``refit_seeds``, each counted as its longest trial) and its tuned fit
    #: and replicates (counted as long as its untuned fits), so the stage
    #: ends near this limit with every model finished. Imputation and
    #: evaluation are not included: on a cluster, set it to the job's time
    #: limit minus the time those take. Per-model timeouts still apply.
    stage_time_limit_hours: float | None = None
    #: Training length searched per model as ``[low, high, step]`` (synthcity
    #: ``n_iter`` epochs, ARF ``max_iters`` adversarial rounds). Unlisted models use their library's own range
    #: (``EPOCH_RANGE_DEFAULTS`` where the library has none).
    #: The top is the limit for every fit of the model: the search, the tuned
    #: fit and the untuned (default) model, which trains for the library
    #: default when that is shorter and for the top when it is longer, with
    #: the search on or off. ``high`` must be ``low`` plus whole steps, so
    #: that the search can reach the limit the untuned model gets.
    epoch_ranges: dict = dataclasses.field(default_factory=dict)
    #: "median": Optuna's MedianPruner stops a trial whose intermediate score
    #: (synthcity's GAN detection metric) falls below the median of earlier
    #: trials at the same step. null (default) = off: on the sim run that
    #: score sat at 1.000 for every GAN trial, did not predict the objective,
    #: and never checked the shortest trials, which biased the search to them.
    pruner: str | None = None
    #: Trials that finish before pruning starts, and intermediate scores a
    #: trial reports before it can be pruned (1: from its first check on).
    pruner_startup_trials: int = 5
    #: See above.
    pruner_warmup_steps: int = 1
    #: Random start-up trials before TPE models the results (Optuna's default).
    n_startup_trials: int = 10
    #: Multivariate TPE (with ``group``): models interactions between
    #: hyperparameters, such as learning rate and batch size.
    multivariate: bool = True
    #: Stop a study once this many finished trials in a row failed to improve
    #: the best feasible value by more than ``min_delta``. The first
    #: ``n_startup_trials`` trials set the value to beat but don't count, so
    #: TPE always gets ``patience`` trials of its own. null = off; timeouts
    #: stay as caps.
    patience: int | None = 10
    #: Improvement that resets ``patience``. null = the median bootstrap
    #: standard error of the objective over the trials so far.
    min_delta: float | None = None
    #: Enqueue the library's default hyperparameters as the first trial (the
    #: values inside the searched space), so the search starts from them.
    enqueue_defaults: bool = True
    #: Warm start from an earlier run's studies on similar data: the top
    #: ``top_k`` feasible trials of the study with the same name in the Optuna
    #: storage ``storage`` (a path or URL), ranked by the logged ``metric``,
    #: are enqueued first. null storage = off.
    warm_start: dict = dataclasses.field(
        default_factory=lambda: {"storage": None, "top_k": 3, "metric": "tstr_macro_auprc"}
    )
    #: Per model (synthcity plugin names), the hyperparameters to search;
    #: the rest stay at the library default, with the training length capped
    #: at the top of ``epoch_ranges``, in the search and in the final fit (the
    #: held values are saved with the best params). Unlisted models search
    #: their whole space. ``scripts/hpo_analysis.py importance`` shows which
    #: matter.
    search_params: dict = dataclasses.field(default_factory=dict)
    #: Before taking the best trial, refit the ``refit_top_k`` best feasible
    #: trials with ``refit_seeds`` new seeds each and pick the best mean: the
    #: best of many noisy trials is biased upward (the winner's curse).
    #: 0 seeds = off.
    refit_top_k: int = 3
    #: See above.
    refit_seeds: int = 2
    #: Metrics of the "synthcity_composite" objective, oriented to "higher is
    #: better" and averaged. Unused by the TSTR objectives.
    metric_config: dict = dataclasses.field(
        default_factory=lambda: {
            "stats": [
                "prdc",
                "alpha_precision",
                "wasserstein_dist",
                "inv_kl_divergence",
            ],
            "sanity": ["nearest_syn_neighbor_distance"],
            "performance": ["xgb"],
            # DOMIAS is deferred from HPO until its high-dimensional KDE
            # failure modes have a separately validated treatment.
            "privacy": ["identifiability_score"],
        }
    )
    #: Optuna storage URL, e.g. "sqlite:///output/dataset/optuna_studies.db".
    #: If None, a default sqlite file under the generation output dir is used.
    storage: str | None = None
    #: Where best-params-per-model are cached as JSON. If None, defaults under output_dir.
    #: A file you point to yourself is used as it is: the generation record
    #: only vouches for the default file in the experiment folder.
    best_params_path: str | None = None
    #: Override n_iter for the final "optimized" build of iterative models (None = no override).
    #: It may not exceed the top of a model's ``epoch_ranges`` entry; for a
    #: model without one, it is the config's only word on the length and wins.
    #: A search without a passing trial gives no tuned model, with or without it.
    final_n_iter_override: int | None = None


#: Arguments the DP mechanisms run with unless ``generation.dp.mst_params`` or
#: ``aim_params`` say otherwise. They are the papers' budget splits, not
#: OpenDP's defaults (0.5 / 0.9 for both). MST: a third of the budget each for
#: the one-way marginals, for choosing the pairs and for measuring them
#: (arXiv 2108.04978). AIM: with T = 16 d rounds and 90% of each round spent
#: on measuring, the d one-way marginals take d * 0.9 / (16 d) = 0.05625 of
#: the budget (arXiv 2201.12677, Algorithm 1); 80 MB is the paper's model
#: size. ``queries: 2`` (pairs as candidates) is the default of the authors'
#: script; the paper's experiments also use three-way workloads, which
#: ``aim_params: {queries: 3}`` gives at a cost that grows with the cube of
#: the number of columns.
_DP_PARAM_KEYS = {
    "mst": {"oneway_split", "measure_split", "num_selections"},
    "aim": {"oneway_split", "measure_split", "queries", "max_size", "rounds"},
}
DP_MECHANISM_DEFAULTS: dict = {
    "mst": {"oneway_split": 1 / 3, "measure_split": 0.5},
    "aim": {"oneway_split": 0.05625, "measure_split": 0.9, "queries": 2, "max_size": 80.0},
}


@dataclasses.dataclass
class DPConfig:
    """Differentially private generators AIM and MST (OpenDP Library), in their own environment.

    Both measure noisy marginals of a discretised table and fit a graphical
    model to them (McKenna, Miklau & Sheldon 2021 for MST; McKenna, Mullins,
    Sheldon & Miklau, VLDB 2022 for AIM). The code is the OpenDP Library's
    ``opendp.extras.mbi`` (``dp.mbi.MST``, ``dp.mbi.AIM``), run in
    ``envs/opendp`` (``uv sync --project envs/opendp``); see
    ``synthdata/generation/dp_backend.py``. One dataset is made per mechanism
    and epsilon, named ``<mechanism>_eps<epsilon>`` (``mst_eps1``, ``aim_eps0p5``).

    Unlike every other generator these fit on the train rows before
    imputation, with "missing" as a level of each column (an imputer fitted
    on the private rows would break the guarantee), draw their classes from
    the noisy model instead of the real class shares, and are never tuned
    (a search on the private rows would spend privacy budget). OpenDP draws
    its noise from the operating system's secure source, which takes no
    seed, so two runs of the same settings give different datasets. What the
    guarantee covers and what it assumes is in docs/verification.md.
    """

    #: Off by default: the generators need the public domain in the schema.
    enabled: bool = False
    #: Which mechanisms to run: "mst", "aim" or both.
    mechanisms: list = dataclasses.field(default_factory=lambda: ["mst", "aim"])
    #: Privacy budgets; each gives its own dataset. Every dataset released
    #: from the same rows adds its epsilon to the total spent.
    epsilons: list = dataclasses.field(default_factory=lambda: [1.0])
    #: The delta of (epsilon, delta)-DP. 1e-9 is the authors' default; NIST SP
    #: 800-226 asks for well below 1 / (number of records) squared, and a run
    #: warns when it is not.
    delta: float = 1e-9
    #: Whose presence the guarantee hides. "patient": all rows of one patient
    #: (needs ``data.patient_id_column``; at most ``max_rows_per_patient`` of a
    #: patient's rows are used, drawn at random). "row": one row; with several
    #: rows per patient that protects a patient less than epsilon says.
    privacy_unit: str = "patient"
    #: Rows kept per patient under ``privacy_unit: patient``. With k rows the
    #: mechanism runs at 1/k-squared of the zCDP budget (group privacy), so 1
    #: gives the least noise per row and larger values use more rows at more
    #: noise. Patients with more than k rows count for less than they do in the
    #: train split, so the class shares the models learn differ from its own.
    max_rows_per_patient: int = 1
    #: "schema": levels and ranges come from the variable schema CSV (fields
    #: ``levels``, ``min``, ``max``, ``decimals``, ``nullable``; see
    #: ``synthdata/generation/dp_domain.py``). "data": read them from the train
    #: rows, which voids the guarantee and is recorded as such; for trying the
    #: generators out only.
    domain: str = "schema"
    #: The CSV that declares the domain (columns ``column``, ``levels``, ``min``,
    #: ``max``, ``decimals``, ``nullable``). None reads the fields from the
    #: variable schema file itself. A file of its own leaves the schema file,
    #: and with it the imputation cache and earlier experiments, untouched.
    domain_path: str | None = None
    #: Equal-width bins of a continuous column over its declared range. A
    #: modelling choice, not from the papers (they take discretised data):
    #: more bins keep more detail and spread the noise over more cells.
    n_bins: int = 16
    #: Arguments of OpenDP's ``dp.mbi.MST``, laid over ``DP_MECHANISM_DEFAULTS``:
    #: ``oneway_split`` (share of the budget for the one-way marginals),
    #: ``measure_split`` (share of the rest that measures the chosen pairs,
    #: the remainder chooses them) and ``num_selections``.
    mst_params: dict = dataclasses.field(default_factory=dict)
    #: Arguments of OpenDP's ``dp.mbi.AIM``, laid over ``DP_MECHANISM_DEFAULTS``:
    #: ``oneway_split``, ``measure_split``, ``queries`` (largest number of
    #: columns in a candidate marginal), ``max_size`` (megabytes of the
    #: graphical model) and ``rounds``.
    aim_params: dict = dataclasses.field(default_factory=dict)
    #: The environment's folder (relative paths are from the repo root).
    env_dir: str = "envs/opendp"

    def params_for(self, mechanism: str) -> dict:
        """The mechanism's arguments: the defaults with the configured ones laid over."""
        return {**DP_MECHANISM_DEFAULTS[mechanism], **getattr(self, f"{mechanism}_params")}

    def model_names(self) -> list[str]:
        """``<mechanism>_eps<epsilon>`` for every mechanism and epsilon, in config order."""
        return [
            f"{mechanism}_eps{format(float(eps), 'g').replace('.', 'p')}"
            for mechanism in self.mechanisms
            for eps in self.epsilons
        ]

    def validate(self) -> None:
        # YAML reads 1e-9 (no dot) as text: store numbers as numbers.
        try:
            self.epsilons = [float(e) for e in self.epsilons]
            self.delta = float(self.delta)
            self.max_rows_per_patient = int(self.max_rows_per_patient)
            self.n_bins = int(self.n_bins)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "generation.dp: epsilons, delta, max_rows_per_patient and n_bins must be numbers"
            ) from exc
        unknown = sorted(set(self.mechanisms) - {"mst", "aim"})
        if unknown:
            raise ValueError(f"generation.dp.mechanisms: unknown {unknown}; use mst and/or aim")
        if not self.epsilons or any(not float(e) > 0 for e in self.epsilons):
            raise ValueError("generation.dp.epsilons must be positive numbers")
        if len(set(self.model_names())) != len(self.model_names()):
            raise ValueError("generation.dp.epsilons or mechanisms hold a value twice")
        if not 0 < float(self.delta) < 1:
            raise ValueError("generation.dp.delta must be between 0 and 1")
        if self.privacy_unit not in ("patient", "row"):
            raise ValueError("generation.dp.privacy_unit must be patient or row")
        if int(self.max_rows_per_patient) < 1:
            raise ValueError("generation.dp.max_rows_per_patient must be at least 1")
        if self.domain not in ("schema", "data"):
            raise ValueError("generation.dp.domain must be schema or data")
        if int(self.n_bins) < 2:
            raise ValueError("generation.dp.n_bins must be at least 2")
        for mechanism, allowed in _DP_PARAM_KEYS.items():
            unknown = sorted(set(getattr(self, f"{mechanism}_params")) - allowed)
            if unknown:
                raise ValueError(
                    f"generation.dp.{mechanism}_params: unknown {unknown}; use {sorted(allowed)}"
                )


@dataclasses.dataclass
class GenerationConfig:
    """Which generators run, how many rows they produce, and their HPO."""

    #: The models to generate with, in one list: any of "ctgan", "tvae",
    #: "rtvae", "adsgan", "pategan", "ddpm", "arf", "tabpfn", "tabularargn",
    #: "cdtd", "mst" and "aim" (``synthdata-setup --list`` describes them).
    #: Models left out are off. The sections below keep each model's own
    #: settings; with this list set, they may not say otherwise which
    #: models run (``enabled``, ``synthcity.names``, ``dp.mechanisms``). None
    #: (the default) leaves the choice to those keys.
    models: list | None = None
    #: Synthetic rows produced per model (fewer if ``match_class_prior`` leaves
    #: a class short). None (the default) matches the real rows the model is
    #: fitted on: the train split for the final models, search-train for HPO
    #: candidates. Same-size synthetic data is the usual convention (synthpop),
    #: keeps TSTR comparable with the real-data ceiling, and adds no rows that
    #: carry no new signal but more chances to leak a memorized record. An
    #: integer fixes the count instead (e.g. to cap a slow generator); the
    #: ``baseline_train_copy`` reference then holds that many real train rows.
    n_samples: int | None = None
    #: Times each model is fitted and sampled, with seeds seed, seed+1, ...
    #: Replicates are saved as "<model>__rep1", "<model>__rep2", ... With 2 or more, the
    #: evaluation reports each score as a mean with a 95% confidence interval
    #: and flags models it cannot tell apart from the best. HPO runs once.
    n_replicates: int = 1
    #: Only locates experiments written before 0.46.0, whose generation tree is
    #: ``<output_dir>/data_v_<data.version>/exp_v_<experiment-id>/``. New
    #: experiments use the top-level ``output_dir`` (see :class:`Config`);
    #: setting that key derives this one.
    output_dir: str = "output/dataset/synthetic_data"
    #: Retrain models whose synthetic CSV already exists in this experiment
    #: (False reuses them, so a rerun only fills in what is missing). The
    #: earlier CSV is moved to ``superseded/<UTC time>/`` first, never deleted.
    #: Either way a rerun stops when the experiment's outputs were made from
    #: other data or settings (``generation_record.json``, see
    #: ``synthdata.generation.record``); this option does not override that.
    force_retrain: bool = False
    #: When a model's search, fit or sampling fails (for example out of GPU
    #: memory), log it, list it in ``generation_failures.json`` and go on with
    #: the other models, so evaluation still runs on every model that
    #: finished; the stage fails only if no synthetic dataset is left. False
    #: stops the run at the first failed model instead. A rerun of the same
    #: experiment redoes only the failed models (the others are cached).
    continue_on_model_failure: bool = True
    #: synthcity generators (see SynthcityModelsConfig).
    synthcity: SynthcityModelsConfig = dataclasses.field(default_factory=SynthcityModelsConfig)
    #: TabPFN generators (see TabPFNConfig).
    tabpfn: TabPFNConfig = dataclasses.field(default_factory=TabPFNConfig)
    #: TabularARGN generator (see TabularARGNConfig).
    tabularargn: TabularARGNConfig = dataclasses.field(default_factory=TabularARGNConfig)
    #: CDTD generator (see CDTDConfig).
    cdtd: CDTDConfig = dataclasses.field(default_factory=CDTDConfig)
    #: Differentially private generators AIM and MST (see DPConfig).
    dp: DPConfig = dataclasses.field(default_factory=DPConfig)
    #: Hyperparameter search (see HPOConfig).
    hpo: HPOConfig = dataclasses.field(default_factory=HPOConfig)
    #: Draw every synthetic dataset (and every HPO candidate) to the real train
    #: class shares of a categorical target: each class gets its share of
    #: ``n_samples`` rows, by conditional sampling where the model conditions
    #: on the label (ddpm) and rejection sampling otherwise, as SDV's
    #: conditional sampling does. Rows are never repeated; a class still short
    #: after 10 batches stays short and is recorded in ``diagnostics/class_sampling.csv``.
    #: Without it, a generator that over-produces minority classes raises
    #: macro-F1 without being more faithful.
    match_class_prior: bool = True

    def rows_for(self, n_real_rows: int) -> int:
        """Synthetic rows to draw for a model fitted on ``n_real_rows`` real rows."""
        return n_real_rows if self.n_samples is None else self.n_samples

    def enabled_generators(self) -> list[str]:
        """The generator families this config turns on (empty: nothing to generate)."""
        lists = _MODEL_LISTS | {"tabpfn": "data_variants"}
        return [
            name
            for name in _GENERATOR_SECTIONS
            if getattr(self, name).enabled
            # Switched on with an empty list, a section makes nothing.
            and (name not in lists or getattr(getattr(self, name), lists[name]))
        ]


#: The sections of ``generation`` that hold a generator, in run order.
_GENERATOR_SECTIONS = ("synthcity", "tabpfn", "tabularargn", "cdtd", "dp")

#: Sections with several models, and the key that lists the ones to run.
_MODEL_LISTS = {"synthcity": "names", "dp": "mechanisms"}


@dataclasses.dataclass(frozen=True)
class ModelInfo:
    """One name of ``generation.models``."""

    #: The section of ``generation`` with the model's settings.
    section: str
    description: str


#: Every name ``generation.models`` accepts, in run order.
GENERATOR_MODELS: dict[str, ModelInfo] = {
    "ctgan": ModelInfo("synthcity", "Conditional GAN"),
    "tvae": ModelInfo("synthcity", "Variational autoencoder"),
    "adsgan": ModelInfo("synthcity", "GAN with an identifiability penalty"),
    "rtvae": ModelInfo("synthcity", "Variational autoencoder robust to outliers"),
    "arf": ModelInfo("synthcity", "Adversarial random forests"),
    "pategan": ModelInfo("synthcity", "GAN trained by private teacher ensembles"),
    "ddpm": ModelInfo("synthcity", "Diffusion model (TabDDPM)"),
    "tabpfn": ModelInfo("tabpfn", "Pretrained tabular foundation model"),
    "tabularargn": ModelInfo("tabularargn", "Autoregressive network (MOSTLY AI)"),
    "cdtd": ModelInfo("cdtd", "Diffusion model for mixed-type data"),
    "mst": ModelInfo("dp", "Differentially private marginals, spanning tree"),
    "aim": ModelInfo("dp", "Differentially private marginals, adaptive"),
}

#: Models taken out of the pipeline, and why.
_REMOVED_MODELS = {
    "bayesian_network": "its search had nothing to tune, it does not scale to wide tables and it "
    "stops on a column that is constant in the train rows",
    "tabpfgen": "its output is near-copies of training rows",
}


def select_models(generation: GenerationConfig, names: list) -> None:
    """Turn on exactly the models ``names`` (of :data:`GENERATOR_MODELS`) in ``generation``."""
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"generation.models must be a list of model names, got {names!r}")
    for name in names:
        if name in _REMOVED_MODELS:
            raise ValueError(
                f"generation.models: {name!r} was removed from the pipeline "
                f"({_REMOVED_MODELS[name]}); take it out of the list"
            )
        if name not in GENERATOR_MODELS:
            close = difflib.get_close_matches(name.lower(), GENERATOR_MODELS, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(
                f"generation.models: unknown model {name!r}.{hint} Available: "
                f"{', '.join(GENERATOR_MODELS)}"
            )
    if len(set(names)) != len(names):
        raise ValueError(f"generation.models holds a model twice: {names}")
    generation.models = list(names)
    for section in _GENERATOR_SECTIONS:
        chosen = [name for name in names if GENERATOR_MODELS[name].section == section]
        settings = getattr(generation, section)
        settings.enabled = bool(chosen)
        if chosen and section in _MODEL_LISTS:
            setattr(settings, _MODEL_LISTS[section], chosen)


def _apply_model_list(generation: GenerationConfig, raw: dict) -> None:
    """Apply ``generation.models`` of a config file whose ``generation`` section is ``raw``."""
    if generation.models is None:
        return
    select_models(generation, generation.models)
    # The same choice said twice is fine: an experiment's config snapshot holds
    # the list and the switches it set.
    clashes = [
        f"generation.{section}.{key}"
        for section in _GENERATOR_SECTIONS
        for key in ("enabled", _MODEL_LISTS.get(section))
        if key in (raw.get(section) or {})
        and raw[section][key] != getattr(getattr(generation, section), key)
    ]
    if clashes:
        raise ValueError(
            f"generation.models says otherwise which models run; remove {', '.join(clashes)} "
            "(or generation.models)"
        )


#: Shown when no generator is enabled, so the run stops before any work.
NO_GENERATOR_MESSAGE = (
    "No generator is enabled in {path}, so generation would produce 0 synthetic datasets "
    "and evaluation would have nothing to score. List at least one model in "
    "generation.models (`synthdata-setup --list` shows the available ones)."
)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class FrameworkSelectionConfig:
    """Partial-selection controls for one evaluation framework.

    ``metrics`` (explicit metric names) takes precedence over ``categories``
    (fidelity/utility/... groupings) when both are given.
    """

    #: Run this framework's metrics at all.
    enabled: bool = True
    #: Metric types to run: any of "fidelity", "utility", "privacy",
    #: "fairness" (None = all). Fidelity holds the metrics that compare the
    #: synthetic data with real data as distributions (they were part of
    #: "utility" before 0.50.0, so a list with "utility" and without
    #: "fidelity" no longer runs them; loading such a config logs a warning).
    #: synthcity has no fairness metrics.
    categories: list | None = None
    #: Exact metric names to run (None = all in the selected categories); see
    #: synthdata/evaluation/catalog.py for the names.
    metrics: list | None = None


@dataclasses.dataclass
class LogDisparityConfig:
    """Log-disparity fairness metric: how much each protected subgroup's
    target distribution differs between real and synthetic data."""

    #: Defaults to data.protected_columns if left empty.
    protected_columns: list = dataclasses.field(default_factory=list)
    #: Readable labels for target values in the report, ``{value: label}``.
    target_map: dict | None = None
    #: Readable labels per protected column, aligned with
    #: ``protected_columns`` (null entries keep the raw values, or show the
    #: labels of an ordinal column). Keys of an ordinal column are its codes.
    protected_map: list | None = None
    #: Bin edges per protected column, aligned with ``protected_columns``
    #: (null = use the values as groups), e.g. ``[null, [0, 18, 30, 60, 200]]``.
    #: Leave null to use ``data.protected_bins``, which most configs should.
    protected_bins: list | None = None


#: What a privacy attack counts as one individual (see PrivacyAttacksConfig.unit).
PRIVACY_UNITS = ("patient", "row")

#: Anonymeter singling-out attack modes.
SINGLING_OUT_MODES = ("multivariate", "univariate")


@dataclasses.dataclass
class AnonymeterConfig:
    """Anonymeter attacks (Giomi et al., PoPETs 2023), each scored as attack
    success above that of the same attack on the test split, the control set."""

    #: Attack targets per attack (capped at the control-set size). The
    #: whole-record inference attack ignores it and attacks every target.
    n_attacks: int = 500
    #: "multivariate" (predicates over several columns; realistic for wide
    #: data) or "univariate" (one column at a time).
    singling_out_mode: str = "multivariate"
    #: Columns per multivariate singling-out predicate.
    singling_out_n_cols: int = 3
    #: Candidate predicates tried before singling out stops short of
    #: ``n_attacks`` (Anonymeter's own default, 10 million, can run for
    #: hours on data that is hard to single out). Stopping short logs a
    #: warning and can underestimate the risk.
    singling_out_max_attempts: int = 100_000
    #: Neighbours a linkability attack may match a target among.
    linkability_n_neighbors: int = 10
    #: Confidence level of the reported risk intervals.
    confidence_level: float = 0.95


@dataclasses.dataclass
class DomiasConfig:
    """DOMIAS membership attack (van Breugel et al., AISTATS 2023)."""

    #: Principal components the densities are estimated in. null (default):
    #: every component of the encoded test rows that carries variance, so no
    #: detail is dropped; constant and duplicated columns are left out
    #: because they make the density estimate singular. An integer keeps
    #: only the first n (see docs/verification.md).
    n_components: int | None = None


@dataclasses.dataclass
class PrivacyAttacksConfig:
    """Custom privacy metrics: Anonymeter attacks, the DOMIAS membership
    attack and holdout-referenced distance heuristics (DCR/NNDR; see
    synthdata.evaluation.privacy_attacks)."""

    #: "row" (default): every row is an individual, as each synthetic row is
    #: released as its own record. "patient": attacks target one encounter
    #: per patient and the distance membership check scores each patient by
    #: their closest encounter, so a frequent attender counts once.
    unit: str = "row"
    #: Anonymeter attack settings (see AnonymeterConfig).
    anonymeter: AnonymeterConfig = dataclasses.field(default_factory=AnonymeterConfig)
    #: DOMIAS settings (see DomiasConfig).
    domias: DomiasConfig = dataclasses.field(default_factory=DomiasConfig)


@dataclasses.dataclass
class BinaryTargetConfig:
    """Collapse a multi-class target into a binary (0/1) variable for a
    *second, separate* SynthEval pass, so metrics that require exactly 2
    target classes (auroc_diff, statistical_parity, equalized_odds,
    equal_opportunity) can run even when the real target has 3+ classes.

    This is evaluation-only: it never touches ``data.target_column``,
    generation, or any other metric's target -- the collapse is applied to
    disposable copies of the real/synthetic dataframes used only for this
    extra pass, replacing the target column's values in place (same column
    name, so it still gets excluded from the model's feature set exactly
    like the original target -- no leakage risk from the original,
    finer-grained labels lingering as a feature).

    ``positive_classes``/``negative_classes`` must together cover every
    observed value of the target column (fails loudly otherwise -- see
    :func:`synthdata.evaluation.syntheval_eval.build_binary_target_series`).
    """

    #: Required (and only used) when ``evaluation.class_averaging`` is "binary".
    enabled: bool = False
    #: Column to collapse; defaults to data.target_column if left None.
    column: str | None = None
    #: Original class values mapped to the binary "positive" (1) outcome.
    positive_classes: list = dataclasses.field(default_factory=list)
    #: Original class values mapped to the binary "negative"/reference (0) outcome.
    negative_classes: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ComputeConfig:
    """How many models run at once, in generation and in evaluation.

    Generation trains each synthcity model (untuned fit, HPO study, tuned fit,
    every replicate) in its own process; evaluation scores each synthetic
    dataset in its own process. Each model seeds itself, so results match a
    one-at-a-time run with the same threads per model. ``workers: "auto"``
    uses CPU cores // ``cores_per_worker``, capped by free memory, by
    ``max_workers`` and by the number of models.
    """

    #: Models processed at once: "auto" or a fixed number (1 = one at a time).
    workers: str | int = "auto"
    #: Upper limit on ``workers``.
    max_workers: int = 8
    #: CPU threads each model's process may use (torch, OpenMP, BLAS, joblib).
    cores_per_worker: int = 4
    #: RAM (GiB) kept free for the system and the main process.
    memory_reserve_gib: float = 16.0
    #: RAM (GiB) one model's process needs; None estimates it from the column count.
    memory_per_worker_gib: float | None = None
    #: GPU sharing while models train in parallel (synthdata.gpu_slots): each
    #: fit runs on the least busy GPU that has the memory its model needs
    #: (measured on the model's earlier fits; a share of the GPU before the
    #: first). "auto" sets no limit on the number of fits per GPU (sharing
    #: raised total speed in measurements); a number caps the fits per GPU,
    #: most remaining work first; 0/None keeps each model on one GPU,
    #: assigned round-robin, with no memory check.
    fits_per_gpu: str | int | None = "auto"
    #: Before generation, ``synthdata-run`` and ``synthdata-generate`` check
    #: that every enabled model can run, and install what is missing: the
    #: separate environment of a model that has one (TabularARGN, CDTD, MST and
    #: AIM) and its submodule, and TabPFN's weights. A problem stops the run at once. An environment
    #: that is already in place needs no internet access; ``synthdata-setup``
    #: installs them ahead of a run. False never installs or downloads
    #: anything; the checks still run.
    sync_envs: bool = True


#: The metric types: keys of ``evaluation.rank_weights`` and values of a
#: framework's ``categories``. The same tuple as
#: synthdata.evaluation.catalog.METRIC_TYPES, repeated here because importing
#: the evaluation package from this module would be circular (a unit test
#: keeps the two in step).
METRIC_TYPES = ("fidelity", "utility", "privacy", "fairness")

#: Values of ``evaluation.class_averaging``.
CLASS_AVERAGING = ("ovr_macro", "binary")

#: Reference rows ``evaluation.baselines`` may name; built by
#: synthdata.evaluation.baselines.
EVALUATION_BASELINES = ("train_copy", "marginals")

#: Default ``evaluation.primary_metrics``: the mixed-type correlation
#: difference against the holdout (fidelity), holdout TSTR macro AUPRC
#: (utility), the holdout distance
#: membership attack, Anonymeter linkability and Anonymeter inference by an
#: attacker who knows the whole record but the secret (privacy),
#: and the holdout demographic parity gap error (fairness). Reasons in
#: docs/verification.md ("Primary metric set").
DEFAULT_PRIMARY_METRICS = (
    "tstr_macro_auprc",
    "corr_mat_diff_holdout",
    "distance_mia_auc",
    "anonymeter_linkability_risk",
    "anonymeter_inference_full_record_risk",
    "demographic_parity_gap_error",
)


@dataclasses.dataclass
class RankingAgreementConfig:
    """Model-ranking agreement: whether a panel of predictive models ranks on
    each synthetic dataset as it does on the real data (see
    synthdata.evaluation.ranking_agreement). Reported, not part of the
    generator ranking. Needs a categorical target and a test split."""

    #: Fit the panel (16 fixed classifiers, class-balanced row weights, macro
    #: AUPRC) on the real training rows and on every dataset, twice per
    #: dataset: on all its rows (scored on the holdout) and on 80% of them
    #: (scored on the other 20%). The intervals use
    #: ``evaluation.ranking_bootstrap`` draws. false = skip the step.
    enabled: bool = True
    #: Real-against-real ceiling runs of each kind: the panel fitted on that
    #: many patient-bootstrap resamples of the real training rows (ceiling of
    #: the TSTR ranking) and on that many other 80/20 splits of them (ceiling
    #: of the synthetic-only ranking). Their agreement with the real ranking
    #: is what a synthetic dataset is compared against, and the limit of the
    #: two baseline checks in ``checks.csv``. More runs give a steadier
    #: ceiling at the cost of two panel fits each; they never filter or
    #: change a dataset's own values. 0 = no ceiling and no baseline checks.
    ceiling_resamples: int = 20
    #: Add TabPFN's classifier to the panel as a seventeenth model. Needs a
    #: ``TABPFN_TOKEN`` and, beyond about 1,000 rows, a GPU. TabPFN takes no row weights; its
    #: ``balance_probabilities`` option stands in for them (see
    #: docs/verification.md). Off by default so that the panel is the same
    #: on every machine unless the config says otherwise.
    tabpfn: bool = False
    #: Feature-importance agreement (synthdata.evaluation.feature_importance):
    #: do the panel's models rely on the same features when fitted on a
    #: synthetic dataset as when fitted on real rows? Permutation importance
    #: of every panel model (without TabPFN) on the real holdout, compared
    #: with a top-weighted measure. Reported, not part of the generator
    #: ranking. Needs ``enabled``. Its cost is one panel fit plus
    #: ``features x importance_repeats`` predictions of the holdout per panel
    #: model, for every dataset and for ``2 x importance_splits`` halves of
    #: the real rows: by far the longest part of the step on a wide table.
    #: false = skip it; nothing else changes.
    feature_importance: bool = True
    #: Times each feature is shuffled; the importance is the mean drop in
    #: score. More shuffles give steadier importances for more predictions.
    importance_repeats: int = 5
    #: Times the real rows are split into two halves that share no patient.
    #: The agreement of the two halves of a split is the real-against-real
    #: ceiling, and every dataset is compared with all the halves. More
    #: splits give a steadier ceiling and steadier values per dataset at the
    #: cost of two more panel importances each; they never filter or change
    #: what is measured.
    importance_splits: int = 5


@dataclasses.dataclass
class EvaluationConfig:
    #: Only locates experiments written before 0.46.0, whose evaluation tree is
    #: ``<output_dir>/data_v_<data.version>/exp_v_<experiment-id>/``. New
    #: experiments use the top-level ``output_dir`` (see :class:`Config`).
    output_dir: str = "output/dataset/evaluation"
    #: Restrict evaluation to a subset of generated model names (None = all found on disk).
    models: list | None = None
    #: Fixed reference rows scored alongside the generators so every run has
    #: the same anchors (see synthdata.evaluation.baselines): "train_copy"
    #: (real training rows: the fidelity and utility ceiling and privacy floor) and
    #: "marginals" (each column sampled independently: no joint structure).
    #: They are never recommended. Empty list = no baselines.
    baselines: list = dataclasses.field(default_factory=lambda: ["train_copy", "marginals"])
    #: Synthetic datasets made outside this experiment's generate stage, to
    #: score next to its own: ``{name: path}`` or ``{name: [path, path, ...]}``
    #: (several files = seed replicates of one model). Each file is a CSV with
    #: the columns of the training data, made from this experiment's train
    #: split (the pipeline cannot check that: a file made from other rows, or
    #: from the holdout, gives wrong scores). Use it for a dataset merged from
    #: several models' sets, or one produced by another tool. Such a dataset is
    #: labelled "external" in the report, its model card and
    #: ``dataset_sizes.csv``, and its SHA-256 is written to ``manifest.json``.
    #: A name must not repeat a generated model's or start with ``baseline_``.
    external_datasets: dict = dataclasses.field(default_factory=dict)
    #: Score every dataset on the reference number of rows
    #: (``generation.n_samples``, the train size by default): a dataset with
    #: more rows is replaced by a seeded random subsample of that size, drawn
    #: within each target class, before any metric runs. Many metrics move
    #: with the number of synthetic rows alone (docs/verification.md,
    #: "Synthetic sample size"), so without this a larger dataset is ranked on
    #: its size as much as on its quality. The scores then describe the
    #: subsample, not the full file. A smaller dataset made outside the
    #: pipeline cannot be brought to size: it is scored as supplied, left
    #: out of the ranking and written to ``unranked_datasets.csv`` (a short
    #: set the generate stage wrote stays ranked and is flagged). false scores every dataset as supplied
    #: and leaves the larger ones out of the ranking too.
    equalize_size: bool = True
    #: Target value SynthEval's fairness metrics treat as the positive outcome.
    #: Used only when the target itself has two classes.
    positive_class: Any = 1

    #: Metric selection per framework (see FrameworkSelectionConfig):
    #: synthcity's metrics, SynthEval's metrics, and this project's own
    #: ("custom": holdout TSTR, the holdout correlation difference, Anonymeter,
    #: holdout distances, log disparity, equalized odds / equal opportunity).
    synthcity: FrameworkSelectionConfig = dataclasses.field(
        default_factory=FrameworkSelectionConfig
    )
    syntheval: FrameworkSelectionConfig = dataclasses.field(
        default_factory=FrameworkSelectionConfig
    )
    custom: FrameworkSelectionConfig = dataclasses.field(default_factory=FrameworkSelectionConfig)

    #: Accepted dependency rules to check synthetic data against: a copy of
    #: ``dependencies.csv`` or ``missing_blocks.csv`` (``synthdata-profile``)
    #: keeping only the rules you accept (or with an ``accept`` column). Each
    #: model's share of rows breaking them, against the real holdout's, is a
    #: ``dependency_rules`` row of ``checks.csv``; per rule in
    #: ``dependency_violations.csv``. Needs ``run_checks``. ``null`` = off.
    dependency_rules: str | None = None

    #: "linear" (min-max scale + sum) or "summation" (SynthEval's built-in strategy).
    ranking_strategy: str = "linear"
    #: Log-disparity fairness metric settings (see LogDisparityConfig).
    log_disparity: LogDisparityConfig = dataclasses.field(default_factory=LogDisparityConfig)
    #: Save SynthEval's own figures for each model next to its results.
    save_per_model_syntheval_plots: bool = True
    #: How SynthEval metrics that need exactly 2 target classes (auroc_diff
    #: and the subgroup gap metrics) run when the target has 3+ classes:
    #: "ovr_macro" runs them once per class (that class vs the rest) and
    #: averages with equal weight per class, keeping the per-class values in
    #: ovr_per_class.csv; "binary" runs them once on the ``binary_target``
    #: collapse, which must then be enabled. A 2-class target runs them
    #: directly and ignores this setting.
    class_averaging: str = "ovr_macro"
    #: Binary collapse of the target (see BinaryTargetConfig).
    binary_target: BinaryTargetConfig = dataclasses.field(default_factory=BinaryTargetConfig)
    #: XGBoost seeds averaged for the holdout TSTR scores (fit on each
    #: synthetic dataset, score on the test split; see
    #: synthdata.evaluation.tstr). Needs a categorical target.
    tstr_seeds: int = 3
    #: Parameters for the XGBoost classifier that predicts the target in
    #: holdout TSTR/TSTS, the HPO objective and its TRTR ceiling, for example
    #: parameters tuned on the real data for your own baseline model. Keys
    #: are ``xgboost.XGBClassifier`` arguments and replace the matching
    #: defaults (n_estimators 80, max_depth 4, learning_rate 0.08, subsample
    #: 1, colsample_bytree 1, tree_method hist; see
    #: synthdata.evaluation.tstr.XGB_PARAMS); keys left out keep them.
    #: ``random_state``, ``seed``, ``objective`` and ``num_class`` are set by
    #: the pipeline and refused here. Class-balanced sample weights still
    #: apply. With ``subsample`` or ``colsample_bytree`` below 1 the fit
    #: depends on its seed, so ``tstr_seeds`` (and ``generation.hpo.tstr_seeds``)
    #: above 1 average that out. Not used by SynthEval's or synthcity's own
    #: utility metrics, the real-vs-synthetic detection score or the privacy
    #: attacks. Changing it changes the HPO objective: use a new experiment
    #: id. null = defaults.
    xgboost_params: dict | None = None
    #: Anonymeter attacks and holdout-referenced DCR/NNDR (custom privacy).
    privacy_attacks: PrivacyAttacksConfig = dataclasses.field(default_factory=PrivacyAttacksConfig)
    #: Model-ranking agreement between real and synthetic data (see RankingAgreementConfig).
    ranking_agreement: RankingAgreementConfig = dataclasses.field(
        default_factory=RankingAgreementConfig
    )

    #: Per-"type" (fidelity/utility/privacy/fairness) weight applied when
    #: rolling up type-level scores into the overall score, a weighted
    #: geometric mean (see synthdata.evaluation.combine.build_combined_table).
    #: Keys must be exactly those four; values must be non-negative. Default
    #: is equal weight, so fidelity and utility together are half of the
    #: overall score and privacy a quarter; raise "privacy" to make privacy
    #: count for more (fidelity 0.5 and utility 0.5 give privacy the third it
    #: had before 0.50.0, when the fidelity metrics were part of utility). A
    #: config written before 0.50.0, without "fidelity", gets fidelity 1.0
    #: and a warning.
    rank_weights: dict = dataclasses.field(default_factory=lambda: dict.fromkeys(METRIC_TYPES, 1.0))
    #: The pre-registered primary metrics the ranking is built from (see
    #: synthdata.evaluation.primary). Each is a metric name as it appears in
    #: combined_evaluation.csv (``tstr_macro_auprc``), or
    #: ``framework/type/metric`` when a name is not unique. Every metric is
    #: scored against the two baselines: 1 = as good as ``baseline_train_copy``
    #: on a fidelity, utility or fairness metric (``baseline_marginals`` on a
    #: privacy metric), 0 = as good as the other baseline. The metrics of one
    #: type are averaged into the fidelity, utility, privacy and fairness
    #: scores, and those into the overall score with ``rank_weights``. Every other metric is still
    #: computed and reported as a diagnostic. Needs both baselines; without
    #: them, and with an empty list, the ranking is the earlier composite of
    #: every metric, min-max scaled across the models of the run. Changing it changes the ranking: use a new
    #: experiment id.
    #: Metrics that are computed in every run but only ranked when named here:
    #: ``tstr_kappa``, and the transfer gap ``transfer_gap_kappa`` or
    #: ``transfer_gap_macro_auprc`` (|TRTR - TSTR| + |TSTS - TSTR of the same
    #: fit|, synthdata.evaluation.transfer_gap), meant to replace
    #: ``tstr_macro_auprc``, whose shortfall it already counts.
    primary_metrics: list = dataclasses.field(default_factory=lambda: list(DEFAULT_PRIMARY_METRICS))
    #: Draws of the hierarchical bootstrap behind the ranking's intervals and
    #: ties: each draw resamples the holdout patients (shared by every model)
    #: and each model's seed replicates, then recomputes the primary scores.
    #: 0 = Student-t intervals over seed replicates only.
    ranking_bootstrap: int = 1000
    #: Whether to write report.md (alongside combined_evaluation.csv): the one
    #: page that summarizes the run, embeds its plots and links every output.
    #: ``synthdata-plot`` rewrites it once the plots exist.
    generate_report: bool = True
    #: Whether to write a model card per candidate model to
    #: ``model_cards/<model>.md`` next to report.md (needs ``generate_report``):
    #: what the model is and how it was built, its primary metrics against the
    #: baselines, privacy and fairness evidence, and the checks it warned on.
    #: Layout in docs/model-card-template.md.
    model_cards: bool = True

    #: Sanity checks on every run, written to checks.csv and listed in the
    #: report (synthdata/evaluation/checks.py): synthetic rows that copy train
    #: rows, invented categories, out-of-range values, class shares, and the two
    #: baselines landing where they must. Warnings only; run
    #: ``synthdata-evaluate --strict-checks`` to fail on any warning.
    run_checks: bool = True


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class PlotsConfig:
    #: Only locates figures written before 0.46.0: dataset figures in
    #: ``<output_dir>/data_v_<data.version>/dataset/`` and experiment figures in
    #: ``<output_dir>/data_v_<data.version>/exp_v_<experiment-id>/``. New
    #: experiments use the top-level ``output_dir`` (see :class:`Config`).
    output_dir: str = "output/dataset/plots"
    #: Which figure groups to (re)generate: "data", "imputation", "generation", "hpo", "evaluation".
    sections: list = dataclasses.field(
        default_factory=lambda: [
            "data",
            "imputation",
            "generation",
            "hpo",
            "evaluation",
        ]
    )
    #: Resolution of raster figures.
    dpi: int = 150
    #: File formats written for every figure, e.g. ["png", "pdf"].
    formats: list = dataclasses.field(default_factory=lambda: ["png"])


# ---------------------------------------------------------------------------
# Disclosure control of output files
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DisclosureConfig:
    """What the ``aggregate`` output files may show (see :mod:`synthdata.sensitivity`).

    Every output file has a sensitivity tier, listed in
    ``sensitivity_index.csv``. Files of the ``aggregate`` tier are the ones
    meant to leave the data environment, so they print no count of fewer than
    ``min_cell_count`` real rows and name no level that fewer than that many
    rows hold. Files of the ``real-detail`` tier keep the exact values. This
    changes what is printed, never what is computed.
    """

    #: Smallest count of real rows (or patients) an ``aggregate`` file shows
    #: exactly; smaller ones read ``<5`` or are left blank. 5 is the limit the
    #: readiness check and the log-disparity test already use for a cell too
    #: small to trust; set it to your data environment's output rule (10 and
    #: 11 are common). 1 turns suppression off.
    min_cell_count: int = 5


# ---------------------------------------------------------------------------
# Experiment tracking
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ExperimentConfig:
    """Identifies and tags this pipeline run for artifact versioning.

    Every invocation of the CLI scripts is treated as an "experiment": its
    artifacts live in one folder,
    `<output_dir>/data_v_<data.version>/exp_v_<experiment_id>/`, with
    `generation/`, `evaluation/` and `plots/` inside it, and its
    `manifest.json` records what each stage produced (see
    :mod:`synthdata.experiment` and :mod:`synthdata.layout`). Experiments
    written before 0.46.0 keep their per-stage trees until
    `synthdata-migrate-layout` moves them.
    """

    #: Freeform label (e.g. "baseline", "hpo-v2"). Included in the auto-generated
    #: experiment id, and recorded in the manifest regardless of `id`.
    tag: str | None = None
    #: Explicit experiment id. Re-using an id resumes/extends that experiment
    #: (e.g. reusing cached synthetic data, appending new manifest entries).
    #: Generation stops if the seed, split, imputed data or the settings a
    #: cached dataset or HPO study depends on changed since (use a new id).
    #: If None, an id is auto-generated per run from a UTC timestamp (+ tag).
    id: str | None = None


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Config:
    #: Short dataset/run name, used to build default paths (data/<name>, output/<name>/...).
    name: str = "dataset"
    #: Master random seed (split, imputation, generators, metrics). Seed
    #: replicates use seed, seed+1, ... (``generation.n_replicates``).
    seed: int = 42
    #: "auto" | "cpu" | "cuda" | "mps"
    device: str = "auto"
    #: Folder for everything the pipeline writes about this dataset except the
    #: data itself (``data.data_dir``), e.g. ``output/<name>``. Each experiment
    #: is one folder below it,
    #: ``<output_dir>/data_v_<data.version>/exp_v_<experiment-id>/``, with the
    #: data-level reports and figures next to them in ``dataset/`` (the whole
    #: tree is in :mod:`synthdata.layout`). When not given it is the parent of
    #: ``generation.output_dir``, as configs from before 0.46.0 imply
    #: (:func:`synthdata.experiment.output_root`; ``load_config`` fills it in).
    output_dir: str | None = None

    #: One section per pipeline stage; see each class for its options.
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    imputation: ImputationConfig = dataclasses.field(default_factory=ImputationConfig)
    generation: GenerationConfig = dataclasses.field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = dataclasses.field(default_factory=EvaluationConfig)
    #: Parallel models in generation and evaluation (see ComputeConfig).
    compute: ComputeConfig = dataclasses.field(default_factory=ComputeConfig)
    plots: PlotsConfig = dataclasses.field(default_factory=PlotsConfig)
    experiment: ExperimentConfig = dataclasses.field(default_factory=ExperimentConfig)
    #: Small-count suppression in the output files meant to be shared (see DisclosureConfig).
    disclosure: DisclosureConfig = dataclasses.field(default_factory=DisclosureConfig)

    #: Populated by load_config(); not read from YAML.
    config_path: Path | None = None
    #: The stage folders as the config gave them (``generation``, ``evaluation``,
    #: ``plots``), kept by :func:`pin_output_dirs` because the commands later
    #: point the stage keys at one experiment. Not read from YAML.
    legacy_stage_dirs: dict[str, str] | None = None

    def __post_init__(self) -> None:
        # One output root. The per-stage ``output_dir`` keys only say where an
        # experiment from before 0.46.0 has its stage trees; with ``output_dir``
        # given and those keys left alone, that is the trees' usual names.
        if self.output_dir is None:
            return
        for section, legacy_name in (
            (self.generation, "synthetic_data"),
            (self.evaluation, "evaluation"),
            (self.plots, "plots"),
        ):
            default = next(f.default for f in dataclasses.fields(section) if f.name == "output_dir")
            if section.output_dir == default:
                section.output_dir = str(Path(self.output_dir) / legacy_name)


def _from_dict(cls, data: dict | None):
    """Recursively build a dataclass instance from a (possibly nested) dict."""
    if data is None:
        return cls()
    if not dataclasses.is_dataclass(cls):
        return data

    field_types = {f.name: f.type for f in dataclasses.fields(cls)}
    kwargs = {}
    for key, value in data.items():
        if cls is DataConfig and key in _REMOVED_DATA_KEYS:
            raise ValueError(f"data.{key} was replaced by {_REMOVED_DATA_KEYS[key]}")
        if cls is HPOConfig and key in _REMOVED_HPO_KEYS:
            raise ValueError(f"generation.hpo.{key} was replaced by {_REMOVED_HPO_KEYS[key]}")
        if cls is EvaluationConfig and key == "syntheval_execution":
            raise ValueError(
                "evaluation.syntheval_execution was replaced by the top-level compute section "
                "(model_workers -> workers, max_model_workers -> max_workers, cores_per_model -> "
                "cores_per_worker, memory_per_model_gib -> memory_per_worker_gib), which "
                "generation uses too"
            )
        if cls is EvaluationConfig and key == "privacy_gate":
            raise ValueError(
                "evaluation.privacy_gate was removed: fixed thresholds cannot certify privacy. "
                "Delete the section; report.md shows the privacy attacks next to the baselines."
            )
        if cls is GenerationConfig and key == "tabpfgen":
            if (value or {}).get("enabled"):
                raise ValueError(
                    f"generation.tabpfgen was removed: {_REMOVED_MODELS['tabpfgen']} "
                    "(docs/verification.md). Delete the section"
                )
            # Earlier configs carry the section switched off, which still holds.
            continue
        if key not in field_types:
            raise ValueError(
                f"Unknown config key '{key}' for {cls.__name__}. Valid keys: {sorted(field_types)}"
            )
        nested_cls = _NESTED_DATACLASSES.get((cls, key))
        if nested_cls is not None and value is None:
            # A section header with nothing under it (``plots:``) means defaults.
            continue
        if nested_cls is not None and isinstance(value, dict):
            kwargs[key] = _from_dict(nested_cls, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


# Explicit registry of which fields are nested dataclasses (avoids relying on
# fragile string-based typing.get_type_hints resolution for forward refs).
_NESTED_DATACLASSES = {
    (Config, "data"): DataConfig,
    (Config, "imputation"): ImputationConfig,
    (Config, "generation"): GenerationConfig,
    (Config, "evaluation"): EvaluationConfig,
    (Config, "plots"): PlotsConfig,
    (Config, "compute"): ComputeConfig,
    (Config, "experiment"): ExperimentConfig,
    (Config, "disclosure"): DisclosureConfig,
    (ImputationConfig, "refidiff"): RefiDiffConfig,
    (ImputationConfig, "miceforest"): MiceForestConfig,
    (ImputationConfig, "missforest"): MissForestConfig,
    (ImputationConfig, "missing_indicators"): MissingIndicatorConfig,
    (ImputationConfig, "benchmark"): RefiDiffBenchmarkConfig,
    (RefiDiffBenchmarkConfig, "hpo"): RefiDiffBenchmarkHPOConfig,
    (GenerationConfig, "synthcity"): SynthcityModelsConfig,
    (GenerationConfig, "tabpfn"): TabPFNConfig,
    (GenerationConfig, "tabularargn"): TabularARGNConfig,
    (GenerationConfig, "cdtd"): CDTDConfig,
    (GenerationConfig, "dp"): DPConfig,
    (GenerationConfig, "hpo"): HPOConfig,
    (HPOConfig, "constraints"): HPOConstraintsConfig,
    (EvaluationConfig, "synthcity"): FrameworkSelectionConfig,
    (EvaluationConfig, "syntheval"): FrameworkSelectionConfig,
    (EvaluationConfig, "custom"): FrameworkSelectionConfig,
    (EvaluationConfig, "log_disparity"): LogDisparityConfig,
    (EvaluationConfig, "binary_target"): BinaryTargetConfig,
    (EvaluationConfig, "privacy_attacks"): PrivacyAttacksConfig,
    (EvaluationConfig, "ranking_agreement"): RankingAgreementConfig,
    (PrivacyAttacksConfig, "anonymeter"): AnonymeterConfig,
    (PrivacyAttacksConfig, "domias"): DomiasConfig,
}


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file into a :class:`Config`."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    cfg = _from_dict(Config, raw)
    cfg.config_path = config_path
    _apply_model_list(cfg.generation, raw.get("generation") or {})
    pin_output_dirs(cfg)
    _validate(cfg)
    return cfg


def pin_output_dirs(cfg: Config) -> None:
    """Fix the output root and the earlier layout's stage folders of ``cfg``, once.

    The commands point ``generation.output_dir``, ``evaluation.output_dir`` and
    ``plots.output_dir`` at one experiment's folders while they run; where
    outputs of the layout before 0.46.0 are, and the output root of a config
    without ``output_dir``, must not follow them.
    """
    if cfg.legacy_stage_dirs is None:
        cfg.legacy_stage_dirs = {
            "generation": cfg.generation.output_dir,
            "evaluation": cfg.evaluation.output_dir,
            "plots": cfg.plots.output_dir,
        }
    if cfg.output_dir is None:
        cfg.output_dir = str(Path(cfg.legacy_stage_dirs["generation"]).parent)


#: Split keys removed in favour of the three-way ``*_fraction`` keys.
_REMOVED_DATA_KEYS = {
    "train_size": "data.train_fraction, data.tuning_fraction and data.holdout_fraction",
    "tuning_size": "data.train_fraction, data.tuning_fraction and data.holdout_fraction",
    "stratify": "data.stratify_columns (an empty list turns stratification off)",
}

#: Search-time training caps removed in favour of searched training length.
_REMOVED_HPO_KEYS = {
    key: "generation.hpo.epoch_ranges (training length searched per model) and generation.hpo.pruner"
    for key in ("n_iter_cap", "model_iter_caps", "sgld_step_cap")
}

#: Models with a training length that ``generation.hpo.epoch_ranges`` can set.
EPOCH_RANGE_MODELS = tuple(n for n, m in GENERATOR_MODELS.items() if m.section == "synthcity")


def _validate_external_datasets(external) -> None:
    """Check the shape of ``evaluation.external_datasets`` (files are read at evaluation)."""
    if external is None:
        return
    if not isinstance(external, dict):
        raise ValueError(
            "evaluation.external_datasets must map a name to a CSV path or a list of paths, "
            f"got {external!r}"
        )
    for name, paths in external.items():
        # The name becomes a file name (model card, per-model folders) and a
        # word in the run log the dashboard parses; `_hpo` marks a tuned model.
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
            or "__rep" in name
            or name.startswith("baseline_")
            or name.endswith("_hpo")
        ):
            raise ValueError(
                f"evaluation.external_datasets: {name!r} is not a usable name (letters, "
                "digits, '_', '-' and '.', starting with a letter or digit, not starting with "
                "'baseline_', not ending in '_hpo' and without '__rep'; list several files "
                "under one name to give replicates)"
            )
        files = paths if isinstance(paths, list) else [paths]
        if not files or not all(isinstance(path, str) and path for path in files):
            raise ValueError(
                f"evaluation.external_datasets.{name} must be a CSV path or a non-empty list "
                f"of paths, got {paths!r}"
            )


def split_fold_count(fractions: tuple[float, ...]) -> int:
    """Smallest k <= 20 for which every fraction is a whole number of 1/k folds."""
    for k in range(2, 21):
        if all(abs(f * k - round(f * k)) < 1e-6 for f in fractions):
            return k
    raise ValueError(
        f"data split fractions {list(fractions)} must each be a multiple of 1/k for some "
        "k <= 20 (for example 0.6/0.2/0.2 or 0.5/0.2/0.3)"
    )


def _validate_split(cfg: Config) -> None:
    data = cfg.data
    fractions = (data.train_fraction, data.tuning_fraction, data.holdout_fraction)
    if not (0 < data.train_fraction < 1 and 0 < data.holdout_fraction < 1):
        raise ValueError("data.train_fraction and data.holdout_fraction must be between 0 and 1")
    if not 0 <= data.tuning_fraction < 1:
        raise ValueError("data.tuning_fraction must be at least 0 and below 1")
    if abs(sum(fractions) - 1) > 1e-6:
        raise ValueError(
            f"data.train_fraction + tuning_fraction + holdout_fraction must be 1, got {sum(fractions)}"
        )
    split_fold_count(fractions)
    if cfg.generation.hpo.enabled and data.tuning_fraction == 0:
        raise ValueError(
            "generation.hpo.enabled needs a tuning split to score candidates on; set "
            "data.tuning_fraction above 0 (for example 0.2)"
        )
    _validate_hpo(cfg.generation.hpo)
    _validate_synthcity_models(cfg.generation)
    if data.stratify_bins is not None:
        columns = (
            data.stratify_columns if data.stratify_columns is not None else [data.target_column]
        )
        if len(data.stratify_bins) != len(columns):
            raise ValueError("data.stratify_bins needs one entry (or null) per stratify column")
        for edges in data.stratify_bins:
            if edges is not None and (not edges or list(edges) != sorted(set(edges))):
                raise ValueError(
                    f"data.stratify_bins entries must be strictly increasing edges, got {edges!r}"
                )


TSTR_OBJECTIVES = (
    "tstr_macro_auprc",
    "tstr_macro_auroc",
    "tstr_macro_f1",
    "tstr_kappa",
)
HPO_OBJECTIVES = (*TSTR_OBJECTIVES, "auto", "synthcity_composite")
HPO_PRUNERS = ("median", None)


def _validate_hpo(hpo: HPOConfig) -> None:
    if hpo.objective not in HPO_OBJECTIVES:
        raise ValueError(
            f"generation.hpo.objective must be one of {list(HPO_OBJECTIVES)}, got {hpo.objective!r}"
        )
    if (
        isinstance(hpo.tstr_seeds, bool)
        or not isinstance(hpo.tstr_seeds, int)
        or hpo.tstr_seeds < 1
    ):
        raise ValueError(
            f"generation.hpo.tstr_seeds must be a positive integer, got {hpo.tstr_seeds!r}"
        )
    bad = [c for c in hpo.objective_candidates if c not in TSTR_OBJECTIVES]
    if not hpo.objective_candidates or bad:
        raise ValueError(
            f"generation.hpo.objective_candidates must be a non-empty list of "
            f"{list(TSTR_OBJECTIVES)}, got {hpo.objective_candidates!r}"
        )
    for key in ("n_bootstrap", "n_startup_trials", "refit_top_k", "refit_seeds"):
        value = getattr(hpo, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"generation.hpo.{key} must be a non-negative integer, got {value!r}")
    if hpo.objective == "auto" and hpo.n_bootstrap == 0:
        raise ValueError("generation.hpo.objective: auto needs generation.hpo.n_bootstrap > 0")
    if hpo.patience is not None and (
        isinstance(hpo.patience, bool) or not isinstance(hpo.patience, int) or hpo.patience < 1
    ):
        raise ValueError(
            f"generation.hpo.patience must be a positive integer or null, got {hpo.patience!r}"
        )
    if hpo.min_delta is not None and (
        isinstance(hpo.min_delta, bool)
        or not isinstance(hpo.min_delta, int | float)
        or hpo.min_delta < 0
    ):
        raise ValueError(
            f"generation.hpo.min_delta must be a non-negative number or null, got {hpo.min_delta!r}"
        )
    unknown = set(hpo.warm_start) - {"storage", "top_k", "metric"}
    if unknown:
        raise ValueError(f"generation.hpo.warm_start has unknown keys {sorted(unknown)}")
    for model, names in hpo.search_params.items():
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(
                f"generation.hpo.search_params.{model} must be a list of parameter names, "
                f"got {names!r}"
            )
    if hpo.pruner not in HPO_PRUNERS:
        raise ValueError(
            f"generation.hpo.pruner must be one of {list(HPO_PRUNERS)}, got {hpo.pruner!r}"
        )
    limit = hpo.stage_time_limit_hours
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int | float) or limit <= 0
    ):
        raise ValueError(
            "generation.hpo.stage_time_limit_hours must be a positive number of hours "
            f"or null, got {limit!r}"
        )
    for key in ("n_trials_per_model", "timeout_seconds_per_model"):
        for model, value in getattr(hpo, key).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"generation.hpo.{key}.{model} must be a non-negative integer, got {value!r}"
                )
    for model, bounds in hpo.epoch_ranges.items():
        if (
            not isinstance(bounds, list | tuple)
            or len(bounds) != 3
            or not all(isinstance(b, int) and b > 0 for b in bounds)
            or bounds[0] > bounds[1]
        ):
            raise ValueError(
                f"generation.hpo.epoch_ranges.{model} must be [low, high, step] with "
                f"0 < low <= high, got {bounds!r}"
            )
        low, high, step = bounds
        if (high - low) % step:
            reached = low + (high - low) // step * step
            raise ValueError(
                f"generation.hpo.epoch_ranges.{model}: steps of {step} from {low} never reach "
                f"{high}, so the search would stop at {reached} while the untuned model trained "
                f"for {high}; use {reached} or {reached + step} as the top"
            )
    if not isinstance(hpo.constraints.enforce, bool):
        raise ValueError(
            f"generation.hpo.constraints.enforce must be true or false, got "
            f"{hpo.constraints.enforce!r}"
        )
    for field in dataclasses.fields(HPOConstraintsConfig):
        value = getattr(hpo.constraints, field.name)
        if field.name == "enforce":
            continue
        if value is not None and not 0 <= value <= 1:
            raise ValueError(
                f"generation.hpo.constraints.{field.name} must be between 0 and 1 or null, got {value!r}"
            )


def _validate_synthcity_models(generation: GenerationConfig) -> None:
    """The models named, and that no setting trains one past its ``epoch_ranges`` entry."""
    names, hpo = generation.synthcity.names, generation.hpo
    for name in names:
        if name in _REMOVED_MODELS:
            raise ValueError(
                f"generation.synthcity.names: {name!r} was removed from the pipeline "
                f"({_REMOVED_MODELS[name]}); take it out of the list"
            )
    # Ignored without a word, a misspelt entry would leave the model on its
    # library's much longer range.
    # Entries for the removed TabPFGen are harmless leftovers of earlier configs.
    unknown = sorted(
        name
        for name in set(hpo.epoch_ranges) - set(EPOCH_RANGE_MODELS) - set(names)
        if not name.startswith("tabpfgen_")
    )
    if unknown:
        raise ValueError(
            f"generation.hpo.epoch_ranges has entries for {unknown}, which it does not apply to; "
            f"it sets the training length of {list(EPOCH_RANGE_MODELS)}. TabularARGN and CDTD "
            "take theirs from generation.tabularargn.params and generation.cdtd.fit_params"
        )
    override = hpo.final_n_iter_override
    if override and hpo.enabled and generation.synthcity.enabled:
        for name in names:
            # ARF has no n_iter, so the override does not reach it.
            if name != "arf" and name in hpo.epoch_ranges and override > hpo.epoch_ranges[name][1]:
                raise ValueError(
                    f"generation.hpo.final_n_iter_override ({override}) is above the top of "
                    f"generation.hpo.epoch_ranges.{name} ({hpo.epoch_ranges[name][1]}), the limit "
                    "for every fit of the model; raise the range or lower the override"
                )


def _validate_xgboost_params(params) -> None:
    """``evaluation.xgboost_params``: null or XGBClassifier arguments the pipeline leaves free."""
    if params is None:
        return
    if not isinstance(params, dict):
        raise ValueError(f"evaluation.xgboost_params must be a mapping or null, got {params!r}")
    from xgboost import XGBClassifier

    from synthdata.evaluation.tstr import RESERVED_XGB_KEYS

    reserved = sorted(set(params) & RESERVED_XGB_KEYS)
    if reserved:
        raise ValueError(
            f"evaluation.xgboost_params cannot set {reserved}: the pipeline sets them "
            "(seeds from tstr_seeds, objective from the target's classes)"
        )
    unknown = sorted(set(params) - set(XGBClassifier().get_params()))
    if unknown:
        raise ValueError(
            f"evaluation.xgboost_params has keys XGBClassifier does not accept: {unknown}"
        )


def _validate_column_roles(data: DataConfig) -> None:
    if data.sensitive_columns and data.protected_columns is None:
        raise ValueError(
            "data.sensitive_columns now lists the secret columns an attacker tries to infer "
            "(for example a diagnosis), not the fairness groups. Move fairness groups such as "
            "sex or age to data.protected_columns and public, linkable attributes to "
            "data.quasi_identifier_columns, then set data.protected_columns (even to []) to "
            "confirm the new meaning"
        )
    roles = {
        "quasi_identifier_columns": list(data.quasi_identifier_columns),
        "sensitive_columns": list(data.sensitive_columns),
        "protected_columns": list(data.protected_columns or []),
    }
    for key, columns in roles.items():
        duplicates = sorted({c for c in columns if columns.count(c) > 1})
        if duplicates:
            raise ValueError(f"data.{key} lists {duplicates} more than once")
        for reserved, label in (
            (data.target_column, "the target column"),
            (data.patient_id_column, "the patient ID column"),
        ):
            if reserved is not None and reserved in columns:
                raise ValueError(f"data.{key} must not contain {label} ({reserved!r})")
    for column, edges in (data.protected_bins or {}).items():
        if column not in roles["protected_columns"]:
            raise ValueError(
                f"data.protected_bins names {column!r}, which is not in data.protected_columns"
            )
        if (
            not isinstance(edges, list)
            or len(edges) < 2
            or not all(isinstance(e, int | float) and not isinstance(e, bool) for e in edges)
            or any(b <= a for a, b in zip(edges, edges[1:], strict=False))
        ):
            raise ValueError(
                f"data.protected_bins[{column!r}] must be at least two increasing numbers, "
                f"got {edges!r}"
            )
    overlap = sorted(set(roles["quasi_identifier_columns"]) & set(roles["sensitive_columns"]))
    if overlap:
        raise ValueError(
            f"{overlap} cannot be both a quasi-identifier (known to an attacker) and sensitive "
            "(what an attacker tries to infer); keep each in one of the two lists"
        )


def _validate_primary_paths(primary: list) -> None:
    """Check the type in each ``framework/type/metric`` primary metric.

    At load, not when the ranking resolves the names: by then every metric
    has run. A path from before 0.50.0 that files a fidelity metric under
    utility is the case this catches.
    """
    from synthdata.evaluation.catalog import known_result_type  # needs this module

    for name in primary:
        parts = name.split("/")
        if len(parts) != 3:
            continue
        framework, type_, metric = parts
        if type_ not in METRIC_TYPES:
            raise ValueError(
                f"evaluation.primary_metrics: the type in {name!r} must be one of "
                f"{list(METRIC_TYPES)}"
            )
        known = known_result_type(framework, metric)
        if known is not None and known != type_:
            raise ValueError(
                f"evaluation.primary_metrics: {name!r} names a metric that is filed as "
                f"{known} (since 0.50.0 distribution comparisons are fidelity, not utility): "
                f"write {framework}/{known}/{metric}, or the metric name alone"
            )


def _validate_metric_types(evaluation: EvaluationConfig) -> None:
    """Check ``rank_weights`` keys and each framework's ``categories`` against
    :data:`METRIC_TYPES`, and carry configs written before the fidelity type
    (0.50.0) over with a warning instead of a silent change."""
    from synthdata.utils import get_logger

    logger = get_logger(__name__)
    weights = evaluation.rank_weights
    if not isinstance(weights, dict):
        raise ValueError(f"evaluation.rank_weights must be a mapping, got {weights!r}")
    if set(weights) == set(METRIC_TYPES) - {"fidelity"}:
        logger.warning(
            "evaluation.rank_weights has no 'fidelity' weight (the config predates 0.50.0, "
            "which split fidelity from utility); using fidelity: 1.0. Add the key to the "
            "config to choose the weight and silence this warning."
        )
        weights = {**weights, "fidelity": 1.0}
        evaluation.rank_weights = {t: weights[t] for t in METRIC_TYPES}
    elif set(weights) != set(METRIC_TYPES):
        raise ValueError(
            f"evaluation.rank_weights must have exactly keys {set(METRIC_TYPES)}, "
            f"got {sorted(weights)}"
        )
    for framework in ("synthcity", "syntheval", "custom"):
        categories = getattr(evaluation, framework).categories
        if categories is None:
            continue
        unknown = (
            [c for c in categories if c not in METRIC_TYPES]
            if isinstance(categories, list)
            else [categories]
        )
        if unknown:
            raise ValueError(
                f"evaluation.{framework}.categories must be a list of {list(METRIC_TYPES)}, "
                f"got {unknown}"
            )
        if "utility" in categories and "fidelity" not in categories:
            logger.warning(
                "evaluation.%s.categories lists 'utility' without 'fidelity': the metrics that "
                "compare distributions (correlation difference, marginal distances, detection) "
                "are fidelity since 0.50.0 and will not run. Add 'fidelity' to keep them.",
                framework,
            )


def _validate(cfg: Config) -> None:
    if cfg.data.source not in ("uci", "csv", "parquet"):
        raise ValueError(f"data.source must be 'uci', 'csv', or 'parquet', got {cfg.data.source!r}")
    if cfg.data.source == "uci" and cfg.data.uci_id is None:
        raise ValueError("data.uci_id is required when data.source == 'uci'")
    if cfg.data.source in ("csv", "parquet") and not cfg.data.path:
        raise ValueError("data.path is required when data.source == 'csv'/'parquet'")
    if not cfg.data.target_column:
        raise ValueError("data.target_column must be set")
    if cfg.data.patient_id_column == cfg.data.target_column:
        raise ValueError("data.patient_id_column must not be the target column")
    _validate_column_roles(cfg.data)
    _validate_split(cfg)
    if cfg.generation.dp.enabled:
        cfg.generation.dp.validate()
    if cfg.device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError(f"device must be one of auto/cpu/cuda/mps, got {cfg.device!r}")
    min_cell = cfg.disclosure.min_cell_count
    if isinstance(min_cell, bool) or not isinstance(min_cell, int) or min_cell < 1:
        raise ValueError(
            f"disclosure.min_cell_count must be a whole number of at least 1, got {min_cell!r}"
        )
    if cfg.imputation.method not in IMPUTATION_METHODS:
        raise ValueError(
            f"imputation.method must be one of {IMPUTATION_METHODS}, got {cfg.imputation.method!r}"
        )
    if cfg.imputation.model_columns not in ("all", "needed"):
        raise ValueError(
            "imputation.model_columns must be 'all' or 'needed', got "
            f"{cfg.imputation.model_columns!r}"
        )
    indicators = cfg.imputation.missing_indicators
    if not 0 < indicators.block_min_jaccard <= 1:
        raise ValueError("imputation.missing_indicators.block_min_jaccard must be in (0, 1]")
    if isinstance(indicators.blocks, str):
        if indicators.blocks != "auto":
            raise ValueError(
                "imputation.missing_indicators.blocks must be 'auto' or a mapping of block "
                f"names to column lists, got {indicators.blocks!r}"
            )
    elif not isinstance(indicators.blocks, dict) or not all(
        isinstance(cols, list) and len(cols) >= 2 for cols in indicators.blocks.values()
    ):
        raise ValueError(
            "imputation.missing_indicators.blocks must map each block name to a list of "
            "at least two columns"
        )
    if not 0 < indicators.min_missing_fraction <= 1:
        raise ValueError("imputation.missing_indicators.min_missing_fraction must be in (0, 1]")
    if indicators.indicator_only_fraction is not None and not (
        indicators.min_missing_fraction <= indicators.indicator_only_fraction <= 1
    ):
        raise ValueError(
            "imputation.missing_indicators.indicator_only_fraction must be between "
            "min_missing_fraction and 1"
        )
    miceforest = cfg.imputation.miceforest
    if miceforest.iterations < 1 or miceforest.mean_match_candidates < 0:
        raise ValueError(
            "imputation.miceforest.iterations must be at least 1 and "
            "mean_match_candidates at least 0"
        )
    missforest = cfg.imputation.missforest
    if missforest.n_estimators < 1 or missforest.max_iter < 1:
        raise ValueError("imputation.missforest.n_estimators and max_iter must be at least 1")
    if cfg.imputation.refidiff.denoiser not in ("auto", "mamba", "mlp"):
        raise ValueError(
            "imputation.refidiff.denoiser must be 'auto', 'mamba', or 'mlp', "
            f"got {cfg.imputation.refidiff.denoiser!r}"
        )
    if cfg.imputation.refidiff.categorical_decode_policy not in {
        "clip",
        "nearest_valid",
        "error",
    }:
        raise ValueError(
            "imputation.refidiff.categorical_decode_policy must be 'clip', 'nearest_valid', "
            f"or 'error', got {cfg.imputation.refidiff.categorical_decode_policy!r}"
        )
    refidiff = cfg.imputation.refidiff
    positive_refidiff_fields = (
        "hidden_dim",
        "epochs",
        "early_stopping_patience",
        "batch_size",
        "num_trials",
        "checkpoint_every",
        "catboost_warmup_iterations",
    )
    for field_name in positive_refidiff_fields:
        value = getattr(refidiff, field_name)
        if not isinstance(value, int) or value < 1:
            raise ValueError(
                f"imputation.refidiff.{field_name} must be a positive integer, got {value!r}"
            )
    if not isinstance(refidiff.num_steps, int) or refidiff.num_steps < 2:
        raise ValueError(
            f"imputation.refidiff.num_steps must be an integer >= 2, got {refidiff.num_steps!r}"
        )
    benchmark = cfg.imputation.benchmark
    if not isinstance(benchmark.mask_fraction, (int, float)) or not 0 < benchmark.mask_fraction < 1:
        raise ValueError(
            "imputation.benchmark.mask_fraction must be a number strictly between 0 and 1, "
            f"got {benchmark.mask_fraction!r}"
        )
    if not isinstance(benchmark.n_masks, int) or benchmark.n_masks < 1:
        raise ValueError(
            f"imputation.benchmark.n_masks must be a positive integer, got {benchmark.n_masks!r}"
        )
    bad_mechanisms = set(benchmark.mechanisms) - {"mcar", "mar", "mnar"}
    if not benchmark.mechanisms or bad_mechanisms:
        raise ValueError(
            "imputation.benchmark.mechanisms must contain one or more of 'mcar', 'mar', or "
            f"'mnar', got {benchmark.mechanisms!r}"
        )
    if benchmark.score_columns is not None and (
        not isinstance(benchmark.score_columns, list) or not benchmark.score_columns
    ):
        raise ValueError(
            "imputation.benchmark.score_columns must be a non-empty list or null, "
            f"got {benchmark.score_columns!r}"
        )
    benchmark_hpo = benchmark.hpo
    if not isinstance(benchmark_hpo.n_trials, int) or benchmark_hpo.n_trials < 1:
        raise ValueError(
            "imputation.benchmark.hpo.n_trials must be a positive integer, "
            f"got {benchmark_hpo.n_trials!r}"
        )
    for field_name in (
        "hidden_dims",
        "num_steps",
        "num_trials",
        "epochs",
        "early_stopping_patience",
    ):
        values = getattr(benchmark_hpo, field_name)
        if not isinstance(values, list) or not values:
            raise ValueError(
                f"imputation.benchmark.hpo.{field_name} must be a non-empty list, got {values!r}"
            )
    n_samples = cfg.generation.n_samples
    if n_samples is not None and (
        isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1
    ):
        raise ValueError(
            f"generation.n_samples must be null or a positive integer, got {n_samples!r}"
        )
    if not isinstance(cfg.generation.n_replicates, int) or cfg.generation.n_replicates < 1:
        raise ValueError(
            f"generation.n_replicates must be a positive integer, got {cfg.generation.n_replicates!r}"
        )
    _validate_external_datasets(cfg.evaluation.external_datasets)
    if not isinstance(cfg.evaluation.equalize_size, bool):
        raise ValueError(
            f"evaluation.equalize_size must be true or false, got {cfg.evaluation.equalize_size!r}"
        )
    if cfg.evaluation.ranking_strategy not in ("linear", "summation"):
        raise ValueError(
            "evaluation.ranking_strategy must be 'linear' or 'summation', "
            f"got {cfg.evaluation.ranking_strategy!r}"
        )
    compute = cfg.compute
    if compute.workers != "auto" and (not isinstance(compute.workers, int) or compute.workers < 1):
        raise ValueError(
            f"compute.workers must be 'auto' or a positive integer, got {compute.workers!r}"
        )
    for field_name in ("max_workers", "cores_per_worker"):
        value = getattr(compute, field_name)
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"compute.{field_name} must be a positive integer, got {value!r}")
    fits = compute.fits_per_gpu
    if fits not in ("auto", None) and (
        isinstance(fits, bool) or not isinstance(fits, int) or fits < 0
    ):
        raise ValueError(
            f"compute.fits_per_gpu must be 'auto', a non-negative integer or null, got {fits!r}"
        )
    for field_name in ("memory_reserve_gib", "memory_per_worker_gib"):
        value = getattr(compute, field_name)
        if value is not None and (not isinstance(value, (int, float)) or value <= 0):
            raise ValueError(
                f"compute.{field_name} must be a positive number or None, got {value!r}"
            )
    bad_data_variants = set(cfg.generation.tabpfn.data_variants) - {"raw", "imputed"}
    if bad_data_variants:
        raise ValueError(
            "generation.tabpfn.data_variants entries must be 'raw' and/or 'imputed', "
            f"got {sorted(bad_data_variants)}"
        )
    if cfg.data.nominal_columns == "auto":
        raise ValueError(
            "data.nominal_columns: 'auto' is no longer supported. Define every retained column "
            "in data.variable_schema_path instead."
        )
    if cfg.data.nominal_columns is not None and not isinstance(cfg.data.nominal_columns, list):
        raise ValueError(
            "data.nominal_columns must be a list or null; use data.variable_schema_path for new "
            "datasets."
        )
    if isinstance(cfg.data.nominal_columns, list):
        overlap = set(cfg.data.nominal_columns) & set(cfg.data.ordinal_columns)
        if overlap:
            raise ValueError(
                "data.nominal_columns and data.ordinal_columns must not overlap (a column is "
                f"either nominal or ordinal, not both): {sorted(overlap)}"
            )
    missing_ordinal = set(cfg.data.ordinal_column_categories) - set(cfg.data.ordinal_columns)
    if missing_ordinal:
        raise ValueError(
            "data.ordinal_column_categories references column(s) not listed in "
            f"data.ordinal_columns: {sorted(missing_ordinal)} -- add them to ordinal_columns so "
            "they're actually treated as ordinal/categorical instead of silently falling through "
            "to plain continuous numeric imputation/generation."
        )
    for col, categories in cfg.data.ordinal_column_categories.items():
        if not isinstance(categories, list) or len(categories) != len(set(categories)):
            raise ValueError(
                f"data.ordinal_column_categories[{col!r}] must be a list of unique values, "
                f"got {categories!r}"
            )
    if cfg.evaluation.class_averaging not in CLASS_AVERAGING:
        raise ValueError(
            f"evaluation.class_averaging must be one of {list(CLASS_AVERAGING)}, "
            f"got {cfg.evaluation.class_averaging!r}"
        )
    if (cfg.evaluation.class_averaging == "binary") != cfg.evaluation.binary_target.enabled:
        raise ValueError(
            "evaluation.binary_target.enabled must be true exactly when "
            "evaluation.class_averaging is 'binary' (the collapse replaces one-vs-rest "
            f"averaging); got class_averaging={cfg.evaluation.class_averaging!r}, "
            f"binary_target.enabled={cfg.evaluation.binary_target.enabled}"
        )
    if cfg.evaluation.tstr_seeds < 1:
        raise ValueError(f"evaluation.tstr_seeds must be >= 1, got {cfg.evaluation.tstr_seeds}")
    _validate_xgboost_params(cfg.evaluation.xgboost_params)
    attacks = cfg.evaluation.privacy_attacks
    if attacks.unit not in PRIVACY_UNITS:
        raise ValueError(
            f"evaluation.privacy_attacks.unit must be one of {list(PRIVACY_UNITS)}, "
            f"got {attacks.unit!r}"
        )
    anonymeter = attacks.anonymeter
    if anonymeter.singling_out_mode not in SINGLING_OUT_MODES:
        raise ValueError(
            "evaluation.privacy_attacks.anonymeter.singling_out_mode must be one of "
            f"{list(SINGLING_OUT_MODES)}, got {anonymeter.singling_out_mode!r}"
        )
    for key in (
        "n_attacks",
        "singling_out_n_cols",
        "singling_out_max_attempts",
        "linkability_n_neighbors",
    ):
        value = getattr(anonymeter, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"evaluation.privacy_attacks.anonymeter.{key} must be a positive integer, "
                f"got {value!r}"
            )
    if not 0 < anonymeter.confidence_level < 1:
        raise ValueError(
            "evaluation.privacy_attacks.anonymeter.confidence_level must be in (0, 1), "
            f"got {anonymeter.confidence_level!r}"
        )
    n_components = attacks.domias.n_components
    if n_components is not None and (
        isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1
    ):
        raise ValueError(
            "evaluation.privacy_attacks.domias.n_components must be null or a positive integer, "
            f"got {n_components!r}"
        )
    if cfg.evaluation.binary_target.enabled:
        bt = cfg.evaluation.binary_target
        if not bt.positive_classes or not bt.negative_classes:
            raise ValueError(
                "evaluation.binary_target.positive_classes and .negative_classes must both be "
                "non-empty when evaluation.binary_target.enabled is true."
            )
        overlap = set(bt.positive_classes) & set(bt.negative_classes)
        if overlap:
            raise ValueError(
                "evaluation.binary_target.positive_classes and .negative_classes must not "
                f"overlap: {sorted(overlap, key=str)}"
            )
    unknown_baselines = [b for b in cfg.evaluation.baselines if b not in EVALUATION_BASELINES]
    if unknown_baselines:
        raise ValueError(
            f"evaluation.baselines must be drawn from {list(EVALUATION_BASELINES)}, "
            f"got {unknown_baselines}"
        )
    primary = cfg.evaluation.primary_metrics
    if not isinstance(primary, list) or not all(isinstance(m, str) and m for m in primary):
        raise ValueError(
            f"evaluation.primary_metrics must be a list of metric names, got {primary!r}"
        )
    _validate_primary_paths(primary)
    boot = cfg.evaluation.ranking_bootstrap
    if isinstance(boot, bool) or not isinstance(boot, int) or boot < 0:
        raise ValueError(
            f"evaluation.ranking_bootstrap must be a non-negative integer, got {boot!r}"
        )
    agreement = cfg.evaluation.ranking_agreement
    if not isinstance(agreement.enabled, bool):
        raise ValueError(
            f"evaluation.ranking_agreement.enabled must be true or false, got {agreement.enabled!r}"
        )
    if not isinstance(agreement.tabpfn, bool):
        raise ValueError(
            f"evaluation.ranking_agreement.tabpfn must be true or false, got {agreement.tabpfn!r}"
        )
    if agreement.enabled and agreement.tabpfn and importlib.util.find_spec("tabpfn") is None:
        raise ValueError(
            "evaluation.ranking_agreement.tabpfn is on but TabPFN is not installed: "
            "run `uv sync`, or turn it off"
        )
    resamples = agreement.ceiling_resamples
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 0:
        raise ValueError(
            "evaluation.ranking_agreement.ceiling_resamples must be a non-negative integer, "
            f"got {resamples!r}"
        )
    if not isinstance(agreement.feature_importance, bool):
        raise ValueError(
            "evaluation.ranking_agreement.feature_importance must be true or false, "
            f"got {agreement.feature_importance!r}"
        )
    for key in ("importance_repeats", "importance_splits"):
        value = getattr(agreement, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"evaluation.ranking_agreement.{key} must be a positive integer, got {value!r}"
            )
    _validate_metric_types(cfg.evaluation)
    negative_weights = {
        k: v
        for k, v in cfg.evaluation.rank_weights.items()
        if not isinstance(v, (int, float)) or v < 0
    }
    if negative_weights:
        raise ValueError(
            f"evaluation.rank_weights values must be non-negative numbers, got {negative_weights}"
        )
