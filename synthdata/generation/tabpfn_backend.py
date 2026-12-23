"""TabPFN-based synthetic data generation (two variants).

Both variants use TabPFN's unsupervised-experiment API (``tabpfn_extensions``).
TabPFN's foundation model handles missing values natively, so the caller may
pass either the original (pre-imputation) train split or the imputed one --
see ``generation.tabpfn.data_variants`` in the pipeline config, which drives
:class:`TabPFNGenerator`.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from synthdata.config import Config, GenerationConfig
from synthdata.data import (
    decode_label_encoded_columns,
    in_reference_order,
    label_encode_non_numeric_columns,
)
from synthdata.generation.generator import Generator, RunContext
from synthdata.utils import get_logger

logger = get_logger(__name__)


def validate_tabpfn_target(target_column: str, target_is_categorical: bool) -> None:
    """Reject target schemas unsupported by the current TabPFN generators."""
    if not target_is_categorical:
        raise ValueError(
            f"TabPFN generation requires a categorical target, but the variable schema "
            f"declares target column {target_column!r} as continuous. The current standard "
            "and custom TabPFN variants are classification-only."
        )


def sample_labels(proba: np.ndarray, classes: np.ndarray, seed: int) -> np.ndarray:
    """Draw one label per row from its predicted class probabilities."""
    u = np.random.default_rng(seed).random((len(proba), 1))
    idx = (u > np.cumsum(proba, axis=1)).sum(axis=1)
    return np.asarray(classes)[np.minimum(idx, len(classes) - 1)]


def _patch_explicit_categorical_feature_inference():
    """Make TabPFN extensions honor the caller's categorical column list.

    ``TabPFNUnsupervisedModel.fit`` calls ``infer_categorical_features`` again,
    and that helper adds low-cardinality numeric columns to the list even when
    the caller supplied an explicit list. This is incorrect for this pipeline:
    the variable schema is the source of truth, so a continuous column remains
    continuous regardless of its observed cardinality.

    The extension imports this helper directly into
    ``tabpfn_extensions.unsupervised.unsupervised``. Patching only the public
    ``tabpfn_extensions.unsupervised`` package leaves that bound reference
    unchanged, so the cardinality heuristic continues to run. Replace the
    bound helper in the nested module instead.

    The explicit indices are still supplied through ``set_categorical_features``
    by the extension's experiment API, and the separate TabPFN class-count
    limit is retained by :func:`_patch_use_classifier_nan_bug` because it is a
    model capability constraint, not a type inference decision.

    Tracking: this works around the direct import of
    ``infer_categorical_features`` in the pinned ``tabpfn-extensions``
    git-main dependency. Re-check the upstream module and call binding before
    removing it if the dependency starts documenting an opt-out for cardinality
    inference.
    """
    from tabpfn_extensions.unsupervised import unsupervised as unsupervised_module

    if getattr(unsupervised_module, "_synthdata_explicit_types_patched", False):
        return

    def infer_categorical_features(
        X: np.ndarray, categorical_features: list[int] | None = None
    ) -> list[int]:
        del X
        return list(categorical_features or [])

    unsupervised_module.__dict__["infer_categorical_features"] = infer_categorical_features
    unsupervised_module.__dict__["_synthdata_explicit_types_patched"] = True
    logger.info("[tabpfn] patched unsupervised type inference to honor explicit schema roles")


def _patch_use_classifier_nan_bug():
    """Work around a tabpfn_extensions bug where a column's classifier-vs-
    regressor decision is inconsistent between ``density_`` (which picks the
    model) and ``sample_from_model_prediction_`` (which picks the predict
    API), causing e.g. ``TabPFNClassifier.predict() got an unexpected keyword
    argument 'output_type'``.

    Root cause: ``use_classifier_`` counts unique values via
    ``torch.unique``/``np.unique`` without dropping NaNs first. Since NaN !=
    NaN, every missing entry counts as its own "unique" value. ``density_``
    calls it on a target-observed-filtered (NaN-free) column, while
    ``sample_from_model_prediction_`` calls it again on the raw column
    (which, for imputation/synthesis, is mostly NaN) -- inflating the unique
    count past ``max_classes`` and flipping the decision for genuinely
    low-cardinality categorical columns. Filtering NaNs before counting
    makes both call sites agree. Safe/idempotent to call repeatedly; patches
    the class in place since there's no supported extension point.

    Tracking: distinct from the categorical-inference bug fixed by upstream
    PRs #326/#312 (see ``/memories/repo/synthdata-tabpfn-notes.md``) -- this
    is `TabPFNUnsupervisedModel.use_classifier_` in
    ``tabpfn_extensions/unsupervised/unsupervised.py``, still present as of
    the git-main commit this repo pins in ``pyproject.toml``
    (``tabpfn-extensions = { git = ..., branch = "main" }``). No upstream
    issue/PR has been filed for this specific bug yet -- if you file one,
    add the link here and re-check whether this patch is still needed before
    deleting it.
    """
    from tabpfn_extensions import unsupervised
    from tabpfn_extensions.utils import get_max_num_classes

    def use_classifier_(self, column_idx, y):
        is_categorical = column_idx in self.categorical_features
        if self.tabpfn_clf is None:
            return is_categorical
        max_classes = get_max_num_classes(self.tabpfn_clf)
        if torch.is_tensor(y):
            y_valid = y[~torch.isnan(y)] if torch.is_floating_point(y) else y
            n_unique = torch.unique(y_valid).numel()
        else:
            y_arr = np.asarray(y)
            if np.issubdtype(y_arr.dtype, np.floating):
                y_arr = y_arr[~np.isnan(y_arr)]
            n_unique = len(np.unique(y_arr))
        return is_categorical and (max_classes is None or n_unique <= max_classes)

    unsupervised.TabPFNUnsupervisedModel.use_classifier_ = use_classifier_


def _patch_regression_prediction_device():
    """Return the regressor's prediction and sample on the CPU, where
    tabpfn_extensions keeps the table it is filling in.

    tabpfn 9.x returns ``predict(output_type="full")`` logits and the
    ``criterion`` (a ``FullSupportBarDistribution``) on the fitted model's
    device; tabpfn 8.0.8 returned them on the CPU. On a GPU,
    ``impute_single_permutation_`` then writes a CUDA sample into a CPU tensor
    and fails with "Expected all tensors to be on the same device". ``impute_``
    hits the same mismatch when it averages the per-permutation criteria and
    samples from the merged distribution, so the dict itself is moved, not just
    the sample. The criterion is copied before moving it so the fitted model
    keeps its own on the GPU. Classifier predictions are numpy arrays and pass
    through unchanged. Idempotent.

    Tracking: tabpfn_extensions ``TabPFNUnsupervisedModel`` at the commit
    pinned in ``uv.lock``; not filed upstream yet.
    """
    import copy

    from tabpfn_extensions import unsupervised

    cls = unsupervised.TabPFNUnsupervisedModel
    if getattr(cls, "_synthdata_cpu_prediction_patched", False):
        return
    original = cls.sample_from_model_prediction_

    def sample_from_model_prediction_(self, column_idx, X_fit, model, X_predict, t):
        pred, pred_sampled = original(self, column_idx, X_fit, model, X_predict, t)
        if isinstance(pred, dict) and torch.is_tensor(pred.get("logits")):
            pred = {
                **pred,
                "logits": pred["logits"].cpu(),
                "criterion": copy.deepcopy(pred["criterion"]).cpu(),
            }
        return pred, pred_sampled.cpu()

    cls.sample_from_model_prediction_ = sample_from_model_prediction_
    cls._synthdata_cpu_prediction_patched = True  # ty: ignore[missing-attribute]  # our marker


def _unknown_version(version: str) -> str:
    """What to do about a ``model_version`` the installed tabpfn does not have."""
    from importlib.metadata import version as package_version

    from tabpfn.constants import ModelVersion

    known = ", ".join(v.value for v in ModelVersion)
    return (
        f"generation.tabpfn.model_version={version!r} is not available in the "
        f"installed tabpfn {package_version('tabpfn')} (it knows: {known}). "
        "If the environment is older than uv.lock, run `uv sync`; "
        "otherwise pick one of the listed versions."
    )


def set_model_version(version: str) -> None:
    """Make every TabPFN model created afterwards in this process load the
    given weights (``tabpfn.constants.ModelVersion`` value, e.g. ``"v3"``)."""
    from tabpfn.constants import ModelVersion
    from tabpfn.settings import settings

    try:
        model_version = ModelVersion(version)
    except ValueError:
        raise ValueError(_unknown_version(version)) from None
    settings.tabpfn.model_version = model_version
    logger.info("[tabpfn] using model weights %s", version)


#: Feature permutations ``generate_synthetic_data`` averages per column. The
#: upstream default of 3 runs the same fit three times at tabpfn-extensions
#: 6ed13f6: the permuted conditioning order is lost when ``density_`` selects the
#: columns with a boolean mask, and every fit uses the same ``random_state``.
#: On Hepatitis (5 seeds), 3 seeded permutations, with or without the order
#: reaching TabPFN, scored like 1 at 2.5x the time (docs/verification.md).
N_PERMUTATIONS = 1


def _make_experiment(seed: int):
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn_extensions import unsupervised
    from tabpfn_extensions.unsupervised import experiments

    _patch_explicit_categorical_feature_inference()
    _patch_use_classifier_nan_bug()
    _patch_regression_prediction_device()

    model_unsupervised = unsupervised.TabPFNUnsupervisedModel(
        # TabPFN pins random_state=0 by default, which would give every
        # replicate the same fitted conditionals; seed them per replicate.
        tabpfn_clf=TabPFNClassifier(random_state=seed),
        tabpfn_reg=TabPFNRegressor(random_state=seed),
    )
    experiment = experiments.GenerateSyntheticDataExperiment(task_type="unsupervised")
    # Disable the internal auto-plot: should_plot=False is not respected by this
    # version and self.data has duplicate indices after pd.concat, which breaks
    # seaborn reindex.
    experiment.plot = lambda **kwargs: None  # silence on purpose
    return experiment, model_unsupervised


def generate_tabpfn_standard(
    train_df: pd.DataFrame,
    feature_columns: list,
    categorical_columns: list,
    target_column: str,
    n_samples: int,
    target_is_categorical: bool = True,
    variable_schema_fingerprint: str | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, object]:
    """Features-only synthesis; target label drawn post-hoc from a fresh classifier.

    Each label is sampled from the classifier's predicted class probabilities
    rather than taken as the most likely class, so minority classes appear at
    their conditional rate instead of being argmax-ed away.

    Returns ``(synthetic_df, experiment)`` -- ``experiment.data`` (the
    real+synthetic long frame) is useful for real-vs-synthetic plotting.
    """
    validate_tabpfn_target(target_column, target_is_categorical)

    from tabpfn import TabPFNClassifier

    # TabPFN requires a purely numeric array; the raw (pre-imputation) train
    # split may still have string-valued categorical columns (e.g. a plain CSV
    # source, unlike the pre-encoded UCI hepatitis example) -- those are
    # always factorized. Declared categorical_columns are ALSO force-
    # factorized even when already numeric (e.g. a real {1..5} ordinal or a
    # {0, 2} nominal): TabPFN's unsupervised experiment API's categorical
    # handling returns compact 0-indexed class predictions regardless of the
    # input's actual value domain, so an unencoded numeric-but-categorical
    # column comes back from generation silently shifted/relabeled (e.g.
    # {1..5} -> {0..4}, or {0, 2} -> {0, 1}) unless it goes through this same
    # factorize/decode round-trip first.
    encoded_features, category_maps = label_encode_non_numeric_columns(
        train_df, feature_columns, categorical_columns=categorical_columns
    )
    x = encoded_features.to_numpy(dtype=float)
    y = train_df[target_column].to_numpy()
    attribute_names = list(feature_columns)
    categorical_indices = [
        attribute_names.index(c) for c in categorical_columns if c in attribute_names
    ]

    experiment, model_unsupervised = _make_experiment(seed)
    logger.info(
        "[tabpfn] standard: %d rows x %d columns (%d categorical) -> %d synthetic rows",
        *x.shape,
        len(categorical_indices),
        n_samples,
    )
    logger.debug(
        "[tabpfn] standard categorical_columns=%s categorical_indices=%s target=%r "
        "target_kind=%s schema_fingerprint=%s",
        list(categorical_columns),
        categorical_indices,
        target_column,
        "categorical" if target_is_categorical else "continuous",
        variable_schema_fingerprint or "unavailable",
    )
    experiment.run(
        tabpfn=model_unsupervised,
        X=x,
        y=y,
        attribute_names=attribute_names,
        indices=list(range(len(attribute_names))),
        categorical_features=categorical_indices,
        n_samples=n_samples,
        n_permutations=N_PERMUTATIONS,
        should_plot=False,
    )
    experiment.data = experiment.data.reset_index(drop=True)

    # Not experiment.data_synthetic: tabpfn_extensions unconditionally resamples
    # (with replacement) data_synthetic to match len(data_real) for its internal
    # pairplot, even with should_plot=False -- reading it back would silently
    # give ``len(train_df)`` rows instead of the requested n_samples.
    synthetic_values = np.asarray(experiment.synthetic_X.detach().cpu().numpy(), dtype=float)
    synthetic_encoded = pd.DataFrame(synthetic_values, columns=attribute_names)

    # Schema categorical columns, not TabPFN's own guess from cardinality.
    clf = TabPFNClassifier(categorical_features_indices=categorical_indices, random_state=seed)
    clf.fit(x, y)
    proba = clf.predict_proba(synthetic_encoded.to_numpy(dtype=float))
    target_values = sample_labels(proba, clf.classes_, seed)

    synthetic_data = decode_label_encoded_columns(synthetic_encoded, category_maps)
    synthetic_data[target_column] = target_values
    # The label is drawn after the features, so it would otherwise come last
    # whatever its place in the real table.
    synthetic_data = in_reference_order(synthetic_data, train_df)

    return synthetic_data, experiment


def generate_tabpfn_custom(
    train_df: pd.DataFrame,
    categorical_columns: list,
    target_column: str,
    n_samples: int,
    target_is_categorical: bool = True,
    variable_schema_fingerprint: str | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, object]:
    """Features + target modeled jointly (target treated as just another column).

    Returns ``(synthetic_df, experiment)``.
    """
    validate_tabpfn_target(target_column, target_is_categorical)

    # See the comment in generate_tabpfn_standard for why categorical_columns
    # (+ target_column here, since it's modeled jointly with the features) is
    # passed through to force-factorize already-numeric categorical columns.
    modeled_categorical_columns = list(categorical_columns) + [target_column]
    encoded_train, category_maps = label_encode_non_numeric_columns(
        train_df,
        train_df.columns.tolist(),
        categorical_columns=modeled_categorical_columns,
    )
    train_array = encoded_train.to_numpy(dtype=float)
    attribute_names = train_df.columns.tolist()
    categorical_indices = [
        attribute_names.index(c) for c in modeled_categorical_columns if c in attribute_names
    ]

    experiment, model_unsupervised = _make_experiment(seed)
    logger.info(
        "[tabpfn] custom: %d rows x %d columns (%d categorical) -> %d synthetic rows",
        *train_array.shape,
        len(categorical_indices),
        n_samples,
    )
    logger.debug(
        "[tabpfn] custom categorical_columns=%s categorical_indices=%s target=%r "
        "target_kind=%s schema_fingerprint=%s",
        modeled_categorical_columns,
        categorical_indices,
        target_column,
        "categorical" if target_is_categorical else "continuous",
        variable_schema_fingerprint or "unavailable",
    )
    experiment.run(
        tabpfn=model_unsupervised,
        X=train_array,
        y=np.array([]),
        attribute_names=attribute_names,
        indices=list(range(len(attribute_names))),
        categorical_features=categorical_indices,
        n_samples=n_samples,
        n_permutations=N_PERMUTATIONS,
        should_plot=False,
    )
    experiment.data = experiment.data.reset_index(drop=True)

    # See the comment in generate_tabpfn_standard: experiment.data_synthetic is
    # resampled to match len(data_real), not n_samples -- use the raw array instead.
    synthetic_values = np.asarray(experiment.synthetic_X.detach().cpu().numpy(), dtype=float)
    synthetic_encoded = pd.DataFrame(synthetic_values, columns=attribute_names)
    synthetic_data = decode_label_encoded_columns(synthetic_encoded, category_maps)
    return synthetic_data, experiment


#: Name suffix of each TabPFN data variant (``generation.tabpfn.data_variants``):
#: "raw" fits on the train split with its missing values, which TabPFN handles
#: natively; "imputed" on the imputed split every other model uses.
DATA_SUFFIX = {"raw": "_raw", "imputed": "_imputed"}

#: Where a token comes from; shown when there is none.
TOKEN_HELP = (
    "accept the license of the weights on https://ux.priorlabs.ai, copy the API key and put "
    "TABPFN_TOKEN=<key> in a .env file at the repository root"
)


def missing_weights(version: str) -> dict[Path, str]:
    """The weight files of ``version`` that are not downloaded yet, with the model that reads them.

    From v3.5 on the classifier and the regressor share one file.
    """
    from tabpfn.model_loading import resolve_model_path

    paths = {
        resolve_model_path(None, which, version)[0][0]: which
        for which in ("classifier", "regressor")
    }
    return {path: which for path, which in paths.items() if not path.exists()}


class TabPFNGenerator(Generator):
    """TabPFN's variants on the split before and/or after imputation; no search."""

    section = "tabpfn"
    # Its fits grow with the square of the column count (about 6 h per
    # replicate on the 9,000-row simulated clinical data).
    slow = True

    def enabled(self, gen_cfg: GenerationConfig) -> bool:
        return gen_cfg.tabpfn.enabled and bool(gen_cfg.tabpfn.data_variants)

    def units(self, gen_cfg: GenerationConfig) -> list[str]:
        return [
            f"tabpfn_{variant}{DATA_SUFFIX[data]}"
            for data in gen_cfg.tabpfn.data_variants
            for variant in gen_cfg.tabpfn.variants
        ]

    def restrict(self, gen_cfg: GenerationConfig, unit: str) -> None:
        variant, data = unit.removeprefix("tabpfn_").rsplit("_", 1)
        gen_cfg.tabpfn.variants, gen_cfg.tabpfn.data_variants = [variant], [data]

    def needs_imputed(self, gen_cfg: GenerationConfig) -> bool:
        return "imputed" in gen_cfg.tabpfn.data_variants

    def record_settings(self, cfg: Config, unit: str) -> dict:
        return {"family": self.section, "model_version": cfg.generation.tabpfn.model_version}

    def setup_problem(self, gen_cfg: GenerationConfig, may_download: bool) -> str | None:
        try:
            from tabpfn.browser_auth import get_cached_token
            from tabpfn_extensions import unsupervised  # noqa: F401 - only that it imports
        except ImportError as exc:
            return f"tabpfn: its packages cannot be imported ({exc}); run `uv sync`"
        version = gen_cfg.tabpfn.model_version
        try:
            missing = missing_weights(version)
        except ValueError:
            return f"tabpfn: {_unknown_version(version)}"
        if missing and not may_download:
            return (
                f"tabpfn: the {version} weights are not downloaded; run synthdata-setup where "
                "there is internet access"
            )
        # "v2" has no license to accept; downloaded weights need no token.
        if missing and version != "v2" and get_cached_token() is None:
            return f"tabpfn: no TABPFN_TOKEN to download the {version} weights with; {TOKEN_HELP}"
        return None

    def download(self, gen_cfg: GenerationConfig, log: Callable[[str], None]) -> None:
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import download_model

        version = gen_cfg.tabpfn.model_version
        for path, which in missing_weights(version).items():
            log(f"tabpfn: downloading the {version} weights to {path}")
            result = download_model(path, version=ModelVersion(version), which=which)
            if result != "ok":
                raise RuntimeError(f"{version} weights: {result[-1]}")

    def run(self, ctx: RunContext) -> None:
        config, dataset = ctx.gen_cfg.tabpfn, ctx.dataset
        set_model_version(config.model_version)
        validate_tabpfn_target(dataset.target_column, dataset.target_is_categorical)
        for data in config.data_variants:
            train = ctx.train_imputed if data == "imputed" else dataset.train_df
            shared = {
                "target_is_categorical": dataset.target_is_categorical,
                "variable_schema_fingerprint": dataset.variable_schema_fingerprint,
            }
            # top_up=False: every further batch would be a whole new fit.
            if "standard" in config.variants:
                ctx.build(
                    f"tabpfn_standard{DATA_SUFFIX[data]}",
                    lambda seed, count, train=train, shared=shared: generate_tabpfn_standard(
                        train,
                        dataset.feature_columns,
                        dataset.categorical_columns,
                        dataset.target_column,
                        count,
                        seed=seed,
                        **shared,
                    ),
                    top_up=False,
                )
            if "custom" in config.variants:
                ctx.build(
                    f"tabpfn_custom{DATA_SUFFIX[data]}",
                    lambda seed, count, train=train, shared=shared: generate_tabpfn_custom(
                        train,
                        dataset.categorical_columns,
                        dataset.target_column,
                        count,
                        seed=seed,
                        **shared,
                    ),
                    top_up=False,
                )
