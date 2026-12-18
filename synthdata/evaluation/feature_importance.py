"""Feature-importance agreement: do the same features matter on synthetic data as on real data?

The model-ranking agreement (:mod:`synthdata.evaluation.ranking_agreement`)
asks whether a user of the synthetic data would pick the same predictive
model. This step asks whether they would also reach the same conclusion
about *which features the models rely on*.

**Importance.** Every model of the ranking panel is fitted on a dataset and
its permutation importance is measured on the real holdout (Breiman 2001;
Fisher, Rudin & Dominici 2019): the values of one feature are shuffled among
the holdout rows, so the feature carries no information, and the importance
is the drop in the model's class-balanced macro AUPRC, averaged over
``importance_repeats`` shuffles. A nominal feature is shuffled as a whole
(all its one-hot columns together). Permutation importance is used because
it is the one inexpensive definition that is the same for every model family
of the panel and is tied to predictive performance on unseen real rows;
built-in tree importances and SHAP values are not comparable across
families. The row orders of the shuffles are the same for every model and
dataset, so two importance lists never differ by the luck of the shuffle.

**What is compared.** Two lists of features ordered by importance, with
measures that count the top of the list (:func:`compare`): the rank-biased
overlap of Webber, Moffat & Zobel (2010) with persistence 0.9, where the
first ten ranks carry 86% of the weight, and the share of the top 10 and
top 20 features the lists have in common. A rank correlation over the whole
list is not used: on a table with hundreds of features most importances are
indistinguishable from zero, their order is noise, and two samples of real
data then correlate at about 0.1 (docs/verification.md).

Two readouts are given for every dataset. The **consensus** list averages
each feature's importance over the panel (each model's importances scaled
to sum to 1 first): it is the list a reader would look at, and it repeats
across real samples much better than any single model's list. The
**single-model mean** compares the two datasets model by model and averages
the agreement: a lower number, but a steadier one.

**Everything is compared at half size, against a real-against-real
ceiling.** Two samples of real patients do not give the same list either,
so a dataset's agreement is only readable next to the agreement of real
data with itself. The real reference rows are split by patient into two
halves that share no patient (``importance_splits`` times), the panel is
fitted on each half, and the agreement of the two halves of a split is the
ceiling. Each dataset contributes a random half-sized piece of its rows,
whose lists are compared with every real half. Both sides of every
comparison are therefore fitted on as many rows, and the ceiling is what a
perfect generator would reach: its rows are a fresh sample, exactly as one
real half is for the other. A bootstrap resample of the real rows is not
used for the ceiling: it shares about two thirds of its patients with the
rows it is compared with and was measured to overstate the ceiling
(docs/verification.md).

Reported, never part of the generator ranking: on simulated data and on a
public dataset the measure separated a dataset with about a third of its
relationships destroyed from a sound one, and did not separate one with a
tenth destroyed.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import warnings
import zlib

import numpy as np
import pandas as pd

from synthdata.evaluation import ranking_agreement
from synthdata.evaluation.tstr import _encode_with_owners, _label_codes
from synthdata.utils import get_logger, split_replicate_name

logger = get_logger(__name__)

#: Per feature, model and dataset: the importance and its standard error
#: over the shuffles. Names every feature column.
IMPORTANCE_FILENAME = "feature_importance.csv"
#: Per dataset and readout: the agreement with the real halves.
AGREEMENT_FILENAME = "feature_importance_agreement.csv"
#: The real-against-real ceiling and the level of two unrelated lists.
CEILING_FILENAME = "feature_importance_ceiling.csv"

#: Prefix of the panel fitted on one half of the real reference rows:
#: ``real_half_<split>_a`` and ``real_half_<split>_b``.
HALF_PREFIX = "real_half_"
#: Prefix of a ceiling row of the agreement table: the two halves of one split.
SPLIT_PREFIX = "real_half_split_"
#: The two summary readouts (the other values of ``scope`` are panel model names).
CONSENSUS = "consensus"
SINGLE_MODEL_MEAN = "single_model_mean"
#: Persistence of the rank-biased overlap: the first ten ranks carry 86% of the weight.
PERSISTENCE = 0.9
#: The measures of :func:`compare`, in table order.
MEASURES = ("rank_biased_overlap", "top10_overlap", "top20_overlap")
_TOP_K = {"top10_overlap": 10, "top20_overlap": 20}
#: Pairs of unrelated lists drawn for the chance level.
CHANCE_DRAWS = 200
#: Upper size of one stacked prediction matrix, in bytes.
_BATCH_BYTES = 2e8

_SHUFFLE_STREAM = 0xF1A0
_SPLIT_STREAM = 0xF1A1
_PIECE_STREAM = 0xF1A2
_TIE_STREAM = 0xF1A3
_CHANCE_STREAM = 0xF1A4


@dataclasses.dataclass
class ImportanceRun:
    """Permutation importances of the panel fitted on one dataset."""

    #: Feature columns, in table order.
    features: list
    #: ``{model: importance of each feature}`` (mean drop in macro AUPRC).
    importance: dict = dataclasses.field(default_factory=dict)
    #: ``{model: standard error of that mean over the shuffles}``.
    standard_error: dict = dataclasses.field(default_factory=dict)
    #: ``{model: macro AUPRC on the unshuffled holdout}``.
    base_score: dict = dataclasses.field(default_factory=dict)
    #: ``{model: error}`` of the models that could not be fitted.
    errors: dict = dataclasses.field(default_factory=dict)
    #: Rows the fits could use.
    fit_rows: int = 0
    #: Why no model could be fitted on these rows at all (a property of the
    #: rows, not of a model), else None.
    failed: str | None = None


def shuffle_orders(n_rows: int, repeats: int, seed: int) -> np.ndarray:
    """The row orders of the shuffles, ``(repeats, n_rows)``: a function of the
    seed and the holdout size only, so every model and dataset is measured
    with the same shuffles."""
    return np.stack(
        [
            np.random.default_rng([_SHUFFLE_STREAM, seed, r]).permutation(n_rows)
            for r in range(repeats)
        ]
    )


def permutation_importance(
    predict, x_holdout: np.ndarray, labels: np.ndarray, column_sets: list, orders: np.ndarray
) -> tuple[np.ndarray, float]:
    """Drop in class-balanced macro AUPRC when a feature's columns are shuffled.

    ``predict(matrix)`` returns class probabilities with one column per class
    code of ``labels``. ``column_sets[i]`` holds the columns of feature i in
    ``x_holdout``; they are shuffled together with each row order of
    ``orders``. Returns ``(drops with shape (features, repeats), unshuffled
    score)``. scikit-learn's ``permutation_importance`` is not used because
    it shuffles one input column at a time (a nominal feature is several
    one-hot columns here), draws its own row orders per call, and takes one
    estimator's ``predict``, where the panel's class columns must first be
    mapped to the holdout's classes; ``tests/unit/test_feature_importance.py``
    checks this function against it on numeric features.
    """
    from sklearn.utils.class_weight import compute_sample_weight

    from synthdata.evaluation.primary import weighted_macro_auprc

    weights = compute_sample_weight("balanced", labels)[None, :]

    def score(proba: np.ndarray) -> float:
        return float(weighted_macro_auprc(labels, proba, weights)[0])

    n_rows = len(x_holdout)
    base = score(predict(x_holdout))
    drops = np.zeros((len(column_sets), len(orders)))
    jobs = [(f, r) for f in range(len(column_sets)) for r in range(len(orders))]
    batch = int(max(1, min(16, _BATCH_BYTES // max(1, x_holdout.nbytes))))
    stacked = np.tile(x_holdout, (min(batch, max(1, len(jobs))), 1))
    for start in range(0, len(jobs), batch):
        chunk = jobs[start : start + batch]
        for k, (f, r) in enumerate(chunk):
            columns = column_sets[f]
            stacked[k * n_rows : (k + 1) * n_rows][:, columns] = x_holdout[
                np.ix_(orders[r], columns)
            ]
        proba = predict(stacked[: len(chunk) * n_rows])
        for k, (f, r) in enumerate(chunk):
            drops[f, r] = base - score(proba[k * n_rows : (k + 1) * n_rows])
            columns = column_sets[f]
            stacked[k * n_rows : (k + 1) * n_rows][:, columns] = x_holdout[:, columns]
    return drops, base


def panel_importance(
    fit_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_column: str,
    nominal_columns: list,
    classes: list,
    seed: int,
    repeats: int,
    models: dict | None = None,
) -> ImportanceRun:
    """Fit every panel model on ``fit_df`` and measure its permutation
    importances on ``holdout_df``.

    Labels, encoding and class-balanced row weights are those of
    :func:`synthdata.evaluation.ranking_agreement.panel_proba`. A model that
    cannot be fitted is reported in ``errors`` and left out; fit rows with
    fewer than two target classes set ``failed`` and measure nothing. The optional
    TabPFN panel model is never part of this step: one importance needs a
    prediction of the holdout per feature and shuffle.
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.utils.class_weight import compute_sample_weight

    y_fit = _label_codes(fit_df[target_column], classes)
    fit_df = fit_df[y_fit.notna()]
    y_fit = y_fit[y_fit.notna()].astype(int).to_numpy()
    y_true = _label_codes(holdout_df[target_column], classes)
    if y_true.isna().any():
        raise ValueError(f"{target_column!r} has values outside the training classes {classes}")
    y_true = y_true.astype(int).to_numpy()
    features = [c for c in fit_df.columns if c != target_column]
    run = ImportanceRun(features=features, fit_rows=len(fit_df))
    models = models if models is not None else ranking_agreement.panel(seed)
    models = {n: m for n, m in models.items() if not getattr(m, "takes_codes", False)}
    present = np.unique(y_fit)
    if len(present) < 2:
        # A fit set with one class predicts that class whatever the features
        # hold: there is no importance to measure. The rows fail, not the models.
        run.failed = "fewer than two target classes in the fit rows"
        return run

    x_fit, x_holdout, owners = _encode_with_owners(
        fit_df[features], holdout_df[features], nominal_columns
    )
    owners = np.asarray(owners, dtype=object)
    column_sets = [np.flatnonzero(owners == feature) for feature in features]
    x_fit, x_holdout = x_fit.to_numpy(), x_holdout.to_numpy()
    orders = shuffle_orders(len(x_holdout), repeats, seed)
    local = np.searchsorted(present, y_fit)
    sample_weight = compute_sample_weight("balanced", y_fit)
    for name, model in models.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                ranking_agreement._fit_weighted(model, x_fit, local, sample_weight)
                columns = present[np.asarray(model.classes_, dtype=int)]

                def predict(matrix, model=model, columns=columns):
                    proba = np.zeros((len(matrix), len(classes)))
                    proba[:, columns] = model.predict_proba(matrix)
                    return proba

                drops, base = permutation_importance(
                    predict, x_holdout, y_true, column_sets, orders
                )
        except Exception as err:  # noqa: BLE001 -- one model must not cost the rest of the panel
            # The message goes to the log only: it can quote data values.
            logger.warning("[feature importance] %s could not be measured: %s", name, err)
            run.errors[name] = type(err).__name__
            continue
        if not np.isfinite(drops).all():
            run.errors[name] = "non-finite importances"
            continue
        run.importance[name] = drops.mean(axis=1)
        run.standard_error[name] = (
            drops.std(axis=1, ddof=1) / np.sqrt(drops.shape[1])
            if drops.shape[1] > 1
            else np.full(len(drops), np.nan)
        )
        run.base_score[name] = base
    return run


def half_split(
    frame: pd.DataFrame, patient_ids: pd.Series | None, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two halves of the rows that share no patient: the patients are put in
    random order and the first half of them (rounded down) goes to the first
    part. Without patient ids each row is its own patient."""
    keys = (
        patient_ids.loc[frame.index].to_numpy()
        if patient_ids is not None
        else np.arange(len(frame))
    )
    codes, patients = pd.factorize(keys)
    first = rng.permutation(len(patients))[: len(patients) // 2]
    mask = np.isin(codes, first)
    return frame[mask], frame[~mask]


def consensus(importance: dict, models: list) -> np.ndarray:
    """The panel's consensus importances: each model's importances with
    negative values (a feature whose shuffling happened to help) set to 0
    and scaled to sum to 1, then averaged over ``models``. A model without
    one positive importance adds zeros."""
    parts = []
    for model in models:
        values = np.clip(np.asarray(importance[model], dtype=float), 0.0, None)
        total = values.sum()
        parts.append(values / total if total > 0 else values)
    return np.mean(parts, axis=0)


def ranking(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Feature positions by falling importance. Equal importances (a small
    tree gives an exact zero to every feature it does not use) are put in
    random order, so that tied features cannot agree by their position in
    the table."""
    return np.lexsort((rng.random(len(values)), -np.asarray(values, dtype=float)))


def rank_biased_overlap(
    first: np.ndarray, second: np.ndarray, persistence: float = PERSISTENCE
) -> float:
    """Rank-biased overlap of two rankings of the same items (Webber, Moffat &
    Zobel 2010, equation 7 summed to the full depth n, plus the weight
    ``persistence**n`` of the depths beyond n, where two lists of the same
    items agree in full): 1 for identical rankings, near 0 for unrelated
    long ones. ``first`` and ``second`` list item numbers 0..n-1, best first.
    """
    n = len(first)
    if n == 0:
        return float("nan")
    position = np.empty((2, n), dtype=int)
    position[0, first] = np.arange(n)
    position[1, second] = np.arange(n)
    # An item is in both prefixes of depth d once d passes its later position.
    overlap = np.cumsum(np.bincount(position.max(axis=0), minlength=n))
    depth = np.arange(1, n + 1)
    weights = persistence ** (depth - 1)
    return float((1 - persistence) * np.sum(weights * overlap / depth) + persistence**n)


def compare(first: np.ndarray, second: np.ndarray, rng: np.random.Generator) -> dict:
    """Agreement of two importance vectors over the same features: the
    rank-biased overlap and the shared share of the top 10 and top 20 (NaN
    when the table has no more features than that)."""
    a, b = ranking(first, rng), ranking(second, rng)
    out = {"rank_biased_overlap": rank_biased_overlap(a, b)}
    for name, k in _TOP_K.items():
        out[name] = len(set(a[:k]) & set(b[:k])) / k if len(a) > k else float("nan")
    return out


def chance_level(n_features: int, seed: int) -> dict:
    """Mean of each measure over pairs of unrelated random lists of
    ``n_features`` features. This is the level of two lists that have
    nothing to do with each other, not of a dataset without any relation
    between features and target: models fitted on such a dataset are still
    measured on the real holdout, where a truly predictive feature they
    happen to use gets a real drop, so its lists lean toward the real ones.
    The independent-marginals baseline is that floor, measured."""
    rng = np.random.default_rng([_CHANCE_STREAM, seed])
    rows = [
        compare(rng.random(n_features), rng.random(n_features), rng) for _ in range(CHANCE_DRAWS)
    ]
    return {m: float(np.mean([row[m] for row in rows])) for m in MEASURES}


def _tie_rng(seed: int, *names: str) -> np.random.Generator:
    return np.random.default_rng([_TIE_STREAM, seed, zlib.crc32("\x1f".join(names).encode())])


def _scopes(
    run_a: ImportanceRun, run_b: ImportanceRun, models: list, seed: int, label: str
) -> dict:
    """``{scope: measures}`` of two runs: the consensus, every model, and the
    mean over the models."""
    out = {
        CONSENSUS: compare(
            consensus(run_a.importance, models),
            consensus(run_b.importance, models),
            _tie_rng(seed, label, CONSENSUS),
        )
    }
    for model in models:
        out[model] = compare(
            run_a.importance[model], run_b.importance[model], _tie_rng(seed, label, model)
        )
    out[SINGLE_MODEL_MEAN] = {
        m: float(np.mean([out[model][m] for model in models])) for m in MEASURES
    }
    return out


def between_models(run: ImportanceRun, models: list, seed: int, label: str) -> float:
    """Mean rank-biased overlap between the lists of two different panel
    models fitted on the same rows: how much the choice of model moves the
    list on this dataset."""
    values = [
        compare(run.importance[a], run.importance[b], _tie_rng(seed, label, a, b))[
            "rank_biased_overlap"
        ]
        for a, b in itertools.combinations(models, 2)
    ]
    return float(np.mean(values)) if values else float("nan")


def agreement_tables(
    runs: dict, n_splits: int, models: list, seed: int, size_matched: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The agreement table and the ceiling table.

    ``runs``: ``{name: ImportanceRun}`` with the real halves
    (``real_half_<k>_a`` / ``_b``) and the datasets. Agreement table: one
    row per dataset and scope (:data:`CONSENSUS`, :data:`SINGLE_MODEL_MEAN`,
    then every model) with the mean of each measure over the real halves,
    the standard deviation, lowest and highest of the rank-biased overlap
    over them, and ``between_models``; the ceiling splits are rows named
    ``real_half_split_<k>``. Ceiling table: mean, lowest and highest of
    each measure over the splits, for the two summary scopes, next to the
    chance level. ``size_matched``: ``{dataset: whether its piece is as large
    as a real half}`` (a dataset it does not name counts as matched).
    """
    size_matched = size_matched or {}
    # A split keeps its own number when an earlier one is left out, so that
    # ``real_half_split_<k>`` always names the halves ``real_half_<k>_a/_b``.
    halves = [
        (k, f"{HALF_PREFIX}{k}_a", f"{HALF_PREFIX}{k}_b")
        for k in range(n_splits)
        if f"{HALF_PREFIX}{k}_a" in runs and f"{HALF_PREFIX}{k}_b" in runs
    ]
    real_names = [name for _, a, b in halves for name in (a, b)]
    scope_order = [CONSENSUS, SINGLE_MODEL_MEAN, *models]
    rows = []
    for k, a, b in halves:
        scopes = _scopes(runs[a], runs[b], models, seed, f"{a}|{b}")
        spread = float(np.mean([between_models(runs[name], models, seed, name) for name in (a, b)]))
        for scope in scope_order:
            rows.append(
                {
                    "dataset": f"{SPLIT_PREFIX}{k}",
                    "scope": scope,
                    **scopes[scope],
                    "rank_biased_overlap_sd": np.nan,
                    "rank_biased_overlap_min": scopes[scope]["rank_biased_overlap"],
                    "rank_biased_overlap_max": scopes[scope]["rank_biased_overlap"],
                    "n_comparisons": 1,
                    "between_models": spread,
                    "fit_rows": int(np.mean([runs[a].fit_rows, runs[b].fit_rows])),
                    "size_matched": True,
                }
            )
    for name, run in runs.items():
        if name.startswith(HALF_PREFIX) or not real_names:
            continue
        per_half = [_scopes(runs[real], run, models, seed, f"{real}|{name}") for real in real_names]
        spread = between_models(run, models, seed, name)
        for scope in scope_order:
            overlaps = [half[scope]["rank_biased_overlap"] for half in per_half]
            rows.append(
                {
                    "dataset": name,
                    "scope": scope,
                    **{
                        m: float(np.nanmean([half[scope][m] for half in per_half]))
                        if not np.all(np.isnan([half[scope][m] for half in per_half]))
                        else np.nan
                        for m in MEASURES
                    },
                    "rank_biased_overlap_sd": float(np.std(overlaps, ddof=1))
                    if len(overlaps) > 1
                    else np.nan,
                    "rank_biased_overlap_min": float(np.min(overlaps)),
                    "rank_biased_overlap_max": float(np.max(overlaps)),
                    "n_comparisons": len(per_half),
                    "between_models": spread,
                    "fit_rows": run.fit_rows,
                    # A piece smaller than a real half (a dataset with fewer
                    # rows than the real reference) is fitted on fewer rows.
                    "size_matched": bool(size_matched.get(name, True)),
                }
            )
    columns = [
        "dataset", "scope", *MEASURES, "rank_biased_overlap_sd",
        "rank_biased_overlap_min", "rank_biased_overlap_max", "n_comparisons",
        "between_models", "fit_rows", "size_matched",
    ]  # fmt: skip
    table = pd.DataFrame(rows, columns=columns)

    n_features = len(next(iter(runs.values())).features) if runs else 0
    chance = chance_level(n_features, seed) if n_features else dict.fromkeys(MEASURES, np.nan)
    ceiling_rows = []
    splits = table[table["dataset"].str.startswith(SPLIT_PREFIX)]
    for scope in (CONSENSUS, SINGLE_MODEL_MEAN):
        part = splits[splits["scope"] == scope]
        for measure in MEASURES:
            values = part[measure].dropna()
            if values.empty:
                continue
            ceiling_rows.append(
                {
                    "scope": scope,
                    "measure": measure,
                    "mean": float(values.mean()),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "n_splits": int(len(values)),
                    "chance": chance[measure],
                }
            )
    ceiling = pd.DataFrame(
        ceiling_rows, columns=["scope", "measure", "mean", "min", "max", "n_splits", "chance"]
    )
    return table, ceiling


def importance_table(runs: dict, models: list) -> pd.DataFrame:
    """Every importance, long: ``dataset, model, feature, importance,
    standard_error`` (the consensus has no standard error). Names every
    feature column, so the file is not for sharing outside the group that
    may see the data's structure."""
    parts = []
    for name, run in runs.items():
        for model in models:
            parts.append(
                pd.DataFrame(
                    {
                        "dataset": name,
                        "model": model,
                        "feature": run.features,
                        "importance": run.importance[model],
                        "standard_error": run.standard_error[model],
                    }
                )
            )
        parts.append(
            pd.DataFrame(
                {
                    "dataset": name,
                    "model": CONSENSUS,
                    "feature": run.features,
                    "importance": consensus(run.importance, models),
                    "standard_error": np.nan,
                }
            )
        )
    columns = ["dataset", "model", "feature", "importance", "standard_error"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def _importance_task(holdout_df, target, nominal_columns, classes, seed, repeats, fit_df):
    return panel_importance(fit_df, holdout_df, target, nominal_columns, classes, seed, repeats)


def run_feature_importance(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset,
    agreement_cfg,
    seed: int,
    compute_cfg=None,
    reference_rows: int | None = None,
) -> dict:
    """Permutation importances of the panel on halves of the real reference
    rows and on a half-sized piece of every dataset, and their agreement.

    ``reference_rows`` as in
    :func:`synthdata.evaluation.ranking_agreement.run_ranking_agreement`.
    Returns ``{"agreement": table, "ceiling": table, "importance": table}``
    (:func:`agreement_tables`, :func:`importance_table`), or ``{}`` when the
    step is off, the target is not categorical, there is no test split, or
    no real half could be measured. A dataset whose rows cannot be used
    (a missing column, fewer than two target classes in its piece) is logged
    and left out, as is a split of the real rows with such a half; a panel model that fails on any dataset is left out of
    every comparison, so that all are compared on the same models.
    """
    from synthdata.compute import run_per_model
    from synthdata.config import ComputeConfig
    from synthdata.evaluation.tstr import target_classes

    if not (agreement_cfg.enabled and agreement_cfg.feature_importance):
        return {}
    if not dataset.target_is_categorical:
        logger.info("[feature importance] needs a categorical target; skipping")
        return {}
    if dataset.test_imputed_df is None or dataset.test_imputed_df.empty:
        logger.warning("[feature importance] needs a test split; skipping")
        return {}

    target = dataset.target_column
    train_df = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
    test_df = dataset.test_imputed_df
    classes = target_classes(train_df[target], target in dataset.ordinal_columns)
    patient_ids = dataset.patient_ids
    if reference_rows is None:
        reference_rows = len(train_df)
    reference_df = ranking_agreement.subsample_patients(train_df, patient_ids, reference_rows, seed)

    n_splits = agreement_cfg.importance_splits
    tasks: dict = {}
    half_sizes = []
    for k in range(n_splits):
        first, second = half_split(
            reference_df, patient_ids, np.random.default_rng([_SPLIT_STREAM, seed, k])
        )
        tasks[f"{HALF_PREFIX}{k}_a"] = (first,)
        tasks[f"{HALF_PREFIX}{k}_b"] = (second,)
        half_sizes += [len(first), len(second)]
    # Every dataset gives a piece as large as a real half, drawn by row.
    piece = int(round(float(np.mean(half_sizes)))) if half_sizes else 0
    size_matched = {}
    for name, syn_df in synthetic_datasets.items():
        missing = [c for c in train_df.columns if c not in syn_df.columns]
        if missing:
            # The output checks report the columns; the other datasets keep their rows.
            logger.warning(
                "[feature importance] %s is left out: it lacks %d of the real columns",
                name,
                len(missing),
            )
            continue
        frame = syn_df[train_df.columns]
        if len(frame) > piece:
            state = np.random.default_rng([_PIECE_STREAM, seed, zlib.crc32(name.encode())])
            frame = frame.iloc[np.sort(state.choice(len(frame), size=piece, replace=False))]
        elif len(frame) < piece:
            logger.warning(
                "[feature importance] %s has %d rows, fewer than the %d of a real half: its "
                "models are fitted on fewer rows than the real ones (size_matched is false)",
                name,
                len(frame),
                piece,
            )
        size_matched[name] = len(frame) == piece
        tasks[name] = (frame,)

    run = run_per_model(
        functools.partial(
            _importance_task,
            test_df,
            target,
            dataset.nominal_columns,
            classes,
            seed,
            agreement_cfg.importance_repeats,
        ),
        tasks,
        compute_cfg or ComputeConfig(workers=1),
        n_columns=train_df.shape[1],
        label="feature importance",
    )
    runs = {}
    for name, result in run.results.items():
        if result.failed:
            logger.warning("[feature importance] %s is left out: %s", name, result.failed)
        else:
            runs[name] = result
    panel_models = [
        n for n, m in ranking_agreement.panel(seed).items() if not getattr(m, "takes_codes", False)
    ]
    failed = sorted({model for r in runs.values() for model in r.errors})
    models = [m for m in panel_models if m not in failed]
    if failed:
        logger.warning(
            "[feature importance] left out of every comparison, because they could not be "
            "measured on at least one dataset: %s",
            failed,
        )
    usable = {name: r for name, r in runs.items() if all(model in r.importance for model in models)}
    if not models or not any(
        f"{HALF_PREFIX}{k}_a" in usable and f"{HALF_PREFIX}{k}_b" in usable for k in range(n_splits)
    ):
        logger.warning("[feature importance] no split of the real rows could be measured")
        return {}
    table, ceiling = agreement_tables(usable, n_splits, models, seed, size_matched)
    return {
        "agreement": table,
        "ceiling": ceiling,
        "importance": importance_table(usable, models),
    }


def separates_marginals(table: pd.DataFrame | None, ceiling: pd.DataFrame | None) -> bool | None:
    """Whether every independent-marginals baseline's consensus rank-biased
    overlap is below the lowest ceiling value: only then does a low value in
    the table mean something. None without the baseline or the ceiling."""
    from synthdata.evaluation.baselines import baseline_name

    if table is None or table.empty or ceiling is None or ceiling.empty:
        return None
    floor = ceiling[(ceiling["scope"] == CONSENSUS) & (ceiling["measure"] == "rank_biased_overlap")]
    rows = table[
        (table["scope"] == CONSENSUS)
        & [
            split_replicate_name(str(name))[0] == baseline_name("marginals")
            for name in table["dataset"]
        ]
    ]
    values = rows["rank_biased_overlap"].dropna()
    if floor.empty or values.empty:
        return None
    return bool((values < float(floor["min"].iloc[0])).all())


def baseline_checks(result: dict) -> list:
    """Known answers of the two baselines, as rows of ``checks.csv``.

    A copy of the training rows must agree with the real halves as two real
    halves agree with each other: its consensus rank-biased overlap must
    reach the lowest value between the two halves of a split. Independent
    marginals hold no relation between the features and the target, so
    theirs must stay below that value. Both are judged by their mean over
    the real halves, with no allowance for noise, on purpose: on data with
    a weak signal the ceiling is itself near the level of a dataset without
    any relation, the marginals then reach it, and the warning says what is
    true there, that the measure cannot tell such a dataset from real data
    (the report repeats it above the table). An allowance wide enough to
    silence that case (the range over the halves) was tried and no longer
    warned for marginals that agreed as well as real rows. The range is
    printed in the detail. Empty without both a ceiling and the baselines.
    """
    from synthdata.evaluation.baselines import baseline_name
    from synthdata.evaluation.checks import _row

    table, ceiling = result.get("agreement"), result.get("ceiling")
    if table is None or table.empty or ceiling is None or ceiling.empty:
        return []
    floor = ceiling[(ceiling["scope"] == CONSENSUS) & (ceiling["measure"] == "rank_biased_overlap")]
    if floor.empty:
        return []
    limit = float(floor["min"].iloc[0])
    rows = []
    shown = table[(table["scope"] == CONSENSUS) & ~table["dataset"].str.startswith(SPLIT_PREFIX)]
    for row in shown.to_dict("records"):
        kind = split_replicate_name(row["dataset"])[0]
        value = row["rank_biased_overlap"]
        if np.isnan(value):
            continue
        low, high = row["rank_biased_overlap_min"], row["rank_biased_overlap_max"]
        spread = f" (over the real halves: {low:.2f} to {high:.2f})"
        if kind == baseline_name("train_copy"):
            rows.append(
                _row(
                    "feature_importance_copy_at_ceiling",
                    row["dataset"],
                    value >= limit,
                    value,
                    limit,
                    "Rank-biased overlap of the train copy's consensus feature importances "
                    "with the real halves should reach the lowest value between two real halves"
                    + spread,
                )
            )
        elif kind == baseline_name("marginals"):
            rows.append(
                _row(
                    "feature_importance_marginals_below_ceiling",
                    row["dataset"],
                    value < limit,
                    value,
                    limit,
                    "Rank-biased overlap of the independent marginals' consensus feature "
                    "importances with the real halves should stay below the lowest value "
                    "between two real halves; if it does not, the measure does not separate "
                    "a dataset without any relation to the target from real data here" + spread,
                )
            )
    return rows
