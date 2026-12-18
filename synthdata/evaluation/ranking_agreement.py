"""Model-ranking agreement: do predictive models rank on synthetic data as on real data?

A synthetic dataset stands in for the real one when conclusions drawn from it
carry over. The conclusion checked here is "which predictive model is
better": a fixed panel of classifiers (:func:`panel`) is ranked three ways
and the rankings are compared.

- **Real** (the reference): each panel model is fitted on the real training
  rows and scored on the real holdout.
- **TSTR**: fitted on the synthetic dataset, scored on the real holdout.
- **Synthetic only**: fitted on 80% of the synthetic rows and scored on the
  other 20% (the split of TSTS, :mod:`synthdata.evaluation.custom_eval`).
  This is the only ranking a user of the released data can compute, and it
  is the setting of the Synthetic Ranking Agreement of Jordon, Yoon & van
  der Schaar (2018, arXiv 1806.11345).

**Training sizes are matched.** How many rows a model is fitted on moves the
ranking itself (flexible models gain more from more rows), so each ranking
is compared with a real ranking fitted on as many rows: TSTR with the panel
fitted on all the real reference rows, synthetic only with the panel fitted
on 80% of them (split by patient), both scored on the holdout. The real
reference rows are the training rows, or a patient-level subsample of them
when the datasets are smaller (``generation.n_samples``); a dataset of
another size is marked ``size_matched`` false. The number of *scored* rows
differs between the holdout and a dataset's own 20%: that changes the
noise of a ranking, not what it estimates, and the intervals and the
ceiling runs (same split sizes as the datasets) carry it.

Every model is scored by macro AUPRC (the pipeline's primary utility score)
and fitted with class-balanced row weights, as every other predictive fit
of the pipeline. The measures (:func:`agreement`) are Kendall's tau-b and
Spearman's rho from SciPy, Jordon's Synthetic Ranking Agreement (the share
of ordered model pairs that both rankings order the same way), and the
selection regret (the real score given up by choosing the model that looks
best on the other ranking).

Two sources of noise are reported. The holdout is finite: a patient
bootstrap of the holdout (and of each dataset's own scored rows) gives each
measure an interval (:func:`bootstrap_agreement`). And a second real sample
would not reproduce the real ranking exactly either, so each comparison has
a real-against-real ceiling. For TSTR the panel is refitted on
patient-bootstrap resamples of the real reference rows
(:func:`resample_training_rows`). For the synthetic-only ranking it is
refitted on other 80/20 splits of those rows: a resample repeats rows, and a
dataset's own 80/20 split never holds repeated rows. Against truly
independent samples of generated data the resample ceiling was unbiased for
TSTR and clearly too low for the synthetic-only ranking, where the re-split
ceiling was unbiased (docs/verification.md has the numbers).
"""

import dataclasses
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from synthdata.evaluation.tstr import _encode, _label_codes
from synthdata.utils import category_labels, get_logger, split_replicate_name

logger = get_logger(__name__)

#: Name of the reference run (the panel fitted on the real training rows).
REAL = "real_train"
#: Prefixes of the ceiling runs: the panel fitted on a patient-bootstrap
#: resample of the real reference rows (the TSTR ceiling), and fitted on
#: another 80/20 split of those rows (the synthetic-only ceiling).
RESAMPLE_PREFIX = "real_resample_"
RESPLIT_PREFIX = "real_resplit_"
CEILING_PREFIXES = (RESAMPLE_PREFIX, RESPLIT_PREFIX)
#: The two rankings compared with the reference.
TSTR = "tstr"
SYNTHETIC_ONLY = "synthetic_only"
COMPARISONS = (TSTR, SYNTHETIC_ONLY)
#: The measures of :func:`agreement`, in table order.
MEASURES = ("kendall_tau", "spearman_rho", "ranking_agreement", "selection_regret")
#: Share of a dataset held back to score its synthetic-only fits (as TSTS).
SCORE_FRACTION = 0.2
#: Fewest panel models scored on both sides for a rank correlation to be reported.
MIN_MODELS = 3
#: Two-sided confidence level of the bootstrap intervals.
CONFIDENCE = 0.95

_CHUNK = 200
_OWN_ROWS_STREAM = 0x5A4D
_RESAMPLE_STREAM = 0xCE11
_SUBSAMPLE_STREAM = 0x5B5A


def _worker_threads() -> int | None:
    """The thread limit of this process, for a library that does not read it.

    A model's process is limited to ``compute.cores_per_worker`` threads
    through ``OMP_NUM_THREADS`` (:mod:`synthdata.compute`). LightGBM's
    scikit-learn wrapper ignores that variable and takes every physical core
    unless told otherwise, so several workers at once would each start a
    full set of threads; oversubscribed that way a fit that takes a fraction
    of a second was seen to take minutes. None (no limit set): its default.
    """
    value = os.environ.get("OMP_NUM_THREADS", "")
    return int(value) if value.isdigit() and int(value) > 0 else None


def panel(seed: int, tabpfn: bool = False) -> dict:
    """The fixed panel: ``{name: unfitted scikit-learn-style classifier}``.

    Sixteen configurations across model families and complexity, none tuned:
    the panel is a ruler for the data, so its settings never change with the
    dataset. Models that need scaled inputs get a ``StandardScaler`` fitted on
    their own fit rows. k-nearest neighbours is left out because it cannot
    take row weights. ``xgb_depth4`` has the settings of the pipeline's fixed
    TSTR classifier (:data:`synthdata.evaluation.tstr.XGB_PARAMS`).
    ``tabpfn`` adds TabPFN as a seventeenth model (:class:`TabPFNPanelModel`;
    needs the optional install and, beyond about 1,000 rows, a GPU).
    """
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    from synthdata.evaluation.tstr import XGB_PARAMS

    def scaled(model):
        return make_pipeline(StandardScaler(), model)

    def xgb(depth):
        return XGBClassifier(**{**XGB_PARAMS, "max_depth": depth}, random_state=seed)

    models = {
        "logistic_c0.01": scaled(LogisticRegression(C=0.01, max_iter=1000)),
        "logistic_c1": scaled(LogisticRegression(C=1.0, max_iter=1000)),
        "logistic_c100": scaled(LogisticRegression(C=100.0, max_iter=1000)),
        "naive_bayes": GaussianNB(),
        "tree_depth3": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "tree_leaf5": DecisionTreeClassifier(min_samples_leaf=5, random_state=seed),
        "forest_depth4": RandomForestClassifier(n_estimators=300, max_depth=4, random_state=seed),
        "forest_full": RandomForestClassifier(n_estimators=300, random_state=seed),
        "extra_trees": ExtraTreesClassifier(n_estimators=300, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
        "xgb_depth2": xgb(2),
        "xgb_depth4": xgb(4),
        "xgb_depth8": xgb(8),
        "lightgbm": LGBMClassifier(
            random_state=seed, deterministic=True, verbose=-1, n_jobs=_worker_threads()
        ),
        "mlp_100": scaled(MLPClassifier(hidden_layer_sizes=(100,), random_state=seed)),
        "mlp_100_100": scaled(MLPClassifier(hidden_layer_sizes=(100, 100), random_state=seed)),
    }
    if tabpfn:
        models["tabpfn"] = TabPFNPanelModel(seed)
    return models


class TabPFNPanelModel:
    """TabPFN's classifier as a panel model.

    TabPFN is a pretrained network that predicts from the fit rows in one
    forward pass and takes no row weights (``TabPFNClassifier.fit(X, y)``),
    so it is the one panel model not fitted with class-balanced weights. Its
    own counterpart is used instead: ``balance_probabilities=True`` rescales
    the predicted probabilities by the fit rows' class frequencies. It gets
    the columns as they are, nominal ones as integer codes named as
    categorical, as its documentation asks, not the one-hot columns the
    other models get. The library's row and column limits are left on: a
    dataset beyond them is reported as this model's error, not forced
    through.
    """

    #: Read by :func:`panel_proba`: this model takes the coded columns.
    takes_codes = True

    def __init__(self, seed: int):
        self.seed = seed

    def fit(self, x, y, sample_weight=None, categorical_indices=()):
        from tabpfn import TabPFNClassifier

        self.model_ = TabPFNClassifier(
            balance_probabilities=True,
            categorical_features_indices=list(categorical_indices),
            random_state=self.seed,
        )
        self.model_.fit(x, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x):
        return self.model_.predict_proba(x)


def _coded(train: pd.DataFrame, test: pd.DataFrame, nominal_columns: list) -> tuple:
    """The columns as numbers, nominal and non-numeric ones as integer codes
    of the fit rows' levels (a level only the scored rows hold is missing):
    ``(fit matrix, scored matrix, positions of the coded columns)``."""
    coded = [
        c
        for c in train.columns
        if c in nominal_columns or not pd.api.types.is_numeric_dtype(train[c])
    ]
    x_train, x_test = train.copy(), test[train.columns].copy()
    for column in coded:
        levels = pd.Index(category_labels(train[column]).dropna().unique()).sort_values()
        for frame in (x_train, x_test):
            codes = levels.get_indexer(category_labels(frame[column]))
            frame[column] = np.where(codes < 0, np.nan, codes)
    positions = [list(train.columns).index(c) for c in coded]
    return x_train.astype(float).to_numpy(), x_test.astype(float).to_numpy(), positions


def _fit_weighted(model, x, y, sample_weight, **fit_params) -> None:
    """``model.fit`` with row weights, routed to the last step of a pipeline."""
    from sklearn.pipeline import Pipeline

    if fit_params:
        model.fit(x, y, sample_weight=sample_weight, **fit_params)
    elif isinstance(model, Pipeline):
        model.fit(x, y, **{f"{model.steps[-1][0]}__sample_weight": sample_weight})
    else:
        model.fit(x, y, sample_weight=sample_weight)


def panel_proba(
    fit_df: pd.DataFrame,
    score_df: pd.DataFrame,
    target_column: str,
    nominal_columns: list,
    classes: list,
    seed: int,
    models: dict | None = None,
    extra_score_dfs: tuple = (),
) -> tuple[np.ndarray, dict, dict]:
    """Fit every panel model on ``fit_df`` and predict ``score_df``.

    Returns ``(class codes of the scored rows, {model: probabilities with one
    column per entry of classes}, {model: error})``. The label handling, the
    encoding and the class-balanced row weights are those of
    :func:`synthdata.evaluation.tstr.tstr_predictor`: fit rows with a label
    outside ``classes`` are dropped, and a fit set that lacks a class gives
    that class probability 0. A model that cannot be fitted (for example a
    linear model on rows with missing values) is reported in the errors and
    left out; the others are kept. With ``extra_score_dfs`` (more frames to
    predict with the same fits) each model's entry is a list: the
    probabilities for ``score_df``, then for each extra frame.
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.utils.class_weight import compute_sample_weight

    y_fit = _label_codes(fit_df[target_column], classes)
    fit_df = fit_df[y_fit.notna()]
    y_fit = y_fit[y_fit.notna()].astype(int).to_numpy()
    y_true = _label_codes(score_df[target_column], classes)
    if y_true.isna().any():
        raise ValueError(f"{target_column!r} has values outside the training classes {classes}")
    y_true = y_true.astype(int).to_numpy()
    present = np.unique(y_fit)
    if len(present) == 0:
        raise ValueError(f"fit set has no rows with a target in {classes}")

    features = [c for c in fit_df.columns if c != target_column]
    scored = [score_df, *extra_score_dfs]
    models = models if models is not None else panel(seed)
    x_fit, one_hot, codes_fit, codes, positions = None, [], None, [], []
    if any(not getattr(m, "takes_codes", False) for m in models.values()):
        for frame in scored:
            x_fit, x_score = _encode(fit_df[features], frame[features], nominal_columns)
            one_hot.append(x_score)
    if any(getattr(m, "takes_codes", False) for m in models.values()):
        for frame in scored:
            codes_fit, x_score, positions = _coded(
                fit_df[features], frame[features], nominal_columns
            )
            codes.append(x_score)
    local = np.searchsorted(present, y_fit)
    sample_weight = compute_sample_weight("balanced", y_fit)

    probabilities, errors = {}, {}
    for name, model in models.items():
        takes_codes = getattr(model, "takes_codes", False)
        inputs = codes if takes_codes else one_hot
        outputs = [np.zeros((len(x), len(classes))) for x in inputs]
        if len(present) == 1:
            # A collapsed fit set can only ever predict its one class.
            for proba in outputs:
                proba[:, present[0]] = 1.0
        else:
            try:
                with warnings.catch_warnings():
                    # A model stopped at its iteration limit is still the same
                    # fixed procedure on every dataset; LightGBM and scikit-learn
                    # also warn about the plain feature names used here.
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    warnings.simplefilter("ignore", UserWarning)
                    if takes_codes:
                        _fit_weighted(
                            model, codes_fit, local, sample_weight, categorical_indices=positions
                        )
                    else:
                        _fit_weighted(model, x_fit, local, sample_weight)
                    columns = present[np.asarray(model.classes_, dtype=int)]
                    for proba, x in zip(outputs, inputs, strict=True):
                        proba[:, columns] = model.predict_proba(x)
            except Exception as err:  # noqa: BLE001 -- one model must not cost the rest of the panel
                # The message goes to the log only: it can quote data values,
                # and the error lands in a table meant for sharing.
                logger.warning("[ranking agreement] %s could not be fitted: %s", name, err)
                errors[name] = type(err).__name__
                continue
            if not all(np.isfinite(proba).all() for proba in outputs):
                errors[name] = "non-finite probabilities"
                continue
        probabilities[name] = outputs if extra_score_dfs else outputs[0]
    return y_true, probabilities, errors


@dataclasses.dataclass
class PanelRun:
    """The panel fitted on one dataset: on all its rows, and on 80% of them."""

    #: ``{model: probabilities on the real holdout}``, fitted on every row.
    holdout_proba: dict
    #: Panel model names, in panel order.
    model_names: list = dataclasses.field(default_factory=list)
    #: Rows the full fit could use (rows with a target among the classes).
    fit_rows: int = 0
    #: ``{model: probabilities on the real holdout}``, fitted on the 80% part.
    part_holdout_proba: dict = dataclasses.field(default_factory=dict)
    #: Class codes of the dataset's own held-back 20%; None when it could
    #: not be split (too few rows or a single class).
    own_labels: np.ndarray | None = None
    #: ``{model: probabilities on the held-back rows}``, fitted on the 80% part.
    own_proba: dict = dataclasses.field(default_factory=dict)
    #: Resampling unit of each held-back row (its patient for real rows, the
    #: row itself for synthetic rows, which have no patients).
    own_units: np.ndarray | None = None
    #: ``{"tstr" | "synthetic_only": {model: error}}`` of the fits that failed.
    errors: dict = dataclasses.field(default_factory=dict)


def _own_split(frame, target_column, classes, groups, seed):
    """The 80/20 split of TSTS: ``(fit rows, scored rows, units of the scored
    rows)``, or None when the frame is too small or holds a single class."""
    from sklearn.model_selection import train_test_split

    from synthdata.evaluation.custom_eval import _grouped_split

    valid = _label_codes(frame[target_column], classes).notna().to_numpy()
    if not valid.all():
        frame = frame[valid]
        groups = groups[valid] if groups is not None else None
    counts = frame[target_column].value_counts()
    if len(frame) < 10 or len(counts) < 2:
        return None
    if groups is not None:
        fit_df, score_df = _grouped_split(frame, target_column, groups, seed)
        return fit_df, score_df, np.asarray(groups.loc[score_df.index])
    stratify = frame[target_column] if counts.min() >= 2 else None
    fit_df, score_df = train_test_split(
        frame, test_size=SCORE_FRACTION, random_state=seed, stratify=stratify
    )
    return fit_df, score_df, np.arange(len(score_df))


def run_panel(
    fit_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_column: str,
    nominal_columns: list,
    classes: list,
    seed: int,
    groups: pd.Series | None = None,
    tabpfn: bool = False,
    split_seed: int | None = None,
    full_fit: bool = True,
    own_split: bool = True,
) -> PanelRun:
    """The panel on one dataset: fitted on all of it and scored on the real
    holdout, then fitted on 80% of it and scored on its other 20% and, with
    the same fits, on the real holdout.

    ``groups`` (one patient id per row of ``fit_df``, unique index) keeps a
    patient on one side of the 80/20 split; give it for real rows.
    ``split_seed`` draws the 80/20 split (default: ``seed``); the models
    keep ``seed``. ``full_fit`` false or ``own_split`` false leaves that
    half out (a ceiling run needs only one of them).
    """
    args = (target_column, nominal_columns, classes, seed)
    holdout_proba, errors = {}, {}
    if full_fit:
        _, holdout_proba, errors = panel_proba(
            fit_df, holdout_df, *args, models=panel(seed, tabpfn)
        )
    run = PanelRun(
        holdout_proba=holdout_proba,
        model_names=list(panel(seed, tabpfn)),
        fit_rows=int(_label_codes(fit_df[target_column], classes).notna().sum()),
        errors={TSTR: errors} if errors else {},
    )
    try:
        split = (
            _own_split(
                fit_df, target_column, classes, groups, seed if split_seed is None else split_seed
            )
            if own_split
            else None
        )
        if split is not None:
            part, scored, units = split
            labels, both, own_errors = panel_proba(
                part, scored, *args, models=panel(seed, tabpfn), extra_score_dfs=(holdout_df,)
            )
            run.own_labels, run.own_units = labels, units
            run.own_proba = {name: pair[0] for name, pair in both.items()}
            run.part_holdout_proba = {name: pair[1] for name, pair in both.items()}
            if own_errors:
                run.errors[SYNTHETIC_ONLY] = own_errors
    except Exception as err:  # noqa: BLE001 -- the holdout ranking is kept without it
        logger.warning(
            "[ranking agreement] no synthetic-only ranking (%s: %s)", type(err).__name__, err
        )
        run.own_labels, run.own_proba, run.own_units, run.part_holdout_proba = None, {}, None, {}
    return run


def subsample_patients(
    train_df: pd.DataFrame, patient_ids: pd.Series | None, n_rows: int, seed: int
) -> pd.DataFrame:
    """About ``n_rows`` training rows, whole patients at a time.

    Patients are taken in a seeded random order until the next one would
    pass ``n_rows`` (the first is always taken), so the result has at most
    ``n_rows`` rows unless one patient alone has more. All rows when
    ``n_rows`` is at least the number there are.
    """
    if n_rows >= len(train_df):
        return train_df
    keys = (
        patient_ids.loc[train_df.index].to_numpy()
        if patient_ids is not None
        else np.arange(len(train_df))
    )
    codes, patients = pd.factorize(keys)
    order = np.random.default_rng([_SUBSAMPLE_STREAM, seed]).permutation(len(patients))
    sizes = np.bincount(codes, minlength=len(patients))[order]
    n_taken = max(1, int(np.searchsorted(np.cumsum(sizes), n_rows, side="right")))
    return train_df[np.isin(codes, order[:n_taken])]


def resample_training_rows(
    train_df: pd.DataFrame, patient_ids: pd.Series | None, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.Series]:
    """A bootstrap resample of the training patients: ``(rows, group of each row)``.

    Patients are drawn with replacement and each draw brings all of that
    patient's rows. The returned series gives each row its patient, so the
    copies of a patient drawn more than once share a group and a split by
    group keeps them on one side. Without patient ids each row is its own
    patient. The frame has a fresh index.
    """
    keys = (
        patient_ids.loc[train_df.index].to_numpy()
        if patient_ids is not None
        else np.arange(len(train_df))
    )
    codes, patients = pd.factorize(keys)
    rows_of = pd.Series(np.arange(len(codes))).groupby(codes).indices
    drawn = rng.integers(0, len(patients), len(patients))
    positions = np.concatenate([rows_of[p] for p in drawn])
    # Copies of one patient share a group: a patient drawn twice must not sit
    # on both sides of the 80/20 split.
    groups = np.concatenate([np.full(len(rows_of[p]), p) for p in drawn])
    frame = train_df.iloc[positions].reset_index(drop=True)
    return frame, pd.Series(groups, index=frame.index)


def synthetic_ranking_agreement(reference: np.ndarray, other: np.ndarray) -> float:
    """Jordon et al.'s Synthetic Ranking Agreement of two score vectors.

    The share of ordered model pairs (i, j), i != j, with
    ``(reference_i - reference_j) * (other_i - other_j) > 0``: 1 when the two
    rankings agree on every pair, about 0.5 for unrelated rankings, 0 when
    one is the reverse of the other. A pair tied on either side counts as
    not agreeing, as in the paper's definition. Without ties it equals
    ``(Kendall's tau + 1) / 2``.
    """
    reference, other = np.asarray(reference, float), np.asarray(other, float)
    k = len(reference)
    if k < 2:
        return float("nan")
    product = np.subtract.outer(reference, reference) * np.subtract.outer(other, other)
    return float((product > 0).sum() / (k * (k - 1)))


def selection_regret(reference: np.ndarray, other: np.ndarray) -> float:
    """Reference score given up by choosing the model that is best on ``other``.

    The best reference score minus the reference score of the model with the
    highest ``other`` score; models tied for the highest ``other`` score
    count equally (the expected regret of choosing among them at random).
    0 means the other ranking picks the model that is best on real data.
    """
    reference, other = np.asarray(reference, float), np.asarray(other, float)
    if len(reference) == 0:
        return float("nan")
    return float(reference.max() - reference[other == other.max()].mean())


def agreement(reference: np.ndarray, other: np.ndarray) -> dict:
    """The :data:`MEASURES` of two score vectors over the same models.

    Models without a score on either side are left out. The rank
    correlations (``scipy.stats.kendalltau``, variant b, which corrects for
    ties, and ``scipy.stats.spearmanr``) are NaN with fewer than
    :data:`MIN_MODELS` models or when either side gives every model the same
    score, where no ranking exists.
    """
    reference, other = np.asarray(reference, float), np.asarray(other, float)
    keep = np.isfinite(reference) & np.isfinite(other)
    reference, other = reference[keep], other[keep]
    out = dict.fromkeys(MEASURES, float("nan"))
    out["n_models"] = int(keep.sum())
    if len(reference) < MIN_MODELS:
        return out
    if np.ptp(reference) > 0 and np.ptp(other) > 0:
        out["kendall_tau"] = float(stats.kendalltau(reference, other).statistic)
        out["spearman_rho"] = float(stats.spearmanr(reference, other).statistic)
    out["ranking_agreement"] = synthetic_ranking_agreement(reference, other)
    out["selection_regret"] = selection_regret(reference, other)
    return out


def _panel_scores(labels: np.ndarray, proba: dict, weights: np.ndarray, models: list) -> np.ndarray:
    """Macro AUPRC of each model per row of ``weights``: ``(len(weights), len(models))``,
    NaN for a model without predictions."""
    from synthdata.evaluation.primary import weighted_macro_auprc

    out = np.full((len(weights), len(models)), np.nan)
    for j, model in enumerate(models):
        if model in proba:
            out[:, j] = weighted_macro_auprc(labels, proba[model], weights)
    return out


def _model_names(runs: dict) -> list:
    run = runs.get(REAL) or next(iter(runs.values()))
    return list(run.model_names)


#: Which scores each comparison sets side by side: (the dataset's column, the
#: real reference's column). Both sides of a comparison are fitted on the
#: same share of their rows.
_COLUMNS = {
    TSTR: ("holdout_auprc", "holdout_auprc"),
    SYNTHETIC_ONLY: ("own_auprc", "part_holdout_auprc"),
}


def point_scores(runs: dict, holdout_labels: np.ndarray) -> pd.DataFrame:
    """Macro AUPRC of every panel model: one row per dataset and model.

    ``holdout_auprc``: fitted on the dataset, scored on the real holdout.
    ``part_holdout_auprc``: fitted on 80% of the dataset, scored on the real
    holdout. ``own_auprc``: those same fits scored on the dataset's other
    20%. ``fit_rows``: rows of the dataset the full fit used.
    """
    models = _model_names(runs)
    one = np.ones((1, len(holdout_labels)))
    rows = []
    for name, run in runs.items():
        holdout = _panel_scores(holdout_labels, run.holdout_proba, one, models)[0]
        part = _panel_scores(holdout_labels, run.part_holdout_proba, one, models)[0]
        own = np.full(len(models), np.nan)
        if run.own_labels is not None:
            own = _panel_scores(
                run.own_labels, run.own_proba, np.ones((1, len(run.own_labels))), models
            )[0]
        for j, model in enumerate(models):
            rows.append(
                {
                    "dataset": name,
                    "panel_model": model,
                    "holdout_auprc": holdout[j],
                    "part_holdout_auprc": part[j],
                    "own_auprc": own[j],
                    "fit_rows": run.fit_rows,
                    "error": "; ".join(
                        f"{side}: {errors[model]}"
                        for side, errors in run.errors.items()
                        if model in errors
                    ),
                }
            )
    return pd.DataFrame(rows)


def _multinomial_weights(units: np.ndarray, n_draws: int, rng) -> np.ndarray:
    """Bootstrap weights of rows resampled in clusters ``units``: ``(n_draws, rows)``."""
    codes, uniques = pd.factorize(pd.Series(units))
    counts = rng.multinomial(len(uniques), np.full(len(uniques), 1 / len(uniques)), n_draws)
    return counts[:, codes].astype(float)


def bootstrap_agreement(
    runs: dict,
    holdout_labels: np.ndarray,
    holdout_units: np.ndarray,
    n_draws: int,
    seed: int,
) -> dict:
    """Bootstrap draws of every measure: ``{(dataset, comparison): {measure: array}}``.

    Each draw resamples the holdout patients once for every dataset (so the
    reference rankings and every TSTR ranking are rescored on the same rows)
    and, from a generator of its own per dataset (seeded by the dataset's
    name, so it does not depend on which other datasets ran), the units of
    that dataset's held-back rows for its synthetic-only ranking. The fits
    are not repeated: the draws carry the noise of the scored rows, not of
    the training sample (the ceiling runs show that one).
    """
    import zlib

    if REAL not in runs or n_draws <= 0:
        return {}
    models = _model_names(runs)
    real = runs[REAL]
    names = [name for name in runs if name != REAL]
    draws = {
        (name, comparison): {measure: np.full(n_draws, np.nan) for measure in MEASURES}
        for name in names
        for comparison in COMPARISONS
        if (runs[name].holdout_proba if comparison == TSTR else runs[name].own_labels is not None)
    }
    rng = np.random.default_rng(seed)
    own_rngs = {
        name: np.random.default_rng([_OWN_ROWS_STREAM, seed, zlib.crc32(name.encode())])
        for name in names
    }
    for start in range(0, n_draws, _CHUNK):
        b = min(_CHUNK, n_draws - start)
        w_hold = _multinomial_weights(holdout_units, b, rng)
        references = {
            TSTR: _panel_scores(holdout_labels, real.holdout_proba, w_hold, models),
            SYNTHETIC_ONLY: _panel_scores(holdout_labels, real.part_holdout_proba, w_hold, models),
        }
        for name in names:
            run = runs[name]
            others = {}
            if run.holdout_proba:
                others[TSTR] = _panel_scores(holdout_labels, run.holdout_proba, w_hold, models)
            if run.own_labels is not None:
                w_own = _multinomial_weights(run.own_units, b, own_rngs[name])
                others[SYNTHETIC_ONLY] = _panel_scores(run.own_labels, run.own_proba, w_own, models)
            for comparison, other in others.items():
                reference = references[comparison]
                for i in range(b):
                    values = agreement(reference[i], other[i])
                    for measure in MEASURES:
                        draws[name, comparison][measure][start + i] = values[measure]
    return draws


def agreement_table(
    scores: pd.DataFrame,
    draws: dict | None = None,
    reference_rows: int | None = None,
    confidence: float = CONFIDENCE,
    real_rows_available: int | None = None,
) -> pd.DataFrame:
    """One row per dataset and comparison: the measures against the real
    ranking fitted on as large a share of its rows, their bootstrap
    intervals, and the mean score gaps.

    ``mean_gap_to_real``: the dataset's mean holdout score minus the real
    reference's, both fitted on the comparison's share of their rows
    (negative when models learn less from the dataset than from real rows).
    ``optimism`` (synthetic-only rows): the mean of each 80% fit's score on
    the dataset's own held-back rows minus the same fit's score on the real
    holdout, positive when the dataset makes models look better than they
    are on real data. ``fit_rows`` and ``reference_fit_rows``: rows of the
    dataset and of the real reference. ``size_matched``: the dataset has
    ``reference_rows`` rows, the size the real reference was cut to (None:
    the reference's own row count), and there were that many real rows to
    fit the reference on (``real_rows_available``; None: there were).
    """
    wide = scores.set_index(["dataset", "panel_model"])
    if REAL not in wide.index.get_level_values(0):
        return pd.DataFrame()
    real = wide.loc[REAL]
    real_rows = int(real["fit_rows"].iloc[0])
    target_rows = real_rows if reference_rows is None else reference_rows
    available = target_rows if real_rows_available is None else real_rows_available
    tail = (1 - confidence) / 2
    rows = []
    for name in scores["dataset"].unique():
        if name == REAL:
            continue
        frame = wide.loc[name].reindex(real.index)
        fit_rows = int(frame["fit_rows"].iloc[0])
        for comparison, (column, reference_column) in _COLUMNS.items():
            other, reference = frame[column], real[reference_column]
            if other.isna().all() or reference.isna().all():
                continue
            row: dict = {"dataset": name, "comparison": comparison}
            row.update(agreement(reference.to_numpy(), other.to_numpy()))
            holdout_column = reference_column
            row["mean_gap_to_real"] = float((frame[holdout_column] - reference).mean())
            row["optimism"] = (
                float((frame["own_auprc"] - frame["part_holdout_auprc"]).mean())
                if comparison == SYNTHETIC_ONLY
                else float("nan")
            )
            row["fit_rows"], row["reference_fit_rows"] = fit_rows, real_rows
            row["size_matched"] = bool(fit_rows == target_rows and target_rows <= available)
            for measure in MEASURES:
                values = (draws or {}).get((name, comparison), {}).get(measure)
                finite = values[np.isfinite(values)] if values is not None else np.array([])
                low, high = (
                    np.quantile(finite, [tail, 1 - tail]) if len(finite) > 1 else (np.nan, np.nan)
                )
                row[f"{measure}_low"], row[f"{measure}_high"] = float(low), float(high)
            rows.append(row)
    return pd.DataFrame(rows)


def ceiling_table(table: pd.DataFrame) -> pd.DataFrame:
    """The real-against-real ceiling: per comparison and measure, the median,
    lowest and highest value over the ceiling runs (``n_resamples`` of them)."""
    if table.empty:
        return pd.DataFrame()
    resamples = table[table["dataset"].str.startswith(CEILING_PREFIXES)]
    rows = []
    for comparison, group in resamples.groupby("comparison", sort=False):
        for measure in MEASURES:
            values = group[measure].dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "comparison": comparison,
                    "measure": measure,
                    "n_resamples": len(values),
                    "median": float(values.median()),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


#: Output files (evaluation folder).
AGREEMENT_FILENAME = "ranking_agreement.csv"
MODELS_FILENAME = "ranking_agreement_models.csv"
CEILING_FILENAME = "ranking_agreement_ceiling.csv"


def run_ranking_agreement(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset,
    agreement_cfg,
    n_bootstrap: int,
    seed: int,
    compute_cfg=None,
    reference_rows: int | None = None,
) -> dict:
    """The panel on the real reference rows, on ``ceiling_resamples`` resamples
    of them and on every dataset, and the agreement of each ranking with the
    real one.

    ``reference_rows``: the number of rows every ranked dataset has
    (``generation.n_samples``; None = the training rows). With fewer than
    the training rows the real reference is a patient-level subsample of
    about that size (:func:`subsample_patients`), so both sides of a
    comparison are fitted on as many rows.

    Returns ``{"agreement": table, "models": table, "ceiling": table}`` (see
    :func:`agreement_table`, :func:`point_scores`, :func:`ceiling_table`), or
    ``{}`` when the step is off, the target is not categorical, there is no
    test split, or the reference panel could not be fitted. A dataset whose
    panel fails is logged and left out.
    """
    import functools

    from synthdata.compute import run_per_model
    from synthdata.config import ComputeConfig
    from synthdata.evaluation.baselines import baseline_name
    from synthdata.evaluation.custom_eval import copy_patient_groups
    from synthdata.evaluation.tstr import target_classes

    if not agreement_cfg.enabled:
        return {}
    if not dataset.target_is_categorical:
        logger.info("[ranking agreement] needs a categorical target; skipping")
        return {}
    if dataset.test_imputed_df is None or dataset.test_imputed_df.empty:
        logger.warning("[ranking agreement] needs a test split; skipping")
        return {}

    target = dataset.target_column
    train_df = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
    test_df = dataset.test_imputed_df
    classes = target_classes(train_df[target], target in dataset.ordinal_columns)
    patient_ids = dataset.patient_ids
    if reference_rows is None:
        reference_rows = len(train_df)
    reference_df = subsample_patients(train_df, patient_ids, reference_rows, seed)
    if reference_rows > len(train_df):
        logger.warning(
            "[ranking agreement] the datasets have %d rows, more than the %d real training "
            "rows: the real ranking is fitted on fewer rows than the rankings it is compared "
            "with (size_matched is false)",
            reference_rows,
            len(train_df),
        )

    # Real rows belong to patients: a patient stays on one side of the 80/20
    # split. Synthetic rows have no patients and are split by row.
    reference_groups = patient_ids.loc[reference_df.index] if patient_ids is not None else None
    # Each task: (rows, patient of each row, seed of the 80/20 split, fit on
    # all rows?, fit on the 80% part?).
    tasks: dict = {REAL: (reference_df, reference_groups, seed, True, True)}
    rng = np.random.default_rng([_RESAMPLE_STREAM, seed])
    for i in range(agreement_cfg.ceiling_resamples):
        # TSTR ceiling: another sample of patients, fitted on all its rows.
        tasks[f"{RESAMPLE_PREFIX}{i}"] = (
            *resample_training_rows(reference_df, patient_ids, rng),
            seed,
            True,
            False,
        )
        # Synthetic-only ceiling: the same real rows split 80/20 another way.
        # A resample repeats rows, which a dataset's own 80/20 split never
        # holds, and that lowers the agreement (docs/verification.md).
        tasks[f"{RESPLIT_PREFIX}{i}"] = (reference_df, reference_groups, seed + 1 + i, False, True)
    for name, syn_df in synthetic_datasets.items():
        missing = [c for c in train_df.columns if c not in syn_df.columns]
        if missing:
            # The output checks report the columns; the other datasets keep their tables.
            logger.warning(
                "[ranking agreement] %s is left out: it lacks %d of the real columns",
                name,
                len(missing),
            )
            continue
        groups = None
        if patient_ids is not None and split_replicate_name(name)[0] == baseline_name("train_copy"):
            groups = copy_patient_groups(syn_df, train_df, patient_ids)
            if groups is None:
                logger.warning(
                    "[ranking agreement] %s: rows not found in train; split by row", name
                )
        tasks[name] = (syn_df[train_df.columns], groups, seed, True, True)

    run = run_per_model(
        functools.partial(
            _run_panel_task,
            test_df,
            target,
            dataset.nominal_columns,
            classes,
            seed,
            agreement_cfg.tabpfn,
        ),
        tasks,
        compute_cfg or ComputeConfig(workers=1),
        n_columns=train_df.shape[1],
        label="ranking agreement",
    )
    runs = run.results
    if REAL not in runs or not runs[REAL].holdout_proba:
        logger.warning("[ranking agreement] the panel could not be fitted on the real rows")
        return {}
    dropped = drop_failed_models(runs)
    if dropped:
        logger.warning(
            "[ranking agreement] left out of every comparison, because they could not be "
            "fitted on at least one dataset: %s (see the error column of %s)",
            dropped,
            MODELS_FILENAME,
        )
    holdout_labels = _label_codes(test_df[target], classes).astype(int).to_numpy()
    holdout_units = (
        patient_ids.loc[test_df.index].to_numpy()
        if patient_ids is not None
        else np.arange(len(test_df))
    )
    scores = point_scores(runs, holdout_labels)
    draws = bootstrap_agreement(runs, holdout_labels, holdout_units, n_bootstrap, seed)
    table = agreement_table(scores, draws, reference_rows, real_rows_available=len(train_df))
    if table.empty:
        logger.warning("[ranking agreement] no dataset could be compared with the real ranking")
        return {"agreement": table, "models": scores, "ceiling": pd.DataFrame()}
    # A ceiling run is made from the reference rows and has their size by
    # construction (a resample's row count moves with which patients were drawn).
    table.loc[table["dataset"].str.startswith(CEILING_PREFIXES), "size_matched"] = (
        reference_rows <= len(train_df)
    )
    return {"agreement": table, "models": scores, "ceiling": ceiling_table(table)}


def drop_failed_models(runs: dict) -> list:
    """Take a panel model that failed on any dataset out of every run.

    Every dataset is then compared on the same models: a ranking over 15
    models and one over 16 are different rulers. The model's error stays in
    each run's ``errors`` (and so in the models table), its predictions are
    removed. Returns the names removed.
    """
    failed = sorted(
        {model for run in runs.values() for errors in run.errors.values() for model in errors}
    )
    for run in runs.values():
        for proba in (run.holdout_proba, run.part_holdout_proba, run.own_proba):
            for model in failed:
                proba.pop(model, None)
    return failed


def _run_panel_task(
    holdout_df,
    target,
    nominal_columns,
    classes,
    seed,
    tabpfn,
    fit_df,
    groups,
    split_seed,
    full_fit,
    own_split,
):
    return run_panel(
        fit_df,
        holdout_df,
        target,
        nominal_columns,
        classes,
        seed,
        groups,
        tabpfn,
        split_seed=split_seed,
        full_fit=full_fit,
        own_split=own_split,
    )


def baseline_checks(result: dict) -> list:
    """Known answers of the two baselines, as rows of ``checks.csv``.

    A copy of the training rows must rank the panel as real rows do: its
    TSTR Kendall tau must reach the lowest tau of the ceiling resamples.
    Independent marginals hold no relation between the features and the
    target, so their tau must stay below that same value. Both are judged
    with the baseline's own bootstrap interval where there is one (the copy
    warns only when its whole interval is below the limit, the marginals
    only when their whole interval reaches it): on data where the panel
    models score alike every tau is noisy, and a point value alone would
    warn by chance. Empty without a ceiling (``ceiling_resamples: 0``) or
    without the baselines.
    """
    from synthdata.evaluation.baselines import baseline_name
    from synthdata.evaluation.checks import _row

    table, ceiling = result.get("agreement"), result.get("ceiling")
    if table is None or table.empty or ceiling is None or ceiling.empty:
        return []
    floor = ceiling[(ceiling["comparison"] == TSTR) & (ceiling["measure"] == "kendall_tau")]
    if floor.empty:
        return []
    limit = float(floor["min"].iloc[0])
    rows = []
    for row in table[table["comparison"] == TSTR].to_dict("records"):
        kind = split_replicate_name(row["dataset"])[0]
        tau = row["kendall_tau"]
        if np.isnan(tau):
            continue
        low, high = row.get("kendall_tau_low", np.nan), row.get("kendall_tau_high", np.nan)
        interval = (
            "" if np.isnan(low) or np.isnan(high) else f" (95% interval {low:.2f} to {high:.2f})"
        )
        if kind == baseline_name("train_copy"):
            rows.append(
                _row(
                    "ranking_agreement_copy_at_ceiling",
                    row["dataset"],
                    (tau if np.isnan(high) else high) >= limit,
                    tau,
                    limit,
                    "Kendall tau of the train copy's model ranking against the real ranking "
                    "should reach the lowest value among resamples of the real training rows"
                    + interval,
                )
            )
        elif kind == baseline_name("marginals"):
            rows.append(
                _row(
                    "ranking_agreement_marginals_below_ceiling",
                    row["dataset"],
                    (tau if np.isnan(low) else low) < limit,
                    tau,
                    limit,
                    "Kendall tau of the independent marginals' model ranking should stay "
                    "below the lowest value among resamples of the real training rows" + interval,
                )
            )
    return rows
