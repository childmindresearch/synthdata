"""Custom evaluation: log disparity (Bhanot et al. 2021) fairness summary
metrics, holdout train-on-synthetic, test-on-real (TSTR) utility scores, and
privacy attacks (Anonymeter, holdout-referenced DCR/NNDR).

The equalized_odds/equal_opportunity metrics (custom additions to this repo's
SynthEval fork) are *computed* via :mod:`synthdata.evaluation.syntheval_eval`
but re-tagged to framework="custom" downstream in
:mod:`synthdata.evaluation.combine`; this module covers log disparity, which
has no SynthEval equivalent, and holdout TSTR, which reports the
imbalance-aware scores (macro-F1, balanced accuracy, macro AUPRC, per-class
F1) that the libraries' own classifier metrics do not.
"""

import dataclasses
import functools
import warnings

import numpy as np
import pandas as pd

from synthdata.compute import run_per_model
from synthdata.config import ComputeConfig
from synthdata.data import Dataset
from synthdata.evaluation import association, transfer_gap
from synthdata.evaluation.baselines import baseline_name
from synthdata.evaluation.catalog import (
    FAIRNESS_GAPS_NAME,
    HOLDOUT_CORRELATION_NAME,
    LOG_DISPARITY_METRICS,
    TSTR_NAME,
    resolve_selection,
)
from synthdata.evaluation.fairness_gaps import fairness_gap_scores, real_holdout_predictions
from synthdata.evaluation.privacy_attacks import (
    ANONYMETER_NAME,
    DOMIAS_NAME,
    HOLDOUT_DISTANCE_NAME,
    protected_group_masks,
    run_privacy_attack_evaluation,
    uncovered_protected_columns,
)
from synthdata.evaluation.sizes import size_matched_real_rows
from synthdata.evaluation.tstr import TSTRScores, _label_codes, target_classes, tstr_scores
from synthdata.utils import get_logger, split_replicate_name

logger = get_logger(__name__)

_LOG_DISPARITY_NAME = "log_disparity"

#: Every evaluator ``evaluation.custom`` selects from, with its type.
_CUSTOM_EVALUATORS = {
    _LOG_DISPARITY_NAME: "fairness",
    FAIRNESS_GAPS_NAME: "fairness",
    TSTR_NAME: "utility",
    HOLDOUT_CORRELATION_NAME: "fidelity",
    ANONYMETER_NAME: "privacy",
    HOLDOUT_DISTANCE_NAME: "privacy",
    DOMIAS_NAME: "privacy",
}


def _selected(selection_cfg, name: str) -> bool:
    return name in resolve_selection(
        selection_cfg.enabled,
        selection_cfg.categories,
        selection_cfg.metrics,
        list(_CUSTOM_EVALUATORS),
        _CUSTOM_EVALUATORS,
    )


def run_log_disparity_evaluation(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset: Dataset,
    log_disparity_cfg,
    selection_cfg,
) -> dict[str, dict]:
    """Compute a log-disparity fairness report for every synthetic dataset.

    Returns ``{model_name: report}`` (the full dict from
    ``compute_log_disparity_report``, including the Plotly ``report_figure``),
    or ``{}`` if log_disparity is not in the configured selection.
    """
    if not _selected(selection_cfg, _LOG_DISPARITY_NAME):
        return {}

    from synthdata.log_disparity.metric_log_disparity import compute_log_disparity_report

    protected_cols = log_disparity_cfg.protected_columns or list(dataset.protected_columns)
    if not protected_cols:
        logger.warning("[custom] log_disparity requires protected columns; skipping")
        return {}

    protected_bins = log_disparity_cfg.protected_bins or [
        dataset.protected_bins.get(c) for c in protected_cols
    ]

    # The imputed train split, which generators learn from and the train copy
    # repeats: against the raw split, a missing protected value is a subgroup
    # ("nan") that no imputed dataset can contain, so even a copy of train
    # scored about half its subgroups as misrepresented.
    real = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
    reports = {}
    for name, syn_df in synthetic_datasets.items():
        try:
            reports[name] = compute_log_disparity_report(
                real_data=real,
                synth_data=syn_df,
                target_col=dataset.target_column,
                protected_cols=protected_cols,
                model_name=name,
                target_map=log_disparity_cfg.target_map,
                protected_map=log_disparity_cfg.protected_map,
                protected_bins=protected_bins,
            )
        except (KeyError, ValueError) as exc:
            logger.warning("[custom] log_disparity failed for %s: %s", name, exc)
            reports[name] = {"error": str(exc), "error_type": type(exc).__name__}
    return reports


def build_log_disparity_summary_table(reports: dict[str, dict]) -> pd.DataFrame:
    """Models x {log_disparity_mean_abs, _median_abs, _share_significant, _synthetic_only_row_share}.

    Models whose report failed (see ``run_log_disparity_evaluation``'s
    ``{"error": ...}`` entries) get all-NaN rows here rather than being
    silently dropped, so a failure is still visible in the summary table.
    """
    rows = {}
    for name, report in reports.items():
        if "error" in report:
            rows[name] = {
                "log_disparity_mean_abs": None,
                "log_disparity_median_abs": None,
                "log_disparity_share_significant": None,
                "log_disparity_synthetic_only_row_share": None,
            }
            continue
        stats = report["summary_stats"]
        rows[name] = {
            "log_disparity_mean_abs": stats.get("mean_abs_log_disparity"),
            "log_disparity_median_abs": stats.get("median_abs_log_disparity"),
            "log_disparity_share_significant": stats.get("share_significant_bh"),
            # Rows in subgroups the real data does not have; reported, not ranked.
            "log_disparity_synthetic_only_row_share": stats.get("synthetic_only_row_share"),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


#: True => lower is "better" (orient as -value for ranking); mirrors LOG_DISPARITY_METRICS.
LOG_DISPARITY_MINIMIZE = dict(LOG_DISPARITY_METRICS)


#: Share of each synthetic dataset held back to score its TSTS fit.
TSTS_SCORE_FRACTION = 0.2


def _grouped_split(
    frame: pd.DataFrame, target: str, groups: pd.Series, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A TSTS split with no group on both sides: one fold of five from
    scikit-learn's ``StratifiedGroupKFold`` (about 20%, stratified by the
    target as far as the groups allow), or ``GroupShuffleSplit`` when there
    are too few groups for five folds."""
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

    ids = np.asarray(groups)
    n_splits = round(1 / TSTS_SCORE_FRACTION)
    if len(np.unique(ids)) >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            # Warns when a class has fewer groups than folds; the split holds.
            warnings.simplefilter("ignore", UserWarning)
            fit_idx, score_idx = next(splitter.split(frame, frame[target], ids))
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=TSTS_SCORE_FRACTION, random_state=seed)
        fit_idx, score_idx = next(splitter.split(frame, groups=ids))
    return frame.iloc[fit_idx], frame.iloc[score_idx]


def copy_patient_groups(
    copy_df: pd.DataFrame, train_df: pd.DataFrame, patient_ids: pd.Series
) -> pd.Series | None:
    """Patient id of each row of a train copy, found by matching it to the train rows.

    The copy is drawn from the train rows with a fresh index, so its patients
    are recovered by row content. Rows that are identical across patients
    take the first match, which keeps them together. None when a row has no
    match (the frame is not a copy of these train rows).
    """
    columns = list(train_df.columns)
    train_hash = pd.util.hash_pandas_object(train_df[columns], index=False)
    lookup = pd.Series(patient_ids.loc[train_df.index].to_numpy(), index=train_hash.to_numpy())
    lookup = lookup[~lookup.index.duplicated()]
    copy_hash = pd.util.hash_pandas_object(copy_df[columns], index=False).to_numpy()
    found = pd.Series(copy_hash).isin(lookup.index).to_numpy()
    if not found.all():
        return None
    return pd.Series(lookup.loc[copy_hash].to_numpy(), index=copy_df.index)


@dataclasses.dataclass
class DatasetTSTRScores:
    """The fixed classifier's fits of one dataset (see :func:`dataset_tstr_scores`)."""

    #: Fitted on every row, scored on the real test split.
    tstr: TSTRScores
    #: Fitted on 80% of the rows, scored on the other 20%. None when the
    #: dataset cannot be split or the fit failed.
    tsts: TSTRScores | None = None
    #: The same 80% fit scored on the real test split (None with ``tsts``).
    part_tstr: TSTRScores | None = None
    #: Resampling unit of each row ``tsts`` was scored on: its patient when
    #: the rows are real (the train copy), else the row itself.
    own_keys: np.ndarray | None = None


def dataset_tstr_scores(
    synthetic_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    nominal_columns: list,
    classes: list,
    seeds: list,
    groups: pd.Series | None = None,
    ordinal: bool = False,
    xgb_params: dict | None = None,
) -> DatasetTSTRScores:
    """TSTR (fit on all synthetic rows, score on the real test split), TSTS
    and the TSTS fit's score on the real test split.

    TSTS (train on synthetic, test on synthetic) fits the same classifier on
    80% of the synthetic rows and scores it on the other 20%, split stratified
    by the target with the first seed (unstratified when a class has fewer
    than two rows). It says how learnable the target is inside the synthetic
    data. That 80% fit is also scored on the real test split (``part_tstr``):
    the two scores of one fit show whether validating a model on the
    synthetic rows tells what it does on real rows
    (:mod:`synthdata.evaluation.transfer_gap`).
    ``tsts`` and ``part_tstr`` are None when the synthetic data has too few
    rows to split, holds a single class, or the fit fails: they never cost a
    model its TSTR (see :func:`_tsts_scores`).

    ``groups`` (one patient id per row, aligned with ``synthetic_df``) keeps
    each patient on one side of the split. Only real rows have patients (the
    train copy): split by row, a patient's other encounters sit on both
    sides and the classifier partly recognises people it has seen.
    """
    tstr = tstr_scores(
        synthetic_df,
        test_df,
        target,
        nominal_columns,
        classes,
        seeds,
        ordinal=ordinal,
        xgb_params=xgb_params,
        keep_rows=True,
    )
    try:
        own = _tsts_scores(
            synthetic_df,
            target,
            nominal_columns,
            classes,
            seeds,
            groups,
            ordinal,
            xgb_params,
            test_df,
        )
    except Exception as err:  # noqa: BLE001 -- an unranked diagnostic must not cost the ranked TSTR
        logger.warning(
            "[custom] TSTS could not be scored (%s: %s); TSTR is kept", type(err).__name__, err
        )
        own = None
    if own is None:
        return DatasetTSTRScores(tstr)
    return DatasetTSTRScores(tstr, *own)


def tstr_and_tsts_scores(
    synthetic_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    nominal_columns: list,
    classes: list,
    seeds: list,
    groups: pd.Series | None = None,
    ordinal: bool = False,
    xgb_params: dict | None = None,
) -> tuple[TSTRScores, TSTRScores | None]:
    """The ``tstr`` and ``tsts`` scores of :func:`dataset_tstr_scores`."""
    fits = dataset_tstr_scores(
        synthetic_df, test_df, target, nominal_columns, classes, seeds, groups, ordinal, xgb_params
    )
    return fits.tstr, fits.tsts


def _tsts_scores(
    synthetic_df, target, nominal_columns, classes, seeds, groups, ordinal, xgb_params, test_df
) -> tuple[TSTRScores, TSTRScores, np.ndarray] | None:
    """TSTS of one synthetic dataset, its fit's score on ``test_df`` and the
    resampling unit of each row TSTS was scored on; None when the dataset
    cannot be split or says nothing.

    Rows whose target is outside ``classes`` are left out first, as TSTR
    leaves them out of its fit. With one class left there is nothing to
    learn: every score-side row has that class, the macro scores average
    over the classes present and would read as a perfect 1.
    """
    from sklearn.model_selection import train_test_split

    valid = _label_codes(synthetic_df[target], classes).notna().to_numpy()
    if not valid.all():
        synthetic_df = synthetic_df[valid]
        groups = groups[valid] if groups is not None else None
    counts = synthetic_df[target].value_counts()
    if len(synthetic_df) < 10 or len(counts) < 2:
        return None
    stratify = synthetic_df[target] if counts.min() >= 2 else None
    if groups is not None:
        fit_df, score_df = _grouped_split(synthetic_df, target, groups, seeds[0])
        own_keys = np.asarray(groups.loc[score_df.index])
    else:
        fit_df, score_df = train_test_split(
            synthetic_df, test_size=TSTS_SCORE_FRACTION, random_state=seeds[0], stratify=stratify
        )
        own_keys = np.arange(len(score_df))
    # The classifier is deterministic for a seed, so the two calls score one fit.
    tsts, part_tstr = (
        tstr_scores(
            fit_df,
            scored,
            target,
            nominal_columns,
            classes,
            seeds,
            ordinal=ordinal,
            xgb_params=xgb_params,
            keep_rows=True,
        )
        for scored in (score_df, test_df)
    )
    return tsts, part_tstr, own_keys


def run_tstr_evaluation(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset: Dataset,
    selection_cfg,
    n_seeds: int,
    seed: int,
    compute_cfg=None,
    xgb_params: dict | None = None,
    reference_rows: int | None = None,
) -> dict:
    """Holdout TSTR and TSTS: the fixed XGBoost fitted on each dataset.

    The classifier is the one HPO tunes against (synthdata.evaluation.tstr),
    but scored here on the test rows, which no generator or search ever saw.
    The real-data reference is the ``baseline_train_copy`` row: its TSTR is
    the classifier fitted on real training rows (train on real, test on real),
    on as many rows as each synthetic dataset. TSTS (see
    :func:`dataset_tstr_scores`) is reported next to it, unranked.

    The transfer gap (:mod:`synthdata.evaluation.transfer_gap`) needs two
    more fits, made here: the TSTS fit scored on the test rows
    (``part_tstr``), and one real reference for every dataset
    (``reference``): the classifier fitted on the real training rows, on as
    many as the datasets have (``reference_rows``, as for the fairness gaps;
    None, or at least the train size: all rows). The reference is a fit of
    its own, not the ``baseline_train_copy`` row, so the gap is defined in a
    run without baselines and every dataset is compared with the same fit.

    Returns ``{"scores": {model: TSTRScores}, "tsts": {model: TSTRScores},
    "part_tstr": {model: TSTRScores}, "own_keys": {model: array},
    "reference": TSTRScores or None when its fit failed (logged; the gap is
    then left out), "classes": [...]}``, or ``{}`` when TSTR is not selected, the target is
    not categorical, or there is no test split. A model whose fit fails is
    logged and left out (its row is NaN in the combined table).
    ``xgb_params`` overrides the classifier's defaults
    (``evaluation.xgboost_params``).
    """
    if not _selected(selection_cfg, TSTR_NAME):
        return {}
    if not dataset.target_is_categorical:
        logger.info("[custom] holdout TSTR needs a categorical target; skipping")
        return {}
    if dataset.test_imputed_df is None or dataset.test_imputed_df.empty:
        logger.warning("[custom] holdout TSTR needs a test split; skipping")
        return {}

    target = dataset.target_column
    train_df = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
    test_df = dataset.test_imputed_df
    ordinal = target in dataset.ordinal_columns
    classes = target_classes(train_df[target], ordinal)
    seeds = [seed + i for i in range(n_seeds)]

    # Models are scored in parallel processes per compute_cfg; a failed one
    # is logged there and left out.
    # The train copy's rows belong to patients: keep each on one side of its
    # TSTS split. Synthetic rows have no patients and are split by row.
    groups = {}
    if dataset.patient_ids is not None:
        for name, syn_df in synthetic_datasets.items():
            if split_replicate_name(name)[0] == baseline_name("train_copy"):
                found = copy_patient_groups(syn_df, train_df, dataset.patient_ids)
                if found is None:
                    logger.warning(
                        "[custom] %s: rows not found in train; its TSTS is split by row", name
                    )
                groups[name] = found
    # A failed reference costs the transfer gap only, as a failed model costs
    # that model only: the datasets' TSTR does not need it.
    try:
        reference = tstr_scores(
            size_matched_real_rows(train_df, reference_rows, seed, target),
            test_df,
            target,
            dataset.nominal_columns,
            classes,
            seeds,
            ordinal=ordinal,
            xgb_params=xgb_params,
            keep_rows=True,
        )
    except Exception as err:  # noqa: BLE001 -- reported metric; must not stop the evaluation
        logger.warning(
            "[custom] the real reference of the transfer gap could not be fitted (%s: %s); "
            "the transfer gap is left out",
            type(err).__name__,
            err,
        )
        reference = None
    run = run_per_model(
        functools.partial(dataset_tstr_scores, ordinal=ordinal, xgb_params=xgb_params),
        {
            name: (
                syn_df[train_df.columns],
                test_df,
                target,
                dataset.nominal_columns,
                classes,
                seeds,
                groups.get(name),
            )
            for name, syn_df in synthetic_datasets.items()
        },
        compute_cfg or ComputeConfig(workers=1),
        n_columns=train_df.shape[1],
        label="holdout TSTR",
    )
    with_own = {name: fits for name, fits in run.results.items() if fits.tsts is not None}
    return {
        "scores": {name: fits.tstr for name, fits in run.results.items()},
        "tsts": {name: fits.tsts for name, fits in with_own.items()},
        "part_tstr": {name: fits.part_tstr for name, fits in with_own.items()},
        "own_keys": {name: fits.own_keys for name, fits in with_own.items()},
        "reference": reference,
        "classes": [str(c) for c in classes],
    }


def run_holdout_correlation_evaluation(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset: Dataset,
    selection_cfg,
) -> dict:
    """``corr_mat_diff_holdout``: SynthEval's mixed correlation difference with
    the holdout as the real side (see synthdata.evaluation.association).

    Runs in this process, one matrix per dataset. Returns ``{}`` when the
    evaluator is not selected, there is no test split, or a numeric column
    of the holdout cannot be read as numbers (logged).
    """
    if not _selected(selection_cfg, HOLDOUT_CORRELATION_NAME):
        return {}
    return association.run_holdout_correlation_evaluation(
        synthetic_datasets,
        dataset.test_imputed_df,
        dataset.all_categorical_columns,
        train=dataset.train_imputed_df,
    )


def run_fairness_gap_evaluation(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset: Dataset,
    selection_cfg,
    seed: int,
    compute_cfg=None,
    xgb_params: dict | None = None,
    reference_rows: int | None = None,
) -> dict:
    """Subgroup gaps of the TSTR classifier, synthetic against real (fairness_gaps).

    ``reference_rows``: the number of rows the synthetic datasets have
    (``generation.n_samples``). The real-trained classifier is fitted on as
    many real training rows when there are more (a stratified subsample,
    :func:`synthdata.evaluation.sizes.size_matched_real_rows`), so a gap
    error does not carry the difference between a classifier with more and
    one with fewer training rows. None, or at least the train size: all rows.

    Returns ``{model: FairnessGaps}``, or ``{}`` when the evaluator is not
    selected, the target is not categorical, there is no test split or no
    protected column has a group with enough holdout rows. A model whose fit
    fails is logged and left out.
    """
    if not _selected(selection_cfg, FAIRNESS_GAPS_NAME):
        return {}
    if not dataset.target_is_categorical:
        logger.info("[custom] fairness gaps need a categorical target; skipping")
        return {}
    if dataset.test_imputed_df is None or dataset.test_imputed_df.empty:
        logger.warning("[custom] fairness gaps need a test split; skipping")
        return {}
    target = dataset.target_column
    train_df = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
    test_df = dataset.test_imputed_df
    masks = {
        key: holdout
        for key, (_, holdout) in protected_group_masks(
            train_df,
            test_df,
            list(dataset.protected_columns),
            # Ordinal columns too: their levels are groups. The classifiers
            # below still get the nominal ones only and read ordinals as ordered.
            dataset.categorical_columns,
            dataset.protected_bins,
        ).items()
    }
    if not masks:
        logger.info("[custom] fairness gaps: no protected group to compare; skipping")
        return {}
    classes = target_classes(train_df[target], target in dataset.ordinal_columns)
    real = real_holdout_predictions(
        size_matched_real_rows(train_df, reference_rows, seed, target),
        test_df,
        target,
        dataset.nominal_columns,
        classes,
        seed,
        xgb_params,
    )
    run = run_per_model(
        functools.partial(fairness_gap_scores, xgb_params=xgb_params, real_predictions=real),
        {
            name: (
                syn_df[train_df.columns],
                train_df,
                test_df,
                target,
                dataset.nominal_columns,
                classes,
                masks,
                seed,
            )
            for name, syn_df in synthetic_datasets.items()
        },
        compute_cfg or ComputeConfig(workers=1),
        n_columns=train_df.shape[1],
        label="fairness gaps",
    )
    return run.results


def find_uncovered_protected_columns(dataset: Dataset, selection_cfg, attacks_cfg) -> dict:
    """``{metric: [protected columns it has no score for]}`` for the selected ones of
    the fairness gaps and the subgroup privacy gap (see
    :func:`synthdata.evaluation.privacy_attacks.uncovered_protected_columns`).

    A metric that is not selected, or that this dataset cannot have at all
    (no test split, a continuous target), is not listed.
    """
    if (
        not dataset.protected_columns
        or dataset.test_imputed_df is None
        or dataset.test_imputed_df.empty
    ):
        return {}
    applies = {
        "fairness_gaps": _selected(selection_cfg, FAIRNESS_GAPS_NAME)
        and dataset.target_is_categorical,
        "subgroup_privacy": _selected(selection_cfg, HOLDOUT_DISTANCE_NAME),
    }
    if not any(applies.values()):
        return {}
    try:
        found = uncovered_protected_columns(dataset, attacks_cfg.unit)
    except Exception as exc:  # noqa: BLE001 -- a check must never stop the evaluation
        logger.warning("[custom] could not check the protected columns' groups: %s", exc)
        return {}
    return {metric: columns for metric, columns in found.items() if applies[metric] and columns}


def build_tstr_table(tstr_result: dict) -> pd.DataFrame:
    """Models x (TSTR macro scores, ``f1_<class>``, TSTS macro scores, the
    transfer gap's terms and the values behind them) table."""
    if not tstr_result:
        return pd.DataFrame()
    tsts = tstr_result.get("tsts") or {}

    def _row(name, s):
        row = {
            "tstr_macro_f1": s.macro_f1,
            "tstr_balanced_accuracy": s.balanced_accuracy,
            "tstr_macro_auprc": s.macro_auprc,
            "tstr_kappa": s.kappa,
            **{f"f1_{c}": v for c, v in s.per_class_f1.items()},
        }
        t = tsts.get(name)
        row.update(
            {
                "tsts_macro_f1": t.macro_f1 if t else float("nan"),
                "tsts_balanced_accuracy": t.balanced_accuracy if t else float("nan"),
                "tsts_macro_auprc": t.macro_auprc if t else float("nan"),
                "tsts_kappa": t.kappa if t else float("nan"),
            }
        )
        return row

    table = pd.DataFrame({name: _row(name, s) for name, s in tstr_result["scores"].items()}).T
    table = pd.concat([table, transfer_gap.gap_table(tstr_result).reindex(table.index)], axis=1)
    table.index.name = "model"
    return table


def run_privacy_evaluation(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset: Dataset,
    selection_cfg,
    attacks_cfg,
    seed: int,
    compute_cfg=None,
) -> dict:
    """Anonymeter attacks, DOMIAS and holdout-referenced DCR/NNDR, as selected in
    ``evaluation.custom`` (see synthdata.evaluation.privacy_attacks)."""
    return run_privacy_attack_evaluation(
        synthetic_datasets,
        dataset,
        attacks_cfg,
        run_anonymeter=_selected(selection_cfg, ANONYMETER_NAME),
        run_distances=_selected(selection_cfg, HOLDOUT_DISTANCE_NAME),
        seed=seed,
        compute_cfg=compute_cfg,
        run_domias=_selected(selection_cfg, DOMIAS_NAME),
    )
