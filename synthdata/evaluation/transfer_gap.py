"""Transfer gap: how closely modelling on a synthetic dataset behaves like modelling on real data.

Holdout TSTR says what a model learns from a synthetic dataset. It does not
say whether working inside the dataset looks like working with real data: a
generator can keep TSTR while making the target far easier (or harder) to
predict than it is, so that a model validated on the synthetic rows reads a
score it will not reach on real rows. The transfer gap puts both into one
number, with the fixed TSTR classifier (:mod:`synthdata.evaluation.tstr`,
class-balanced row weights) and one score (Cohen's kappa or macro AUPRC).
Four values are measured per dataset:

- ``trtr``: fitted on the real reference rows (as many as the dataset has,
  :func:`synthdata.evaluation.sizes.size_matched_real_rows`), scored on the
  real holdout;
- ``tstr``: fitted on all rows of the dataset, scored on the holdout;
- ``tsts``: fitted on 80% of the dataset, scored on its other 20%;
- ``part_tstr``: that same 80% fit, scored on the holdout;

and combined as::

    tstr_gap     = |trtr - tstr|
    tsts_gap     = |tsts - part_tstr|
    transfer_gap = tstr_gap + tsts_gap      (0 = behaves like real data)

``tsts_gap`` compares two scores of one fit, so it does not carry the
difference between a classifier fitted on 80% and on 100% of the rows. The
absolute values count both directions: a dataset that teaches more than real
rows do, or that validates pessimistically, is as far from real data as the
opposite. The signed differences (:data:`SIGNED_TERMS`) are reported next to
the terms so the direction stays visible.

Custom code: no library offers this combination (the scores themselves are
scikit-learn's, through ``tstr_scores``). Two properties of an absolute
value of a noisy difference follow, both pinned by tests and described in
docs/verification.md ("Transfer gap"): the terms have a noise floor above 0
even when nothing is wrong, and recomputing them on a bootstrap resample
overstates them near 0, so the ranking bootstrap centres the draws on the
point value (:func:`centred_gap_draws`).
"""

import numpy as np
import pandas as pd

from synthdata.evaluation.tstr import TSTRScores, tstr_scores

#: Scores the gap is computed in: ``TSTRScores`` attribute -> column suffix.
SCORES = ("kappa", "macro_auprc")
#: The two terms and their sum, in table order.
TERMS = ("tstr_gap", "tsts_gap", "transfer_gap")
#: Signed differences behind the two terms: positive when the dataset teaches
#: less than real rows, and when validating on the dataset is optimistic.
SIGNED_TERMS = ("trtr_minus_tstr", "tsts_minus_part_tstr")
#: The four measured values, in the order of :func:`gap_terms`' arguments.
VALUES = ("trtr", "tstr", "tsts", "part_tstr")

#: Combined-table metrics: ``<term>_<score>`` for every term and score, lower is better.
GAP_METRICS = tuple(f"{term}_{score}" for score in SCORES for term in TERMS)
#: Reported next to them (tstr_holdout.csv): the real reference's score, the
#: 80% fit's holdout score and the signed differences.
REPORTED_COLUMNS = tuple(
    f"{name}_{score}" for score in SCORES for name in ("trtr", "part_tstr", *SIGNED_TERMS)
)


def split_metric(metric: str) -> tuple[str, str] | None:
    """``("transfer_gap", "kappa")`` for ``"transfer_gap_kappa"``; None for another metric."""
    for score in SCORES:
        for term in TERMS:
            if metric == f"{term}_{score}":
                return term, score
    return None


def gap_terms(trtr, tstr, tsts, part_tstr) -> dict:
    """The two terms and their sum from the four scores (floats or arrays)."""
    tstr_gap = np.abs(np.asarray(trtr, dtype=float) - np.asarray(tstr, dtype=float))
    tsts_gap = np.abs(np.asarray(tsts, dtype=float) - np.asarray(part_tstr, dtype=float))
    total = tstr_gap + tsts_gap
    if total.ndim == 0:
        return {
            "tstr_gap": float(tstr_gap),
            "tsts_gap": float(tsts_gap),
            "transfer_gap": float(total),
        }
    return {"tstr_gap": tstr_gap, "tsts_gap": tsts_gap, "transfer_gap": total}


def centred_gap_draws(point: float, signed) -> np.ndarray:
    """Bootstrap draws of one term from the draws of its signed difference.

    ``|signed|`` recomputed on a resample is larger on average than the point
    value when the difference is within noise of 0, because the resample's
    noise is folded on top of the noise the point value already holds. The
    draws are shifted so their mean is ``point`` (the usual bootstrap bias
    correction, as for the Anonymeter risks in
    :func:`synthdata.evaluation.primary.anonymeter_risk_draws`), then kept
    at or above 0. Away from 0 this leaves ``|signed|`` unchanged.
    """
    magnitude = np.abs(np.asarray(signed, dtype=float))
    return np.clip(magnitude - magnitude.mean() + point, 0.0, None)


def score_values(
    reference: TSTRScores | None,
    tstr: TSTRScores | None,
    tsts: TSTRScores | None,
    part_tstr: TSTRScores | None,
) -> dict:
    """``{score: {value, term and signed-difference names: number}}`` of one
    dataset. A missing fit gives NaN for its value and for every term that
    needs it: never 0, which would read as "no gap"."""
    out = {}
    for score in SCORES:
        values = {
            name: float(getattr(result, score)) if result is not None else float("nan")
            for name, result in zip(VALUES, (reference, tstr, tsts, part_tstr), strict=True)
        }
        out[score] = {
            **values,
            **gap_terms(**values),
            "trtr_minus_tstr": values["trtr"] - values["tstr"],
            "tsts_minus_part_tstr": values["tsts"] - values["part_tstr"],
        }
    return out


def transfer_gap_scores(
    dataset_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_column: str,
    nominal_columns: list,
    classes: list,
    seeds: list,
    groups: pd.Series | None = None,
    target_order: list | None = None,
    xgb_params: dict | None = None,
) -> dict:
    """The transfer gap of one dataset: :func:`score_values` of its four fits.

    ``reference_df``: the real rows the reference is fitted on (the caller
    matches their number to the dataset's). ``groups``: one patient id per
    row of ``dataset_df`` when its rows are real (the train copy), so that no
    patient is on both sides of the 80/20 split. The pipeline computes the
    same values in :func:`synthdata.evaluation.custom_eval.run_tstr_evaluation`,
    which fits the reference once for all datasets.
    """
    from synthdata.evaluation.custom_eval import dataset_tstr_scores

    reference = tstr_scores(
        reference_df,
        holdout_df,
        target_column,
        nominal_columns,
        classes,
        seeds,
        target_order=target_order,
        xgb_params=xgb_params,
    )
    fits = dataset_tstr_scores(
        dataset_df,
        holdout_df,
        target_column,
        nominal_columns,
        classes,
        seeds,
        groups,
        target_order=target_order,
        xgb_params=xgb_params,
    )
    return score_values(reference, fits.tstr, fits.tsts, fits.part_tstr)


def gap_table(tstr_result: dict | None) -> pd.DataFrame:
    """Datasets x (:data:`GAP_METRICS`, :data:`REPORTED_COLUMNS`) from the
    holdout TSTR result; empty when it holds no real reference."""
    result = tstr_result or {}
    reference = result.get("reference")
    scores = result.get("scores") or {}
    if reference is None or not scores:
        return pd.DataFrame(index=list(scores))
    tsts, part = result.get("tsts") or {}, result.get("part_tstr") or {}
    rows = {}
    for name, tstr in scores.items():
        values = score_values(reference, tstr, tsts.get(name), part.get(name))
        rows[name] = {
            f"{key}_{score}": values[score][key]
            for score in SCORES
            for key in (*TERMS, "trtr", "part_tstr", *SIGNED_TERMS)
        }
    return pd.DataFrame.from_dict(rows, orient="index")[[*GAP_METRICS, *REPORTED_COLUMNS]]
