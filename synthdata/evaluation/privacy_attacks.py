"""Custom privacy metrics: Anonymeter attacks, the DOMIAS membership attack and
holdout-referenced distance heuristics, all counting a patient (not an encounter) as the individual by
default (``evaluation.privacy_attacks.unit``).

Anonymeter (Giomi et al., PoPETs 2023) runs singling-out, linkability and
attribute-inference attacks against the training rows and reports each as
attack success *above* that of the same attack on the test split, the control
set the generator never saw. Quasi-identifiers are the attacker's auxiliary
knowledge and sensitive columns are the secrets it tries to infer; a second,
worst-case inference attack knows every column but the secret.

The distance metrics (DCR, NNDR) carry no privacy guarantee: Ganev & De
Cristofaro (2023) build reconstruction attacks against data that passes
them. They are reported only relative to unseen real rows (Platzer &
Reutterer, 2021): synthetic rows should be no closer to the training rows
than the test rows are, and a nearest-synthetic-row membership check should
not tell training patients from test patients apart.

DOMIAS (van Breugel et al., AISTATS 2023) is the stronger membership attack:
it flags a real record as a training member when the synthetic data is
denser around it than real data from the same population is, which catches
local overfitting that a nearest-row distance can miss. It follows
synthcity's ``DomiasMIAKDE`` (Gaussian KDEs from scipy), on a PCA
projection and in log space so that it works on wide data
(docs/verification.md).
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import DistanceMetric, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from synthdata.compute import run_per_model
from synthdata.config import ComputeConfig
from synthdata.data import Dataset
from synthdata.evaluation.primary import mia_rows
from synthdata.utils import category_labels, get_logger

logger = get_logger(__name__)

#: Name of each evaluator in ``evaluation.custom`` selection.
ANONYMETER_NAME = "anonymeter"
HOLDOUT_DISTANCE_NAME = "holdout_distance"
DOMIAS_NAME = "domias"

#: Anonymeter risks: attack success on training rows above the same attack on
#: unseen test rows, in [0, 1]; lower is better. The two inference risks are
#: the worst secret's: ``anonymeter_inference_risk`` for an attacker who knows
#: the quasi-identifiers, ``anonymeter_inference_full_record_risk`` for one who
#: knows every column but the secret (ranked by default; see
#: :func:`anonymeter_risks`).
ANONYMETER_METRICS = (
    "anonymeter_singling_out_risk",
    "anonymeter_linkability_risk",
    "anonymeter_inference_risk",
    "anonymeter_inference_full_record_risk",
)

#: ``attack`` label of the inference attack that knows the whole record.
FULL_RECORD_INFERENCE = "inference_full_record"

#: Holdout-referenced distance heuristics -> True when lower is better.
#: share and AUC are 0.5 when synthetic rows are no closer to the training
#: rows than to unseen ones; the ratios are 1 when synthetic rows are as far
#: from the training rows as the test rows are.
HOLDOUT_DISTANCE_METRICS = {
    "dcr_closer_to_train_share": True,
    "distance_mia_auc": True,
    "dcr_holdout_ratio": False,
    "nndr_holdout_ratio": False,
}

#: DOMIAS membership attack -> True (lower is better): AUC of telling unseen
#: test patients from training patients; 0.5 = no signal.
DOMIAS_METRICS = {"domias_mia_auc": True}

#: Holdout-referenced membership metrics that are ranked like a membership
#: AUC: 0.5 (or a ratio of 1) is the no-memorization value.
MEMBERSHIP_METRICS = {**HOLDOUT_DISTANCE_METRICS, **DOMIAS_METRICS}

#: Subgroup privacy gap (fairness of privacy): the distance membership attack
#: run within each protected group. Reported under fairness, unranked: a copy
#: of train leaks in every group alike, so its gap is near 0, the same as an
#: independent draw's; the worst group mostly repeats ``distance_mia_auc``.
SUBGROUP_PRIVACY_METRICS = (
    "subgroup_distance_mia_auc_gap",
    "subgroup_distance_mia_auc_max",
)

#: A protected group needs at least this many training and as many test
#: patients for its own membership AUC; smaller groups give too noisy an AUC.
SUBGROUP_MIN_PATIENTS = 10

#: Quantile of the DCR and NNDR distributions the ratios compare: privacy
#: risk sits in the closest rows, not the typical ones.
DISTANCE_QUANTILE = 0.05


def _one_row_per_patient(df: pd.DataFrame, patient_ids: pd.Series, seed: int) -> pd.DataFrame:
    """One random encounter per patient, so attack targets count patients."""
    ids = patient_ids.loc[df.index]
    order = np.random.default_rng(seed).permutation(len(df))
    keep = ~ids.iloc[order].duplicated()
    # Kept rows in the order of ``df``, whatever its row labels are.
    return df.iloc[np.sort(order[keep.to_numpy()])]


def _patient_ids(dataset: Dataset, unit: str, index: pd.Index) -> pd.Series:
    """Patient id per row; every row is its own patient for ``unit="row"`` or no id column."""
    if unit == "patient" and dataset.patient_ids is not None:
        return dataset.patient_ids.loc[index]
    return pd.Series(np.arange(len(index)), index=index)


# ---------------------------------------------------------------------------
# Holdout-referenced distances
# ---------------------------------------------------------------------------


def _encoder(reference: pd.DataFrame, nominal: list, holdout: pd.DataFrame | None = None):
    """Min-max scale numeric columns and one-hot nominal ones, fitted on ``reference``.

    The one-hot levels also include those of ``holdout``. A level missing
    from the encoder is coded as all zeros, which puts its row 1 away from
    every other level instead of sqrt(2): holdout rows with a level the
    training data lacks then look closer to every synthetic row than they
    are, which pulled ``dcr_closer_to_train_share`` below 0.5 for data with
    rare levels (docs/verification.md).
    """
    numeric = [c for c in reference.columns if c not in nominal]
    lo = reference[numeric].astype(float).min()
    span = (reference[numeric].astype(float).max() - lo).replace(0, 1.0)
    level_source = reference[nominal]
    if holdout is not None:
        level_source = pd.concat([level_source, holdout[nominal]], ignore_index=True)
    levels = {c: pd.Index(level_source[c].dropna().unique()) for c in nominal}

    def encode(frame: pd.DataFrame) -> np.ndarray:
        parts = [((frame[numeric].astype(float) - lo) / span).fillna(0.0).to_numpy()]
        for c in nominal:
            codes = levels[c].get_indexer(frame[c])
            onehot = np.zeros((len(frame), len(levels[c])))
            seen = codes >= 0
            onehot[np.flatnonzero(seen), codes[seen]] = 1.0
            parts.append(onehot)
        return np.hstack(parts)

    return encode


#: Sizes of the candidate lists :func:`_nearest` tries, as neighbours beyond
#: the ``k`` asked for. Only a speed setting: every row's list is proven to
#: hold its true nearest rows, or the row is searched exactly.
_SHORTLIST_EXTRA = (8, 256)


def _expansion_error_bound(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Per query row, a bound on the squared-distance error of the dot-product formula.

    Four times ``(d + 4) * eps * (|x| + max |y|)^2``; see :func:`_nearest`.
    """
    largest_norm = np.sqrt(np.einsum("ij,ij->i", reference, reference).max())
    query_norm = np.sqrt(np.einsum("ij,ij->i", query, query))
    return 4 * (reference.shape[1] + 4) * np.finfo(float).eps * (query_norm + largest_norm) ** 2


def _nearest(reference: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    """Exact Euclidean distances from each query row to its ``k`` nearest reference rows.

    Each returned distance is ``sqrt(sum((x - y) ** 2))`` computed directly on
    the two rows (scikit-learn ``DistanceMetric``), so identical rows are at
    exactly 0 and a row equally far from two identical rows gets two equal
    distances. scikit-learn's default search for wide tables does not give
    that: it expands the square into dot products and is off by up to about
    1e-6 for distances near zero, which broke exact ties in the scores built
    on these distances (docs/verification.md, "holdout-referenced DCR and
    NNDR"). A fully direct search is exact but was about 17 times slower on
    a wide table, so the default search is used to propose candidates only:

    1. the default search returns ``k + 8`` candidates per query row with
       approximate distances;
    2. the candidates' distances are recomputed directly and sorted;
    3. a row keeps that result only if its list provably holds the true
       ``k`` nearest: the list is the whole reference, or its ``k``-th
       direct distance is 0, or its ``k``-th squared direct distance is
       below the last candidate's squared approximate distance by more than
       the rounding error the expanded formula can make (below);
    4. the rows left (more reference rows than the list holds within rounding
       error of the ``k``-th, as with repeated rows or all-categorical
       tables) repeat steps 1 to 3 with ``k + 256`` candidates, and any still
       left are searched with the direct metric over the whole reference.

    Rounding bound: for rows of ``d`` columns the computed ``|x|^2 - 2 x.y +
    |y|^2`` differs from the true squared distance by at most
    ``(d + 2) * eps * (|x| + |y|)^2`` to first order (Higham, *Accuracy and
    Stability of Numerical Algorithms*, 2002, section 3.1: a computed dot
    product of length ``d`` is within ``d * eps * |x| |y|`` whatever the
    order of summation). The check uses four times that with ``d + 4`` terms
    to cover the square root, the squaring back and the direct distance's
    own rounding.
    """
    k = min(k, len(reference))
    exact = DistanceMetric.get_metric("euclidean")
    search = NearestNeighbors().fit(reference)
    bound = _expansion_error_bound(reference, query)
    distances = np.empty((len(query), k))
    rows = np.arange(len(query))
    for extra in _SHORTLIST_EXTRA:
        n_candidates = min(len(reference), k + extra)
        approximate, candidates = search.kneighbors(query[rows], n_neighbors=n_candidates)
        for row, listed in zip(rows, candidates, strict=True):
            direct = exact.pairwise(query[row : row + 1], reference[listed])[0]
            distances[row] = np.sort(direct)[:k]
        if n_candidates == len(reference):
            return distances
        kth = distances[rows, -1]
        proven = (kth == 0) | (kth**2 < approximate[:, -1] ** 2 - bound[rows])
        rows = rows[~proven]
        if not len(rows):
            return distances
    search = NearestNeighbors(n_neighbors=k, algorithm="brute", metric=exact).fit(reference)
    distances[rows] = search.kneighbors(query[rows])[0]
    return distances


def _nndr(distances: np.ndarray) -> np.ndarray:
    """Nearest / second-nearest distance ratio (0 for an exact copy)."""
    d1, d2 = distances[:, 0], distances[:, -1]
    return np.divide(d1, d2, out=np.zeros_like(d1), where=d2 > 0)


def holdout_distance_scores(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synthetic: pd.DataFrame,
    nominal: list,
    train_patients: pd.Series,
    holdout_patients: pd.Series,
    seed: int,
    keep_rows: bool = False,
):
    """Holdout-referenced DCR/NNDR heuristics for one synthetic dataset.

    ``keep_rows`` also returns the attack's per-unit closest distances,
    ``(member, nonmember)`` Series indexed by train and holdout unit id, so
    the ranking can resample them (evaluation.primary).

    ``dcr_closer_to_train_share``: share of synthetic rows nearer to a
    training row than to any test row (ties count half), against a random
    training sample with as many patients as the test split, so 0.5 is the
    no-memorization value (Platzer & Reutterer, 2021).
    ``distance_mia_auc``: AUC of telling those training patients from test
    patients by the distance from each patient's closest encounter to the
    synthetic data (a distance membership attack; 0.5 = no signal).
    ``dcr_holdout_ratio`` / ``nndr_holdout_ratio``: the 5th percentile of
    the synthetic rows' DCR (NNDR) to all training rows over the same
    percentile for the test rows; 1 = as far as unseen real rows. When the
    test rows' percentile is exactly 0 (they have exact twins in train), the
    ratio is 1 if the synthetic rows' is 0 as well and infinity otherwise.

    Distances are exact (:func:`_nearest`), so coinciding rows tie exactly.
    """
    columns = list(train.columns)
    encode = _encoder(train, [c for c in nominal if c in columns], holdout)
    x_train = encode(train)
    x_holdout = encode(holdout)
    x_syn = encode(synthetic[columns])

    holdout_ids = holdout_patients.to_numpy()
    n_holdout_patients = len(np.unique(holdout_ids))
    train_ids = train_patients.to_numpy()
    unique_train = np.unique(train_ids)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(
        unique_train, size=min(n_holdout_patients, len(unique_train)), replace=False
    )
    in_sample = np.isin(train_ids, sampled)
    x_ref = x_train[in_sample]

    d_ref = _nearest(x_ref, x_syn, 1)[:, 0]
    d_hold = _nearest(x_holdout, x_syn, 1)[:, 0]
    closer = float(np.mean(d_ref < d_hold) + 0.5 * np.mean(d_ref == d_hold))

    member_d = _nearest(x_syn, x_ref, 1)[:, 0]
    nonmember_d = _nearest(x_syn, x_holdout, 1)[:, 0]
    member = pd.Series(member_d).groupby(train_ids[in_sample]).min()
    nonmember = pd.Series(nonmember_d).groupby(holdout_ids).min()
    labels = np.r_[np.ones(len(member)), np.zeros(len(nonmember))]
    auc = float(roc_auc_score(labels, -np.r_[member.to_numpy(), nonmember.to_numpy()]))

    syn_train = _nearest(x_train, x_syn, 2)
    hold_train = _nearest(x_train, x_holdout, 2)

    def _ratio(syn_values: np.ndarray, hold_values: np.ndarray) -> float:
        reference = np.quantile(hold_values, DISTANCE_QUANTILE)
        value = np.quantile(syn_values, DISTANCE_QUANTILE)
        if reference == 0:
            return 1.0 if value == 0 else float("inf")
        return float(value / reference)

    scores = {
        "dcr_closer_to_train_share": closer,
        "distance_mia_auc": auc,
        "dcr_holdout_ratio": _ratio(syn_train[:, 0], hold_train[:, 0]),
        "nndr_holdout_ratio": _ratio(_nndr(syn_train), _nndr(hold_train)),
    }
    if keep_rows:
        return scores, (member, nonmember)
    return scores


def _hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of an AUC (Hanley & McNeil, 1982)."""
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (
        n_pos * n_neg
    )
    return float(np.sqrt(max(var, 0.0)))


def protected_group_masks(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    protected_columns: list,
    categorical: list,
    protected_bins: dict | None = None,
    group_names: dict | None = None,
) -> dict:
    """``{(column, group): (train_mask, holdout_mask)}`` for every protected group.

    The groups are the ones SynthEval's fairness metrics compare
    (:func:`synthdata.evaluation.syntheval_eval.binarize_protected`): each
    category or ``protected_bins`` bin holding at least 5% of the training
    rows, including the values of a two-valued column. A numeric column with more
    values and no bins has no groups and is left out.

    ``categorical`` must list the ordinal columns as well as the nominal ones
    (``Dataset.categorical_columns``). It only decides the groups; the
    classifiers and distances still read an ordinal column as ordered.
    ``group_names`` (``Dataset.protected_group_names``) names an ordinal
    column's groups by their labels instead of their codes; which rows are in
    a group and the order of the groups do not depend on it.
    """
    from synthdata.evaluation.syntheval_eval import (
        PROTECTED_MIN_GROUP_SHARE,
        binarize_protected,
    )

    protected_columns = [c for c in protected_columns if c in train.columns]
    if not protected_columns:
        return {}
    _, (train_bin, hold_bin), protected, _, groups = binarize_protected(
        train, [train, holdout], protected_columns, list(categorical), protected_bins
    )

    def _name(column, group):
        return (group_names or {}).get(column, {}).get(str(group), str(group))

    masks = {}
    for name, (column, group) in groups.items():
        masks[(column, _name(column, group))] = (
            train_bin[name].to_numpy() == 1,
            hold_bin[name].to_numpy() == 1,
        )
    for column in protected:
        if column in groups:
            continue
        shares = train[column].value_counts(normalize=True)
        for value in shares.index[shares >= PROTECTED_MIN_GROUP_SHARE]:
            masks[(column, _name(column, value))] = (
                (train[column] == value).to_numpy(),
                (holdout[column] == value).to_numpy(),
            )
    return masks


def uncovered_protected_columns(dataset, unit: str) -> dict:
    """Protected columns that no score of these two metrics is computed for.

    ``{"fairness_gaps": [...], "subgroup_privacy": [...]}``. A column is
    covered by the holdout fairness gaps when one of its groups can be scored
    (:func:`synthdata.evaluation.fairness_gaps.is_scorable`), and by the
    subgroup privacy gap when two of its groups have
    :data:`SUBGROUP_MIN_PATIENTS` patients in train and in test. Both depend
    on the real rows only, so the answer is the same for every model.
    """
    from synthdata.evaluation.fairness_gaps import is_scorable

    train, holdout = dataset.train_imputed_df, dataset.test_imputed_df
    protected = list(dataset.protected_columns or [])
    masks = protected_group_masks(
        train, holdout, protected, dataset.categorical_columns, dataset.protected_bins
    )
    train_ids = _patient_ids(dataset, unit, train.index).to_numpy()
    holdout_ids = _patient_ids(dataset, unit, holdout.index).to_numpy()
    scored = set()
    attacked = dict.fromkeys(protected, 0)
    for (column, _), (in_train, in_hold) in masks.items():
        if is_scorable(in_hold):
            scored.add(column)
        patients = min(len(pd.unique(train_ids[in_train])), len(pd.unique(holdout_ids[in_hold])))
        attacked[column] += patients >= SUBGROUP_MIN_PATIENTS
    return {
        "fairness_gaps": [c for c in protected if c not in scored],
        "subgroup_privacy": [c for c in protected if attacked[c] < 2],
    }


def subgroup_privacy_scores(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synthetic: pd.DataFrame,
    nominal: list,
    train_patients: pd.Series,
    holdout_patients: pd.Series,
    group_masks: dict,
) -> tuple[dict, list]:
    """The distance membership attack within each protected group.

    For each group, the AUC of telling its training patients from its test
    patients by the distance from each patient's closest encounter in the
    group to the synthetic data (``distance_mia_auc`` restricted to the
    group; all training patients of the group, since an AUC does not depend
    on the class sizes). A group with fewer than
    :data:`SUBGROUP_MIN_PATIENTS` patients on either side gets no AUC.

    Returns ``(scores, rows)``: ``subgroup_distance_mia_auc_gap`` is the
    largest spread (max - min group AUC) within one protected column, and
    ``subgroup_distance_mia_auc_max`` the worst group's AUC, both NaN when no
    column has two scored groups; ``rows`` holds one dict per group with its
    patient counts, AUC and Hanley-McNeil standard error.
    """
    columns = list(train.columns)
    encode = _encoder(train, [c for c in nominal if c in columns], holdout)
    x_syn = encode(synthetic[columns])
    member_d = _nearest(x_syn, encode(train), 1)[:, 0]
    nonmember_d = _nearest(x_syn, encode(holdout), 1)[:, 0]
    train_ids, holdout_ids = train_patients.to_numpy(), holdout_patients.to_numpy()

    rows, aucs_by_column = [], {}
    for (column, group), (in_train, in_hold) in group_masks.items():
        member = pd.Series(member_d[in_train]).groupby(train_ids[in_train]).min()
        nonmember = pd.Series(nonmember_d[in_hold]).groupby(holdout_ids[in_hold]).min()
        auc = se = np.nan
        if min(len(member), len(nonmember)) >= SUBGROUP_MIN_PATIENTS:
            labels = np.r_[np.ones(len(member)), np.zeros(len(nonmember))]
            score = -np.r_[member.to_numpy(), nonmember.to_numpy()]
            auc = float(roc_auc_score(labels, score))
            se = _hanley_mcneil_se(auc, len(member), len(nonmember))
            aucs_by_column.setdefault(column, []).append(auc)
        rows.append(
            {
                "column": column,
                "group": group,
                "n_train_patients": len(member),
                "n_test_patients": len(nonmember),
                "distance_mia_auc": auc,
                "auc_se": se,
            }
        )
    spreads = [max(a) - min(a) for a in aucs_by_column.values() if len(a) >= 2]
    worst = [max(a) for a in aucs_by_column.values() if len(a) >= 2]
    scores = {
        "subgroup_distance_mia_auc_gap": float(max(spreads)) if spreads else np.nan,
        "subgroup_distance_mia_auc_max": float(max(worst)) if worst else np.nan,
    }
    return scores, rows


# ---------------------------------------------------------------------------
# DOMIAS
# ---------------------------------------------------------------------------


#: Smallest variance kept, relative to the largest, when choosing DOMIAS
#: directions. Keeps each KDE covariance's condition number below about 1e8,
#: far from where a float64 Cholesky factorisation breaks down (~1e16).
_DOMIAS_RELATIVE_VARIANCE_TOL = 1e-8


def _shared_variance_basis(
    x_ref: np.ndarray, x_syn: np.ndarray, n_components: int | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Orthonormal directions along which both row sets vary, for DOMIAS's KDEs.

    First the principal components of the reference rows whose variance is
    above ``_DOMIAS_RELATIVE_VARIANCE_TOL`` times the largest (at most
    ``n_components``); then, inside that space, the principal components of
    the synthetic rows that pass the same test. The reference covariance is
    positive definite on the first space, so it stays so on any subspace of
    it, and the second step makes the synthetic covariance positive definite
    too. Returns ``(center, directions)`` with ``directions`` of shape
    ``(n_features, k)``, or None when no direction is left.
    """

    def components(x: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
        centered = x - x.mean(axis=0)
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        variance = singular**2 / max(len(x) - 1, 1)
        if variance.size == 0:
            return vt[:0], variance
        keep = variance > _DOMIAS_RELATIVE_VARIANCE_TOL * max(variance[0], floor)
        return vt[keep], variance[keep]

    center = x_ref.mean(axis=0)
    ref_dirs, ref_variance = components(x_ref, 0.0)
    if n_components is not None:
        ref_dirs = ref_dirs[:n_components]
    if len(ref_dirs) == 0:
        return None
    # Synthetic variance is judged against its own largest, so a generator
    # with a smaller spread keeps its directions, but never against less
    # than rounding noise of the reference scale (a constant synthetic set).
    syn_dirs, _ = components((x_syn - center) @ ref_dirs.T, 1e-8 * ref_variance[0])
    if len(syn_dirs) == 0:
        return None
    return center, ref_dirs.T @ syn_dirs.T


def domias_scores(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synthetic: pd.DataFrame,
    nominal: list,
    n_components: int | None,
    seed: int,
) -> dict:
    """DOMIAS membership AUC for one synthetic dataset (van Breugel et al., 2023).

    ``train`` and ``holdout`` hold one row per individual. The test rows are
    split in half at random: one half is the attacker's reference data (real
    rows from the population the generator never saw), the other the
    non-members; as many training rows are drawn as members. Every row is
    encoded as for the distance metrics (min-max numeric, one-hot nominal,
    fitted on train) and projected onto the principal components of the
    reference half that also carry variance in the synthetic rows (see
    :func:`_shared_variance_basis`), at most ``n_components`` of them.
    Gaussian KDEs (``scipy.stats.gaussian_kde``, Scott's bandwidth, as in synthcity's ``DomiasMIAKDE``) are fitted to the
    synthetic rows (p_G) and the reference rows (p_R), and each member and
    non-member is scored by log p_G - log p_R. ``domias_mia_auc`` is the AUC
    of that score (0.5 = no signal, 1 = every member found), reported as is:
    the direction is fixed by the attack, so a value below 0.5 is noise.

    Two deviations from synthcity's ``DomiasMIAKDE``, both needed on wide
    data (docs/verification.md): the projection keeps only directions with
    variance in both fitted sets, without which a KDE covariance is singular
    (e.g. categories seen only in the holdout, constant synthetic columns),
    and the ratio is taken in log space, because in hundreds of dimensions both densities underflow to
    0 and every record then ties at the same score (AUC 0.5 for a copy).
    """
    from scipy.stats import gaussian_kde

    columns = list(train.columns)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(holdout))
    n_ref = min(len(holdout) // 2, len(train))
    reference = holdout.iloc[order[:n_ref]]
    nonmembers = holdout.iloc[order[n_ref : 2 * n_ref]]
    members = train.iloc[rng.choice(len(train), size=n_ref, replace=False)]

    encode = _encoder(train, [c for c in nominal if c in columns], holdout)
    x_ref = encode(reference)
    x_syn = encode(synthetic[columns])
    basis = _shared_variance_basis(x_ref, x_syn, n_components)
    if basis is None:
        return {"domias_mia_auc": np.nan}
    center, directions = basis

    def project(x: np.ndarray) -> np.ndarray:
        return ((x - center) @ directions).T

    p_g = gaussian_kde(project(x_syn))
    p_r = gaussian_kde(project(x_ref))
    targets = np.hstack([project(encode(rows[columns])) for rows in (members, nonmembers)])
    score = p_g.logpdf(targets) - p_r.logpdf(targets)
    labels = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))]
    return {"domias_mia_auc": float(roc_auc_score(labels, score))}


# ---------------------------------------------------------------------------
# Anonymeter
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class AttackRisk:
    """One Anonymeter attack: risk above baseline with its confidence interval."""

    attack: str
    secret: str | None
    risk: float
    ci_low: float
    ci_high: float
    attack_rate: float
    baseline_rate: float
    control_rate: float
    #: False when Anonymeter flags the analysis as untrustworthy: the attack
    #: did no better than random guessing, or the control attack always won.
    #: For inference, random guessing is redrawn in :func:`_inference_results`.
    reliable: bool
    #: The counts behind the rates: attacks run on the training targets and
    #: how many succeeded, the same for the control targets, and the
    #: confidence level of the estimate. The ranking bootstrap redraws the
    #: risk from them (evaluation.primary.anonymeter_risk_draws).
    n_attacks: int | None = None
    n_success: int | None = None
    n_control_attacks: int | None = None
    n_control_success: int | None = None
    confidence_level: float | None = None


#: Categorical codes as strings, with 1.0 and 1 the same label.
_as_labels = category_labels


def _anonymeter_frame(frame: pd.DataFrame, categorical: list) -> pd.DataFrame:
    """Anonymeter treats object columns as categorical, numeric ones as continuous."""
    out = frame.copy()
    for column in categorical:
        out[column] = _as_labels(out[column])
    for column in out.columns.difference(categorical):
        out[column] = out[column].astype(float)
    return out


def _inference_hits(guesses: np.ndarray, secrets: np.ndarray, regression: bool) -> int:
    """How many guesses are right, the k-th guess against the k-th secret.

    Anonymeter's own rule: equal, or for a numeric secret within 5% of the
    guess. Its code divides by the signed guess, so any negative guess passed
    whatever the secret was, and a copy of the training rows scored a risk
    near 0 on a secret with negative values. Flipping the sign of both numbers
    where the guess is negative keeps their difference and makes the divisor
    the guess's size; non-negative guesses are scored as before.
    """
    from anonymeter.evaluators.inference_evaluator import evaluate_inference_guesses

    if regression:
        flip = np.where(guesses < 0, -1.0, 1.0)
        guesses, secrets = guesses * flip, secrets * flip
    return int(
        evaluate_inference_guesses(
            guesses=pd.Series(guesses), secrets=pd.Series(secrets), regression=regression
        ).sum()
    )


def _inference_results(
    evaluator,
    ori: pd.DataFrame,
    synthetic: pd.DataFrame,
    control: pd.DataFrame,
    secret: str,
    regression: bool,
    n_attacks: int,
    seed: int,
    confidence_level: float,
):
    """Anonymeter's results object for an evaluated inference attack, from recounted guesses.

    The guesses are the evaluator's; two counts of Anonymeter 1.1.0 are wrong
    (docs/verification.md). Numeric secrets: see :func:`_inference_hits`.
    Random guessing (the value of a random synthetic row): the library pairs
    guesses with targets by row label (``reindex_like``), so a guess whose
    label is not among the sampled targets becomes missing and counts as
    wrong. The rate came out far too low (0.08 instead of 0.70 for a secret
    with one common value) and every attack looked better than guessing. It
    is redrawn here and paired by position, with a generator of its own, so
    numpy's global one, which the attacks sample their targets with, is not
    moved. The risk does not use it, only ``reliable``.
    """
    from anonymeter.stats.confidence import EvaluationResults

    def hits(guesses: pd.Series, targets: pd.DataFrame) -> int:
        truth = targets.loc[guesses.index, secret]
        return _inference_hits(guesses.to_numpy(), truth.to_numpy(), regression)

    rng = np.random.default_rng(seed)
    truth = ori[secret].sample(n_attacks, random_state=rng)
    random_guesses = synthetic[secret].sample(
        n_attacks, replace=n_attacks > len(synthetic), random_state=rng
    )
    return EvaluationResults(
        n_attacks=(n_attacks, n_attacks, n_attacks),
        n_success=hits(evaluator._guesses_success, ori),
        n_baseline=_inference_hits(random_guesses.to_numpy(), truth.to_numpy(), regression),
        n_control=hits(evaluator._guesses_control, control),
        confidence_level=confidence_level,
    )


def _risk(results, attack: str, secret: str | None, confidence_level: float) -> AttackRisk:
    """One attack's row from Anonymeter's ``EvaluationResults``."""
    risk = results.risk()
    attack_rate = float(results.attack_rate.value)
    baseline_rate = float(results.baseline_rate.value)
    control_rate = float(results.control_rate.value)
    return AttackRisk(
        attack=attack,
        secret=secret,
        risk=float(risk.value),
        ci_low=float(risk.ci[0]),
        ci_high=float(risk.ci[1]),
        attack_rate=attack_rate,
        baseline_rate=baseline_rate,
        control_rate=control_rate,
        reliable=attack_rate > baseline_rate and control_rate < 1,
        n_attacks=int(results.n_attacks_ori),
        n_success=int(results.n_success),
        n_control_attacks=int(results.n_attacks_control),
        n_control_success=int(results.n_control),
        confidence_level=float(confidence_level),
    )


def anonymeter_risks(
    ori: pd.DataFrame,
    synthetic: pd.DataFrame,
    control: pd.DataFrame,
    categorical: list,
    quasi_identifiers: list,
    secrets: list,
    anonymeter_cfg,
    seed: int,
) -> list[AttackRisk]:
    """Run Anonymeter's attacks on one synthetic dataset.

    Singling out uses every column; linkability links the quasi-identifier
    part of a record to the rest of it (every other column); inference
    guesses each sensitive column from the quasi-identifiers. A second
    inference attack guesses it from every other column. That attacker is a
    worst case, not a realistic outsider, and is there because the first one
    has no scale when the quasi-identifiers are coarse: many rows then share
    a target's values, the attack copies the secret of one of them, and even
    an exact copy of the training rows scores about 0. With the whole record
    a copied row is found whatever the quasi-identifiers are. It attacks
    every available target (``n_attacks`` limits the others), since fewer
    only add noise to a ranked metric.

    An attack whose columns are not configured is skipped. Singling out takes
    ``seed``; linkability and inference sample their targets with numpy's global generator, so it is
    reseeded before each of them. Anonymeter's random linkability baseline
    draws from an unseeded generator, so only its ``baseline_rate`` varies
    between runs; the risk compares the attack with the control set, not
    with that baseline.
    """
    from anonymeter.evaluators import (
        InferenceEvaluator,
        LinkabilityEvaluator,
        SinglingOutEvaluator,
    )

    columns = list(ori.columns)
    categorical = [c for c in categorical if c in columns]
    ori = _anonymeter_frame(ori, categorical)
    control = _anonymeter_frame(control, categorical)
    synthetic = _anonymeter_frame(synthetic[columns], categorical)
    n_attacks = min(anonymeter_cfg.n_attacks, len(control), len(ori))
    level = anonymeter_cfg.confidence_level
    risks = []

    with warnings.catch_warnings():
        # Anonymeter's sanity warnings are recorded per attack as ``reliable``.
        warnings.filterwarnings("ignore", category=UserWarning, module="anonymeter")
        singling_out = SinglingOutEvaluator(
            ori=ori,
            syn=synthetic,
            control=control,
            n_attacks=n_attacks,
            n_cols=min(anonymeter_cfg.singling_out_n_cols, len(columns)),
            max_attempts=anonymeter_cfg.singling_out_max_attempts,
            seed=seed,
        )
        singling_out.evaluate(mode=anonymeter_cfg.singling_out_mode)
        risks.append(_risk(singling_out.results(level), "singling_out", None, level))

        # The second half is the rest of the record, not only the sensitive
        # columns: one low-cardinality secret ties every record, and an exact
        # copy of the training rows then scored a linkability risk of 0.01
        # (known-answer check; 0.996 with the rest of the record).
        rest = [c for c in columns if c not in set(quasi_identifiers)]
        if quasi_identifiers and rest:
            np.random.seed(seed)
            linkability = LinkabilityEvaluator(
                ori=ori,
                syn=synthetic,
                control=control,
                n_attacks=n_attacks,
                aux_cols=(list(quasi_identifiers), rest),
                n_neighbors=anonymeter_cfg.linkability_n_neighbors,
            )
            linkability.evaluate(n_jobs=1)
            risks.append(_risk(linkability.results(level), "linkability", None, level))

        def infer(attack: str, secret: str, known: list, n: int) -> AttackRisk:
            regression = secret not in categorical
            np.random.seed(seed)
            inference = InferenceEvaluator(
                ori=ori,
                syn=synthetic,
                control=control,
                aux_cols=[c for c in known if c != secret],
                secret=secret,
                regression=regression,
                n_attacks=n,
            )
            inference.evaluate(n_jobs=1)
            results = _inference_results(
                inference, ori, synthetic, control, secret, regression, n, seed, level
            )
            return _risk(results, attack, secret, level)

        if quasi_identifiers:
            risks += [infer("inference", s, quasi_identifiers, n_attacks) for s in secrets]
        n_targets = min(len(control), len(ori))
        risks += [infer(FULL_RECORD_INFERENCE, s, columns, n_targets) for s in secrets]
    return risks


def summarize_anonymeter(risks: list[AttackRisk]) -> dict:
    """One risk per attack; an inference risk is the worst secret's (NaN when skipped)."""

    def worst(attack: str) -> float:
        return max((r.risk for r in risks if r.attack == attack), default=np.nan)

    return {
        "anonymeter_singling_out_risk": worst("singling_out"),
        "anonymeter_linkability_risk": worst("linkability"),
        "anonymeter_inference_risk": worst("inference"),
        "anonymeter_inference_full_record_risk": worst(FULL_RECORD_INFERENCE),
    }


# ---------------------------------------------------------------------------
# Evaluation stage entry point
# ---------------------------------------------------------------------------


def run_privacy_attack_evaluation(
    synthetic_datasets: dict[str, pd.DataFrame],
    dataset: Dataset,
    attacks_cfg,
    run_anonymeter: bool,
    run_distances: bool,
    seed: int,
    compute_cfg=None,
    run_domias: bool = False,
) -> dict:
    """Score every synthetic dataset with the selected privacy evaluators.

    Returns ``{"scores": {model: {metric: value}}, "attacks": DataFrame,
    "subgroups": DataFrame}`` (``attacks`` holds every Anonymeter attack with
    its interval and its attack and baseline success rates; ``subgroups``
    the distance membership AUC per protected group, see
    :func:`subgroup_privacy_scores`), or ``{}`` when neither evaluator is
    selected or there is no test split to act as unseen data. A model whose
    scoring fails is logged and left out (NaN in the combined table).
    """
    if not (run_anonymeter or run_distances or run_domias):
        return {}
    if dataset.test_imputed_df is None or dataset.test_imputed_df.empty:
        logger.warning("[custom] privacy attacks need a test split as the control set; skipping")
        return {}

    train = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
    holdout = dataset.test_imputed_df[train.columns]
    unit = attacks_cfg.unit
    train_patients = _patient_ids(dataset, unit, train.index)
    holdout_patients = _patient_ids(dataset, unit, holdout.index)
    categorical = list(dataset.nominal_columns)
    if dataset.target_is_categorical:
        categorical.append(dataset.target_column)
    if run_anonymeter:
        ori = _one_row_per_patient(train, train_patients, seed)
        control = _one_row_per_patient(holdout, holdout_patients, seed)
        # Same size as the control set: whether a predicate singles out one
        # record depends on how many records there are, so a larger target
        # set would bias the singling-out risk down.
        drawn = pd.Series(np.arange(len(ori))).sample(
            n=min(len(ori), len(control)), random_state=seed
        )
        ori = ori.iloc[np.sort(drawn.to_numpy())]
        if not dataset.quasi_identifier_columns or not dataset.sensitive_columns:
            logger.info(
                "[custom] Anonymeter linkability needs quasi-identifier columns, inference "
                "needs sensitive columns (and quasi-identifiers for the attack that knows "
                "only those); attacks without their columns are skipped"
            )

    else:
        ori = control = None
    # DOMIAS scores individuals, so each patient keeps one random encounter.
    domias_rows = (
        (
            _one_row_per_patient(train, train_patients, seed),
            _one_row_per_patient(holdout, holdout_patients, seed),
        )
        if run_domias
        else None
    )
    group_masks = (
        protected_group_masks(
            train,
            holdout,
            list(dataset.protected_columns or []),
            dataset.categorical_columns,
            dataset.protected_bins,
            dataset.protected_group_names(),
        )
        if run_distances
        else {}
    )

    # Models are scored in parallel processes per compute_cfg; a failed one
    # is logged there and left out.
    run = run_per_model(
        _score_one,
        {
            name: (
                name,
                syn_df,
                train,
                holdout,
                categorical,
                train_patients,
                holdout_patients,
                ori,
                control,
                dataset.quasi_identifier_columns,
                dataset.sensitive_columns,
                attacks_cfg.anonymeter,
                run_anonymeter,
                run_distances,
                group_masks,
                seed,
                domias_rows,
                attacks_cfg.domias.n_components,
            )
            for name, syn_df in synthetic_datasets.items()
        },
        compute_cfg or ComputeConfig(workers=1),
        n_columns=train.shape[1],
        label="privacy attacks",
    )
    scores = {name: result[0] for name, result in run.results.items()}
    attack_rows = [r for result in run.results.values() for r in result[1]]
    subgroup_rows = [r for result in run.results.values() for r in result[2]]
    distance_rows = {
        name: mia_rows(result[3][0], result[3][1], holdout_patients)
        for name, result in run.results.items()
        if result[3] is not None
    }
    return {
        "scores": scores,
        "attacks": pd.DataFrame(attack_rows),
        "subgroups": pd.DataFrame(subgroup_rows),
        "distance_rows": distance_rows,
        "unit": unit,
    }


def _score_one(
    name,
    syn_df,
    train,
    holdout,
    categorical,
    train_patients,
    holdout_patients,
    ori,
    control,
    quasi_identifier_columns,
    sensitive_columns,
    anonymeter_cfg,
    run_anonymeter,
    run_distances,
    group_masks,
    seed,
    domias_rows,
    domias_n_components,
) -> tuple[dict, list, list, tuple | None]:
    """Privacy scores, Anonymeter attack rows, per-group membership rows and
    the distance attack's per-unit distances for one synthetic dataset.

    Each evaluator runs on its own: one that raises is logged with the model
    and evaluator and its metrics stay empty (NaN in the combined table),
    while the others still report. Before this, one failing DOMIAS fit
    dropped Anonymeter and the distance metrics for that model too.
    """
    row, attack_rows, subgroup_rows, distance_rows = {}, [], [], None

    def isolated(evaluator: str, fn) -> None:
        try:
            fn()
        except Exception as err:  # noqa: BLE001 - one evaluator must not drop the others
            logger.warning(
                "[custom] privacy evaluator %s failed for %s (%s: %s); its metrics are left empty",
                evaluator,
                name,
                type(err).__name__,
                err,
            )

    def distances() -> None:
        nonlocal distance_rows, subgroup_rows
        scores, rows_ = holdout_distance_scores(
            train, holdout, syn_df, categorical, train_patients, holdout_patients, seed, True
        )
        row.update(scores)
        distance_rows = rows_
        if group_masks:
            subgroup_scores, rows = subgroup_privacy_scores(
                train, holdout, syn_df, categorical, train_patients, holdout_patients, group_masks
            )
            row.update(subgroup_scores)
            subgroup_rows = [{"model": name, **r} for r in rows]

    def domias() -> None:
        members, nonmembers = domias_rows
        row.update(
            domias_scores(members, nonmembers, syn_df, categorical, domias_n_components, seed)
        )

    def anonymeter() -> None:
        nonlocal attack_rows
        risks = anonymeter_risks(
            ori,
            syn_df,
            control,
            categorical,
            quasi_identifier_columns,
            sensitive_columns,
            anonymeter_cfg,
            seed,
        )
        row.update(summarize_anonymeter(risks))
        attack_rows = [{"model": name, **dataclasses.asdict(r)} for r in risks]

    if run_distances:
        isolated("distances", distances)
    if domias_rows is not None:
        isolated("DOMIAS", domias)
    if run_anonymeter:
        isolated("Anonymeter", anonymeter)
    return row, attack_rows, subgroup_rows, distance_rows
