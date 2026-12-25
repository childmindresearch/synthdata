"""Primary metric set, baseline-anchored scores, Pareto front and the ranking bootstrap.

The ranking reads a short, pre-registered list of metrics
(``evaluation.primary_metrics``); every other metric is still computed and
reported as a diagnostic. Each primary metric is placed on the scale the two
baselines span instead of a min-max over the models of the run:

* fidelity, utility and fairness: 0 = ``baseline_marginals`` (every column
  kept, every relationship between columns lost), 1 = ``baseline_train_copy``
  (real rows);
* privacy: 0 = ``baseline_train_copy`` (every row a real record),
  1 = ``baseline_marginals`` (no row tied to a training record).

A TSTR macro AUPRC of 0.6 so reads "recovers 60% of the real-data signal
the marginals lack", whatever other models were run. Values outside [0, 1]
are kept in the type scores (a model can beat the train copy), and clipped
to [GEOMETRIC_FLOOR, 1] only inside the overall score, the weighted
geometric mean of the type scores. Anchors are the baselines' means over
their seed replicates. A metric whose baselines do not sit in the expected
order (or tie) has no scale and is left out of the scores, with a warning.

Noise (S3): :func:`bootstrap_draws` resamples, in each draw, the holdout
patients (one resample shared by every model, so comparisons are paired)
and each model's seed replicates (with replacement), recomputes the metrics
scored on the holdout from their per-row outputs (:class:`HoldoutRows`),
re-anchors, and recomputes every score. The holdout correlation difference
is recomputed from the resampled holdout's association matrix
(:mod:`.association`). Anonymeter risks are redrawn from
the sampling distribution of their attack counts
(:func:`anonymeter_risk_draws`). The transfer gap's terms are absolute
values of differences recomputed on the resampled holdout (and on each
dataset's own resampled score rows), centred on their point values
(:func:`synthdata.evaluation.transfer_gap.centred_gap_draws`). The other primary metrics vary by seed
replicate only; :func:`noise_models` names the source each metric has, and
the report prints it. Reasons in docs/verification.md ("Ranking noise").
"""

import dataclasses
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import norm

from synthdata.evaluation.association import AssociationRows, second_order_draws
from synthdata.evaluation.catalog import HOLDOUT_CORRELATION_METRIC, METRIC_TYPES
from synthdata.evaluation.transfer_gap import GAP_METRICS, centred_gap_draws, split_metric
from synthdata.evaluation.tstr import class_ranks
from synthdata.utils import get_logger, split_replicate_name

logger = get_logger(__name__)

COPY = "baseline_train_copy"
MARGINALS = "baseline_marginals"
TYPES = METRIC_TYPES
#: Baseline scored 1 on each type (the other one scores 0).
BEST_ANCHOR = {"fidelity": COPY, "utility": COPY, "privacy": MARGINALS, "fairness": COPY}
#: Dimensions of the Pareto front. Fidelity and utility pull against privacy
#: (the train copy is best on the first two and worst on the third), so "not
#: beaten on all three" picks out the real compromises. Fairness is left out:
#: it is anchored like utility, so it adds no opposing direction, its score
#: rests on one metric that is often left out as unseparated (which would
#: change the front's shape between runs), and every added dimension puts
#: more models on the front. It still counts in the overall score
#: (docs/verification.md, "Ranking noise").
PARETO_DIMS = ("fidelity", "utility", "privacy")
#: Type scores are floored here inside the geometric mean (as the composite does).
GEOMETRIC_FLOOR = 0.01

#: Raw values past the no-leak reference earn no credit, as in the composite:
#: an attack below its baseline, or synthetic rows further from training rows
#: than unseen real rows, are not more private, only less useful.
_REFERENCE_CLIP = {
    "distance_mia_auc": (0.5, None),
    "domias_mia_auc": (0.5, None),
    "dcr_closer_to_train_share": (0.5, None),
    "dcr_holdout_ratio": (None, 1.0),
    "nndr_holdout_ratio": (None, 1.0),
    "anonymeter_singling_out_risk": (0.0, None),
    "anonymeter_linkability_risk": (0.0, None),
    "anonymeter_inference_risk": (0.0, None),
    "anonymeter_inference_full_record_risk": (0.0, None),
}

#: Direction of the default primary metrics (+1 higher is better, -1 lower).
KNOWN_SIGNS = {
    "tstr_macro_auprc": 1.0,
    "tstr_kappa": 1.0,
    "corr_mat_diff": -1.0,
    "corr_mat_diff_holdout": -1.0,
    "distance_mia_auc": -1.0,
    "domias_mia_auc": -1.0,
    "dcr_closer_to_train_share": -1.0,
    "anonymeter_singling_out_risk": -1.0,
    "anonymeter_linkability_risk": -1.0,
    "anonymeter_inference_risk": -1.0,
    "anonymeter_inference_full_record_risk": -1.0,
    "demographic_parity_gap_error": -1.0,
    "equalized_odds_gap_error": -1.0,
    "equal_opportunity_gap_error": -1.0,
    **dict.fromkeys(GAP_METRICS, -1.0),
}

#: File (in the evaluation folder) with each primary metric's raw and anchored value.
PRIMARY_FILENAME = "primary_metrics.csv"

#: One-sided level at which the baselines must differ for a metric to be anchored.
SPAN_CONFIDENCE = 0.95

#: Holdout draws are computed in chunks of this many to bound memory.
_CHUNK = 200

#: Tag of the random stream that redraws Anonymeter's attack counts.
_ATTACK_STREAM = 0xA77AC
#: Tag of the random streams that resample each dataset's own score rows
#: (transfer gap), so the holdout resamples do not depend on them.
_OWN_ROWS_STREAM = 0x0A2B


@dataclasses.dataclass
class PrimarySpec:
    """The resolved primary metrics: combined-table columns, type and direction."""

    columns: list
    #: +1 when a higher raw value is better, -1 when lower is, per column.
    signs: dict
    #: Columns scored on |value| (signed gaps where 0 is ideal).
    absolute: set
    #: ``{column: reason}`` for configured metrics left out.
    dropped: dict

    @property
    def types(self) -> dict:
        return {c: c[1] for c in self.columns}


def resolve_primary(names: list, raw: pd.DataFrame, directions: pd.DataFrame) -> PrimarySpec:
    """Map ``evaluation.primary_metrics`` names to combined-table columns.

    A name is a metric (level 3 of the columns) or ``framework/type/metric``.
    A name matching no column is logged and left out (the metric was not
    selected or failed for every model); one matching several is an error,
    and so is a full path whose metric is filed under another type.
    """
    columns, signs, absolute, dropped = [], {}, set(), {}
    for name in names:
        parts = tuple(name.split("/"))
        matches = [c for c in raw.columns if (c == parts if len(parts) == 3 else c[2] == name)]
        if len(matches) > 1:
            raise ValueError(
                f"evaluation.primary_metrics: {name!r} matches {matches}; "
                "write it as framework/type/metric"
            )
        if not matches and len(parts) == 3:
            moved = [c for c in raw.columns if (c[0], c[2]) == (parts[0], parts[2])]
            if moved:
                # A full path names its type; a metric whose type changed
                # (0.50.0 moved the distribution metrics from utility to
                # fidelity) must not drop out of the ranking unnoticed.
                raise ValueError(
                    f"evaluation.primary_metrics: {name!r} matches no metric; "
                    f"{parts[2]!r} is filed as {'/'.join(moved[0])!r}"
                )
        if not matches:
            dropped[name] = "not computed in this run"
            continue
        column = matches[0]
        if column[1] not in TYPES:
            dropped[name] = f"type {column[1]!r} is not one of {', '.join(TYPES)}"
            continue
        direction = directions.loc[column, "direction"] if column in directions.index else None
        if column[2] in KNOWN_SIGNS:
            # Read from the data, a direction can come out "unknown" when the
            # models tie; the defaults' directions are fixed by definition.
            signs[column] = KNOWN_SIGNS[column[2]]
        elif direction == "closer to 0":
            absolute.add(column)
            signs[column] = -1.0
        elif direction in ("higher", "lower"):
            signs[column] = 1.0 if direction == "higher" else -1.0
        else:
            dropped[name] = f"direction {direction!r} unknown (reported, not ranked?)"
            continue
        columns.append(column)
    for name, reason in dropped.items():
        logger.warning("[ranking] primary metric %s left out: %s", name, reason)
    return PrimarySpec(columns, signs, absolute, dropped)


def anchor_input(raw: pd.DataFrame, spec: PrimarySpec) -> pd.DataFrame:
    """The raw primary values the anchors apply to: |value| for signed gaps,
    privacy values clipped at their no-leak reference."""
    table = raw[spec.columns].astype(float).copy()
    for column in spec.columns:
        if column in spec.absolute:
            table[column] = table[column].abs()
        lower, upper = _REFERENCE_CLIP.get(column[2], (None, None))
        table[column] = table[column].clip(lower=lower, upper=upper)
    return table


def _groups(names: list) -> dict:
    """``{model: positions in names}`` of each model's seed replicates."""
    groups: dict = {}
    for i, name in enumerate(names):
        groups.setdefault(split_replicate_name(str(name))[0], []).append(i)
    return {m: np.asarray(p) for m, p in groups.items()}


def _scores(
    values: np.ndarray,
    spec: PrimarySpec,
    picks: dict,
    weights: dict,
) -> dict:
    """Anchored scores of every replicate and model, for each of ``B`` draws.

    ``values``: ``(B, N, K)`` anchor inputs (draws x replicate names x primary
    columns). ``picks``: ``{model: (B, R) positions into names}``, the
    replicates each draw averages (the baselines' picks give the anchors).
    Returns ``{"anchored": (B, N, K), "<dim>_rep": (B, N), "<dim>": (B, M)}``
    for dim in overall and each type present, models in ``picks`` order.
    """
    n_draws = values.shape[0]
    rows = np.arange(n_draws)[:, None]

    def model_mean(array: np.ndarray, model: str) -> np.ndarray:
        # array (B, N, ...) -> mean over each draw's picked replicates.
        return np.nanmean(array[rows, picks[model]], axis=1)

    signs = np.array([spec.signs[c] for c in spec.columns])
    best = np.stack(
        [model_mean(values, BEST_ANCHOR[c[1]])[:, k] for k, c in enumerate(spec.columns)], 1
    )
    worst = np.stack(
        [
            model_mean(values, MARGINALS if BEST_ANCHOR[c[1]] == COPY else COPY)[:, k]
            for k, c in enumerate(spec.columns)
        ],
        1,
    )
    span = best - worst
    valid = (span * signs) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        anchored = (values - worst[:, None, :]) / np.where(valid, span, np.nan)[:, None, :]
    # A metric a replicate lacks while the scale exists scores the worst value
    # any replicate obtained on it, and never above 0 (the worse baseline), as
    # a missing metric scores worst in the composite. Anchored scores have no
    # lower bound, so a plain 0 would rank a failed fit above a completed one
    # that scored below the worse baseline.
    with _quiet():
        lowest = np.fmin(np.nanmin(anchored, axis=1), 0.0)
    lowest = np.where(np.isnan(lowest), 0.0, lowest)
    anchored = np.where(np.isnan(values) & valid[:, None, :], lowest[:, None, :], anchored)

    # The baselines' gap in the better direction, per draw and metric.
    out: dict = {"anchored": anchored, "span": span * signs}
    log_total = np.zeros(values.shape[:2])
    weight_total = np.zeros(values.shape[:2])
    for type_ in TYPES:
        cols = [k for k, c in enumerate(spec.columns) if c[1] == type_]
        if not cols:
            continue
        with np.errstate(invalid="ignore"), _quiet():
            score = np.nanmean(anchored[:, :, cols], axis=2)
        out[f"{type_}_rep"] = score
        weight = float(weights.get(type_, 1.0))
        if weight > 0:
            ok = ~np.isnan(score)
            floored = np.clip(np.where(ok, score, 1.0), GEOMETRIC_FLOOR, 1.0)
            log_total += np.where(ok, weight * np.log(floored), 0.0)
            weight_total += np.where(ok, weight, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["overall_rep"] = np.where(weight_total > 0, np.exp(log_total / weight_total), np.nan)
    for dim in ("overall", *TYPES):
        if f"{dim}_rep" in out:
            with _quiet():
                out[dim] = np.stack([model_mean(out[f"{dim}_rep"], m) for m in picks], axis=1)
    return out


class _quiet(np.errstate):
    """Silence numpy's "mean of empty slice" warnings for all-NaN slices."""

    def __init__(self):
        super().__init__(invalid="ignore")

    def __enter__(self):
        import warnings

        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)
        return super().__enter__()

    def __exit__(self, *exc):
        super().__exit__(*exc)
        self._catch.__exit__(*exc)


def point_scores(raw: pd.DataFrame, spec: PrimarySpec, weights: dict) -> dict:
    """Anchored primary scores on the full data.

    Returns ``{"anchored": DataFrame (replicates x primary columns),
    "replicates": DataFrame (replicates x overall and each type present)}``.
    Metrics whose baselines are missing or out of order are moved to
    ``spec.dropped``.
    """
    names = list(raw.index)
    groups = _groups(names)
    missing = [b for b in (COPY, MARGINALS) if b not in groups]
    if missing:
        raise ValueError(f"primary metrics need both baselines; missing {missing}")
    values = anchor_input(raw, spec).to_numpy()[None]
    picks = {m: p[None, :] for m, p in groups.items()}
    out = _scores(values, spec, picks, weights)
    anchored = pd.DataFrame(
        out["anchored"][0], index=names, columns=pd.MultiIndex.from_tuples(spec.columns)
    )
    for column in spec.columns:
        if anchored[column].isna().all():
            spec.dropped[column[2]] = (
                "the baselines are not in the expected order on it (or tie), so it has no scale"
            )
            logger.warning(
                "[ranking] primary metric %s left out: %s", column[2], spec.dropped[column[2]]
            )
    replicates = pd.DataFrame(
        {dim: out[f"{dim}_rep"][0] for dim in ("overall", *TYPES) if f"{dim}_rep" in out},
        index=names,
    )
    return {"anchored": anchored, "replicates": replicates}


def primary_table(combined: pd.DataFrame) -> pd.DataFrame:
    """Long table of the primary metrics: model, replicate, metric, type, raw
    value, the two anchors, the anchored score and the noise the ranking
    bootstrap gave the metric (``noise_model``, see :func:`noise_models`);
    written as ``primary_metrics.csv``."""
    spec = combined.attrs["primary_spec"]
    anchored = combined.attrs["primary_anchored"]
    noise = combined.attrs.get("primary_noise") or {}
    values = anchor_input(combined[spec.columns], spec)
    rows = []
    for column in spec.columns:
        best = BEST_ANCHOR[column[1]]
        worst = MARGINALS if best == COPY else COPY
        means = (
            values[column].groupby([split_replicate_name(str(m))[0] for m in values.index]).mean()
        )
        for name in combined.index:
            rows.append(
                {
                    "model": split_replicate_name(str(name))[0],
                    "replicate": name,
                    "type": column[1],
                    "framework": column[0],
                    "metric": column[2],
                    "raw": combined.loc[name, column],
                    "anchor_0": means.get(worst, np.nan),
                    "anchor_1": means.get(best, np.nan),
                    "anchored": anchored.loc[name, column],
                    "dropped": None,
                    "noise_model": noise.get(column[2]),
                }
            )
    # Configured metrics left out, one row each, so a report rebuilt from
    # this file can say why.
    for metric, reason in spec.dropped.items():
        rows.append({"model": None, "metric": metric, "anchored": np.nan, "dropped": reason})
    return pd.DataFrame(rows)


def pareto_dims(present) -> list:
    """The dimensions of :data:`PARETO_DIMS` a run's front is taken over.

    ``present``: the dimensions the run has a score for. The front needs
    privacy and at least one of fidelity and utility (a run whose fidelity
    metric lost its scale keeps the utility-privacy front, and the other way
    round); otherwise there is no trade-off to show and the list is empty.
    """
    present = set(present)
    dims = [d for d in PARETO_DIMS if d in present]
    return dims if "privacy" in dims and len(dims) >= 2 else []


def _dominated(scores: np.ndarray) -> np.ndarray:
    """``scores``: ``(..., models, dims)``, higher is better. True where another
    model is at least as good on every dimension and better on one. A
    comparison with a missing score is False either way."""
    a = scores[..., :, None, :]  # the model judged
    b = scores[..., None, :, :]  # every other model
    with np.errstate(invalid="ignore"):
        beaten = (b >= a).all(axis=-1) & (b > a).any(axis=-1)
    return beaten.any(axis=-1)


def pareto_front(scores: pd.DataFrame) -> pd.Series:
    """True for the models no other model beats on every column of ``scores``.

    ``scores``: models x dimensions, higher is better (the run's
    :func:`pareto_dims`). A model is dominated when another is at least as
    good on every dimension and better on one. Models with a missing score
    are not on the front and dominate no one.
    """
    values = scores.to_numpy(float)
    complete = ~np.isnan(values).any(axis=1)
    front = np.zeros(len(values), dtype=bool)
    front[complete] = ~_dominated(values[complete])
    return pd.Series(front, index=scores.index)


# ---------------------------------------------------------------------------
# Holdout resampling (S3)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class HoldoutRows:
    """Per-row outputs of the metrics scored on the holdout, for resampling.

    ``holdout_keys``: patient of each holdout row, in test-split order
    (rows when there is no patient id). TSTR and fairness arrays follow that
    order. Distance-attack arrays are per attack unit: ``member_keys`` (train
    units) and ``nonmember_rows`` (positions of each holdout unit's first row).
    """

    holdout_keys: np.ndarray
    #: TSTR: class codes of the holdout rows and each replicate's first-seed probabilities.
    y_true: np.ndarray | None = None
    proba: dict = dataclasses.field(default_factory=dict)
    #: Position of each class in an ordinal target's order (``tstr.class_ranks``), else None.
    class_ranks: np.ndarray | None = None
    #: Fairness: the real-trained classifier's holdout classes, the group masks
    #: (``{(column, group): bool array}``) and each replicate's predicted classes.
    real_pred: np.ndarray | None = None
    masks: dict = dataclasses.field(default_factory=dict)
    syn_pred: dict = dataclasses.field(default_factory=dict)
    min_group_rows: int = 30
    #: Distance membership attack: ``{name: (member_keys, member_d, nonmember_rows, nonmember_d)}``.
    distances: dict = dataclasses.field(default_factory=dict)
    #: Number of target classes the fairness point estimate averages over
    #: (classes no classifier predicts count, with a gap error of 0).
    n_classes: int | None = None
    #: Anonymeter attack counts: ``{name: {metric: (n_attacks, n_success,
    #: n_control_attacks, n_control_success) arrays, one entry per attack}}``
    #: (several entries for inference: one per secret, the metric is their maximum).
    attacks: dict = dataclasses.field(default_factory=dict)
    #: Confidence level Anonymeter's point estimates were computed at (its
    #: Wilson rate estimate depends on it).
    attack_confidence: float = 0.95
    #: Holdout correlation difference: the encoded holdout and every
    #: replicate's association matrix (association.AssociationRows).
    association: "AssociationRows | None" = None
    #: Transfer gap: the real reference classifier's holdout probabilities,
    #: each replicate's 80% fit's holdout probabilities, and the rows that
    #: fit was scored on inside the dataset (``{name: (class codes,
    #: probabilities, resampling unit of each row)}``).
    reference_proba: np.ndarray | None = None
    part_proba: dict = dataclasses.field(default_factory=dict)
    own: dict = dataclasses.field(default_factory=dict)


#: Metrics :func:`bootstrap_draws` recomputes from :class:`HoldoutRows`.
RESAMPLED_METRICS = (
    "tstr_macro_auprc",
    "tstr_kappa",
    "distance_mia_auc",
    "demographic_parity_gap_error",
    HOLDOUT_CORRELATION_METRIC,
    *GAP_METRICS,
)


#: Metrics :func:`bootstrap_draws` redraws from Anonymeter's attack counts.
ATTACK_METRICS = (
    "anonymeter_singling_out_risk",
    "anonymeter_linkability_risk",
    "anonymeter_inference_risk",
    "anonymeter_inference_full_record_risk",
)

#: ``noise_model`` labels of ``primary_metrics.csv`` (:func:`noise_models`).
NOISE_HOLDOUT = "holdout resample"
NOISE_ATTACK = "attack sampling"
NOISE_SEEDS = "seed replicates only"
NOISE_NONE = "none"
NOISE_OFF = "bootstrap off"


def anonymeter_risk(
    n_attacks, n_success, n_control_attacks, n_control_success, confidence, clip: bool = True
):
    """Anonymeter's privacy risk from attack counts (arrays broadcast).

    The formulas of ``anonymeter.stats.confidence`` (``success_rate``,
    ``residual_success``, ``bind_value``), written for arrays so a bootstrap
    can evaluate thousands of redrawn counts at once: each success rate is
    the centre of the Wilson score interval at ``confidence``, the risk is
    the attack rate's excess over the control rate, relative to the room the
    control attack leaves, clipped to [0, 1] (``clip`` False returns the
    excess before clipping). Unit-tested against
    ``anonymeter.stats.confidence.EvaluationResults``.
    """
    z_squared = norm.ppf(0.5 * (1.0 + confidence)) ** 2
    attack = (np.asarray(n_success, float) + 0.5 * z_squared) / (n_attacks + z_squared)
    control = (np.asarray(n_control_success, float) + 0.5 * z_squared) / (
        n_control_attacks + z_squared
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        residual = (attack - control) / (1.0 - control)
    return np.clip(residual, 0.0, 1.0) if clip else residual


def anonymeter_risk_draws(counts: tuple, confidence: float, n_draws: int, rng) -> np.ndarray:
    """``n_draws`` redraws of one Anonymeter metric from its attack counts.

    ``counts``: ``(n_attacks, n_success, n_control_attacks, n_control_success)``
    arrays with one entry per attack behind the metric. Anonymeter models
    every attack as Bernoulli trials (its interval is the Wilson interval of
    two binomial rates), so each draw takes new success counts for the attack
    on the training targets and the attack on the control targets from
    binomials at the observed rates, independently as in Anonymeter's own
    error propagation, and recomputes the risk (:func:`anonymeter_risk`).
    Several attacks (one per secret of the inference attack) give the
    maximum of their risks, as the point estimate does.

    The draws are shifted so their mean is the point estimate, before the
    final clip to [0, 1] (the usual bootstrap bias correction). Unshifted,
    they sit above it: the point estimate is already a maximum over noisy
    secrets clipped at 0, and redrawing repeats both steps, so a dataset
    with no risk (the marginals baseline, the privacy anchor) got draws well
    above its point value and every interval moved with it.
    """
    n_attacks, n_success, n_control_attacks, n_control_success = (
        np.asarray(c, dtype=np.int64) for c in counts
    )
    success = rng.binomial(n_attacks, n_success / n_attacks, (n_draws, len(n_attacks)))
    control = rng.binomial(
        n_control_attacks, n_control_success / n_control_attacks, (n_draws, len(n_attacks))
    )
    excess = anonymeter_risk(
        n_attacks, success, n_control_attacks, control, confidence, clip=False
    ).max(axis=1)
    point = anonymeter_risk(
        n_attacks, n_success, n_control_attacks, n_control_success, confidence, clip=False
    ).max()
    return np.clip(excess - excess.mean() + point, 0.0, 1.0)


def noise_models(spec: PrimarySpec, rows: "HoldoutRows | None", names: list) -> dict:
    """``{metric: label}``: the noise each primary metric has in :func:`bootstrap_draws`.

    ``holdout resample``: recomputed on every resample of the holdout
    patients. ``attack sampling``: redrawn from the binomial distribution of
    Anonymeter's attack counts. ``seed replicates only``: the metric has no
    model of its own noise, so it varies only as the seed replicates are
    resampled. ``none``: as before but with one replicate of a baseline, so
    the metric is the same number in every draw and the baselines'
    separation rests on their order alone. Every metric also varies with the
    seed replicates when there are several. ``rows`` None (the bootstrap is
    off) gives ``bootstrap off`` throughout.
    """
    groups = _groups(names)
    replicated = all(len(groups.get(b, ())) >= 2 for b in (COPY, MARGINALS))
    out = {}
    for column in spec.columns:
        metric = column[2]
        if rows is None:
            label = NOISE_OFF
        elif metric in RESAMPLED_METRICS and _has_rows(rows, metric, names):
            label = NOISE_HOLDOUT
        elif metric in ATTACK_METRICS and any(metric in a for a in rows.attacks.values()):
            label = NOISE_ATTACK
        else:
            label = NOISE_SEEDS if replicated else NOISE_NONE
        out[metric] = label
    return out


def _has_rows(rows: "HoldoutRows", metric: str, names: list | None = None) -> bool:
    if metric in ("tstr_macro_auprc", "tstr_kappa"):
        return bool(rows.proba)
    if metric == "demographic_parity_gap_error":
        return bool(rows.syn_pred) and rows.real_pred is not None
    if metric in GAP_METRICS:
        return bool(rows.proba) and rows.reference_proba is not None
    if metric == HOLDOUT_CORRELATION_METRIC:
        return (
            rows.association is not None
            and bool(rows.association.synthetic)
            and not rows.association.frozen(names or [])
        )
    return bool(rows.distances)


def _curve(score: np.ndarray, label: np.ndarray, w: np.ndarray) -> tuple:
    """Weighted true and false positive sums at each distinct threshold, high to low."""
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    pos = w[:, order] * label[order]
    neg = w[:, order] * (1 - label[order])
    return np.cumsum(pos, axis=1)[:, ends], np.cumsum(neg, axis=1)[:, ends]


def weighted_average_precision(score, label, w) -> np.ndarray:
    """Average precision (scikit-learn's step definition) per row of weights ``w``."""
    tp, fp = _curve(score, label.astype(float), w)
    total = tp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = tp / total
    gain = np.diff(np.c_[np.zeros(len(tp)), recall], axis=1)
    return np.where(total[:, 0] > 0, np.sum(gain * precision, axis=1), np.nan)


def weighted_auc(score, label, w) -> np.ndarray:
    """ROC AUC per row of weights ``w`` (trapezoids, ties count half)."""
    tp, fp = _curve(score, label.astype(float), w)
    tpr = np.c_[np.zeros(len(tp)), tp] / tp[:, -1:]
    fpr = np.c_[np.zeros(len(fp)), fp] / fp[:, -1:]
    return np.sum(np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]) / 2, axis=1)


def weighted_macro_auprc(y: np.ndarray, proba: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Macro AUPRC over the classes present in each resample."""
    per_class = np.stack(
        [weighted_average_precision(proba[:, i], y == i, w) for i in range(proba.shape[1])], 1
    )
    with _quiet():
        return np.nanmean(per_class, axis=1)


def weighted_kappa(y: np.ndarray, pred: np.ndarray, n_classes: int, ordinal: bool, w) -> np.ndarray:
    """Cohen's kappa per row of ``w`` (quadratic weights when ``ordinal``)."""
    cell = np.zeros((len(y), n_classes * n_classes))
    cell[np.arange(len(y)), y * n_classes + pred] = 1.0
    confusion = (w @ cell).reshape(-1, n_classes, n_classes)
    total = confusion.sum(axis=(1, 2), keepdims=True)
    expected = confusion.sum(axis=2, keepdims=True) * confusion.sum(axis=1, keepdims=True) / total
    i, j = np.indices((n_classes, n_classes))
    cost = (i - j) ** 2 if ordinal else (i != j).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = 1 - (confusion * cost).sum(axis=(1, 2)) / (expected * cost).sum(axis=(1, 2))
    return np.nan_to_num(kappa, nan=0.0)


def _weighted_class_kappa(rows: HoldoutRows, y, pred, n_classes: int, w) -> np.ndarray:
    """:func:`weighted_kappa` of class codes, by declared position for an ordinal target."""
    ranks = rows.class_ranks
    if ranks is None:
        return weighted_kappa(y, pred, n_classes, False, w)
    return weighted_kappa(ranks[y], ranks[pred], int(ranks.max()) + 1, True, w)


def weighted_dp_gap_error(syn_pred, real_pred, masks: dict, n_classes: int, w, min_rows: int):
    """Mean |synthetic - real| demographic parity gap per row of ``w``
    (fairness_gaps.gap_errors on a resample; group and rest need ``min_rows``)."""
    errors, counts = np.zeros(len(w)), np.zeros(len(w))
    for mask in masks.values():
        mask = np.asarray(mask, dtype=float)
        n_in, n_out = w @ mask, w @ (1 - mask)
        ok = (n_in >= min_rows) & (n_out >= min_rows)
        for cls in range(n_classes):
            gaps = []
            for pred in (syn_pred, real_pred):
                hit = (pred == cls).astype(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    gaps.append(w @ (hit * mask) / n_in - w @ (hit * (1 - mask)) / n_out)
            errors += np.where(ok, np.abs(gaps[0] - gaps[1]), 0.0)
            counts += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, errors / counts, np.nan)


def _metric_draws(rows: HoldoutRows, metric: str, name: str, w_hold, w_member, member_codes):
    """One replicate's metric on each resample (``w_hold``: (b, holdout rows))."""
    if metric == "tstr_macro_auprc" and name in rows.proba:
        return weighted_macro_auprc(rows.y_true, rows.proba[name], w_hold)
    if metric == "tstr_kappa" and name in rows.proba:
        proba = rows.proba[name]
        pred = proba.argmax(axis=1)
        return _weighted_class_kappa(rows, rows.y_true, pred, proba.shape[1], w_hold)
    if (
        metric == "demographic_parity_gap_error"
        and name in rows.syn_pred
        and rows.real_pred is not None
    ):
        # The point estimate averages over every target class, predicted or
        # not (fairness_gaps.group_gaps); the highest predicted class is only
        # the fallback for rows built without the class count.
        n_classes = rows.n_classes or (
            int(max(rows.real_pred.max(), rows.syn_pred[name].max())) + 1
        )
        return weighted_dp_gap_error(
            rows.syn_pred[name], rows.real_pred, rows.masks, n_classes, w_hold, rows.min_group_rows
        )
    if metric == "distance_mia_auc" and name in rows.distances:
        keys, member_d, nonmember_rows, nonmember_d = rows.distances[name]
        w = np.c_[w_member[:, member_codes[name]], w_hold[:, nonmember_rows]]
        label = np.r_[np.ones(len(member_d)), np.zeros(len(nonmember_d))]
        return weighted_auc(-np.r_[member_d, nonmember_d], label, w)
    return None


def _holdout_score(rows: HoldoutRows, score: str, y, proba, w) -> np.ndarray:
    """Macro AUPRC or Cohen's kappa of one set of scored rows on each resample."""
    if score == "macro_auprc":
        return weighted_macro_auprc(y, proba, w)
    return _weighted_class_kappa(rows, y, proba.argmax(axis=1), proba.shape[1], w)


def _own_row_weights(rows: HoldoutRows, name: str, seed: int, start: int, b: int) -> np.ndarray:
    """``b`` resamples of the rows a dataset's TSTS was scored on, as row
    weights: its resampling units (patients for the train copy, rows
    otherwise) drawn with replacement. Every dataset has a random stream of
    its own (its rows are its own), keyed by its name, the seed and the
    position of the first draw."""
    codes, units = pd.factorize(pd.Series(rows.own[name][2]))
    tag = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
    rng = np.random.default_rng([_OWN_ROWS_STREAM, seed, tag, start])
    counts = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), b)
    return counts[:, codes].astype(float)


def _gap_signed_draws(rows: HoldoutRows, name: str, score: str, w_hold, w_own) -> np.ndarray:
    """The transfer gap's two signed differences of one replicate on each
    resample, shape (2, draws): real reference minus TSTR (both on the
    resampled holdout, so paired), and TSTS (on the dataset's resampled own
    rows, ``w_own``) minus its fit's score on the resampled holdout. A
    replicate without a TSTS fit has NaN in the second row."""
    reference = _holdout_score(rows, score, rows.y_true, rows.reference_proba, w_hold)
    out = np.full((2, len(w_hold)), np.nan)
    out[0] = reference - _holdout_score(rows, score, rows.y_true, rows.proba[name], w_hold)
    if w_own is not None and name in rows.part_proba:
        labels, proba, _ = rows.own[name]
        out[1] = _holdout_score(rows, score, labels, proba, w_own) - _holdout_score(
            rows, score, rows.y_true, rows.part_proba[name], w_hold
        )
    return out


def _gap_draws(term: str, signed: np.ndarray, point: np.ndarray) -> np.ndarray | None:
    """Draws of one transfer-gap term from its signed differences (2, draws)
    and their point values (2,), each term centred on its point value. None
    when a difference the term needs is missing."""
    needed = {"tstr_gap": [0], "tsts_gap": [1], "transfer_gap": [0, 1]}[term]
    if not np.isfinite(signed[needed]).all() or not np.isfinite(point[needed]).all():
        return None
    draws = np.zeros(signed.shape[1])
    for j in needed:
        draws += centred_gap_draws(abs(point[j]), signed[j])
    return draws


def _correlation_terms(
    association: AssociationRows, weights: np.ndarray, names: list, start: int, n_draws: int
) -> np.ndarray:
    """The noise terms of the holdout correlation difference on each resample
    of one chunk (``weights``: (b, holdout rows) whole-number row counts):
    column 0 the quadratic term, then the linear term of every replicate in
    ``names`` (NaN without a matrix). See ``association.second_order_draws``.

    One association matrix of the resampled holdout serves every replicate.
    The terms of a resample are kept on ``association`` under the resample's
    row counts, so the second bootstrap of an evaluation (after a metric
    without a stable scale was dropped) does not recompute them.
    """
    out = np.empty((len(weights), 1 + len(names)))
    column = {name: i + 1 for i, name in enumerate(association.synthetic)}
    take = np.array([0] + [column.get(name, -1) for name in names], dtype=int)
    for j, row in enumerate(weights):
        # Keyed on the resample alone: the table is sorted again between the
        # two bootstraps, so the order of the replicates differs.
        key = hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=16).digest()
        stored = association.cache.get(key)
        if stored is None:
            stored = association.terms(row)
            association.cache[key] = stored
        out[j] = np.where(take >= 0, stored[take], np.nan)
        done = start + j + 1
        if done % 100 == 0 or done == n_draws:
            logger.info("[ranking] holdout correlation difference: draw %d of %d", done, n_draws)
    return out


def bootstrap_draws(
    raw: pd.DataFrame,
    spec: PrimarySpec,
    weights: dict,
    rows: HoldoutRows | None,
    n_draws: int,
    seed: int,
) -> dict:
    """Bootstrap distribution of every model's scores: ``{dim: DataFrame (draws x models)}``,
    plus ``"span"``: the baselines' gap per draw and primary column (see
    :func:`unseparated_metrics`).

    Each draw resamples the holdout patients once for all models (and the
    distance attack's member units), recomputes :data:`RESAMPLED_METRICS`
    from ``rows`` for every replicate (the holdout correlation difference
    from the resampled holdout's association matrix, centred on its point
    value from its noise terms, see :func:`association.second_order_draws`), redraws :data:`ATTACK_METRICS` from
    their attack counts (:func:`anonymeter_risk_draws`, from a generator of
    their own so the holdout resamples do not depend on which attacks ran),
    resamples each model's replicates with replacement, re-anchors and
    rescores (:func:`_scores`).
    """
    names = list(raw.index)
    groups = _groups(names)
    base = anchor_input(raw, spec).to_numpy()
    rng = np.random.default_rng(seed)
    attack_rng = np.random.default_rng([_ATTACK_STREAM, seed])
    # Anonymeter redraws, made for all draws at once (they are centred on the
    # point estimate over the whole set): {(replicate position, column position): draws}.
    attack_draws = {}
    for k, column in enumerate(spec.columns):
        if rows is None or column[2] not in ATTACK_METRICS:
            continue
        for i, name in enumerate(names):
            counts = rows.attacks.get(name, {}).get(column[2])
            # A replicate whose attack failed keeps its missing value.
            if counts is not None and not np.isnan(base[i, k]):
                attack_draws[i, k] = anonymeter_risk_draws(
                    counts, rows.attack_confidence, n_draws, attack_rng
                )
    resampled = [
        k for k, c in enumerate(spec.columns) if rows is not None and c[2] in RESAMPLED_METRICS
    ]
    member_codes, n_members = {}, 0
    if rows is not None and rows.distances:
        universe = pd.Index(np.unique(np.concatenate([v[0] for v in rows.distances.values()])))
        member_codes = {n: universe.get_indexer(v[0]) for n, v in rows.distances.items()}
        n_members = len(universe)
    hold_codes, patients = (
        pd.factorize(pd.Series(rows.holdout_keys)) if rows is not None else (None, [])
    )
    # The holdout correlation difference is redrawn from one association
    # matrix of the resampled holdout per draw; its terms are centred over all
    # draws (association.second_order_draws), so the scores are computed in a
    # second pass over the chunks.
    correlation = [
        k
        for k in resampled
        if spec.columns[k][2] == HOLDOUT_CORRELATION_METRIC
        and rows is not None
        and _has_rows(rows, HOLDOUT_CORRELATION_METRIC, names)
    ]
    if rows is not None and rows.association is not None and rows.association.frozen(names):
        logger.warning(
            "[ranking] %s has no holdout resampling in this run: no matrix for %s "
            "(missing or infinite values)",
            HOLDOUT_CORRELATION_METRIC,
            ", ".join(rows.association.frozen(names)),
        )
    correlation_draws = np.full((n_draws if correlation else 0, 1 + len(names)), np.nan)
    # The transfer gap's terms are centred over all draws too. Their signed
    # differences are kept per score and replicate: {(score, replicate
    # position): (2, draws)}, with the point values from the same per-row
    # outputs at unit weights.
    gap_columns: dict = {}
    for k in resampled:
        parts = split_metric(spec.columns[k][2])
        if parts is not None and rows is not None and _has_rows(rows, spec.columns[k][2]):
            gap_columns[k] = parts
    gap_scores = sorted({score for _, score in gap_columns.values()})
    gap_signed, gap_point = {}, {}
    if gap_columns and rows is not None:
        unit_hold = np.ones((1, len(rows.holdout_keys)))
        for score in gap_scores:
            for i, name in enumerate(names):
                if name not in rows.proba:
                    continue
                unit_own = np.ones((1, len(rows.own[name][0]))) if name in rows.own else None
                gap_point[score, i] = _gap_signed_draws(rows, name, score, unit_hold, unit_own)[
                    :, 0
                ]
                gap_signed[score, i] = np.full((2, n_draws), np.nan)
    chunks: list = []
    for start in range(0, n_draws, _CHUNK):
        b = min(_CHUNK, n_draws - start)
        values = np.repeat(base[None], b, axis=0)
        if resampled and rows is not None:
            counts = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), b)
            w_hold = counts[:, hold_codes].astype(float)
            w_member = (
                rng.multinomial(n_members, np.full(n_members, 1 / n_members), b).astype(float)
                if n_members
                else None
            )
            for k in resampled:
                column = spec.columns[k]
                for i, name in enumerate(names):
                    value = _metric_draws(rows, column[2], name, w_hold, w_member, member_codes)
                    if value is not None:
                        lower, upper = _REFERENCE_CLIP.get(column[2], (None, None))
                        value = np.abs(value) if column in spec.absolute else value
                        values[:, i, k] = np.clip(
                            value,
                            -np.inf if lower is None else lower,
                            np.inf if upper is None else upper,
                        )
            if correlation:
                correlation_draws[start : start + b] = _correlation_terms(
                    rows.association, counts[:, hold_codes], names, start, n_draws
                )
            for (score, i), signed in gap_signed.items():
                w_own = (
                    _own_row_weights(rows, names[i], seed, start, b)
                    if names[i] in rows.own
                    else None
                )
                signed[:, start : start + b] = _gap_signed_draws(
                    rows, names[i], score, w_hold, w_own
                )
        for (i, k), value in attack_draws.items():
            lower, upper = _REFERENCE_CLIP.get(spec.columns[k][2], (None, None))
            values[:, i, k] = np.clip(
                value[start : start + b],
                -np.inf if lower is None else lower,
                np.inf if upper is None else upper,
            )
        picks = {m: p[rng.integers(0, len(p), (b, len(p)))] for m, p in groups.items()}
        chunks.append((start, values, picks))
    draws: dict = {}
    spans: list = []
    for k in correlation:
        # A replicate without a matrix, or with a missing point value, keeps
        # its value from the table in every draw.
        centred = second_order_draws(correlation_draws[:, 0], correlation_draws[:, 1:], base[:, k])
        usable = ~np.isnan(centred).any(axis=0) & ~np.isnan(base[:, k])
        for start, values, _ in chunks:
            values[:, usable, k] = centred[start : start + len(values)][:, usable]
    for k, (term, score) in gap_columns.items():
        for i in range(len(names)):
            # A replicate without the fits, or with a missing point value,
            # keeps its value from the table in every draw.
            if (score, i) not in gap_signed or np.isnan(base[i, k]):
                continue
            term_draws = _gap_draws(term, gap_signed[score, i], gap_point[score, i])
            if term_draws is None:
                continue
            for start, values, _ in chunks:
                values[:, i, k] = term_draws[start : start + len(values)]
    for _, values, picks in chunks:
        out = _scores(values, spec, picks, weights)
        for dim in ("overall", *TYPES):
            if dim in out:
                draws.setdefault(dim, []).append(out[dim])
        spans.append(out["span"])
    result = {
        dim: pd.DataFrame(np.concatenate(parts), columns=list(groups))
        for dim, parts in draws.items()
    }
    result["span"] = pd.DataFrame(
        np.concatenate(spans), columns=pd.MultiIndex.from_tuples(spec.columns)
    )
    return result


def unseparated_metrics(span_draws: pd.DataFrame, confidence: float = SPAN_CONFIDENCE) -> dict:
    """Primary metrics whose baselines are not told apart beyond noise.

    A metric is anchored only when the one-sided ``confidence`` lower bound
    of the baselines' gap in its better direction (``span`` of
    :func:`bootstrap_draws`) is above 0. When the gap is within noise,
    dividing by it turns noise into arbitrarily large scores of either sign,
    so the metric has no usable scale in this run. Returns ``{column: reason}``.
    """
    lower = span_draws.quantile(1 - confidence)
    share = (span_draws > 0).mean()
    return {
        column: (
            f"its baselines are not separated beyond noise (gap above 0 in {share[column]:.0%} "
            f"of bootstrap draws, needs {confidence:.0%}), so it has no stable scale"
        )
        for column in span_draws.columns
        if not lower[column] > 0
    }


def holdout_rows(
    holdout_keys: np.ndarray,
    tstr_result: dict | None,
    fairness_result: dict | None,
    privacy_result: dict | None,
    target_order: list | None,
    correlation_result: dict | None = None,
) -> HoldoutRows:
    """Collect the per-row outputs the evaluators kept (see :class:`HoldoutRows`)."""
    rows = HoldoutRows(
        holdout_keys=np.asarray(holdout_keys),
        class_ranks=class_ranks((tstr_result or {}).get("classes") or [], target_order),
    )
    for name, scores in ((tstr_result or {}).get("scores") or {}).items():
        if getattr(scores, "holdout_proba", None) is not None:
            rows.y_true = scores.holdout_labels
            rows.proba[name] = scores.holdout_proba
    rows.reference_proba = getattr((tstr_result or {}).get("reference"), "holdout_proba", None)
    own_keys = (tstr_result or {}).get("own_keys") or {}
    part = (tstr_result or {}).get("part_tstr") or {}
    for name, scores in ((tstr_result or {}).get("tsts") or {}).items():
        fit_proba = getattr(part.get(name), "holdout_proba", None)
        if (
            name in own_keys
            and getattr(scores, "holdout_proba", None) is not None
            and fit_proba is not None
        ):
            rows.own[name] = (scores.holdout_labels, scores.holdout_proba, own_keys[name])
            rows.part_proba[name] = fit_proba
    for name, result in (fairness_result or {}).items():
        if getattr(result, "holdout_pred", None) is not None:
            rows.syn_pred[name] = result.holdout_pred
            rows.real_pred = result.real_pred
            rows.masks = result.masks
            rows.n_classes = getattr(result, "n_classes", None)
    rows.distances = dict((privacy_result or {}).get("distance_rows") or {})
    rows.attacks, confidence = attack_counts((privacy_result or {}).get("attacks"))
    if confidence is not None:
        rows.attack_confidence = confidence
    rows.association = (correlation_result or {}).get("rows")
    return rows


_COUNT_COLUMNS = ["n_attacks", "n_success", "n_control_attacks", "n_control_success"]


def attack_counts(attacks: pd.DataFrame | None) -> tuple[dict, float | None]:
    """Anonymeter's attack counts per replicate and metric, from the attack table
    (``privacy_attacks.csv``): ``({name: {metric: 4 count arrays}}, confidence level)``.

    Empty when the table lacks the counts (written before they were recorded)
    or an attack has no trials.
    """
    if attacks is None or attacks.empty or not set(_COUNT_COLUMNS) <= set(attacks.columns):
        return {}, None
    out: dict = {}
    for key, group in attacks.groupby(["model", "attack"], sort=False):
        name, attack = tuple(key)
        counts = group[_COUNT_COLUMNS].to_numpy(float)
        if np.isnan(counts).any() or (counts[:, [0, 2]] <= 0).any():
            continue
        out.setdefault(name, {})[f"anonymeter_{attack}_risk"] = tuple(counts.T.astype(np.int64))
    if "confidence_level" not in attacks:
        return out, None
    level = attacks["confidence_level"].dropna()
    return out, (float(level.iloc[0]) if len(level) else None)


def summarize_draws(
    draws: dict, point: pd.DataFrame, eligible: list, confidence: float
) -> pd.DataFrame:
    """Percentile intervals, paired differences against the best eligible model and ties.

    ``point``: models x dims point scores. The best model is the eligible one
    with the highest point overall score; ``diff_vs_best`` is its score minus
    each model's, with a percentile interval from the same draws (paired:
    every draw resamples the same holdout patients for all models).
    ``tied_with_best`` is True when the one-sided ``confidence`` bound of
    that difference reaches 0. ``pareto_share``: share of draws in which the
    model is on the front (:func:`pareto_dims` of the draws' dimensions,
    so fidelity, utility and privacy when the run has all three) among
    eligible models.
    """
    tail = (1 - confidence) / 2
    table = pd.DataFrame(index=point.index)
    for dim, frame in draws.items():
        if dim not in point.columns:
            continue
        frame = frame.reindex(columns=point.index)
        table[f"{dim}_ci_low"] = frame.quantile(tail).to_numpy()
        table[f"{dim}_ci_high"] = frame.quantile(1 - tail).to_numpy()
    if "overall" in draws and eligible:
        overall = draws["overall"].reindex(columns=point.index)
        best = point.loc[eligible, "overall"].idxmax()
        diff = overall[best].to_numpy()[:, None] - overall.to_numpy()
        table["diff_vs_best"] = point.loc[best, "overall"] - point["overall"]
        table["diff_ci_low"] = np.nanquantile(diff, tail, axis=0)
        table["diff_ci_high"] = np.nanquantile(diff, 1 - tail, axis=0)
        lower = np.nanquantile(diff, 1 - confidence, axis=0)
        tied = pd.Series(lower <= 0, index=point.index, dtype=object)
        tied[[m for m in point.index if m not in eligible]] = np.nan
        tied[best] = True
        table["tied_with_best"] = tied
    front_dims = pareto_dims(d for d in draws if d in point.columns)
    if front_dims and eligible:
        # (draws, eligible models, dimensions)
        stacked = np.stack([draws[d][eligible].to_numpy(float) for d in front_dims], axis=-1)
        # As on the point front, a model with a missing score in a draw is not
        # on that draw's front and dominates no one there (-inf beats nothing).
        # A draw in which a dimension has no scale (its baselines swapped) has
        # no front at all; it is left out of the share, not counted as a draw
        # with every model on the front.
        complete = ~np.isnan(stacked).any(axis=-1)
        stacked = np.where(complete[..., None], stacked, -np.inf)
        on_front = np.concatenate(
            [~_dominated(stacked[i : i + _CHUNK]) for i in range(0, len(stacked), _CHUNK)]
        )
        on_front &= complete
        usable = complete.any(axis=1)
        share = on_front[usable].mean(axis=0) if usable.any() else np.full(len(eligible), np.nan)
        table["pareto_share"] = pd.Series(share, index=eligible)
    return table


def mia_rows(member: pd.Series, nonmember: pd.Series, holdout_unit_ids: pd.Series) -> tuple:
    """Per-unit distances of the distance attack, keyed for :class:`HoldoutRows`.

    ``holdout_unit_ids``: unit id of each holdout row, in test-split order.
    """
    first_row = (
        pd.Series(np.arange(len(holdout_unit_ids))).groupby(holdout_unit_ids.to_numpy()).first()
    )
    return (
        member.index.to_numpy(),
        member.to_numpy(float),
        first_row.reindex(nonmember.index).to_numpy(int),
        nonmember.to_numpy(float),
    )
