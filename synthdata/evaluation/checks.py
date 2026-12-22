"""Sanity checks on every evaluation run: does the output look like it should?

The integration tests prove the pipeline on a fixture. These checks run on the
real data of every run and catch what a fixture cannot: a generator that
copies patients, invents categories or drifts out of range on this dataset,
and metric wiring that no longer separates the two fixed baselines (see
:mod:`synthdata.evaluation.baselines`). A baseline in the wrong place means a
metric is broken, not that a generator is good or bad.

The HPO sanity screens (``generation.hpo.constraints``) not already covered
above are measured again on every final dataset, as ``screen_<name>`` rows,
with train as the reference and the holdout as the fresh real rows they are
calibrated on. They are reported whether or not the search enforced them.

Each check is a row of ``checks.csv`` with ``status`` "pass" or "warn". The
report lists the warnings under "Read with care", and ``synthdata-evaluate
--strict-checks`` exits with an error when there is any.
"""

import numpy as np
import pandas as pd

from synthdata.evaluation.baselines import is_baseline
from synthdata.evaluation.fairness_gaps import MIN_GROUP_ROWS
from synthdata.evaluation.privacy_attacks import SUBGROUP_MIN_PATIENTS
from synthdata.evaluation.sizes import unranked_models
from synthdata.utils import SEE_THE_LOG, get_logger, shareable_error, split_replicate_name

logger = get_logger(__name__)

#: Same tolerances as the HPO screens (``generation.hpo.constraints``), so a
#: model chosen by the search passes them unless sampling the final data drifted.
COPY_MARGIN = 0.02
MAX_UNSEEN_CATEGORY_SHARE = 0.01
MAX_OUT_OF_RANGE_SHARE = 0.01
MAX_CLASS_SHARE_GAP = 0.02

#: In the ``detail`` of a class-share row held to the shares a DP model learns from.
LEARNED_SHARES_DETAIL = "train rows the model learns from"

COLUMNS = ["check", "model", "status", "value", "limit", "detail"]


def _row(check, model, ok, value, limit, detail) -> dict:
    return {
        "check": check,
        "model": model,
        "status": "pass" if ok else "warn",
        "value": value,
        "limit": limit,
        "detail": detail,
    }


def without_error_text(checks: pd.DataFrame | None) -> pd.DataFrame | None:
    """A stored ``checks.csv`` as the report and the model cards may quote it.

    Before 0.55.2 a check that raised stored the error's message, which can
    quote a real value; ``synthdata-plot`` still reads those files.
    """
    if checks is None or not {"check", "detail"} <= set(checks.columns):
        return checks
    raised = checks["check"].isin(["screens_ran", "data_checks_ran"])
    old = raised & ~checks["detail"].astype(str).str.endswith(SEE_THE_LOG)
    note = "the error's message is left out because it can quote a real value"
    return checks.assign(detail=checks["detail"].mask(old, note))


def _row_hashes(frame: pd.DataFrame, columns: list) -> pd.Series:
    return pd.util.hash_pandas_object(frame[columns].reset_index(drop=True), index=False)


def _dataset_checks(
    name,
    synthetic,
    train,
    holdout,
    dataset,
    match_class_prior,
    learned=None,
    learned_failure=None,
) -> list:
    from synthdata.generation.dp_backend import is_dp_model

    rows = []
    columns = list(train.columns)
    missing = [c for c in columns if c not in synthetic.columns]
    extra = [c for c in synthetic.columns if c not in columns]
    rows.append(
        _row(
            "columns_match",
            name,
            not missing and not extra,
            len(missing) + len(extra),
            0,
            f"missing {missing}, unexpected {extra}" if missing or extra else "",
        )
    )
    if missing:
        return rows

    # Exact copies of training rows, against the rate at which real holdout
    # rows already repeat a training row (duplicates are legitimate on
    # low-cardinality data).
    train_hashes = set(_row_hashes(train, columns))
    copy_share = float(_row_hashes(synthetic, columns).isin(train_hashes).mean())
    holdout_share = float(_row_hashes(holdout, columns).isin(train_hashes).mean())
    limit = holdout_share + COPY_MARGIN
    rows.append(
        _row(
            "exact_copies_of_train_rows",
            name,
            copy_share <= limit,
            copy_share,
            limit,
            f"holdout rows that repeat a train row: {holdout_share:.3f}",
        )
    )

    categorical = [c for c in dataset.all_categorical_columns if c in columns]
    if dataset.target_is_categorical and dataset.target_column not in categorical:
        categorical.append(dataset.target_column)
    unseen = cells = 0
    for column in categorical:
        values = synthetic[column].dropna()
        unseen += int((~values.isin(set(train[column].dropna()))).sum())
        cells += len(values)
    share = unseen / cells if cells else 0.0
    rows.append(
        _row(
            "unseen_categories",
            name,
            share <= MAX_UNSEEN_CATEGORY_SHARE,
            share,
            MAX_UNSEEN_CATEGORY_SHARE,
            "share of categorical cells with a value absent from train",
        )
    )

    continuous = [
        c for c in columns if c not in categorical and pd.api.types.is_numeric_dtype(train[c])
    ]
    outside = cells = 0
    for column in continuous:
        values = pd.to_numeric(synthetic[column], errors="coerce").dropna()
        low, high = train[column].min(), train[column].max()
        outside += int(((values < low) | (values > high)).sum())
        cells += len(values)
    share = outside / cells if cells else 0.0
    rows.append(
        _row(
            "out_of_train_range",
            name,
            share <= MAX_OUT_OF_RANGE_SHARE,
            share,
            MAX_OUT_OF_RANGE_SHARE,
            "share of continuous cells outside the train min/max",
        )
    )

    if match_class_prior and dataset.target_is_categorical:
        if learned_failure is not None and is_dp_model(split_replicate_name(name)[0]):
            # Not compared with the train split instead: that would warn about
            # a model that learned its rows well (docs/verification.md, "mst, aim").
            rows.append(
                _row(
                    "class_shares_match_train",
                    name,
                    False,
                    np.nan,
                    MAX_CLASS_SHARE_GAP,
                    "check could not run: the class shares of the rows the model learns from "
                    f"could not be worked out ({learned_failure}; see the log)",
                )
            )
            return rows
        target = dataset.target_column
        expected = train[target].value_counts(normalize=True)
        detail = "largest gap between a class's train and synthetic share"
        if (
            learned is not None
            and learned.class_shares is not None
            and split_replicate_name(name)[0] in learned.models
        ):
            # A DP model learns from at most k rows per patient, so its classes
            # should come out in those rows' shares, not in the train split's.
            expected = learned.class_shares
            detail = (
                "largest gap between a class's synthetic share and its expected share among the "
                f"{LEARNED_SHARES_DETAIL} (at most {learned.max_rows_per_patient} per patient, "
                "generation.dp), which differs from its share of the train split"
            )
        shares = pd.concat(
            [
                expected,
                synthetic[target].value_counts(normalize=True),
            ],
            axis=1,
        ).fillna(0.0)
        gap = float((shares.iloc[:, 0] - shares.iloc[:, 1]).abs().max())
        rows.append(
            _row(
                "class_shares_match_train",
                name,
                gap <= MAX_CLASS_SHARE_GAP,
                gap,
                MAX_CLASS_SHARE_GAP,
                detail,
            )
        )
    return rows


#: HPO screens reported as ``screen_<name>`` rows; the copy, range and class
#: share screens already have checks of their own above.
SCREEN_CHECKS = (
    "missing_classes",
    "category_coverage",
    "protected_coverage",
    "protected_share_gap",
    "dcr_closer_to_train",
)


def _screen_rows(name, synthetic, screen_fn) -> list:
    violations, details, _ = screen_fn(synthetic)
    rows = []
    for screen in SCREEN_CHECKS:
        detail = details.get(screen)
        if detail is None:
            continue
        rows.append(
            _row(
                f"screen_{screen}",
                name,
                violations[screen] <= 0,
                detail["value"],
                detail["limit"],
                f"HPO screen, {detail['bound']} limit; train vs holdout",
            )
        )
    return rows


def _mean_by_model(series: pd.Series) -> pd.Series:
    return series.groupby([split_replicate_name(m)[0] for m in series.index]).mean()


def _baseline_checks(combined: pd.DataFrame, baselines: list | None = None) -> list:
    """The three checks that the baselines land where they must.

    ``baselines``: the configured baseline kinds (``evaluation.baselines``).
    A check whose baseline or score is not there cannot run; when the
    baseline was configured it is reported as a ``warn`` row instead of left
    out, because a baseline that failed every evaluator is the case that
    most needs a reader's attention. With ``baselines`` None (callers that
    do not know the config) a check that cannot run is left out, as before.
    """
    rows = []
    # The anchored primary scores put the baselines at 0 and 1 by
    # construction, so the min-max composite (kept as "legacy") is what can
    # show a metric battery that fails to separate them.
    level = "legacy" if "legacy" in combined.columns.get_level_values(0) else "__all__"
    columns = {c[1:]: c for c in combined.columns if c[0] == level}
    scores = {
        dim: _mean_by_model(combined[columns[(dim, "rank")]].astype(float))
        for dim in ("fidelity", "utility", "privacy")
        if (dim, "rank") in columns
    }
    copy_, marginals = "baseline_train_copy", "baseline_marginals"
    configured = {f"baseline_{kind}" for kind in baselines or []}

    def completed(dim: str) -> set:
        """Models with at least one value among the metrics of type ``dim``.

        A model that failed every evaluator of a type still has a row: its
        missing metrics score worst, so its composite score is 0, which would
        pass "the copy has the lowest privacy" for a copy no privacy metric
        ever saw.
        """
        metric_columns = [
            c
            for c in combined.columns
            if c[1] == dim and c[2] != "rank" and c[0] not in ("legacy", "__all__")
        ]
        if not metric_columns:
            # A table of scores only: nothing says which metrics completed.
            return {split_replicate_name(m)[0] for m in combined.index}
        has_value = combined[metric_columns].notna().any(axis=1)
        by_model = has_value.groupby([split_replicate_name(m)[0] for m in has_value.index]).any()
        return set(by_model.index[by_model])

    def runnable(check: str, needs: set, score: pd.Series | None, dim: str) -> bool:
        """Whether ``check`` can run; if not and its baselines are configured, say so."""
        # No score of this type at all: no evaluator of the type was selected,
        # so the check does not apply (as for TSTR below).
        if score is None:
            return False
        reason = None
        absent = sorted(needs - (set(score.index) & completed(dim)))
        if absent:
            reason = f"{', '.join(absent)} has no {dim} metric in the evaluation table"
        if reason is None:
            return True
        # Only a configured baseline is expected: without it the check does not apply.
        if needs <= configured:
            rows.append(_row(check, copy_, False, np.nan, np.nan, f"check could not run: {reason}"))
        return False

    privacy = scores.get("privacy")
    if runnable("train_copy_has_the_lowest_privacy", {copy_}, privacy, "privacy") and (
        privacy is not None and len(privacy) > 1
    ):
        others = privacy.drop(copy_)
        ok = bool(privacy[copy_] <= others.min() + 1e-9)
        rows.append(
            _row(
                "train_copy_has_the_lowest_privacy",
                copy_,
                ok,
                float(privacy[copy_]),
                float(others.min()),
                "" if ok else "privacy metrics do not penalise copying real rows",
            )
        )
    for dim in ("fidelity", "utility"):
        score = scores.get(dim)
        check = f"train_copy_beats_marginals_on_{dim}"
        if runnable(check, {copy_, marginals}, score, dim) and score is not None:
            ok = bool(score[copy_] > score[marginals])
            rows.append(
                _row(
                    check,
                    copy_,
                    ok,
                    float(score[copy_]),
                    float(score[marginals]),
                    "" if ok else f"{dim} metrics do not reward the real joint structure",
                )
            )
    tstr = [c for c in combined.columns if c[2] == "tstr_macro_auprc"]
    # Without the column TSTR was not selected (or the target is not
    # categorical): the check does not apply, so nothing is reported.
    if tstr:
        f1 = _mean_by_model(combined[tstr[0]].astype(float))
        present = set(f1.index[f1.notna()])
        if {copy_, marginals} <= present:
            ok = bool(f1[copy_] > f1[marginals])
            rows.append(
                _row(
                    "train_copy_beats_marginals_on_tstr",
                    copy_,
                    ok,
                    float(f1[copy_]),
                    float(f1[marginals]),
                    ""
                    if ok
                    else "a classifier trained on real rows is no better than on shuffled "
                    "columns: the target may carry no signal, or TSTR is miswired",
                )
            )
        elif {copy_, marginals} <= configured:
            absent = ", ".join(sorted({copy_, marginals} - present))
            rows.append(
                _row(
                    "train_copy_beats_marginals_on_tstr",
                    copy_,
                    False,
                    np.nan,
                    np.nan,
                    f"check could not run: {absent} has no TSTR score",
                )
            )
    return rows


def _size_checks(sizes: pd.DataFrame | None) -> list:
    """One ``rows_match_reference`` row per dataset, and one per baseline that is off size.

    ``sizes`` is the table of :func:`synthdata.evaluation.sizes.equalize`.
    Many metrics move with the number of synthetic rows alone
    (docs/verification.md, "Synthetic sample size"), so a dataset supplied
    with another number of rows than the reference warns: either its scores
    describe a subsample of it, or they are not comparable with the others'.
    A train copy can only be smaller than the reference when
    ``generation.n_samples`` is above the train size, or when imputation is
    off (baselines are built from the complete train rows, generation counts
    every train row); it then anchors the
    scores with fewer rows than the generators have.
    """
    if sizes is None or sizes.empty:
        return []
    rows = []
    left_out = set(unranked_models(sizes))
    off_size_baselines: dict[str, tuple] = {}
    for entry in sizes.to_dict("records"):
        ok = int(entry["rows_supplied"]) == int(entry["reference_rows"])
        if is_baseline(entry["model"]):
            if not ok:
                off_size_baselines.setdefault(
                    split_replicate_name(entry["model"])[0],
                    (int(entry["rows_supplied"]), int(entry["reference_rows"])),
                )
            continue
        detail = ""
        if not ok:
            detail = f"{entry['note']}; scored on {int(entry['rows_scored'])} rows"
            if int(entry["rows_scored"]) != int(entry["rows_supplied"]):
                detail += (
                    ": every score, privacy included, describes that subsample, not the full file"
                )
            else:
                detail += (
                    ": metrics that move with the number of rows are not comparable with "
                    "the other datasets'"
                )
        elif split_replicate_name(entry["model"])[0] in left_out:
            detail = (
                "left out of the ranking with its model: another replicate was not scored on "
                "the reference number of rows"
            )
        rows.append(
            _row(
                "rows_match_reference",
                entry["model"],
                ok,
                int(entry["rows_supplied"]),
                int(entry["reference_rows"]),
                detail,
            )
        )
    for name, (supplied, reference) in off_size_baselines.items():
        rows.append(
            _row(
                "rows_match_reference",
                name,
                False,
                supplied,
                reference,
                "the baseline has fewer rows than the generators draw (generation.n_samples "
                "is above the train size, or imputation is off and the baselines are built "
                "from the complete train rows only): metrics that move with the number of "
                "rows are anchored on a smaller dataset",
            )
        )
    return rows


def _real_reference_size_check(sizes: pd.DataFrame | None, train: pd.DataFrame | None) -> list:
    """One ``library_real_reference_rows`` warning when the datasets have fewer
    rows than the real training split.

    The pipeline's own real-trained references are fitted on as many real
    rows as the synthetic datasets have (the train-copy baseline for TSTR,
    ``sizes.size_matched_real_rows`` for the fairness gaps and the HPO
    ceiling, the ranking-agreement reference). SynthEval's and synthcity's
    metrics that train a model on real rows are handed the whole training
    split, which their privacy and fidelity metrics need, so with
    ``generation.n_samples`` below the train size their real-trained model
    has more rows than the synthetic-trained one. No row otherwise.
    """
    if sizes is None or sizes.empty or train is None:
        return []
    reference = int(sizes["reference_rows"].iloc[0])
    if reference >= len(train):
        return []
    return [
        _row(
            "library_real_reference_rows",
            # Named, not empty: an empty model reads back from checks.csv as a
            # missing value, and a report written again from the file differed.
            "every dataset",
            False,
            len(train),
            reference,
            "generation.n_samples is below the train size: SynthEval's and synthcity's utility "
            "metrics that train a model on real rows (classification accuracy and AUROC "
            "differences, synthcity's performance scores) fit it on every train row and the "
            "synthetic-trained one on fewer, so part of their gap is the row count. The "
            "pipeline's own scores (holdout TSTR, fairness gaps, ranking agreement) are "
            "size-matched",
        )
    ]


#: What a protected column needs to be covered by each metric.
_COVERAGE_NEEDS = {
    "fairness_gaps": (
        "fairness_gaps_cover_protected_columns",
        "the holdout fairness gaps (a primary fairness metric)",
        f"one group with at least 5% of the train rows and {MIN_GROUP_ROWS} holdout rows, "
        f"and {MIN_GROUP_ROWS} holdout rows outside it",
    ),
    "subgroup_privacy": (
        "subgroup_privacy_covers_protected_columns",
        "the privacy gaps between protected groups",
        f"two groups with at least 5% of the train rows and {SUBGROUP_MIN_PATIENTS} patients "
        "in train and in test",
    ),
}


def _protected_column_checks(uncovered: dict | None) -> list:
    """One warning per metric that has no score for some protected column.

    Without it the metric averages over the columns that are left, and
    nothing in the results says that one is missing. No row otherwise.
    """
    rows = []
    for metric, columns in (uncovered or {}).items():
        check, name, needs = _COVERAGE_NEEDS[metric]
        rows.append(
            _row(
                check,
                "every dataset",
                False,
                len(columns),
                0,
                f"{name} leave out {columns}: each needs {needs}. If such a "
                "column has several sparse groups, merge them (data.protected_bins for a numeric "
                "or ordinal column, the source table for a nominal one); one with a single large "
                "group cannot be covered by this metric",
            )
        )
    return rows


def run_output_checks(
    dataset,
    synthetic_datasets: dict[str, pd.DataFrame],
    combined: pd.DataFrame,
    match_class_prior: bool,
    screens=None,
    seed: int = 0,
    baselines: list | None = None,
    sizes: pd.DataFrame | None = None,
    uncovered_protected: dict | None = None,
    learned_population=None,
    learned_population_failure: str | None = None,
) -> pd.DataFrame:
    """Run every check; return one row per (check, model).

    ``screens`` (an ``HPOConstraintsConfig``) adds the HPO screens' rows and
    ``sizes`` (see :func:`_size_checks`) the row-count rows.
    ``baselines`` (``evaluation.baselines``) lets a baseline check that
    cannot run be reported instead of skipped (:func:`_baseline_checks`).
    ``uncovered_protected`` (``custom_eval.find_uncovered_protected_columns``)
    adds the :func:`_protected_column_checks` rows.
    ``learned_population`` (``dp_backend.learned_population``) gives the class
    shares the DP models are compared with when they learn from a bounded
    number of rows per patient; every other model is compared with train.
    ``learned_population_failure`` says why it could not be worked out: each
    DP dataset then gets a ``warn`` row instead of a comparison.
    """
    train, holdout = dataset.train_imputed_df, dataset.test_imputed_df
    rows = []
    screen_fn = None
    if screens is not None:
        from synthdata.generation.hpo import build_screen_fn

        try:
            screen_fn = build_screen_fn(
                train,
                holdout,
                dataset.target_column,
                list(getattr(dataset, "categorical_columns", dataset.all_categorical_columns)),
                dataset.target_is_categorical,
                screens,
                seed,
                match_prior=match_class_prior,
                protected_columns=list(getattr(dataset, "protected_columns", [])),
                protected_bins=dict(getattr(dataset, "protected_bins", {}) or {}),
            )
        except Exception as exc:  # noqa: BLE001 -- a check must never stop the evaluation
            logger.warning("[checks] could not set up the HPO screens: %s", exc)
            rows.append(_row("screens_ran", "", False, np.nan, np.nan, shareable_error(exc)))
    for name, synthetic in sorted(synthetic_datasets.items()):
        if is_baseline(name):
            continue
        try:
            rows += _dataset_checks(
                name,
                synthetic,
                train,
                holdout,
                dataset,
                match_class_prior,
                learned_population,
                learned_population_failure,
            )
            if screen_fn is not None:
                rows += _screen_rows(name, synthetic, screen_fn)
        except Exception as exc:  # noqa: BLE001 -- a check must never stop the evaluation
            logger.warning("[checks] %s: could not run the data checks: %s", name, exc)
            rows.append(_row("data_checks_ran", name, False, np.nan, np.nan, shareable_error(exc)))
    rows += _size_checks(sizes)
    rows += _real_reference_size_check(sizes, train)
    rows += _protected_column_checks(uncovered_protected)
    if not combined.empty:
        rows += _baseline_checks(combined, baselines)
    table = pd.DataFrame(rows, columns=COLUMNS)
    warned = table[table["status"] == "warn"]
    for row in warned.itertuples():
        logger.warning(
            "[checks] %s on %s: %.4g (limit %.4g) %s",
            row.check,
            row.model,
            row.value,
            row.limit,
            row.detail,
        )
    logger.info("[checks] %d passed, %d warnings", len(table) - len(warned), len(warned))
    return table
