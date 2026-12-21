"""Unit tests for synthdata.evaluation.primary: baseline-anchored primary
scores, the Pareto front and the ranking bootstrap."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from synthdata.evaluation import primary
from synthdata.evaluation.combine import build_combined_table, summarize_replicates
from synthdata.evaluation.fairness_gaps import gap_errors, group_gaps

pytestmark = pytest.mark.unit

AUPRC = ("custom", "utility", "tstr_macro_auprc")
MIA = ("custom", "privacy", "distance_mia_auc")
DP = ("custom", "fairness", "demographic_parity_gap_error")


def _raw(rows: dict) -> pd.DataFrame:
    table = pd.DataFrame.from_dict(rows, orient="index", columns=[AUPRC, MIA, DP])
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def _spec(raw):
    return primary.resolve_primary([c[2] for c in raw.columns], raw, pd.DataFrame())


def _baselines(**extra):
    return _raw(
        {
            "baseline_train_copy": [0.40, 1.00, 0.01],
            "baseline_marginals": [0.30, 0.50, 0.09],
            **extra,
        }
    )


class TestAnchoring:
    def test_baselines_sit_at_zero_and_one(self):
        raw = _baselines(model=[0.35, 0.60, 0.05])
        out = primary.point_scores(raw, _spec(raw), {"utility": 1, "privacy": 1, "fairness": 1})
        anchored = out["anchored"]
        assert anchored.loc["baseline_train_copy", AUPRC] == pytest.approx(1.0)
        assert anchored.loc["baseline_marginals", AUPRC] == pytest.approx(0.0)
        # Privacy runs the other way: the copy is the worst.
        assert anchored.loc["baseline_train_copy", MIA] == pytest.approx(0.0)
        assert anchored.loc["baseline_marginals", MIA] == pytest.approx(1.0)
        assert anchored.loc["model", AUPRC] == pytest.approx(0.5)
        assert anchored.loc["model", MIA] == pytest.approx(0.8)
        assert anchored.loc["model", DP] == pytest.approx(0.5)
        overall = out["replicates"].loc["model", "overall"]
        assert overall == pytest.approx((0.5 * 0.8 * 0.5) ** (1 / 3))

    def test_scores_do_not_depend_on_the_other_models(self):
        weights = {"utility": 1, "privacy": 1, "fairness": 1}
        alone = _baselines(model=[0.35, 0.60, 0.05])
        crowd = _baselines(model=[0.35, 0.60, 0.05], other=[0.39, 0.95, 0.02])
        a = primary.point_scores(alone, _spec(alone), weights)["replicates"].loc["model"]
        b = primary.point_scores(crowd, _spec(crowd), weights)["replicates"].loc["model"]
        pd.testing.assert_series_equal(a, b)

    def test_beyond_reference_privacy_earns_no_credit(self):
        raw = _baselines(model=[0.35, 0.40, 0.05])  # AUC below 0.5 clips to 0.5
        out = primary.point_scores(raw, _spec(raw), {"utility": 1, "privacy": 1, "fairness": 1})
        assert out["anchored"].loc["model", MIA] == pytest.approx(1.0)

    def test_out_of_order_baselines_drop_the_metric(self):
        raw = _raw(
            {
                "baseline_train_copy": [0.30, 1.00, 0.01],
                "baseline_marginals": [0.40, 0.50, 0.09],  # marginals beat the copy on AUPRC
                "model": [0.35, 0.60, 0.05],
            }
        )
        spec = _spec(raw)
        out = primary.point_scores(raw, spec, {"utility": 1, "privacy": 1, "fairness": 1})
        assert "tstr_macro_auprc" in spec.dropped
        assert out["anchored"][AUPRC].isna().all()
        assert out["replicates"]["utility"].isna().all()
        # The overall score uses the remaining types.
        assert out["replicates"].loc["model", "overall"] == pytest.approx((0.8 * 0.5) ** 0.5)

    def test_unknown_and_ambiguous_names(self):
        raw = _baselines()
        spec = primary.resolve_primary(["not_a_metric"], raw, pd.DataFrame())
        assert spec.columns == [] and "not_a_metric" in spec.dropped
        twice = raw.copy()
        twice[("syntheval", "utility", "tstr_macro_auprc")] = 0.0
        with pytest.raises(ValueError, match="framework/type/metric"):
            primary.resolve_primary(["tstr_macro_auprc"], twice, pd.DataFrame())
        spec = primary.resolve_primary(["custom/utility/tstr_macro_auprc"], twice, pd.DataFrame())
        assert spec.columns == [AUPRC]


def test_pareto_front():
    u = pd.Series({"a": 0.9, "b": 0.5, "c": 0.4, "d": 0.2})
    p = pd.Series({"a": 0.1, "b": 0.6, "c": 0.5, "d": 0.9})
    scores = pd.DataFrame({"utility": u, "privacy": p})
    assert primary.pareto_front(scores).to_dict() == {"a": True, "b": True, "c": False, "d": True}


def test_three_way_pareto_front_by_hand():
    # c loses to b on utility and privacy but has the best fidelity, so only
    # the three-way front keeps it; e loses to b on all three; f ties b on
    # two and is worse on one, so it is dominated too.
    scores = pd.DataFrame(
        {
            "fidelity": {"a": 0.8, "b": 0.5, "c": 0.9, "d": 0.3, "e": 0.4, "f": 0.5},
            "utility": {"a": 0.9, "b": 0.5, "c": 0.4, "d": 0.2, "e": 0.4, "f": 0.5},
            "privacy": {"a": 0.1, "b": 0.6, "c": 0.5, "d": 0.9, "e": 0.5, "f": 0.4},
        }
    )
    assert primary.pareto_front(scores).to_dict() == {
        "a": True,
        "b": True,
        "c": True,
        "d": True,
        "e": False,
        "f": False,
    }
    two_way = primary.pareto_front(scores[["utility", "privacy"]])
    assert not two_way["c"]
    # Identical models do not dominate each other.
    twins = pd.DataFrame({"fidelity": [0.5, 0.5], "privacy": [0.5, 0.5]}, index=["x", "y"])
    assert primary.pareto_front(twins).all()


def test_a_model_with_a_missing_score_is_off_the_front_and_dominates_no_one():
    scores = pd.DataFrame(
        {"fidelity": [np.nan, 0.2], "utility": [0.9, 0.2], "privacy": [0.9, 0.2]},
        index=["incomplete", "weak"],
    )
    assert primary.pareto_front(scores).to_dict() == {"incomplete": False, "weak": True}


def test_pareto_dims_follow_what_the_run_has():
    assert primary.pareto_dims(["overall", "fidelity", "utility", "privacy", "fairness"]) == [
        "fidelity",
        "utility",
        "privacy",
    ]
    # A run whose fidelity metric lost its scale keeps the utility-privacy front.
    assert primary.pareto_dims(["utility", "privacy", "fairness"]) == ["utility", "privacy"]
    assert primary.pareto_dims(["fidelity", "privacy"]) == ["fidelity", "privacy"]
    # No privacy score, or nothing to trade it against: no front.
    assert primary.pareto_dims(["fidelity", "utility", "fairness"]) == []
    assert primary.pareto_dims(["privacy", "fairness"]) == []


class TestWeightedMetrics:
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 3, n)
    proba = rng.dirichlet(np.ones(3), n)
    proba[np.arange(n), y] += 0.3
    counts = rng.integers(0, 3, n).astype(float)
    rows = np.repeat(np.arange(n), counts.astype(int))

    def test_average_precision_matches_sklearn_on_repeated_rows(self):
        label = self.y == 1
        score = np.round(self.proba[:, 1], 2)  # ties
        got = primary.weighted_average_precision(score, label, self.counts[None])[0]
        assert got == pytest.approx(average_precision_score(label[self.rows], score[self.rows]))

    def test_auc_matches_sklearn_on_repeated_rows(self):
        label = (self.y == 0).astype(int)
        score = np.round(self.proba[:, 0], 2)
        got = primary.weighted_auc(score, label, self.counts[None])[0]
        assert got == pytest.approx(roc_auc_score(label[self.rows], score[self.rows]))

    @pytest.mark.parametrize("ordinal", [False, True])
    def test_kappa_matches_sklearn(self, ordinal):
        pred = self.proba.argmax(axis=1)
        got = primary.weighted_kappa(self.y, pred, 3, ordinal, self.counts[None])[0]
        want = cohen_kappa_score(
            self.y[self.rows], pred[self.rows], weights="quadratic" if ordinal else None
        )
        assert got == pytest.approx(want)

    def test_dp_gap_error_matches_fairness_gaps(self):
        group = self.rng.random(self.n) < 0.4
        masks = {("g", "a"): group, ("g", "b"): ~group}
        syn = self.proba.argmax(axis=1)
        real = np.where(self.rng.random(self.n) < 0.7, self.y, syn)
        want, _ = gap_errors(group_gaps(self.y, syn, masks, 3), group_gaps(self.y, real, masks, 3))
        got = primary.weighted_dp_gap_error(syn, real, masks, 3, np.ones((1, self.n)), 30)[0]
        assert got == pytest.approx(want["demographic_parity_gap_error"])


def _rows_for(names, quality, n=400, seed=0):
    """HoldoutRows where each name's classifier has the given signal strength."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    rows = primary.HoldoutRows(holdout_keys=np.arange(n) // 2, y_true=y)
    for i, name in enumerate(names):
        noise = np.random.default_rng(seed + i + 1).normal(size=n)
        score = quality[name] * y + noise
        p1 = 1 / (1 + np.exp(-score))
        rows.proba[name] = np.c_[1 - p1, p1]
    return rows


class TestBootstrap:
    def _setup(self, quality):
        names = [
            "baseline_train_copy",
            "baseline_marginals",
            *(f"{m}__rep{r}" if r else m for m in ("good", "close", "poor") for r in range(2)),
        ]
        rows = _rows_for(names, {n: quality[n.split("__")[0]] for n in names})
        auprc = {
            n: primary.weighted_macro_auprc(rows.y_true, rows.proba[n], np.ones((1, 400)))[0]
            for n in names
        }
        raw = pd.DataFrame({AUPRC: auprc})
        raw.columns = pd.MultiIndex.from_tuples(raw.columns)
        return raw, rows

    def test_ties_and_paired_differences(self):
        quality = {
            "baseline_train_copy": 3.0,
            "baseline_marginals": 0.0,
            "good": 2.0,
            "close": 1.95,
            "poor": 0.5,
        }
        raw, rows = self._setup(quality)
        spec = _spec_utility(raw)
        weights = {"utility": 1, "privacy": 1, "fairness": 1}
        point = primary.point_scores(raw, spec, weights)
        combined = pd.concat(
            {("__all__", d, "rank"): point["replicates"][d] for d in ("overall", "utility")}, axis=1
        )
        draws = primary.bootstrap_draws(raw, spec, weights, rows, 300, seed=1)
        assert draws["overall"].shape == (300, 5)
        summary = summarize_replicates(combined, draws=draws)
        assert bool(summary.loc["good", "tied_with_best"]) or bool(
            summary.loc["close", "tied_with_best"]
        )
        assert not bool(summary.loc["poor", "tied_with_best"])
        assert summary.loc["poor", "diff_ci_low"] > 0
        assert summary.loc["poor", "overall_ci_low"] <= summary.loc["poor", "overall_mean"]

    def test_same_seed_same_draws(self):
        quality = {
            "baseline_train_copy": 3.0,
            "baseline_marginals": 0.0,
            "good": 2.0,
            "close": 1.0,
            "poor": 0.5,
        }
        raw, rows = self._setup(quality)
        spec = _spec_utility(raw)
        a = primary.bootstrap_draws(raw, spec, {}, rows, 50, seed=3)["overall"]
        b = primary.bootstrap_draws(raw, spec, {}, rows, 50, seed=3)["overall"]
        pd.testing.assert_frame_equal(a, b)


def _spec_utility(raw):
    return primary.resolve_primary(["tstr_macro_auprc"], raw, pd.DataFrame())


CORR = ("custom", "fidelity", "corr_mat_diff_holdout")
FOUR = {"fidelity": 1, "utility": 1, "privacy": 1, "fairness": 1}


def _raw_four(rows: dict) -> pd.DataFrame:
    table = pd.DataFrame.from_dict(rows, orient="index", columns=[CORR, AUPRC, MIA, DP])
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def _four_baselines(**extra):
    # Correlation difference: lower is better, the copy low and the marginals high.
    return _raw_four(
        {
            "baseline_train_copy": [2.0, 0.40, 1.00, 0.01],
            "baseline_marginals": [10.0, 0.30, 0.50, 0.09],
            **extra,
        }
    )


class TestFidelityDimension:
    def test_fidelity_is_anchored_like_utility_and_scored_on_its_own(self):
        raw = _four_baselines(model=[4.0, 0.36, 0.60, 0.05])
        out = primary.point_scores(raw, _spec(raw), FOUR)
        anchored, scores = out["anchored"], out["replicates"]
        assert anchored.loc["baseline_train_copy", CORR] == pytest.approx(1.0)
        assert anchored.loc["baseline_marginals", CORR] == pytest.approx(0.0)
        assert anchored.loc["model", CORR] == pytest.approx(0.75)
        # Fidelity and utility are separate scores, not one average.
        assert scores.loc["model", "fidelity"] == pytest.approx(0.75)
        assert scores.loc["model", "utility"] == pytest.approx(0.6)
        assert list(scores.columns) == ["overall", "fidelity", "utility", "privacy", "fairness"]
        assert scores.loc["model", "overall"] == pytest.approx((0.75 * 0.6 * 0.8 * 0.5) ** 0.25)

    def test_overall_of_the_train_copy_under_equal_and_under_half_weights(self):
        raw = _four_baselines()
        copy = "baseline_train_copy"
        equal = primary.point_scores(raw, _spec(raw), FOUR)["replicates"]
        # 1 on three types, privacy 0 floored at 0.01.
        assert equal.loc[copy, "overall"] == pytest.approx(0.01 ** (1 / 4))
        # Fidelity and utility at half weight give privacy the third it had
        # when the two were one type.
        halves = {"fidelity": 0.5, "utility": 0.5, "privacy": 1, "fairness": 1}
        half = primary.point_scores(raw, _spec(raw), halves)["replicates"]
        assert half.loc[copy, "overall"] == pytest.approx(0.01 ** (1 / 3))

    def test_a_run_whose_fidelity_metric_has_no_scale_still_ranks(self):
        raw = _raw_four(
            {
                "baseline_train_copy": [10.0, 0.40, 1.00, 0.01],  # copy worse than marginals
                "baseline_marginals": [2.0, 0.30, 0.50, 0.09],
                "model": [4.0, 0.36, 0.60, 0.05],
            }
        )
        spec = _spec(raw)
        out = primary.point_scores(raw, spec, FOUR)
        assert "corr_mat_diff_holdout" in spec.dropped
        assert out["replicates"]["fidelity"].isna().all()
        assert out["replicates"].loc["model", "overall"] == pytest.approx(
            (0.6 * 0.8 * 0.5) ** (1 / 3)
        )

    def test_a_path_with_the_type_a_metric_had_before_is_an_error(self):
        raw = _four_baselines()
        with pytest.raises(ValueError, match="custom/fidelity/corr_mat_diff_holdout"):
            primary.resolve_primary(["custom/utility/corr_mat_diff_holdout"], raw, pd.DataFrame())
        spec = primary.resolve_primary(
            ["custom/fidelity/corr_mat_diff_holdout"], raw, pd.DataFrame()
        )
        assert spec.columns == [CORR] and spec.types == {CORR: "fidelity"}

    def test_pareto_share_counts_the_three_way_front(self):
        # Two draws. "wide" has the best fidelity in both, so it is on the
        # three-way front in both although "strong" beats it on utility and
        # privacy; "weak" is beaten on all three in the first draw only.
        models = ["strong", "wide", "weak"]
        draws = {
            "fidelity": pd.DataFrame([[0.5, 0.9, 0.4], [0.5, 0.9, 0.95]], columns=models),
            "utility": pd.DataFrame([[0.8, 0.4, 0.3], [0.8, 0.4, 0.3]], columns=models),
            "privacy": pd.DataFrame([[0.8, 0.5, 0.4], [0.8, 0.5, 0.4]], columns=models),
            "overall": pd.DataFrame([[0.7, 0.6, 0.4], [0.7, 0.6, 0.5]], columns=models),
        }
        point = pd.DataFrame({d: frame.mean() for d, frame in draws.items()})
        table = primary.summarize_draws(draws, point, models, 0.95)
        assert table["pareto_share"].to_dict() == {"strong": 1.0, "wide": 1.0, "weak": 0.5}
        # Without the fidelity score the front is utility against privacy.
        two = {d: frame for d, frame in draws.items() if d != "fidelity"}
        table = primary.summarize_draws(two, point.drop(columns="fidelity"), models, 0.95)
        assert table["pareto_share"].to_dict() == {"strong": 1.0, "wide": 0.0, "weak": 0.0}

    def test_pareto_share_leaves_out_draws_without_a_scale(self):
        # In the second draw fidelity has no scale (its baselines swapped), so
        # no model has a fidelity score: that draw has no front, and must not
        # count as one with every model on it. In the third only "wide" lacks
        # a score: it is off that draw's front and beats no one there.
        models = ["strong", "wide", "weak"]
        nan = float("nan")
        draws = {
            "fidelity": pd.DataFrame(
                [[0.9, 0.5, 0.4], [nan, nan, nan], [0.4, nan, 0.3]], columns=models
            ),
            "utility": pd.DataFrame([[0.8, 0.4, 0.3]] * 3, columns=models),
            "privacy": pd.DataFrame([[0.8, 0.5, 0.4]] * 3, columns=models),
            "overall": pd.DataFrame([[0.7, 0.6, 0.4]] * 3, columns=models),
        }
        point = pd.DataFrame({d: frame.mean() for d, frame in draws.items()})
        table = primary.summarize_draws(draws, point, models, 0.95)
        assert table["pareto_share"].to_dict() == {"strong": 1.0, "wide": 0.0, "weak": 0.0}


def test_build_combined_table_ranks_on_primary_and_keeps_the_composite():
    from synthdata.evaluation.tstr import TSTRScores

    def scores(v):
        return TSTRScores(macro_f1=v, macro_auprc=v, balanced_accuracy=v, per_class_f1={}, kappa=v)

    values = {"baseline_train_copy": 0.5, "baseline_marginals": 0.3, "a": 0.45, "b": 0.35}
    combined = build_combined_table(
        {},
        None,
        None,
        {},
        list(values),
        tstr_result={"scores": {m: scores(v) for m, v in values.items()}},
        primary_metrics=["tstr_macro_auprc"],
    )
    assert combined.loc["a", ("__all__", "utility", "rank")] == pytest.approx(0.75)
    assert combined.loc["b", ("__all__", "utility", "rank")] == pytest.approx(0.25)
    assert ("legacy", "overall", "rank") in combined.columns
    assert ("custom", "utility", "tstr_kappa") in combined.columns
    assert list(primary.primary_table(combined)["anchored"].round(2))
    summary = summarize_replicates(combined)
    assert "legacy_overall_mean" in summary.columns
    assert summary.index[summary["eligible"].astype(bool)][0] == "a"


def test_a_dataset_left_out_of_the_ranking_gets_the_same_scale_and_moves_nothing():
    from synthdata.evaluation.combine import build_unranked_table
    from synthdata.evaluation.tstr import TSTRScores

    def scores(v):
        return TSTRScores(macro_f1=v, macro_auprc=v, balanced_accuracy=v, per_class_f1={}, kappa=v)

    values = {"baseline_train_copy": 0.5, "baseline_marginals": 0.3, "a": 0.45, "b": 0.35}
    without = {"scores": {m: scores(v) for m, v in values.items()}}
    tstr = {"scores": {**without["scores"], "small": scores(0.9)}}

    def table(names, primary_metrics, results=tstr):
        return build_combined_table(
            {}, None, None, {}, names, tstr_result=results, primary_metrics=primary_metrics
        )

    ranked = table(list(values), ["tstr_macro_auprc"])
    unranked = build_unranked_table(table(["small"], None), ranked)

    # Not in the ranked table, so no rank, interval or composite scaling involves it.
    assert "small" not in ranked.index
    assert ranked.loc["a", ("__all__", "utility", "rank")] == pytest.approx(0.75)
    # The ranked table is what a run without the dataset gives, the composite's
    # min-max scaling included (0.9 would be the new maximum of every TSTR metric).
    pd.testing.assert_frame_equal(
        ranked, table(list(values), ["tstr_macro_auprc"], results=without)
    )
    # Same baselines and primary metric as the ranked models: (0.9 - 0.3) / (0.5 - 0.3).
    assert list(unranked.index) == ["small"]
    assert unranked.loc["small", ("__all__", "utility", "rank")] == pytest.approx(3.0)
    assert unranked.loc["small", ("custom", "utility", "tstr_macro_auprc")] == pytest.approx(0.9)
    # The composite's min-max ranks over the left-out sets alone mean nothing: not kept.
    assert not [c for c in unranked.columns if c[0] == "legacy"]
    assert not [c for c in unranked.columns if c[2] == "rank" and c[0] != "__all__"]


class TestSeparation:
    def test_metric_whose_baselines_tie_within_noise_is_left_out(self):
        rng = np.random.default_rng(0)
        spans = pd.DataFrame({AUPRC: rng.normal(0.1, 0.01, 500), DP: rng.normal(0.002, 0.01, 500)})
        spans.columns = pd.MultiIndex.from_tuples(spans.columns)
        reasons = primary.unseparated_metrics(spans)
        assert list(reasons) == [DP]
        assert "not separated beyond noise" in reasons[DP]

    def test_dropping_a_metric_rescores_without_it(self):
        from synthdata.evaluation.combine import drop_primary_metrics

        raw = _baselines(model=[0.35, 0.60, 0.05])
        combined = build_combined_table(
            {},
            None,
            None,
            {},
            list(raw.index),
            tstr_result=None,
            privacy_result={
                "scores": {m: {"distance_mia_auc": raw.loc[m, MIA]} for m in raw.index}
            },
            fairness_gap_table=pd.DataFrame(
                {"demographic_parity_gap_error": raw[DP], "fairness_signal": 1}
            ),
            primary_metrics=["distance_mia_auc", "demographic_parity_gap_error"],
        )
        assert ("__all__", "fairness", "rank") in combined.columns
        dp = combined.attrs["primary_spec"].columns[1]
        dropped = drop_primary_metrics(combined, {dp: "tied"}, None)
        assert ("__all__", "fairness", "rank") not in dropped.columns
        assert dropped.loc["model", ("__all__", "overall", "rank")] == pytest.approx(0.8)
        assert dropped.attrs["primary_spec"].dropped["demographic_parity_gap_error"] == "tied"


def test_primary_table_lists_left_out_metrics():
    raw = _baselines(model=[0.35, 0.60, 0.05])
    combined = build_combined_table(
        {},
        None,
        None,
        {},
        list(raw.index),
        privacy_result={"scores": {m: {"distance_mia_auc": raw.loc[m, MIA]} for m in raw.index}},
        primary_metrics=["distance_mia_auc", "not_a_metric"],
    )
    table = primary.primary_table(combined)
    left_out = table.dropna(subset=["dropped"])
    assert left_out["metric"].tolist() == ["not_a_metric"]
    assert table.dropna(subset=["model"])["dropped"].isna().all()


class TestMissingMetric:
    """A model that lacks a primary metric never outranks one that completed it."""

    weights = {"utility": 1, "privacy": 1, "fairness": 1}

    def _raw(self, failed, bad):
        raw = pd.DataFrame(
            {
                AUPRC: {
                    "baseline_train_copy": 0.60,
                    "baseline_marginals": 0.40,
                    "bad": bad,
                    "failed": failed,
                },
                ("custom", "utility", "tstr_kappa"): {
                    "baseline_train_copy": 0.50,
                    "baseline_marginals": 0.00,
                    "bad": 0.25,
                    "failed": 0.25,
                },
            }
        )
        raw.columns = pd.MultiIndex.from_tuples(raw.columns)
        return raw

    def _point(self, raw):
        spec = primary.resolve_primary(["tstr_macro_auprc", "tstr_kappa"], raw, pd.DataFrame())
        return primary.point_scores(raw, spec, self.weights)

    def test_missing_scores_the_worst_obtained_value_when_that_is_below_zero(self):
        # "bad" completed TSTR below the marginals baseline: anchored -0.5.
        out = self._point(self._raw(failed=np.nan, bad=0.30))
        anchored = out["anchored"][AUPRC]
        assert anchored["bad"] == pytest.approx(-0.5)
        assert anchored["failed"] == pytest.approx(-0.5)
        utility = out["replicates"]["utility"]
        # Before, the failed fit scored 0 here and came out ahead of the completed one.
        assert utility["failed"] <= utility["bad"]

    def test_missing_scores_zero_when_every_completed_value_is_above_it(self):
        out = self._point(self._raw(failed=np.nan, bad=0.55))
        assert out["anchored"].loc["failed", AUPRC] == pytest.approx(0.0)
        assert out["anchored"].loc["bad", AUPRC] == pytest.approx(0.75)

    def test_the_rule_holds_in_every_bootstrap_draw(self):
        raw = self._raw(failed=np.nan, bad=0.30)
        spec = primary.resolve_primary(["tstr_macro_auprc", "tstr_kappa"], raw, pd.DataFrame())
        draws = primary.bootstrap_draws(raw, spec, self.weights, None, 40, seed=0)
        assert (draws["utility"]["failed"] <= draws["utility"]["bad"] + 1e-12).all()


class TestAnonymeterNoise:
    def test_risk_formula_matches_anonymeter(self):
        from anonymeter.stats.confidence import EvaluationResults

        rng = np.random.default_rng(0)
        for confidence in (0.8, 0.95, 0.99):
            for _ in range(200):
                n, m = (int(v) for v in rng.integers(1, 400, 2))
                success, control = int(rng.integers(0, n + 1)), int(rng.integers(0, m + 1))
                with _no_warnings():
                    want = EvaluationResults(
                        n_attacks=(n, n, m),
                        n_success=success,
                        n_baseline=0,
                        n_control=control,
                        confidence_level=confidence,
                    ).risk()
                got = primary.anonymeter_risk(n, success, m, control, confidence)
                assert float(got) == pytest.approx(want.value, abs=1e-12)

    def test_draws_spread_as_the_binomial_counts_do_and_take_the_worst_secret(self):
        rng = np.random.default_rng(1)
        one = (np.array([200]), np.array([60]), np.array([200]), np.array([20]))
        draws = primary.anonymeter_risk_draws(one, 0.95, 4000, rng)
        point = float(primary.anonymeter_risk(200, 60, 200, 20, 0.95))
        assert draws.mean() == pytest.approx(point, abs=0.005)
        # Delta-method standard error of (a - c) / (1 - c) for two binomial rates.
        a, c = 0.3, 0.1
        se = np.sqrt(
            a * (1 - a) / 200 / (1 - c) ** 2 + c * (1 - c) / 200 * (a - 1) ** 2 / (1 - c) ** 4
        )
        assert draws.std() == pytest.approx(se, rel=0.1)

    def test_draws_stay_centred_on_the_point_estimate_for_a_dataset_with_no_risk(self):
        # Five secrets, attack and control equally successful: the point risk is
        # about 0. Redrawing repeats the maximum over secrets and the clip at 0,
        # so uncentred draws averaged 0.016 against a point value of 0.002.
        counts = tuple(np.full(5, v) for v in (500, 20, 500, 20))
        point = float(primary.anonymeter_risk(*counts, 0.95).max())
        draws = primary.anonymeter_risk_draws(counts, 0.95, 4000, np.random.default_rng(0))
        assert point < 0.005
        assert draws.mean() < 0.008
        assert draws.std() > 0.005  # the noise is kept
        assert draws.min() >= 0.0 and draws.max() <= 1.0

    def _table(self, copy_success, n_attacks=50, replicates=1):
        """Inference risk of a copy that the attack beats on ``copy_success`` targets."""
        names = [
            f"{m}__rep{r}" if r else m
            for m in ("baseline_train_copy", "baseline_marginals", "model")
            for r in range(replicates)
        ]
        success = {"baseline_train_copy": copy_success, "baseline_marginals": 10, "model": 11}
        attacks = pd.DataFrame(
            [
                {
                    "model": name,
                    "attack": "inference",
                    "secret": "s",
                    "n_attacks": n_attacks,
                    "n_success": success[name.split("__")[0]],
                    "n_control_attacks": n_attacks,
                    "n_control_success": 10,
                    "confidence_level": 0.95,
                }
                for name in names
            ]
        )
        risk = primary.anonymeter_risk(
            n_attacks, attacks["n_success"].to_numpy(), n_attacks, 10, 0.95
        )
        column = ("custom", "privacy", "anonymeter_inference_risk")
        raw = pd.DataFrame({column: dict(zip(names, risk, strict=True))})
        raw.columns = pd.MultiIndex.from_tuples(raw.columns)
        rows = primary.holdout_rows(np.arange(10), None, None, {"attacks": attacks}, False)
        spec = primary.resolve_primary(["anonymeter_inference_risk"], raw, pd.DataFrame())
        return raw, spec, rows, column

    def test_a_gap_inside_the_attacks_own_noise_is_left_out_with_one_replicate(self):
        # Copy: 12 of 50 against 10 of 50 on the control, a risk of about 0.05.
        raw, spec, rows, column = self._table(copy_success=12)
        assert raw.loc["baseline_train_copy", column] > raw.loc["baseline_marginals", column]
        draws = primary.bootstrap_draws(raw, spec, {}, rows, 500, seed=0)
        assert draws["span"][column].nunique() > 1
        assert column in primary.unseparated_metrics(draws["span"])
        assert primary.noise_models(spec, rows, list(raw.index)) == {
            "anonymeter_inference_risk": primary.NOISE_ATTACK
        }

    def test_without_the_counts_the_gap_is_one_number_and_cannot_be_tested(self):
        # The state before this noise model: the same gap in every draw.
        raw, spec, rows, column = self._table(copy_success=12)
        rows.attacks = {}
        draws = primary.bootstrap_draws(raw, spec, {}, rows, 200, seed=0)
        assert draws["span"][column].nunique() == 1
        assert primary.unseparated_metrics(draws["span"]) == {}
        assert primary.noise_models(spec, rows, list(raw.index)) == {
            "anonymeter_inference_risk": primary.NOISE_NONE
        }

    def test_a_clear_gap_stays(self):
        raw, spec, rows, column = self._table(copy_success=45)
        draws = primary.bootstrap_draws(raw, spec, {}, rows, 500, seed=0)
        assert primary.unseparated_metrics(draws["span"]) == {}

    def test_holdout_draws_do_not_depend_on_whether_attacks_ran(self):
        quality = {"baseline_train_copy": 3.0, "baseline_marginals": 0.0, "model": 1.0}
        rows = _rows_for(list(quality), quality)
        auprc = {
            n: primary.weighted_macro_auprc(rows.y_true, rows.proba[n], np.ones((1, 400)))[0]
            for n in quality
        }
        raw = pd.DataFrame({AUPRC: auprc})
        raw.columns = pd.MultiIndex.from_tuples(raw.columns)
        spec = _spec_utility(raw)
        before = primary.bootstrap_draws(raw, spec, {}, rows, 60, seed=5)["utility"]
        attack_raw, _, attack_rows, column = self._table(copy_success=45)
        rows.attacks = attack_rows.attacks
        both = pd.concat([raw, attack_raw], axis=1)
        spec = primary.resolve_primary(
            ["tstr_macro_auprc", "anonymeter_inference_risk"], both, pd.DataFrame()
        )
        after = primary.bootstrap_draws(both, spec, {}, rows, 60, seed=5)["utility"]
        pd.testing.assert_frame_equal(before, after)

    def test_noise_labels(self):
        raw, spec, rows, _ = self._table(copy_success=45, replicates=2)
        names = list(raw.index)
        corr = ("syntheval", "utility", "corr_mat_diff")
        spec.columns.append(corr)
        spec.signs[corr] = -1.0
        labels = primary.noise_models(spec, rows, names)
        assert labels["corr_mat_diff"] == primary.NOISE_SEEDS
        single = [n for n in names if "__rep" not in n]
        assert primary.noise_models(spec, rows, single)["corr_mat_diff"] == primary.NOISE_NONE
        assert set(primary.noise_models(spec, None, names).values()) == {primary.NOISE_OFF}


class _no_warnings:
    """Anonymeter warns when an attack is no better than its baseline; not under test here."""

    def __enter__(self):
        import warnings

        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.simplefilter("ignore")

    def __exit__(self, *exc):
        self._catch.__exit__(*exc)


def test_bootstrap_dp_gap_error_counts_every_class_like_the_point_estimate():
    # Four classes, the top one never predicted by either classifier: the point
    # estimate averages over four classes (the unpredicted one adds a 0).
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 4, n)
    syn, real = rng.integers(0, 3, n), rng.integers(0, 3, n)
    group = rng.random(n) < 0.4
    masks = {("g", "a"): group, ("g", "b"): ~group}
    want, _ = gap_errors(group_gaps(y, syn, masks, 4), group_gaps(y, real, masks, 4))
    rows = primary.HoldoutRows(
        holdout_keys=np.arange(n), real_pred=real, masks=masks, syn_pred={"m": syn}, n_classes=4
    )
    got = primary._metric_draws(
        rows, "demographic_parity_gap_error", "m", np.ones((1, n)), None, {}
    )[0]
    assert got == pytest.approx(want["demographic_parity_gap_error"])
    rows.n_classes = None  # the earlier behaviour: classes up to the highest predicted one
    old = primary._metric_draws(
        rows, "demographic_parity_gap_error", "m", np.ones((1, n)), None, {}
    )[0]
    assert old == pytest.approx(want["demographic_parity_gap_error"] * 4 / 3)
