"""Unit tests for synthdata.evaluation.catalog.resolve_selection (partial-
selection precedence resolver used by every evaluation framework) and the
SynthEval result-column classification helpers.
"""

import pytest

from synthdata.evaluation.catalog import (
    CUSTOM_METRIC_TYPE,
    LOG_DISPARITY_METRICS,
    METRIC_TYPES,
    SYNTHCITY_CATEGORY_TO_TYPE,
    SYNTHCITY_METRIC_CONFIG,
    SYNTHEVAL_FIDELITY_RESULTS,
    SYNTHEVAL_METRIC_TYPE,
    SYNTHEVAL_PRESET,
    SYNTHEVAL_UTILITY_RESULTS,
    is_custom_syntheval_metric,
    is_redundant_synthcity_submetric,
    resolve_selection,
    synthcity_submetric_type,
    syntheval_result_type,
)

pytestmark = pytest.mark.unit

ALL_METRICS = ["m1", "m2", "m3", "m4"]
TYPE_MAP = {"m1": "utility", "m2": "utility", "m3": "privacy", "m4": "fairness"}


class TestResolveSelection:
    def test_disabled_returns_empty(self):
        assert resolve_selection(False, None, None, ALL_METRICS, TYPE_MAP) == []

    def test_disabled_wins_over_explicit_metrics(self):
        assert resolve_selection(False, None, ["m1"], ALL_METRICS, TYPE_MAP) == []

    def test_explicit_metrics_take_precedence_over_categories(self):
        result = resolve_selection(True, ["privacy"], ["m1"], ALL_METRICS, TYPE_MAP)
        assert result == ["m1"]

    def test_explicit_unknown_metric_raises(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            resolve_selection(True, None, ["not_a_metric"], ALL_METRICS, TYPE_MAP)

    def test_categories_filter_by_type(self):
        result = resolve_selection(True, ["utility"], None, ALL_METRICS, TYPE_MAP)
        assert result == ["m1", "m2"]

    def test_multiple_categories(self):
        result = resolve_selection(True, ["privacy", "fairness"], None, ALL_METRICS, TYPE_MAP)
        assert result == ["m3", "m4"]

    def test_neither_given_returns_all(self):
        result = resolve_selection(True, None, None, ALL_METRICS, TYPE_MAP)
        assert result == ALL_METRICS

    def test_empty_metrics_list_falls_through_to_categories(self):
        # An empty (falsy) explicit list should not be treated as "given".
        result = resolve_selection(True, ["utility"], [], ALL_METRICS, TYPE_MAP)
        assert result == ["m1", "m2"]


class TestIsCustomSynthevalMetric:
    def test_primary_custom_fairness_keys(self):
        assert is_custom_syntheval_metric("equalized_odds") is True
        assert is_custom_syntheval_metric("equal_opportunity") is True

    def test_non_custom_fairness_key(self):
        assert is_custom_syntheval_metric("statistical_parity") is False

    @pytest.mark.parametrize("prefix", ["eo_", "eqo_"])
    def test_custom_submetric_prefixes(self, prefix):
        assert is_custom_syntheval_metric(f"{prefix}CGAS_class_Sex") is True

    def test_non_custom_submetric_prefix(self):
        assert is_custom_syntheval_metric("sp_CGAS_class_Sex") is False

    def test_unrelated_metric(self):
        assert is_custom_syntheval_metric("dwm") is False


class TestIsRedundantSynthcitySubmetric:
    @pytest.mark.parametrize(
        "metric_key",
        [
            "stats.alpha_precision.delta_precision_alpha_naive",
            "stats.alpha_precision.delta_coverage_beta_naive",
            "stats.alpha_precision.authenticity_naive",
        ],
    )
    def test_naive_alpha_precision_submetrics_flagged_redundant(self, metric_key):
        assert is_redundant_synthcity_submetric(metric_key) is True

    @pytest.mark.parametrize(
        "metric_key",
        [
            "stats.alpha_precision.delta_precision_alpha_OC",
            "stats.alpha_precision.delta_coverage_beta_OC",
            "stats.alpha_precision.authenticity_OC",
            "stats.ks_test.marginal",
            "privacy.identifiability_score.score_OC",
        ],
    )
    def test_non_naive_submetrics_not_flagged(self, metric_key):
        assert is_redundant_synthcity_submetric(metric_key) is False


class TestLogDisparityMetricsExcludesMedian:
    def test_median_abs_not_a_ranked_metric(self):
        # log_disparity_median_abs is computed from the exact same per-subgroup
        # value array as log_disparity_mean_abs (see metric_log_disparity.py) --
        # deliberately excluded here to avoid double-counting one signal.
        assert "log_disparity_median_abs" not in LOG_DISPARITY_METRICS

    def test_mean_abs_and_share_significant_still_ranked(self):
        assert "log_disparity_mean_abs" in LOG_DISPARITY_METRICS
        assert "log_disparity_share_significant" in LOG_DISPARITY_METRICS


def test_synthcity_detection_is_fidelity_not_privacy():
    from synthdata.evaluation.catalog import SYNTHCITY_CATEGORY_TO_TYPE

    assert SYNTHCITY_CATEGORY_TO_TYPE["detection"] == "fidelity"


class TestMetricTypes:
    """Every metric has exactly one of the four types (docs/verification.md,
    "Evaluation dimensions")."""

    def test_the_config_module_names_the_same_types(self):
        from synthdata import config

        assert config.METRIC_TYPES == METRIC_TYPES
        assert set(config.EvaluationConfig().rank_weights) == set(METRIC_TYPES)

    def test_every_selectable_metric_has_a_known_type(self):
        assert set(SYNTHCITY_METRIC_CONFIG) == set(SYNTHCITY_CATEGORY_TO_TYPE)
        assert set(SYNTHCITY_CATEGORY_TO_TYPE.values()) <= set(METRIC_TYPES)
        assert set(SYNTHEVAL_PRESET) == set(SYNTHEVAL_METRIC_TYPE)
        for types in SYNTHEVAL_METRIC_TYPE.values():
            assert set((types,) if isinstance(types, str) else types) <= set(METRIC_TYPES)
        assert set(CUSTOM_METRIC_TYPE.values()) <= set(METRIC_TYPES)

    def test_the_custom_evaluators_select_by_the_same_types(self):
        from synthdata.evaluation import custom_eval

        for name, type_ in custom_eval._CUSTOM_EVALUATORS.items():
            assert CUSTOM_METRIC_TYPE.get(name, type_) == type_, name
        assert CUSTOM_METRIC_TYPE["holdout_correlation"] == "fidelity"
        assert CUSTOM_METRIC_TYPE["tstr"] == "utility"

    def test_synthcity_distribution_metrics_are_fidelity_and_model_fits_utility(self):
        assert synthcity_submetric_type("stats.prdc.precision") == "fidelity"
        assert synthcity_submetric_type("stats.jensenshannon_dist.marginal") == "fidelity"
        assert synthcity_submetric_type("detection.detection_xgb.mean") == "fidelity"
        assert synthcity_submetric_type("sanity.data_mismatch.score") == "fidelity"
        assert synthcity_submetric_type("performance.xgb.syn_ood") == "utility"
        assert synthcity_submetric_type("performance.feat_rank_distance.corr") == "utility"
        assert synthcity_submetric_type("attack.data_leakage_xgb.mean") == "privacy"

    def test_the_two_copying_measures_are_privacy(self):
        # Both measure copies of training rows; their synthcity categories
        # (stats, sanity) are fidelity.
        assert synthcity_submetric_type("stats.alpha_precision.authenticity_OC") == "privacy"
        assert synthcity_submetric_type("sanity.common_rows_proportion.score") == "privacy"
        assert synthcity_submetric_type("stats.alpha_precision.delta_precision_alpha_OC") == (
            "fidelity"
        )

    def test_unknown_synthcity_category_fails_loudly(self):
        with pytest.raises(ValueError, match="no metric type"):
            synthcity_submetric_type("novel.metric.score")

    def test_syntheval_utility_tag_is_split(self):
        assert not SYNTHEVAL_FIDELITY_RESULTS & SYNTHEVAL_UTILITY_RESULTS
        for metric in ("corr_mat_diff", "ks_tvd_stat", "avg_pMSE", "nnaa", "pca_eigvec_ang"):
            assert syntheval_result_type(metric, "utility") == "fidelity"
        for metric in ("auroc", "avg_F1_diff", "avg_F1_diff_hout", "auroc_target", "rf_F1_diff"):
            assert syntheval_result_type(metric, "utility") == "utility"
        # Privacy and fairness tags are SynthEval's own and are kept.
        assert syntheval_result_type("priv_loss_nnaa", "privacy") == "privacy"
        assert syntheval_result_type("statistical_parity", "fairness") == "fairness"
        with pytest.raises(ValueError, match="not classified"):
            syntheval_result_type("brand_new_metric", "utility")

    def test_a_key_with_columns_of_two_types_runs_for_either(self):
        names = list(SYNTHEVAL_PRESET)
        for category in ("fidelity", "privacy"):
            assert "nnaa" in resolve_selection(True, [category], None, names, SYNTHEVAL_METRIC_TYPE)
        utility = resolve_selection(True, ["utility"], None, names, SYNTHEVAL_METRIC_TYPE)
        assert utility == ["auroc_diff", "cls_acc"]

    def test_every_column_of_a_real_run_gets_one_type(self):
        """The golden file lists the result columns of a full run on the test
        fixture: each one is typed without error, whatever type an earlier
        version filed it under, and the moves are the documented ones."""
        import csv
        from pathlib import Path

        golden = (
            Path(__file__).parents[1] / "integration/fixtures/golden/baseline_run_linux_cpu.csv"
        )
        with open(golden, newline="") as handle:
            header = next(csv.reader(handle))[1:]
        typed = {}
        for column in header:
            framework, recorded, metric = column.split("/", 2)
            if framework == "synthcity":
                typed[column] = synthcity_submetric_type(metric)
            elif framework == "syntheval":
                # SynthEval's own tag is "utility" for what is now fidelity.
                tag = "utility" if recorded == "fidelity" else recorded
                typed[column] = syntheval_result_type(metric, tag)
            else:
                typed[column] = recorded
        assert set(typed.values()) == set(METRIC_TYPES)
        by_type = {
            t: {c.split("/", 2)[2] for c, v in typed.items() if v == t} for t in METRIC_TYPES
        }
        assert {"corr_mat_diff", "ks_tvd_stat", "nnaa", "stats.prdc.recall"} <= by_type["fidelity"]
        assert {"tstr_macro_auprc", "auroc", "performance.xgb.syn_ood"} <= by_type["utility"]
        assert "stats.alpha_precision.authenticity_OC" in by_type["privacy"]
        # Nothing that fits a predictive model of the target is fidelity.
        assert not {
            m for m in by_type["fidelity"] if m.startswith(("tstr_", "tsts_", "performance."))
        }
