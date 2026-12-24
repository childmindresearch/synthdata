"""Unit tests for the pure-function parts of synthdata.evaluation.syntheval_eval:
the binary-target collapsing helpers used to let auroc_diff/statistical_parity/
equalized_odds/equal_opportunity run against a target with more than 2 classes,
and the syntheval benchmark result caching helpers.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from syntheval.syntheval import aggregate_benchmark_results

from synthdata.config import FrameworkSelectionConfig
from synthdata.evaluation.catalog import FAIRNESS_METRICS_WITH_POSITIVE_CLASS, SYNTHEVAL_PRESET
from synthdata.evaluation.syntheval_eval import (
    BINARY_ONLY_METRICS,
    _atomic_parquet,
    _attach_metric_types,
    _checkpoint_paths,
    _compute_cache_key,
    _evaluate_seeded,
    _load_syntheval_cache,
    _save_syntheval_cache,
    _shutdown_nested_joblib_executor,
    average_ovr_results,
    binarize_protected,
    build_binary_preset,
    build_binary_target_series,
    build_preset,
    extract_metric_types,
    merge_binary_target_results,
    run_ovr_macro_syntheval_evaluation,
)

pytestmark = pytest.mark.unit


class TestBuildBinaryTargetSeries:
    def test_maps_positive_and_negative_classes(self):
        series = pd.Series([0, 1, 2, 0, 2], name="severity_class")
        out = build_binary_target_series(series, positive_classes=[0, 1], negative_classes=[2])
        assert out.tolist() == [1, 1, 0, 1, 0]
        assert out.name == "severity_class"

    def test_output_is_int_dtype(self):
        # Must be int (not float): SynthEval's AnalysisConfig only treats
        # object/int-dtype columns as categorical -- a float output would
        # silently get classified as continuous ("num"), defeating the
        # entire point of this function.
        series = pd.Series([0, 1, 2], name="t")
        out = build_binary_target_series(series, positive_classes=[0, 1], negative_classes=[2])
        assert out.dtype == np.int64

    def test_missing_value_raises(self):
        series = pd.Series([0, np.nan, 2], name="t")
        with pytest.raises(ValueError, match="missing value"):
            build_binary_target_series(series, positive_classes=[0], negative_classes=[2])


class TestJoblibCleanup:
    def test_shutdown_nested_executor_terminates_reusable_pool(self, monkeypatch):
        shutdown_calls = []

        class Executor:
            def shutdown(self, *, wait, kill_workers):
                shutdown_calls.append((wait, kill_workers))

        monkeypatch.setattr("joblib.externals.loky.reusable_executor._executor", Executor())

        _shutdown_nested_joblib_executor()

        assert shutdown_calls == [(True, True)]

    def test_unmapped_value_raises(self):
        series = pd.Series([0, 1, 2], name="severity_class")
        with pytest.raises(ValueError, match="severity_class"):
            build_binary_target_series(series, positive_classes=[0], negative_classes=[2])

    def test_unmapped_value_message_lists_offending_value(self):
        series = pd.Series([0, 1, 2], name="t")
        with pytest.raises(ValueError, match=r"\[1\]"):
            build_binary_target_series(series, positive_classes=[0], negative_classes=[2])


class TestBuildPreset:
    def _selection(self, **overrides) -> FrameworkSelectionConfig:
        return FrameworkSelectionConfig(**overrides)

    def test_default_positive_class_matches_preset_default(self):
        preset = build_preset(self._selection())
        for name in FAIRNESS_METRICS_WITH_POSITIVE_CLASS:
            assert preset[name]["positive_class"] == 1

    def test_positive_class_override_applies_to_fairness_metrics_only(self):
        preset = build_preset(self._selection(), positive_class=0)
        for name in FAIRNESS_METRICS_WITH_POSITIVE_CLASS:
            assert preset[name]["positive_class"] == 0
        # A non-fairness metric's params must be untouched.
        assert preset["dwm"] == {}

    def test_override_does_not_mutate_shared_preset_constant(self):
        # SYNTHEVAL_PRESET's nested dicts are shared module-level objects --
        # build_preset must shallow-copy before overriding, or this would
        # corrupt the global constant for every subsequent call in-process.
        build_preset(self._selection(), positive_class=0)
        for name in FAIRNESS_METRICS_WITH_POSITIVE_CLASS:
            assert SYNTHEVAL_PRESET[name]["positive_class"] == 1

    def test_multiclass_target_leaves_out_binary_only_metrics(self):
        # SynthEval returns nothing for them on a 3+ class target; the
        # one-vs-rest pass computes them instead.
        full = build_preset(self._selection())
        multiclass = build_preset(self._selection(), multiclass_target=True)
        assert full.keys() >= BINARY_ONLY_METRICS
        assert multiclass.keys() == full.keys() - BINARY_ONLY_METRICS

    def test_disabled_selection_returns_empty(self):
        preset = build_preset(self._selection(enabled=False))
        assert preset == {}


class TestBuildBinaryPreset:
    def _selection(self, **overrides) -> FrameworkSelectionConfig:
        return FrameworkSelectionConfig(**overrides)

    def test_default_selection_includes_only_binary_only_metrics(self):
        preset = build_binary_preset(self._selection())
        assert set(preset) == set(BINARY_ONLY_METRICS)

    def test_disabled_selection_returns_empty(self):
        preset = build_binary_preset(self._selection(enabled=False))
        assert preset == {}

    def test_explicit_metrics_filters_to_binary_only_subset(self):
        preset = build_binary_preset(self._selection(metrics=["auroc_diff", "cls_acc"]))
        # cls_acc is a valid metric name but not a BINARY_ONLY_METRICS one --
        # it must never show up in a binary-target-only preset.
        assert set(preset) == {"auroc_diff"}

    def test_category_selection_excludes_fairness_excludes_fairness_metrics(self):
        preset = build_binary_preset(self._selection(categories=["utility"]))
        assert set(preset) == {"auroc_diff"}


class TestAttachMetricTypes:
    @staticmethod
    def _model_result(rows):
        return pd.DataFrame(rows, columns=["metric", "dim", "val", "err", "n_val", "n_err"])

    def test_types_follow_syntheval_dim_tags(self):
        model_results = {
            "m1": self._model_result(
                [
                    ("nnaa", "u", 0.5, 0.0, 0.5, 0.0),
                    ("priv_loss_nnaa", "p", 0.1, 0.0, 0.9, 0.0),
                    ("statistical_parity", "f", 0.0, 0.0, 1.0, 0.0),
                ]
            )
        }
        comb, _ = aggregate_benchmark_results(model_results, "linear")
        typed = _attach_metric_types(comb, model_results)
        assert extract_metric_types(typed).to_dict() == {
            "nnaa": "utility",
            "priv_loss_nnaa": "privacy",
            "statistical_parity": "fairness",
        }

    def test_unknown_dim_fails(self):
        model_results = {"m1": self._model_result([("x", "q", 0.5, 0.0, 0.5, 0.0)])}
        comb = pd.DataFrame({("x", "value"): [0.5]}, index=["m1"])
        with pytest.raises(ValueError, match="unknown dim"):
            _attach_metric_types(comb, model_results)


class _RandomSynthEval:
    """Stands in for SynthEval: each metric's value is a draw from NumPy's global state."""

    def __init__(self, fail=()):
        self.fail = set(fail)
        self.loky_cpus = {}
        self.targets = {}

    def evaluate(self, synthetic_frame, analysis_target=None, _dataset_name=None, **metrics):
        ((method, _params),) = metrics.items()
        self.loky_cpus[method] = os.environ.get("LOKY_MAX_CPU_COUNT")
        self.targets[method] = analysis_target
        if method in self.fail:
            return None
        return pd.DataFrame(
            [(method, "p", float(np.random.rand()), 0.0, 0.0, 0.0)],
            columns=["metric", "dim", "val", "err", "n_val", "n_err"],
        )


class TestEvaluateSeeded:
    def _run(self, preset, seed=7, se=None, empty_roles=frozenset()):
        configs = {"sensitive": "S", "protected": "P"}
        result, failed = _evaluate_seeded(
            se or _RandomSynthEval(), None, configs, preset, seed, "m", empty_roles=empty_roles
        )
        return dict(zip(result["metric"], result["val"], strict=True)), failed

    def test_fairness_metrics_group_by_protected_and_others_infer_sensitive(self):
        se = _RandomSynthEval()
        self._run(
            {"att_discl": {}, "statistical_parity": {}, "equalized_odds": {}, "mia": {}}, se=se
        )
        assert se.targets == {
            "att_discl": "S",
            "statistical_parity": "P",
            "equalized_odds": "P",
            "mia": "S",
        }

    def test_metrics_for_an_undeclared_role_are_skipped_not_failed(self):
        preset = {"att_discl": {}, "statistical_parity": {}, "mia": {}}
        no_sensitive, failed = self._run(preset, empty_roles=frozenset({"sensitive"}))
        assert set(no_sensitive) == {"statistical_parity", "mia"}
        assert failed == []
        no_protected, _ = self._run(preset, empty_roles=frozenset({"protected"}))
        assert set(no_protected) == {"att_discl", "mia"}

    def test_same_seed_gives_same_scores(self):
        preset = {"mia": {}, "att_discl": {}}
        assert self._run(preset) == self._run(preset)

    def test_score_does_not_depend_on_other_selected_metrics(self):
        alone, _ = self._run({"mia": {}})
        together, _ = self._run({"att_discl": {}, "mia": {}})
        assert alone["mia"] == together["mia"]

    def test_different_seed_changes_scores(self):
        assert self._run({"mia": {}}, seed=1) != self._run({"mia": {}}, seed=2)

    def test_failed_metrics_are_reported(self):
        values, failed = self._run({"mia": {}, "nnaa": {}}, se=_RandomSynthEval(fail={"nnaa"}))
        assert set(values) == {"mia"}
        assert failed == ["nnaa"]

    def test_nnaa_runs_joblib_in_process(self, monkeypatch):
        monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "4")
        se = _RandomSynthEval()
        self._run({"nnaa": {}, "mia": {}}, se=se)
        assert se.loky_cpus == {"nnaa": "1", "mia": "4"}
        assert os.environ["LOKY_MAX_CPU_COUNT"] == "4"


class TestMergeBinaryTargetResults:
    @staticmethod
    def _comb_df(metric_values: dict, rank: float, index=("m1",)) -> pd.DataFrame:
        """Build a DataFrame matching SynthEval.benchmark()'s real comb_df structure:
        a (metric, 'value'/'error') MultiIndex for metrics, plus a scalar 'rank'
        column that pandas pads to ('rank', '') once the MultiIndex is set.
        """
        df = pd.DataFrame(index=list(index))
        for metric, (value, error) in metric_values.items():
            df[(metric, "value")] = value
            df[(metric, "error")] = error
            df[(metric, "type")] = "utility"
        df.columns = pd.MultiIndex.from_tuples(df.columns)
        df["rank"] = rank
        return df

    def test_both_none_returns_none(self):
        results, ranks = merge_binary_target_results(None, None, None, None)
        assert results is None
        assert ranks is None

    def test_binary_none_returns_main_unchanged(self):
        main_results = self._comb_df({"dwm": ([1.0], [0.1])}, rank=[0.9])
        main_ranks = pd.DataFrame({"dwm": [1.0], "rank": [0.9]}, index=["m1"])
        results, ranks = merge_binary_target_results(main_results, main_ranks, None, None)
        assert results is main_results
        assert ranks is main_ranks

    def test_main_none_returns_binary_unchanged(self):
        binary_results = self._comb_df({"auroc_diff": ([0.5], [0.05])}, rank=[0.3])
        binary_ranks = pd.DataFrame({"auroc_diff": [0.5], "rank": [0.3]}, index=["m1"])
        results, ranks = merge_binary_target_results(None, None, binary_results, binary_ranks)
        assert results is binary_results
        assert ranks is binary_ranks

    def test_merges_new_metric_columns_without_touching_existing(self):
        main_results = self._comb_df({"dwm": ([1.0], [0.1])}, rank=[0.9])
        main_ranks = pd.DataFrame({"dwm": [1.0], "rank": [0.9]}, index=["m1"])

        # rank=[0.3] here is the mini-benchmark's OWN aggregate rank (computed
        # from only auroc_diff) -- it must NOT overwrite the main pass's rank.
        binary_results = self._comb_df({"auroc_diff": ([0.5], [0.05])}, rank=[0.3])
        binary_ranks = pd.DataFrame({"auroc_diff": [0.7], "rank": [0.3]}, index=["m1"])

        results, ranks = merge_binary_target_results(
            main_results, main_ranks, binary_results, binary_ranks
        )

        assert results[("dwm", "value")].tolist() == [1.0]
        assert results[("auroc_diff", "value")].tolist() == [0.5]
        assert results[("auroc_diff", "error")].tolist() == [0.05]
        assert results[("auroc_diff", "type")].tolist() == ["utility"]
        # The main pass's own aggregate rank must be untouched by the binary pass's.
        assert results["rank"].tolist() == [0.9]
        assert ranks["auroc_diff"].tolist() == [0.7]
        assert ranks["rank"].tolist() == [0.9]


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def _make_results(index=("m1", "m2")) -> pd.DataFrame:
    """Minimal benchmark_results DataFrame with a MultiIndex column level."""
    df = pd.DataFrame(index=list(index))
    df[("dwm", "value")] = [0.8, 0.7]
    df[("dwm", "error")] = [0.01, 0.02]
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df["rank"] = [0.9, 0.8]
    return df


def _make_ranks(index=("m1", "m2")) -> pd.DataFrame:
    return pd.DataFrame({"dwm": [0.8, 0.7], "rank": [0.9, 0.8]}, index=list(index))


class TestComputeCacheKey:
    def test_same_inputs_produce_same_key(self):
        preset = {"dwm": {}, "cls_acc": {}}
        k1 = _compute_cache_key(preset, ["m1", "m2"], "linear")
        k2 = _compute_cache_key(preset, ["m1", "m2"], "linear")
        assert k1 == k2

    def test_different_model_order_same_key(self):
        # Model names are sorted before hashing -- order must not matter.
        preset = {"dwm": {}}
        k1 = _compute_cache_key(preset, ["m1", "m2"], "linear")
        k2 = _compute_cache_key(preset, ["m2", "m1"], "linear")
        assert k1 == k2

    def test_different_models_different_key(self):
        preset = {"dwm": {}}
        k1 = _compute_cache_key(preset, ["m1"], "linear")
        k2 = _compute_cache_key(preset, ["m1", "m2"], "linear")
        assert k1 != k2

    def test_different_preset_different_key(self):
        k1 = _compute_cache_key({"dwm": {}}, ["m1"], "linear")
        k2 = _compute_cache_key({"cls_acc": {}}, ["m1"], "linear")
        assert k1 != k2

    def test_different_ranking_strategy_different_key(self):
        preset = {"dwm": {}}
        k1 = _compute_cache_key(preset, ["m1"], "linear")
        k2 = _compute_cache_key(preset, ["m1"], "summation")
        assert k1 != k2

    def test_different_evaluation_fingerprint_different_key(self):
        k1 = _compute_cache_key({"dwm": {}}, ["m1"], "linear", "real-data-a")
        k2 = _compute_cache_key({"dwm": {}}, ["m1"], "linear", "real-data-b")
        assert k1 != k2

    def test_returns_hex_string(self):
        key = _compute_cache_key({"dwm": {}}, ["m1"], "linear")
        assert isinstance(key, str)
        int(key, 16)  # raises ValueError if not valid hex


class TestSaveLoadSynthevalCache:
    def test_roundtrip_results_and_ranks(self, tmp_path):
        results = _make_results()
        ranks = _make_ranks()
        key = _compute_cache_key({"dwm": {}}, ["m1", "m2"], "linear")
        _save_syntheval_cache(results, ranks, tmp_path, "main", key)

        loaded = _load_syntheval_cache(tmp_path, "main", key)
        assert loaded is not None
        loaded_results, loaded_ranks = loaded
        pd.testing.assert_frame_equal(loaded_results, results)
        pd.testing.assert_frame_equal(loaded_ranks, ranks)

    def test_cache_miss_when_no_files(self, tmp_path):
        key = _compute_cache_key({"dwm": {}}, ["m1"], "linear")
        assert _load_syntheval_cache(tmp_path, "main", key) is None

    def test_cache_miss_when_key_changed(self, tmp_path):
        results, ranks = _make_results(), _make_ranks()
        old_key = _compute_cache_key({"dwm": {}}, ["m1", "m2"], "linear")
        new_key = _compute_cache_key({"dwm": {}}, ["m1", "m2", "m3"], "linear")
        _save_syntheval_cache(results, ranks, tmp_path, "main", old_key)
        assert _load_syntheval_cache(tmp_path, "main", new_key) is None

    def test_cache_miss_when_meta_corrupted(self, tmp_path):
        results, ranks = _make_results(), _make_ranks()
        key = _compute_cache_key({"dwm": {}}, ["m1", "m2"], "linear")
        _save_syntheval_cache(results, ranks, tmp_path, "main", key)
        (tmp_path / "main_cache_meta.json").write_text("not json")
        assert _load_syntheval_cache(tmp_path, "main", key) is None

    def test_cache_miss_when_results_parquet_missing(self, tmp_path):
        results, ranks = _make_results(), _make_ranks()
        key = _compute_cache_key({"dwm": {}}, ["m1", "m2"], "linear")
        _save_syntheval_cache(results, ranks, tmp_path, "main", key)
        (tmp_path / "main_results.parquet").unlink()
        assert _load_syntheval_cache(tmp_path, "main", key) is None

    def test_separate_prefixes_do_not_collide(self, tmp_path):
        results_a = _make_results(index=["a1", "a2"])
        ranks_a = _make_ranks(index=["a1", "a2"])
        results_b = _make_results(index=["b1", "b2"])
        ranks_b = _make_ranks(index=["b1", "b2"])
        key = _compute_cache_key({"dwm": {}}, ["m1", "m2"], "linear")

        _save_syntheval_cache(results_a, ranks_a, tmp_path, "main", key)
        _save_syntheval_cache(results_b, ranks_b, tmp_path, "binary_target", key)

        loaded_a = _load_syntheval_cache(tmp_path, "main", key)
        loaded_b = _load_syntheval_cache(tmp_path, "binary_target", key)
        assert loaded_a is not None and loaded_b is not None
        assert list(loaded_a[0].index) == ["a1", "a2"]
        assert list(loaded_b[0].index) == ["b1", "b2"]

    def test_meta_json_contains_cache_key(self, tmp_path):
        results, ranks = _make_results(), _make_ranks()
        key = _compute_cache_key({"dwm": {}}, ["m1", "m2"], "linear")
        _save_syntheval_cache(results, ranks, tmp_path, "main", key)
        meta = json.loads((tmp_path / "main_cache_meta.json").read_text())
        assert meta["cache_key"] == key


class TestCheckpointPaths:
    def test_absolute_checkpoint_path_survives_plot_directory_change(self, tmp_path):
        checkpoint_root = tmp_path / "evaluation" / "syntheval_benchmark"
        model_dir, _, result_path = _checkpoint_paths(checkpoint_root.resolve(), "main", "model_a")
        model_dir.mkdir(parents=True)
        plot_dir = tmp_path / "plots" / "model_a"
        plot_dir.mkdir(parents=True)
        previous_dir = Path.cwd()
        try:
            os.chdir(plot_dir)
            _atomic_parquet(result_path, pd.DataFrame({"metric": ["dwm"], "val": [0.5]}))
        finally:
            os.chdir(previous_dir)
        assert result_path.exists()


def _pass_frames(values: dict, oriented: dict, index=("m1", "m2")):
    """One fake binary-only pass: SynthEval-shaped results and oriented ranks."""
    results = pd.DataFrame(index=list(index))
    for metric, (value, error) in values.items():
        results[(metric, "value")] = value
        results[(metric, "error")] = error
        results[(metric, "type")] = "utility"
    results.columns = pd.MultiIndex.from_tuples(results.columns)
    results["rank"] = 0.0
    ranks = pd.DataFrame(oriented, index=list(index))
    ranks["rank"] = 0.0
    return results, ranks


class TestAverageOvrResults:
    def test_macro_average_weighs_every_class_equally(self):
        per_class = {
            0: _pass_frames({"auroc_diff": ([0.1, 0.3], [0.03, 0.04])}, {"auroc_diff": [0.9, 0.7]}),
            1: _pass_frames({"auroc_diff": ([0.5, 0.1], [0.0, 0.0])}, {"auroc_diff": [0.5, 0.9]}),
        }
        results, ranks, table = average_ovr_results(
            {c: r for c, (r, _) in per_class.items()}, {c: k for c, (_, k) in per_class.items()}
        )
        assert results[("auroc_diff", "value")].tolist() == pytest.approx([0.3, 0.2])
        assert results[("auroc_diff", "error")].tolist() == pytest.approx([0.015, 0.02])
        assert results[("auroc_diff", "type")].tolist() == ["utility", "utility"]
        assert ranks["auroc_diff"].tolist() == pytest.approx([0.7, 0.8])
        assert "rank" not in ranks.columns
        # Per-class values stay visible next to the average.
        assert table[("auroc_diff", "0")].tolist() == [0.1, 0.3]
        assert table[("auroc_diff", "1")].tolist() == [0.5, 0.1]


class TestRunOvrMacro:
    def test_each_class_is_positive_once_against_the_rest(self, make_dataset, monkeypatch):
        df = pd.DataFrame({"x": range(30), "target": [0, 1, 2] * 10})
        dataset = make_dataset(df=df)
        dataset.train_imputed_df = dataset.train_df
        calls = []

        def fake_pass(synthetic, ds, preset, column, positive, negative, pass_name, *rest):
            calls.append((column, positive, negative, pass_name))
            return _pass_frames({"auroc_diff": ([0.1], [0.0])}, {"auroc_diff": [0.9]}, ("m1",))

        monkeypatch.setattr(
            "synthdata.evaluation.syntheval_eval._run_collapsed_target_pass", fake_pass
        )
        results, _, table = run_ovr_macro_syntheval_evaluation(
            {"m1": dataset.train_df}, dataset, FrameworkSelectionConfig(), "unused"
        )
        assert calls == [
            ("target", [0], [1, 2], "ovr_0"),
            ("target", [1], [0, 2], "ovr_1"),
            ("target", [2], [0, 1], "ovr_2"),
        ]
        assert results[("auroc_diff", "value")].tolist() == pytest.approx([0.1])
        assert list(table.columns.get_level_values("class")) == ["0", "1", "2"]

    def test_no_binary_only_metric_selected_skips(self, make_dataset):
        dataset = make_dataset(df=pd.DataFrame({"x": range(9), "target": [0, 1, 2] * 3}))
        dataset.train_imputed_df = dataset.train_df
        selection = FrameworkSelectionConfig(metrics=["cls_acc"])
        assert run_ovr_macro_syntheval_evaluation({}, dataset, selection, "unused") == (
            None,
            None,
            None,
        )


def test_cls_acc_reports_macro_f1():
    assert SYNTHEVAL_PRESET["cls_acc"]["F1_type"] == "macro"


def test_column_names_lightgbm_rejects_still_get_an_mia_score(tmp_path):
    """SynthEval's MIA fits LightGBM, which refuses names with , : [ ] { } and quotes."""
    from synthdata.evaluation.syntheval_eval import _checkpoint_paths, _model_worker

    rng = np.random.default_rng(0)

    def frame(n):
        return pd.DataFrame(
            {
                "BP [mmHg]": rng.normal(120, 10, n),
                "Social/Family, Functioning": rng.integers(0, 3, n),
                "ward: name": rng.choice(["a", "b"], n),
                "y": rng.integers(0, 2, n),
            }
        )

    real, holdout, synthetic = frame(120), frame(60), frame(120)
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"mia": {"num_eval_iter": 2}}))
    _model_worker(
        "m",
        synthetic,
        real,
        holdout,
        ["Social/Family, Functioning", "ward: name", "y"],
        "y",
        ["ward: name"],
        [],
        {},
        str(preset),
        str(tmp_path / "ckpt"),
        "main",
        "ctx",
        "model",
        None,
        1,
        0,
    )
    _, status_path, result_path = _checkpoint_paths(tmp_path / "ckpt", "main", "m")
    status = json.loads(status_path.read_text())
    assert status["state"] == "succeeded" and status["failed_metrics"] == []
    assert pd.read_parquet(result_path)["metric"].str.contains("mia|MIA").any()


class TestBinarizeProtected:
    @staticmethod
    def _frames():
        rng = np.random.default_rng(0)
        n = 300
        real = pd.DataFrame(
            {
                "ethnicity": rng.choice(["a", "b", "c", "tiny"], n, p=[0.5, 0.3, 0.18, 0.02]),
                "sex": rng.choice(["f", "m"], n),
                "birth_year": rng.integers(1940, 2000, n),
                "x": rng.normal(size=n),
                "target": rng.integers(0, 2, n),
            }
        )
        return real, real.sample(frac=1, random_state=1).reset_index(drop=True)

    def test_groups_become_one_vs_rest_indicators(self):
        real, synthetic = self._frames()
        cat_cols = ["ethnicity", "sex", "target"]
        real_b, (syn_b, hold_b), protected, cats, groups = binarize_protected(
            real,
            [synthetic, None],
            ["ethnicity", "sex", "birth_year"],
            cat_cols,
            {"birth_year": [1940, 1960, 1980, 2000]},
        )
        # One indicator per group with >= 5% of rows; the 2% group stays in "rest".
        assert {"ethnicity_is_a", "ethnicity_is_b", "ethnicity_is_c"} <= set(protected)
        assert "ethnicity_is_tiny" not in real_b.columns
        assert "ethnicity" not in real_b.columns and "ethnicity" not in cats
        # Binary columns are kept as they are; binned ones get one indicator per bin.
        assert "sex" in protected
        bins = ["birth_year_is_1940_1960", "birth_year_is_1961_1980", "birth_year_is_1981_2000"]
        assert set(bins) <= set(protected)
        assert "birth_year" in real_b.columns and "birth_year" not in protected
        assert hold_b is None
        assert list(syn_b.columns) == list(real_b.columns)
        for name in groups:
            assert set(real_b[name].unique()) <= {0, 1} and name in cats
        assert (syn_b["ethnicity_is_a"] == (synthetic["ethnicity"] == "a")).all()
        year = synthetic["birth_year"]
        assert (syn_b["birth_year_is_1940_1960"] == (year <= 1960)).all()
        assert (syn_b["birth_year_is_1961_1980"] == ((year > 1960) & (year <= 1980))).all()
        assert (syn_b[bins].sum(axis=1) == 1).all()

    def test_values_outside_the_bins_belong_to_no_group(self):
        real, synthetic = self._frames()
        _, (syn_b,), protected, _, _ = binarize_protected(
            real, [synthetic], ["birth_year"], [], {"birth_year": [1960, 1980]}
        )
        assert protected == ["birth_year_is_1960_1980"]
        outside = (synthetic["birth_year"] < 1960) | (synthetic["birth_year"] > 1980)
        assert (syn_b.loc[outside, "birth_year_is_1960_1980"] == 0).all()

    def test_numeric_column_without_bins_is_left_out(self, caplog):
        real, synthetic = self._frames()
        from synthdata.evaluation import syntheval_eval

        syntheval_eval.logger.addHandler(caplog.handler)
        try:
            out = binarize_protected(real, [synthetic], ["sex", "birth_year"], ["sex"])
        finally:
            syntheval_eval.logger.removeHandler(caplog.handler)
        assert out[0] is real and out[2] == ["sex"] and out[4] == {}
        assert "data.protected_bins" in caplog.text

    def test_a_column_with_only_small_groups_is_left_out_with_a_warning(self, caplog):
        real, synthetic = self._frames()
        real["code"] = synthetic["code"] = np.arange(len(real)) % 40
        from synthdata.evaluation import syntheval_eval

        syntheval_eval.logger.addHandler(caplog.handler)
        try:
            out = binarize_protected(real, [synthetic], ["sex", "code"], ["sex", "code"])
        finally:
            syntheval_eval.logger.removeHandler(caplog.handler)
        assert out[0] is real and out[2] == ["sex"] and out[4] == {}
        assert "['code']" in caplog.text and "5%" in caplog.text

    def test_binary_protected_columns_pass_through(self):
        real, synthetic = self._frames()
        out = binarize_protected(real, [synthetic], ["sex"], ["sex"])
        assert out[0] is real and out[2] == ["sex"] and out[4] == {}

    def test_statistical_parity_runs_on_a_three_group_column(self):
        from syntheval import AnalysisConfig, SynthEval

        real, synthetic = self._frames()
        real, synthetic = real.drop(columns="sex"), synthetic.drop(columns="sex")
        cat_cols = ["ethnicity", "target"]
        preset = {"statistical_parity": {"positive_class": 1, "folds": 2}}

        def _run(r, s, protected, cats):
            se = SynthEval(r, cat_cols=cats, verbose=False, console="off", enable_plots=False)
            config = AnalysisConfig(dataset=r, target_vars="target", sensitive_vars=protected)
            return se.evaluate(s, analysis_target=config, _dataset_name="m", **preset)

        before = _run(real, synthetic, ["ethnicity"], cat_cols)
        assert before is None or before.empty  # "no sensitive variables with exactly 2 values"
        real_b, (syn_b,), protected, cats, _ = binarize_protected(
            real, [synthetic], ["ethnicity"], cat_cols
        )
        result = _run(real_b, syn_b, protected, cats)
        assert result is not None and not result.empty


def test_a_model_every_metric_refuses_is_kept_with_an_empty_checkpoint(tmp_path):
    """auroc_diff refuses a one-class synthetic target; the model is kept, not a crash."""
    from synthdata.evaluation.syntheval_eval import _checkpoint_paths, _model_worker

    rng = np.random.default_rng(0)

    def frame(n, y):
        return pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "y": y})

    real = frame(120, rng.integers(0, 2, 120))
    holdout = frame(60, rng.integers(0, 2, 60))
    synthetic = frame(120, np.zeros(120, dtype=int))
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"auroc_diff": {"model": "log_reg"}}))
    _model_worker(
        "m",
        synthetic,
        real,
        holdout,
        ["y"],
        "y",
        [],
        [],
        {},
        str(preset),
        str(tmp_path / "ckpt"),
        "ovr_0",
        "ctx",
        "model",
        None,
        1,
        0,
    )
    _, status_path, result_path = _checkpoint_paths(tmp_path / "ckpt", "ovr_0", "m")
    status = json.loads(status_path.read_text())
    assert status["state"] == "succeeded"
    assert status["failed_metrics"] == ["auroc_diff"]
    assert pd.read_parquet(result_path).empty


class TestAlignMetricRows:
    @staticmethod
    def _rows(metrics):
        return pd.DataFrame(
            {
                "metric": metrics,
                "dim": ["u"] * len(metrics),
                "val": [0.1] * len(metrics),
                "err": [0.0] * len(metrics),
                "n_val": [0.9] * len(metrics),
                "n_err": [0.0] * len(metrics),
            }
        )

    def test_missing_metrics_become_nan_rows_even_for_the_first_model(self):
        from synthdata.evaluation.syntheval_eval import _align_metric_rows

        empty = self._rows([]).iloc[0:0]
        aligned = _align_metric_rows(
            {"broken": empty, "partial": self._rows(["a"]), "full": self._rows(["a", "b"])}
        )
        assert [list(f["metric"]) for f in aligned.values()] == [["a", "b"]] * 3
        assert aligned["broken"]["val"].isna().all()
        assert aligned["broken"]["dim"].tolist() == ["u", "u"]
        assert aligned["partial"]["val"].isna().tolist() == [False, True]

    def test_no_metric_for_any_model_still_fails(self):
        from synthdata.evaluation.syntheval_eval import _align_metric_rows

        empty = self._rows([]).iloc[0:0]
        with pytest.raises(RuntimeError, match="no metric result for any model"):
            _align_metric_rows({"m1": empty, "m2": empty})

    def test_infinite_normalised_value_is_left_out_of_the_legacy_rank_only(self, caplog):
        from synthdata.evaluation.syntheval_eval import _finite_rank_inputs

        good, bad = self._rows(["a", "b"]), self._rows(["a", "b"])
        good["n_val"] = [0.2, 0.8]
        bad["val"], bad["n_val"] = [np.inf, 0.3], [np.inf, 0.4]
        results = {"good": good, "bad": bad}
        with pytest.raises(ValueError, match="infinity"):
            aggregate_benchmark_results(results, "linear")
        with caplog.at_level("WARNING"):
            values, ranks = aggregate_benchmark_results(_finite_rank_inputs(results), "linear")
        assert "bad: metric 'a'" in caplog.text
        assert bad["n_val"].tolist()[0] == np.inf  # the input is not modified
        assert values.loc["bad", ("a", "value")] == np.inf  # values pass through
        assert np.isnan(ranks.loc["bad", "a"])
        assert ranks.loc["good", "b"] == pytest.approx(1.0)
        assert np.isfinite(ranks["rank"]).all()


class TestAverageOvrMissingClasses:
    def test_a_model_missing_one_class_gets_no_macro_value(self):
        nan = float("nan")
        per_class = {
            0: _pass_frames({"auroc_diff": ([0.1, nan], [0.0, nan])}, {"auroc_diff": [0.9, nan]}),
            1: _pass_frames({"auroc_diff": ([0.3, 0.0], [0.0, 0.0])}, {"auroc_diff": [0.7, 1.0]}),
        }
        results, ranks, table = average_ovr_results(
            {c: r for c, (r, _) in per_class.items()}, {c: k for c, (_, k) in per_class.items()}
        )
        # m2 failed class 0: no average over the class it happened to pass.
        assert results[("auroc_diff", "value")].tolist()[0] == pytest.approx(0.2)
        assert np.isnan(results[("auroc_diff", "value")].tolist()[1])
        assert np.isnan(ranks["auroc_diff"].tolist()[1])
        assert table[("auroc_diff", "1")].tolist() == [0.3, 0.0]

    def test_a_class_no_model_ran_for_drops_out(self):
        nan = float("nan")
        per_class = {
            0: _pass_frames({"auroc_diff": ([nan, nan], [nan, nan])}, {"auroc_diff": [nan, nan]}),
            1: _pass_frames({"auroc_diff": ([0.3, 0.1], [0.0, 0.0])}, {"auroc_diff": [0.7, 0.9]}),
        }
        results, ranks, _ = average_ovr_results(
            {c: r for c, (r, _) in per_class.items()}, {c: k for c, (_, k) in per_class.items()}
        )
        assert results[("auroc_diff", "value")].tolist() == pytest.approx([0.3, 0.1])
        assert ranks["auroc_diff"].tolist() == pytest.approx([0.7, 0.9])


def test_a_failed_checkpoint_does_not_hold_the_errors_text(tmp_path, monkeypatch):
    """The checkpoints are shareable, and an error's text or traceback can quote a value."""
    from synthdata.evaluation import syntheval_eval

    monkeypatch.setattr(
        syntheval_eval,
        "_evaluate_seeded",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("patient 17")),
    )
    frame = pd.DataFrame({"x": np.arange(20.0), "y": [0, 1] * 10})
    preset = tmp_path / "preset.json"
    preset.write_text("{}")
    args = ([], {}, str(preset), str(tmp_path / "ckpt"), "main", "ctx", "model", None, 1, 0)
    # Raised on: the parent process logs it with its text.
    with pytest.raises(ValueError, match="patient 17"):
        syntheval_eval._model_worker("m", frame, frame, frame, ["y"], "y", [], *args)
    _, status_path, _ = syntheval_eval._checkpoint_paths(tmp_path / "ckpt", "main", "m")
    text = status_path.read_text()
    assert json.loads(text)["state"] == "failed"
    assert json.loads(text)["exception_type"] == "ValueError"
    assert "patient 17" not in text
