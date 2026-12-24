"""Unit tests for synthdata.evaluation.custom_eval."""

import numpy as np
import pandas as pd
import pytest

from synthdata.config import FrameworkSelectionConfig, LogDisparityConfig
from synthdata.evaluation.custom_eval import (
    build_log_disparity_summary_table,
    build_tstr_table,
    dataset_tstr_scores,
    run_log_disparity_evaluation,
    run_tstr_evaluation,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def fairness_dataset(make_dataset):
    df = pd.DataFrame(
        {
            "sex": ["M", "F", "M", "F", "M", "F", "M", "F"],
            "age": [20, 30, 40, 50, 25, 35, 45, 55],
            "target": [0, 1, 0, 1, 1, 0, 1, 0],
        }
    )
    dataset = make_dataset(
        df=df, target_column="target", sensitive_columns=["age"], protected_columns=["sex"]
    )
    dataset.train_imputed_df = dataset.train_df
    return dataset


class TestRunLogDisparityEvaluation:
    def test_copy_of_imputed_train_is_not_misrepresented(self, make_dataset):
        # A missing protected value is its own "nan" subgroup in the raw
        # split; no imputed dataset has it, so comparing with the raw split
        # flagged a copy of train as misrepresented.
        rng = np.random.default_rng(0)
        n = 600
        df = pd.DataFrame(
            {
                "sex": rng.choice(["F", "M"], n),
                "eth": rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1]),
                "target": rng.choice([0, 1], n),
            }
        )
        df.loc[rng.random(n) < 0.15, "eth"] = np.nan
        dataset = make_dataset(df=df, protected_columns=["sex", "eth"])
        dataset.train_imputed_df = dataset.train_df.fillna({"eth": "a"})
        reports = run_log_disparity_evaluation(
            {"copy": dataset.train_imputed_df.copy()},
            dataset,
            LogDisparityConfig(),
            FrameworkSelectionConfig(enabled=True),
        )
        assert reports["copy"]["summary_stats"]["share_significant_bh"] == 0

    def test_disabled_selection_returns_empty(self, fairness_dataset):
        reports = run_log_disparity_evaluation(
            {"model_a": fairness_dataset.train_df},
            fairness_dataset,
            LogDisparityConfig(protected_columns=["sex"]),
            FrameworkSelectionConfig(enabled=False),
        )
        assert reports == {}

    def test_no_protected_columns_warns_and_returns_empty(self, fairness_dataset):
        fairness_dataset.protected_columns = []
        reports = run_log_disparity_evaluation(
            {"model_a": fairness_dataset.train_df},
            fairness_dataset,
            LogDisparityConfig(protected_columns=[]),
            FrameworkSelectionConfig(enabled=True),
        )
        assert reports == {}

    def test_success_path_produces_summary_stats(self, fairness_dataset):
        good_synth = pd.DataFrame({"sex": ["M", "F", "M", "F"], "target": [0, 1, 1, 0]})
        reports = run_log_disparity_evaluation(
            {"good_model": good_synth},
            fairness_dataset,
            LogDisparityConfig(protected_columns=["sex"]),
            FrameworkSelectionConfig(enabled=True),
        )
        assert "summary_stats" in reports["good_model"]

    def test_defaults_to_the_protected_columns_not_the_sensitive_ones(
        self, fairness_dataset, monkeypatch
    ):
        import synthdata.log_disparity.metric_log_disparity as ld

        seen = {}
        monkeypatch.setattr(
            ld,
            "compute_log_disparity_report",
            lambda **kwargs: seen.setdefault("protected_cols", kwargs["protected_cols"]),
        )
        run_log_disparity_evaluation(
            {"model_a": fairness_dataset.train_df},
            fairness_dataset,
            LogDisparityConfig(),
            FrameworkSelectionConfig(enabled=True),
        )
        assert seen["protected_cols"] == ["sex"]

    def test_failing_model_recorded_not_raised(self, fairness_dataset):
        # Missing the "sex" protected column entirely -> KeyError inside
        # compute_log_disparity_report, which must be caught and persisted,
        # not raised or silently dropped.
        bad_synth = pd.DataFrame({"target": [0, 1, 0, 1]})
        good_synth = pd.DataFrame({"sex": ["M", "F", "M", "F"], "target": [0, 1, 1, 0]})
        reports = run_log_disparity_evaluation(
            {"good_model": good_synth, "bad_model": bad_synth},
            fairness_dataset,
            LogDisparityConfig(protected_columns=["sex"]),
            FrameworkSelectionConfig(enabled=True),
        )
        assert "summary_stats" in reports["good_model"]
        assert reports["bad_model"]["error_type"] == "KeyError"
        assert "error" in reports["bad_model"]


class TestBuildLogDisparitySummaryTable:
    def test_success_report_extracts_summary_stats(self):
        reports = {
            "model_a": {
                "summary_stats": {
                    "mean_abs_log_disparity": 0.1,
                    "median_abs_log_disparity": 0.2,
                    "share_significant_bh": 0.3,
                }
            }
        }
        table = build_log_disparity_summary_table(reports)
        assert table.loc["model_a", "log_disparity_mean_abs"] == 0.1
        assert table.loc["model_a", "log_disparity_median_abs"] == 0.2
        assert table.loc["model_a", "log_disparity_share_significant"] == 0.3

    def test_failed_report_yields_all_nan_row_not_keyerror(self):
        reports = {"model_a": {"error": "boom", "error_type": "KeyError"}}
        table = build_log_disparity_summary_table(reports)
        assert table.loc["model_a"].isna().all()

    def test_mixed_success_and_failure(self):
        reports = {
            "good": {
                "summary_stats": {
                    "mean_abs_log_disparity": 0.5,
                    "median_abs_log_disparity": 0.4,
                    "share_significant_bh": 0.1,
                    "synthetic_only_row_share": 0.0,
                }
            },
            "bad": {"error": "boom", "error_type": "ValueError"},
        }
        table = build_log_disparity_summary_table(reports)
        assert table.loc["good"].notna().all()
        assert table.loc["bad"].isna().all()


class TestRunTstrEvaluation:
    @pytest.fixture
    def tstr_dataset(self, make_dataset):
        import numpy as np

        rng = np.random.default_rng(0)
        x = rng.normal(size=200)
        df = pd.DataFrame({"x": x, "target": np.digitize(x, [-0.5, 0.8])})
        dataset = make_dataset(df=df)
        dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
        return dataset

    def test_scores_each_model_on_the_test_split_and_inside_its_own_rows(self, tstr_dataset):
        real = tstr_dataset.train_imputed_df
        noise = real.assign(target=real["target"].sample(frac=1, random_state=0).to_numpy())
        result = run_tstr_evaluation(
            {"copy": real, "noise": noise}, tstr_dataset, FrameworkSelectionConfig(), 2, 0
        )
        assert result["classes"] == ["0", "1", "2"]
        assert "trtr" not in result
        assert result["scores"]["noise"].macro_f1 < result["scores"]["copy"].macro_f1
        # TSTS: the shuffled target is unlearnable inside its own rows too.
        assert result["tsts"]["noise"].macro_f1 < result["tsts"]["copy"].macro_f1

        table = build_tstr_table(result)
        assert list(table.index) == ["copy", "noise"]
        assert {"tstr_macro_f1", "tstr_balanced_accuracy", "tstr_macro_auprc"} <= set(table.columns)
        assert {"tsts_macro_f1", "tsts_balanced_accuracy", "tsts_macro_auprc"} <= set(table.columns)
        assert {"f1_0", "f1_1", "f1_2"} <= set(table.columns)

    def test_tsts_splits_a_synthetic_set_missing_a_class(self, tstr_dataset):
        real = tstr_dataset.train_imputed_df
        lone = pd.concat([real[real["target"] != 2], real[real["target"] == 2].head(1)])
        tsts = dataset_tstr_scores(
            lone, tstr_dataset.test_imputed_df, "target", [], [0, 1, 2], [0]
        ).tsts
        assert tsts is not None
        assert tsts.per_class_f1["2"] == 0

    def test_deselected_returns_empty(self, tstr_dataset):
        selection = FrameworkSelectionConfig(categories=["fairness"])
        assert run_tstr_evaluation({}, tstr_dataset, selection, 1, 0) == {}
        assert build_tstr_table({}).empty

    def test_log_disparity_selection_by_name_leaves_tstr_out(self, tstr_dataset):
        selection = FrameworkSelectionConfig(metrics=["log_disparity"])
        assert run_tstr_evaluation({}, tstr_dataset, selection, 1, 0) == {}


class TestTstsPatientSplit:
    @staticmethod
    def _encounters(n_patients: int, per_patient: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
        # Each patient has a fingerprint shared by all their encounters and a
        # random target of their own: the target is learnable only by
        # recognising the patient, never across patients.
        rng = np.random.default_rng(seed)
        ids = np.repeat(np.arange(n_patients), per_patient)
        fingerprint = rng.normal(size=(n_patients, 4))[ids]
        frame = pd.DataFrame(fingerprint + 0.01 * rng.normal(size=fingerprint.shape))
        frame.columns = [f"x{i}" for i in range(4)]
        frame["target"] = rng.integers(0, 3, n_patients)[ids]
        return frame, pd.Series(ids, index=frame.index)

    def test_grouped_split_keeps_each_patient_on_one_side(self):
        from synthdata.evaluation.custom_eval import _grouped_split

        frame, ids = self._encounters(200, 4, 0)
        fit, score = _grouped_split(frame, "target", ids, seed=0)
        assert not set(ids.loc[fit.index]) & set(ids.loc[score.index])
        assert len(score) / len(frame) == pytest.approx(0.2, abs=0.05)
        # Too few patients for five folds: a group shuffle split instead.
        fit, score = _grouped_split(frame.head(12), "target", ids.head(12), seed=0)
        assert not set(ids.loc[fit.index]) & set(ids.loc[score.index])

    def test_patient_split_removes_the_recognition_signal(self):
        frame, ids = self._encounters(300, 4, 1)
        test = frame.head(30)  # TSTR is not under test here
        by_row = dataset_tstr_scores(frame, test, "target", [], [0, 1, 2], [0]).tsts
        by_patient = dataset_tstr_scores(frame, test, "target", [], [0, 1, 2], [0], ids).tsts
        assert by_row.balanced_accuracy > 0.7  # recognises patients seen in fit
        assert by_patient.balanced_accuracy == pytest.approx(1 / 3, abs=0.1)

    def test_copy_patients_are_recovered_by_row(self):
        from synthdata.evaluation.custom_eval import copy_patient_groups

        frame, ids = self._encounters(50, 3, 2)
        frame.index, ids.index = frame.index + 100, ids.index + 100
        copy = frame.sample(n=90, random_state=0).reset_index(drop=True)
        found = copy_patient_groups(copy, frame, ids)
        assert found is not None
        expected = frame.reset_index().merge(copy.reset_index(), on=list(frame.columns))
        assert (found.loc[expected["index_y"]].to_numpy() == ids.loc[expected["index_x"]]).all()
        assert copy_patient_groups(copy + 1.0, frame, ids) is None


class TestTstsNeverCostsTstr:
    """TSTS is an unranked diagnostic: its failure must leave the ranked TSTR in place."""

    def _frames(self):
        import numpy as np

        rng = np.random.default_rng(0)
        x = rng.normal(size=300)
        frame = pd.DataFrame({"x": x, "target": (x > 0).astype(float)})
        return frame.iloc[:200].reset_index(drop=True), frame.iloc[200:].reset_index(drop=True)

    def test_one_missing_target_keeps_tstr_and_scores_tsts_on_the_valid_rows(self):
        import numpy as np

        synthetic, test = self._frames()
        clean = dataset_tstr_scores(synthetic, test, "target", [], [0.0, 1.0], [0])
        holed = synthetic.copy()
        holed.loc[0, "target"] = np.nan
        scores = dataset_tstr_scores(holed, test, "target", [], [0.0, 1.0], [0])
        tstr, tsts = scores.tstr, scores.tsts
        assert tstr.macro_auprc == pytest.approx(clean.tstr.macro_auprc, abs=0.02)
        assert tsts is not None

    def test_a_failing_tsts_fit_is_logged_and_tstr_returned(self, monkeypatch, caplog):
        from synthdata.evaluation import custom_eval

        synthetic, test = self._frames()

        def boom(*args, **kwargs):
            raise ValueError("cannot split")

        monkeypatch.setattr(custom_eval, "_tsts_scores", boom)
        with caplog.at_level("WARNING"):
            scores = dataset_tstr_scores(synthetic, test, "target", [], [0.0, 1.0], [0])
            tstr, tsts = scores.tstr, scores.tsts
        assert tsts is None
        assert tstr.macro_auprc > 0.9
        assert "TSTS could not be scored" in caplog.text

    def test_a_single_class_synthetic_set_has_no_tsts(self):
        # Before, the score rows held one class and macro AUPRC came out as a perfect 1.
        synthetic, test = self._frames()
        collapsed = synthetic.assign(target=1.0)
        scores = dataset_tstr_scores(collapsed, test, "target", [], [0.0, 1.0], [0])
        tstr, tsts = scores.tstr, scores.tsts
        assert tsts is None
        assert tstr.macro_auprc < 0.6
