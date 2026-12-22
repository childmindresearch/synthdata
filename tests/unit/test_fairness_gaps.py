"""Holdout fairness gaps on planted data: kept, erased, inverted and no-signal gaps."""

import numpy as np
import pandas as pd
import pytest

from synthdata.evaluation import fairness_gaps as fg
from synthdata.evaluation.combine import build_combined_table
from synthdata.evaluation.privacy_attacks import ANONYMETER_METRICS

pytestmark = pytest.mark.unit

TARGET = "y"


def _draw(n, seed, group_effect=1.5, signal=2.0):
    """x carries the label signal; group g (30% of rows) shifts the label rate."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    g = (rng.random(n) < 0.3).astype(int)
    logit = signal * x + group_effect * g - 0.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n), "g": g, TARGET: y})


@pytest.fixture(scope="module")
def real():
    train, test = _draw(4000, 0), _draw(3000, 1)
    masks = {("g", "1"): test["g"].to_numpy() == 1}
    real_pred = fg.real_holdout_predictions(train, test, TARGET, ["g"], [0, 1], seed=0)
    return train, test, masks, real_pred


def _score(real, synthetic):
    train, test, masks, real_pred = real
    return fg.fairness_gap_scores(
        synthetic, train, test, TARGET, ["g"], [0, 1], masks, seed=0, real_predictions=real_pred
    )


def test_a_dataset_that_keeps_the_real_gap_scores_near_zero(real):
    result = _score(real, _draw(4000, 2))
    assert result.signal
    assert result.balanced_accuracy_ci[0] > result.chance
    for metric in fg.FAIRNESS_GAP_METRICS:
        assert result.errors[metric] < 0.06, metric


def test_erasing_or_inverting_the_gap_scores_high(real):
    kept = _score(real, _draw(4000, 2)).errors
    erased = _score(real, _draw(4000, 3, group_effect=0.0)).errors
    inverted = _score(real, _draw(4000, 4, group_effect=-1.5)).errors
    for metric in fg.FAIRNESS_GAP_METRICS:
        assert erased[metric] > kept[metric] + 0.08, metric
        assert inverted[metric] > erased[metric] + 0.08, metric


def test_a_dataset_with_no_class_signal_scores_like_one_that_erased_the_gaps(real):
    kept = _score(real, _draw(4000, 2))
    result = _score(real, _draw(4000, 5, group_effect=0.0, signal=0.0))
    assert not result.signal
    # Its classifier has no group effect to copy, so each error is at least
    # about the size of the real gap: no gate is needed to keep it from looking fair.
    real_gap = result.gaps["dp_real"].abs().mean()
    assert result.errors["demographic_parity_gap_error"] > 0.8 * real_gap
    for metric in fg.FAIRNESS_GAP_METRICS:
        assert result.errors[metric] > kept.errors[metric] + 0.08, metric


def test_a_constant_prediction_has_no_signal(real):
    train, test, masks, real_pred = real
    one_class = _draw(4000, 6).assign(**{TARGET: 1})
    result = fg.fairness_gap_scores(
        one_class, train, test, TARGET, ["g"], [0, 1], masks, seed=0, real_predictions=real_pred
    )
    assert not result.signal
    assert result.balanced_accuracy == pytest.approx(0.5)


def test_small_groups_are_not_scored():
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    small = np.zeros(100, dtype=bool)
    small[:10] = True
    assert fg.group_gaps(y, y, {("g", "a"): small}, 2).empty


def test_gaps_are_group_minus_rest_per_class():
    # Group selection rate 0.8 vs rest 0.2 for class 1, so the class-1 gap is +0.6.
    y_true = np.r_[np.ones(50), np.zeros(50), np.ones(50), np.zeros(50)].astype(int)
    group = np.r_[np.ones(100), np.zeros(100)].astype(bool)
    y_pred = np.r_[np.ones(80), np.zeros(20), np.ones(20), np.zeros(80)].astype(int)
    gaps = fg.group_gaps(y_true, y_pred, {("g", "a"): group}, 2).set_index("class")
    assert gaps.loc[1, "dp"] == pytest.approx(0.6)
    assert gaps.loc[0, "dp"] == pytest.approx(-0.6)
    assert gaps.loc[1, "tpr"] == pytest.approx(1.0 - 0.4)
    assert gaps.loc[1, "fpr"] == pytest.approx(0.6 - 0.0)


def test_gap_errors_are_ranked_and_the_signal_flag_is_not():
    table = pd.DataFrame(
        {
            fg.FAIRNESS_SIGNAL_COLUMN: [1, 0, 1],
            **{m: [0.01, 0.09, 0.30] for m in fg.FAIRNESS_GAP_METRICS},
        },
        index=["kept", "nosignal", "inverted"],
    )
    privacy = {"scores": {m: {ANONYMETER_METRICS[0]: 0.1} for m in table.index}}
    combined = build_combined_table(
        {}, None, None, {}, list(table.index), privacy_result=privacy, fairness_gap_table=table
    )
    fairness = combined[("__all__", "fairness", "rank")]
    assert fairness["kept"] > fairness["nosignal"] > fairness["inverted"]
    directions = combined.attrs["metric_directions"]
    assert directions.loc[("custom", "fairness", fg.FAIRNESS_SIGNAL_COLUMN), "direction"] == (
        "unranked"
    )


def test_the_real_trained_classifier_gets_as_many_rows_as_the_synthetic_one(
    make_dataset, monkeypatch
):
    import numpy as np
    import pandas as pd

    from synthdata.config import FrameworkSelectionConfig
    from synthdata.evaluation import custom_eval

    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"x": rng.normal(size=n), "sex": rng.integers(0, 2, n)})
    df["target"] = (df["x"] + 0.5 * df["sex"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    dataset = make_dataset(df=df, nominal_columns=["sex"], protected_columns=["sex"])
    dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
    train = dataset.train_imputed_df
    seen = []
    real_fit = custom_eval.real_holdout_predictions

    def record(fit_df, *args, **kwargs):
        seen.append(fit_df)
        return real_fit(fit_df, *args, **kwargs)

    monkeypatch.setattr(custom_eval, "real_holdout_predictions", record)
    half = train.sample(140, random_state=1)
    for reference_rows in (140, None, len(train), 10 * len(train)):
        custom_eval.run_fairness_gap_evaluation(
            {"half": half}, dataset, FrameworkSelectionConfig(), 0, reference_rows=reference_rows
        )
    assert [len(f) for f in seen] == [140, len(train), len(train), len(train)]
    assert set(seen[0].index) < set(train.index)


class TestOrdinalProtectedColumn:
    """An ordinal protected column is stored as integer codes; its levels are groups."""

    BRACKETS = 4

    @pytest.fixture
    def dataset(self, make_dataset):
        rng = np.random.default_rng(0)
        n = 1200
        df = pd.DataFrame(
            {
                "x": rng.normal(size=n),
                "bracket": rng.integers(0, self.BRACKETS, n),
                "sex": rng.integers(0, 2, n),
            }
        )
        logit = 2 * df["x"] + 1.2 * (df["bracket"] - 1.5)
        df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        dataset = make_dataset(
            df=df,
            nominal_columns=["sex"],
            ordinal_columns=["bracket"],
            protected_columns=["sex", "bracket"],
        )
        dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
        return dataset

    @staticmethod
    def _gaps(dataset, synthetic=None):
        from synthdata.config import FrameworkSelectionConfig
        from synthdata.evaluation import custom_eval

        synthetic = dataset.train_imputed_df if synthetic is None else synthetic
        return custom_eval.run_fairness_gap_evaluation(
            {"m": synthetic}, dataset, FrameworkSelectionConfig(), 0
        )["m"]

    def test_every_level_is_a_group(self, dataset):
        gaps = self._gaps(dataset).gaps
        groups = set(zip(gaps["column"], gaps["group"], strict=True))
        assert groups == {("sex", "0"), ("sex", "1")} | {
            ("bracket", str(level)) for level in range(self.BRACKETS)
        }

    def test_gaps_equal_those_of_a_column_binned_level_by_level(self, dataset):
        # The workaround before the fix: one bin per code. Same groups, same scores.
        by_level = self._gaps(dataset)
        dataset.protected_bins = {"bracket": [-0.5, 0.5, 1.5, 2.5, 3.5]}
        binned = self._gaps(dataset)
        assert len(binned.gaps) == len(by_level.gaps)
        assert binned.errors == pytest.approx(by_level.errors)

    def test_erasing_the_disparity_between_levels_raises_the_error(self, dataset):
        train = dataset.train_imputed_df
        erased = train.assign(
            bracket=np.random.default_rng(1).permutation(train["bracket"].to_numpy())
        )
        kept = self._gaps(dataset).errors["demographic_parity_gap_error"]
        assert self._gaps(dataset, erased).errors["demographic_parity_gap_error"] > kept + 0.05

    def test_the_classifier_still_reads_the_column_as_ordered(self, dataset, monkeypatch):
        from synthdata.evaluation import custom_eval

        seen = []
        real_fit = custom_eval.real_holdout_predictions

        def record(fit_df, test_df, target, nominal_columns, *args, **kwargs):
            seen.append(list(nominal_columns))
            return real_fit(fit_df, test_df, target, nominal_columns, *args, **kwargs)

        monkeypatch.setattr(custom_eval, "real_holdout_predictions", record)
        self._gaps(dataset)
        assert seen == [["sex"]]


class TestUncoveredProtectedColumns:
    @staticmethod
    def _find(make_dataset, n=1000, selection=None, **columns):
        from synthdata.config import FrameworkSelectionConfig, PrivacyAttacksConfig
        from synthdata.evaluation import custom_eval

        df = pd.DataFrame({"x": np.arange(n) % 7, **columns, "target": np.arange(n) % 2})
        dataset = make_dataset(
            df=df, nominal_columns=list(columns), protected_columns=list(columns)
        )
        dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
        return custom_eval.find_uncovered_protected_columns(
            dataset, selection or FrameworkSelectionConfig(), PrivacyAttacksConfig()
        )

    def test_a_usable_column_is_not_listed(self, make_dataset):
        assert self._find(make_dataset, site=np.arange(1000) // 5 % 3) == {}

    def test_columns_without_usable_groups_are_listed(self, make_dataset):
        found = self._find(
            make_dataset,
            site=np.arange(1000) // 5 % 3,
            many=np.arange(1000) % 40,  # every level holds 2.5% of the rows
            constant=np.zeros(1000, dtype=int),  # one group and nobody to compare it with
        )
        assert found == {
            "fairness_gaps": ["many", "constant"],
            "subgroup_privacy": ["many", "constant"],
        }

    def test_the_two_metrics_have_their_own_minimum(self, make_dataset):
        # 60 holdout rows in three groups of about 20: enough patients for an
        # AUC (10), too few rows for a gap (30).
        found = self._find(make_dataset, n=200, site=np.arange(200) // 5 % 3)
        assert found == {"fairness_gaps": ["site"]}

    def test_an_unselected_metric_is_not_reported(self, make_dataset):
        from synthdata.config import FrameworkSelectionConfig

        found = self._find(
            make_dataset,
            selection=FrameworkSelectionConfig(metrics=["fairness_gaps"]),
            many=np.arange(1000) % 40,
        )
        assert found == {"fairness_gaps": ["many"]}

    def test_a_lopsided_two_valued_column_has_a_fairness_gap_but_no_privacy_gap(self, make_dataset):
        # 4% of the rows: too few for a group of its own, enough (over 30
        # holdout rows) to be the rest the other value is compared with.
        found = self._find(make_dataset, n=4000, flag=(np.arange(4000) // 7 % 25 == 0).astype(int))
        assert found == {"subgroup_privacy": ["flag"]}
