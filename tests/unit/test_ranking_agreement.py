"""Model-ranking agreement (synthdata.evaluation.ranking_agreement)."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from synthdata.config import RankingAgreementConfig
from synthdata.evaluation import ranking_agreement as ra


def _fast_panel(seed, tabpfn=False):
    """Four quick models standing in for the panel in tests of the plumbing."""
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
        "stump": DecisionTreeClassifier(max_depth=1, random_state=seed),
        "tree3": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=seed),
    }


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=(n, 4))
    signal = x[:, 0] + 0.8 * x[:, 1] * x[:, 2]
    df = pd.DataFrame(x, columns=["a", "b", "c", "d"])
    df["site"] = rng.integers(0, 3, n)
    df["target"] = np.digitize(signal + rng.normal(scale=0.5, size=n), [-0.4, 0.9])
    return df.iloc[:400], df.iloc[400:]


class TestMeasures:
    def test_ranking_agreement_is_the_share_of_ordered_pairs_in_the_same_order(self):
        reference = np.array([0.1, 0.4, 0.3, 0.9, 0.7])
        other = np.array([0.2, 0.1, 0.5, 0.8, 0.6])
        # Jordon et al. 2018, counted pair by pair.
        pairs = list(itertools.permutations(range(5), 2))
        by_hand = np.mean(
            [(reference[i] - reference[j]) * (other[i] - other[j]) > 0 for i, j in pairs]
        )
        assert ra.synthetic_ranking_agreement(reference, other) == pytest.approx(by_hand)

    def test_without_ties_it_is_kendall_tau_rescaled(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            reference, other = rng.normal(size=12), rng.normal(size=12)
            tau = stats.kendalltau(reference, other).statistic
            assert ra.synthetic_ranking_agreement(reference, other) == pytest.approx((tau + 1) / 2)

    def test_same_reversed_and_tied_rankings(self):
        scores = np.array([0.2, 0.5, 0.9])
        assert ra.synthetic_ranking_agreement(scores, scores * 2) == 1.0
        assert ra.synthetic_ranking_agreement(scores, -scores) == 0.0
        # A pair tied on one side is not an agreement, as in the paper.
        assert ra.synthetic_ranking_agreement(scores, np.array([0.3, 0.3, 0.8])) == pytest.approx(
            2 / 3
        )

    def test_selection_regret(self):
        reference = np.array([0.6, 0.8, 0.7])
        assert ra.selection_regret(reference, np.array([0.1, 0.9, 0.2])) == 0.0
        assert ra.selection_regret(reference, np.array([0.9, 0.1, 0.2])) == pytest.approx(0.2)
        # Two models tied for best on the other side: the expected regret of a coin flip.
        assert ra.selection_regret(reference, np.array([0.9, 0.9, 0.2])) == pytest.approx(0.1)

    def test_agreement_matches_scipy_and_skips_models_without_a_score(self):
        reference = np.array([0.5, 0.7, np.nan, 0.6, 0.9, 0.55])
        other = np.array([0.4, 0.8, 0.3, 0.5, np.nan, 0.45])
        out = ra.agreement(reference, other)
        keep = [0, 1, 3, 5]
        assert out["n_models"] == 4
        assert out["kendall_tau"] == pytest.approx(
            stats.kendalltau(reference[keep], other[keep]).statistic
        )
        assert out["spearman_rho"] == pytest.approx(
            stats.spearmanr(reference[keep], other[keep]).statistic
        )

    def test_agreement_has_no_rank_correlation_without_a_ranking(self):
        few = ra.agreement(np.array([0.1, 0.2]), np.array([0.1, 0.2]))
        assert np.isnan(few["kendall_tau"]) and np.isnan(few["selection_regret"])
        flat = ra.agreement(np.array([0.1, 0.2, 0.3]), np.array([0.5, 0.5, 0.5]))
        assert np.isnan(flat["kendall_tau"]) and np.isnan(flat["spearman_rho"])
        # Every pair is tied on one side; choosing at random costs the mean gap.
        assert flat["ranking_agreement"] == 0.0
        assert flat["selection_regret"] == pytest.approx(0.1)


class TestPanel:
    def test_every_panel_model_fits_with_row_weights(self, frames):
        train, holdout = frames
        y, proba, errors = ra.panel_proba(train, holdout, "target", ["site"], [0, 1, 2], 0)
        assert errors == {}
        assert len(proba) == 16 == len(ra.panel(0))
        assert len(y) == len(holdout)
        for name, values in proba.items():
            assert values.shape == (len(holdout), 3), name
            assert np.allclose(values.sum(axis=1), 1), name

    def test_lightgbm_keeps_to_the_worker_thread_limit(self, monkeypatch):
        # LightGBM's wrapper ignores OMP_NUM_THREADS; workers would oversubscribe the CPUs.
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        assert ra.panel(0)["lightgbm"].n_jobs == 3
        monkeypatch.delenv("OMP_NUM_THREADS")
        assert ra.panel(0)["lightgbm"].n_jobs is None

    def test_weights_reach_the_last_step_of_a_pipeline(self, frames):
        train, _ = frames
        x, y = train[["a", "b"]].to_numpy(), (train["target"] == 2).astype(int).to_numpy()
        weights = np.where(y == 1, 5.0, 1.0)
        piped = make_pipeline(StandardScaler(), LogisticRegression())
        ra._fit_weighted(piped, x, y, weights)
        direct = LogisticRegression().fit(
            StandardScaler().fit_transform(x), y, sample_weight=weights
        )
        assert np.allclose(piped[-1].coef_, direct.coef_)
        unweighted = LogisticRegression().fit(StandardScaler().fit_transform(x), y)
        assert not np.allclose(piped[-1].coef_, unweighted.coef_)

    def test_class_balanced_weights_are_used(self, frames, monkeypatch):
        train, holdout = frames
        seen = {}

        def record(model, x, y, sample_weight):
            seen["weights"], seen["y"] = sample_weight, y
            model.fit(x, y, sample_weight=sample_weight)

        monkeypatch.setattr(ra, "_fit_weighted", record)
        ra.panel_proba(
            train,
            holdout,
            "target",
            ["site"],
            [0, 1, 2],
            0,
            models={"tree": DecisionTreeClassifier(max_depth=2)},
        )
        from sklearn.utils.class_weight import compute_sample_weight

        assert np.allclose(seen["weights"], compute_sample_weight("balanced", seen["y"]))

    def test_a_class_the_fit_set_lacks_gets_probability_zero(self, frames):
        train, holdout = frames
        _, proba, errors = ra.panel_proba(
            train[train["target"] != 1], holdout, "target", ["site"], [0, 1, 2], 0, _fast_panel(0)
        )
        assert errors == {}
        for values in proba.values():
            assert (values[:, 1] == 0).all()
            assert np.allclose(values.sum(axis=1), 1)

    def test_a_single_class_fit_set_predicts_that_class(self, frames):
        train, holdout = frames
        _, proba, _ = ra.panel_proba(
            train[train["target"] == 2], holdout, "target", [], [0, 1, 2], 0, _fast_panel(0)
        )
        assert all((values[:, 2] == 1).all() for values in proba.values())

    def test_a_model_that_fails_is_reported_and_the_rest_kept(self, frames):
        train, holdout = frames

        class Broken:
            def fit(self, x, y, sample_weight=None):
                raise RuntimeError("no fit")

        models = {"broken": Broken(), "tree": DecisionTreeClassifier(max_depth=2)}
        _, proba, errors = ra.panel_proba(train, holdout, "target", [], [0, 1, 2], 0, models)
        assert list(proba) == ["tree"]
        # The type only: a message can quote data values, and the table is shareable.
        assert errors == {"broken": "RuntimeError"}

    def test_run_panel_scores_the_holdout_and_its_own_held_back_rows(self, frames, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train, holdout = frames
        patients = pd.Series(np.arange(len(train)) // 2, index=train.index)
        run = ra.run_panel(train, holdout, "target", ["site"], [0, 1, 2], 0, patients)
        assert set(run.holdout_proba) == set(_fast_panel(0)) == set(run.own_proba)
        assert set(run.part_holdout_proba) == set(run.own_proba)
        assert run.model_names == list(_fast_panel(0)) and run.fit_rows == len(train)
        # The 80% fits predict the holdout too, and are not the full fits.
        assert run.part_holdout_proba["tree"].shape == run.holdout_proba["tree"].shape
        assert not np.allclose(run.part_holdout_proba["tree"], run.holdout_proba["tree"])
        assert len(run.own_labels) == len(run.own_units)
        # A patient's two rows are on the same side of the split.
        scored = set(run.own_units)
        assert 0.1 < len(scored) / patients.nunique() < 0.3
        assert len(run.own_labels) == 2 * len(scored)

    def test_run_panel_halves_and_split_seed(self, frames, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train, holdout = frames
        args = (train, holdout, "target", ["site"], [0, 1, 2], 0)
        full_only = ra.run_panel(*args, own_split=False)
        assert full_only.holdout_proba and full_only.own_labels is None
        assert full_only.part_holdout_proba == {}
        first = ra.run_panel(*args, full_fit=False)
        assert first.holdout_proba == {} and first.own_proba and first.fit_rows == len(train)
        again = ra.run_panel(*args, full_fit=False, split_seed=0)
        other = ra.run_panel(*args, full_fit=False, split_seed=9)
        assert np.array_equal(first.own_labels, again.own_labels)
        assert np.array_equal(first.own_proba["tree"], again.own_proba["tree"])
        assert not np.array_equal(first.own_proba["tree"], other.own_proba["tree"])

    def test_run_panel_without_enough_rows_keeps_the_holdout_ranking(self, frames, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train, holdout = frames
        run = ra.run_panel(train.head(8), holdout, "target", [], [0, 1, 2], 0)
        assert run.own_labels is None and run.own_proba == {} == run.part_holdout_proba
        assert run.holdout_proba


class TestTabPFN:
    @pytest.fixture
    def fake_tabpfn(self, monkeypatch):
        """A stand-in for the tabpfn package that records how it is called."""
        import sys
        import types

        calls = {}

        class FakeClassifier:
            def __init__(self, **kwargs):
                calls["init"] = kwargs

            def fit(self, x, y):
                calls["fit"] = (np.asarray(x), np.asarray(y))
                self.classes_ = np.unique(y)
                return self

            def predict_proba(self, x):
                calls.setdefault("predict", []).append(np.asarray(x))
                return np.full((len(x), len(self.classes_)), 1 / len(self.classes_))

        module = types.ModuleType("tabpfn")
        module.TabPFNClassifier = FakeClassifier
        monkeypatch.setitem(sys.modules, "tabpfn", module)
        return calls

    def test_tabpfn_joins_the_panel_only_when_asked(self):
        assert "tabpfn" not in ra.panel(0)
        models = ra.panel(0, tabpfn=True)
        assert list(models)[-1] == "tabpfn" and len(models) == 17

    def test_it_gets_coded_columns_and_balanced_probabilities(self, frames, fake_tabpfn):
        train, holdout = frames
        train = train.assign(site=train["site"].map({0: "a", 1: "b", 2: "c"}))
        holdout = holdout.assign(site=holdout["site"].map({0: "a", 1: "b", 2: "new"}))
        _, proba, errors = ra.panel_proba(
            train,
            holdout,
            "target",
            ["site"],
            [0, 1, 2],
            7,
            models={"tabpfn": ra.TabPFNPanelModel(7)},
        )
        assert errors == {} and proba["tabpfn"].shape == (len(holdout), 3)
        assert fake_tabpfn["init"] == {
            "balance_probabilities": True,
            "categorical_features_indices": [4],
            "random_state": 7,
        }
        x_fit, _ = fake_tabpfn["fit"]
        # No one-hot columns: the five features, the nominal one as codes.
        assert x_fit.shape == (len(train), 5)
        assert set(np.unique(x_fit[:, 4])) == {0.0, 1.0, 2.0}
        scored = fake_tabpfn["predict"][0][:, 4]
        # A level only the scored rows hold is missing, not a code of its own.
        assert np.isnan(scored).sum() == (holdout["site"] == "new").sum()
        assert set(np.unique(scored[~np.isnan(scored)])) == {0.0, 1.0}


class TestResample:
    def test_subsample_takes_whole_patients_up_to_the_row_count(self):
        train = pd.DataFrame({"x": range(60)}, index=range(500, 560))
        patients = pd.Series(np.arange(60) // 3, index=train.index)
        part = ra.subsample_patients(train, patients, 30, 0)
        assert len(part) == 30
        assert (patients.loc[part.index].value_counts() == 3).all()
        again = ra.subsample_patients(train, patients, 30, 0)
        assert list(part.index) == list(again.index)
        assert list(part.index) != list(ra.subsample_patients(train, patients, 30, 1).index)
        # Never more rows than asked for; everything when asked for at least all.
        assert len(ra.subsample_patients(train, patients, 31, 0)) == 30
        assert ra.subsample_patients(train, patients, 60, 0) is train
        assert len(ra.subsample_patients(train, None, 17, 0)) == 17

    def test_patients_are_drawn_whole_and_copies_share_a_group(self):
        train = pd.DataFrame({"x": range(9)}, index=range(100, 109))
        patients = pd.Series(np.repeat(["p", "q", "r"], 3), index=train.index)
        frame, groups = ra.resample_training_rows(train, patients, np.random.default_rng(3))
        assert len(frame) == 9 and list(frame.index) == list(range(9))
        drawn_patient = (frame["x"] // 3).to_numpy()
        # Each row's group is its patient, so copies of a patient share one.
        assert (pd.Series(drawn_patient).groupby(groups.to_numpy()).nunique() == 1).all()
        assert pd.Series(groups.to_numpy()).groupby(drawn_patient).nunique().eq(1).all()
        # Every drawn patient brings all three of its rows, each as often as it was drawn.
        counts = frame["x"].value_counts()
        for patient in np.unique(drawn_patient):
            assert counts[[3 * patient, 3 * patient + 1, 3 * patient + 2]].nunique() == 1

    def test_same_generator_same_resample_and_rows_without_patients(self):
        train = pd.DataFrame({"x": range(50)})
        first, _ = ra.resample_training_rows(train, None, np.random.default_rng(5))
        again, groups = ra.resample_training_rows(train, None, np.random.default_rng(5))
        pd.testing.assert_frame_equal(first, again)
        assert set(first["x"]) < set(train["x"])  # some rows left out, some repeated
        assert (groups.to_numpy() == first["x"].to_numpy()).all()


class TestTables:
    @pytest.fixture
    def runs(self, frames, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train, holdout = frames
        rng = np.random.default_rng(2)
        shuffled = train.assign(target=rng.permutation(train["target"].to_numpy()))
        args = (holdout, "target", ["site"], [0, 1, 2], 0)
        return {
            ra.REAL: ra.run_panel(train, *args),
            "same": ra.run_panel(train, *args),
            "shuffled": ra.run_panel(shuffled, *args),
        }, holdout["target"].to_numpy()

    def test_point_scores_match_scikit_learn(self, runs):
        from sklearn.metrics import average_precision_score

        runs, labels = runs
        scores = ra.point_scores(runs, labels).set_index(["dataset", "panel_model"])
        proba = runs[ra.REAL].holdout_proba["tree3"]
        by_hand = np.mean([average_precision_score(labels == i, proba[:, i]) for i in range(3)])
        assert scores.loc[(ra.REAL, "tree3"), "holdout_auprc"] == pytest.approx(by_hand)
        own = runs["same"]
        by_hand = np.mean(
            [
                average_precision_score(own.own_labels == i, own.own_proba["tree"][:, i])
                for i in range(3)
            ]
        )
        assert scores.loc[("same", "tree"), "own_auprc"] == pytest.approx(by_hand)

    def test_same_training_rows_agree_fully_and_shuffled_labels_do_not(self, runs):
        runs, labels = runs
        units = np.arange(len(labels))
        scores = ra.point_scores(runs, labels)
        draws = ra.bootstrap_agreement(runs, labels, units, 50, 0)
        table = ra.agreement_table(scores, draws).set_index(["dataset", "comparison"])
        assert ra.REAL not in table.index.get_level_values(0)
        same = table.loc[("same", ra.TSTR)]
        assert same["kendall_tau"] == 1 and same["ranking_agreement"] == 1
        assert same["selection_regret"] == 0 and same["mean_gap_to_real"] == 0
        assert same["kendall_tau_low"] == 1 == same["kendall_tau_high"]
        assert np.isnan(same["optimism"])
        assert table.loc[("shuffled", ra.TSTR), "mean_gap_to_real"] < -0.1
        assert table.loc[("shuffled", ra.TSTR), "selection_regret"] >= 0
        own = table.loc[("same", ra.SYNTHETIC_ONLY)]
        assert own["kendall_tau_low"] <= own["kendall_tau"] <= own["kendall_tau_high"]
        assert np.isfinite(own["optimism"])

    def test_each_ranking_is_compared_with_a_real_ranking_fitted_on_as_many_rows(self, runs):
        runs, labels = runs
        scores = ra.point_scores(runs, labels)
        wide = scores.set_index(["dataset", "panel_model"])
        table = ra.agreement_table(scores).set_index(["dataset", "comparison"])
        real, shuffled = wide.loc[ra.REAL], wide.loc["shuffled"]
        # TSTR: full fits on both sides. Synthetic only: 80% fits on both sides.
        for comparison, column, reference in (
            (ra.TSTR, "holdout_auprc", "holdout_auprc"),
            (ra.SYNTHETIC_ONLY, "own_auprc", "part_holdout_auprc"),
        ):
            expected = ra.agreement(real[reference].to_numpy(), shuffled[column].to_numpy())
            row = table.loc[("shuffled", comparison)]
            for measure in ra.MEASURES:
                assert row[measure] == pytest.approx(expected[measure], nan_ok=True)
            assert row["mean_gap_to_real"] == pytest.approx(
                (shuffled[reference] - real[reference]).mean()
            )
        # Optimism: the same 80% fits on their own held-back rows and on the holdout.
        assert table.loc[("shuffled", ra.SYNTHETIC_ONLY), "optimism"] == pytest.approx(
            (shuffled["own_auprc"] - shuffled["part_holdout_auprc"]).mean()
        )
        assert table["size_matched"].all()
        assert (table["fit_rows"] == 400).all() and (table["reference_fit_rows"] == 400).all()

    def test_a_dataset_of_another_size_is_marked(self, runs):
        runs, labels = runs
        scores = ra.point_scores(runs, labels)
        scores.loc[scores["dataset"] == "shuffled", "fit_rows"] = 300
        table = ra.agreement_table(scores).set_index(["dataset", "comparison"])
        assert not table.loc[("shuffled", ra.TSTR), "size_matched"]
        assert table.loc[("same", ra.TSTR), "size_matched"]
        assert not ra.agreement_table(scores, reference_rows=500)["size_matched"].any()
        # Datasets with more rows than there are real rows can never be matched,
        # even though they have the reference number of rows.
        scores["fit_rows"] = scores["fit_rows"].where(scores["dataset"] == ra.REAL, 500)
        larger = ra.agreement_table(scores, reference_rows=500, real_rows_available=400)
        assert not larger["size_matched"].any()
        assert ra.agreement_table(scores, reference_rows=500, real_rows_available=500)[
            "size_matched"
        ].all()

    def test_bootstrap_is_reproducible_and_shares_the_holdout_resamples(self, runs):
        runs, labels = runs
        units = np.arange(len(labels)) // 2
        first = ra.bootstrap_agreement(runs, labels, units, 30, 4)
        again = ra.bootstrap_agreement(runs, labels, units, 30, 4)
        for key, measures in first.items():
            for measure, values in measures.items():
                assert np.array_equal(values, again[key][measure], equal_nan=True)
        # The reference and a dataset with the same fits see the same resampled rows.
        assert (first["same", ra.TSTR]["kendall_tau"] == 1).all()
        # Leaving a dataset out does not move another dataset's draws.
        fewer = ra.bootstrap_agreement(
            {k: v for k, v in runs.items() if k != "same"}, labels, units, 30, 4
        )
        assert np.array_equal(
            fewer["shuffled", ra.TSTR]["spearman_rho"],
            first["shuffled", ra.TSTR]["spearman_rho"],
            equal_nan=True,
        )

    def test_no_draws_without_bootstrap_or_reference(self, runs):
        runs, labels = runs
        units = np.arange(len(labels))
        assert ra.bootstrap_agreement(runs, labels, units, 0, 0) == {}
        assert ra.bootstrap_agreement({"same": runs["same"]}, labels, units, 10, 0) == {}
        table = ra.agreement_table(ra.point_scores(runs, labels))
        assert table["kendall_tau_low"].isna().all()
        assert ra.agreement_table(ra.point_scores({"same": runs["same"]}, labels)).empty

    def test_ceiling_and_baseline_checks(self):
        table = pd.DataFrame(
            [
                {"dataset": f"{ra.RESAMPLE_PREFIX}0", "comparison": ra.TSTR, "kendall_tau": 0.8},
                {"dataset": f"{ra.RESAMPLE_PREFIX}1", "comparison": ra.TSTR, "kendall_tau": 0.6},
                {"dataset": f"{ra.RESAMPLE_PREFIX}2", "comparison": ra.TSTR, "kendall_tau": 0.9},
                {"dataset": "baseline_train_copy", "comparison": ra.TSTR, "kendall_tau": 0.95},
                {"dataset": "baseline_marginals", "comparison": ra.TSTR, "kendall_tau": 0.7},
                {"dataset": "ctgan", "comparison": ra.TSTR, "kendall_tau": 0.1},
            ]
        )
        for measure in ra.MEASURES[1:]:
            table[measure] = np.nan
        ceiling = ra.ceiling_table(table)
        row = ceiling.set_index(["comparison", "measure"]).loc[(ra.TSTR, "kendall_tau")]
        assert (row["n_resamples"], row["median"], row["min"], row["max"]) == (3, 0.8, 0.6, 0.9)
        checks = pd.DataFrame(ra.baseline_checks({"agreement": table, "ceiling": ceiling}))
        status = checks.set_index("model")["status"].to_dict()
        # The copy reaches the ceiling's lowest value; these marginals are above it.
        assert status == {"baseline_train_copy": "pass", "baseline_marginals": "warn"}
        assert (checks["limit"] == 0.6).all()
        assert ra.baseline_checks({"agreement": table, "ceiling": pd.DataFrame()}) == []
        assert ra.baseline_checks({}) == []
        # With intervals, a baseline warns only when its whole interval is on the wrong side.
        table["kendall_tau_low"], table["kendall_tau_high"] = 0.3, 0.75
        table.loc[table["dataset"] == "baseline_train_copy", "kendall_tau"] = 0.5
        noisy = pd.DataFrame(ra.baseline_checks({"agreement": table, "ceiling": ceiling}))
        assert set(noisy["status"]) == {"pass"}
        table["kendall_tau_low"], table["kendall_tau_high"] = 0.65, 0.75
        table.loc[table["dataset"] == "baseline_train_copy", "kendall_tau_high"] = 0.55
        clear = pd.DataFrame(ra.baseline_checks({"agreement": table, "ceiling": ceiling}))
        assert set(clear["status"]) == {"warn"}
        assert "95% interval" in clear["detail"].iloc[0]

    def test_a_model_that_failed_anywhere_is_left_out_everywhere(self, runs):
        runs, labels = runs
        del runs["shuffled"].own_proba["tree"]
        runs["shuffled"].errors = {ra.SYNTHETIC_ONLY: {"tree": "ValueError"}}
        assert ra.drop_failed_models(runs) == ["tree"]
        for run in runs.values():
            for proba in (run.holdout_proba, run.part_holdout_proba, run.own_proba):
                assert "tree" not in proba and len(proba) == 3
        scores = ra.point_scores(runs, labels)
        tree = scores[scores["panel_model"] == "tree"]
        assert tree[["holdout_auprc", "own_auprc"]].isna().all().all()
        assert tree.set_index("dataset")["error"].to_dict() == {
            ra.REAL: "",
            "same": "",
            "shuffled": "synthetic_only: ValueError",
        }
        # Every dataset is compared on the same three models.
        assert (ra.agreement_table(scores)["n_models"] == 3).all()
        assert ra.drop_failed_models({"same": runs["same"]}) == []


class TestRun:
    @pytest.fixture
    def dataset(self, make_dataset, frames):
        train, holdout = frames
        dataset = make_dataset(df=pd.concat([train, holdout]), nominal_columns=["site"])
        dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
        return dataset

    def test_tables_for_every_dataset_and_the_ceiling(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train = dataset.train_imputed_df
        shuffled = train.assign(target=train["target"].sample(frac=1, random_state=0).to_numpy())
        result = ra.run_ranking_agreement(
            {"baseline_train_copy": train.reset_index(drop=True), "shuffled": shuffled},
            dataset,
            RankingAgreementConfig(ceiling_resamples=2),
            20,
            0,
        )
        table, models, ceiling = result["agreement"], result["models"], result["ceiling"]
        assert set(table["dataset"]) == {
            "baseline_train_copy",
            "shuffled",
            f"{ra.RESAMPLE_PREFIX}0",
            f"{ra.RESAMPLE_PREFIX}1",
            f"{ra.RESPLIT_PREFIX}0",
            f"{ra.RESPLIT_PREFIX}1",
        }
        assert set(table["comparison"]) == set(ra.COMPARISONS)
        # A resample is the TSTR ceiling, a re-split the synthetic-only ceiling.
        by_kind = table.groupby(table["dataset"].str.rsplit("_", n=1).str[0])["comparison"].agg(set)
        assert by_kind["real_resample"] == {ra.TSTR}
        assert by_kind["real_resplit"] == {ra.SYNTHETIC_ONLY}
        assert set(ceiling["comparison"]) == set(ra.COMPARISONS)
        # Each re-split holds back other patients than the reference split.
        own = models[models["dataset"].str.startswith(ra.RESPLIT_PREFIX)]
        assert own.groupby("panel_model")["own_auprc"].nunique().gt(1).any()
        assert set(models["dataset"]) == set(table["dataset"]) | {ra.REAL}
        assert set(models["panel_model"]) == set(_fast_panel(0))
        assert (ceiling["n_resamples"] == 2).all()
        copy = table[(table["dataset"] == "baseline_train_copy") & (table["comparison"] == ra.TSTR)]
        assert copy["kendall_tau"].iloc[0] == 1

    def test_smaller_datasets_get_a_smaller_real_reference(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train = dataset.train_imputed_df
        half = train.sample(200, random_state=0)
        result = ra.run_ranking_agreement(
            {"half": half, "full": train},
            dataset,
            RankingAgreementConfig(ceiling_resamples=1),
            0,
            0,
            reference_rows=200,
        )
        table = result["agreement"].set_index(["dataset", "comparison"])
        assert (table["reference_fit_rows"] == 200).all()
        assert table.loc[("half", ra.TSTR), "size_matched"]
        assert not table.loc[("full", ra.TSTR), "size_matched"]
        assert table.loc[(f"{ra.RESAMPLE_PREFIX}0", ra.TSTR), "size_matched"]

    def test_nothing_to_compare_gives_empty_tables_not_an_error(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        result = ra.run_ranking_agreement(
            {}, dataset, RankingAgreementConfig(ceiling_resamples=0), 10, 0
        )
        assert result["agreement"].empty and result["ceiling"].empty
        assert set(result["models"]["dataset"]) == {ra.REAL}
        assert ra.baseline_checks(result) == []

    def test_a_dataset_short_of_a_column_costs_only_itself(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train = dataset.train_imputed_df
        result = ra.run_ranking_agreement(
            {"sound": train, "short_of_a_column": train.drop(columns="d")},
            dataset,
            RankingAgreementConfig(ceiling_resamples=1),
            0,
            0,
        )
        assert "sound" in set(result["agreement"]["dataset"])
        assert "short_of_a_column" not in set(result["agreement"]["dataset"])
        assert "short_of_a_column" not in set(result["models"]["dataset"])

    def test_off_or_without_what_it_needs(self, dataset):
        off = RankingAgreementConfig(enabled=False)
        assert ra.run_ranking_agreement({}, dataset, off, 10, 0) == {}
        dataset.test_imputed_df = None
        assert ra.run_ranking_agreement({}, dataset, RankingAgreementConfig(), 10, 0) == {}

    def test_same_seed_same_tables(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        datasets = {"copy": dataset.train_imputed_df}
        cfg = RankingAgreementConfig(ceiling_resamples=1)
        first = ra.run_ranking_agreement(datasets, dataset, cfg, 10, 3)
        again = ra.run_ranking_agreement(datasets, dataset, cfg, 10, 3)
        for key in ("agreement", "models", "ceiling"):
            pd.testing.assert_frame_equal(first[key], again[key])
