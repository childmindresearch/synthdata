"""Feature-importance agreement (synthdata.evaluation.feature_importance)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.inspection import permutation_importance as sklearn_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from synthdata.config import RankingAgreementConfig
from synthdata.evaluation import feature_importance as fi
from synthdata.evaluation import ranking_agreement as ra
from synthdata.evaluation.tstr import _encode, _encode_with_owners


def _fast_panel(seed, tabpfn=False):
    """Three quick models standing in for the panel in tests of the plumbing."""
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
        "tree3": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=seed),
    }


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    n = 900
    x = rng.normal(size=(n, 5))
    df = pd.DataFrame(x, columns=["a", "b", "c", "d", "e"])
    df["site"] = rng.integers(0, 3, n)
    signal = 1.5 * x[:, 0] + 0.7 * x[:, 1] + 1.0 * (df["site"] == 2)
    df["target"] = np.digitize(signal + rng.normal(scale=0.5, size=n), [-0.4, 0.9])
    return df.iloc[:600], df.iloc[600:]


def _by_definition(first, second, persistence, depth=4000):
    """Rank-biased overlap summed depth by depth (Webber et al. 2010, eq. 3);
    beyond the list length two lists of the same items agree in full."""
    n = len(first)
    total = 0.0
    for d in range(1, depth + 1):
        shared = len(set(first[:d]) & set(second[:d])) / min(d, n)
        total += persistence ** (d - 1) * shared
    return (1 - persistence) * total


class TestMeasures:
    def test_rank_biased_overlap_matches_the_definition(self):
        rng = np.random.default_rng(1)
        for n in (1, 2, 7, 40):
            for persistence in (0.9, 0.5):
                first, second = rng.permutation(n), rng.permutation(n)
                assert fi.rank_biased_overlap(first, second, persistence) == pytest.approx(
                    _by_definition(list(first), list(second), persistence), abs=1e-12
                )

    @pytest.mark.parametrize(
        ("first", "second", "persistence", "expected"),
        [
            # `RankingSimilarity(first, second).rbo_ext(p)` of the PyPI package
            # rbo 0.1.3: the extrapolated overlap of Webber et al. (eq. 32).
            ([0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 3, 7, 2, 6, 5, 4], 0.9, 0.8143779857142858),
            ([0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 3, 7, 2, 6, 5, 4], 0.5, 0.43013392857142857),
            ([3, 0, 4, 1, 2], [4, 2, 0, 1, 3], 0.9, 0.764775),
        ],
    )
    def test_rank_biased_overlap_matches_the_reference_package(
        self, first, second, persistence, expected
    ):
        value = fi.rank_biased_overlap(np.array(first), np.array(second), persistence)
        assert value == pytest.approx(expected, abs=1e-12)

    def test_same_and_unrelated_lists(self):
        order = np.random.default_rng(0).permutation(300)
        assert fi.rank_biased_overlap(order, order) == pytest.approx(1.0)
        assert np.isnan(fi.rank_biased_overlap(order[:0], order[:0]))
        # The first ten places carry 86% of the weight (Webber et al., p = 0.9).
        swapped_tail = np.concatenate([order[:10], order[10:][::-1]])
        assert fi.rank_biased_overlap(order, swapped_tail) > 0.85
        chance = fi.chance_level(300, 0)
        assert chance["rank_biased_overlap"] < 0.06
        assert chance["top10_overlap"] == pytest.approx(10 / 300, abs=0.02)

    def test_ties_are_broken_at_random_not_by_position(self):
        zeros = np.zeros(200)
        values = [
            fi.compare(zeros, zeros, np.random.default_rng(i))["rank_biased_overlap"]
            for i in range(20)
        ]
        # Two lists of nothing but ties carry no agreement.
        assert np.mean(values) < 0.15
        first = fi.ranking(np.array([0.0, 3.0, 0.0, 1.0]), np.random.default_rng(0))
        assert list(first[:2]) == [1, 3]

    def test_compare_top_k(self):
        rng = np.random.default_rng(0)
        first = np.arange(30, 0, -1.0)
        second = first.copy()
        second[[0, 29]] = second[[29, 0]]  # the best feature becomes the worst
        out = fi.compare(first, second, rng)
        assert out["top10_overlap"] == pytest.approx(0.9)
        assert out["top20_overlap"] == pytest.approx(0.95)
        # With no more features than k every list holds the same top k.
        short = fi.compare(first[:15], second[:15], rng)
        assert not np.isnan(short["top10_overlap"]) and np.isnan(short["top20_overlap"])

    def test_consensus_scales_each_model_and_ignores_negative_importances(self):
        importance = {
            "m1": np.array([0.2, 0.2, -0.1]),
            "m2": np.array([0.0, 0.03, 0.01]),
            "dead": np.array([-0.1, 0.0, 0.0]),
        }
        np.testing.assert_allclose(
            fi.consensus(importance, ["m1", "m2"]), [0.25, 0.625, 0.125], atol=1e-12
        )
        np.testing.assert_allclose(
            fi.consensus(importance, ["m1", "dead"]), [0.25, 0.25, 0.0], atol=1e-12
        )


class TestEncoding:
    def test_owners_name_the_source_column_of_every_encoded_column(self, frames):
        train, holdout = frames
        features = [c for c in train.columns if c != "target"]
        x_train, x_holdout, owners = _encode_with_owners(
            train[features], holdout[features], ["site"]
        )
        assert len(owners) == x_train.shape[1] == x_holdout.shape[1]
        assert owners.count("site") == train["site"].nunique()
        assert [o for o in owners if o != "site"] == ["a", "b", "c", "d", "e"]
        plain_train, plain_holdout = _encode(train[features], holdout[features], ["site"])
        pd.testing.assert_frame_equal(x_train, plain_train)
        pd.testing.assert_frame_equal(x_holdout, plain_holdout)


class TestPermutationImportance:
    def test_matches_scikit_learn_on_numeric_features(self, frames):
        train, holdout = frames
        features = ["a", "b", "c", "d", "e"]
        model = LogisticRegression(max_iter=300).fit(
            train[features].to_numpy(),
            train["target"],
            sample_weight=compute_sample_weight("balanced", train["target"]),
        )
        x, y = holdout[features].to_numpy(), holdout["target"].to_numpy()
        weights = compute_sample_weight("balanced", y)

        def scorer(estimator, matrix, labels):
            proba = estimator.predict_proba(matrix)
            return average_precision_score(
                label_binarize(labels, classes=[0, 1, 2]),
                proba,
                average="macro",
                sample_weight=weights,
            )

        repeats = 400
        reference = sklearn_importance(
            model, x, y, scoring=scorer, n_repeats=repeats, random_state=0
        )
        orders = fi.shuffle_orders(len(x), repeats, 0)
        drops, base = fi.permutation_importance(
            model.predict_proba, x, y, [np.array([i]) for i in range(5)], orders
        )
        assert base == pytest.approx(scorer(model, x, y))
        # Other row orders, the same quantity: equal within the shuffle noise.
        error = np.sqrt(
            reference.importances_std**2 / repeats + drops.std(axis=1, ddof=1) ** 2 / repeats
        )
        assert np.all(np.abs(drops.mean(axis=1) - reference.importances_mean) < 4 * error + 1e-9)
        assert drops.mean(axis=1)[0] > 0.1 and abs(drops.mean(axis=1)[4]) < 0.01

    def test_one_shuffle_by_hand_and_the_matrix_is_left_as_it_was(self, frames):
        train, holdout = frames
        features = ["a", "b"]
        model = LogisticRegression(max_iter=300).fit(train[features].to_numpy(), train["target"])
        x, y = holdout[features].to_numpy(), holdout["target"].to_numpy()
        before = x.copy()
        orders = fi.shuffle_orders(len(x), 3, 5)
        calls = []

        def predict(matrix):
            calls.append(len(matrix))
            return model.predict_proba(matrix)

        drops, base = fi.permutation_importance(
            predict, x, y, [np.array([0]), np.array([1]), np.array([0, 1])], orders
        )
        np.testing.assert_array_equal(x, before)
        weights = compute_sample_weight("balanced", y)

        def score(matrix):
            return average_precision_score(
                label_binarize(y, classes=[0, 1, 2]),
                model.predict_proba(matrix),
                average="macro",
                sample_weight=weights,
            )

        shuffled = x.copy()
        shuffled[:, 1] = x[orders[2], 1]
        assert drops[1, 2] == pytest.approx(score(x) - score(shuffled))
        both = x[orders[0]]  # a feature of two columns moves them together
        assert drops[2, 0] == pytest.approx(score(x) - score(both))
        # Stacked predictions: far fewer calls than features x shuffles.
        assert len(calls) < 9

    def test_shuffles_depend_on_the_seed_and_size_only(self):
        np.testing.assert_array_equal(fi.shuffle_orders(50, 3, 1), fi.shuffle_orders(50, 3, 1))
        assert not np.array_equal(fi.shuffle_orders(50, 3, 1), fi.shuffle_orders(50, 3, 2))
        assert sorted(fi.shuffle_orders(50, 1, 0)[0]) == list(range(50))


class TestPanel:
    def test_a_nominal_feature_is_one_feature_and_signal_ranks_first(self, frames):
        train, holdout = frames
        run = fi.panel_importance(
            train, holdout, "target", ["site"], [0, 1, 2], 0, 5, models=_fast_panel(0)
        )
        assert run.features == ["a", "b", "c", "d", "e", "site"]
        assert not run.errors and run.fit_rows == len(train)
        for name in _fast_panel(0):
            assert len(run.importance[name]) == 6
            assert int(np.argmax(run.importance[name])) == 0
            assert (run.standard_error[name] >= 0).all()
            assert 0 < run.base_score[name] <= 1
        top = np.argsort(-fi.consensus(run.importance, list(run.importance)))[:3]
        assert set(top) == {0, 1, 5}

    def test_class_balanced_weights_are_used(self, frames, monkeypatch):
        train, holdout = frames
        seen = []
        original = ra._fit_weighted

        def spy(model, x, y, sample_weight):
            seen.append((y.copy(), sample_weight.copy()))
            return original(model, x, y, sample_weight)

        monkeypatch.setattr(ra, "_fit_weighted", spy)
        fi.panel_importance(
            train, holdout, "target", ["site"], [0, 1, 2], 0, 1, models=_fast_panel(0)
        )
        assert len(seen) == 3
        for y, weight in seen:
            np.testing.assert_allclose(weight, compute_sample_weight("balanced", y))

    def test_a_model_that_fails_is_reported_and_the_rest_kept(self, frames):
        train, holdout = frames

        class Broken(DecisionTreeClassifier):
            def fit(self, *args, **kwargs):
                raise RuntimeError("no fit")

        models = {**_fast_panel(0), "broken": Broken()}
        run = fi.panel_importance(
            train, holdout, "target", ["site"], [0, 1, 2], 0, 2, models=models
        )
        assert run.errors == {"broken": "RuntimeError"}
        assert set(run.importance) == set(_fast_panel(0))

    def test_single_class_fit_rows_and_models_that_take_codes(self, frames):
        train, holdout = frames
        one = train[train["target"] == 1]
        run = fi.panel_importance(one, holdout, "target", ["site"], [0, 1, 2], 0, 2, _fast_panel(0))
        # The rows fail, not the models: no model is blamed for it.
        assert run.failed and not run.errors and not run.importance
        coded = DecisionTreeClassifier()
        coded.takes_codes = True
        run = fi.panel_importance(
            train, holdout, "target", ["site"], [0, 1, 2], 0, 1, models={"coded": coded}
        )
        assert not run.importance and not run.errors

    def test_a_class_the_fit_rows_lack_gets_probability_zero(self, frames):
        train, holdout = frames
        two = train[train["target"] != 2]
        run = fi.panel_importance(two, holdout, "target", ["site"], [0, 1, 2], 0, 2, _fast_panel(0))
        assert not run.errors
        assert all(np.isfinite(v).all() for v in run.importance.values())


class TestHalfSplit:
    def test_halves_share_no_patient_and_cover_every_row(self):
        frame = pd.DataFrame({"x": range(60)})
        patients = pd.Series(np.repeat(np.arange(20), 3), index=frame.index)
        first, second = fi.half_split(frame, patients, np.random.default_rng(0))
        assert not set(patients[first.index]) & set(patients[second.index])
        assert sorted([*first.index, *second.index]) == list(range(60))
        assert len(first) == len(second) == 30
        again, _ = fi.half_split(frame, patients, np.random.default_rng(0))
        other, _ = fi.half_split(frame, patients, np.random.default_rng(1))
        assert list(again.index) == list(first.index) and list(other.index) != list(first.index)

    def test_rows_without_patient_ids_are_their_own_patients(self):
        frame = pd.DataFrame({"x": range(11)})
        first, second = fi.half_split(frame, None, np.random.default_rng(0))
        assert (len(first), len(second)) == (5, 6)


def _run(features, importance, fit_rows=100):
    return fi.ImportanceRun(
        features=features,
        importance={m: np.asarray(v, dtype=float) for m, v in importance.items()},
        standard_error={m: np.zeros(len(v)) for m, v in importance.items()},
        base_score=dict.fromkeys(importance, 0.5),
        fit_rows=fit_rows,
    )


class TestTables:
    @pytest.fixture
    def runs(self):
        rng = np.random.default_rng(0)
        features = [f"f{i}" for i in range(40)]
        truth = np.sort(rng.exponential(size=40))[::-1]

        def noisy(scale):
            return {m: truth + rng.normal(scale=scale, size=40) for m in ("m1", "m2", "m3")}

        return {
            "real_half_0_a": _run(features, noisy(0.05)),
            "real_half_0_b": _run(features, noisy(0.05)),
            "real_half_1_a": _run(features, noisy(0.05)),
            "real_half_1_b": _run(features, noisy(0.05)),
            "baseline_train_copy": _run(features, noisy(0.05)),
            "baseline_marginals": _run(
                features, {m: rng.normal(scale=0.01, size=40) for m in ("m1", "m2", "m3")}
            ),
        }

    def test_rows_scopes_and_ceiling(self, runs):
        models = ["m1", "m2", "m3"]
        table, ceiling = fi.agreement_tables(runs, 2, models, 0)
        assert list(table["dataset"].unique()) == [
            "real_half_split_0",
            "real_half_split_1",
            "baseline_train_copy",
            "baseline_marginals",
        ]
        assert list(table["scope"].unique()) == [fi.CONSENSUS, fi.SINGLE_MODEL_MEAN, *models]
        by = table.set_index(["dataset", "scope"])
        # A split is one comparison, a dataset is compared with all four halves.
        assert by.loc[("real_half_split_0", fi.CONSENSUS), "n_comparisons"] == 1
        assert by.loc[("baseline_train_copy", fi.CONSENSUS), "n_comparisons"] == 4
        assert by.loc[("baseline_train_copy", fi.CONSENSUS), "rank_biased_overlap_sd"] >= 0
        # The single-model mean is the mean of the model rows.
        for measure in fi.MEASURES:
            assert by.loc[("baseline_train_copy", fi.SINGLE_MODEL_MEAN), measure] == pytest.approx(
                np.mean([by.loc[("baseline_train_copy", m), measure] for m in models])
            )
        # By hand: the consensus value of one dataset against one half.
        direct = fi.compare(
            fi.consensus(runs["real_half_0_a"].importance, models),
            fi.consensus(runs["real_half_0_b"].importance, models),
            fi._tie_rng(0, "real_half_0_a|real_half_0_b", fi.CONSENSUS),
        )
        assert by.loc[("real_half_split_0", fi.CONSENSUS), "rank_biased_overlap"] == pytest.approx(
            direct["rank_biased_overlap"]
        )
        assert set(ceiling["scope"]) == {fi.CONSENSUS, fi.SINGLE_MODEL_MEAN}
        row = ceiling[
            (ceiling["scope"] == fi.CONSENSUS) & (ceiling["measure"] == "rank_biased_overlap")
        ].iloc[0]
        splits = [
            by.loc[(f"real_half_split_{k}", fi.CONSENSUS), "rank_biased_overlap"] for k in (0, 1)
        ]
        assert row["mean"] == pytest.approx(np.mean(splits))
        assert row["min"] == pytest.approx(min(splits)) and row["max"] == pytest.approx(max(splits))
        assert row["n_splits"] == 2 and 0 < row["chance"] < row["min"]
        # The copy sits with the real halves, the marginals near chance.
        assert by.loc[("baseline_train_copy", fi.CONSENSUS), "rank_biased_overlap"] > 0.6
        assert by.loc[("baseline_marginals", fi.CONSENSUS), "rank_biased_overlap"] < 0.4

    def test_between_models_and_size_flag(self, runs):
        models = ["m1", "m2", "m3"]
        table, _ = fi.agreement_tables(runs, 2, models, 0, {"baseline_marginals": False})
        by = table.set_index(["dataset", "scope"])
        assert by.loc[("baseline_train_copy", fi.CONSENSUS), "size_matched"]
        assert not by.loc[("baseline_marginals", fi.CONSENSUS), "size_matched"]
        spread = fi.between_models(runs["baseline_train_copy"], models, 0, "baseline_train_copy")
        assert by.loc[("baseline_train_copy", "m1"), "between_models"] == pytest.approx(spread)
        same = _run(["a", "b", "c"], {"m1": [3, 2, 1], "m2": [3, 2, 1]})
        assert fi.between_models(same, ["m1", "m2"], 0, "x") == pytest.approx(1.0)
        assert np.isnan(fi.between_models(same, ["m1"], 0, "x"))

    def test_a_split_missing_a_half_is_not_a_ceiling(self, runs):
        del runs["real_half_1_b"]
        table, ceiling = fi.agreement_tables(runs, 2, ["m1", "m2", "m3"], 0)
        assert "real_half_split_1" not in set(table["dataset"])
        # A later split keeps its number: its row names the halves it compares.
        full = dict(runs)
        full["real_half_2_a"], full["real_half_2_b"] = runs["real_half_0_b"], runs["real_half_0_a"]
        kept, _ = fi.agreement_tables(full, 3, ["m1", "m2", "m3"], 0)
        assert [d for d in kept["dataset"].unique() if d.startswith(fi.SPLIT_PREFIX)] == [
            "real_half_split_0",
            "real_half_split_2",
        ]
        by = kept.set_index(["dataset", "scope"])
        direct = fi.compare(
            fi.consensus(full["real_half_2_a"].importance, ["m1", "m2", "m3"]),
            fi.consensus(full["real_half_2_b"].importance, ["m1", "m2", "m3"]),
            fi._tie_rng(0, "real_half_2_a|real_half_2_b", fi.CONSENSUS),
        )
        assert by.loc[("real_half_split_2", fi.CONSENSUS), "rank_biased_overlap"] == pytest.approx(
            direct["rank_biased_overlap"]
        )
        assert (ceiling["n_splits"] == 1).all()
        copy = table[table["dataset"] == "baseline_train_copy"]
        assert (copy["n_comparisons"] == 2).all()

    def test_importance_table_names_features_and_adds_the_consensus(self, runs):
        models = ["m1", "m2", "m3"]
        table = fi.importance_table(runs, models)
        assert list(table.columns) == [
            "dataset", "model", "feature", "importance", "standard_error"
        ]  # fmt: skip
        assert len(table) == len(runs) * 4 * 40
        part = table[(table["dataset"] == "baseline_train_copy") & (table["model"] == fi.CONSENSUS)]
        np.testing.assert_allclose(
            part["importance"], fi.consensus(runs["baseline_train_copy"].importance, models)
        )
        assert part["standard_error"].isna().all()

    def test_baseline_checks(self, runs):
        table, ceiling = fi.agreement_tables(runs, 2, ["m1", "m2", "m3"], 0)
        rows = fi.baseline_checks({"agreement": table, "ceiling": ceiling})
        by_check = {row["check"]: row for row in rows}
        assert set(by_check) == {
            "feature_importance_copy_at_ceiling",
            "feature_importance_marginals_below_ceiling",
        }
        assert by_check["feature_importance_marginals_below_ceiling"]["status"] == "pass"
        limit = by_check["feature_importance_copy_at_ceiling"]["limit"]
        assert limit == pytest.approx(
            ceiling.loc[
                (ceiling["scope"] == fi.CONSENSUS) & (ceiling["measure"] == "rank_biased_overlap"),
                "min",
            ].iloc[0]
        )
        # Marginals that agree as well as real data fail their check.
        swapped = dict(runs)
        swapped["baseline_marginals"] = runs["real_half_0_a"]
        table, ceiling = fi.agreement_tables(swapped, 2, ["m1", "m2", "m3"], 0)
        rows = fi.baseline_checks({"agreement": table, "ceiling": ceiling})
        failed = [r for r in rows if r["check"] == "feature_importance_marginals_below_ceiling"]
        assert failed[0]["status"] != "pass"
        assert "0." in failed[0]["detail"] and "over the real halves" in failed[0]["detail"]
        assert fi.separates_marginals(table, ceiling) is False
        table, ceiling = fi.agreement_tables(runs, 2, ["m1", "m2", "m3"], 0)
        assert fi.separates_marginals(table, ceiling) is True
        without = table[table["dataset"] != "baseline_marginals"]
        assert fi.separates_marginals(without, ceiling) is None
        assert fi.separates_marginals(None, ceiling) is None
        assert fi.baseline_checks({}) == []


class TestRun:
    @pytest.fixture
    def dataset(self, make_dataset, frames):
        train, holdout = frames
        dataset = make_dataset(df=pd.concat([train, holdout]), nominal_columns=["site"])
        dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
        return dataset

    def test_tables_for_every_dataset(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train = dataset.train_imputed_df
        shuffled = train.assign(target=train["target"].sample(frac=1, random_state=0).to_numpy())
        cfg = RankingAgreementConfig(importance_splits=2, importance_repeats=2)
        result = fi.run_feature_importance(
            {"baseline_train_copy": train.reset_index(drop=True), "shuffled": shuffled},
            dataset,
            cfg,
            0,
        )
        table, ceiling, importance = result["agreement"], result["ceiling"], result["importance"]
        assert set(table["dataset"]) == {
            "baseline_train_copy", "shuffled", "real_half_split_0", "real_half_split_1"
        }  # fmt: skip
        assert set(importance["dataset"]) == {
            "baseline_train_copy", "shuffled",
            "real_half_0_a", "real_half_0_b", "real_half_1_a", "real_half_1_b",
        }  # fmt: skip
        assert set(importance["feature"]) == set(train.columns) - {"target"}
        assert (ceiling["n_splits"] == 2).all()
        by = table.set_index(["dataset", "scope"])
        # Every fit is on half the real rows; the pieces are as large as a half.
        half = len(train) / 2
        assert (table["fit_rows"].sub(half).abs() <= 1).all()
        assert table["size_matched"].all()
        copy = by.loc[("baseline_train_copy", fi.CONSENSUS), "rank_biased_overlap"]
        noise = by.loc[("shuffled", fi.CONSENSUS), "rank_biased_overlap"]
        assert copy > noise

    def test_a_dataset_smaller_than_a_half_is_marked(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train = dataset.train_imputed_df
        cfg = RankingAgreementConfig(importance_splits=1, importance_repeats=1)
        result = fi.run_feature_importance({"small": train.iloc[:120]}, dataset, cfg, 0)
        row = result["agreement"].set_index(["dataset", "scope"]).loc[("small", fi.CONSENSUS)]
        assert not row["size_matched"] and row["fit_rows"] == 120

    def test_reference_rows_cut_the_real_rows_first(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train = dataset.train_imputed_df
        cfg = RankingAgreementConfig(importance_splits=1, importance_repeats=1)
        result = fi.run_feature_importance({"copy": train}, dataset, cfg, 0, reference_rows=200)
        assert (result["agreement"]["fit_rows"] == 100).all()

    def test_a_model_that_failed_anywhere_is_left_out_everywhere(self, dataset, monkeypatch):
        class Picky(DecisionTreeClassifier):
            def fit(self, x, y, sample_weight=None):
                if len(np.unique(y)) < 3:
                    raise RuntimeError("needs three classes")
                return super().fit(x, y, sample_weight=sample_weight)

        monkeypatch.setattr(
            ra, "panel", lambda seed, tabpfn=False: {**_fast_panel(seed), "picky": Picky()}
        )
        train = dataset.train_imputed_df
        cfg = RankingAgreementConfig(importance_splits=1, importance_repeats=1)
        result = fi.run_feature_importance(
            {"full": train, "two_classes": train[train["target"] != 2]}, dataset, cfg, 0
        )
        assert "picky" not in set(result["agreement"]["scope"])
        assert "picky" not in set(result["importance"]["model"])
        assert set(result["agreement"]["dataset"]) >= {"full", "two_classes"}

    def test_a_dataset_that_cannot_be_used_costs_only_itself(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        train = dataset.train_imputed_df
        cfg = RankingAgreementConfig(importance_splits=1, importance_repeats=1)
        result = fi.run_feature_importance(
            {
                "sound": train,
                "one_class": train.assign(target=0),
                "short_of_a_column": train.drop(columns="e"),
            },
            dataset,
            cfg,
            0,
        )
        assert set(result["agreement"]["dataset"]) == {"sound", "real_half_split_0"}
        # No panel model is dropped because of the unusable datasets.
        assert set(_fast_panel(0)) <= set(result["agreement"]["scope"])

    def test_off_or_without_what_it_needs(self, dataset):
        for cfg in (
            RankingAgreementConfig(enabled=False),
            RankingAgreementConfig(feature_importance=False),
        ):
            assert fi.run_feature_importance({}, dataset, cfg, 0) == {}
        dataset.test_imputed_df = None
        assert fi.run_feature_importance({}, dataset, RankingAgreementConfig(), 0) == {}

    def test_same_seed_same_tables(self, dataset, monkeypatch):
        monkeypatch.setattr(ra, "panel", _fast_panel)
        datasets = {"copy": dataset.train_imputed_df}
        cfg = RankingAgreementConfig(importance_splits=1, importance_repeats=2)
        first = fi.run_feature_importance(datasets, dataset, cfg, 3)
        again = fi.run_feature_importance(datasets, dataset, cfg, 3)
        for key in ("agreement", "ceiling", "importance"):
            pd.testing.assert_frame_equal(first[key], again[key])


class TestReport:
    def test_section_gives_agreement_and_ceiling_and_names_no_feature(self, tmp_path):
        import types

        from synthdata.evaluation import report

        rng = np.random.default_rng(0)
        features = [f"secret_column_{i}" for i in range(30)]
        truth = np.sort(rng.exponential(size=30))[::-1]

        def noisy():
            return {m: truth + rng.normal(scale=0.05, size=30) for m in ("m1", "m2")}

        runs = {
            "real_half_0_a": _run(features, noisy()),
            "real_half_0_b": _run(features, noisy()),
            "gen": _run(features, noisy()),
            "small": _run(features, noisy()),
        }
        table, ceiling = fi.agreement_tables(runs, 1, ["m1", "m2"], 0, {"small": False})
        (tmp_path / fi.AGREEMENT_FILENAME).write_text("x")
        # evaluation_plots: the section embeds a figure from there since 0.54.0.
        plots = tmp_path / "plots"
        plots.mkdir()
        (plots / "top_features.png").write_bytes(b"png")
        paths = types.SimpleNamespace(evaluation=tmp_path, evaluation_plots=plots)
        text = "\n".join(
            report._feature_importance_lines(
                {"feature_importance_agreement": table, "feature_importance_ceiling": ceiling},
                paths,
                report._Links(tmp_path),
            )
        )
        assert "Do the same features matter?" in text
        assert "| gen " in text and "real_half_split_0" not in text
        assert "**Not size-matched:** `small`" in text
        assert "No resolution on this data" not in text
        assert "**Ceiling.**" in text and "rank-biased overlap" in text
        assert f"[{fi.AGREEMENT_FILENAME}]" in text
        assert f"`{fi.IMPORTANCE_FILENAME}` (not produced this run)" in text
        assert "secret_column" not in text
        assert "](plots/top_features.png)" in text
        value = table.set_index(["dataset", "scope"]).loc[("gen", fi.CONSENSUS)]
        assert f"{value['rank_biased_overlap']:.2f}" in text

    def test_section_says_when_marginals_reach_the_ceiling(self, tmp_path):
        import types

        from synthdata.evaluation import report

        rng = np.random.default_rng(0)
        features = [f"f{i}" for i in range(30)]

        def noise():
            return {m: rng.normal(size=30) for m in ("m1", "m2")}

        runs = {
            "real_half_0_a": _run(features, noise()),
            "real_half_0_b": _run(features, noise()),
            "baseline_marginals": _run(features, noise()),
        }
        runs["baseline_marginals"].importance = runs["real_half_0_a"].importance
        table, ceiling = fi.agreement_tables(runs, 1, ["m1", "m2"], 0)
        text = "\n".join(
            report._feature_importance_lines(
                {"feature_importance_agreement": table, "feature_importance_ceiling": ceiling},
                types.SimpleNamespace(evaluation=tmp_path, evaluation_plots=tmp_path),
                report._Links(tmp_path),
            )
        )
        assert "**No resolution on this data.**" in text

    def test_section_says_when_the_step_did_not_run(self, tmp_path):
        import types

        from synthdata.evaluation import report

        text = "\n".join(
            report._feature_importance_lines(
                {}, types.SimpleNamespace(evaluation=tmp_path), report._Links(tmp_path)
            )
        )
        assert "was not computed this run" in text
