"""Unit tests for synthdata.evaluation.privacy_attacks."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import DistanceMetric

import synthdata.evaluation.privacy_attacks as privacy_attacks
from synthdata.config import FrameworkSelectionConfig, PrivacyAttacksConfig
from synthdata.evaluation.combine import _privacy_attack_frames
from synthdata.evaluation.custom_eval import run_privacy_evaluation
from synthdata.evaluation.privacy_attacks import (
    AttackRisk,
    _expansion_error_bound,
    _hanley_mcneil_se,
    _nearest,
    _one_row_per_patient,
    domias_scores,
    holdout_distance_scores,
    protected_group_masks,
    run_privacy_attack_evaluation,
    subgroup_privacy_scores,
    summarize_anonymeter,
)

pytestmark = pytest.mark.unit


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "income": rng.normal(50, 15, n),
            "sex": rng.integers(0, 2, n),
            "diagnosis": rng.integers(0, 3, n),
            "target": rng.integers(0, 2, n),
        }
    )


def _ids(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(np.arange(len(frame)), index=frame.index)


@pytest.fixture
def splits():
    train = _frame(300, 0)
    holdout = _frame(100, 1)
    holdout.index = holdout.index + 1000
    return train, holdout


NOMINAL = ["sex", "diagnosis", "target"]


class TestHoldoutDistances:
    def test_a_copy_of_train_is_flagged_and_fresh_data_is_not(self, splits):
        train, holdout = splits
        copy = train.sample(200, random_state=0).reset_index(drop=True)
        fresh = _frame(200, 2)
        scores = {
            name: holdout_distance_scores(
                train, holdout, syn, NOMINAL, _ids(train), _ids(holdout), seed=0
            )
            for name, syn in {"copy": copy, "fresh": fresh}.items()
        }
        assert scores["copy"]["dcr_holdout_ratio"] == 0.0
        assert scores["copy"]["nndr_holdout_ratio"] == 0.0
        assert scores["copy"]["distance_mia_auc"] > 0.6
        assert scores["copy"]["dcr_closer_to_train_share"] > 0.6
        assert scores["fresh"]["dcr_holdout_ratio"] == pytest.approx(1.0, abs=0.35)
        assert scores["fresh"]["distance_mia_auc"] == pytest.approx(0.5, abs=0.1)
        assert scores["fresh"]["dcr_closer_to_train_share"] == pytest.approx(0.5, abs=0.1)

    def test_patients_count_once_in_the_membership_auc(self, splits):
        train, holdout = splits
        # Three train encounters per patient: the AUC is over 100 patients, not 300 rows.
        patients = pd.Series(np.arange(len(train)) // 3, index=train.index)
        copy = train.iloc[:150]
        scores = holdout_distance_scores(
            train, holdout, copy, NOMINAL, patients, _ids(holdout), seed=0
        )
        assert scores["distance_mia_auc"] > 0.6


class TestNearestIsExact:
    """``_nearest`` against scikit-learn's direct pairwise distances (docs/verification.md)."""

    @staticmethod
    def _direct(reference, query, k):
        distances = DistanceMetric.get_metric("euclidean").pairwise(query, reference)
        return np.sort(distances, axis=1)[:, :k]

    @staticmethod
    def _wide(seed):
        """A wide table, searched by scikit-learn's dot-product formula, with twins."""
        rng = np.random.default_rng(seed)
        reference = rng.normal(size=(400, 60))
        query = rng.normal(size=(300, 60))
        reference[200:210] = reference[0]  # ten identical reference rows
        query[:100] = reference[:100]  # exact twins, the first of the repeated row
        query[100:150] = reference[100:150] + 1e-9  # near copies
        return reference, query

    @pytest.mark.parametrize("k", [1, 2])
    def test_matches_direct_distances_on_a_wide_table_with_twins(self, k):
        reference, query = self._wide(0)
        got = _nearest(reference, query, k)
        np.testing.assert_array_equal(got, self._direct(reference, query, k))
        assert (got[:100, 0] == 0).all()
        if k == 2:
            assert got[0, 1] == 0  # the repeated row's second neighbour is a twin too

    def test_rows_within_rounding_error_of_each_other_are_searched_directly(self, monkeypatch):
        """More near-identical reference rows than either candidate list holds.

        Three hundred reference rows lie within 1e-9 of one point and the
        query is within 1e-9 of one of them. The fast search cannot order
        them, so no candidate list is proven complete; the row has to reach
        the direct search and come back equal to direct pairwise distances.
        """
        rng = np.random.default_rng(1)
        reference = rng.normal(size=(600, 40))
        centre = rng.normal(size=40)
        reference[:300] = centre + 1e-9 * rng.normal(size=(300, 40))
        query = np.vstack([reference[17] + 1e-9 * rng.normal(size=40), rng.normal(size=(5, 40))])

        direct_searches = []
        real = privacy_attacks.NearestNeighbors

        def spy(*args, **kwargs):
            if kwargs.get("algorithm") == "brute":
                direct_searches.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(privacy_attacks, "NearestNeighbors", spy)
        for k in (1, 2):
            np.testing.assert_array_equal(
                _nearest(reference, query, k), self._direct(reference, query, k)
            )
        assert len(direct_searches) == 2

    def test_a_wider_candidate_list_settles_moderate_ties(self, monkeypatch):
        """Thirty tied reference rows: the second, wider list proves itself; no direct search."""
        rng = np.random.default_rng(2)
        reference = rng.normal(size=(600, 40))
        reference[:30] = reference[0]
        query = reference[:5] + 0.01

        direct_searches = []
        real = privacy_attacks.NearestNeighbors

        def spy(*args, **kwargs):
            if kwargs.get("algorithm") == "brute":
                direct_searches.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(privacy_attacks, "NearestNeighbors", spy)
        for k in (1, 2):
            got = _nearest(reference, query, k)
            np.testing.assert_array_equal(got, self._direct(reference, query, k))
        assert got[0, 0] == got[0, 1] > 0
        assert not direct_searches

    def test_fewer_reference_rows_than_neighbours(self):
        reference = np.array([[0.0, 0.0], [3.0, 4.0]])
        query = np.array([[0.0, 0.0]])
        np.testing.assert_array_equal(_nearest(reference[:1], query, 2), [[0.0]])
        np.testing.assert_array_equal(_nearest(reference, query, 2), [[0.0, 5.0]])

    def test_rounding_bound_holds_for_the_default_search(self):
        """The completeness check's bound on the default search's squared-distance error."""
        from sklearn.neighbors import NearestNeighbors

        for seed, scale in [(0, 1.0), (1, 1e3), (2, 1e-3)]:
            reference, query = self._wide(seed)
            reference, query = reference * scale, query * scale
            search = NearestNeighbors(n_neighbors=10, algorithm="brute").fit(reference)
            approximate, index = search.kneighbors(query)
            exact = np.take_along_axis(
                DistanceMetric.get_metric("euclidean").pairwise(query, reference), index, axis=1
            )
            bound = _expansion_error_bound(reference, query)[:, None]
            assert (np.abs(approximate**2 - exact**2) <= bound).all()


def _latent_frame(n: int, seed: int, n_numeric: int, n_binary: int) -> pd.DataFrame:
    """Correlated columns driven by four latent factors, plus binary codes."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4))
    columns = {
        f"x{i}": z @ np.random.default_rng(i).normal(size=4) + 0.3 * rng.normal(size=n)
        for i in range(n_numeric)
    }
    columns.update(
        {f"c{i}": (z[:, i % 4] + rng.normal(size=n) > 0).astype(int) for i in range(n_binary)}
    )
    return pd.DataFrame(columns)


@pytest.fixture(scope="module")
def narrow():
    train, holdout = _latent_frame(600, 0, 20, 5), _latent_frame(400, 1, 20, 5)
    holdout.index = holdout.index + 10_000
    return train, holdout, [f"c{i}" for i in range(5)]


class TestDomias:
    def test_a_copy_and_a_noisy_copy_are_flagged_and_fresh_data_is_not(self, narrow):
        train, holdout, nominal = narrow
        numeric = [c for c in train.columns if c.startswith("x")]
        noisy = train.copy()
        noisy[numeric] += 0.3 * np.random.default_rng(3).normal(size=(len(train), len(numeric)))
        fresh = _latent_frame(600, 2, 20, 5)
        auc = {
            name: domias_scores(train, holdout, syn, nominal, None, seed=0)["domias_mia_auc"]
            for name, syn in {"copy": train, "noisy": noisy, "fresh": fresh}.items()
        }
        assert auc["copy"] > 0.95
        assert auc["noisy"] > 0.8
        assert auc["fresh"] == pytest.approx(0.5, abs=0.08)

    def test_wide_data_with_constant_and_duplicated_columns(self):
        # The case that broke synthcity's DomiasMIA_prior (singular covariance)
        # and, at full width, underflowed both densities to 0 (AUC 0.5 for a copy).
        def wide(n, seed):
            frame = _latent_frame(n, seed, 300, 60)
            frame["dup"], frame["const"] = frame["c0"], 0
            return frame

        train, holdout = wide(800, 0), wide(600, 1)
        nominal = [c for c in train.columns if not c.startswith("x")]
        copy = domias_scores(train, holdout, train, nominal, None, seed=0)["domias_mia_auc"]
        fresh = domias_scores(train, holdout, wide(800, 2), nominal, None, seed=0)
        assert copy > 0.9
        assert fresh["domias_mia_auc"] == pytest.approx(0.5, abs=0.08)

    def test_directions_without_synthetic_variance_are_dropped(self):
        # Wide, near-square data where the reference (holdout) half varies in
        # directions the synthetic rows do not: a column constant in train but
        # not in the holdout, and categories only the holdout has. The
        # synthetic KDE was singular ("not positive definite") on such data.
        def wide(n, seed, holdout_side):
            frame = _latent_frame(n, seed, 150, 150)
            rng = np.random.default_rng(seed + 50)
            frame["lab"] = rng.normal(size=n) if holdout_side else 1.0
            levels = [f"h{i}" for i in range(40)] if holdout_side else ["a", "b"]
            frame["code"] = rng.choice(levels, size=n)
            return frame

        train, holdout = wide(900, 0, False), wide(700, 1, True)
        holdout.index = holdout.index + 10_000
        nominal = [c for c in train.columns if c.startswith("c")]  # includes "code"
        copy = domias_scores(train, holdout, train, nominal, None, seed=0)["domias_mia_auc"]
        fresh = domias_scores(train, holdout, wide(900, 2, False), nominal, None, seed=0)
        # Up to 349 directions from 350 reference rows: the copy is still found.
        assert copy > 0.75
        assert fresh["domias_mia_auc"] == pytest.approx(0.5, abs=0.08)

    def test_shared_basis_keeps_both_covariances_positive_definite(self):
        from synthdata.evaluation.privacy_attacks import _shared_variance_basis

        rng = np.random.default_rng(0)
        x_ref = rng.normal(size=(50, 6))
        x_syn = rng.normal(size=(80, 6))
        x_syn[:, 4:] = 0.0  # no synthetic variance along the last two axes
        basis = _shared_variance_basis(x_ref, x_syn, None)
        assert basis is not None
        center, directions = basis
        assert directions.shape == (6, 4)
        assert np.allclose(directions.T @ directions, np.eye(4))
        for x in (x_ref, x_syn):
            np.linalg.cholesky(np.cov(((x - center) @ directions).T))
        assert _shared_variance_basis(x_ref, np.zeros((10, 6)), None) is None
        two = _shared_variance_basis(x_ref, x_syn, 2)
        assert two is not None and two[1].shape == (6, 2)

    def test_matches_synthcitys_domias_kde(self, narrow, tmp_path):
        """Same AUC as the reference implementation where its densities do not
        underflow. A KDE is affine-invariant, so on numeric columns the
        min-max encoding and full-rank projection change nothing."""
        pytest.importorskip("synthcity")
        from synthcity.metrics.eval_privacy import DomiasMIAKDE
        from synthcity.plugins.core.dataloader import GenericDataLoader

        train, holdout, _ = narrow
        numeric = [f"x{i}" for i in range(6)]
        train, holdout = train[numeric], holdout[numeric]
        syn = train.copy()
        syn += 0.1 * np.random.default_rng(4).normal(size=syn.shape)
        ours = domias_scores(train, holdout, syn, [], None, seed=0)["domias_mia_auc"]

        # The same members, non-members and reference rows as domias_scores.
        rng = np.random.default_rng(0)
        order = rng.permutation(len(holdout))
        n_ref = len(holdout) // 2
        members = train.iloc[rng.choice(len(train), size=n_ref, replace=False)]
        x_gt = pd.concat([holdout.iloc[order[n_ref : 2 * n_ref]], holdout.iloc[order[:n_ref]]])
        metric = DomiasMIAKDE(workspace=tmp_path, use_cache=False)
        reference = metric.evaluate(
            GenericDataLoader(x_gt.reset_index(drop=True)),
            GenericDataLoader(syn),
            GenericDataLoader(members.reset_index(drop=True)),
            GenericDataLoader(syn),
            reference_size=n_ref,
        )["aucroc"]
        assert ours > 0.7
        # Agrees up to rounding: its ratio adds 1e-10 to p_R, ours is in log space.
        assert ours == pytest.approx(reference, abs=1e-3)


class TestEncoderLevels:
    def test_holdout_only_levels_get_their_own_column(self):
        from synthdata.evaluation.privacy_attacks import _encoder

        train = pd.DataFrame({"x": [0.0, 1.0], "code": ["a", "b"]})
        holdout = pd.DataFrame({"x": [0.5], "code": ["z"]})
        encode = _encoder(train, ["code"], holdout)
        # "z" is as far from "a" as "b" is (sqrt 2), not 1 as an all-zero code.
        z, a, b = encode(holdout)[0], encode(train)[0], encode(train)[1]
        assert np.linalg.norm(z[1:] - a[1:]) == pytest.approx(np.linalg.norm(b[1:] - a[1:]))

    def test_closer_to_train_share_is_unbiased_with_rare_levels(self):
        # Independent draws from train's marginals; many levels appear only in
        # the holdout. All-zero codes for those pulled the share to ~0.42.
        p = 1 / np.arange(1, 301) ** 1.3
        p /= p.sum()

        def frame(n, seed):
            rng = np.random.default_rng(seed)
            return pd.DataFrame({f"c{j}": rng.choice(300, n, p=p).astype(str) for j in range(30)})

        shares = []
        for seed in range(4):
            train, holdout = frame(4000, seed), frame(600, seed + 10)
            holdout.index += 10**6
            rng = np.random.default_rng(seed)
            syn = pd.DataFrame(
                {c: train[c].to_numpy()[rng.integers(0, len(train), 2000)] for c in train}
            )
            shares.append(
                holdout_distance_scores(
                    train, holdout, syn, list(train.columns), _ids(train), _ids(holdout), seed
                )["dcr_closer_to_train_share"]
            )
        assert np.mean(shares) == pytest.approx(0.5, abs=0.04)


class TestIsolatedEvaluators:
    def test_a_failing_evaluator_keeps_the_others(self, splits, monkeypatch, caplog):
        import synthdata.evaluation.privacy_attacks as attacks

        def broken(*args, **kwargs):
            raise np.linalg.LinAlgError("not positive definite")

        monkeypatch.setattr(attacks, "domias_scores", broken)
        train, holdout = splits[0], splits[1]
        with caplog.at_level("WARNING"):
            row, attack_rows, subgroup_rows, distance_rows = attacks._score_one(
                "m", train, train, holdout, [], _ids(train), _ids(holdout), None, None,
                [], [], None, False, True, {}, 0, (train, holdout), None,
            )  # fmt: skip
        assert "distance_mia_auc" in row and "domias_mia_auc" not in row
        assert distance_rows is not None
        assert "DOMIAS failed for m" in caplog.text


class TestSubgroupPrivacy:
    def test_groups_follow_the_fairness_metrics(self, splits):
        train, holdout = splits
        masks = protected_group_masks(
            train, holdout, ["sex", "diagnosis", "age", "income"], NOMINAL, {"age": [18, 50, 80]}
        )
        # Two-valued sex, every diagnosis, both age bins; income has no bins.
        assert set(masks) == {
            ("sex", "0"),
            ("sex", "1"),
            ("diagnosis", "0"),
            ("diagnosis", "1"),
            ("diagnosis", "2"),
            ("age", "18-50"),
            ("age", "51-80"),
        }
        in_train, in_hold = masks[("sex", "1")]
        assert (train["sex"].to_numpy()[in_train] == 1).all()
        assert in_hold.sum() == (holdout["sex"] == 1).sum()

    def test_an_ordinal_column_gets_one_group_per_level(self, make_dataset):
        from synthdata.config import PrivacyAttacksConfig

        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "x": rng.normal(size=400),
                "bracket": rng.integers(0, 3, 400),
                "target": rng.integers(0, 2, 400),
            }
        )
        dataset = make_dataset(df=df, ordinal_columns=["bracket"], protected_columns=["bracket"])
        dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
        result = run_privacy_attack_evaluation(
            {"copy": dataset.train_df},
            dataset,
            PrivacyAttacksConfig(),
            run_anonymeter=False,
            run_distances=True,
            seed=0,
        )
        groups = result["subgroups"]
        assert set(zip(groups["column"], groups["group"], strict=True)) == {
            ("bracket", "0"),
            ("bracket", "1"),
            ("bracket", "2"),
        }
        assert (groups["distance_mia_auc"] == 1.0).all()

    def test_a_copy_of_one_group_opens_a_gap(self, splits):
        train, holdout = splits
        masks = protected_group_masks(train, holdout, ["sex"], NOMINAL)
        fresh = _frame(300, 2)
        half_copy = pd.concat([train[train["sex"] == 1], fresh[fresh["sex"] == 0]])
        scores, rows = {}, {}
        for name, syn in {"half_copy": half_copy, "copy": train, "fresh": fresh}.items():
            scores[name], rows[name] = subgroup_privacy_scores(
                train, holdout, syn, NOMINAL, _ids(train), _ids(holdout), masks
            )
        by_group = {r["group"]: r["distance_mia_auc"] for r in rows["half_copy"]}
        assert by_group["1"] == 1.0
        assert by_group["0"] == pytest.approx(0.5, abs=0.15)
        assert scores["half_copy"]["subgroup_distance_mia_auc_gap"] > 0.3
        # A full copy leaks in every group alike: worst group high, gap small.
        assert scores["copy"]["subgroup_distance_mia_auc_max"] == 1.0
        assert scores["copy"]["subgroup_distance_mia_auc_gap"] == 0.0
        assert scores["fresh"]["subgroup_distance_mia_auc_max"] == pytest.approx(0.5, abs=0.15)
        assert {r["n_test_patients"] for r in rows["fresh"]} == {
            (holdout["sex"] == 0).sum(),
            (holdout["sex"] == 1).sum(),
        }

    def test_small_groups_get_no_auc(self, splits):
        train, holdout = splits
        tiny = (np.arange(len(train)) < 5, np.arange(len(holdout)) < 5)
        scores, rows = subgroup_privacy_scores(
            train, holdout, train, NOMINAL, _ids(train), _ids(holdout), {("x", "a"): tiny}
        )
        assert np.isnan(rows[0]["distance_mia_auc"])
        assert np.isnan(scores["subgroup_distance_mia_auc_gap"])

    def test_auc_standard_error_matches_hanley_mcneil(self):
        # AUC 0.5: Q1 = Q2 = 1/3, so var = (0.25 + 9/12 + 9/12) / 100.
        assert _hanley_mcneil_se(0.5, 10, 10) == pytest.approx(np.sqrt(0.0175))
        assert _hanley_mcneil_se(1.0, 10, 10) == 0.0


def test_one_row_per_patient_does_not_depend_on_the_row_labels():
    """The same rows, in frame order, whether rows are numbered 0..n-1 or not."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": np.arange(12.0)})
    ids = pd.Series(rng.integers(0, 5, 12))
    labels = pd.Index(rng.permutation(100)[:12])
    kept = _one_row_per_patient(frame, ids, seed=3)
    relabelled = _one_row_per_patient(frame.set_axis(labels), ids.set_axis(labels), seed=3)
    assert relabelled["x"].tolist() == kept["x"].tolist()
    assert kept["x"].is_monotonic_increasing


def test_one_row_per_patient_keeps_one_encounter_each():
    frame = _frame(9, 0)
    ids = pd.Series([0, 0, 0, 1, 1, 2, 3, 3, 3], index=frame.index)
    kept = _one_row_per_patient(frame, ids, seed=0)
    assert sorted(ids.loc[kept.index]) == [0, 1, 2, 3]


def test_summary_takes_the_worst_secret():
    risks = [
        AttackRisk("singling_out", None, 0.1, 0, 0.2, 0.3, 0.2, 0.2, True),
        AttackRisk("inference", "income", 0.05, 0, 0.1, 0.4, 0.35, 0.35, True),
        AttackRisk("inference", "diagnosis", 0.2, 0.1, 0.3, 0.5, 0.3, 0.3, True),
    ]
    summary = summarize_anonymeter(risks)
    assert summary["anonymeter_singling_out_risk"] == 0.1
    assert summary["anonymeter_inference_risk"] == 0.2
    assert np.isnan(summary["anonymeter_linkability_risk"])


def test_combined_frames_give_no_credit_past_the_holdout_reference():
    scores = {
        "far": {"dcr_holdout_ratio": 3.0, "distance_mia_auc": 0.3, "anonymeter_inference_risk": 0},
        "same": {"dcr_holdout_ratio": 1.0, "distance_mia_auc": 0.5, "anonymeter_inference_risk": 0},
        "close": {
            "dcr_holdout_ratio": 0.2,
            "distance_mia_auc": 0.9,
            "anonymeter_inference_risk": 0.4,
        },
    }
    raw, oriented = _privacy_attack_frames({"scores": scores}, ["far", "same", "close"])
    assert raw.loc["far", ("custom", "privacy", "dcr_holdout_ratio")] == 3.0
    assert oriented.loc["far"].equals(oriented.loc["same"])
    assert (oriented.loc["close"] < oriented.loc["same"]).all()


def test_domias_is_ranked_like_the_distance_attack():
    scores = {
        "low": {"domias_mia_auc": 0.3},
        "same": {"domias_mia_auc": 0.5},
        "high": {"domias_mia_auc": 0.9},
    }
    _, oriented = _privacy_attack_frames({"scores": scores}, ["low", "same", "high"])
    column = oriented[("custom", "privacy", "domias_mia_auc")]
    assert column["low"] == column["same"] > column["high"]


def test_combined_frames_report_the_subgroup_gap_unranked_under_fairness():
    scores = {
        "a": {"distance_mia_auc": 0.6, "subgroup_distance_mia_auc_gap": 0.2},
        "b": {"distance_mia_auc": 0.5, "subgroup_distance_mia_auc_gap": 0.0},
    }
    raw, oriented = _privacy_attack_frames({"scores": scores}, ["a", "b"])
    assert raw.loc["a", ("custom", "fairness", "subgroup_distance_mia_auc_gap")] == 0.2
    assert all(c[1] == "privacy" for c in oriented.columns)


class TestRunPrivacyEvaluation:
    @pytest.fixture
    def dataset(self, make_dataset):
        df = _frame(240, 0)
        dataset = make_dataset(
            df=df,
            nominal_columns=["sex", "diagnosis"],
            quasi_identifier_columns=["age", "sex"],
            sensitive_columns=["diagnosis", "income"],
        )
        dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
        return dataset

    def test_deselected_returns_empty(self, dataset):
        selection = FrameworkSelectionConfig(categories=["utility"])
        assert run_privacy_evaluation({}, dataset, selection, PrivacyAttacksConfig(), 0) == {}

    def test_runs_every_attack_and_flags_a_copy(self, dataset):
        pytest.importorskip("anonymeter")
        cfg = PrivacyAttacksConfig()
        cfg.anonymeter.n_attacks = 50
        real = dataset.train_imputed_df
        result = run_privacy_evaluation(
            {"copy": real, "fresh": _frame(len(real), 5)},
            dataset,
            FrameworkSelectionConfig(),
            cfg,
            seed=0,
        )
        assert set(result["scores"]) == {"copy", "fresh"}
        attacks = result["attacks"]
        # inference_full_record was added on purpose in 0.58.0 (docs/verification.md).
        assert set(attacks["attack"]) == {
            "singling_out",
            "linkability",
            "inference",
            "inference_full_record",
        }
        assert set(attacks.loc[attacks["attack"] == "inference", "secret"]) == {
            "diagnosis",
            "income",
        }
        copy, fresh = result["scores"]["copy"], result["scores"]["fresh"]
        assert copy["anonymeter_linkability_risk"] > fresh["anonymeter_linkability_risk"]
        assert copy["distance_mia_auc"] > fresh["distance_mia_auc"]
        assert copy["domias_mia_auc"] > fresh["domias_mia_auc"]
        assert result["subgroups"].empty  # no protected columns declared

    def test_is_reproducible_for_a_seed(self, dataset):
        pytest.importorskip("anonymeter")
        cfg = PrivacyAttacksConfig()
        cfg.anonymeter.n_attacks = 30
        syn = {"fresh": _frame(150, 5)}
        first = run_privacy_evaluation(syn, dataset, FrameworkSelectionConfig(), cfg, seed=3)
        second = run_privacy_evaluation(syn, dataset, FrameworkSelectionConfig(), cfg, seed=3)
        assert first["scores"] == second["scores"]
