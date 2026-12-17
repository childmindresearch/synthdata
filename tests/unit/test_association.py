"""Holdout-referenced correlation difference: the vectorised association
matrix against SynthEval's own, and its place in the ranking bootstrap."""

import numpy as np
import pandas as pd
import pytest
from syntheval.metrics.utility.metric_mixed_correlation import mixed_correlation

from synthdata.evaluation import association, combine, primary
from synthdata.evaluation.association import (
    EncodedFrame,
    difference_norm,
    mixed_association,
    second_order_draws,
    upper_triangle,
)
from synthdata.evaluation.catalog import HOLDOUT_CORRELATION_METRIC

CAT = ["two", "two_b", "three", "five", "rare", "text"]
NUM = ["x", "y", "z"]
COLUMN = ("custom", "fidelity", HOLDOUT_CORRELATION_METRIC)


def _frame(n=400, seed=0, strength=1.0):
    """Mixed-type rows with dependence: binary, multi-level, rare-level and
    text categories, correlated and independent numeric columns."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal(n)
    noise = lambda: rng.standard_normal(n)  # noqa: E731
    frame = pd.DataFrame(
        {
            "two": (strength * latent + noise() > 0).astype(int),
            "two_b": (strength * latent + noise() > 0.8).astype(int),
            "three": np.digitize(strength * latent + noise(), [-0.5, 0.7]),
            "five": rng.integers(0, 5, n),
            "rare": (rng.random(n) < 0.02).astype(int),
            "text": np.where(strength * latent + noise() > 0, "high", "low"),
            "x": strength * latent + noise(),
            "y": -strength * latent + 2 * noise(),
            "z": noise(),
        }
    )
    return frame


def _shuffled(frame, seed=0):
    """Every column permuted on its own: the marginals kept, the dependence lost."""
    rng = np.random.default_rng(seed)
    return frame.apply(lambda col: col.to_numpy()[rng.permutation(len(col))])


def _reference(frame, cat=CAT, num=NUM):
    matrix = mixed_correlation(frame, num, cat).fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(matrix, 1.0)
    return matrix


class TestMatrixMatchesSynthEval:
    def test_every_pair_type(self):
        frame = _frame()
        ours = mixed_association(EncodedFrame(frame, CAT, NUM))
        np.testing.assert_allclose(ours, _reference(frame), atol=1e-10)
        # The 2x2 pairs carry scipy's Yates correction: without it the value differs.
        table = pd.crosstab(frame["two"], frame["two_b"]).to_numpy()
        from scipy.stats import chi2_contingency

        plain = np.sqrt(chi2_contingency(table, correction=False)[0] / len(frame))
        assert abs(ours[0, 1] - plain) > 1e-4

    def test_weights_equal_repeated_rows(self):
        frame = _frame(seed=1)
        rng = np.random.default_rng(3)
        weights = rng.multinomial(len(frame), np.full(len(frame), 1 / len(frame)))
        repeated = frame.loc[np.repeat(np.arange(len(frame)), weights)].reset_index(drop=True)
        ours = mixed_association(EncodedFrame(frame, CAT, NUM), weights)
        np.testing.assert_allclose(ours, _reference(repeated), atol=1e-10)

    def test_a_level_absent_from_the_resample(self):
        # Dropping every row of the rare level leaves a one-level column
        # (no association) and a smaller table for the others.
        frame = _frame(seed=2)
        weights = (frame["rare"] == 0).to_numpy().astype(int)
        ours = mixed_association(EncodedFrame(frame, CAT, NUM), weights)
        np.testing.assert_allclose(
            ours, _reference(frame[frame["rare"] == 0].reset_index(drop=True)), atol=1e-10
        )
        rare = CAT.index("rare")
        assert np.all(np.delete(ours[rare], rare) == 0)

    def test_constant_columns_count_as_no_association(self):
        frame = _frame(seed=4)
        frame["x"] = 0.7
        frame["five"] = 3
        ours = mixed_association(EncodedFrame(frame, CAT, NUM))
        assert np.isfinite(ours).all()
        np.testing.assert_allclose(ours, _reference(frame), atol=1e-10)
        for column in (CAT.index("five"), len(CAT) + NUM.index("x")):
            assert np.all(np.delete(ours[column], column) == 0)

    def test_a_numeric_column_constant_in_the_resample_only(self):
        frame = _frame(seed=5)
        frame.loc[:9, "z"] = 0.1  # the only rows drawn share one value
        weights = np.zeros(len(frame), dtype=int)
        weights[:10] = 3
        ours = mixed_association(EncodedFrame(frame, CAT, NUM), weights)
        z = len(CAT) + NUM.index("z")
        assert np.isfinite(ours).all()
        assert np.all(np.delete(ours[z], z) == 0)

    @pytest.mark.parametrize("cat,num", [(CAT, []), ([], NUM)])
    def test_one_column_type_only(self, cat, num):
        frame = _frame(seed=6)
        ours = mixed_association(EncodedFrame(frame, cat, num))
        np.testing.assert_allclose(ours, _reference(frame, cat, num), atol=1e-10)


class TestMetric:
    def _run(self, synthetic, holdout, train=None):
        train = _frame(400, seed=99) if train is None else train
        return association.run_holdout_correlation_evaluation(synthetic, holdout, CAT, train=train)

    def test_no_training_data_no_resampling(self):
        result = association.run_holdout_correlation_evaluation(
            {"m": _frame(100, seed=1)}, _frame(100, seed=2), CAT
        )
        assert result["rows"] is None and np.isfinite(result["scores"]["m"])

    def test_a_baseline_without_a_matrix_or_a_failing_reference_turns_resampling_off(self, caplog):
        holdout, train = _frame(100, seed=2), _frame(400, seed=3)
        gappy = train.copy()
        gappy.loc[:5, "y"] = np.nan
        datasets = {"baseline_train_copy": gappy, "m": _frame(100, seed=1)}
        result = self._run(datasets, holdout, train)
        assert len(result["scores"]) == 2
        # resampling is off for a bootstrap that includes the dataset without
        # a matrix, on for one that does not (a dataset kept out of the ranking)
        assert result["rows"].frozen(["baseline_train_copy", "m"]) == ["baseline_train_copy"]
        assert result["rows"].frozen(["m", "not scored"]) == []
        assert self._run({"m": gappy}, holdout, train)["rows"] is None
        assert "no dataset has a matrix" in caplog.text
        # the scores survive a reference that cannot be computed
        result = self._run({"m": _frame(100, seed=1)}, holdout, train.drop(columns=["z"]))
        assert result["rows"] is None and np.isfinite(result["scores"]["m"])
        assert "training data's matrix failed" in caplog.text

    def test_training_data_with_gaps_still_gives_a_reference(self):
        train = _frame(400, seed=3)
        clean = self._run({"m": _frame(100, seed=1)}, _frame(100, seed=2), train)
        train.loc[:5, "y"] = np.nan
        gappy = self._run({"m": _frame(100, seed=1)}, _frame(100, seed=2), train)
        assert np.abs(gappy["rows"].reference - clean["rows"].reference).max() < 0.05

    def test_value_is_syntheval_norm_with_the_holdout_as_the_real_side(self):
        holdout, synthetic = _frame(300, seed=10), _frame(500, seed=11, strength=0.3)
        result = self._run({"model": synthetic}, holdout)
        expected = np.linalg.norm(_reference(holdout) - _reference(synthetic), ord="fro")
        assert result["scores"]["model"] == pytest.approx(expected, abs=1e-9)

    def test_known_answers(self):
        holdout = _frame(600, seed=20)
        shuffled = _shuffled(holdout)
        scores = self._run(
            {
                "same": holdout.copy(),
                "fresh": _frame(600, seed=21),
                "weaker": _frame(600, seed=22, strength=0.4),
                "independent": shuffled,
            },
            holdout,
        )["scores"]
        assert scores["same"] == pytest.approx(0.0, abs=1e-9)
        assert scores["same"] < scores["fresh"] < scores["weaker"] < scores["independent"]

    def test_column_order_of_the_synthetic_frame_does_not_matter(self):
        holdout, synthetic = _frame(300, seed=12), _frame(300, seed=13)
        a = self._run({"m": synthetic}, holdout)["scores"]["m"]
        b = self._run({"m": synthetic[synthetic.columns[::-1]]}, holdout)["scores"]["m"]
        assert a == pytest.approx(b, abs=1e-12)

    def test_missing_values_use_each_pairs_complete_rows_without_resampling(self):
        holdout, synthetic = _frame(200, seed=14), _frame(200, seed=15)
        gappy = synthetic.copy()
        gappy.loc[:4, "x"] = np.nan
        gappy.loc[3:9, "y"] = np.nan
        gappy["three"] = gappy["three"].astype(object)
        gappy.loc[8:15, "three"] = None
        order = CAT + NUM
        matrix = association.pairwise_complete_association(gappy, CAT, NUM)
        for i, a in enumerate(order):
            for j, b in enumerate(order[i + 1 :], start=i + 1):
                pair = gappy[[a, b]].dropna()
                cat = [c for c in (a, b) if c in CAT]
                num = [c for c in (a, b) if c in NUM]
                expected = mixed_association(EncodedFrame(pair, cat, num))[0, 1]
                assert matrix[i, j] == pytest.approx(expected, abs=1e-12), (a, b)
                assert matrix[j, i] == pytest.approx(matrix[i, j], abs=1e-12)
        # Nothing missing: the same matrix as the one-pass code.
        np.testing.assert_allclose(
            association.pairwise_complete_association(synthetic, CAT, NUM),
            mixed_association(EncodedFrame(synthetic, CAT, NUM)),
            atol=1e-12,
        )
        result = self._run({"complete": synthetic, "gappy": gappy}, holdout)
        expected = np.linalg.norm(_reference(holdout) - matrix, ord="fro")
        assert result["scores"]["gappy"] == pytest.approx(expected, abs=1e-9)
        assert set(result["rows"].synthetic) == {"complete"}
        assert result["rows"].frozen(["complete", "gappy"]) == ["gappy"]
        holdout.loc[0, "y"] = np.nan
        result = self._run({"complete": synthetic}, holdout)
        assert result["rows"] is None and np.isfinite(result["scores"]["complete"])

    def test_a_few_missing_or_infinite_cells_barely_move_the_metric(self):
        # SynthEval gives no correlation ratio for a numeric column with a
        # missing value, which reads as an association of 0 on one side only.
        holdout, synthetic = _frame(300, seed=16), _frame(300, seed=17)
        clean = self._run({"m": synthetic}, holdout)["scores"]["m"]
        for bad in (np.nan, np.inf):
            damaged = synthetic.copy()
            damaged.loc[:9, "x"] = bad
            result = self._run({"m": damaged}, holdout)
            assert abs(result["scores"]["m"] - clean) < 0.1, bad
            assert result["rows"] is None

    def test_a_holdout_that_cannot_be_encoded_skips_the_metric(self, caplog):
        holdout = _frame(100, seed=2)
        holdout["x"] = holdout["x"].astype(object)
        holdout.loc[0, "x"] = "not a number"
        assert self._run({"m": _frame(100, seed=1)}, holdout) == {}
        assert "must be listed as categorical" in caplog.text

    def test_text_levels_that_read_as_numbers_are_not_missing_values(self):
        holdout, synthetic = _frame(200, seed=14), _frame(200, seed=15)
        for frame in (holdout, synthetic):
            frame["text"] = np.where(frame["text"] == "high", "nan", "inf")
        result = self._run({"m": synthetic}, holdout)
        assert set(result["rows"].synthetic) == {"m"}

    def test_a_missing_marker_in_an_object_numeric_column_is_scored(self):
        holdout, synthetic = _frame(300, seed=16), _frame(300, seed=17)
        clean = self._run({"m": synthetic}, holdout)["scores"]["m"]
        damaged = synthetic.copy()
        damaged["x"] = damaged["x"].astype(object)
        damaged.loc[0, "x"] = pd.NA
        assert abs(self._run({"m": damaged}, holdout)["scores"]["m"] - clean) < 0.05

    def test_an_infinite_value_in_an_object_column_counts_as_missing(self):
        holdout, synthetic = _frame(300, seed=16), _frame(300, seed=17)
        clean = self._run({"m": synthetic}, holdout)["scores"]["m"]
        damaged = synthetic.copy()
        damaged["x"] = damaged["x"].astype(object)
        damaged.loc[0, "x"] = np.inf
        assert abs(self._run({"m": damaged}, holdout)["scores"]["m"] - clean) < 0.05

    def test_no_holdout_gives_nothing(self):
        assert self._run({"m": _frame(50)}, None) == {}

    def test_combined_table_column(self):
        raw, oriented = combine._holdout_correlation_frames(
            {"scores": {"a": 1.5, "b": 0.5}}, ["a", "b", "failed"]
        )
        assert list(raw.columns) == [COLUMN]
        assert raw.loc["b", COLUMN] == 0.5 and np.isnan(raw.loc["failed", COLUMN])
        assert oriented.loc["b", COLUMN] > oriented.loc["a", COLUMN]


def test_difference_norm_counts_each_pair_twice():
    a, b = _reference(_frame(seed=30)), _reference(_frame(seed=31))
    assert difference_norm(upper_triangle(a), upper_triangle(b)) == pytest.approx(
        np.linalg.norm(a - b, ord="fro")
    )


def test_second_order_draws():
    rng = np.random.default_rng(0)
    point = np.array([5.0, 0.0, 2.0])
    quadratic = 9.0 + rng.normal(0, 1.0, 4000)
    linear = rng.normal(3.0, [1.0, 0.0, 0.5], (4000, 3))
    draws = second_order_draws(quadratic, linear, point)
    # both terms are centred: the squared draws average the squared point value
    np.testing.assert_allclose((draws[:, [0, 2]] ** 2).mean(axis=0), point[[0, 2]] ** 2)
    expected = point[0] ** 2 + quadratic - quadratic.mean() + linear[:, 0] - linear[:, 0].mean()
    np.testing.assert_allclose(draws[:, 0] ** 2, expected)
    # a point value of 0 cannot go below 0: half the draws are cut there
    assert (draws[:, 1] >= 0).all() and (draws[:, 1] == 0).mean() == pytest.approx(0.5, abs=0.05)


class TestBootstrap:
    """corr_mat_diff_holdout in primary.bootstrap_draws."""

    def _setup(self, n=300, replicates=1):
        holdout = _frame(n, seed=40)
        train = _frame(3 * n, seed=41)
        datasets = {}
        for r in range(replicates):
            suffix = f"__rep{r}" if r else ""
            shuffled = _shuffled(train, seed=r)
            datasets[f"baseline_train_copy{suffix}"] = train.sample(frac=1, random_state=r)
            datasets[f"baseline_marginals{suffix}"] = shuffled
            datasets[f"good{suffix}"] = _frame(3 * n, seed=50 + r)
            datasets[f"weak{suffix}"] = _frame(3 * n, seed=60 + r, strength=0.4)
        result = association.run_holdout_correlation_evaluation(datasets, holdout, CAT, train=train)
        raw = pd.DataFrame({COLUMN: result["scores"]})
        raw.columns = pd.MultiIndex.from_tuples(raw.columns)
        spec = primary.resolve_primary([HOLDOUT_CORRELATION_METRIC], raw, pd.DataFrame())
        # two rows per patient, so the resampling is by patient
        keys = np.repeat(np.arange(n // 2), 2)
        rows = primary.HoldoutRows(holdout_keys=keys, association=result["rows"])
        return raw, spec, rows, holdout, datasets

    def test_direction_and_noise_label(self):
        raw, spec, rows, _, _ = self._setup()
        assert spec.signs[COLUMN] == -1.0
        labels = primary.noise_models(spec, rows, list(raw.index))
        assert labels == {HOLDOUT_CORRELATION_METRIC: primary.NOISE_HOLDOUT}
        rows.association = None
        assert primary.noise_models(spec, rows, list(raw.index)) == {
            HOLDOUT_CORRELATION_METRIC: primary.NOISE_NONE
        }

    def test_a_draw_is_the_metric_on_the_resampled_holdout(self):
        raw, _, rows, holdout, datasets = self._setup(n=200)
        rng = np.random.default_rng(1)
        weights = rng.multinomial(100, np.full(100, 0.01))[rows.holdout_keys]
        names = list(raw.index)
        drawn = rows.association.draw(weights, names)
        resampled = holdout.loc[np.repeat(np.arange(len(holdout)), weights)].reset_index(drop=True)
        for name, value in zip(names, drawn, strict=True):
            expected = np.linalg.norm(
                _reference(resampled) - _reference(datasets[name][holdout.columns]), ord="fro"
            )
            assert value == pytest.approx(expected, abs=1e-5)

    def test_scores_are_centred_ordered_and_vary(self):
        raw, spec, rows, _, _ = self._setup()
        point = primary.point_scores(raw, spec, {})["replicates"]["fidelity"]
        draws = primary.bootstrap_draws(raw, spec, {}, rows, 200, seed=0)
        fidelity = draws["fidelity"]
        assert fidelity["good"].std() > 0
        # anchors stay at 0 and 1 in every draw, the models keep their order
        assert np.allclose(fidelity["baseline_train_copy"], 1.0)
        assert np.allclose(fidelity["baseline_marginals"], 0.0)
        assert (fidelity["good"] > fidelity["weak"]).mean() > 0.95
        # centred: the draws' mean is near the point score, not below it
        for model in ("good", "weak"):
            assert abs(fidelity[model].mean() - point[model]) < 2 * fidelity[model].std()
        assert primary.unseparated_metrics(draws["span"]) == {}

    def test_terms_add_up_to_the_metric_on_the_resample(self):
        # Around the holdout's own matrix the squared point value, the
        # quadratic term and the linear term are the recomputed metric exactly.
        import dataclasses

        raw, _, rows, _, _ = self._setup(n=200)
        names = list(raw.index)
        around_holdout = dataclasses.replace(
            rows.association, reference=rows.association.point, cache={}
        )
        rng = np.random.default_rng(4)
        weights = rng.multinomial(100, np.full(100, 0.01))[rows.holdout_keys]
        terms = around_holdout.terms(weights)
        recomputed = rows.association.draw(weights, names)
        order = [names.index(n) for n in rows.association.synthetic]
        point = raw[COLUMN].to_numpy()[order]
        np.testing.assert_allclose(
            point**2 + terms[0] + terms[1:], recomputed[order] ** 2, atol=1e-4
        )
        # Around the training matrix the copy has no linear term to speak of.
        copy = list(rows.association.synthetic).index("baseline_train_copy")
        assert abs(rows.association.terms(weights)[1 + copy]) < 1e-5

    def test_recomputed_draws_sit_above_the_point_value_and_the_ranked_draws_do_not(self):
        raw, spec, rows, _, _ = self._setup()
        names = list(rows.association.synthetic)
        rng = np.random.default_rng(2)
        counts = rng.multinomial(150, np.full(150, 1 / 150), 100)[:, rows.holdout_keys]
        recomputed = np.stack([rows.association.draw(w, names) for w in counts])
        terms = np.stack([rows.association.terms(w) for w in counts])
        point = raw.loc[names, COLUMN].to_numpy()
        good = names.index("good")
        shift = recomputed[:, good].mean() - point[good]
        assert shift > 2 * recomputed[:, good].std() / 10
        draws = second_order_draws(terms[:, 0], terms[:, 1:], point)
        assert abs(draws[:, good].mean() - point[good]) < 0.25 * shift
        # The term a recomputed draw gains (the holdout's own noise times its
        # resampling noise) is shared by all models: without it the copy's
        # draws spread less than the recomputed ones.
        copy = names.index("baseline_train_copy")
        assert draws[:, copy].std() < recomputed[:, copy].std()

    def test_same_seed_same_draws_and_cached_resamples_are_reused(self, monkeypatch):
        raw, spec, rows, _, _ = self._setup(n=200)
        first = primary.bootstrap_draws(raw, spec, {}, rows, 30, seed=3)

        def fail(*args, **kwargs):
            raise AssertionError("recomputed a resample that was cached")

        monkeypatch.setattr(association, "mixed_association", fail)
        again = primary.bootstrap_draws(raw, spec, {}, rows, 30, seed=3)
        pd.testing.assert_frame_equal(first["fidelity"], again["fidelity"])
        # The ranking sorts the table again before its second bootstrap.
        reordered = primary.bootstrap_draws(raw.iloc[::-1], spec, {}, rows, 30, seed=3)
        assert len(rows.association.cache) == 30
        pd.testing.assert_frame_equal(
            reordered["fidelity"][first["fidelity"].columns], first["fidelity"]
        )

    def test_the_bootstrap_scores_are_the_anchored_second_order_draws(self):
        # One replicate per model, so a draw's score is the anchored metric draw:
        # pins each model's linear term to its own column.
        raw, spec, rows, _, _ = self._setup(n=200)
        draws = primary.bootstrap_draws(raw, spec, {}, rows, 40, seed=5)["fidelity"]
        names = list(rows.association.synthetic)
        terms = np.stack(list(rows.association.cache.values()))
        metric = pd.DataFrame(
            second_order_draws(terms[:, 0], terms[:, 1:], raw.loc[names, COLUMN].to_numpy()),
            columns=names,
        )
        worst, best = metric["baseline_marginals"], metric["baseline_train_copy"]
        for model in ("good", "weak"):
            expected = ((worst - metric[model]) / (worst - best)).to_numpy()
            np.testing.assert_allclose(np.sort(draws[model]), np.sort(expected), atol=1e-9)

    def test_other_metrics_draws_do_not_change_when_the_metric_is_added(self):
        from tests.unit.test_primary import AUPRC, _rows_for, _spec_utility

        quality = {"baseline_train_copy": 3.0, "baseline_marginals": 0.0, "good": 1.0, "weak": 0.5}
        tstr_rows = _rows_for(list(quality), quality, n=300)
        auprc = {
            n: primary.weighted_macro_auprc(
                tstr_rows.y_true, tstr_rows.proba[n], np.ones((1, 300))
            )[0]
            for n in quality
        }
        tstr = pd.DataFrame({AUPRC: auprc})
        tstr.columns = pd.MultiIndex.from_tuples(tstr.columns)
        raw, _, rows, _, _ = self._setup()
        # one resample stream for both metrics: the TSTR rows' patients
        rows.holdout_keys = tstr_rows.holdout_keys
        tstr_rows.association = rows.association
        both = pd.concat([tstr, raw], axis=1)
        alone = primary.bootstrap_draws(tstr, _spec_utility(tstr), {}, tstr_rows, 40, seed=7)
        spec = primary.resolve_primary(
            ["tstr_macro_auprc", HOLDOUT_CORRELATION_METRIC], both, pd.DataFrame()
        )
        together = primary.bootstrap_draws(both, spec, {}, tstr_rows, 40, seed=7)
        only_tstr = primary.bootstrap_draws(
            both[[AUPRC]], _spec_utility(both[[AUPRC]]), {}, tstr_rows, 40, seed=7
        )
        pd.testing.assert_frame_equal(alone["utility"], only_tstr["utility"])
        # the correlation metric is a fidelity metric: on the shared resamples
        # it gets its own type score and leaves the utility draws as they were
        pd.testing.assert_frame_equal(together["utility"], alone["utility"])
        assert together["fidelity"]["good"].std() > 0

    def test_a_ranked_dataset_without_a_matrix_turns_the_resampling_off(self, caplog):
        raw, spec, rows, _, _ = self._setup(replicates=2)
        names = list(raw.index)
        assert primary.noise_models(spec, rows, names)[HOLDOUT_CORRELATION_METRIC] == (
            primary.NOISE_HOLDOUT
        )
        del rows.association.synthetic["weak__rep1"]
        assert primary.noise_models(spec, rows, names)[HOLDOUT_CORRELATION_METRIC] == (
            primary.NOISE_SEEDS
        )
        draws = primary.bootstrap_draws(raw, spec, {}, rows, 20, seed=0)
        assert np.isfinite(draws["fidelity"].to_numpy()).all()
        assert not rows.association.cache and "no matrix for weak__rep1" in caplog.text
        # left out of the table (not ranked), it no longer matters
        kept = raw.drop(index=[n for n in names if n.startswith("weak")])
        primary.bootstrap_draws(kept, spec, {}, rows, 20, seed=0)
        assert len(rows.association.cache) == 20
