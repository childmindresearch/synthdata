"""The transfer gap inside the pipeline: its columns, its place in the ranking
and its noise in the ranking bootstrap.

The metric's known answers are in test_transfer_gap.py. These tests check
that the evaluation computes the same values, that the gap is reported in
every run but ranked only when ``evaluation.primary_metrics`` names it, and
that its bootstrap draws are centred on the point value, paired between
datasets on the holdout and reproducible. Only generated data is used.
"""

import numpy as np
import pandas as pd
import pytest

from synthdata.config import DEFAULT_PRIMARY_METRICS, FrameworkSelectionConfig
from synthdata.evaluation import primary, transfer_gap
from synthdata.evaluation.combine import _tstr_frames
from synthdata.evaluation.custom_eval import (
    build_tstr_table,
    dataset_tstr_scores,
    run_tstr_evaluation,
)
from synthdata.evaluation.tstr import tstr_scores

pytestmark = pytest.mark.unit

CLASSES = [0, 1, 2]
KW = {"target": "y", "nominal_columns": ["site"], "classes": CLASSES, "seeds": [0]}
GAP = ("custom", "utility", "transfer_gap_kappa")
COPY, MARGINALS = "baseline_train_copy", "baseline_marginals"


def _draw(n: int, seed: int, noisy_labels: bool = True) -> pd.DataFrame:
    """Three-class rows from one fixed process (as in test_transfer_gap.py)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    site = rng.integers(0, 3, n)
    logits = x @ np.array([[2.0, -1.0, 0.0], [0.0, 1.5, -1.5], [-1.0, 0.0, 2.0]])
    logits = logits + np.array([[0.8, 0.0, -0.8], [0.0, 0.0, 0.0], [-0.8, 0.0, 0.8]])[site]
    if noisy_labels:
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        y = np.array([rng.choice(3, p=row) for row in p])
    else:
        y = logits.argmax(axis=1)
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["site"] = site
    frame["y"] = y
    return frame


@pytest.fixture(scope="module")
def tstr_result() -> dict:
    """What ``run_tstr_evaluation`` returns, built from its own parts: a
    train copy, independent columns, a fresh draw and a too-clean dataset,
    plus one dataset that cannot be split (a single class)."""
    train, holdout = _draw(900, 1), _draw(500, 2)
    rng = np.random.default_rng(4)
    datasets = {
        COPY: train,
        MARGINALS: pd.DataFrame({c: rng.permutation(train[c].to_numpy()) for c in train.columns}),
        "fresh": _draw(900, 3),
        "clean": _draw(900, 5, noisy_labels=False),
        "collapsed": _draw(900, 6).assign(y=0),
    }
    fits = {name: dataset_tstr_scores(frame, holdout, **KW) for name, frame in datasets.items()}
    with_own = {name: f for name, f in fits.items() if f.tsts is not None}
    return {
        "scores": {name: f.tstr for name, f in fits.items()},
        "tsts": {name: f.tsts for name, f in with_own.items()},
        "part_tstr": {name: f.part_tstr for name, f in with_own.items()},
        "own_keys": {name: f.own_keys for name, f in with_own.items()},
        "reference": tstr_scores(train, holdout, "y", ["site"], CLASSES, [0], keep_rows=True),
        "classes": ["0", "1", "2"],
        "holdout_rows": len(holdout),
    }


def _raw(tstr_result: dict) -> pd.DataFrame:
    raw, _ = _tstr_frames(tstr_result, list(tstr_result["scores"]))
    return raw


def _rows(tstr_result: dict) -> primary.HoldoutRows:
    keys = np.arange(tstr_result["holdout_rows"])
    return primary.holdout_rows(keys, tstr_result, None, None, target_order=None)


class TestTables:
    def test_table_columns_follow_the_formula(self, tstr_result):
        table = build_tstr_table(tstr_result)
        assert set(transfer_gap.GAP_METRICS) | set(transfer_gap.REPORTED_COLUMNS) <= set(table)
        for score in transfer_gap.SCORES:
            trtr, tstr = table[f"trtr_{score}"], table[f"tstr_{score}"]
            tsts, part = table[f"tsts_{score}"], table[f"part_tstr_{score}"]
            # One real reference for every dataset.
            assert trtr.nunique() == 1
            usable = table.index != "collapsed"
            np.testing.assert_allclose(table[f"tstr_gap_{score}"], (trtr - tstr).abs())
            np.testing.assert_allclose(
                table.loc[usable, f"tsts_gap_{score}"], (tsts - part).abs()[usable]
            )
            np.testing.assert_allclose(
                table.loc[usable, f"transfer_gap_{score}"],
                ((trtr - tstr).abs() + (tsts - part).abs())[usable],
            )
            np.testing.assert_allclose(table[f"trtr_minus_tstr_{score}"], trtr - tstr)
            np.testing.assert_allclose(
                table.loc[usable, f"tsts_minus_part_tstr_{score}"], (tsts - part)[usable]
            )

    def test_copy_of_all_train_rows_has_no_tstr_gap_and_the_order_is_as_planted(self, tstr_result):
        table = build_tstr_table(tstr_result)
        assert table.loc[COPY, "tstr_gap_kappa"] == 0.0
        total = table["transfer_gap_kappa"]
        assert total[COPY] < total["clean"] < total[MARGINALS]
        assert total["fresh"] < total["clean"]

    def test_dataset_without_a_tsts_fit_has_a_missing_total(self, tstr_result):
        table = build_tstr_table(tstr_result)
        assert np.isnan(table.loc["collapsed", "transfer_gap_kappa"])
        assert np.isnan(table.loc["collapsed", "tsts_gap_kappa"])
        assert table.loc["collapsed", "tstr_gap_kappa"] > 0

    def test_combined_table_has_the_terms_as_utility_columns(self, tstr_result):
        raw, oriented = _tstr_frames(tstr_result, list(tstr_result["scores"]))
        for metric in transfer_gap.GAP_METRICS:
            assert ("custom", "utility", metric) in raw.columns
            # Outside the composite: reported, ranked only as a primary metric.
            assert ("custom", "utility", metric) not in oriented.columns

    def test_result_without_a_reference_has_no_gap_columns(self, tstr_result):
        without = {k: v for k, v in tstr_result.items() if k != "reference"}
        assert not set(transfer_gap.GAP_METRICS) & set(build_tstr_table(without).columns)
        assert GAP not in _raw(without).columns


class TestRanking:
    def test_not_a_default_primary_metric(self):
        assert not set(transfer_gap.GAP_METRICS) & set(DEFAULT_PRIMARY_METRICS)

    def test_named_as_primary_it_is_anchored_lower_is_better(self, tstr_result):
        raw = _raw(tstr_result).drop(index="collapsed")
        spec = primary.resolve_primary(["transfer_gap_kappa"], raw, pd.DataFrame())
        assert spec.columns == [GAP]
        assert spec.signs[GAP] == -1.0
        anchored = primary.point_scores(raw, spec, {"utility": 1})["anchored"][GAP]
        assert anchored[COPY] == pytest.approx(1.0)
        assert anchored[MARGINALS] == pytest.approx(0.0)
        assert anchored[MARGINALS] < anchored["clean"] < anchored["fresh"] <= 1.05

    def test_every_term_and_score_can_be_named(self, tstr_result):
        raw = _raw(tstr_result).drop(index="collapsed")
        spec = primary.resolve_primary(list(transfer_gap.GAP_METRICS), raw, pd.DataFrame())
        assert len(spec.columns) == len(transfer_gap.GAP_METRICS)
        assert set(spec.signs.values()) == {-1.0}


class TestBootstrap:
    def _draws(self, tstr_result, metrics, n_draws=300, seed=0, rows=None):
        raw = _raw(tstr_result).drop(index="collapsed")
        spec = primary.resolve_primary(metrics, raw, pd.DataFrame())
        rows = _rows(tstr_result) if rows is None else rows
        return raw, spec, primary.bootstrap_draws(raw, spec, {"utility": 1}, rows, n_draws, seed)

    def test_holdout_rows_carry_the_fits(self, tstr_result):
        rows = _rows(tstr_result)
        assert rows.reference_proba is not None
        assert set(rows.part_proba) == set(rows.own) == {COPY, MARGINALS, "fresh", "clean"}
        labels, proba, keys = rows.own["fresh"]
        assert len(labels) == len(proba) == len(keys) == 180  # 20% of 900 rows

    def test_noise_label_is_the_holdout_resample(self, tstr_result):
        raw, spec, _ = self._draws(tstr_result, ["transfer_gap_kappa"], n_draws=5)
        labels = primary.noise_models(spec, _rows(tstr_result), list(raw.index))
        assert labels == {"transfer_gap_kappa": primary.NOISE_HOLDOUT}

    def test_baselines_are_separated_and_the_planted_order_holds_in_the_draws(self, tstr_result):
        _, spec, draws = self._draws(tstr_result, ["transfer_gap_kappa"])
        assert primary.unseparated_metrics(draws["span"]) == {}
        utility = draws["utility"]
        # Anchored on the baselines of the same draw.
        assert np.allclose(utility[COPY], 1.0) and np.allclose(utility[MARGINALS], 0.0)
        assert (utility["fresh"] > utility["clean"]).mean() > 0.95
        assert (utility["clean"] > 0).mean() > 0.95

    def test_draws_are_centred_on_the_point_value(self, tstr_result):
        """Each term's draws have the point value as their mean (up to the
        cut at 0), so the bootstrap does not carry the upward bias of an
        absolute value recomputed on a resample."""
        raw = _raw(tstr_result).drop(index="collapsed")
        rows = _rows(tstr_result)
        names = list(raw.index)
        n = len(rows.holdout_keys)
        rng = np.random.default_rng(0)
        w_hold = rng.multinomial(n, np.full(n, 1 / n), 400).astype(float)
        for i, name in enumerate(names):
            w_own = primary._own_row_weights(rows, name, 0, 0, 400)
            signed = primary._gap_signed_draws(rows, name, "kappa", w_hold, w_own)
            unit_own = np.ones((1, len(rows.own[name][0])))
            point = primary._gap_signed_draws(rows, name, "kappa", np.ones((1, n)), unit_own)[:, 0]
            # The point values are the table's.
            assert abs(point[0]) == pytest.approx(
                raw.iloc[i][("custom", "utility", "tstr_gap_kappa")]
            )
            assert abs(point[1]) == pytest.approx(
                raw.iloc[i][("custom", "utility", "tsts_gap_kappa")]
            )
            total = primary._gap_draws("transfer_gap", signed, point)
            assert total.min() >= 0
            naive = np.abs(signed).sum(axis=0).mean()
            assert abs(point).sum() <= total.mean() + 1e-12
            assert total.mean() - abs(point).sum() <= max(naive - abs(point).sum(), 0) + 1e-12

    def test_train_copy_of_every_train_row_has_no_noise_in_its_tstr_term(self, tstr_result):
        """Its fit is the reference's fit, so the two holdout scores are the
        same on every resample."""
        rows = _rows(tstr_result)
        n = len(rows.holdout_keys)
        w = np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), 50).astype(float)
        signed = primary._gap_signed_draws(rows, COPY, "kappa", w, None)
        assert np.all(signed[0] == 0)
        assert np.isnan(signed[1]).all()

    def test_same_seed_same_draws_and_another_seed_differs(self, tstr_result):
        a = self._draws(tstr_result, ["transfer_gap_kappa"], 60, seed=3)[2]["utility"]
        b = self._draws(tstr_result, ["transfer_gap_kappa"], 60, seed=3)[2]["utility"]
        c = self._draws(tstr_result, ["transfer_gap_kappa"], 60, seed=4)[2]["utility"]
        pd.testing.assert_frame_equal(a, b)
        assert not np.allclose(a["fresh"], c["fresh"])

    def test_holdout_resamples_do_not_depend_on_whether_the_gap_is_ranked(self, tstr_result):
        """The own-row resamples come from random streams of their own."""
        alone = self._draws(tstr_result, ["tstr_macro_auprc"], 60, seed=5)[2]["utility"]
        raw = _raw(tstr_result).drop(index="collapsed")
        spec = primary.resolve_primary(["tstr_macro_auprc"], raw, pd.DataFrame())
        both_spec = primary.resolve_primary(
            ["tstr_macro_auprc", "transfer_gap_kappa"], raw, pd.DataFrame()
        )
        rows = _rows(tstr_result)
        again = primary.bootstrap_draws(raw, spec, {"utility": 1}, rows, 60, 5)["utility"]
        pd.testing.assert_frame_equal(alone, again)
        span = primary.bootstrap_draws(raw, both_spec, {"utility": 1}, rows, 60, 5)["span"]
        alone_span = primary.bootstrap_draws(raw, spec, {"utility": 1}, rows, 60, 5)["span"]
        auprc = ("custom", "utility", "tstr_macro_auprc")
        np.testing.assert_allclose(span[auprc], alone_span[auprc])

    def test_dataset_without_own_rows_keeps_its_table_value(self, tstr_result):
        """Without the per-row outputs of a dataset's TSTS fit its total
        cannot be resampled: its value is the table's in every draw (its
        anchored score still moves with the baselines'), and the other
        datasets are resampled as before."""
        rows = _rows(tstr_result)
        del rows.own["clean"], rows.part_proba["clean"]
        raw, _, draws = self._draws(tstr_result, ["transfer_gap_kappa"], 80, rows=rows)
        full = self._draws(tstr_result, ["transfer_gap_kappa"], 80)[2]
        np.testing.assert_allclose(draws["span"], full["span"])
        np.testing.assert_allclose(draws["utility"]["fresh"], full["utility"]["fresh"])
        assert not np.allclose(draws["utility"]["clean"], full["utility"]["clean"])
        # anchored = 1 - (value - copy) / span for a lower-is-better metric, so
        # (1 - anchored) * span = value - copy. With the value fixed, only the
        # copy's draws move it; resampled, the value's own noise adds to that.
        fixed = (1 - draws["utility"]["clean"]) * draws["span"][GAP]
        moving = (1 - full["utility"]["clean"]) * full["span"][GAP]
        assert fixed.std() < moving.std()


def test_run_tstr_evaluation_fits_one_size_matched_reference(make_dataset):
    """The evaluation returns the reference and the extra fits, and the
    reference is fitted on as many real rows as the datasets have."""
    frame = _draw(400, 7).rename(columns={"y": "target"})
    dataset = make_dataset(df=frame)
    dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
    train, test = dataset.train_df, dataset.test_df
    half = train.sample(n=len(train) // 2, random_state=0)
    result = run_tstr_evaluation(
        {"half": half}, dataset, FrameworkSelectionConfig(), 1, 0, reference_rows=len(half)
    )
    assert set(result) >= {"scores", "tsts", "part_tstr", "own_keys", "reference", "classes"}
    from synthdata.evaluation.sizes import size_matched_real_rows

    classes = sorted(train["target"].unique())
    expected = tstr_scores(
        size_matched_real_rows(train, len(half), 0, "target"),
        test,
        "target",
        dataset.nominal_columns,
        classes,
        [0],
    )
    assert result["reference"].kappa == pytest.approx(expected.kappa, abs=1e-12)
    whole = tstr_scores(train, test, "target", dataset.nominal_columns, classes, [0])
    all_rows = run_tstr_evaluation({"half": half}, dataset, FrameworkSelectionConfig(), 1, 0)
    assert all_rows["reference"].kappa == pytest.approx(whole.kappa, abs=1e-12)
    table = build_tstr_table(result)
    assert table.loc["half", "trtr_kappa"] == pytest.approx(expected.kappa, abs=1e-12)


def test_a_failed_reference_fit_costs_the_gap_only(make_dataset, monkeypatch, caplog):
    """The reference is one fit for the whole run. When it fails, the
    datasets keep their TSTR and TSTS and the gap columns are left out."""
    from synthdata.evaluation import custom_eval

    frame = _draw(300, 7).rename(columns={"y": "target"})
    dataset = make_dataset(df=frame)
    dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df

    def boom(*args, **kwargs):
        raise ValueError("no reference rows")

    monkeypatch.setattr(custom_eval, "size_matched_real_rows", boom)
    with caplog.at_level("WARNING"):
        result = run_tstr_evaluation(
            {"copy": dataset.train_df}, dataset, FrameworkSelectionConfig(), 1, 0
        )
    assert result["reference"] is None
    assert "real reference of the transfer gap could not be fitted" in caplog.text
    table = build_tstr_table(result)
    assert np.isfinite(table.loc["copy", "tstr_kappa"])
    assert np.isfinite(table.loc["copy", "tsts_kappa"])
    assert not set(transfer_gap.GAP_METRICS) & set(table.columns)
    assert (
        primary.holdout_rows(
            np.arange(len(dataset.test_df)), result, None, None, None
        ).reference_proba
        is None
    )
