"""An ordinal target is scored with quadratic-weighted kappa, in its declared order.

The metric itself is checked in ``test_tstr.py``; here, that a target declared
ordinal in the config reaches it in the holdout TSTR, in HPO and in the
ranking's bootstrap, whatever its values look like.
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from synthdata.config import Config, DataConfig, FrameworkSelectionConfig, HPOConfig
from synthdata.data import load_dataset
from synthdata.evaluation import primary
from synthdata.evaluation.custom_eval import run_tstr_evaluation
from synthdata.evaluation.tstr import class_ranks, tstr_predictor
from synthdata.generation.hpo import build_hpo_eval_fn, run_study
from synthdata.generation.record import StaleOutputsError

pytestmark = pytest.mark.unit

#: Low to high, which is neither their alphabetical nor their reversed order.
LEVELS = ["mild", "severe", "critical"]


def _frame(levels, n=240, seed=0):
    """Rows whose target follows ``x`` with enough noise for near and far misses."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    code = np.digitize(x + rng.normal(scale=0.8, size=n), [-0.6, 0.6])
    return pd.DataFrame(
        {"x": x, "z": rng.normal(size=n), "target": np.array(levels, dtype=object)[code]}
    ).infer_objects()


@pytest.fixture
def load(tmp_path):
    """Load a table whose target has the given levels and declared order."""

    def _load(levels, order, **legacy):
        _frame(levels).to_csv(tmp_path / "raw.csv", index=False)
        data = {"source": "csv", "path": str(tmp_path / "raw.csv"), "target_column": "target"}
        if legacy:
            data |= {"nominal_columns": [], **legacy}
        else:
            schema = pd.DataFrame(
                {
                    "column": ["x", "z", "target"],
                    "kind": ["continuous", "continuous", "categorical"],
                    "ordinal_order": ["", "", json.dumps(order) if order else ""],
                }
            )
            schema.to_csv(tmp_path / "schema.csv", index=False)
            data["variable_schema_path"] = str(tmp_path / "schema.csv")
        cfg = Config(name="toy", data=DataConfig(data_dir=str(tmp_path / "data"), **data))
        return load_dataset(cfg)

    return _load


@pytest.mark.parametrize("levels", [LEVELS, [3, 1, 2], ["10", "9", "8"]])
def test_the_schema_order_of_the_target_is_kept(load, levels):
    dataset = load(levels, levels)
    # Its values stay as they are: only features are replaced by codes.
    assert {str(v) for v in dataset.full_df["target"]} == {str(v) for v in levels}
    assert dataset.target_order == levels


def test_a_nominal_target_has_no_order(load):
    assert load(LEVELS, None).target_order is None


def test_a_target_value_missing_from_the_order_stops_the_load(load):
    with pytest.raises(ValueError, match="target.*critical"):
        load(LEVELS, LEVELS[:2])


def test_the_older_config_keys_give_an_order_too(load, caplog):
    coded = load(
        LEVELS, None, ordinal_columns=["target"], ordinal_column_categories={"target": LEVELS}
    )
    assert coded.target_order == [0, 1, 2]
    assert set(coded.full_df["target"]) == {0, 1, 2}
    assert load([10, 2, 1], None, ordinal_columns=["target"]).target_order == [1, 2, 10]
    # Text without a declared order: loads as before, and says what it means.
    assert load(LEVELS, None, ordinal_columns=["target"]).target_order is None
    assert "scored as nominal" in caplog.text


@pytest.mark.parametrize(
    ("classes", "order"),
    [([1.0, 2.0], [2, 1]), (["1", "2"], [2, 1]), ([False, True], ["True", "False"])],
)
def test_levels_match_however_a_file_was_read(classes, order):
    assert class_ranks(classes, order).tolist() == [1, 0]


def _kappas(fit_df, score_df, order):
    """Unweighted and quadratic kappa of the fixed classifier, by scikit-learn alone."""
    classes = sorted(LEVELS)
    y, predict_proba = tstr_predictor(fit_df, score_df, "target", [], classes)
    y, predicted = (
        np.array([order.index(classes[c]) for c in codes])
        for codes in (y, predict_proba(0).argmax(axis=1))
    )
    return [
        cohen_kappa_score(y, predicted, weights=w, labels=range(len(order)))
        for w in (None, "quadratic")
    ]


#: The declared order, and one with a level no row has: its neighbours are two steps apart.
ORDERS = [LEVELS, ["mild", "moderate", "severe", "critical"]]


def _scores(dataset):
    dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
    return run_tstr_evaluation(
        {"copy": dataset.train_df}, dataset, FrameworkSelectionConfig(), n_seeds=1, seed=0
    )


@pytest.mark.parametrize("order", ORDERS)
def test_holdout_tstr_weights_kappa_and_changes_nothing_else(load, order):
    ordinal, nominal = load(LEVELS, order), load(LEVELS, None)
    weighted, unweighted = _scores(ordinal), _scores(nominal)
    plain, quadratic = _kappas(ordinal.train_df, ordinal.test_df, order)
    assert abs(plain - quadratic) > 0.02
    assert weighted["scores"]["copy"].kappa == pytest.approx(quadratic, abs=1e-12)
    assert unweighted["scores"]["copy"].kappa == pytest.approx(plain, abs=1e-12)
    # The same fit: the order is no input of the classifier.
    np.testing.assert_array_equal(
        weighted["scores"]["copy"].holdout_proba, unweighted["scores"]["copy"].holdout_proba
    )
    assert weighted["classes"] == unweighted["classes"]


@pytest.mark.parametrize("order", ORDERS)
def test_the_ranking_bootstrap_uses_the_same_kappa(load, order):
    dataset = load(LEVELS, order)
    result = _scores(dataset)
    n = len(dataset.test_df)
    rows = primary.holdout_rows(np.arange(n), result, None, None, dataset.target_order)
    # Weight 1 for every holdout row: the "resample" is the holdout itself.
    draw = primary._metric_draws(rows, "tstr_kappa", "copy", np.ones((1, n)), None, None)
    assert draw[0] == pytest.approx(result["scores"]["copy"].kappa, abs=1e-12)
    gap = primary._holdout_score(rows, "kappa", rows.y_true, rows.proba["copy"], np.ones((1, n)))
    assert gap[0] == pytest.approx(result["scores"]["copy"].kappa, abs=1e-12)


@pytest.mark.parametrize("order", ORDERS)
def test_hpo_scores_an_ordinal_target_as_the_holdout_does(order):
    search, tuning = _frame(LEVELS), _frame(LEVELS, seed=1)
    hpo_cfg = HPOConfig(objective="tstr_kappa", tstr_seeds=1)
    for declared in (order, None):
        evaluate = build_hpo_eval_fn(
            search, tuning, "target", [], [], True, [], hpo_cfg, 0, target_order=declared
        )
        plain, quadratic = _kappas(search, tuning, order)
        row = evaluate.headroom["tstr_kappa"]
        assert row["trtr"] == pytest.approx(quadratic if declared else plain, abs=1e-12)
        assert row.get("weights") == ("quadratic" if declared else None)


def test_two_classes_in_the_data_need_no_weights():
    frame = _frame(LEVELS).query("target != 'critical'")
    evaluate = build_hpo_eval_fn(
        frame[:120], frame[120:], "target", [], [], True, [], HPOConfig(), 0, target_order=LEVELS
    )
    assert "weights" not in evaluate.headroom["tstr_kappa"]


def test_a_headroom_skip_on_unweighted_kappa_is_not_reused(tmp_path):
    def skipped(z, weights):
        row = {"trtr": 0.1, "chance": 0.0, "se": 0.1, "z": z} | weights
        cfg = HPOConfig(objective="tstr_kappa", n_trials=1)
        return run_study("hpo_m", lambda t: 0.0, cfg, tmp_path, 0, headroom={"tstr_kappa": row})

    assert skipped(1.0, {}) == {}
    with pytest.raises(StaleOutputsError, match="scored with unweighted kappa"):
        skipped(9.0, {"weights": "quadratic"})


WEIGHTED = {"tstr_kappa": {"trtr": 0.8, "chance": 0.0, "se": 0.01, "z": 80.0}}
UNWEIGHTED = {"tstr_kappa": dict(WEIGHTED["tstr_kappa"])}
WEIGHTED["tstr_kappa"]["weights"] = "quadratic"


@pytest.mark.parametrize(
    ("objective", "before", "after", "stops"),
    [
        ("tstr_kappa", UNWEIGHTED, WEIGHTED, True),
        ("tstr_kappa", WEIGHTED, WEIGHTED, False),
        ("tstr_kappa", UNWEIGHTED, UNWEIGHTED, False),
        # The order was taken out of the config between the two runs.
        ("tstr_kappa", WEIGHTED, UNWEIGHTED, True),
        ("tstr_macro_auprc", UNWEIGHTED, WEIGHTED, False),
    ],
)
def test_a_search_on_unweighted_kappa_is_not_continued(tmp_path, objective, before, after, stops):
    def search(n_trials, headroom):
        cfg = HPOConfig(
            objective=objective,
            n_trials=n_trials,
            refit_seeds=0,
            enqueue_defaults=False,
            skip_without_headroom=False,
        )

        def fit(trial):
            trial.set_user_attr("constraints", [-1.0])
            return trial.suggest_float("a", 0, 1)

        return run_study("hpo_m", fit, cfg, tmp_path, 0, headroom=headroom)

    search(2, before)
    if stops:
        with pytest.raises(StaleOutputsError, match="scored with (unweighted|quadratic) kappa"):
            search(3, after)
    else:
        assert search(3, after)
