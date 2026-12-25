"""Ordinal columns are modelled as codes; what people read shows the source's labels.

Covers the shareable copies in ``released/`` (new ones, and those an earlier
version wrote with codes) and the names of the protected groups in the
fairness and privacy tables. In both, the scores must not move.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthdata.config import (
    Config,
    DataConfig,
    FrameworkSelectionConfig,
    LogDisparityConfig,
    PrivacyAttacksConfig,
)
from synthdata.data import (
    encode_ordinal_columns,
    load_dataset,
    ordinal_group_names,
    restore_ordinal_labels,
)
from synthdata.evaluation import custom_eval
from synthdata.evaluation.external import ExternalDatasetError, load_external_datasets
from synthdata.evaluation.privacy_attacks import run_privacy_attack_evaluation
from synthdata.generation import record
from synthdata.generation.pipeline import run_generation
from synthdata.utils import SUPERSEDED_DIRNAME

pytestmark = pytest.mark.unit

AGES = ["[0-10)", "[10-20)", "[20-30)", "[30-40)"]
#: Number labels that overlap with the codes 0 to 2, so a file cannot tell them apart.
STAGES = [1, 2, 3]
ORDERS = {"age": AGES, "stage": STAGES}


class TestRestoreLabels:
    def test_undoes_the_encoding_and_keeps_blanks(self):
        source = pd.DataFrame(
            {"age": [AGES[2], None, AGES[0]], "stage": [3, 1, None], "x": [0.5, 1.5, 2.5]}
        )
        out = restore_ordinal_labels(encode_ordinal_columns(source, ORDERS), ORDERS)
        # Whole-number labels are written as such, also next to a blank.
        assert out.to_csv(index=False) == "age,stage,x\n[20-30),3,0.5\n,1,1.5\n[0-10),,2.5\n"

    def test_true_false_labels(self):
        out = restore_ordinal_labels(pd.DataFrame({"flag": [1.0, 0.0]}), {"flag": [False, True]})
        assert out["flag"].tolist() == [True, False]

    @pytest.mark.parametrize("code", [4, -1, 1.5])
    def test_a_code_without_a_label_is_refused(self, code):
        with pytest.raises(ValueError, match="invalid model-space code"):
            restore_ordinal_labels(pd.DataFrame({"age": [0, code]}), ORDERS)


class TestGroupNames:
    def test_levels(self):
        names = ordinal_group_names(AGES)
        assert names["2"] == names["2.0"] == "[20-30)"

    def test_bins_follow_the_metrics_upper_edge_rule(self):
        # pd.cut(..., include_lowest=True): codes 0-1, 2 and 3.
        assert ordinal_group_names(AGES, [0, 1, 2, 3]) == {
            "0-1": "[0-10) to [10-20)",
            "2-2": "[20-30)",
            "3-3": "[30-40)",
        }

    def test_a_bin_without_a_level_and_fractional_edges(self):
        names = ordinal_group_names(AGES, [-0.5, 0.5, 3.5, 9.5])
        assert list(names.values()) == ["[0-10)", "[10-20) to [30-40)", "no level (3.51-9.50)"]

    def test_groups_that_would_share_a_name_keep_their_codes(self):
        assert ordinal_group_names([1, "1", 2]) == {}


@pytest.fixture
def coded(tmp_path):
    """A dataset loaded from a CSV, with an ordinal column that keeps only its indicator."""
    rng = np.random.default_rng(0)
    n = 200
    source = pd.DataFrame(
        {
            "age": rng.choice(AGES, n),
            "stage": rng.choice(STAGES, n),
            "score": rng.integers(0, 3, n),
            "rare": np.where(rng.random(n) < 0.1, rng.choice(AGES, n), None),
            "target": rng.choice(["no", "yes"], n),
        }
    )
    source.to_csv(tmp_path / "source.csv", index=False)
    rows = [{"column": c, "kind": "categorical", "ordinal_order": ""} for c in source]
    schema = pd.DataFrame(rows).set_index("column")
    for column, order in {
        **ORDERS,
        "score": [0, 1, 2],
        "rare": AGES,
        "target": ["no", "yes"],
    }.items():
        schema.loc[column, "ordinal_order"] = json.dumps(order)
    schema.to_csv(tmp_path / "schema.csv")
    cfg = Config(
        name="t",
        data=DataConfig(
            source="csv",
            path=str(tmp_path / "source.csv"),
            target_column="target",
            variable_schema_path=str(tmp_path / "schema.csv"),
            data_dir=str(tmp_path / "data"),
        ),
    )
    return load_dataset(cfg)


def test_every_column_encoded_at_load_is_listed(coded):
    # "rare" keeps only its indicator but comes back in the released copy; the
    # target keeps its own values, so it must not be decoded. The labels of
    # "score" are its codes.
    assert coded.ordinal_category_orders["score"] == [0, 1, 2]
    assert "rare" in coded.indicator_only_values
    assert "rare" not in coded.ordinal_category_orders
    assert coded.encoded_ordinal_orders == {**ORDERS, "rare": AGES}


@pytest.fixture
def one_model(make_config, make_dataset, mocker):
    """ctgan only, its fit replaced by a fixed frame with two ordinal columns."""
    mocker.patch("synthdata.generation.tabpfn_backend.set_model_version")
    cfg = make_config()
    cfg.generation.tabpfn.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.synthcity.names = ["ctgan"]
    cfg.generation.match_class_prior = False
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "age": rng.integers(0, 4, 60),
            "stage": rng.integers(0, 3, 60),
            "x": rng.normal(size=60),
            "age__missing": rng.integers(0, 2, 60),
            "target": rng.integers(0, 2, 60),
        }
    )
    dataset = make_dataset(
        df=df, nominal_columns=["age__missing"], ordinal_columns=["age", "stage"]
    )
    dataset.encoded_ordinal_orders = dict(ORDERS)
    dataset.missing_indicator_columns = {"age__missing": "age"}
    dataset.train_imputed_df = dataset.train_df.copy()
    mocker.patch("synthdata.generation.synthcity_backend.make_loader")
    fit = mocker.patch(
        "synthdata.generation.synthcity_backend.fit_generate",
        side_effect=lambda *args, **kwargs: dataset.train_df.reset_index(drop=True),
    )
    return cfg, dataset, fit


def _files(cfg) -> tuple[Path, Path]:
    out = Path(cfg.generation.output_dir)
    return out / "ctgan__rep1.csv", out / "released" / "ctgan__rep1.csv"


def _as_an_earlier_version_left_it(cfg) -> bytes:
    """Replace the released copy by one with codes, and the record by one that says nothing."""
    out = Path(cfg.generation.output_dir)
    scored_path, released = _files(cfg)
    # As text, so that no number changes on the way.
    scored = pd.read_csv(scored_path, dtype=str)
    coded_copy = scored.drop(columns="age__missing")
    coded_copy["age"] = coded_copy["age"].where(scored["age__missing"] != "1")
    coded_copy.to_csv(released, index=False)
    stored = record.read_record(out)
    del stored["datasets"]["ctgan__rep1"]["released_labels"]
    record.record_path(out).write_text(json.dumps(stored))
    return released.read_bytes()


def test_released_copy_has_labels_and_the_scored_set_keeps_codes(one_model):
    cfg, dataset, _ = one_model
    run_generation(cfg, dataset)
    scored_path, released_path = _files(cfg)

    scored, released = pd.read_csv(scored_path), pd.read_csv(released_path)
    pd.testing.assert_frame_equal(
        scored, dataset.train_df.reset_index(drop=True), check_dtype=False
    )
    blank = scored["age__missing"] == 1
    assert released["age"].isna().equals(blank)
    assert released["age"][~blank].tolist() == [AGES[c] for c in scored["age"][~blank]]
    assert released["stage"].tolist() == [STAGES[c] for c in scored["stage"]]


def test_a_dataset_without_gaps_gets_a_released_copy_too(one_model):
    # Nothing to blank, but generation/ holds codes only.
    cfg, dataset, _ = one_model
    dataset.missing_indicator_columns = {}
    run_generation(cfg, dataset)
    released = pd.read_csv(_files(cfg)[1])
    assert set(released["age"]) <= set(AGES)


def test_a_rerun_relabels_an_earlier_release_once_without_a_new_fit(one_model, monkeypatch):
    from synthdata import utils

    cfg, dataset, fit = one_model
    run_generation(cfg, dataset)
    scored_path, released_path = _files(cfg)
    expected, scored = released_path.read_bytes(), scored_path.read_bytes()
    before = _as_an_earlier_version_left_it(cfg)
    assert before != expected

    # The second and third run: number labels must not be taken for codes again.
    for _ in range(2):
        monkeypatch.setattr(utils, "_WRITTEN_BY_THIS_RUN", set())
        run_generation(cfg, dataset)
        assert released_path.read_bytes() == expected
    assert fit.call_count == 1
    assert scored_path.read_bytes() == scored
    kept = list(
        (Path(cfg.generation.output_dir) / SUPERSEDED_DIRNAME).glob("*/released/ctgan__rep1.csv")
    )
    assert [path.read_bytes() for path in kept] == [before]


def test_an_earlier_release_that_does_not_hold_codes_is_left_alone(one_model):
    cfg, dataset, _ = one_model
    run_generation(cfg, dataset)
    scored_path, released_path = _files(cfg)
    _as_an_earlier_version_left_it(cfg)
    released_path.write_text("age,stage\nedited by hand,1\n")
    run_generation(cfg, dataset)
    assert released_path.read_text() == "age,stage\nedited by hand,1\n"


@pytest.fixture
def protected(make_dataset):
    rng = np.random.default_rng(0)
    n = 1200
    df = pd.DataFrame({"x": rng.normal(size=n), "age": rng.integers(0, 4, n)})
    logit = 2 * df["x"] + 1.2 * (df["age"] - 1.5)
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    dataset = make_dataset(df=df, ordinal_columns=["age"], protected_columns=["age"])
    dataset.train_imputed_df, dataset.test_imputed_df = dataset.train_df, dataset.test_df
    return dataset


def _evaluate(dataset, config=None):
    """Fairness gaps, log disparity and per-group privacy of a noisy copy of train."""
    rng = np.random.default_rng(1)
    synthetic = dataset.train_df.assign(age=rng.integers(0, 4, len(dataset.train_df)))
    selection = FrameworkSelectionConfig()
    gaps = custom_eval.run_fairness_gap_evaluation({"m": synthetic}, dataset, selection, 0)["m"]
    disparity = custom_eval.run_log_disparity_evaluation(
        {"m": synthetic}, dataset, config or LogDisparityConfig(), selection
    )["m"]
    privacy = run_privacy_attack_evaluation(
        {"m": synthetic},
        dataset,
        PrivacyAttacksConfig(),
        run_anonymeter=False,
        run_distances=True,
        seed=0,
    )["subgroups"]
    return gaps, disparity, privacy


@pytest.mark.parametrize(
    ("bins", "names"),
    [
        (None, AGES),
        ([0, 1, 2, 3], ["[0-10) to [10-20)", "[20-30)", "[30-40)"]),
    ],
)
def test_groups_are_named_by_label_and_no_score_moves(protected, bins, names):
    protected.protected_bins = {"age": bins} if bins else {}
    gaps, disparity, privacy = _evaluate(protected)
    # With a schema that gives the order, the same dataset.
    protected.variable_schema = {
        "age": {"kind": "categorical", "ordinal_order": AGES},
        "target": {"kind": "categorical", "ordinal_order": None},
    }
    named_gaps, named_disparity, named_privacy = _evaluate(protected)

    assert set(named_gaps.gaps["group"]) == set(names)
    assert set(named_privacy["group"]) == set(names)
    groups = named_disparity["leaf_results"]["age__GROUP"]
    assert set(groups) == set(names)

    assert named_gaps.errors == gaps.errors
    # Rows may come in another order; every number is the same.
    pd.testing.assert_frame_equal(
        named_privacy.drop(columns="group"), privacy.drop(columns="group")
    )
    assert named_disparity["summary_stats"] == pytest.approx(
        disparity["summary_stats"], rel=1e-12, nan_ok=True
    )
    # The sunburst shows the names, in the order of the levels.
    labels = [label for label in named_disparity["report_figure"].data[0].labels if label in names]
    assert labels[: len(names)] == names


def test_names_set_in_the_config_win(protected):
    protected.variable_schema = {"age": {"kind": "categorical", "ordinal_order": AGES}}
    own = {0: "child", 1: "teen", 2: "twenties", 3: "thirties"}
    _, disparity, _ = _evaluate(protected, LogDisparityConfig(protected_map=[own]))
    assert set(disparity["leaf_results"]["age__GROUP"]) == set(own.values())


def _external(tmp_path, frame, reference, orders):
    path = tmp_path / "external.csv"
    frame.to_csv(path, index=False)
    columns = list(reference.columns)
    return load_external_datasets({"own": str(path)}, reference, columns, set(), orders)


@pytest.mark.parametrize(
    "orders", [{"level": AGES}, {"level": [1, 2, 3, 4]}, {"level": [True, False]}]
)
def test_an_external_dataset_with_labels_is_refused_with_the_reason(tmp_path, orders):
    codes = range(len(orders["level"]))
    reference = pd.DataFrame({"level": codes, "x": [0.5] * len(codes)})
    labelled = restore_ordinal_labels(reference, orders)
    with pytest.raises(ExternalDatasetError, match="position codes"):
        _external(tmp_path, labelled, reference, orders)
    # The codes themselves are read as before.
    datasets, _ = _external(tmp_path, reference, reference, orders)
    assert datasets["own__rep1"]["level"].tolist() == list(codes)


def test_external_values_that_could_be_labels_or_codes_get_a_warning(tmp_path, caplog):
    from synthdata.evaluation import external

    reference = pd.DataFrame({"stage": [0, 1, 2]})
    external.logger.addHandler(caplog.handler)
    try:
        _external(tmp_path, pd.DataFrame({"stage": [1, 2, 1]}), reference, ORDERS)
    finally:
        external.logger.removeHandler(caplog.handler)
    assert "could be codes or labels" in caplog.text


def test_a_run_stopped_while_relabelling_never_decodes_twice(one_model, monkeypatch):
    """Number labels look like codes, so the record must tell which file is there."""
    from synthdata import utils

    cfg, dataset, _ = one_model
    # Only stages 1 and 2 occur in the labelled file: both are codes as well.
    dataset.train_df["stage"] = dataset.train_df["stage"].clip(upper=1)
    dataset.train_imputed_df = dataset.train_df.copy()
    run_generation(cfg, dataset)
    released_path = _files(cfg)[1]
    expected = released_path.read_bytes()

    def rerun():
        monkeypatch.setattr(utils, "_WRITTEN_BY_THIS_RUN", set())
        run_generation(cfg, dataset)

    note = record.note_release_has_labels

    def stopped_after_the_swap(output_dir, name, once_it_is=None):
        if once_it_is is None:
            raise RuntimeError("stopped")
        note(output_dir, name, once_it_is)

    def stopped_before_the_swap(output_dir, name, once_it_is=None):
        note(output_dir, name, once_it_is)
        raise RuntimeError("stopped")

    for stop in (stopped_after_the_swap, stopped_before_the_swap):
        before = _as_an_earlier_version_left_it(cfg)
        monkeypatch.setattr(record, "note_release_has_labels", stop)
        rerun()
        swapped = stop is stopped_after_the_swap
        assert released_path.read_bytes() == (expected if swapped else before)
        monkeypatch.setattr(record, "note_release_has_labels", note)
        rerun()
        assert released_path.read_bytes() == expected


def test_bad_log_disparity_bins_fail_that_metric_only(protected):
    protected.variable_schema = {"age": {"kind": "categorical", "ordinal_order": AGES}}
    _, disparity, _ = _evaluate(protected, LogDisparityConfig(protected_bins=[[5]]))
    assert disparity["error_type"] == "ValueError"
