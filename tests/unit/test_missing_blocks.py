"""Unit tests for missing-block detection, labels and block indicators."""

import re

import numpy as np
import pandas as pd
import pytest

from synthdata.data import add_block_indicators, add_missing_indicators, remask_synthetic
from synthdata.missing_blocks import (
    FORM_NOT_GIVEN,
    ITEM_MISSING,
    SKIP_LOGIC,
    describe_patterns,
    find_blocks,
)

pytestmark = pytest.mark.unit


def _clinic(n=600, seed=0):
    """A form skipped by rule, a form not given at random, and scattered gaps."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "uses_substances": rng.choice(["no", "yes"], n),
            "freq_a": rng.integers(0, 5, n).astype(float),
            "freq_b": rng.integers(0, 5, n).astype(float),
            "form_x": rng.normal(size=n),
            "form_y": rng.normal(size=n),
            "form_z": rng.normal(size=n),
            "lab": rng.normal(size=n),
            "target": rng.integers(0, 2, n),
        }
    )
    frame.loc[frame["uses_substances"] == "no", ["freq_a", "freq_b"]] = np.nan
    not_given = rng.random(n) < 0.3
    frame.loc[not_given, ["form_x", "form_y", "form_z"]] = np.nan
    frame.loc[rng.random(n) < 0.03, "form_y"] = np.nan  # a few extra item gaps
    frame.loc[rng.random(n) < 0.2, "lab"] = np.nan
    return frame


FEATURES = ["age", "uses_substances", "freq_a", "freq_b", "form_x", "form_y", "form_z", "lab"]


def test_finds_columns_missing_together():
    blocks = find_blocks(_clinic()[FEATURES].isna())
    assert blocks == [["form_x", "form_y", "form_z"], ["freq_a", "freq_b"]]


def test_labels_skip_logic_forms_and_scattered_gaps():
    table = describe_patterns(_clinic(), FEATURES, exclude_from_rules=["target"]).set_index(
        "columns"
    )
    assert table.loc["freq_a; freq_b", "label"] == SKIP_LOGIC
    assert "uses_substances" in table.loc["freq_a; freq_b", "rule"]
    assert table.loc["form_x; form_y; form_z", "label"] == FORM_NOT_GIVEN
    assert table.loc["form_x; form_y; form_z", "whole_share"] > 0.85
    assert table.loc["lab", "label"] == ITEM_MISSING
    assert table.loc["lab", "kind"] == "column"
    assert table["rule_auc"].loc["lab"] < 0.7


def test_block_flag_covers_whole_rows_and_column_flags_only_the_rest():
    frame = _clinic()
    widened, blocks, covered = add_block_indicators(frame, {"form": ["form_x", "form_y", "form_z"]})
    assert blocks == {"form__missing": ["form_x", "form_y", "form_z"]}
    whole = frame[["form_x", "form_y", "form_z"]].isna().all(axis=1)
    assert widened["form__missing"].eq(whole.astype(int)).all()
    # form_y's extra gaps (~3%) fall below 5% once whole-block rows are left out.
    widened, flags = add_missing_indicators(widened, FEATURES, frame.index, 0.05, covered)
    assert "form_y__missing" not in flags and "form_x__missing" not in flags
    assert "lab__missing" in flags
    # With a lower threshold the leftover gaps get their own flag, without the block rows.
    _, flags = add_missing_indicators(frame, ["form_y"], frame.index, 0.01, covered)
    assert flags == {"form_y__missing": "form_y"}


def test_remask_blanks_whole_blocks_and_drops_every_flag():
    synthetic = pd.DataFrame(
        {
            "a": [1.0, 2.0],
            "b": [3.0, 4.0],
            "c": [5.0, 6.0],
            "blk__missing": [1, 0],
            "c__missing": [0, 1],
        }
    )
    released = remask_synthetic(synthetic, {"c__missing": "c"}, {"blk__missing": ["a", "b"]})
    assert released.columns.tolist() == ["a", "b", "c"]
    assert released.isna().to_numpy().tolist() == [[True, True, False], [False, False, True]]


def test_load_dataset_adds_auto_block_flags(tmp_path):
    from synthdata.config import Config, DataConfig
    from synthdata.data import load_dataset

    path = tmp_path / "raw.csv"
    _clinic().to_csv(path, index=False)
    cfg = Config(
        name="blocks",
        data=DataConfig(
            source="csv",
            path=str(path),
            target_column="target",
            nominal_columns=["uses_substances"],
            data_dir=str(tmp_path / "derived"),
        ),
    )
    cfg.imputation.missing_indicators.blocks = "auto"
    dataset = load_dataset(cfg)
    assert dataset.missing_block_columns == {
        "block_1__missing": ["form_x", "form_y", "form_z"],
        "block_2__missing": ["freq_a", "freq_b"],
    }
    assert {"block_1__missing", "block_2__missing", "lab__missing"} <= set(dataset.feature_columns)
    assert "freq_a__missing" not in dataset.feature_columns
    assert "block_1__missing" in dataset.nominal_columns

    cfg.imputation.missing_indicators.blocks = {"form": ["form_x", "nope"]}
    with pytest.raises(KeyError, match="nope"):
        load_dataset(cfg)


def test_blocks_config_is_validated(make_config):
    from synthdata.config import _validate

    cfg = make_config()
    cfg.imputation.missing_indicators.blocks = "sometimes"
    with pytest.raises(ValueError, match="'auto'"):
        _validate(cfg)
    cfg.imputation.missing_indicators.blocks = {"one": ["a"]}
    with pytest.raises(ValueError, match="at least two"):
        _validate(cfg)


def test_indicator_only_columns_stay_out_of_blocks_and_other_forms_are_not_rules():
    frame = _clinic()
    # A second form missing in exactly the same rows as form_x/y/z.
    frame["form2_a"] = frame["form_x"].where(frame["form_x"].notna(), np.nan) * 0 + 1
    frame.loc[frame["form_x"].isna() & frame["form_z"].isna(), "form2_a"] = np.nan
    features = [*FEATURES, "form2_a"]
    table = describe_patterns(
        frame, features, exclude_from_rules=["target"], exclude_from_blocks=["form_z"]
    ).set_index("columns")
    assert "form_x; form_y; form2_a" in table.index
    assert bool(table.loc["form_z", "indicator_only"])
    # The other co-missing columns are not usable predictors, so no "rule" is found.
    assert table.loc["form_x; form_y; form2_a", "label"] == FORM_NOT_GIVEN


def test_rule_reads_as_conditions_with_counts_and_a_summary():
    table = describe_patterns(_clinic(), FEATURES, exclude_from_rules=["target"]).set_index(
        "columns"
    )
    skip = table.loc["freq_a; freq_b"]
    # Most-missing leaf first, the text column named by its value, counts per leaf.
    assert skip["rule"].startswith(f"uses_substances = no: {skip['missing_rows']} of ")
    assert "rows missing (100%)" in skip["rule"]
    assert "uses_substances = no" in skip["summary"] and "codebook" in skip["summary"]
    assert "form or section not given" in table.loc["form_x; form_y; form_z", "summary"]
    assert "ordinary missing answers" in table.loc["lab", "summary"]
    # The leaves cover every row once and every missing row once.
    for row in table.itertuples():
        counts = re.findall(r": (\d+) of (\d+) rows missing", row.rule)
        assert sum(int(m) for m, _ in counts) == row.missing_rows
        assert sum(int(n) for _, n in counts) == len(_clinic())


def test_conditions_name_values_bounds_and_blanks():
    from synthdata.missing_blocks import _condition

    x = pd.DataFrame(
        {
            "flag": [0.0, 1.0, 1.0],
            "visits": [0.0, 3.0, np.nan],
            "dose": [0.5, 1.25, 2.0],
            "site": [0.0, 1.0, 2.0],
        }
    )
    levels = {"site": ["north", "south", "east", "west", "ward 5", "ward 6"]}
    assert _condition("flag", [(0.5, True)], x, levels, False) == "flag = 0"
    assert _condition("flag", [(0.5, False)], x, levels, False) == "flag = 1"
    assert _condition("visits", [(2.5, True)], x, levels, False) == "visits <= 2"
    assert _condition("visits", [(2.5, False)], x, levels, True) == "(visits >= 3 or blank)"
    # Two splits on one column along a path become one range.
    assert _condition("visits", [(5.5, True), (2.5, False)], x, levels, False) == "visits 3 to 5"
    assert _condition("visits", [(3.5, True), (2.5, False)], x, levels, False) == "visits = 3"
    assert _condition("dose", [(1.125, True)], x, levels, False) == "dose <= 1.125"
    assert _condition("dose", [(2.0, True), (0.875, False)], x, levels, False) == (
        "0.875 < dose <= 2"
    )
    # Text columns list their values, or the shorter complement.
    assert _condition("site", [(0.5, True)], x, levels, False) == "site = north"
    assert _condition("site", [(1.5, True)], x, levels, False) == "site in {north, south}"
    assert _condition("site", [(0.5, False)], x, levels, False) == "site is not north"
    assert _condition("site", [(1.5, False)], x, levels, False) == (
        "site in {east, west, ward 5, ward 6}"
    )
    # A split on blanks alone (threshold infinity) reads as answered / blank.
    assert _condition("visits", [(np.inf, True)], x, levels, False) == "visits answered"
    assert _condition("visits", [(np.inf, False)], x, levels, True) == "visits blank"


def test_shareable_summary_quotes_no_value_and_blanks_small_counts():
    from synthdata.missing_blocks import SUMMARY_COLUMNS, shareable_summary

    frame = _clinic()
    frame["rare_gap"] = 1.0
    frame.loc[frame.index[:3], "rare_gap"] = np.nan  # missing in 3 rows only
    table = describe_patterns(frame, [*FEATURES, "rare_gap"], 0.0, exclude_from_rules=["target"])
    summary = shareable_summary(table, min_cell_count=5)
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert "rule" not in summary.columns and "summary" not in summary.columns

    skip = table.set_index("columns").loc["freq_a; freq_b"]
    shared = summary.set_index("columns")
    # The detailed file names the value; the summary names only the column.
    assert "uses_substances = no" in skip["rule"]
    assert shared.loc["freq_a; freq_b", "rule_columns"] == "uses_substances"
    assert "= no" not in summary.to_csv(index=False)
    assert shared.loc["freq_a; freq_b", "missing_rows"] == skip["missing_rows"]
    assert shared.loc["freq_a; freq_b", "check_rule"] == skip["check_rule"]
    # Three missing rows: the count and both shares, which would give it away, are blank.
    assert table.set_index("columns").loc["rare_gap", "missing_rows"] == 3
    assert shared.loc["rare_gap", ["missing_rows", "missing_share", "whole_share"]].isna().all()
    exact = shareable_summary(table, min_cell_count=1).set_index("columns")
    assert exact.loc["rare_gap", "missing_rows"] == 3


def test_shareable_summary_blanks_a_share_that_gives_a_small_count_away():
    from synthdata.missing_blocks import SUMMARY_COLUMNS, shareable_summary

    table = pd.DataFrame(
        {
            "columns": ["a; b", "c; d", "e"],
            "missing_rows": [100, 100, 998],
            "missing_share": [0.1, 0.1, 0.998],  # of 1000 rows
            "whole_share": [0.98, 1.0, 1.0],
        }
    ).reindex(columns=[*SUMMARY_COLUMNS, "rule", "summary"])
    shared = shareable_summary(table, min_cell_count=5).set_index("columns")
    # 98 of 100 rows miss the whole block, so 2 rows do not: the share is blank.
    assert pd.isna(shared.loc["a; b", "whole_share"])
    assert shared.loc["a; b", "missing_share"] == 0.1
    assert shared.loc["c; d", "whole_share"] == 1.0
    # 998 of 1000 rows miss the column, so 2 rows have it.
    assert pd.isna(shared.loc["e", "missing_share"])
    assert shared.loc["e", "missing_rows"] == 998


def test_shareable_summary_decides_on_exact_counts_not_rounded_shares():
    from synthdata.missing_blocks import shareable_summary

    frame = pd.DataFrame({"a": [np.nan] * 9997 + [1.0] * 3, "b": np.arange(10000.0)})
    table = describe_patterns(frame, ["a", "b"], 0.0)
    row = table.set_index("columns").loc["a"]
    assert (row["missing_rows"], row["n_rows"], row["missing_share"]) == (9997, 10000, 1.0)
    shared = shareable_summary(table, min_cell_count=5).set_index("columns")
    # 3 rows have a value: the share of 1.0 would say "about all", the count next to it "all but 3".
    assert pd.isna(shared.loc["a", "missing_share"])
    assert "n_rows" not in shared.columns and "whole_rows" not in shared.columns


def test_summary_file_is_written_next_to_the_table(make_config, make_dataset, tmp_path):
    from synthdata.missing_blocks import BLOCKS_FILENAME, SUMMARY_FILENAME, save_blocks_report

    cfg = make_config()
    df = _clinic(200).drop(columns=["target"]).assign(target=lambda d: d["age"].gt(40).astype(int))
    dataset = make_dataset(df=df, nominal_columns=["uses_substances"])
    save_blocks_report(cfg, dataset, tmp_path)
    assert (tmp_path / BLOCKS_FILENAME).exists()
    written = pd.read_csv(tmp_path / SUMMARY_FILENAME)
    assert "rule" not in written.columns and len(written) == len(
        pd.read_csv(tmp_path / BLOCKS_FILENAME)
    )
