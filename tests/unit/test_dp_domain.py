"""The public domain of the differentially private generators (synthdata.generation.dp_domain)."""

import numpy as np
import pandas as pd
import pytest

from synthdata.generation import dp_domain
from synthdata.generation.dp_domain import ColumnDomain, DomainError

SCHEMA = {
    "age": {"kind": "continuous", "ordinal_order": None},
    "score": {"kind": "continuous", "ordinal_order": None},
    "sex": {"kind": "categorical", "ordinal_order": None},
    "grade": {"kind": "categorical", "ordinal_order": ["low", "mid", "high"]},
    "target": {"kind": "categorical", "ordinal_order": None},
}


def _schema_csv(tmp_path, rows):
    path = tmp_path / "schema.csv"
    pd.DataFrame(
        rows, columns=["column", "kind", "levels", "min", "max", "decimals", "nullable"]
    ).to_csv(path, index=False)
    return path


def _full_schema(tmp_path):
    return _schema_csv(
        tmp_path,
        [
            ["age", "continuous", "", "0", "100", "0", "false"],
            ["score", "continuous", "", "0", "5", "", ""],
            ["sex", "categorical", '["F", "M"]', "", "", "", "false"],
            ["grade", "categorical", "", "", "", "", ""],
            ["target", "categorical", "[0, 1]", "", "", "", "false"],
        ],
    )


def test_schema_domain_reads_no_data(tmp_path):
    domain = dp_domain.schema_domain(list(SCHEMA), SCHEMA, _full_schema(tmp_path), n_bins=10)

    # 101 whole ages are more than 10 bins: binned. No missing level (nullable false).
    assert (domain["age"].kind, domain["age"].size) == ("bins", 10)
    # No decimals declared: bins, plus the missing level.
    assert (domain["score"].kind, domain["score"].size) == ("bins", 11)
    assert domain["sex"].levels == ["F", "M"] and domain["sex"].size == 2
    # An ordinal column holds the codes of its order after loading.
    assert domain["grade"].levels == [0, 1, 2] and domain["grade"].size == 4
    assert {name: column.size for name, column in domain.items()} == {
        "age": 10,
        "score": 11,
        "sex": 2,
        "grade": 4,
        "target": 2,
    }


def test_a_small_grid_of_recorded_values_gets_one_level_each(tmp_path):
    path = _schema_csv(tmp_path, [["age", "continuous", "", "0", "10", "0", "false"]])
    column = dp_domain.schema_domain(["age"], SCHEMA, path, n_bins=16)["age"]

    assert column.kind == "levels" and column.levels == list(range(11))
    values = pd.Series([0, 3, 10, 10.0])
    decoded = column.decode(column.encode(values), np.random.default_rng(0))
    assert decoded.tolist() == [0, 3, 10, 10]


def test_an_incomplete_schema_names_what_is_missing(tmp_path):
    path = _schema_csv(
        tmp_path,
        [
            ["age", "continuous", "", "0", "", "", ""],
            ["sex", "categorical", "", "", "", "", ""],
            ["target", "categorical", "[0, 1]", "", "", "", ""],
        ],
    )
    with pytest.raises(DomainError) as error:
        dp_domain.schema_domain(["age", "sex", "target"], SCHEMA, path, n_bins=8)

    message = str(error.value)
    assert "age: continuous, needs min and max" in message
    assert "sex: categorical, needs levels" in message
    assert "generation.dp.domain: data" in message


def test_a_schema_without_domain_fields_is_incomplete(tmp_path):
    path = tmp_path / "schema.csv"
    path.write_text("column,kind\nsex,categorical\n")
    with pytest.raises(DomainError, match="sex: categorical, needs levels"):
        dp_domain.schema_domain(["sex"], SCHEMA, path, n_bins=8)


def test_encoding_is_row_by_row(tmp_path):
    """A row's codes do not change when other rows are added or removed."""
    domain = dp_domain.schema_domain(list(SCHEMA), SCHEMA, _full_schema(tmp_path), n_bins=10)
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "age": rng.integers(0, 101, 50),
            "score": rng.uniform(0, 5, 50),
            "sex": rng.choice(["F", "M"], 50),
            "grade": rng.choice([0.0, 1.0, 2.0, np.nan], 50),
            "target": rng.integers(0, 2, 50),
        }
    )
    whole = dp_domain.encode(frame, domain)
    part = dp_domain.encode(frame.iloc[10:20], domain)

    pd.testing.assert_frame_equal(whole.iloc[10:20], part)
    assert (
        whole.max() < pd.Series({name: column.size for name, column in domain.items()})
    ).all() and (whole.min() >= 0).all()


def test_values_outside_the_range_are_clipped_and_missing_has_its_own_code():
    column = ColumnDomain("x", "bins", low=0.0, high=10.0, n_bins=5, decimals=1, nullable=True)

    codes = column.encode(pd.Series([-3.0, 0.0, 1.99, 2.0, 10.0, 99.0, np.nan]))

    assert codes.tolist() == [0, 0, 0, 1, 4, 4, 5]
    decoded = column.decode(codes, np.random.default_rng(0))
    assert decoded.isna().tolist() == [False] * 6 + [True]
    assert decoded.dropna().between(0, 10).all()
    # Each value comes back inside its own bin (to the rounding of one decimal).
    assert ((decoded.dropna() // 2).clip(upper=4) == pd.Series(codes[:6])).all()
    assert (decoded.dropna() == decoded.dropna().round(1)).all()


def test_an_undeclared_level_or_missing_value_stops_the_run():
    levels = ColumnDomain("sex", "levels", levels=["F", "M"], nullable=False)
    with pytest.raises(DomainError, match="not among its declared levels"):
        levels.encode(pd.Series(["F", "X"]))
    with pytest.raises(DomainError, match="no missing level"):
        levels.encode(pd.Series(["F", None]))


def test_the_error_for_an_undeclared_level_does_not_quote_the_value():
    levels = ColumnDomain("sex", "levels", levels=["F", "M"], nullable=False)
    with pytest.raises(DomainError) as error:
        levels.encode(pd.Series(["F", "rare-value"]))
    assert "rare-value" not in str(error.value)


def test_whole_and_decimal_spellings_of_a_number_are_one_level():
    column = ColumnDomain("flag", "levels", levels=[0, 1], nullable=True, numeric=True)

    codes = column.encode(pd.Series([0, 1.0, np.int64(1), np.nan], dtype=object))

    assert codes.tolist() == [0, 1, 1, 2]
    decoded = column.decode(codes, np.random.default_rng(0))
    assert decoded.iloc[:3].tolist() == [0.0, 1.0, 1.0] and np.isnan(decoded.iloc[3])


def test_text_codes_are_compared_as_text():
    # "01" is not "1", and the text "1" is not the number 1: an undeclared
    # code must stop the run, not pass as its look-alike.
    column = ColumnDomain("code", "levels", levels=["01", "1"], nullable=False)
    assert column.encode(pd.Series(["1", "01"])).tolist() == [1, 0]
    with pytest.raises(DomainError, match="different levels"):
        column.encode(pd.Series(["1e0"]))
    numbers = ColumnDomain("flag", "levels", levels=[0, 1], nullable=False, numeric=True)
    with pytest.raises(DomainError):
        numbers.encode(pd.Series(["1"], dtype=object))


def test_a_short_numeric_range_clips_and_rounds_like_a_long_one():
    column = dp_domain._numeric_column("score", 0, 10, 0, nullable=False, n_bins=16)
    assert column.kind == "levels" and column.grid and column.levels == list(range(11))

    codes = column.encode(pd.Series([11, -1, 3.4, 3.6, 10]))

    assert codes.tolist() == [10, 0, 3, 4, 10]
    assert column.whole_numbers


def test_a_range_that_does_not_start_on_its_grid_is_binned():
    # min 0.5 with whole-number values has no grid of recordable values.
    column = dp_domain._numeric_column("x", 0.5, 10.5, 0, nullable=False, n_bins=16)
    assert column.kind == "bins"
    tenths = dp_domain._numeric_column("y", 0.5, 1.5, 1, nullable=False, n_bins=16)
    assert tenths.kind == "levels" and len(set(tenths.levels)) == 11


def test_whole_number_columns_are_released_as_integers():
    domain = {
        "flag": ColumnDomain("flag", "levels", levels=[0, 1], nullable=True, numeric=True),
        "age": ColumnDomain("age", "bins", low=18, high=90, n_bins=8, decimals=0),
        "lab": ColumnDomain("lab", "bins", low=0, high=4, n_bins=8, decimals=2),
        "sex": ColumnDomain("sex", "levels", levels=["F", "M"]),
    }
    codes = pd.DataFrame({"flag": [0, 1, 2], "age": [0, 8, 3], "lab": [1, 2, 8], "sex": [0, 1, 2]})

    out = dp_domain.as_declared_types(dp_domain.decode(codes, domain, seed=0), domain)

    assert str(out["flag"].dtype) == "Int64" and out["flag"].tolist()[:2] == [0, 1]
    assert out["flag"].isna().tolist() == [False, False, True]
    assert str(out["age"].dtype) == "Int64" and pd.isna(out["age"][1])
    assert out["lab"].dtype == float and out["sex"].dtype == object


def test_levels_round_trip_exactly():
    column = ColumnDomain("site", "levels", levels=["north", "south", "east"], nullable=True)
    values = pd.Series(["east", "north", None, "south"], dtype=object)

    decoded = column.decode(column.encode(values), np.random.default_rng(0))

    assert decoded.iloc[[0, 1, 3]].tolist() == ["east", "north", "south"]
    assert pd.isna(decoded.iloc[2])


def test_data_domain_reads_levels_and_range_from_the_rows():
    frame = pd.DataFrame(
        {
            "age": [20, 35, 50, 65.0],
            "score": [0.25, 1.5, np.nan, 4.75],
            "sex": ["F", "M", "F", "F"],
            "grade": [0.0, 2.0, np.nan, 1.0],
            "target": [0, 1, 1, 0],
        }
    )
    domain = dp_domain.data_domain(frame, SCHEMA, n_bins=3)

    assert (domain["age"].low, domain["age"].high, domain["age"].nullable) == (20, 65, False)
    assert domain["score"].decimals == 2 and domain["score"].nullable
    assert domain["sex"].levels == ["F", "M"]
    assert domain["grade"].levels == [0, 1, 2]
    codes = dp_domain.encode(frame, domain)
    decoded = dp_domain.decode(codes, domain, seed=0)
    assert decoded["sex"].tolist() == frame["sex"].tolist()
    assert decoded["score"].isna().tolist() == frame["score"].isna().tolist()


def test_fill_missing_uses_only_the_synthetic_column():
    domain = {
        "a": ColumnDomain("a", "bins", low=0.0, high=1.0, n_bins=2),
        "b": ColumnDomain("b", "levels", levels=["x", "y"]),
        "c": ColumnDomain("c", "levels", levels=[7, 8], numeric=True),
    }
    frame = pd.DataFrame(
        {
            "a": [0.1, np.nan, 0.9, np.nan],
            "b": pd.Series(["x", None, "x", "x"], dtype=object),
            "c": [np.nan] * 4,
        }
    )
    filled = dp_domain.fill_missing(frame, domain, seed=3)

    assert not filled.isna().any().any()
    assert set(filled["a"]) <= {0.1, 0.9} and set(filled["b"]) == {"x"}
    # A column with no value at all gets the first value of its domain.
    assert filled["c"].tolist() == [7, 7, 7, 7]
    pd.testing.assert_frame_equal(filled, dp_domain.fill_missing(frame, domain, seed=3))
