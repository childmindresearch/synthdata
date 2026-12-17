"""Datasets made outside the experiment (evaluation.external_datasets)."""

import pandas as pd
import pytest

from synthdata.config import _validate_external_datasets
from synthdata.data import file_fingerprint
from synthdata.evaluation import sizes
from synthdata.evaluation.external import (
    ExternalDatasetError,
    load_external_datasets,
    recorded_sources,
)

pytestmark = pytest.mark.unit

REFERENCE = pd.DataFrame({"x": [1.0, 2.0, 3.0], "code": ["1", "2", "1"], "extra": [0, 1, 0]})
REQUIRED = ["x", "code"]


def _write(path, frame=REFERENCE):
    frame.to_csv(path, index=False)
    return str(path)


def test_files_are_read_named_by_replicate_and_fingerprinted(tmp_path):
    one, two = _write(tmp_path / "a.csv"), _write(tmp_path / "b.csv", REFERENCE.head(2))
    datasets, info = load_external_datasets(
        {"ensemble": [one, two], "other": one}, REFERENCE, REQUIRED, {"ctgan__rep1"}
    )

    assert list(datasets) == ["ensemble__rep1", "ensemble__rep2", "other__rep1"]
    assert [len(frame) for frame in datasets.values()] == [3, 2, 3]
    # Text columns come back as text, as in the real data, not as numbers.
    assert datasets["ensemble__rep1"]["code"].tolist() == ["1", "2", "1"]
    assert info["ensemble__rep2"] == {
        "path": str((tmp_path / "b.csv").resolve()),
        "sha256": file_fingerprint(tmp_path / "b.csv"),
        "rows": 2,
    }


def test_nothing_configured_reads_nothing():
    assert load_external_datasets({}, REFERENCE, REQUIRED, set()) == ({}, {})


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda tmp: {"ctgan": _write(tmp / "a.csv")}, "already the name"),
        (lambda tmp: {"ensemble": str(tmp / "missing.csv")}, "no file at"),
        (lambda tmp: {"ensemble": _write(tmp / "a.csv", REFERENCE.head(0))}, "has no rows"),
        (lambda tmp: {"ensemble": _write(tmp / "a.csv", REFERENCE[["x"]])}, "lacks 1 of the 2"),
    ],
)
def test_a_dataset_that_cannot_be_scored_stops_the_evaluation(tmp_path, make, message):
    with pytest.raises(ExternalDatasetError, match=message):
        load_external_datasets(make(tmp_path), REFERENCE, REQUIRED, {"ctgan__rep1", "tvae__rep2"})


def test_an_unreadable_file_is_reported_with_its_entry(tmp_path):
    path = tmp_path / "latin.csv"
    path.write_bytes("x,code,extra\n1.0,caf\xe9,0\n".encode("latin-1"))
    with pytest.raises(
        ExternalDatasetError, match=r"external_datasets\.other_tool.*cannot be read"
    ):
        load_external_datasets({"other_tool": str(path)}, REFERENCE, REQUIRED, set())


def test_sets_from_a_folder_without_a_record_are_not_called_generated():
    assert recorded_sources(["a", "b"], {}) == {"a": sizes.GENERATED, "b": sizes.GENERATED}
    assert recorded_sources(["a"], None) == {"a": sizes.UNRECORDED}
    # Outputs of an older version adopted without a check stay unvouched for.
    assert recorded_sources(["a"], {"unverified": True}) == {"a": sizes.UNRECORDED}


@pytest.mark.parametrize(
    "value",
    [
        ["a.csv"],
        {"baseline_mine": "a.csv"},
        {"ens__rep1": "a.csv"},
        {"": "a.csv"},
        {"merged/v2": "a.csv"},
        {"../x": "a.csv"},
        {"two words": "a.csv"},
        {"ensemble_hpo": "a.csv"},
        {"ensemble": []},
        {"ensemble": [1]},
        {"ensemble": None},
    ],
)
def test_config_refuses_a_malformed_entry(value):
    with pytest.raises(ValueError, match="external_datasets"):
        _validate_external_datasets(value)


def test_config_accepts_a_path_or_a_list_of_paths():
    _validate_external_datasets({})
    # A bare `external_datasets:` key in the YAML parses as null.
    _validate_external_datasets(None)
    _validate_external_datasets({"ensemble": "a.csv", "two": ["a.csv", "b.csv"]})


def test_extra_columns_are_dropped_and_missing_values_refused(tmp_path):
    with_index = REFERENCE.assign(**{"Unnamed: 0": range(3)})
    datasets, _ = load_external_datasets(
        {"ensemble": _write(tmp_path / "a.csv", with_index)}, REFERENCE, REQUIRED, set()
    )
    assert list(datasets["ensemble__rep1"].columns) == REQUIRED

    gaps = REFERENCE.copy()
    gaps.loc[0, "x"] = None
    with pytest.raises(ExternalDatasetError, match="missing values in 1 column"):
        load_external_datasets(
            {"ensemble": _write(tmp_path / "b.csv", gaps)}, REFERENCE, REQUIRED, set()
        )
