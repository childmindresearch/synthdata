"""The larger example's data preparation, its committed schema and DP domain, and its config."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import prepare_diabetes
from synthdata.config import load_config

REPO_ROOT = Path(__file__).parents[2]
SCHEMAS = REPO_ROOT / "configs" / "schemas"


def _published(n_patients: int = 40) -> pd.DataFrame:
    """A made-up table in the format of the published one (after the column renaming)."""
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(1000, 1000 + n_patients), rng.integers(1, 4, n_patients))
    n = len(patients)
    return pd.DataFrame(
        {
            "encounter_id": rng.permutation(n),
            "patient_nbr": rng.permutation(patients),
            "gender": rng.choice(["Female", "Male", "Unknown/Invalid"], n),
            "race": rng.choice(["Caucasian", "?"], n),
            "admission_type_id": rng.integers(1, 9, n),
            "discharge_disposition_id": rng.integers(1, 29, n),
            "admission_source_id": rng.integers(1, 26, n),
            "diag_1": rng.choice(["250.83", "428", "?", "V57"], n),
            "diag_2": rng.choice(["E878", "715"], n),
            "diag_3": rng.choice(["8", "996"], n),
            "max_glu_serum": rng.choice(["None", ">200"], n),
            "A1Cresult": rng.choice([np.nan, "Norm"], n),
            "examide": "No",
            "citoglipton": "No",
            "acetohexamide": "No",
            "readmitted": rng.choice(["NO", ">30", "<30"], n),
        }
    )


@pytest.mark.parametrize(
    ("code", "group"),
    [
        # Strack et al. 2014, Table 2: both ends of each range, and the single codes.
        ("390", "circulatory"),
        ("459", "circulatory"),
        ("785", "circulatory"),
        ("460", "respiratory"),
        ("519", "respiratory"),
        ("786", "respiratory"),
        ("520", "digestive"),
        ("579", "digestive"),
        ("787", "digestive"),
        ("250", "diabetes"),
        ("250.83", "diabetes"),
        ("800", "injury"),
        ("999", "injury"),
        ("710", "musculoskeletal"),
        ("739", "musculoskeletal"),
        ("580", "genitourinary"),
        ("629", "genitourinary"),
        ("788", "genitourinary"),
        ("140", "neoplasms"),
        ("239", "neoplasms"),
        ("459.8", "circulatory"),
        ("249", "other"),
        ("251", "other"),
        ("V57", "other"),
        ("E878", "other"),
    ],
)
def test_diagnosis_codes_go_to_the_groups_of_the_paper(code, group):
    assert prepare_diabetes.diagnosis_group(code) == group


def test_a_missing_diagnosis_stays_missing():
    assert pd.isna(prepare_diabetes.diagnosis_group(np.nan))


def test_cleaning_separates_missing_from_not_measured():
    raw = _published()
    df = prepare_diabetes.clean(raw)

    assert df["gender"].isna().equals(raw["gender"] == "Unknown/Invalid")
    assert df["race"].isna().equals(raw["race"] == "?")
    assert (df["max_glu_serum"] == "not_measured").equals(raw["max_glu_serum"] == "None")
    # The UCI reader has already turned the text None into a missing value.
    assert (df["A1Cresult"] == "not_measured").equals(raw["A1Cresult"].isna())
    assert df["target"].equals(raw["readmitted"].map({"NO": 0, ">30": 1, "<30": 2}))
    assert df["admission_type_id"].str.fullmatch(r"code_\d+").all()
    assert not {"encounter_id", "examide", "citoglipton", "readmitted"} & set(df)
    assert "?" not in df.astype(str).to_numpy()


def test_the_sample_keeps_every_row_of_its_patients():
    df = prepare_diabetes.clean(_published())
    sample = prepare_diabetes.sample_patients(df, 15)

    assert sample["patient_nbr"].nunique() == 15
    rows = df["patient_nbr"].value_counts()
    assert sample["patient_nbr"].value_counts().to_dict() == {
        patient: rows[patient] for patient in sample["patient_nbr"].unique()
    }
    assert "acetohexamide" not in sample  # one value in every row
    pd.testing.assert_frame_equal(sample, prepare_diabetes.sample_patients(df, 15))


def test_a_changed_source_table_is_refused(monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", lambda url: _published())
    with pytest.raises(ValueError, match="not the published one"):
        prepare_diabetes.download("openml")


def test_the_config_schema_and_domain_name_the_same_columns():
    cfg = load_config(REPO_ROOT / "configs" / "config_diabetes.yaml")
    assert Path(cfg.data.path) == prepare_diabetes.OUTPUT
    assert Path(cfg.data.data_dir) == prepare_diabetes.DATA_DIR

    schema = pd.read_csv(REPO_ROOT / cfg.data.variable_schema_path)
    domain = pd.read_csv(REPO_ROOT / cfg.generation.dp.domain_path)
    assert schema["column"].tolist() == domain["column"].tolist()
    assert cfg.data.patient_id_column not in set(schema["column"])
    roles = [
        cfg.data.target_column,
        *cfg.data.quasi_identifier_columns,
        *cfg.data.sensitive_columns,
        *(cfg.data.protected_columns or []),
    ]
    assert set(roles) <= set(schema["column"])

    levels = domain.set_index("column")["levels"].dropna().map(json.loads)
    assert levels["target"] == sorted(prepare_diabetes.TARGET_CODES.values())
    groups = {*prepare_diabetes.DIAGNOSIS_GROUPS, "diabetes", "other"}
    for column in ("diag_1", "diag_2", "diag_3"):
        assert set(levels[column]) == groups
