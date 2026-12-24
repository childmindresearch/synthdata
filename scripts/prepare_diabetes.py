"""Download the public diabetes readmission table and write the sample the example config reads.

Run it once, before the first run of ``configs/config_diabetes.yaml``::

    uv run python -m scripts.prepare_diabetes                    # from the UCI repository
    uv run python -m scripts.prepare_diabetes --source openml    # the same rows from OpenML

It writes ``data/diabetes/source/diabetes_sample.csv``: 7,910 hospital encounters of 5,600
patients. Both sources give the same file, byte for byte. Its column types are in
``configs/schemas/diabetes_variable_schema.csv``; the levels and ranges that the
differentially private generators need are in ``configs/schemas/diabetes_dp_domain.csv``.

Source: "Diabetes 130-US hospitals for years 1999-2008", UCI Machine Learning Repository
id 296 (CC BY 4.0), OpenML id 4541; Strack et al. 2014, BioMed Research International, doi
10.1155/2014/781670. One row is one encounter, and a patient can have several.

Every rule was fixed before any model was run, and is from the paper or uses no row values:

- "?" is a missing value, and so is gender "Unknown/Invalid" (3 encounters).
- max_glu_serum and A1Cresult: "None" means that the test was not taken (paper, Table 1). It
  becomes the level "not_measured", since some readers turn the text None into a missing value.
- diag_1, diag_2 and diag_3 (ICD-9 codes, 700+ values each) are grouped into the paper's nine
  groups (Table 2); everything outside the eight named ones, E and V codes included, is "other".
- admission_type_id, discharge_disposition_id and admission_source_id are category codes, stored
  as text ("code_1") so that nothing reads them as quantities.
- encounter_id is dropped, and so are examide and citoglipton, which have one value throughout.
- readmitted becomes target: 0 = not readmitted, 1 = after more than 30 days, 2 = within 30 days.
- The sample is a random draw of patients with all their encounters. A column with a single
  value in the sample (a drug that nobody in it received) is dropped: there is nothing to model.

No encounter is removed for any other reason. The paper's own analysis kept one encounter per
patient and left out deaths and hospice discharges; this table keeps them.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from synthdata.scratch import confine_temp_files
from synthdata.utils import one_archive_run, versioned_write

UCI_ID = 296
OPENML_URL = "https://data.openml.org/datasets/0000/4541/dataset_4541.pq"
DATA_DIR = Path("data/diabetes")  # data.data_dir of configs/config_diabetes.yaml
OUTPUT = DATA_DIR / "source" / "diabetes_sample.csv"

#: The published table, checked after the download: a changed source must not pass unnoticed.
SOURCE_SHAPE = (101766, 50)
SOURCE_PATIENTS = 71518
SOURCE_TARGET_COUNTS = {"NO": 54864, ">30": 35545, "<30": 11357}

#: Patients in the sample, and the seed of the draw.
N_PATIENTS = 5600
SEED = 42

#: ICD-9 ranges of the paper's Table 2 (diabetes, 250.xx, is handled apart).
DIAGNOSIS_GROUPS = {
    "circulatory": [(390, 459), (785, 785)],
    "respiratory": [(460, 519), (786, 786)],
    "digestive": [(520, 579), (787, 787)],
    "injury": [(800, 999)],
    "musculoskeletal": [(710, 739)],
    "genitourinary": [(580, 629), (788, 788)],
    "neoplasms": [(140, 239)],
}
TARGET_CODES = {"NO": 0, ">30": 1, "<30": 2}


def diagnosis_group(code):
    """The paper's group of an ICD-9 code; a missing code stays missing."""
    if pd.isna(code):
        return np.nan
    text = str(code).strip()
    if text[:1] in ("E", "V"):
        return "other"
    number = int(float(text))
    if number == 250:
        return "diabetes"
    for name, ranges in DIAGNOSIS_GROUPS.items():
        if any(low <= number <= high for low, high in ranges):
            return name
    return "other"


def download(source: str) -> pd.DataFrame:
    """The published table from ``source`` ("uci" or "openml"), checked against its known counts."""
    if source == "openml":
        df = pd.read_parquet(OPENML_URL)
    else:
        from ucimlrepo import fetch_ucirepo

        df = fetch_ucirepo(id=UCI_ID).data.original.copy()
    # OpenML's copy stores text columns as pandas categories and spells names with underscores.
    df.columns = [name.replace("-", "_").replace(".", "_") for name in df.columns]
    for column in df.select_dtypes("category"):
        df[column] = df[column].astype(object)
    found = (df.shape, df["patient_nbr"].nunique(), df["readmitted"].value_counts().to_dict())
    expected = (SOURCE_SHAPE, SOURCE_PATIENTS, SOURCE_TARGET_COUNTS)
    if found != expected:
        raise ValueError(
            f"The table from {source} is not the published one: expected (shape, patients, "
            f"readmitted) {expected}, got {found}"
        )
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the rules in the module docstring to every row, before any sampling."""
    df = df.replace("?", np.nan)
    df["gender"] = df["gender"].replace("Unknown/Invalid", np.nan)
    for column in ("max_glu_serum", "A1Cresult"):
        df[column] = df[column].replace("None", np.nan).fillna("not_measured")
    for column in ("diag_1", "diag_2", "diag_3"):
        df[column] = df[column].map(diagnosis_group)
    for column in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        df[column] = "code_" + df[column].astype("int64").astype(str)
    df["patient_nbr"] = df["patient_nbr"].astype("int64")
    df["target"] = df.pop("readmitted").map(TARGET_CODES)
    return df.drop(columns=["encounter_id", "examide", "citoglipton"])


def sample_patients(df: pd.DataFrame, n_patients: int, seed: int = SEED) -> pd.DataFrame:
    """``n_patients`` random patients with all their rows, without columns that hold one value."""
    patients = np.sort(df["patient_nbr"].unique())
    chosen = np.random.default_rng(seed).permutation(patients)[:n_patients]
    df = df[df["patient_nbr"].isin(chosen)]
    df = df.sort_values("patient_nbr", kind="stable").reset_index(drop=True)
    return df.loc[:, df.nunique(dropna=False) > 1]


@one_archive_run
def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download the diabetes readmission table and write the example's sample."
    )
    parser.add_argument(
        "--source", choices=["uci", "openml"], default="uci", help="where to download it from"
    )
    args = parser.parse_args(argv)

    confine_temp_files(DATA_DIR)
    df = sample_patients(clean(download(args.source)), N_PATIENTS)
    with versioned_write(OUTPUT) as path:
        df.to_csv(path, index=False)
    print(
        f"{OUTPUT}: {len(df)} encounters of {df['patient_nbr'].nunique()} patients, "
        f"{df.shape[1]} columns. Next: "
        "uv run synthdata-run --config configs/config_diabetes.yaml --detach"
    )


if __name__ == "__main__":
    main()
