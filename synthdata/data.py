"""Generic dataset loading, typing, and splitting.

Supports two data sources so a collaborator can point the pipeline at their own data:

- ``source: uci``: fetch (and locally cache) a dataset from the UCI ML repository by id.
- ``source: csv``/``source: parquet``: load a local CSV or Parquet file directly
  (the reader used is auto-detected from ``data.path``'s file extension --
  ``.csv`` vs. ``.parquet``/``.pq`` -- rather than from ``source`` itself).

The same :class:`Dataset` object is produced either way and consumed by every
downstream stage (imputation, generation, evaluation, plotting).
"""

import dataclasses
import hashlib
import json
import re
import types
from collections.abc import Hashable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from synthdata.config import Config, split_fold_count
from synthdata.scratch import confine_temp_files
from synthdata.utils import ensure_dir, get_logger, git_commit, versioned_write

logger = get_logger(__name__)

IMPUTATION_CACHE_KEY_FILENAME = ".imputation_cache_key.json"
#: Subfolders of ``data_dir`` for the two imputation runs (see :meth:`Dataset.paths`).
IMPUTATION_INITIAL_DIRNAME = "imputation_initial"
IMPUTATION_FINAL_DIRNAME = "imputation_final"
#: Pre-subfolder cache files at the top of ``data_dir`` -> their key in :meth:`Dataset.paths`.
_LEGACY_IMPUTATION_FILES = {
    "search_imputed.csv": "search_imputed",
    "full_imputed.csv": "full_imputed",
    "train_imputed.csv": "train_imputed",
    "test_imputed.csv": "test_imputed",
    "full_imputed_decoded.csv": "full_imputed_decoded",
    "train_imputed_decoded.csv": "train_imputed_decoded",
    "test_imputed_decoded.csv": "test_imputed_decoded",
    IMPUTATION_CACHE_KEY_FILENAME: "imputation_cache_key",
}


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Return a stable fingerprint for a DataFrame's values and structure."""
    metadata = {
        "columns": [str(column) for column in df.columns],
        "dtypes": [str(dtype) for dtype in df.dtypes],
        "index_dtype": str(df.index.dtype),
        "index_name": df.index.name,
        "shape": list(df.shape),
    }
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, default=str).encode())
    values = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype=np.uint64, copy=False)
    digest.update(values.tobytes())
    return digest.hexdigest()


def file_fingerprint(path: str | Path) -> str:
    """Return the SHA-256 fingerprint of a source file's exact bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclasses.dataclass
class Dataset:
    """Container for a loaded dataset plus derived metadata used by every stage."""

    name: str
    target_column: str
    feature_columns: list
    nominal_columns: list
    ordinal_columns: list
    #: Secret columns privacy metrics try to infer (see DataConfig).
    sensitive_columns: list
    data_dir: Path

    #: Full dataset, possibly containing missing values (pre-imputation).
    full_df: pd.DataFrame
    #: Train/test split of full_df (same rows as the imputed splits, pre-imputation).
    train_df: pd.DataFrame
    test_df: pd.DataFrame

    #: Freeform dataset version label (see DataConfig.version), recorded in
    #: experiment manifests for traceability. None if not set by the user.
    version: str | None = None

    #: Explicit, resolved variable schema used to derive the categorical roles.
    #: Each entry is ``{"kind": "categorical"|"continuous",
    #: "ordinal_order": list|None}`` and includes the target column.
    variable_schema: dict = dataclasses.field(default_factory=dict)
    #: SHA-256 fingerprint of the exact source schema CSV, if one was used.
    variable_schema_fingerprint: str | None = None
    #: SHA-256 fingerprint of the exact local source file, or of the raw loaded
    #: source frame for sources without a local file.
    source_fingerprint: str | None = None
    #: Fingerprints of the cleaned source frame and deterministic split frames.
    full_fingerprint: str | None = None
    train_split_fingerprint: str | None = None
    test_split_fingerprint: str | None = None
    #: Source column the split grouped rows by (removed from every frame), and
    #: the number of distinct patients per split (rows when no column is set).
    patient_id_column: str | None = None
    n_patients: dict = dataclasses.field(default_factory=dict)
    #: Patient identifier of every ``full_df`` row (same index), kept outside
    #: the frames so privacy metrics can count patients, not encounters.
    #: ``None`` when no column is set (every row is its own patient).
    patient_ids: pd.Series | None = None
    #: Public, linkable columns and fairness-group columns (see DataConfig).
    quasi_identifier_columns: list = dataclasses.field(default_factory=list)
    protected_columns: list = dataclasses.field(default_factory=list)
    #: Bin edges of numeric protected columns, ``{column: [edges]}``.
    protected_bins: dict = dataclasses.field(default_factory=dict)
    #: Labels of the ``train_df`` rows held out as the tuning split (see
    #: ``DataConfig.tuning_fraction``). Empty when no tuning split was requested.
    tuning_index: pd.Index = dataclasses.field(default_factory=lambda: pd.Index([]))

    #: Numeric model-space frames populated once imputation has run
    #: (see synthdata.imputation).
    full_imputed_df: pd.DataFrame | None = None
    train_imputed_df: pd.DataFrame | None = None
    test_imputed_df: pd.DataFrame | None = None
    #: Train rows (``train_df`` order) imputed by the imputer fitted on train
    #: minus tuning; HPO reads its search and tuning rows from here. ``None``
    #: when that fit did not run (HPO off), and HPO then reads ``full_imputed_df``.
    search_imputed_df: pd.DataFrame | None = None
    #: ``{indicator column: source column}`` for the ``<column>__missing``
    #: features added at load time (see ``imputation.missing_indicators``).
    missing_indicator_columns: dict = dataclasses.field(default_factory=dict)
    #: ``{block indicator column: [source columns]}`` for the
    #: ``<block>__missing`` features (see ``missing_indicators.blocks``).
    missing_block_columns: dict = dataclasses.field(default_factory=dict)
    #: Raw values (``full_df`` index) of columns so often missing that only
    #: their indicator is imputed and generated; empty frame when none.
    indicator_only_values: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    #: ``{column: labels from low to high}`` of every column whose labels were
    #: replaced by their position when the data was loaded. Unlike
    #: ``ordinal_category_orders`` it also lists the columns that keep only
    #: their indicator, which the released synthetic data holds again, and
    #: leaves out those whose labels are the positions (``[0, 1, 2]``).
    encoded_ordinal_orders: dict = dataclasses.field(default_factory=dict)
    #: The target's values from low to high when it is declared ordinal, else
    #: ``None``. The target is not listed in ``ordinal_columns``, which holds
    #: features only, and keeps its own values when a variable schema is used.
    target_order: list | None = None
    #: User-facing copies with configured ordinal labels restored.
    full_imputed_decoded_df: pd.DataFrame | None = None
    train_imputed_decoded_df: pd.DataFrame | None = None
    test_imputed_decoded_df: pd.DataFrame | None = None

    @property
    def role_columns(self) -> list:
        """Quasi-identifier, sensitive and protected columns, each listed once."""
        columns = self.quasi_identifier_columns + self.sensitive_columns + self.protected_columns
        return list(dict.fromkeys(columns))

    def __post_init__(self) -> None:
        """Capture fingerprints for the exact frames held by this dataset."""
        if self.full_fingerprint is None:
            self.full_fingerprint = dataframe_fingerprint(self.full_df)
        if self.train_split_fingerprint is None:
            self.train_split_fingerprint = dataframe_fingerprint(self.train_df)
        if self.test_split_fingerprint is None:
            self.test_split_fingerprint = dataframe_fingerprint(self.test_df)

    @property
    def tuning_df(self) -> pd.DataFrame:
        """Train rows held out to score hyperparameter candidates."""
        return self.train_df.loc[self.tuning_index]

    @property
    def search_train_df(self) -> pd.DataFrame:
        """Train rows that HPO candidates and the imputer are fitted on (train minus tuning)."""
        return self.train_df.drop(index=self.tuning_index)  # ty: ignore[no-matching-overload]

    def require_imputed(self, frame: pd.DataFrame | None, name: str) -> pd.DataFrame:
        """Return an imputed frame of this dataset, or fail with a clear message.

        The ``*_imputed_df`` frames stay ``None`` until imputation has run; later
        stages call this instead of failing on ``None`` deep inside a metric.
        """
        if frame is None:
            raise RuntimeError(
                f"{name} is not available: run imputation (synthdata-impute) before this stage"
            )
        return frame

    def _imputed_rows(self, rows: pd.DataFrame) -> pd.DataFrame | None:
        if self.full_imputed_df is None:
            return None
        if self.search_imputed_df is not None:
            return self.search_imputed_df.loc[rows.index]
        if len(self.full_imputed_df) != len(self.full_df):
            # Imputation disabled: the imputed frames are the complete cases,
            # which are these rows without the incomplete ones.
            return rows.dropna()
        return self.full_imputed_df.loc[rows.index]

    @property
    def tuning_imputed_df(self) -> pd.DataFrame | None:
        """Tuning rows imputed for HPO (``None`` before imputation)."""
        return self._imputed_rows(self.tuning_df)

    @property
    def search_train_imputed_df(self) -> pd.DataFrame | None:
        """Train rows outside the tuning split imputed for HPO (``None`` before imputation)."""
        return self._imputed_rows(self.search_train_df)

    @property
    def categorical_columns(self) -> list:
        """All categorical-encoded feature columns: nominal + ordinal.

        Every backend that discretely encodes categorical columns (bit-encoding
        in refidiff, one-hot in tabimpute, etc.) doesn't itself need to
        distinguish nominal from ordinal -- both are encoded/decoded to exact
        observed category values the same way, the only difference is whether
        an order is preserved for the ordinal ones (see
        synthdata.imputation.refidiff_backend._fit_categorical_binary_encoders).
        So most call sites want this combined list; use ``nominal_columns``/
        ``ordinal_columns`` directly only when the distinction actually matters.
        """
        return list(self.nominal_columns) + list(self.ordinal_columns)

    @property
    def ordinal_category_orders(self) -> dict:
        """Return configured ordinal labels in their low-to-high order."""
        return {
            column: list(self.variable_schema[column]["ordinal_order"])
            for column in self.ordinal_columns
            if column in self.variable_schema
            and self.variable_schema[column].get("ordinal_order") is not None
        }

    def decode_ordinal_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Restore configured ordinal labels in a model-space DataFrame."""
        return decode_ordinal_columns(df, self.ordinal_category_orders)

    def protected_group_names(self) -> dict:
        """``{column: {group: name}}`` for the protected ordinal columns.

        The fairness and privacy metrics form their groups on codes; this
        gives each group its readable name (:func:`ordinal_group_names`).
        """
        orders = self.ordinal_category_orders
        return {
            column: ordinal_group_names(orders[column], self.protected_bins.get(column))
            for column in self.protected_columns
            if column in orders
        }

    @property
    def target_is_categorical(self) -> bool:
        """Whether the resolved schema declares the target as categorical.

        Datasets created through the legacy explicit-list configuration have no
        reliable target-kind declaration, so retain the historical assumption
        that their target is categorical.
        """
        target_entry = self.variable_schema.get(self.target_column)
        if target_entry is None:
            return True
        return target_entry.get("kind") == "categorical"

    @property
    def all_categorical_columns(self) -> list:
        """Categorical feature columns plus the target when declared categorical."""
        if self.target_is_categorical:
            return self.categorical_columns + [self.target_column]
        return self.categorical_columns

    def paths(self) -> dict:
        """Where this dataset's CSVs live under :attr:`data_dir`.

        The split CSVs sit at the top. Each imputation run gets its own folder:
        ``imputation_initial/`` holds phase 1 (imputer fitted on the train rows
        outside the tuning split, only written when HPO runs) and
        ``imputation_final/`` holds phase 2 (imputer refitted on all train rows,
        used by the final models and the holdout).
        """
        d = self.data_dir
        initial = d / IMPUTATION_INITIAL_DIRNAME
        final = d / IMPUTATION_FINAL_DIRNAME
        return {
            "full": d / "full.csv",
            "train": d / "train.csv",
            "test": d / "test.csv",
            "search_imputed": initial / "train_imputed.csv",
            "full_imputed": final / "full_imputed.csv",
            "train_imputed": final / "train_imputed.csv",
            "test_imputed": final / "test_imputed.csv",
            "full_imputed_decoded": final / "full_imputed_decoded.csv",
            "train_imputed_decoded": final / "train_imputed_decoded.csv",
            "test_imputed_decoded": final / "test_imputed_decoded.csv",
            "imputation_cache_key": final / IMPUTATION_CACHE_KEY_FILENAME,
        }

    def attach_decoded_imputed_splits(self) -> None:
        """Attach decoded user-facing views for any loaded imputed splits."""
        self.full_imputed_decoded_df = (
            self.decode_ordinal_frame(self.full_imputed_df)
            if self.full_imputed_df is not None
            else None
        )
        self.train_imputed_decoded_df = (
            self.decode_ordinal_frame(self.train_imputed_df)
            if self.train_imputed_df is not None
            else None
        )
        self.test_imputed_decoded_df = (
            self.decode_ordinal_frame(self.test_imputed_df)
            if self.test_imputed_df is not None
            else None
        )


# ---------------------------------------------------------------------------
# UCI loading (with local caching, mirrors the notebook's fetch_ucirepo pattern)
# ---------------------------------------------------------------------------


def _fetch_uci_dataset(uci_id: int, cache_dir: Path):
    """Fetch a UCI dataset, caching features/targets/variables/metadata locally."""
    cache_files = {
        "features": cache_dir / "features.csv",
        "targets": cache_dir / "targets.csv",
        "variables": cache_dir / "variables.csv",
        "metadata": cache_dir / "metadata.json",
    }

    if all(p.exists() for p in cache_files.values()):
        logger.info("Loading cached UCI dataset id=%s from %s", uci_id, cache_dir)
        features = pd.read_csv(cache_files["features"])
        targets = pd.read_csv(cache_files["targets"])
        variables = pd.read_csv(cache_files["variables"])
        with open(cache_files["metadata"]) as f:
            metadata = json.load(f)
        data_ns = types.SimpleNamespace(features=features, targets=targets)
        return types.SimpleNamespace(data=data_ns, variables=variables, metadata=metadata)

    from ucimlrepo import fetch_ucirepo

    logger.info("Fetching UCI dataset id=%s (not cached)", uci_id)
    repo = fetch_ucirepo(id=uci_id)

    ensure_dir(cache_dir)
    repo.data.features.to_csv(cache_files["features"], index=False)
    repo.data.targets.to_csv(cache_files["targets"], index=False)
    repo.variables.to_csv(cache_files["variables"], index=False)
    metadata = repo.metadata if isinstance(repo.metadata, dict) else dict(repo.metadata)
    with open(cache_files["metadata"], "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return repo


def _load_uci(cfg: Config, data_dir: Path) -> tuple:
    repo = _fetch_uci_dataset(cfg.data.uci_id, data_dir / cfg.data.raw_cache_subdir)
    df = pd.concat([repo.data.features, repo.data.targets], axis=1)
    variable_types = None
    if hasattr(repo, "variables") and repo.variables is not None:
        variable_types = dict(zip(repo.variables["name"], repo.variables["type"], strict=True))
    return df, variable_types


#: File extensions read via :func:`pandas.read_parquet` in :func:`_load_local_file`;
#: anything else falls back to :func:`pandas.read_csv`.
_PARQUET_SUFFIXES = (".parquet", ".pq")


def _load_local_file(cfg: Config) -> tuple:
    """Load a local CSV or Parquet file, auto-detected from ``cfg.data.path``'s extension.

    Dispatches on the file extension rather than ``cfg.data.source`` so a
    mismatched ``source`` value (e.g. ``source: csv`` pointing at a ``.parquet``
    file) still loads correctly instead of silently mis-parsing the file.
    """
    path = Path(cfg.data.path)
    suffix = path.suffix.lower()
    if suffix in _PARQUET_SUFFIXES:
        logger.info("Loading local Parquet file: %s", path)
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        logger.info("Loading local CSV file: %s", path)
        # low_memory=False: read the whole file in one pass rather than pandas'
        # default chunked read, which can infer a different dtype per chunk for
        # a column that's almost entirely NaN except for a handful of string
        # values far down the file (e.g. loris_combined.csv's >99%-missing
        # DailyMeds__med_type_0X columns) -- emits `DtypeWarning: Columns (...)
        # have mixed types` and silently mixes float/object dtype for the same
        # column across chunks. Same eventual per-column dtype either way, just
        # inferred consistently in one pass instead of reconciled after the fact.
        df = pd.read_csv(path, low_memory=False)
    else:
        raise ValueError(
            f"Unsupported file extension {suffix!r} for data.path={cfg.data.path!r}; "
            "expected one of .csv, .parquet, .pq"
        )
    return _bools_as_text(df), None


def _bools_as_text(df: pd.DataFrame) -> pd.DataFrame:
    """True/False columns with blanks as the text ``"True"``/``"False"``.

    pandas reads a True/False column that has blanks as ``object`` holding
    Python bools. Every CSV the pipeline writes and reads back with
    :func:`read_like` turns those into the strings ``"True"``/``"False"``, so
    the raw split would hold bools while the imputed and synthetic data hold
    text, and every comparison between them would see two disjoint sets of
    categories (a distance of 1). Converting at load gives every stage the
    same labels. Columns without blanks stay ``bool``, which round-trips.
    """
    for column in df.columns:
        values = df[column]
        if values.dtype != object:
            continue
        observed = values.dropna()
        if len(observed) and observed.map(lambda v: isinstance(v, (bool, np.bool_))).all():
            df[column] = values.map(lambda v: v if pd.isna(v) else str(bool(v)))
    return df


# ---------------------------------------------------------------------------
# Column typing helpers
# ---------------------------------------------------------------------------


def _schema_fingerprint(path: Path) -> str:
    """Return a SHA-256 fingerprint of a variable-schema source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_variable_schema(path: str | Path, modeling_columns: list) -> tuple[dict, str]:
    """Read and strictly validate the explicit variable schema CSV.

    The CSV requires ``column`` and ``kind`` fields. ``kind`` is exactly
    ``categorical`` or ``continuous``. ``ordinal_order`` is optional; when it
    is present it must be a non-empty square-bracketed list on a categorical row, ordered
    from low to high. A blank order denotes a nominal categorical. Every
    retained feature *and* the target must appear exactly once, and no stale
    declarations are accepted.
    """
    schema_path = Path(path)
    if not schema_path.exists():
        raise FileNotFoundError(f"Variable schema file not found: {schema_path}")

    try:
        schema_df = pd.read_csv(schema_path, dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError) as exc:
        raise ValueError(f"Failed to read variable schema CSV {schema_path}: {exc}") from exc

    required_columns = {"column", "kind"}
    missing_columns = required_columns - set(schema_df.columns)
    if missing_columns:
        raise ValueError(
            f"Variable schema {schema_path} is missing required column(s) "
            f"{sorted(missing_columns)}; required columns are 'column' and 'kind'."
        )

    if schema_df["column"].str.strip().eq("").any():
        bad_rows = (schema_df.index[schema_df["column"].str.strip().eq("")] + 2).tolist()
        raise ValueError(
            f"Variable schema {schema_path} has blank column name(s) at CSV row(s) {bad_rows}."
        )
    schema_df["column"] = schema_df["column"].str.strip()
    duplicate_columns = schema_df.loc[schema_df["column"].duplicated(), "column"].tolist()
    if duplicate_columns:
        raise ValueError(
            f"Variable schema {schema_path} declares column(s) more than once: "
            f"{sorted(set(duplicate_columns))}."
        )

    expected_columns = set(modeling_columns)
    declared_columns = set(schema_df["column"])
    missing_declarations = sorted(expected_columns - declared_columns)
    stale_declarations = sorted(declared_columns - expected_columns)
    if missing_declarations or stale_declarations:
        details = []
        if missing_declarations:
            details.append(f"missing declaration(s): {missing_declarations}")
        if stale_declarations:
            details.append(f"stale/non-modeling declaration(s): {stale_declarations}")
        raise ValueError(
            f"Variable schema {schema_path} must declare every retained feature and target exactly "
            f"once after source cleanup; {'; '.join(details)}."
        )

    schema_columns = ["column", "kind"]
    if "ordinal_order" in schema_df.columns:
        schema_columns.append("ordinal_order")
    schema = {}
    for row_number, values in enumerate(
        schema_df[schema_columns].itertuples(index=False, name=None), start=2
    ):
        column, raw_kind, *order_values = values
        kind = raw_kind.strip().lower()
        if kind not in {"categorical", "continuous"}:
            raise ValueError(
                f"Variable schema {schema_path} row {row_number} column {column!r} has invalid "
                f"kind {kind!r}; expected 'categorical' or 'continuous'."
            )

        raw_order = order_values[0] if order_values else ""
        raw_order = raw_order.strip()
        ordinal_order = None
        if raw_order:
            if kind != "categorical":
                raise ValueError(
                    f"Variable schema {schema_path} row {row_number} column {column!r} supplies "
                    "ordinal_order but is declared continuous."
                )
            try:
                ordinal_order = json.loads(raw_order)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Variable schema {schema_path} row {row_number} column {column!r} has invalid "
                    f"ordinal_order value; expected a square-bracketed list: {exc.msg}."
                ) from exc
            if not isinstance(ordinal_order, list) or not ordinal_order:
                raise ValueError(
                    f"Variable schema {schema_path} row {row_number} column {column!r} must use a "
                    "non-empty square-bracketed list for ordinal_order."
                )
            try:
                unique_order_values = {json.dumps(value, sort_keys=True) for value in ordinal_order}
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Variable schema {schema_path} row {row_number} column {column!r} has an "
                    f"ordinal_order value that cannot be represented in JSON: {exc}."
                ) from exc
            if len(unique_order_values) != len(ordinal_order):
                raise ValueError(
                    f"Variable schema {schema_path} row {row_number} column {column!r} has duplicate "
                    "ordinal_order values."
                )
        schema[column] = {"kind": kind, "ordinal_order": ordinal_order}

    logger.info(
        "Loaded strict variable schema from %s: %d columns (%d categorical, %d ordinal)",
        schema_path,
        len(schema),
        sum(entry["kind"] == "categorical" for entry in schema.values()),
        sum(entry["ordinal_order"] is not None for entry in schema.values()),
    )
    return schema, _schema_fingerprint(schema_path)


def schema_column_roles(schema: dict, target_column: str) -> tuple[list, list, dict]:
    """Derive nominal/ordinal compatibility lists and ordinal orders from a schema."""
    nominal_columns = [
        column
        for column, entry in schema.items()
        if column != target_column
        and entry["kind"] == "categorical"
        and entry["ordinal_order"] is None
    ]
    ordinal_columns = [
        column
        for column, entry in schema.items()
        if column != target_column and entry["ordinal_order"] is not None
    ]
    ordinal_orders = {
        column: entry["ordinal_order"]
        for column, entry in schema.items()
        if column != target_column and entry["ordinal_order"] is not None
    }
    return nominal_columns, ordinal_columns, ordinal_orders


def encode_ordinal_columns(df: pd.DataFrame, ordinal_categories: dict) -> pd.DataFrame:
    """Map declared-ordinal columns to integers in their configured natural order.

    ``ordinal_categories`` maps a column name to its category values ordered
    from lowest to highest (e.g. ``{"activity_level": ["Very Light", "Light",
    "Moderate", "Heavy", "Exceptional"]}``, see ``data.ordinal_column_categories``
    in :class:`~synthdata.config.DataConfig`). Unlike
    :func:`label_encode_non_numeric_columns`'s alphabetical fallback (used for
    columns nobody declared an order for), this preserves the column's true
    real-world ordering -- which matters for every backend that treats a
    "numeric" column as continuous, since their natural numeric order is
    exactly what a plain-numeric imputation/generation pass relies on to
    model it correctly. Missing values are preserved as NaN.

    Raises if a configured column is missing from ``df``, or if the column
    contains an observed value not present in its configured category list
    (fail loudly rather than silently coercing an unrecognized category to
    NaN or an arbitrary position).
    """
    out = df.copy()
    for col, categories in ordinal_categories.items():
        if col not in out.columns:
            raise KeyError(
                f"data.ordinal_column_categories references column {col!r}, which is not "
                f"present in the loaded data. Available columns: {list(out.columns)}"
            )
        cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
        # A schema order of [false, true] parses to bools, while a True/False
        # column with blanks is loaded as the text "True"/"False" (_bools_as_text).
        cat_to_idx.update({str(c): i for i, c in enumerate(categories) if isinstance(c, bool)})
        observed = set(out[col].dropna().unique().tolist())
        unknown = observed - set(cat_to_idx)
        if unknown:
            raise ValueError(
                f"data.ordinal_column_categories[{col!r}] does not include observed value(s) "
                f"{sorted(unknown, key=str)}; every value present in the data must be listed "
                f"in its configured order (configured categories={categories})."
            )
        out[col] = out[col].map(cat_to_idx).astype(float)
    return out


def level_key(value):
    """``value`` in a form that is equal for the same level read in different ways.

    A level written 1 in the variable schema can be 1, 1.0 or "1" in a frame,
    depending on the column's type and on whether it was read back from a CSV.
    """
    text = str(value)
    if text in ("True", "False"):
        return float(text == "True")
    try:
        return float(text)
    except ValueError:
        return text


def ordinal_target_order(values: pd.Series, order: list) -> list:
    """``order``, the target's declared levels, after checking that it lists every value.

    The same rule as for an ordinal feature (:func:`encode_ordinal_columns`):
    a value without a declared place stops the load, because no distance to
    the other classes is defined for it.
    """
    known = {level_key(level) for level in order}
    unknown = [v for v in values.dropna().unique().tolist() if level_key(v) not in known]
    if unknown:
        raise ValueError(
            f"The ordinal_order of the target column {values.name!r} does not include observed "
            f"value(s) {sorted(unknown, key=str)}; every value present in the data must be "
            f"listed in its order (declared: {order})."
        )
    return list(order)


def decode_ordinal_columns(df: pd.DataFrame, ordinal_categories: dict) -> pd.DataFrame:
    """Restore ordinal labels from their zero-based model-space codes.

    ``ordinal_categories`` maps each column to the labels used by
    :func:`encode_ordinal_columns`, ordered from low to high. Missing values
    remain missing. Non-integral or out-of-range codes are rejected instead of
    silently producing an invalid category label.
    """
    out = df.copy()
    for col, categories in ordinal_categories.items():
        if col not in out.columns:
            raise KeyError(
                f"Ordinal decoder references column {col!r}, which is not present in the "
                f"DataFrame. Available columns: {list(out.columns)}"
            )
        if not categories:
            raise ValueError(f"Ordinal decoder has no categories configured for column {col!r}")

        try:
            codes = pd.to_numeric(out[col], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Ordinal column {col!r} contains non-numeric model-space values and cannot "
                "be decoded"
            ) from exc

        non_integral = codes.notna() & codes.mod(1).ne(0)
        out_of_range = codes.notna() & ((codes < 0) | (codes >= len(categories)))
        if non_integral.any() or out_of_range.any():
            invalid_codes = codes[non_integral | out_of_range].dropna().tolist()
            raise ValueError(
                f"Ordinal column {col!r} contains invalid model-space code(s) "
                f"{invalid_codes}; expected integral values in [0, {len(categories) - 1}]"
            )

        out[col] = codes.map(dict(enumerate(categories)))
    return out


def restore_ordinal_labels(df: pd.DataFrame, ordinal_categories: dict) -> pd.DataFrame:
    """``df`` with the source's labels in place of ordinal codes, ready to be shared.

    :func:`decode_ordinal_columns` for the listed columns that ``df`` has.
    The labels are stored as objects, so a whole-number label in a column
    with blanks is written as ``1``, not ``1.0``.
    """
    orders = {c: labels for c, labels in ordinal_categories.items() if c in df.columns}
    # Only for its checks: a code without a label raises.
    decode_ordinal_columns(df, orders)
    out = df.copy()
    for column, labels in orders.items():
        codes = pd.to_numeric(df[column])
        out[column] = pd.Series(
            [None if pd.isna(code) else labels[int(code)] for code in codes],
            index=df.index,
            dtype=object,
        )
    return out


def ordinal_group_names(labels: list, edges: list | None = None) -> dict[str, str]:
    """Readable names of the groups formed on an ordinal column's codes.

    ``labels`` is the column's ``ordinal_order`` and ``edges`` its
    ``protected_bins``, if any. The keys are the groups as the metrics write
    them: the code (``"6"`` or ``"6.0"``) or, with edges, the bin label of
    ``generate_bin_labels`` (``"5-5"``). A bin of one level gets that level's
    label, a wider one ``"<lowest> to <highest>"``. Empty when two groups
    would get the same name, so that they stay apart under their codes.
    """
    from synthdata.log_disparity.metric_log_disparity import generate_bin_labels

    texts = [str(label) for label in labels]
    if edges is None:
        if len(set(texts)) < len(texts):
            return {}
        by_code = {str(code): text for code, text in enumerate(texts)}
        return by_code | {str(float(code)): text for code, text in enumerate(texts)}
    names = {}
    for i, group in enumerate(generate_bin_labels(list(edges))):
        low, high = edges[i], edges[i + 1]
        # Upper edge included, the first bin also its lower edge, as in the metrics.
        inside = [t for c, t in enumerate(texts) if low < c <= high or (i == 0 and c == low)]
        if not inside:
            names[group] = f"no level ({group})"
        else:
            names[group] = inside[0] if len(inside) == 1 else f"{inside[0]} to {inside[-1]}"
    return names if len(set(names.values())) == len(names) else {}


_IDENTIFIER_NAME = re.compile(
    # A bare "name" counts only as the whole column name: "site_name" or
    # "program_name" name places and programs, not people.
    r"^name$|(^|_)(id|mrn|ssn|nhs|first_?name|last_?name|surname|full_?name|given_?name|"
    r"family_?name|patient_?name|dob|birth_?date|date_of_birth|email|e_?mail|phone|address|"
    r"street|zip|zipcode|postcode|postal_?code)($|_)",
    re.IGNORECASE,
)


def identifier_like_columns(
    df: pd.DataFrame, feature_columns: list, categorical_columns: list
) -> list:
    """Feature columns that look like direct identifiers.

    Two signals: the name looks like an identifier (``mrn``, ``dob``, ``zip``,
    ``patient_id``...), or a categorical or text column has a distinct value on
    almost every row (a generator can only memorise such a column, and copying it
    into synthetic rows can re-identify a patient). Neither is an error, because
    a ZIP code can be a deliberate quasi-identifier. The data-readiness check
    reports these columns (``identifier_like``).
    """
    flagged = []
    for column in feature_columns:
        values = df[column].dropna()
        if _IDENTIFIER_NAME.search(str(column)) or (
            (column in categorical_columns or not pd.api.types.is_numeric_dtype(values))
            and len(values) >= 50
            and values.nunique() >= 0.9 * len(values)
        ):
            flagged.append(column)
    return flagged


def check_protected_bins(
    df: pd.DataFrame, protected_columns: list, protected_bins: dict, categorical_columns: list
) -> None:
    """Fail when a numeric protected column has no ``data.protected_bins`` entry.

    Fairness metrics, the HPO protected-group screens and log disparity compare
    groups. A categorical or two-valued protected column already has groups; a
    numeric one with more values has none until it is cut into bins, and the
    fairness metrics would otherwise leave it out (or, with no other protected
    column, skip every model) only at the end of a long run. The rule matches
    the grouping in :func:`synthdata.evaluation.syntheval_eval.binarize_protected`.
    """
    unbinned = [
        column
        for column in protected_columns
        if column not in (protected_bins or {})
        and column not in categorical_columns
        and pd.api.types.is_numeric_dtype(df[column])
        and df[column].dropna().nunique() > 2
    ]
    if unbinned:
        example = ", ".join(f"{c}: [edge1, edge2, ...]" for c in unbinned)
        raise ValueError(
            f"data.protected_columns lists numeric column(s) {unbinned} with no bin edges, so "
            "the fairness metrics have no groups to compare for them. Set increasing bin edges "
            "that cover the column's range in data.protected_bins (for example "
            f"protected_bins: {{{example}}}), declare the column categorical in the variable "
            "schema if its values are already groups, or remove it from data.protected_columns."
        )


def warn_non_numeric_feature_columns(
    df: pd.DataFrame, feature_columns: list, categorical_columns: list
) -> list:
    """Log a loud warning for any feature column declared numeric but not actually numeric.

    ``categorical_columns`` here is the caller's already-combined
    ``nominal_columns + ordinal_columns`` list (see ``Dataset.categorical_columns``).
    A column not listed in it is assumed to already be numeric (e.g. an ordinal
    column pre-encoded to integers), but a plain CSV source can still surprise
    us with a string-valued column that was correctly excluded (e.g. an ordinal
    band stored as text like "Light"/"Heavy") yet was never actually
    numeric-encoded at the source. Every downstream imputation/generation
    backend that builds a numeric matrix falls back to label-encoding such
    columns (see :func:`label_encode_non_numeric_columns`), so this check
    doesn't change behavior -- it exists purely to surface the issue
    immediately at dataset-load time (this function is the single source of
    truth for this check; call it here rather than re-deriving the same
    "numeric_columns" filter independently in each backend), rather than it
    being discovered (or, worse, silently missed) deep inside whichever
    backend happens to run first.

    Returns the list of offending column names (empty if none).
    """
    numeric_columns = [c for c in feature_columns if c not in categorical_columns]
    offending = [c for c in numeric_columns if not pd.api.types.is_numeric_dtype(df[c])]
    if offending:
        logger.warning(
            "%d feature column(s) are not listed in data.nominal_columns/data.ordinal_columns "
            "(so are assumed numeric) but actually contain non-numeric values: %s. Every backend "
            "falls back to label-encoding these columns (preserves missingness, but does not "
            "guarantee categories are numbered in their true order -- alphabetical by default). "
            "Add them to data.nominal_columns (if unordered) or data.ordinal_columns (with an "
            "entry in data.ordinal_column_categories if not already numeric-coded) for correct "
            "treatment.",
            len(offending),
            offending,
        )
    return offending


def remap_binary_one_two(df: pd.DataFrame) -> pd.DataFrame:
    """Remap any column whose only non-null unique values are {1, 2} to {0, 1}."""
    out = df.copy()
    binary_cols = [c for c in out.columns if set(out[c].dropna().unique().tolist()) == {1, 2}]
    if binary_cols:
        out[binary_cols] = out[binary_cols] - 1
    return out


def cast_integer_like_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Cast fully-observed, whole-numbered columns to int dtype (no-op otherwise).

    Some libraries (e.g. SynthEval's ``AnalysisConfig``) infer "categorical" from
    dtype rather than cardinality, so a numerically-binary column stored as
    float (e.g. {0.0, 1.0}) would silently be treated as continuous downstream.
    """
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            continue
        series = out[c]
        if series.isna().any() or not pd.api.types.is_numeric_dtype(series):
            continue
        if np.all(np.mod(series, 1) == 0):
            out[c] = series.astype(int)
    return out


def label_encode_non_numeric_columns(
    df: pd.DataFrame, columns: list, categorical_columns: list | None = None
) -> tuple[pd.DataFrame, dict]:
    """Factorize non-numeric columns (and any declared categorical ones) to integer codes.

    Some backends (``TabImputeCategorical``, TabPFN) require a fully numeric
    matrix, but a plain CSV source (unlike the pre-encoded UCI hepatitis
    example) commonly has string-valued categorical columns (e.g.
    "Light"/"Heavy"/...) -- those are always factorized regardless of
    ``categorical_columns``. Missing values are preserved as NaN so they're
    still treated as missing rather than a category. Returns the encoded
    frame plus ``{column: categories}``, needed to decode output back to the
    original labels via :func:`decode_label_encoded_columns`.

    ``categorical_columns`` (if given) additionally forces factorization for
    columns that are *already numeric* but represent a category, not a
    continuous quantity -- e.g. a 5-level ordinal stored as raw values
    ``{1..5}``, or a binary variable stored as ``{0, 2}``. Without this, such
    a column would pass through unencoded, and some backends' internal
    categorical handling returns *compact 0-indexed class predictions*
    regardless of the input's actual value domain (confirmed for TabPFN's
    unsupervised experiment API): a 5-class column's synthetic output would
    come back as ``{0..4}`` instead of the true ``{1..5}``, and a ``{0, 2}``
    binary column's as ``{0, 1}`` instead of ``{0, 2}`` -- silently shifting/
    relabeling the column's entire domain in the synthetic output. Routing
    every declared categorical column through the same factorize/decode
    round-trip as string columns (regardless of dtype) guarantees the model
    only ever sees/produces compact 0-indexed codes internally, and that
    :func:`decode_label_encoded_columns` always maps back to the true
    observed domain afterward. Already-numeric columns *not* listed in
    ``categorical_columns`` (i.e. genuinely continuous ones) still pass
    through unchanged.
    """
    encoded = df[columns].copy()
    category_maps = {}
    force_factorize = set(categorical_columns or [])
    for col in columns:
        if pd.api.types.is_numeric_dtype(encoded[col]) and col not in force_factorize:
            continue
        codes, categories = pd.factorize(encoded[col], sort=True)
        codes = codes.astype(float)
        codes[codes == -1] = np.nan  # factorize maps NaN -> -1
        encoded[col] = codes
        category_maps[col] = categories
    return encoded, category_maps


def decode_label_encoded_columns(df: pd.DataFrame, category_maps: dict) -> pd.DataFrame:
    """Invert :func:`label_encode_non_numeric_columns`, mapping codes back to labels."""
    decoded = df.copy()
    for col, categories in category_maps.items():
        if col not in decoded.columns:
            continue
        codes = decoded[col].round().clip(0, len(categories) - 1).astype(int)
        decoded[col] = categories.take(codes)
    return decoded


def mask_outliers_as_missing(
    df: pd.DataFrame, columns: list, threshold: float, fit_index: pd.Index | None = None
) -> pd.DataFrame:
    """Set numeric values beyond ``threshold`` std-devs of their column mean to NaN.

    The mean and standard deviation come from the rows in ``fit_index`` (all
    rows when ``None``) and the rule is then applied to every row, like any
    other preprocessing step fitted on training rows. The log reports how
    many cells were masked, never the values: the most extreme
    values of a column are the ones most likely to identify a patient.

    Plain (non-robust) mean/std, not a robust median/MAD-based z-score: many of
    this kind of column are zero-/mode-inflated ordinal-ish measures (e.g. a
    day-count column with median=MAD=1 but a legitimate long tail out to 30),
    for which MAD-based z-scores false-positive heavily on real boundary values
    (confirmed empirically) while under-flagging true outliers whenever the
    "bulk" of the column has zero MAD (all-too-common for zero-inflated
    columns). Plain std is itself inflated by genuine outliers, but for a
    single (or few) extreme value(s) among ``n`` otherwise-plausible ones its
    z-score stays roughly ``sqrt(n)`` regardless of how extreme the value is,
    which is more than enough separation at this dataset's scale. Catches both
    "not administered" sentinel codes (e.g. a lone 999 among otherwise 0-30
    values) and corrupt outlier rows (e.g. a derived metric blown up by a
    division artifact), either of which can otherwise cause float32 overflow
    inside TabPFN/TabImpute. Non-numeric and constant (zero-std) columns are
    left untouched.

    Deliberately a single pass (not iterative): re-fitting mean/std after each
    removal and repeating would catch smaller residual outliers, but also
    cascades into masking legitimate boundary values (confirmed empirically --
    e.g. removing a 999 sentinel from a 0-31 day-count column shrinks std
    enough that a legitimate, repeated 30 then looks like an "outlier" too).
    A single pass only removes the most egregious values -- exactly what's
    needed to avoid literal float32 infinity/overflow -- and leaves smaller
    (still-plausible) residual outliers alone.
    """
    out = df.copy()
    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        series = out[col]
        fitted = series if fit_index is None else series.loc[fit_index]
        mean = fitted.mean()
        std = fitted.std()
        if not std or np.isnan(std):
            if fit_index is not None:
                differing = int(
                    (series.notna() & (series != mean)).sum()
                    if fitted.notna().any()
                    else series.notna().sum()
                )
                if differing:
                    logger.warning(
                        "Outlier masking skipped %r: it has at most one distinct value in the "
                        "rows the mean and standard deviation come from, so no z-score "
                        "exists; %d value(s) in other rows differ from it and were not masked",
                        col,
                        differing,
                    )
            continue
        z = (series - mean).abs() / std
        outliers = z > threshold
        if outliers.any():
            n_fit = int(outliers.sum() if fit_index is None else outliers.loc[fit_index].sum())
            logger.info(
                "Masking %d outlier value(s) in %r as missing (|z| > %.1f; %d of them in the "
                "rows the mean and standard deviation come from)",
                int(outliers.sum()),
                col,
                threshold,
                n_fit,
            )
            out.loc[outliers, col] = np.nan
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


MISSING_INDICATOR_SUFFIX = "__missing"


def add_missing_indicators(
    df: pd.DataFrame,
    columns: list,
    fit_index: pd.Index,
    min_missing_fraction: float,
    covered: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Append a 0/1 ``<column>__missing`` feature for frequently missing columns.

    A column gets one when at least ``min_missing_fraction`` of the
    ``fit_index`` rows miss it. The indicator is computed from the raw values
    (scikit-learn's ``MissingIndicator`` gives the same matrix), so it is
    fully observed and identical whichever imputer runs later. Missing
    indicators are standard in clinical prediction models (Sperrin et al.,
    *Stat Med* 2020). ``covered`` (True where a block flag already marks the
    cell, see :func:`add_block_indicators`) leaves those cells out of both the
    share and the flag. Returns the widened frame and ``{indicator: column}``.
    """
    missing = df[columns].isna()
    if covered is not None:
        missing = missing & ~covered.reindex(columns=columns, fill_value=False)
    fractions = missing.loc[fit_index].mean()
    chosen = [c for c in columns if fractions[c] >= min_missing_fraction]
    indicators = {f"{c}{MISSING_INDICATOR_SUFFIX}": c for c in chosen}
    clash = [c for c in indicators if c in df.columns]
    if clash:
        raise ValueError(f"Missing-indicator column names already exist in the data: {clash}")
    if not indicators:
        return df, {}
    flags = pd.DataFrame(
        {name: missing[column].astype(int) for name, column in indicators.items()},
        index=df.index,
    )
    return pd.concat([df, flags], axis=1), indicators


def add_block_indicators(df: pd.DataFrame, blocks: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Append one 0/1 ``<block>__missing`` feature per block of columns.

    The flag is 1 where every column of the block is missing (the form was not
    filled in). Returns the widened frame, ``{indicator: [columns]}`` and a
    boolean frame of the cells the flags cover, for
    :func:`add_missing_indicators`.
    """
    indicators = {f"{name}{MISSING_INDICATOR_SUFFIX}": list(cols) for name, cols in blocks.items()}
    covered = pd.DataFrame(False, index=df.index, columns=df.columns)
    if not indicators:
        return df, {}, covered
    clash = [c for c in indicators if c in df.columns]
    if clash:
        raise ValueError(f"Block indicator column names already exist in the data: {clash}")
    flags = {}
    for name, cols in indicators.items():
        whole = df[cols].isna().all(axis=1)
        flags[name] = whole.astype(int)
        covered.loc[whole, cols] = True
    return pd.concat([df, pd.DataFrame(flags, index=df.index)], axis=1), indicators, covered


def resolve_blocks(
    blocks: dict | str,
    df: pd.DataFrame,
    columns: list,
    fit_index: pd.Index,
    min_missing_fraction: float,
    min_jaccard: float,
    indicator_only: list,
) -> dict:
    """Configured blocks, or blocks found on the ``fit_index`` rows for ``"auto"``."""
    # The config allows only "auto" as a string.
    if isinstance(blocks, str):
        from synthdata.missing_blocks import block_names, find_blocks

        shares = df.loc[fit_index, columns].isna().mean()
        candidates = [
            c for c in columns if shares[c] >= min_missing_fraction and c not in indicator_only
        ]
        return block_names(find_blocks(df.loc[fit_index, candidates].isna(), min_jaccard))
    unknown = sorted({c for cols in blocks.values() for c in cols} - set(columns))
    if unknown:
        raise KeyError(f"imputation.missing_indicators.blocks names unknown features: {unknown}")
    dropped = sorted({c for cols in blocks.values() for c in cols} & set(indicator_only))
    if dropped:
        raise ValueError(
            f"Columns {dropped} are in a missing block but would keep only their indicator "
            "(indicator_only_fraction); list them in keep_values_columns or leave them out "
            "of the block."
        )
    seen: dict = {}
    for name, cols in blocks.items():
        for c in cols:
            if c in seen:
                raise ValueError(f"Column {c!r} is in two missing blocks: {seen[c]}, {name}")
            seen[c] = name
    return dict(blocks)


def remask_synthetic(
    synthetic: pd.DataFrame, indicators: dict, blocks: dict | None = None
) -> pd.DataFrame:
    """Blank synthetic values whose synthetic indicator is 1, then drop the indicators.

    ``indicators`` maps a column flag to its column and ``blocks`` a block
    flag to its columns. This gives the released data the missingness pattern
    the generator learned instead of a fully filled table.
    """
    out = synthetic.copy()
    targets = {name: [column] for name, column in indicators.items()}
    for name, columns in (blocks or {}).items():
        targets[name] = list(columns)
    for name, columns in targets.items():
        if name not in out.columns:
            continue
        flagged = pd.to_numeric(out[name], errors="coerce").round() == 1
        for column in columns:
            if column in out.columns:
                out[column] = out[column].where(~flagged)
    return out.drop(columns=[c for c in targets if c in out.columns])


def stratification_key(
    df: pd.DataFrame,
    columns: list,
    bins: list | None,
    groups: pd.Series,
    min_groups: int,
) -> pd.Series:
    """Joint stratum label per row, with sparse strata merged into the first column's.

    Each column is binned by its edges (if any) into left-closed intervals,
    missing values become their own ``"missing"`` level, and the levels are
    joined into one label. A joint stratum holding fewer than ``min_groups``
    distinct ``groups`` (patients) cannot be spread over the folds, so its
    rows fall back to the label of ``columns[0]`` alone.
    """
    bins = bins if bins is not None else [None] * len(columns)
    parts = []
    for column, edges in zip(columns, bins, strict=True):
        values = df[column]
        if edges is not None:
            values = pd.cut(values, [-np.inf, *edges, np.inf], right=False)
        parts.append(values.astype("string").fillna("missing").astype(str))
    first = parts[0]
    key = first
    for part in parts[1:]:
        key = key + "|" + part
    patients_per_key = groups.groupby(key).nunique()
    sparse = key.isin(patients_per_key.index[patients_per_key < min_groups])
    return key.where(~sparse, first)


def split_by_patient(
    df: pd.DataFrame,
    patient_ids: pd.Series | None,
    fractions: tuple[float, float, float],
    seed: int,
    strata: pd.Series | None,
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Split rows into train/tuning/holdout so that no patient spans two splits.

    Uses :class:`sklearn.model_selection.StratifiedGroupKFold` with k folds,
    where k is the smallest fold count that turns ``fractions`` (train,
    tuning, holdout shares) into whole folds; the first folds become the
    holdout, the next ones tuning and the rest train. Folds balance rows
    (encounters), not patient counts. Whole patients stay
    together while the row-level ``strata`` labels stay as balanced as the
    groups allow. With ``patient_ids=None`` every row is its own patient.
    Returns the three row-index sets in ``df`` order.
    """
    groups = pd.Series(np.arange(len(df)), index=df.index) if patient_ids is None else patient_ids
    if not groups.index.equals(df.index):
        raise ValueError("patient_ids must be aligned to the rows of df")
    if groups.isna().any():
        raise ValueError(
            f"data.patient_id_column has {int(groups.isna().sum())} missing value(s); "
            "every row needs a patient identifier"
        )
    n_folds = split_fold_count(fractions)
    if groups.nunique() < n_folds:
        raise ValueError(f"the split needs at least {n_folds} patients, got {groups.nunique()}")
    labels = np.zeros(len(df), dtype=int) if strata is None else strata.to_numpy()
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of_row = np.empty(len(df), dtype=int)
    for fold, (_, rows) in enumerate(folds.split(np.zeros(len(df)), labels, groups.astype(str))):
        fold_of_row[rows] = fold
    n_holdout = round(fractions[2] * n_folds)
    n_tuning = round(fractions[1] * n_folds)
    holdout = fold_of_row < n_holdout
    tuning = (fold_of_row >= n_holdout) & (fold_of_row < n_holdout + n_tuning)
    train = ~(holdout | tuning)
    return df.index[train], df.index[tuning], df.index[holdout]


def split_balance_report(
    strata_frame: pd.DataFrame, splits: dict[str, pd.Index], groups: pd.Series
) -> pd.DataFrame:
    """Rows, patients and the share of each stratify-column level per split."""
    records = []
    for split, index in splits.items():
        for column in strata_frame.columns:
            counts = strata_frame.loc[index, column].value_counts()
            for level, n_rows in counts.items():
                records.append(
                    {
                        "split": split,
                        "column": column,
                        "level": level,
                        "n_rows": int(n_rows),
                        "share": float(n_rows / max(len(index), 1)),
                    }
                )
        records.append(
            {
                "split": split,
                "column": "(all)",
                "level": f"{groups.loc[index].nunique()} patients",
                "n_rows": int(len(index)),
                "share": 1.0,
            }
        )
    return pd.DataFrame.from_records(records)


def write_dataset_manifest(cfg: Config, dataset: Dataset) -> None:
    """Record which dataset version/source produced ``dataset.data_dir``.

    Unlike experiments (see :mod:`synthdata.experiment`), which version each
    generation/evaluation/plot *run*, this manifest versions the *dataset
    itself*: it is written once per `data_dir` (i.e. once per `data.version`)
    and updated (timestamp/commit refreshed) on every subsequent load, so a
    collaborator can tell exactly which source config produced any cached
    `data/<name>/<version>/` directory.
    """
    manifest_path = dataset.data_dir / "dataset_manifest.json"
    manifest = {
        "dataset_name": dataset.name,
        "dataset_version": dataset.version,
        "source": cfg.data.source,
        "uci_id": cfg.data.uci_id,
        "path": cfg.data.path,
        "target_column": dataset.target_column,
        "feature_columns": dataset.feature_columns,
        "nominal_columns": dataset.nominal_columns,
        "ordinal_columns": dataset.ordinal_columns,
        "variable_schema": dataset.variable_schema,
        "variable_schema_fingerprint": dataset.variable_schema_fingerprint,
        "source_fingerprint": dataset.source_fingerprint,
        "full_fingerprint": dataframe_fingerprint(dataset.full_df),
        "train_split_fingerprint": dataframe_fingerprint(dataset.train_df),
        "test_split_fingerprint": dataframe_fingerprint(dataset.test_df),
        "quasi_identifier_columns": dataset.quasi_identifier_columns,
        "sensitive_columns": dataset.sensitive_columns,
        "protected_columns": dataset.protected_columns,
        "n_rows": int(len(dataset.full_df)),
        "n_train": int(len(dataset.train_df)),
        "n_test": int(len(dataset.test_df)),
        "n_tuning": int(len(dataset.tuning_index)),
        "tuning_split_fingerprint": dataframe_fingerprint(dataset.tuning_df),
        "patient_id_column": dataset.patient_id_column,
        "n_patients": dataset.n_patients,
        "split_fractions": {
            "train": cfg.data.train_fraction,
            "tuning": cfg.data.tuning_fraction,
            "holdout": cfg.data.holdout_fraction,
        },
        "stratify_columns": cfg.data.stratify_columns,
        "stratify_bins": cfg.data.stratify_bins,
        "seed": cfg.seed,
        "last_loaded_at": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
    }
    # The load time and commit are refreshed in place on every load. Anything
    # else that differs says the folder now holds another dataset: the
    # manifest that described the earlier one is kept (superseded/).
    refreshed = ("last_loaded_at", "git_commit")
    previous = None
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            previous = None
    current = json.loads(json.dumps(manifest, default=str))
    same = previous is not None and all(
        previous.get(key) == current.get(key)
        for key in (set(previous) | set(current)) - set(refreshed)
    )
    # The manifest names columns and their roles (for example which column
    # holds the patient identifier) and gives counts and fingerprints. It
    # holds no patient-level value, and it sits beside the cleaned data files
    # in the access-controlled data folder, so it is stored as plain JSON.
    text = json.dumps(manifest, indent=2, default=str)
    if same:
        manifest_path.write_text(text)
    else:
        with versioned_write(
            manifest_path,
            dataset.data_dir,
            "the dataset was loaded again with another source, schema, roles or split",
        ) as draft:
            draft.write_text(text)


def load_dataset(cfg: Config) -> Dataset:
    """Load, type, and split the dataset described by ``cfg.data``.

    Produces (and caches to ``cfg.data.data_dir/data_v_<cfg.data.version>``)
    ``full.csv``, ``train.csv``, and ``test.csv``. These are the
    pre-imputation splits; :mod:`synthdata.imputation` later fills in
    ``*_imputed.csv`` variants aligned to the same row indices.
    """
    data_dir_base = Path(cfg.data.data_dir)
    data_version_scope = f"data_v_{cfg.data.version}" if cfg.data.version else "data_v_unversioned"
    data_dir = ensure_dir(data_dir_base / data_version_scope)
    # Before any row is read, so that no library can put rows outside the data folder.
    confine_temp_files(data_dir)

    if cfg.data.source == "uci":
        df, variable_types = _load_uci(cfg, data_dir)
        source_fingerprint = dataframe_fingerprint(df)
    elif cfg.data.source in ("csv", "parquet"):
        df, variable_types = _load_local_file(cfg)
        source_fingerprint = file_fingerprint(cfg.data.path)
    else:
        raise ValueError(f"Unknown data.source: {cfg.data.source!r}")

    if cfg.data.uppercase_columns:
        df.columns = df.columns.str.upper()
        if variable_types is not None:
            variable_types = {k.upper(): v for k, v in variable_types.items()}

    patient_id_column = cfg.data.patient_id_column
    if patient_id_column is not None and patient_id_column not in df.columns:
        raise KeyError(
            f"data.patient_id_column {patient_id_column!r} not found in loaded data columns: "
            f"{list(df.columns)}"
        )

    if cfg.data.drop_columns:
        df = df.drop(
            columns=[c for c in cfg.data.drop_columns if c in df.columns and c != patient_id_column]
        )

    if cfg.data.raw_target_column and cfg.data.raw_target_column in df.columns:
        df = df.rename(columns={cfg.data.raw_target_column: cfg.data.target_column})

    if cfg.data.remap_binary_one_two:
        df = remap_binary_one_two(df)

    target_column = cfg.data.target_column
    if target_column not in df.columns:
        raise KeyError(
            f"target_column '{target_column}' not found in loaded data columns: {list(df.columns)}"
        )

    if cfg.data.drop_rows_missing_target:
        n_before = len(df)
        df = df[df[target_column].notna()].reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped:
            logger.info(
                "Dropped %d/%d rows with missing target_column %r",
                n_dropped,
                n_before,
                target_column,
            )

    # The identifier only decides the split; it is never a modeling column.
    patient_ids = df.pop(patient_id_column) if patient_id_column is not None else None

    feature_columns = [c for c in df.columns if c != target_column]
    modeling_columns = feature_columns + [target_column]
    variable_schema = {}
    variable_schema_fingerprint = None
    target_order = None

    if cfg.data.variable_schema_path:
        variable_schema, variable_schema_fingerprint = load_variable_schema(
            cfg.data.variable_schema_path, modeling_columns
        )
        nominal_columns, ordinal_columns, ordinal_orders = schema_column_roles(
            variable_schema, target_column
        )
        if ordinal_orders:
            df = encode_ordinal_columns(df, ordinal_orders)
        declared = variable_schema[target_column]["ordinal_order"]
        if declared is not None:
            target_order = ordinal_target_order(df[target_column], declared)
    else:
        # Legacy explicit lists remain readable so existing recorded experiments
        # can be reproduced. New datasets must use variable_schema_path; no
        # dtype/cardinality inference is permitted here.
        if cfg.data.nominal_columns is None:
            raise ValueError(
                "data.variable_schema_path is required for new datasets. Existing configurations "
                "may temporarily provide an explicit data.nominal_columns list together with "
                "data.ordinal_columns, but automatic type inference is not supported."
            )
        ordinal_orders = dict(cfg.data.ordinal_column_categories)
        if ordinal_orders:
            df = encode_ordinal_columns(df, ordinal_orders)
        ordinal_columns = [c for c in cfg.data.ordinal_columns if c in feature_columns]
        if target_column in ordinal_orders:
            # Encoded above, unlike a target declared in a variable schema.
            target_order = list(range(len(ordinal_orders[target_column])))
        elif target_column in cfg.data.ordinal_columns:
            levels = df[target_column].dropna().unique().tolist()
            if any(isinstance(level_key(level), str) for level in levels):
                logger.warning(
                    "data.ordinal_columns lists the target %r, but its text values have no known "
                    "order without data.ordinal_column_categories: it is scored as nominal",
                    target_column,
                )
            else:
                target_order = sorted(levels, key=level_key)
        nominal_columns = [
            c
            for c in cfg.data.nominal_columns
            if c in feature_columns and c not in set(ordinal_columns)
        ]
        variable_schema = {
            column: {
                "kind": "categorical"
                if column == target_column or column in nominal_columns + ordinal_columns
                else "continuous",
                "ordinal_order": cfg.data.ordinal_column_categories.get(column),
            }
            for column in modeling_columns
        }
    categorical_columns = nominal_columns + ordinal_columns
    warn_non_numeric_feature_columns(df, feature_columns, categorical_columns)

    target_is_categorical = (
        variable_schema.get(target_column, {}).get("kind", "categorical") == "categorical"
    )

    # Cast whole-numbered categorical columns to a proper int dtype.
    # Some downstream tooling (e.g. SynthEval's AnalysisConfig) infers "categorical"
    # from dtype (object/int) rather than cardinality, so a float-typed {0.0, 1.0}
    # categorical column would otherwise silently be treated as continuous.
    columns_to_cast = categorical_columns + ([target_column] if target_is_categorical else [])
    df = cast_integer_like_columns(df, columns_to_cast)

    for key in ("quasi_identifier_columns", "sensitive_columns", "protected_columns"):
        missing = [c for c in getattr(cfg.data, key) or [] if c not in df.columns]
        if missing:
            raise KeyError(f"data.{key} not found in data: {missing}")
    fractions = (cfg.data.train_fraction, cfg.data.tuning_fraction, cfg.data.holdout_fraction)
    groups = (
        patient_ids if patient_ids is not None else pd.Series(np.arange(len(df)), index=df.index)
    )
    if cfg.data.stratify_columns is not None:
        stratify_columns = list(cfg.data.stratify_columns)
    else:
        # A continuous target has no classes to balance.
        stratify_columns = [target_column] if target_is_categorical else []
    missing_strata = [c for c in stratify_columns if c not in df.columns]
    if missing_strata:
        raise KeyError(f"data.stratify_columns not found in data: {missing_strata}")
    strata = None
    strata_frame = pd.DataFrame(index=df.index)
    if stratify_columns:
        bins = cfg.data.stratify_bins or [None] * len(stratify_columns)
        for column, edges in zip(stratify_columns, bins, strict=True):
            strata_frame[column] = stratification_key(df, [column], [edges], groups, 0)
        strata = stratification_key(
            df, stratify_columns, bins, groups, min_groups=split_fold_count(fractions)
        )
    train_only, tuning_index, holdout_index = split_by_patient(
        df, patient_ids, fractions, seed=cfg.seed, strata=strata
    )
    if cfg.data.outlier_zscore_threshold is not None and cfg.data.outlier_columns:
        # After the split, with the mean and standard deviation of the
        # search-train rows only, so no tuning or holdout value decides what
        # is masked. The split itself is drawn from the recorded values.
        outlier_columns = [
            c
            for c in cfg.data.outlier_columns
            if c in feature_columns and c not in categorical_columns
        ]
        circular = sorted(set(outlier_columns) & set(stratify_columns))
        if circular:
            raise ValueError(
                f"data.outlier_columns and the stratification columns share {circular}. The "
                "outlier rule is fitted on the training rows, which the stratified split "
                "defines, so the split cannot use a column the rule changes. Remove the "
                "column from one of the two, or clean its sentinel codes in the source file."
            )
        df = mask_outliers_as_missing(
            df, outlier_columns, cfg.data.outlier_zscore_threshold, fit_index=train_only
        )
    # After outlier masking, so a masked sentinel code is not counted as a value.
    check_protected_bins(
        df, list(cfg.data.protected_columns or []), cfg.data.protected_bins, categorical_columns
    )
    missing_indicator_columns = {}
    missing_block_columns = {}
    indicator_only_values = pd.DataFrame(index=df.index)
    indicator_cfg = cfg.imputation.missing_indicators
    if cfg.imputation.enabled and indicator_cfg.enabled:
        # Chosen on the rows the first imputer fits on, so both fits and the
        # holdout share one column set that no held-out row influenced.
        protected_from_dropping = {
            *indicator_cfg.keep_values_columns,
            *stratify_columns,
            *cfg.data.quasi_identifier_columns,
            *cfg.data.sensitive_columns,
            *(cfg.data.protected_columns or []),
        }
        fractions_missing = df.loc[train_only, feature_columns].isna().mean()
        threshold = indicator_cfg.indicator_only_fraction
        indicator_only = [
            column
            for column in feature_columns
            if threshold is not None
            and fractions_missing[column] >= max(threshold, indicator_cfg.min_missing_fraction)
            and column not in protected_from_dropping
        ]
        blocks = resolve_blocks(
            indicator_cfg.blocks,
            df,
            feature_columns,
            train_only,
            indicator_cfg.min_missing_fraction,
            indicator_cfg.block_min_jaccard,
            indicator_only,
        )
        df, missing_block_columns, covered = add_block_indicators(df, blocks)
        if missing_block_columns:
            logger.info(
                "One missing flag per block of columns missing together: %s",
                {k: len(v) for k, v in missing_block_columns.items()},
            )
        df, missing_indicator_columns = add_missing_indicators(
            df, feature_columns, train_only, indicator_cfg.min_missing_fraction, covered
        )
        new_flags = list(missing_indicator_columns) + list(missing_block_columns)
        feature_columns = feature_columns + new_flags
        nominal_columns = nominal_columns + new_flags
        variable_schema = {
            **variable_schema,
            **{c: {"kind": "categorical", "ordinal_order": None} for c in new_flags},
        }
        if indicator_only:
            # Generators model only whether these were recorded; values are
            # filled in afterwards for "recorded" synthetic rows (see
            # synthdata.generation.cart_fill), never imputed.
            indicator_only_values = df[indicator_only].copy()
            df = df.drop(columns=indicator_only)
            feature_columns = [c for c in feature_columns if c not in indicator_only]
            nominal_columns = [c for c in nominal_columns if c not in indicator_only]
            ordinal_columns = [c for c in ordinal_columns if c not in indicator_only]
            logger.info(
                "%d column(s) missing in at least %.0f%% of train rows keep only their "
                "indicator during imputation and generation: %s",
                len(indicator_only),
                100 * (threshold or 0),
                indicator_only,
            )
    # train_df keeps the tuning rows: HPO searches on train_df minus tuning,
    # final models refit on all of it.
    train_df = df.loc[~df.index.isin(holdout_index)]
    test_df = df.loc[holdout_index]
    split_report = split_balance_report(
        strata_frame,
        {"train": train_only, "tuning": tuning_index, "holdout": holdout_index},
        groups,
    )
    if patient_ids is not None:
        n_patients = {
            "train": int(patient_ids.loc[train_df.index].nunique()),
            "tuning": int(patient_ids.loc[tuning_index].nunique()),
            "test": int(patient_ids.loc[test_df.index].nunique()),
        }
    else:
        n_patients = {"train": len(train_df), "tuning": len(tuning_index), "test": len(test_df)}

    dataset = Dataset(
        name=cfg.name,
        target_column=target_column,
        feature_columns=feature_columns,
        nominal_columns=nominal_columns,
        ordinal_columns=ordinal_columns,
        sensitive_columns=list(cfg.data.sensitive_columns),
        quasi_identifier_columns=list(cfg.data.quasi_identifier_columns),
        protected_columns=list(cfg.data.protected_columns or []),
        protected_bins=dict(cfg.data.protected_bins or {}),
        data_dir=data_dir,
        full_df=df,
        train_df=train_df,
        test_df=test_df,
        version=cfg.data.version,
        variable_schema=variable_schema,
        variable_schema_fingerprint=variable_schema_fingerprint,
        source_fingerprint=source_fingerprint,
        patient_id_column=patient_id_column,
        n_patients=n_patients,
        patient_ids=patient_ids,
        tuning_index=tuning_index,
        missing_indicator_columns=missing_indicator_columns,
        missing_block_columns=missing_block_columns,
        indicator_only_values=indicator_only_values,
        encoded_ordinal_orders={
            column: list(labels)
            for column, labels in ordinal_orders.items()
            # As text, because False == 0 in Python.
            if [str(label) for label in labels] != [str(code) for code in range(len(labels))]
        },
        target_order=target_order,
    )

    paths = dataset.paths()
    # Every load writes the splits. The same data gives the same bytes and
    # the files stay as they are; when the source, the cleaning or the split
    # changed under the same data.version, the earlier files are what
    # existing experiments were made from, so they move to
    # <data_dir>/superseded/<UTC time>/ and are not overwritten.
    changed = "the dataset was loaded again and its cleaned data or split came out different"
    for path, frame in (
        (paths["full"], df),
        (paths["train"], train_df),
        (paths["test"], test_df),
        (data_dir / "split_report.csv", split_report),
    ):
        with versioned_write(path, data_dir, changed) as draft:
            frame.to_csv(draft, index=False)

    write_dataset_manifest(cfg, dataset)

    logger.info(
        "Loaded dataset '%s' (version=%s): %d rows, %d features (%d categorical: %d nominal + "
        "%d ordinal), target=%r, QIs=%s, sensitive=%s, protected=%s, train=%d (of which tuning=%d)/test=%d rows "
        "(%d/%d/%d patients)",
        cfg.name,
        cfg.data.version or "unversioned",
        len(df),
        len(feature_columns),
        len(nominal_columns) + len(ordinal_columns),
        len(nominal_columns),
        len(ordinal_columns),
        target_column,
        dataset.quasi_identifier_columns,
        dataset.sensitive_columns,
        dataset.protected_columns,
        len(train_df),
        len(tuning_index),
        len(test_df),
        n_patients["train"],
        n_patients["tuning"],
        n_patients["test"],
    )
    return dataset


def migrate_legacy_imputation_layout(dataset: Dataset) -> None:
    """Move imputed CSVs cached before the per-run folders into those folders.

    Earlier versions wrote every imputed CSV at the top of ``data_dir``. Moving
    them (only where the new location is still empty) keeps an expensive cache
    usable; the usual provenance checks then decide whether it is still valid.
    """
    paths = dataset.paths()
    moved = []
    for name, key in _LEGACY_IMPUTATION_FILES.items():
        legacy, target = dataset.data_dir / name, paths[key]
        if legacy.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            legacy.replace(target)
            moved.append(name)
    if moved:
        logger.info(
            "Moved imputed data cached in the old layout under %s into %s/ and %s/: %s",
            dataset.data_dir,
            IMPUTATION_INITIAL_DIRNAME,
            IMPUTATION_FINAL_DIRNAME,
            moved,
        )


def in_reference_order(frame: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with its columns in ``reference``'s order.

    Columns the reference lacks keep their relative order after the shared
    ones; columns ``frame`` lacks are not added (the output checks report
    both). Several metric libraries match columns by position, not by name:
    scikit-learn refuses a predict frame whose columns are permuted, and
    distance, nearest-neighbour and privacy metrics that convert to arrays
    would silently compare different columns.
    """
    shared = [c for c in reference.columns if c in frame.columns]
    order = shared + [c for c in frame.columns if c not in reference.columns]
    if list(frame.columns) == order:
        return frame
    return frame[order]


def in_reference_dtypes(
    frame: pd.DataFrame, reference: pd.DataFrame, name: str = "frame"
) -> pd.DataFrame:
    """Return ``frame`` with numeric columns cast to ``reference``'s dtype where no value changes.

    A generator, or a CSV read back, can hand over a column of integer codes
    as floats (``1.0`` for ``1``) or the reverse. Metrics that compare
    values as text or by hash (one-hot levels, subgroup labels, exact-copy
    checks) then see different categories on the two sides. A column is cast
    only when both dtypes are plain numeric and every value survives the
    cast unchanged. A float column that cannot become the reference's
    integer column (it holds a missing value or a fraction) is left as it is
    and named in a warning, because that difference is in the data and not
    in its storage; any other column a cast would change is left silently
    (two float or two integer widths compare equal as they are).
    """
    casts, not_integers = {}, []
    for column in reference.columns.intersection(frame.columns):
        have, want = frame[column].dtype, reference[column].dtype
        if have == want:
            continue
        if not all(isinstance(d, np.dtype) and d.kind in "iuf" for d in (have, want)):
            continue
        values = frame[column].to_numpy()
        cast = None
        if np.isfinite(values).all():
            with np.errstate(invalid="ignore", over="ignore"):
                cast = values.astype(want)
            if not np.array_equal(cast.astype(have), values):
                cast = None
        if cast is not None:
            casts[column] = cast
        elif have.kind == "f" and want.kind in "iu":
            not_integers.append(column)
    if not_integers:
        logger.warning(
            "[%s] %d column(s) the real data holds as integers stay floats, because they hold "
            "missing or fractional values: %s",
            name,
            len(not_integers),
            not_integers[:10],
        )
    if not casts:
        return frame
    frame = frame.copy()
    for column, values in casts.items():
        frame[column] = values
    return frame


def read_like(path: Path, reference: pd.DataFrame) -> pd.DataFrame:
    """Read a data CSV the pipeline wrote, with ``reference``'s text columns kept as text.

    Two things go wrong when such a CSV is read back with pandas' defaults.
    The chunked read infers each chunk's dtype on its own, so a column of codes
    and labels ("1", "2", "Unknown") can come back as ints in one chunk and
    strings in another. And a text column whose values all look like numbers
    ("0", "1", "2", e.g. from a Parquet source or a split that lacks the one
    label) comes back as ints while the real data holds strings. Either way
    synthcity then compares ints with strings (sorting categories, or ddpm
    looking up its class labels) and raises ``'<' not supported between
    'int' and 'str'``. Reading in one pass with the reference's non-numeric
    columns as ``str`` gives back exactly the values that were written.
    """
    text: dict[Hashable, Any] = {
        column: str
        for column in reference.columns
        if not pd.api.types.is_numeric_dtype(reference[column])
        and not pd.api.types.is_bool_dtype(reference[column])
    }
    return pd.read_csv(path, low_memory=False, dtype=text)


def imputed_row_labels(dataset: Dataset, n_rows: dict) -> dict | None:
    """Row labels of the cached imputed frames, which are saved without their index.

    The imputation stage writes each frame in the row order of the split it
    fills, so the labels are those of ``full_df``/``train_df``/``test_df``.
    With imputation disabled the frames hold the complete cases only, in the
    same order. Everything that looks rows up by label (``patient_ids``,
    ``indicator_only_values``, the tuning split) needs these labels; without
    them a reloaded frame is numbered ``0..n-1`` and the lookups return other
    rows. ``n_rows`` is ``{"full" | "train" | "test": rows in the CSV}``;
    ``None`` when the counts fit neither layout.
    """
    splits = {"full": dataset.full_df, "train": dataset.train_df, "test": dataset.test_df}
    labels = {name: frame.index for name, frame in splits.items()}
    if all(n_rows[name] == len(index) for name, index in labels.items()):
        return labels
    complete = dataset.full_df.dropna().index
    labels = {
        "full": complete,
        "train": complete.intersection(dataset.train_df.index),
        "test": complete.intersection(dataset.test_df.index),
    }
    if all(n_rows[name] == len(index) for name, index in labels.items()):
        return labels
    return None


def load_imputed_splits(dataset: Dataset) -> Dataset:
    """Attach imputed CSVs only when their source and split provenance still matches."""
    migrate_legacy_imputation_layout(dataset)
    paths = dataset.paths()
    imputed_paths = {
        "full": paths["full_imputed"],
        "train": paths["train_imputed"],
        "test": paths["test_imputed"],
    }
    if not all(path.exists() for path in imputed_paths.values()):
        return dataset

    provenance_path = paths["imputation_cache_key"]
    if not provenance_path.exists():
        logger.warning(
            "Ignoring imputed CSVs under %s because provenance file %s is missing; "
            "rerun imputation to create a validated cache",
            dataset.data_dir,
            provenance_path,
        )
        return dataset
    try:
        with provenance_path.open() as provenance_file:
            provenance = json.load(provenance_file)
    except json.JSONDecodeError as exc:
        logger.warning(
            "Ignoring imputed CSVs under %s because provenance file %s is invalid (%s); "
            "rerun imputation",
            dataset.data_dir,
            provenance_path,
            exc,
        )
        return dataset

    expected_provenance = {
        "source_fingerprint": dataset.source_fingerprint,
        "full_fingerprint": dataframe_fingerprint(dataset.full_df),
        "train_split_fingerprint": dataframe_fingerprint(dataset.train_df),
        "test_split_fingerprint": dataframe_fingerprint(dataset.test_df),
        "tuning_split_fingerprint": dataframe_fingerprint(dataset.tuning_df),
    }
    mismatches = {
        field: (provenance.get(field), expected)
        for field, expected in expected_provenance.items()
        if provenance.get(field) != expected
    }
    if mismatches:
        logger.warning(
            "Ignoring stale imputed CSVs under %s; source/split fingerprints differ: %s",
            dataset.data_dir,
            mismatches,
        )
        return dataset

    frames = {name: read_like(path, dataset.full_df) for name, path in imputed_paths.items()}
    expected_columns = dataset.full_df.columns.tolist()
    recorded_row_counts = provenance.get("imputed_row_counts")
    if isinstance(recorded_row_counts, dict) and all(
        isinstance(recorded_row_counts.get(name), int) for name in imputed_paths
    ):
        expected_rows = {name: recorded_row_counts[name] for name in imputed_paths}
    else:
        expected_rows = {
            "full": len(dataset.full_df),
            "train": len(dataset.train_df),
            "test": len(dataset.test_df),
        }
    invalid_frames = {
        name: {
            "rows": len(frame),
            "expected_rows": expected_rows[name],
            "columns_match": frame.columns.tolist() == expected_columns,
        }
        for name, frame in frames.items()
        if len(frame) != expected_rows[name] or frame.columns.tolist() != expected_columns
    }
    if invalid_frames:
        logger.warning(
            "Ignoring imputed CSVs under %s because cached frame shapes/columns are stale: %s",
            dataset.data_dir,
            invalid_frames,
        )
        return dataset

    search_imputed = None
    if provenance.get("search_phase"):
        if not paths["search_imputed"].exists():
            logger.warning(
                "Ignoring imputed CSVs under %s because %s is missing; rerun imputation",
                dataset.data_dir,
                paths["search_imputed"].name,
            )
            return dataset
        search_imputed = read_like(paths["search_imputed"], dataset.full_df)
        if len(search_imputed) != len(dataset.train_df) or (
            search_imputed.columns.tolist() != expected_columns
        ):
            logger.warning(
                "Ignoring stale %s under %s", paths["search_imputed"].name, dataset.data_dir
            )
            return dataset
        search_imputed.index = dataset.train_df.index

    labels = imputed_row_labels(dataset, {name: len(frame) for name, frame in frames.items()})
    if labels is None:
        logger.warning(
            "Ignoring imputed CSVs under %s because their rows cannot be matched to the "
            "current split; rerun imputation",
            dataset.data_dir,
        )
        return dataset
    for name, frame in frames.items():
        frame.index = labels[name]

    dataset.full_imputed_df = frames["full"]
    dataset.train_imputed_df = frames["train"]
    dataset.test_imputed_df = frames["test"]
    dataset.search_imputed_df = search_imputed
    dataset.attach_decoded_imputed_splits()
    return dataset
