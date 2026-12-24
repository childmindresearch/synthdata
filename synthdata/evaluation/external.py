"""Synthetic datasets made outside the experiment's generate stage.

``evaluation.external_datasets`` names CSV files to score next to the
experiment's own sets: several models' sets merged into one, or the output
of another tool. The generation record (``synthdata.generation.record``)
cannot vouch for such a file, so it is read on the user's word that it was
made from this experiment's train split, and it carries that origin
(``sizes.EXTERNAL``) into the report, its model card, ``dataset_sizes.csv``
and ``manifest.json``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from synthdata.data import file_fingerprint, read_like
from synthdata.evaluation import sizes
from synthdata.utils import get_logger, replicate_name, split_replicate_name

logger = get_logger(__name__)


class ExternalDatasetError(ValueError):
    """An ``evaluation.external_datasets`` entry that cannot be scored."""


def recorded_sources(names, record: dict | None) -> dict[str, str]:
    """Origin of the sets read from the generation folder.

    With a generation record every set read from the folder is one the
    record lists (``record.current_csvs``). Without one, or with a record
    marked ``unverified`` (outputs of an older version adopted as they
    were), nothing says which run or tool wrote a CSV, hand-placed files
    included.
    """
    verified = record is not None and not record.get("unverified")
    source = sizes.GENERATED if verified else sizes.UNRECORDED
    return {name: source for name in names}


def _refuse_labels(name, path, frame, reference, columns: list, orders: dict) -> None:
    """Raise when ``frame`` holds labels where evaluation reads ordinal codes.

    Text in a column of numbers is clear. Number labels are when they are all
    labels of the column but not all codes of it (1 to 3 for ``[1, 2, 3]``);
    values that could be either get a warning when code 0 never occurs.
    """
    labelled, unclear = [], []
    for column in columns:
        values, order = frame[column], orders.get(column)
        if not pd.api.types.is_numeric_dtype(reference[column]):
            continue
        if (
            not pd.api.types.is_numeric_dtype(values)
            or order is not None
            and pd.api.types.is_bool_dtype(values)
        ):
            labelled.append(column)
        elif order is not None and values.isin([v for v in order if not isinstance(v, str)]).all():
            if not values.isin(range(len(order))).all():
                labelled.append(column)
            elif not (values == 0).any():
                unclear.append(column)
    if labelled:
        raise ExternalDatasetError(
            f"evaluation.external_datasets.{name}: {path} holds text or labels in "
            f"{len(labelled)} column(s) that the training data holds as numbers "
            f"(first: {labelled[:5]}). Evaluation reads a column with an ordinal_order as "
            "position codes, counted from 0, like the CSVs in `generation/`; the `released/` "
            "copies hold its labels."
        )
    if unclear:
        logger.warning(
            "[external] %s: the values of %d ordinal column(s) in %s could be codes or labels, "
            "and are read as codes, counted from 0 (first: %s). A `released/` copy holds labels "
            "and would be scored wrongly",
            name,
            len(unclear),
            path,
            unclear[:5],
        )


def load_external_datasets(
    external: dict,
    reference: pd.DataFrame,
    required_columns: list,
    taken: set[str],
    ordinal_orders: dict | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Read every ``evaluation.external_datasets`` file.

    ``reference`` gives the text columns their dtype (``data.read_like``),
    ``required_columns`` are the columns every metric needs (those of the
    imputed training data) and ``taken`` the model names already in use.
    ``ordinal_orders`` (``Dataset.encoded_ordinal_orders``) tells a file with
    labels, such as a ``released/`` copy, from one with the codes evaluation
    reads.
    Returns ``({replicate name: frame}, {replicate name: {"path", "sha256",
    "rows"}})``. Raises :class:`ExternalDatasetError` for a name already in
    use, a missing or empty file, or a file without a required column: a
    dataset the user asked for by name must not drop out of the results
    without a word.
    """
    datasets: dict[str, pd.DataFrame] = {}
    info: dict[str, dict] = {}
    taken_bases = {split_replicate_name(name)[0] for name in taken}
    for name, paths in (external or {}).items():
        if name in taken_bases:
            raise ExternalDatasetError(
                f"evaluation.external_datasets: {name!r} is already the name of a dataset of "
                "this experiment; choose another name"
            )
        files = paths if isinstance(paths, list) else [paths]
        for replicate, raw in enumerate(files):
            path = Path(raw).expanduser()
            if not path.is_file():
                raise ExternalDatasetError(
                    f"evaluation.external_datasets.{name}: no file at {path}"
                )
            try:
                frame = read_like(path, reference)
            except pd.errors.EmptyDataError:
                frame = pd.DataFrame()
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                raise ExternalDatasetError(
                    f"evaluation.external_datasets.{name}: {path} cannot be read as a CSV "
                    f"with the training data's column types ({type(exc).__name__}: {exc})"
                ) from exc
            if frame.empty:
                raise ExternalDatasetError(
                    f"evaluation.external_datasets.{name}: {path} has no rows"
                )
            missing = [c for c in required_columns if c not in frame.columns]
            if missing:
                raise ExternalDatasetError(
                    f"evaluation.external_datasets.{name}: {path} lacks {len(missing)} of the "
                    f"{len(required_columns)} columns of the training data "
                    f"(first: {missing[:5]})"
                )
            key = replicate_name(name, replicate)
            extra = [c for c in frame.columns if c not in required_columns]
            if extra:
                # A saved row index ("Unnamed: 0") or a helper column: no
                # metric may see a column the real data does not have.
                logger.warning(
                    "[external] %s: ignoring %d column(s) the training data does not have: %s",
                    key,
                    len(extra),
                    extra[:10],
                )
                frame = frame[required_columns]
            gaps = frame[required_columns].isna().sum()
            if gaps.any():
                raise ExternalDatasetError(
                    f"evaluation.external_datasets.{name}: {path} has missing values in "
                    f"{int((gaps > 0).sum())} column(s) (first: {list(gaps[gaps > 0].index[:5])}). "
                    "Evaluation scores complete rows, like the generate stage's own CSVs: "
                    "supply the dataset before missing values are put back (not the "
                    "`released/` copies)."
                )
            _refuse_labels(name, path, frame, reference, required_columns, ordinal_orders or {})
            datasets[key] = frame
            info[key] = {
                "path": str(path.resolve()),
                "sha256": file_fingerprint(path),
                "rows": len(frame),
            }
            logger.info(
                "[external] %s: %d rows from %s (made outside this experiment; not checked "
                "against its split)",
                key,
                len(frame),
                path,
            )
    return datasets, info
