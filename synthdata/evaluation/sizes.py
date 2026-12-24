"""Score every synthetic dataset on the same number of rows.

Many metrics move with the number of synthetic rows alone (see the row
"Synthetic sample size" in docs/verification.md): a classifier trained on
more synthetic rows scores higher, a nearest-neighbour or record-matching
privacy score rises with every extra row, and a test on more rows finds
more significant differences. The generators of a run all draw the
reference number of rows (``generation.n_samples``, the train size by
default) and the baselines are built at that size, so a dataset made
elsewhere with another number of rows (several models' sets merged into
one, say) would be compared on its size as much as on its quality.

:func:`equalize` therefore draws the reference number of rows from a larger
dataset before any metric sees it, and reports a smaller one, which cannot
be brought to size, so the report and ``checks.csv`` can say so.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from synthdata.evaluation.baselines import is_baseline
from synthdata.utils import get_logger, split_replicate_name

logger = get_logger(__name__)

#: Table of every scored dataset's origin and row counts, in the evaluation folder.
SIZES_FILENAME = "dataset_sizes.csv"
COLUMNS = ["model", "source", "rows_supplied", "rows_scored", "reference_rows", "note"]

#: Where a dataset came from (``source`` column).
GENERATED = "generated"  # written by this experiment's generate stage (in its record)
EXTERNAL = "external"  # a file named in ``evaluation.external_datasets``
UNRECORDED = "unrecorded"  # a CSV in a generation folder that has no record
BASELINE = "baseline"

NOTE_SUBSAMPLED = "subsampled to the reference size"
NOTE_KEPT_LARGER = "larger than the reference, scored as supplied and left out of the ranking"
NOTE_BASELINE_SMALLER = "baseline with fewer rows than the reference"
NOTE_SMALLER = "smaller than the reference, scored as supplied and left out of the ranking"
NOTE_SMALLER_RANKED = "smaller than the reference, scored as supplied"


def subsample(frame: pd.DataFrame, n_rows: int, seed: int, stratify_column: str | None):
    """``n_rows`` rows of ``frame`` drawn without replacement, in their original order.

    With ``stratify_column`` every class keeps its share of the rows
    (scikit-learn's stratified split), so a dataset whose class shares were
    matched to the training data stays matched. When a class is too small
    for that (fewer than two rows, or more classes than rows to draw), the
    draw is a simple random sample. Returns ``(rows, stratified)``.
    """
    if stratify_column is not None and stratify_column in frame.columns:
        try:
            kept, _ = train_test_split(
                frame,
                train_size=n_rows,
                random_state=seed,
                stratify=frame[stratify_column].astype(str),
            )
            return kept.sort_index(), True
        except ValueError:
            pass
    return frame.sample(n=n_rows, replace=False, random_state=seed).sort_index(), False


def size_matched_real_rows(
    real_df: pd.DataFrame, n_rows: int | None, seed: int, stratify_column: str | None
) -> pd.DataFrame:
    """The real rows a reference model is fitted on, when the synthetic
    datasets it is compared with have ``n_rows`` rows.

    A model fitted on more rows scores higher whatever the rows' quality, so
    a real-trained reference must not see more rows than the synthetic-trained
    models next to it. With ``n_rows`` below the number of real rows this is
    a stratified subsample of that size (:func:`subsample`); otherwise (also
    for None) all of them: real rows cannot be made more than there are.
    """
    if n_rows is None or n_rows >= len(real_df):
        return real_df
    return subsample(real_df, n_rows, seed, stratify_column)[0]


def equalize(
    datasets: dict[str, pd.DataFrame],
    reference_rows: int,
    seed: int,
    *,
    sources: dict[str, str] | None = None,
    stratify_column: str | None = None,
    enabled: bool = True,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Bring datasets with more than ``reference_rows`` rows down to that size.

    Returns the datasets to score and a table (:data:`COLUMNS`) with one row
    per dataset. A larger dataset is replaced by a seeded subsample
    (:func:`subsample`; the seed is ``seed`` plus the dataset's replicate
    index, so replicates draw independently and a rerun draws the same
    rows); with ``enabled`` false it is kept and noted. A smaller dataset is
    always kept and noted: rows cannot be added without a generator.
    Baselines are listed but never changed.
    """
    sources = sources or {}
    scored = {}
    rows = []
    for name, frame in datasets.items():
        baseline = is_baseline(name)
        source = BASELINE if baseline else sources.get(name, GENERATED)
        supplied = len(frame)
        note = ""
        if supplied > reference_rows and not baseline:
            if enabled:
                replicate = split_replicate_name(name)[1]
                frame, stratified = subsample(
                    frame, reference_rows, seed + replicate, stratify_column
                )
                # Numbered from 0 like a dataset read from its own file.
                frame = frame.reset_index(drop=True)
                note = NOTE_SUBSAMPLED + (
                    " (random rows within each target class)" if stratified else " (random rows)"
                )
                logger.warning(
                    "[sizes] %s has %d rows, the reference is %d: scoring a random %d-row "
                    "subsample so its size does not move the metrics. The scores describe "
                    "that subsample, not the full file (evaluation.equalize_size)",
                    name,
                    supplied,
                    reference_rows,
                    reference_rows,
                )
            else:
                note = NOTE_KEPT_LARGER
                logger.warning(
                    "[sizes] %s has %d rows, the reference is %d, and evaluation.equalize_size "
                    "is off: metrics that move with the number of rows are not comparable "
                    "with the other datasets', so it is scored but left out of the ranking "
                    "(see unranked_datasets.csv)",
                    name,
                    supplied,
                    reference_rows,
                )
        elif supplied < reference_rows and baseline:
            # A baseline stays in the ranking (it is an anchor); the check says it is short.
            note = NOTE_BASELINE_SMALLER
            logger.warning(
                "[sizes] %s has %d rows, fewer than the reference %d: metrics that move with "
                "the number of rows are anchored on a smaller dataset",
                name,
                supplied,
                reference_rows,
            )
        elif supplied < reference_rows and source != EXTERNAL:
            # Written by the generate stage (or found in its folder): the
            # generator returned fewer rows, usually a class quota it could
            # not fill without repeating rows. It stays ranked and is flagged.
            note = NOTE_SMALLER_RANKED
            logger.warning(
                "[sizes] %s has %d rows, fewer than the reference %d (a generator that "
                "could not fill a class quota leaves it short): metrics that move with the "
                "number of rows are scored on fewer rows than the other datasets'",
                name,
                supplied,
                reference_rows,
            )
        elif supplied < reference_rows:
            note = NOTE_SMALLER
            logger.warning(
                "[sizes] %s has %d rows, fewer than the reference %d: metrics that move with "
                "the number of rows are not comparable with the other datasets', so it is "
                "scored but left out of the ranking (see unranked_datasets.csv)",
                name,
                supplied,
                reference_rows,
            )
        scored[name] = frame
        rows.append([name, source, supplied, len(frame), reference_rows, note])
    return scored, pd.DataFrame(rows, columns=COLUMNS)


def unranked_models(sizes: pd.DataFrame | None) -> list[str]:
    """Models left out of the ranking because of the number of rows they were scored on.

    Two cases: a dataset made outside the pipeline (``EXTERNAL``) with fewer
    rows than the reference, which cannot be brought to size, and any
    dataset with more rows when ``evaluation.equalize_size`` is off. Many
    metrics move with the number of rows alone (docs/verification.md,
    "Synthetic sample size"), so its scores are not comparable with the
    others'. The whole model is left out when one replicate qualifies: a
    mean over replicates of unlike sizes would not be comparable either.

    A set the generate stage wrote that is short stays ranked and is only
    flagged: the generator itself returned fewer rows (a class quota it
    could not fill without repeating rows, ``generation.class_quota``),
    which is a property of that model on this data, as it was before this
    rule existed. Baselines are never left out (they are the anchors).
    """
    if sizes is None or sizes.empty:
        return []
    larger = sizes["rows_scored"] > sizes["reference_rows"]
    short_external = (sizes["rows_scored"] < sizes["reference_rows"]) & (
        sizes["source"] == EXTERNAL
    )
    off = sizes[(larger | short_external) & (sizes["source"] != BASELINE)]
    return list(dict.fromkeys(split_replicate_name(str(m))[0] for m in off["model"]))


def mismatched(sizes: pd.DataFrame | None) -> pd.DataFrame:
    """Rows of ``sizes`` whose supplied row count is not the reference."""
    if sizes is None or sizes.empty:
        return pd.DataFrame(columns=COLUMNS)
    return sizes[sizes["rows_supplied"] != sizes["reference_rows"]]
