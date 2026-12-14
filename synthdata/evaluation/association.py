"""Holdout-referenced correlation difference (``corr_mat_diff_holdout``).

The Frobenius norm of the difference between the mixed association matrices
of the holdout and of a synthetic dataset: Pearson's r for numeric pairs, the
correlation ratio (eta) for categorical-numeric pairs and Cramér's V for
categorical pairs. It is SynthEval's ``corr_mat_diff`` with the holdout as
the real side instead of the training split.

Why the holdout. Against the training split a copy of train scores exactly
0, while an independent sample of the same population, which is all a
perfect generator can produce, scores the sampling noise of two matrices. The
anchored score of a perfect generator is then below 1 and a generator that
repeats the training rows' noise scores above it. Against the holdout the
copy is itself an independent sample, so it is a fair top anchor, and the
metric joins the ranking's holdout resampling (:mod:`.primary`).

Why custom code. SynthEval computes one pandas crosstab and one chi-squared
test per column pair, about a minute per matrix on a few hundred columns;
the ranking bootstrap needs one matrix per draw. :func:`mixed_association`
takes every pair's contingency table from one Gram matrix of the one-hot
levels and accepts row weights, and returns SynthEval's numbers (unit-tested
against ``syntheval.metrics.utility.metric_mixed_correlation``, including
scipy's Yates correction of 2x2 tables). Details and measurements:
docs/verification.md, row ``corr_mat_diff_holdout``.
"""

import contextlib
import dataclasses

import numpy as np
import pandas as pd

from synthdata.evaluation.catalog import HOLDOUT_CORRELATION_METRIC
from synthdata.utils import get_logger

logger = get_logger(__name__)


class EncodedFrame:
    """One dataset's rows, encoded once so every resample is a weighted product.

    Categorical columns become one block of 0/1 level indicators each (stored
    as float32: counts of rows are whole numbers far below its exact range),
    numeric columns a float64 matrix. Levels are the values present in this
    frame, as SynthEval's per-dataset crosstab sees them.
    """

    def __init__(self, frame: pd.DataFrame, cat_cols: list, num_cols: list):
        self.cat_cols, self.num_cols = list(cat_cols), list(num_cols)
        self.n_rows = len(frame)
        codes, sizes = [], []
        for column in self.cat_cols:
            code, uniques = pd.factorize(frame[column])
            codes.append(code)
            sizes.append(len(uniques))
        self.sizes = np.asarray(sizes, dtype=int)
        self.starts = (np.cumsum(self.sizes) - self.sizes).astype(int)
        self.levels = np.zeros((self.n_rows, int(self.sizes.sum())), dtype=np.float32)
        rows = np.arange(self.n_rows)
        for start, code in zip(self.starts, codes, strict=True):
            self.levels[rows, start + code] = 1.0
        self.numeric = frame[self.num_cols].to_numpy(dtype=np.float64)

    @property
    def n_columns(self) -> int:
        return len(self.cat_cols) + len(self.num_cols)


def has_missing(frame: pd.DataFrame, columns: list, num_cols: list | None = None) -> bool:
    """True when any of ``columns`` holds a missing value, or any of
    ``num_cols`` (default: all of them) an infinite one."""
    frame = frame[columns]
    if frame.isna().to_numpy().any():
        return True
    for column in columns if num_cols is None else num_cols:
        values = frame[column]
        if pd.api.types.is_float_dtype(values.dtype) or values.dtype == object:
            # Text does not convert: that is the caller's error to report.
            with contextlib.suppress(TypeError, ValueError):
                if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
                    return True
    return False


def _block_sum(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sum a (levels x levels) array over each pair of column blocks."""
    return np.add.reduceat(np.add.reduceat(values, starts, axis=0), starts, axis=1)


def mixed_association(encoded: EncodedFrame, weights: np.ndarray | None = None) -> np.ndarray:
    """SynthEval's mixed correlation matrix of ``encoded`` (categorical columns
    first, then numeric; diagonal 1), optionally on a resample.

    ``weights``: how many times each row is drawn (whole numbers, 0 leaves a
    row out); None counts every row once. The result equals SynthEval's
    ``mixed_correlation`` on the frame with its rows repeated that many times.
    An entry that is undefined because a column is constant is 0, as in the
    fork's ``_corr_difference``.
    """
    n_cat, n_num = len(encoded.cat_cols), len(encoded.num_cols)
    levels, numeric = encoded.levels, encoded.numeric
    if weights is None:
        weighted_levels = levels
        total = float(encoded.n_rows)
        row_weights = None
    else:
        row_weights = np.asarray(weights, dtype=np.float64)
        weighted_levels = levels * row_weights.astype(levels.dtype)[:, None]
        total = float(row_weights.sum())
    out = np.zeros((n_cat + n_num, n_cat + n_num))
    inverse_count = None

    if n_cat and total > 0:
        # Weighted count of every pair of levels: all contingency tables at once.
        # Memory is the square of the number of levels (12 bytes each here),
        # so the steps below reuse one array.
        gram = (weighted_levels.T @ levels).astype(np.float64)
        count = np.diag(gram).copy()
        present = count > 0
        inverse_count = np.where(present, 1.0 / np.where(present, count, 1.0), 0.0)
        n_present = np.add.reduceat(present.astype(int), encoded.starts)
        smaller = np.minimum(n_present[:, None], n_present[None, :]) - 1
        binary = n_present == 2
        yates = None
        if binary.any():
            # scipy.stats.chi2_contingency applies Yates' correction to 2x2
            # tables: every cell moves 0.5 towards its expected count (never
            # past it). All four |O - E| are equal there.
            first = encoded.starts + np.array(
                [
                    int(np.argmax(present[start : start + size]))
                    for start, size in zip(encoded.starts, encoded.sizes, strict=True)
                ]
            )
            observed = gram[np.ix_(first, first)]
            expected = count[first][:, None] * count[first][None, :] / total
            excess = np.maximum(np.abs(observed - expected) - 0.5, 0.0)
            sum_inverse = np.add.reduceat(inverse_count, encoded.starts)
            yates = excess**2 * total * sum_inverse[:, None] * sum_inverse[None, :]
        # chi2 = N * (sum over cells of O^2 / (row total * column total) - 1)
        np.multiply(gram, gram, out=gram)
        gram *= inverse_count[:, None]
        gram *= inverse_count[None, :]
        chi2 = total * (_block_sum(gram, encoded.starts) - 1.0)
        del gram
        if yates is not None:
            chi2 = np.where(binary[:, None] & binary[None, :], yates, chi2)
        chi2 = np.where(smaller > 0, np.maximum(chi2, 0.0), 0.0)
        out[:n_cat, :n_cat] = np.sqrt(chi2 / (total * smaller + 1e-16))

    if n_num and total > 0:
        if row_weights is None:
            drawn = numeric
            centred = numeric - numeric.mean(axis=0)
            cross = centred.T @ centred
        else:
            drawn = numeric[row_weights > 0]
            centred = numeric - (row_weights @ numeric) / total
            cross = (centred * row_weights[:, None]).T @ centred
        squares = np.diag(cross).copy()
        # A column with one value among the drawn rows has no association;
        # test the values themselves, its sum of squares can be float residue.
        constant = (np.ptp(drawn, axis=0) == 0) | (squares <= 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pearson = cross / np.sqrt(squares[:, None] * squares[None, :])
        pearson[constant, :] = 0.0
        pearson[:, constant] = 0.0
        out[n_cat:, n_cat:] = np.clip(pearson, -1.0, 1.0)
        if n_cat and inverse_count is not None:
            # eta^2 = between-level sum of squares / total sum of squares
            sums = weighted_levels.T.astype(np.float64) @ centred
            between = np.add.reduceat(sums * sums * inverse_count[:, None], encoded.starts, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                eta = np.sqrt(np.clip(between / squares[None, :], 0.0, 1.0))
            eta[:, constant] = 0.0
            # One level among the drawn rows: no association (the between
            # sum of squares is then float residue, not an exact 0).
            eta[n_present < 2, :] = 0.0
            out[:n_cat, n_cat:] = eta
            out[n_cat:, :n_cat] = eta.T
    np.fill_diagonal(out, 1.0)
    return out


def upper_triangle(matrix: np.ndarray) -> np.ndarray:
    """The entries above the diagonal, as one vector."""
    return matrix[np.triu_indices(len(matrix), k=1)]


def difference_norm(upper_a: np.ndarray, upper_b: np.ndarray) -> float:
    """Frobenius norm of the difference of two symmetric matrices with equal
    diagonals, from their upper triangles (each pair counts twice, as in
    SynthEval's norm of the full matrix)."""
    diff = np.asarray(upper_a, dtype=np.float64) - np.asarray(upper_b, dtype=np.float64)
    return float(np.sqrt(2.0 * np.dot(diff, diff)))


@dataclasses.dataclass
class AssociationRows:
    """What the ranking bootstrap needs to redraw the metric on a resample.

    ``holdout``: the encoded holdout rows, in test-split order. ``synthetic``:
    ``{name: upper triangle of the dataset's association matrix}`` (float32:
    one matrix per replicate is kept in memory). ``reference``: upper triangle
    of the training data's matrix, the estimate of the population matrix that
    does not depend on the holdout (see :func:`second_order_draws`).
    """

    holdout: EncodedFrame
    synthetic: dict
    reference: np.ndarray
    #: Names of every dataset that has a score (with or without a matrix).
    scored: frozenset = frozenset()
    #: Terms of an earlier call with the same resamples (see primary.bootstrap_draws).
    cache: dict = dataclasses.field(default_factory=dict)
    _point: np.ndarray | None = dataclasses.field(default=None, repr=False)

    @property
    def point(self) -> np.ndarray:
        """Upper triangle of the full holdout's matrix."""
        if self._point is None:
            self._point = upper_triangle(mixed_association(self.holdout))
        return self._point

    def frozen(self, names: list) -> list:
        """The datasets in ``names`` that are scored but have no matrix (they
        had missing or infinite values). In a bootstrap over ``names`` such a
        dataset would keep its table value in every draw while the others
        move with the holdout, which leaves the shared holdout noise in its
        anchored score, and in every model's when it is a baseline; the
        ranking then does not resample this metric on the holdout at all.
        """
        return [n for n in names if n in self.scored and n not in self.synthetic]

    def draw(self, weights: np.ndarray, names: list) -> np.ndarray:
        """The metric itself of every dataset in ``names`` on one holdout
        resample (NaN for a dataset without a matrix). Not what the ranking
        uses: see :meth:`terms`."""
        holdout = upper_triangle(mixed_association(self.holdout, weights))
        return np.array(
            [
                difference_norm(holdout, self.synthetic[name]) if name in self.synthetic else np.nan
                for name in names
            ]
        )

    def terms(self, weights: np.ndarray) -> np.ndarray:
        """The two noise terms of the squared metric on one holdout resample:
        ``[quadratic, linear of each dataset in self.synthetic order]``.

        With ``d`` the resampled holdout matrix minus the full holdout's:
        quadratic = ``|d|^2``, linear = ``2 <d, reference - dataset>`` (full
        matrices, so each pair counts twice).
        """
        change = upper_triangle(mixed_association(self.holdout, weights)) - self.point
        towards = float(np.dot(change, self.reference))
        linear = [4.0 * (towards - float(np.dot(change, s))) for s in self.synthetic.values()]
        return np.array([2.0 * float(np.dot(change, change)), *linear])


def second_order_draws(quadratic: np.ndarray, linear: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Bootstrap draws of the metric from its two noise terms.

    ``quadratic``: (draws,), ``linear``: (draws x datasets), both from
    :meth:`AssociationRows.terms`; ``point``: the metric on the full holdout
    per dataset. With H the holdout matrix, R the population's and S a
    dataset's, the squared metric is ``|R-S|^2 + 2<H-R, R-S> + |H-R|^2``: a
    fixed part, a part linear in the holdout's sampling noise and the noise
    floor. The metric recomputed on a resample H* is
    ``|H-S|^2 + 2<H*-H, H-S> + |H*-H|^2``, whose linear part is taken around
    H instead of R and so carries ``2<H*-H, H-R>``, the holdout's own noise
    times its resampling noise, which the real sampling distribution does not
    have (the standard bootstrap is not consistent for a squared distance
    near zero: Babu 1984; Chen & Fang 2019). So the draw is built from the
    terms: the squared point value, plus the quadratic term and the linear
    term around the training matrix (R's estimate that is independent of the
    holdout), each centred over the draws; then the root (0 where negative).
    """
    quadratic = np.asarray(quadratic, dtype=np.float64)[:, None]
    linear = np.asarray(linear, dtype=np.float64)
    squared = (
        np.asarray(point, dtype=np.float64) ** 2
        + quadratic
        - quadratic.mean(axis=0, keepdims=True)
        + linear
        - linear.mean(axis=0, keepdims=True)
    )
    return np.sqrt(np.clip(squared, 0.0, None))


def _matrix(frame: pd.DataFrame, cat_cols: list, num_cols: list) -> np.ndarray:
    """Upper triangle of a frame's matrix, by the one-pass code when it is complete."""
    if has_missing(frame, cat_cols + num_cols, num_cols):
        return upper_triangle(pairwise_complete_association(frame, cat_cols, num_cols))
    return upper_triangle(mixed_association(EncodedFrame(frame, cat_cols, num_cols)))


def pairwise_complete_association(
    frame: pd.DataFrame, cat_cols: list, num_cols: list
) -> np.ndarray:
    """The matrix of :func:`mixed_association` for a frame with missing values:
    every pair of columns on the rows where both have a value.

    SynthEval's own matrix does this for Pearson (pandas) and Cramér's V
    (crosstab) but returns no value for the correlation ratio of a numeric
    column holding any missing value, which would set that column's
    associations with every categorical column to 0 on one side of the
    difference only. Here all three use the pair's complete rows. Infinite
    numeric values count as missing. Columns without missing values share one
    matrix; each column with missing values costs one more, and each pair of
    such columns one small one, so this is slow when most columns have gaps.
    """
    order = list(cat_cols) + list(num_cols)
    cats = set(cat_cols)
    frame = frame[order].copy()
    for column in num_cols:
        values = pd.to_numeric(frame[column]).to_numpy(dtype=np.float64, na_value=np.nan)
        frame[column] = pd.Series(values, index=frame.index).where(np.isfinite(values))
    present = frame.notna().to_numpy()
    gaps = [c for c, full in zip(order, present.all(axis=0), strict=True) if not full]
    full_cols = [c for c in order if c not in set(gaps)]
    position = {c: i for i, c in enumerate(order)}
    matrix = np.eye(len(order))

    def fill(columns: list, keep: np.ndarray) -> None:
        cat = [c for c in columns if c in cats]
        num = [c for c in columns if c not in cats]
        index = [position[c] for c in cat + num]
        if keep.sum() == 0:
            return
        values = mixed_association(EncodedFrame(frame.loc[keep, cat + num], cat, num))
        matrix[np.ix_(index, index)] = values

    if full_cols:
        fill(full_cols, np.ones(len(frame), dtype=bool))
    for a, column in enumerate(gaps):
        keep = present[:, position[column]]
        if full_cols:
            # Overwrites the full columns' own block with the same pairs on
            # fewer rows, so that block is restored afterwards.
            index = [position[c] for c in full_cols]
            block = matrix[np.ix_(index, index)].copy()
            fill(full_cols + [column], keep)
            matrix[np.ix_(index, index)] = block
        for other in gaps[a + 1 :]:
            fill([column, other], keep & present[:, position[other]])
    np.fill_diagonal(matrix, 1.0)
    return matrix


def run_holdout_correlation_evaluation(
    synthetic_datasets: dict,
    holdout: pd.DataFrame | None,
    cat_cols: list,
    train: pd.DataFrame | None = None,
) -> dict:
    """``corr_mat_diff_holdout`` of every synthetic dataset.

    Columns are typed as for SynthEval: ``cat_cols`` categorical, every other
    column of the holdout numeric. Returns ``{"scores": {name: value},
    "rows": AssociationRows or None}``; ``{}`` without a holdout, or when a
    numeric column of the holdout cannot be read as numbers (logged). With
    missing or infinite values in the holdout the matrices come from
    :func:`pairwise_complete_association` and ``rows`` is None, so the
    metric has no holdout resampling; a synthetic dataset with missing
    values is scored the same way, and then too ``rows`` is None. ``train``
    (the training data) is the population reference of the resampling
    (:func:`second_order_draws`); without it ``rows`` is None.
    """
    if holdout is None or holdout.empty:
        logger.warning("[custom] the holdout correlation difference needs a test split; skipping")
        return {}
    columns = list(holdout.columns)
    cat_cols = [c for c in columns if c in set(cat_cols)]
    num_cols = [c for c in columns if c not in set(cat_cols)]
    try:
        if has_missing(holdout, columns, num_cols):
            logger.warning(
                "[custom] the holdout has missing or infinite values: %s uses each column "
                "pair's complete rows and has no holdout resampling in the ranking",
                HOLDOUT_CORRELATION_METRIC,
            )
            reference = pairwise_complete_association(holdout, cat_cols, num_cols)
            encoded_holdout = None
        else:
            encoded_holdout = EncodedFrame(holdout, cat_cols, num_cols)
            reference = mixed_association(encoded_holdout)
    except (TypeError, ValueError) as exc:
        # A column that cannot be read as numbers: the other metrics stand.
        logger.warning(
            "[custom] %s is not computed: the holdout's matrix failed (%s). A column that "
            "holds text must be listed as categorical.",
            HOLDOUT_CORRELATION_METRIC,
            exc,
        )
        return {}
    reference = upper_triangle(reference)
    scores, matrices = {}, {}
    for name, frame in synthetic_datasets.items():
        try:
            frame = frame[columns]
            if has_missing(frame, columns, num_cols):
                logger.warning(
                    "[custom] %s has missing or infinite values: its %s uses each column "
                    "pair's complete rows",
                    name,
                    HOLDOUT_CORRELATION_METRIC,
                )
                matrix = upper_triangle(pairwise_complete_association(frame, cat_cols, num_cols))
            else:
                matrix = upper_triangle(mixed_association(EncodedFrame(frame, cat_cols, num_cols)))
                if encoded_holdout is not None:
                    matrices[name] = matrix.astype(np.float32)
            scores[name] = difference_norm(reference, matrix)
        except Exception as exc:  # noqa: BLE001 -- one dataset must not stop the others
            logger.warning("[custom] %s: holdout correlation difference failed: %s", name, exc)
    return {
        "scores": scores,
        "rows": _resampling_rows(encoded_holdout, matrices, train, scores),
    }


def _resampling_rows(
    encoded_holdout: EncodedFrame | None,
    matrices: dict,
    train: pd.DataFrame | None,
    scores: dict,
) -> AssociationRows | None:
    """The bootstrap's inputs, or None (with the reason logged) when the
    metric cannot be resampled on the holdout for this run."""
    if encoded_holdout is None:
        return None  # the caller logged why (missing values in the holdout)
    reason = None
    if not matrices:
        reason = "no dataset has a matrix without missing or infinite values"
    elif train is None or train.empty:
        reason = "no training data to take the population reference from"
    else:
        try:
            cat_cols, num_cols = encoded_holdout.cat_cols, encoded_holdout.num_cols
            reference = _matrix(train[cat_cols + num_cols], cat_cols, num_cols)
            # _matrix orders categorical columns first, as every other matrix here.
            return AssociationRows(
                holdout=encoded_holdout,
                synthetic=matrices,
                reference=reference.astype(np.float32),
                scored=frozenset(scores),
            )
        except Exception as exc:  # noqa: BLE001 -- the scores stand without the noise model
            reason = f"the training data's matrix failed: {exc}"
    logger.warning(
        "[custom] %s has no holdout resampling in the ranking: %s",
        HOLDOUT_CORRELATION_METRIC,
        reason,
    )
    return None
