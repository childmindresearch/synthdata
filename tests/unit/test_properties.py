"""Property-based tests of the pipeline invariants (AGENTS.md, "Pipeline invariants").

The example-based tests check each invariant on one fixture. These let
Hypothesis generate many small tables and look for one that breaks the claim:

* patient split: no patient in two splits, every row in exactly one, the
  same seed gives the same split, split sizes near the requested shares;
* train-only imputation: replacing the holdout rows never changes an imputed
  training value;
* cached imputed frames: every frame read back from the imputation cache
  has the rows and row labels it was saved with;
* column order: a frame with permuted columns comes back identical to the
  frame in the reference order, so every evaluator is handed the same input;
* column dtypes: casting synthetic columns to the real dtype never changes a
  value, and category codes get one label whether stored as integers or floats;
* one custom metric (the holdout-referenced distance scores) against a naive
  pure-Python reference, on continuous data and on data full of exact ties,
  and its neighbour search against scikit-learn's direct pairwise distances.

Every test is derandomized (Hypothesis derives its examples from the test's
source, not from a random seed), has no example database and no deadline, and
runs a bounded number of examples, so the unit tier gives the same result on
every run. Only generated data is used.

A passing property is evidence, not proof: it holds for the generated
examples (small tables, the shapes each strategy describes), and each test's
docstring says what it assumes and what it leaves out.
"""

import math
import tempfile
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import DistanceMetric

from synthdata.config import Config, DataConfig, split_fold_count
from synthdata.data import (
    Dataset,
    in_reference_dtypes,
    in_reference_order,
    load_imputed_splits,
    split_by_patient,
    stratification_key,
)
from synthdata.evaluation import privacy_attacks
from synthdata.evaluation.privacy_attacks import _nearest, holdout_distance_scores
from synthdata.imputation.pipeline import _impute_splits, run_imputation
from synthdata.utils import _category_label, category_labels

pytestmark = pytest.mark.unit


def _property(max_examples: int):
    """Deterministic Hypothesis settings: same examples on every run and machine."""
    return settings(max_examples=max_examples, derandomize=True, database=None, deadline=None)


# ---------------------------------------------------------------------------
# Patient split
# ---------------------------------------------------------------------------

#: Split shares (train, tuning, holdout) the config accepts: each a whole
#: number of 1/k folds. They include the default and a split without tuning rows.
FRACTIONS = [
    (0.6, 0.2, 0.2),
    (0.5, 0.2, 0.3),
    (0.8, 0.0, 0.2),
    (0.7, 0.1, 0.2),
    (0.5, 0.25, 0.25),
]


@st.composite
def _visit_tables(draw):
    """Encounter rows of 1-5 visits per patient in shuffled order, with a row label."""
    fractions = draw(st.sampled_from(FRACTIONS))
    n_folds = split_fold_count(fractions)
    visits = draw(st.lists(st.integers(1, 5), min_size=n_folds, max_size=40))
    n_rows = sum(visits)
    order = draw(st.permutations(range(n_rows)))
    patient_of_row = np.repeat(np.arange(len(visits)), visits)[list(order)]
    as_text = draw(st.booleans())
    patients = pd.Series([f"p{p}" for p in patient_of_row] if as_text else patient_of_row)
    labels = draw(st.lists(st.integers(0, 2), min_size=n_rows, max_size=n_rows))
    # A second stratify column with gaps, so that joint strata, binning, the
    # "missing" level and the fallback for sparse strata are all reached.
    ages = draw(
        st.lists(st.one_of(st.none(), st.integers(0, 90)), min_size=n_rows, max_size=n_rows)
    )
    # A non-default row index, so a split that returned positions would be caught.
    index = pd.Index(np.arange(n_rows) * 3 + 7)
    df = pd.DataFrame({"target": labels, "age": pd.array(ages, dtype="Float64")}, index=index)
    seed = draw(st.integers(0, 2**31 - 1))
    return df, patients.set_axis(index), fractions, seed, max(visits)


#: How the rows are stratified: not at all, by the target, or by target and binned age.
STRATA = st.sampled_from(["none", "target", "target and age"])


def _split(df, patients, fractions, seed, stratify):
    """The split as ``load_dataset`` calls it, or ``None`` where scikit-learn refuses the strata."""
    n_folds = split_fold_count(fractions)
    strata = None
    if stratify == "target":
        strata = stratification_key(df, ["target"], None, patients, min_groups=n_folds)
    elif stratify == "target and age":
        strata = stratification_key(
            df, ["target", "age"], [None, [30, 60]], patients, min_groups=n_folds
        )
    with warnings.catch_warnings():
        # scikit-learn warns when a stratum has fewer rows than folds; allowed here.
        warnings.simplefilter("ignore", UserWarning)
        try:
            return split_by_patient(df, patients, fractions, seed=seed, strata=strata)
        except ValueError as error:
            # scikit-learn refuses to stratify when every stratum has fewer
            # rows than folds. That is a loud stop, not a wrong split; any
            # other error is a failure.
            if "n_splits" not in str(error):
                raise
            assert strata is not None and strata.value_counts().max() < n_folds
            return None


@_property(max_examples=150)
@given(table=_visit_tables(), stratify=STRATA)
def test_split_puts_every_row_in_one_split_and_no_patient_in_two(table, stratify):
    """No patient spans two splits; the splits partition the rows.

    Assumes: 1-5 encounters per patient, at least as many patients as folds,
    integer or text patient ids, up to three target classes; no strata, the
    target as strata, or the target with a binned second column that has
    missing values. Does not cover: missing patient ids (rejected, see
    test_data.py) or how ``load_dataset`` builds the ids and strata from a
    config (integration tests).
    """
    df, patients, fractions, seed, _ = table
    splits = _split(df, patients, fractions, seed, stratify)
    if splits is None:
        return
    train, tuning, holdout = splits
    assert sorted([*train, *tuning, *holdout]) == sorted(df.index)
    assert len(train) + len(tuning) + len(holdout) == len(df)
    members = [set(patients.loc[index]) for index in splits]
    assert members[0].isdisjoint(members[1])
    assert members[0].isdisjoint(members[2])
    assert members[1].isdisjoint(members[2])
    # Each split keeps the rows in the table's order.
    for index in splits:
        assert list(index) == [i for i in df.index if i in set(index)]


@_property(max_examples=100)
@given(table=_visit_tables(), stratify=STRATA)
def test_split_is_the_same_for_the_same_seed(table, stratify):
    """Two calls with one seed return identical splits.

    Assumes the same process and library versions; it does not show that the
    split is the same across scikit-learn or NumPy versions.
    """
    df, patients, fractions, seed, _ = table
    first = _split(df, patients, fractions, seed, stratify)
    second = _split(df, patients, fractions, seed, stratify)
    if first is None:
        assert second is None
        return
    assert second is not None
    assert all(a.equals(b) for a, b in zip(first, second, strict=True))


@_property(max_examples=150)
@given(table=_visit_tables())
def test_unstratified_split_sizes_are_within_one_patient_per_fold(table):
    """Without strata each split is non-empty and close to its requested share.

    The bound is the one the algorithm guarantees, not a tuned tolerance:
    with a single stratum ``StratifiedGroupKFold`` gives each patient to the
    fold with the fewest rows so far, so two folds never differ by more than
    the largest patient, and a split made of f folds is within f times the
    largest patient's rows of its share. A split with a positive share gets
    at least one patient because there are at least as many patients as
    folds. With strata scikit-learn balances class counts instead and gives
    no size guarantee, so stratified sizes are checked only on the fixture
    (test_data.py) and reported per run in the split balance report.

    Assumes the split shares in ``FRACTIONS`` and at most 5 encounters per
    patient. Does not cover stratified splits or how well classes are
    balanced across splits.
    """
    df, patients, fractions, seed, largest_patient = table
    splits = _split(df, patients, fractions, seed, stratify="none")
    assert splits is not None
    n_folds = split_fold_count(fractions)
    for index, share in zip(splits, fractions, strict=True):
        folds = round(share * n_folds)
        assert abs(len(index) - share * len(df)) <= folds * largest_patient + 1e-9
        assert (len(index) > 0) == (folds > 0)


# ---------------------------------------------------------------------------
# Train-only imputation
# ---------------------------------------------------------------------------

FEATURES = ["x", "z", "grade", "colour"]
NUMERIC = ["x", "z", "grade"]


def _clinic_like(rng, n_rows: int, levels: tuple, missing: float) -> pd.DataFrame:
    """Two correlated continuous columns, an ordinal and a nominal one, with gaps."""
    x = rng.normal(size=n_rows)
    frame = pd.DataFrame(
        {
            "x": x,
            "z": 0.7 * x + rng.normal(size=n_rows),
            "grade": rng.integers(0, 4, n_rows).astype(float),
            "colour": rng.choice(list(levels), n_rows),
            "target": rng.integers(0, 2, n_rows),
        }
    )
    for column in FEATURES:
        frame.loc[rng.random(n_rows) < missing, column] = np.nan
    return frame


@st.composite
def _train_and_two_holdouts(draw):
    """One training table and two unrelated holdout tables.

    The holdouts differ in size (down to one row), values, share of missing
    cells (none to all) and nominal levels (including one the training rows
    never have), which are the ways holdout rows could reach a fitted imputer.
    In some cases one or two training columns have no gap at all, so a
    holdout with gaps there needs models the training rows alone would not.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**31 - 1)))
    n_train = draw(st.integers(24, 40))
    train = _clinic_like(rng, n_train, ("a", "b", "c"), 0.25)
    complete = draw(st.lists(st.sampled_from(FEATURES), max_size=2, unique=True))
    train[complete] = _clinic_like(rng, n_train, ("a", "b", "c"), 0.0)[complete]
    # Every column needs an observed training value to be imputed at all.
    for column in FEATURES:
        if train[column].isna().all():
            train.loc[train.index[0], column] = "a" if column == "colour" else 0.0
    holdouts = []
    for _ in range(2):
        n_rows = draw(st.integers(1, 12))
        levels = draw(st.sampled_from([("a", "b", "c"), ("a", "unseen"), ("b",)]))
        missing = draw(st.sampled_from([0.0, 0.3, 1.0]))
        holdout = _clinic_like(rng, n_rows, levels, missing)
        holdouts.append(holdout.set_axis(range(len(train), len(train) + n_rows)))
    n_tuning = draw(st.integers(4, 8))
    return train, holdouts, n_tuning


def _imputed_train(method: str, train, holdout, n_tuning, model_columns: str = "all"):
    """``(train_imputed, search_imputed)`` of the two-phase imputation the pipeline runs."""
    cfg = Config(name="p", data=DataConfig(source="csv", path="p.csv", target_column="target"))
    cfg.imputation.method = method
    cfg.imputation.model_columns = model_columns
    cfg.generation.hpo.enabled = True  # so the search-train fit runs too
    cfg.imputation.missforest.n_estimators = 5
    cfg.imputation.missforest.max_iter = 2
    dataset = Dataset(
        name="p",
        target_column="target",
        feature_columns=FEATURES,
        nominal_columns=["colour"],
        ordinal_columns=["grade"],
        sensitive_columns=[],
        data_dir=Path("unused"),
        full_df=pd.concat([train, holdout]),
        train_df=train,
        test_df=holdout,
        tuning_index=train.index[:n_tuning],
    )
    before = train.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train_imputed, _, search_imputed = _impute_splits(cfg, dataset, "cpu")
    # The second run must start from the same training rows as the first.
    pd.testing.assert_frame_equal(train, before, check_exact=True)
    assert search_imputed is not None
    return train_imputed, search_imputed


def _assert_same_imputation(first, second, exact: bool) -> None:
    for a, b in zip(first, second, strict=True):
        assert not a[FEATURES].isna().any().any()
        if exact:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        else:
            assert a["colour"].equals(b["colour"])
            np.testing.assert_allclose(a[NUMERIC], b[NUMERIC], rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("method", "exact", "model_columns"),
    [
        ("simple", True, "all"),
        ("miceforest", True, "all"),
        ("miceforest", True, "needed"),
        ("missforest", False, "all"),
        ("missforest", False, "needed"),
    ],
)
def test_holdout_rows_never_change_imputed_training_values(method, exact, model_columns):
    """Swapping the holdout for an unrelated one leaves every imputed train value as it was.

    Checked through ``_impute_splits``, the function the imputation stage
    calls, for both fits (search-train for HPO and all of train), for the
    default imputer (miceforest) and the two scikit-learn ones.

    Assumes: the same seed and config for both runs; a small table with two
    continuous columns, one ordinal and one nominal. With
    ``imputation.model_columns: all`` miceforest and missforest model every
    column, so a holdout with a gap or an unseen level in a column that is
    complete in the training rows needs nothing the training rows did not
    already decide. With ``needed`` a second imputer gets the extra models
    and fills the holdout only. Both are checked. (Before that, miceforest's
    one model set followed the holdout's gaps, and this property failed as
    soon as a training column was complete.)
    Comparison is exact for ``simple`` and ``miceforest``.
    For ``missforest`` it allows 1e-9: scikit-learn's random forest averages
    its trees in threads (``n_jobs=-1``) in whatever order they finish, so two
    runs on identical input already differ in the last bit (about 1e-16), with
    or without a holdout change (docs/verification.md, missforest row).

    Does not cover: tabimpute and refidiff (pretrained or GPU models, not in
    the unit tier), the indicator-only columns chosen in ``load_dataset``,
    or the holdout reaching HPO or generation (the canary tests in
    tests/integration/test_reproducibility_and_leakage.py).
    """

    @_property(max_examples={"simple": 40, "miceforest": 8, "missforest": 4}[method])
    @given(tables=_train_and_two_holdouts())
    def check(tables):
        train, (holdout_a, holdout_b), n_tuning = tables
        _assert_same_imputation(
            _imputed_train(method, train, holdout_a, n_tuning, model_columns),
            _imputed_train(method, train, holdout_b, n_tuning, model_columns),
            exact,
        )

    check()


# ---------------------------------------------------------------------------
# Row labels of the cached imputed frames
# ---------------------------------------------------------------------------


@st.composite
def _labelled_splits(draw):
    """A table with arbitrary row labels in arbitrary order, split at random.

    Labels are distinct integers that are neither sorted nor ``0..n-1``, and
    train and holdout rows interleave, so a frame that loses its labels cannot
    get the right ones back by accident. Each split keeps one complete row, so
    the complete-case frames of a run without imputation are never empty.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**31 - 1)))
    n_rows = draw(st.integers(12, 30))
    frame = _clinic_like(rng, n_rows, ("a", "b", "c"), draw(st.sampled_from([0.0, 0.3])))
    frame.index = pd.Index(rng.choice(10 * n_rows, size=n_rows, replace=False))
    in_holdout = np.zeros(n_rows, dtype=bool)
    in_holdout[rng.choice(n_rows, size=draw(st.integers(3, n_rows // 2)), replace=False)] = True
    train, holdout = frame[~in_holdout], frame[in_holdout]
    for part in (train, holdout):
        frame.loc[part.index[0], FEATURES] = [0.0, 0.0, 1.0, "a"]
    train, holdout = frame[~in_holdout], frame[in_holdout]
    n_tuning = draw(st.integers(0, 3))
    patients = pd.Series(rng.integers(0, n_rows // 2, n_rows), index=frame.index)
    return frame, train, holdout, n_tuning, patients, draw(st.booleans())


@_property(max_examples=40)
@given(case=_labelled_splits())
def test_reloaded_imputed_frames_have_the_rows_and_labels_they_were_saved_with(case):
    """Every imputed frame read back from the cache equals the frame the stage returned.

    Evaluation reads the imputed splits from CSV files that hold no row labels
    and looks patients up by label, so the reload has to restore them
    (``data.imputed_row_labels``). The property runs the imputation stage,
    reloads its cache into a fresh ``Dataset`` and compares labels and values
    of the full, train, holdout and HPO frames, then the patients a label
    lookup returns for the reloaded holdout.

    Assumes: the ``simple`` imputer or no imputation (complete cases only);
    distinct integer row labels; at least one complete row per split. Values
    are compared to a relative 1e-12, not exactly: pandas' default CSV parser
    can return a float one unit in the last place away from the one written.

    Does not cover: a cache written by anything other than the imputation
    stage (its rows are trusted to be in split order once the row counts fit),
    or duplicated row labels, which ``load_dataset`` never produces.
    """
    frame, train, holdout, n_tuning, patients, impute = case
    with tempfile.TemporaryDirectory() as folder:
        cfg = Config(name="p", data=DataConfig(source="csv", path="p.csv", target_column="target"))
        cfg.generation.output_dir = str(Path(folder) / "output" / "synthetic_data")
        cfg.imputation.method = "simple"
        cfg.imputation.enabled = impute
        cfg.generation.hpo.enabled = True

        def dataset():
            return Dataset(
                name="p",
                target_column="target",
                feature_columns=FEATURES,
                nominal_columns=["colour"],
                ordinal_columns=["grade"],
                sensitive_columns=[],
                data_dir=Path(folder) / "data",
                full_df=frame.copy(),
                train_df=train.copy(),
                test_df=holdout.copy(),
                tuning_index=train.index[:n_tuning],
                patient_ids=patients,
            )

        fresh = run_imputation(cfg, dataset())
        reloaded = load_imputed_splits(dataset())

    names = ["full_imputed_df", "train_imputed_df", "test_imputed_df"]
    if fresh.search_imputed_df is not None:
        names.append("search_imputed_df")
    for name in names:
        pd.testing.assert_frame_equal(
            getattr(reloaded, name),
            getattr(fresh, name),
            check_dtype=False,
            rtol=1e-12,
            obj=name,
        )
    kept = holdout.index if impute else holdout.dropna().index
    assert reloaded.test_imputed_df.index.equals(kept)
    looked_up = reloaded.patient_ids.loc[reloaded.test_imputed_df.index]
    assert looked_up.tolist() == patients.loc[kept].tolist()


# ---------------------------------------------------------------------------
# Column order
# ---------------------------------------------------------------------------


@st.composite
def _reference_and_permuted(draw):
    """A mixed-type reference frame and a same-column frame in another column order."""
    names = draw(
        st.lists(
            st.text("abcdefgh_ 0123", min_size=1, max_size=6), min_size=1, max_size=12, unique=True
        )
    )
    rng = np.random.default_rng(draw(st.integers(0, 2**31 - 1)))
    n_rows = draw(st.integers(0, 6))
    kinds = draw(st.lists(st.sampled_from("fisb"), min_size=len(names), max_size=len(names)))

    def frame() -> pd.DataFrame:
        makers = {
            "f": lambda: rng.normal(size=n_rows),
            "i": lambda: rng.integers(0, 5, n_rows),
            "s": lambda: rng.choice(["u", "v", "w"], n_rows),
            "b": lambda: rng.random(n_rows) < 0.5,
        }
        return pd.DataFrame({name: makers[kind]() for name, kind in zip(names, kinds, strict=True)})

    reference, synthetic = frame(), frame()
    order = draw(st.permutations(names))
    return reference, synthetic, list(order)


@_property(max_examples=200)
@given(case=_reference_and_permuted())
def test_permuted_columns_come_back_identical_to_the_reference_order(case):
    """Reordering by name undoes any column permutation, values and dtypes included.

    ``run_evaluation`` passes every synthetic dataset and baseline through
    ``in_reference_order`` before any evaluator, so identical frames mean
    identical evaluation input (the v0.36.0 fix). Assumes unique column
    names and the same column set in both frames. Does not show that each
    call site applies the reordering: the known-answer integration test
    evaluates a copy of train with reversed columns for that.
    """
    reference, synthetic, order = case
    restored = in_reference_order(synthetic[order], reference)
    pd.testing.assert_frame_equal(restored, synthetic, check_exact=True)
    assert list(restored.columns) == list(reference.columns)
    # Applying it again changes nothing.
    assert in_reference_order(restored, reference) is restored


@_property(max_examples=200)
@given(case=_reference_and_permuted(), data=st.data())
def test_reordering_keeps_extra_columns_and_never_adds_missing_ones(case, data):
    """With extra or missing columns: shared ones in reference order, extras after, none invented.

    The ``columns_match`` output check reports the mismatch; reordering must
    neither hide it nor change a value.

    Assumes unique column names; any subset of the reference columns may be
    missing and up to two extra columns sit at any position. Does not cover
    what the evaluators do with a frame whose columns do not match.
    """
    reference, synthetic, order = case
    dropped = set(data.draw(st.lists(st.sampled_from(order), unique=True, max_size=len(order))))
    extras = data.draw(st.lists(st.sampled_from(["extra 1", "extra 2"]), unique=True))
    frame = synthetic[[c for c in order if c not in dropped]].copy()
    for position, name in enumerate(extras):
        frame.insert(data.draw(st.integers(0, frame.shape[1])), name, float(position))
    restored = in_reference_order(frame, reference)
    shared = [c for c in reference.columns if c not in dropped]
    assert list(restored.columns) == shared + [c for c in frame.columns if c in extras]
    pd.testing.assert_frame_equal(restored, frame[list(restored.columns)], check_exact=True)


_STORED_AS = ["int64", "int32", "float64", "float32"]


@st.composite
def _numeric_frames(draw):
    """A reference frame and a frame of the same columns stored as other numeric dtypes."""
    n_rows = draw(st.integers(0, 8))
    n_cols = draw(st.integers(1, 6))
    reference, frame = {}, {}
    for i in range(n_cols):
        codes = draw(st.lists(st.integers(-50, 50), min_size=n_rows, max_size=n_rows))
        reference[f"c{i}"] = np.asarray(codes, dtype=draw(st.sampled_from(_STORED_AS)))
        values = np.asarray(
            draw(st.lists(st.integers(-50, 50), min_size=n_rows, max_size=n_rows)), dtype=float
        )
        spoil = draw(st.sampled_from(["none", "missing", "fraction"]))
        if n_rows and spoil == "missing":
            values[draw(st.integers(0, n_rows - 1))] = np.nan
        if n_rows and spoil == "fraction":
            values[draw(st.integers(0, n_rows - 1))] += 0.5
        stored = "float64" if spoil != "none" else draw(st.sampled_from(_STORED_AS))
        frame[f"c{i}"] = values.astype(stored)
    return pd.DataFrame(reference), pd.DataFrame(frame)


@_property(max_examples=200)
@given(case=_numeric_frames())
def test_casting_to_the_reference_dtypes_never_changes_a_value(case):
    """``in_reference_dtypes`` changes how a column is stored, never what it holds.

    Every value compares equal before and after (missing stays missing), a
    column of whole finite values takes the reference dtype, a column with a
    missing value or a fraction keeps its own, and a second pass changes
    nothing. ``run_evaluation`` applies it to every synthetic dataset and
    baseline before any evaluator. Assumes plain numeric columns with values
    far inside every dtype's range; other dtypes are passed through
    untouched by construction and are not generated here.
    """
    reference, frame = case
    before = frame.copy(deep=True)
    aligned = in_reference_dtypes(frame, reference)
    pd.testing.assert_frame_equal(frame, before)  # the input is not modified
    for column in frame.columns:
        np.testing.assert_array_equal(
            aligned[column].to_numpy(dtype=float), frame[column].to_numpy(dtype=float)
        )
        values = frame[column].to_numpy(dtype=float)
        whole = bool(np.isfinite(values).all() and (values == np.floor(values)).all())
        if whole:
            assert aligned[column].dtype == reference[column].dtype
        elif reference[column].dtype.kind == "i":
            assert aligned[column].dtype == frame[column].dtype
    again = in_reference_dtypes(aligned, reference)
    pd.testing.assert_frame_equal(again, aligned)


@_property(max_examples=200)
@given(
    codes=st.lists(st.integers(-(2**40), 2**40), min_size=0, max_size=12),
    extra=st.lists(
        st.one_of(
            st.floats(allow_nan=True, allow_infinity=True, width=64), st.sampled_from(["a", "1.0"])
        ),
        max_size=4,
    ),
)
def test_category_codes_get_one_label_however_they_are_stored(codes, extra):
    """Integer codes and the same codes as floats get the same labels.

    TSTR's one-hot levels and the privacy attacks' categories are built from
    these labels, so a column a generator hands back as floats matches the
    real integer column. The vectorised paths also agree with the
    element-by-element definition on floats (missing, infinite and
    fractional values included) and on mixed object columns. Assumes codes
    below 2**53 in size, which a float holds exactly.
    """
    as_int = pd.Series(codes, dtype="int64")
    assert category_labels(as_int.astype(float)).tolist() == category_labels(as_int).tolist()
    floats = pd.Series([float(c) for c in codes] + [v for v in extra if isinstance(v, float)])
    assert category_labels(floats).tolist() == [_category_label(v) for v in floats]
    mixed = pd.Series([*codes, *extra], dtype=object)
    assert category_labels(mixed).tolist() == [_category_label(v) for v in mixed]


# ---------------------------------------------------------------------------
# Holdout-referenced distance scores against a naive reference
# ---------------------------------------------------------------------------


def _naive_distance_scores(train, holdout, synthetic, nominal, train_patients, holdout_patients):
    """The four scores from their definitions, with plain loops and no neighbour index.

    Follows the docstring of ``holdout_distance_scores`` and the row
    "holdout-referenced DCR and NNDR" of docs/verification.md: min-max scaled
    numeric columns (training range), one indicator per nominal level seen in
    train or holdout, Euclidean distance. Written without scikit-learn or
    array arithmetic, and with its own 5th percentile (linear interpolation
    between order statistics, NumPy's default), so that it shares no code or
    constant with the implementation. Every
    training patient is in the reference sample (the caller makes the holdout
    have at least as many patients), so no random draw has to be mirrored.
    """
    columns = list(train.columns)

    def encode(frame):
        rows = []
        for i in range(len(frame)):
            row = []
            for column in columns:
                value = frame[column].iloc[i]
                if column in nominal:
                    levels = list(dict.fromkeys([*train[column], *holdout[column]]))
                    row += [1.0 if value == level else 0.0 for level in levels]
                else:
                    low, high = float(train[column].min()), float(train[column].max())
                    row.append((float(value) - low) / ((high - low) or 1.0))
            rows.append(row)
        return rows

    def distances(row, others):
        return sorted(
            math.sqrt(sum((p - q) ** 2 for p, q in zip(row, o, strict=True))) for o in others
        )

    x_train, x_holdout, x_syn = encode(train), encode(holdout), encode(synthetic)

    closer = 0.0
    for row in x_syn:
        to_train, to_holdout = distances(row, x_train)[0], distances(row, x_holdout)[0]
        closer += 1.0 if to_train < to_holdout else 0.5 if to_train == to_holdout else 0.0

    def closest_per_patient(rows, patients):
        best: dict = {}
        for row, patient in zip(rows, patients, strict=True):
            best[patient] = min(best.get(patient, math.inf), distances(row, x_syn)[0])
        return list(best.values())

    members = closest_per_patient(x_train, list(train_patients))
    nonmembers = closest_per_patient(x_holdout, list(holdout_patients))
    # AUC as the share of (member, non-member) pairs where the member is closer.
    wins = sum(1.0 if m < n else 0.5 if m == n else 0.0 for m in members for n in nonmembers)

    def dcr_and_nndr(row):
        nearest, second = distances(row, x_train)[:2]
        return nearest, (nearest / second if second > 0 else 0.0)

    syn_pairs = [dcr_and_nndr(row) for row in x_syn]
    holdout_pairs = [dcr_and_nndr(row) for row in x_holdout]

    def fifth_percentile(values):
        ordered = sorted(values)
        position = 0.05 * (len(ordered) - 1)
        below = math.floor(position)
        above = min(below + 1, len(ordered) - 1)
        return ordered[below] + (position - below) * (ordered[above] - ordered[below])

    def ratio(position):
        value = fifth_percentile([pair[position] for pair in syn_pairs])
        reference = fifth_percentile([pair[position] for pair in holdout_pairs])
        if reference == 0:
            # Holdout rows with exact twins in train: as close as unseen rows get.
            return 1.0 if value == 0 else math.inf
        return value / reference

    return {
        "dcr_closer_to_train_share": closer / len(x_syn),
        "distance_mia_auc": wins / (len(members) * len(nonmembers)),
        "dcr_holdout_ratio": ratio(0),
        "nndr_holdout_ratio": ratio(1),
    }


@st.composite
def _distance_cases(draw):
    """Train, holdout and synthetic tables of continuous and nominal columns, plus patient ids.

    Continuous values are drawn from a normal distribution. Narrow and wide
    tables are both drawn because scikit-learn picks its neighbour search by
    the number of columns. Synthetic rows are independent draws, copies of
    training rows, or a mix, so the scores cover their whole range. A copy is
    exact, moved by about 1e-9 in every continuous column, or moved by 0.02
    to 0.1: the first two give zero and near-zero distances, where
    scikit-learn's default search for wide tables is off by more than the
    distance itself.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**31 - 1)))
    n_numeric = draw(st.sampled_from([1, 2, 5, 17, 24]))
    n_nominal = draw(st.integers(0, 2))
    n_train, n_holdout, n_syn = (draw(st.integers(low, 12)) for low in (3, 3, 1))

    def frame(n_rows):
        columns = {f"x{j}": rng.normal(size=n_rows) for j in range(n_numeric)}
        columns.update({f"c{j}": rng.choice(list("abc"), n_rows) for j in range(n_nominal)})
        return pd.DataFrame(columns)

    train, holdout, synthetic = frame(n_train), frame(n_holdout), frame(n_syn)
    numeric = [f"x{j}" for j in range(n_numeric)]
    copied = rng.random(n_syn) < draw(st.sampled_from([0.0, 0.5, 1.0]))
    closeness = draw(st.sampled_from([0.0, 1e-8, 1.0]))
    for row in np.flatnonzero(copied):
        source = train.iloc[rng.integers(n_train)].copy()
        offset = rng.uniform(0.02, 0.1, n_numeric) * rng.choice([-1.0, 1.0], n_numeric)
        offset *= closeness
        source[numeric] = source[numeric].astype(float) + offset
        synthetic.iloc[row] = source
    # Several encounters per patient; the holdout has at least as many
    # patients as train, so every training patient is in the reference sample.
    train_patients = pd.Series(rng.integers(0, max(1, n_train // 2), n_train))
    holdout_patients = pd.Series(np.arange(n_holdout) + 100)
    while holdout_patients.nunique() < train_patients.nunique():
        extra = frame(1)
        holdout = pd.concat([holdout, extra], ignore_index=True)
        holdout_patients = pd.Series(np.arange(len(holdout)) + 100)
    if draw(st.booleans()) and len(holdout) > train_patients.nunique():
        # Give one holdout patient a second encounter.
        holdout_patients.iloc[-1] = holdout_patients.iloc[0]
    nominal = [f"c{j}" for j in range(n_nominal)]
    return train, holdout, synthetic, nominal, train_patients, holdout_patients


@st.composite
def _tied_distance_cases(draw):
    """Tables built to tie: few distinct rows, repeated within and across the three tables.

    Each holdout and synthetic row is, by a drawn share, an exact copy of a
    training row (a twin across splits), and training rows repeat each other.
    Nominal columns have three levels. Numeric columns are of one of two
    kinds per table:

    * continuous (normal draws): distances tie only through identical rows,
      and identical rows give identical distances whatever the arithmetic.
      These are the tables scikit-learn's dot-product formula got wrong;
    * a grid of whole numbers from 0 to 4, with an all-0 and an all-4
      training row, so the min-max scaled values are multiples of 1/4.
      Squares and sums of such values are exact in floating point in any
      order, so distances between different rows that are equal on paper are
      equal as computed, in the implementation and in the reference alike.
      Only a few columns vary per table, or no two wide rows would be near.

    Narrow and wide tables are both drawn; scikit-learn searches the wide
    ones (17 and 24 numeric columns) with the dot-product formula.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**31 - 1)))
    n_numeric = draw(st.sampled_from([0, 1, 2, 17, 24]))
    n_nominal = draw(st.integers(0 if n_numeric else 1, 2))
    n_train, n_holdout, n_syn = (draw(st.integers(low, 14)) for low in (4, 3, 1))
    grid = draw(st.booleans())
    n_varying = min(n_numeric, draw(st.sampled_from([1, 2, 3])))

    def frame(n_rows):
        if grid:
            columns = {f"x{j}": np.zeros(n_rows) for j in range(n_numeric)}
            for j in rng.choice(n_numeric, n_varying, replace=False) if n_numeric else []:
                columns[f"x{j}"] = rng.integers(0, 5, n_rows).astype(float)
        else:
            columns = {f"x{j}": rng.normal(size=n_rows) for j in range(n_numeric)}
        columns.update({f"c{j}": rng.choice(list("abc"), n_rows) for j in range(n_nominal)})
        return pd.DataFrame(columns)

    numeric = [f"x{j}" for j in range(n_numeric)]
    train = frame(n_train)
    if grid:
        train.loc[0, numeric] = 0.0
        train.loc[1, numeric] = 4.0
    for row in np.flatnonzero(rng.random(n_train) < draw(st.sampled_from([0.0, 0.3, 0.6]))):
        if row > 1:
            train.iloc[row] = train.iloc[rng.integers(n_train)]

    def with_twins(table, share):
        for row in np.flatnonzero(rng.random(len(table)) < share):
            table.iloc[row] = train.iloc[rng.integers(n_train)]
        return table

    holdout = with_twins(frame(n_holdout), draw(st.sampled_from([0.0, 0.3, 1.0])))
    synthetic = with_twins(frame(n_syn), draw(st.sampled_from([0.0, 0.5, 1.0])))
    train_patients = pd.Series(rng.integers(0, max(1, n_train // 2), n_train))
    while len(holdout) < train_patients.nunique():
        holdout = pd.concat([holdout, with_twins(frame(1), 0.5)], ignore_index=True)
    holdout_patients = pd.Series(np.arange(len(holdout)) + 100)
    if draw(st.booleans()) and len(holdout) > train_patients.nunique():
        holdout_patients.iloc[-1] = holdout_patients.iloc[0]
    nominal = [f"c{j}" for j in range(n_nominal)]
    return train, holdout, synthetic, nominal, train_patients, holdout_patients


def _assert_scores_match_the_reference(case, seed):
    train, holdout, synthetic, nominal, train_patients, holdout_patients = case
    got = holdout_distance_scores(
        train, holdout, synthetic, nominal, train_patients, holdout_patients, seed=seed
    )
    want = _naive_distance_scores(
        train, holdout, synthetic, nominal, train_patients, holdout_patients
    )
    assert set(got) == set(want)
    assert got["dcr_closer_to_train_share"] == pytest.approx(
        want["dcr_closer_to_train_share"], abs=1e-12
    )
    assert got["distance_mia_auc"] == pytest.approx(want["distance_mia_auc"], abs=1e-12)
    assert got["dcr_holdout_ratio"] == pytest.approx(want["dcr_holdout_ratio"], rel=1e-12)
    assert got["nndr_holdout_ratio"] == pytest.approx(want["nndr_holdout_ratio"], rel=1e-12)


@_property(max_examples=60)
@given(case=_distance_cases(), seed=st.integers(0, 1000))
def test_distance_scores_match_a_naive_reference(case, seed):
    """``holdout_distance_scores`` agrees with a loop-based reference on continuous data.

    The implementation is custom code on scikit-learn's neighbour search and
    feeds a primary privacy metric (``distance_mia_auc``), so it is the
    metric checked here. The share and the AUC are compared to 1e-12 (far
    below one row's or one pair's weight; the two sides add the same terms in
    a different order) and the two ratios to a relative 1e-12 (the percentile
    is interpolated by NumPy in one and by hand in the other).

    Assumes: complete data (as after imputation), continuous columns, at
    least as many holdout patients as training patients (so the reference
    sample is all of train and ``seed`` must not matter). Synthetic rows may
    be exact or near-exact (1e-9) copies of training rows. Ties between
    different real rows are in the next test. Does not check the random
    training sample drawn when train has more patients than the holdout.
    """
    _assert_scores_match_the_reference(case, seed)


@_property(max_examples=150)
@given(case=_tied_distance_cases(), seed=st.integers(0, 1000))
def test_distance_scores_match_a_naive_reference_with_ties(case, seed):
    """The same agreement on tables full of exact ties and zero distances.

    Rows repeat within train and have exact twins in the holdout and the
    synthetic data, so a synthetic row is often equally near a training and
    a holdout row (counted half in the share), members and non-members tie
    in the attack (AUC 0.5 when all do), and the 5th-percentile distances
    are exactly 0 (ratio 1 when both are, infinity when only the holdout's
    is). Before v0.37.0 this test failed: the default neighbour search
    returned zero and equal distances off by about 1e-8 or more.

    Assumes: complete data, the patient assumption of the test above, and
    ties of two kinds: identical rows, or different rows whose values make
    floating-point sums of squares exact (one-hot nominal columns, numeric
    columns on a grid of multiples of 1/4 after scaling). Does not cover
    distances between different rows that are equal on paper but whose
    floating-point sums round differently (for example values scaled by
    1/3): there a tie is not well defined for any implementation.
    """
    _assert_scores_match_the_reference(case, seed)


@st.composite
def _neighbour_cases(draw):
    """A reference and a query matrix with twins, near twins and tied rows, and ``k``.

    Tables are narrow or wide (scikit-learn searches the wide ones with its
    dot-product formula) and of one of four kinds: values on a small grid
    (many rows equally far apart); continuous reference rows with query rows
    that are exact copies or copies moved by about 1e-9 or 1e-5; a few
    centres repeated exactly or to within 1e-10 or 1e-7 (more rows within
    rounding error of each other than a candidate list holds); or one row
    repeated through half of both tables.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**31 - 1)))
    d = draw(st.sampled_from([1, 3, 16, 20, 60]))
    n, m = draw(st.integers(1, 60)), draw(st.integers(1, 20))
    kind = draw(st.sampled_from(["grid", "copies", "clusters", "repeats"]))
    if kind == "grid":
        reference = rng.integers(0, 3, (n, d)) / draw(st.sampled_from([1.0, 2.0, 3.0, 7.0]))
        query = rng.integers(0, 3, (m, d)).astype(float)
    elif kind == "copies":
        reference = rng.normal(size=(n, d))
        jitter = rng.choice([0.0, 1e-9, 1e-5], (m, 1)) * rng.normal(size=(m, d))
        query = reference[rng.integers(0, n, m)] + jitter
    elif kind == "clusters":
        centres = rng.normal(size=(3, d)) * draw(st.sampled_from([1.0, 100.0]))
        jitter = rng.choice([0.0, 1e-10, 1e-7], (n, 1)) * rng.normal(size=(n, d))
        reference = centres[rng.integers(0, 3, n)] + jitter
        query = reference[rng.integers(0, n, m)].copy()
    else:
        reference, query = rng.normal(size=(n, d)), rng.normal(size=(m, d))
        reference[: n // 2] = reference[0]
        query[: m // 2] = reference[0]
    return reference, query, draw(st.sampled_from([1, 2]))


@_property(max_examples=300)
@given(
    case=_neighbour_cases(),
    shortlist=st.sampled_from([(8, 256), (8,), (1, 4), (0,), ()]),
)
def test_nearest_matches_direct_pairwise_distances(case, shortlist):
    """``_nearest`` returns exactly the smallest direct distances, whatever its speed setting.

    The search proposes candidates with scikit-learn's fast search and keeps
    a row's result only when the candidate list is proven complete
    (docs/verification.md, row "holdout-referenced DCR and NNDR"). The
    reference here is every pairwise distance from scikit-learn's
    ``DistanceMetric``, sorted: no search and no proof. The candidate-list
    sizes are drawn too, down to no list at all, so that tables of this size
    reach every branch: a list that is the whole reference, a proven list, a
    second wider list, and the direct search. The results must be bit-equal
    for every setting, which is what makes the sizes a speed setting only.

    Assumes: complete, finite float64 matrices of up to 60 rows and 60
    columns with values of order 1 or 100. Does not cover values so large or
    so small that squares overflow or underflow, or reference tables large
    enough for scikit-learn to change its search (tree or chunked brute
    force) beyond what 60 rows trigger; ``TestNearestIsExact`` has fixed
    examples with a few hundred rows.
    """
    reference, query, k = case
    want = np.sort(DistanceMetric.get_metric("euclidean").pairwise(query, reference), axis=1)
    with mock.patch.object(privacy_attacks, "_SHORTLIST_EXTRA", shortlist):
        got = _nearest(reference, query, k)
    np.testing.assert_array_equal(got, want[:, : min(k, len(reference))])
