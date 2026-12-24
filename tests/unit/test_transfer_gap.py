"""Known-answer and property tests of the transfer gap (written before its code).

The metric asks how closely predictive modelling on a synthetic dataset
behaves like predictive modelling on real data. With one fixed classifier
(the TSTR XGBoost, class-balanced row weights) and one score (Cohen's kappa
or macro AUPRC), four numbers are measured per dataset:

* ``trtr``: fitted on the real reference rows, scored on the real holdout;
* ``tstr``: fitted on all rows of the dataset, scored on the real holdout;
* ``tsts``: fitted on 80% of the dataset, scored on its other 20%;
* ``part_tstr``: that same 80% fit, scored on the real holdout.

and combined as::

    tstr_gap     = |trtr - tstr|          what the dataset fails to teach (or over-teaches)
    tsts_gap     = |tsts - part_tstr|     how far validating on the dataset misstates real performance
    transfer_gap = tstr_gap + tsts_gap    0 = behaves like real data; lower is better

``tsts_gap`` compares two scores of one fit, so it does not carry the
difference between a classifier fitted on 80% and one fitted on 100% of the
rows.

Every expected value here comes from a source other than the code under
test: the formula worked by hand, scikit-learn's ``cohen_kappa_score`` and
``average_precision_score`` on fits made with ``tstr_scores`` and
scikit-learn's ``train_test_split``, or data generated with a planted answer.
Only generated data is used.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.model_selection import train_test_split

from synthdata.evaluation.primary import weighted_kappa
from synthdata.evaluation.transfer_gap import centred_gap_draws, gap_terms, transfer_gap_scores
from synthdata.evaluation.tstr import tstr_scores

pytestmark = pytest.mark.unit

CLASSES = [0, 1, 2]
SCORES = ("kappa", "macro_auprc")
#: How each feature moves the three class scores, and the shift of each site.
_WEIGHTS = np.array([[2.0, -1.0, 0.0], [0.0, 1.5, -1.5], [-1.0, 0.0, 2.0], [0.5, 0.5, -1.0]])
_SITE = np.array([[0.8, 0.0, -0.8], [0.0, 0.0, 0.0], [-0.8, 0.0, 0.8]])


def _draw(n: int, seed: int, noisy_labels: bool = True) -> pd.DataFrame:
    """Rows from one fixed process: four numeric features, a nominal ``site``
    and a three-class target. ``noisy_labels`` True draws each label from the
    process's class probabilities (the real data); False takes the most
    likely class, which removes the part of the target no model can learn."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    site = rng.integers(0, 3, n)
    logits = x @ _WEIGHTS + _SITE[site]
    if noisy_labels:
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        y = np.array([rng.choice(3, p=row) for row in p])
    else:
        y = logits.argmax(axis=1)
    frame = pd.DataFrame(x, columns=["a", "b", "c", "d"])
    frame["site"] = site
    frame["y"] = y
    return frame


def _independent_columns(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Every column kept, every relationship between columns lost."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.permutation(frame[c].to_numpy()) for c in frame.columns})


@pytest.fixture(scope="module")
def real() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The real reference rows and the real holdout."""
    return _draw(1500, 1), _draw(800, 2)


def _score(dataset: pd.DataFrame, real: tuple, **kwargs) -> dict:
    reference, holdout = real
    return transfer_gap_scores(
        dataset,
        reference,
        holdout,
        target_column="y",
        nominal_columns=["site"],
        classes=CLASSES,
        seeds=[0],
        **kwargs,
    )


# ---------------------------------------------------------------------------
# The formula, worked by hand
# ---------------------------------------------------------------------------


def test_formula_matches_hand_worked_examples():
    # Real kappa 0.40; the dataset teaches 0.35; a model validated on the
    # dataset reads 0.55 where the same model reaches 0.33 on real rows.
    terms = gap_terms(trtr=0.40, tstr=0.35, tsts=0.55, part_tstr=0.33)
    assert terms["tstr_gap"] == pytest.approx(0.05)
    assert terms["tsts_gap"] == pytest.approx(0.22)
    assert terms["transfer_gap"] == pytest.approx(0.27)
    # A dataset that loses the target: nothing learned, nothing to validate.
    lost = gap_terms(trtr=0.40, tstr=0.0, tsts=0.0, part_tstr=0.0)
    assert lost == pytest.approx({"tstr_gap": 0.40, "tsts_gap": 0.0, "transfer_gap": 0.40})
    # Real rows scored against themselves.
    same = gap_terms(trtr=0.40, tstr=0.40, tsts=0.40, part_tstr=0.40)
    assert same == pytest.approx({"tstr_gap": 0.0, "tsts_gap": 0.0, "transfer_gap": 0.0})


def test_both_directions_of_each_term_count_the_same():
    """The absolute values: a dataset that teaches more than real rows is as
    far from real data as one that teaches less, and a pessimistic
    validation score is as wrong as an optimistic one."""
    above = gap_terms(trtr=0.40, tstr=0.46, tsts=0.30, part_tstr=0.42)
    below = gap_terms(trtr=0.40, tstr=0.34, tsts=0.54, part_tstr=0.42)
    assert above == pytest.approx(below)
    assert above["transfer_gap"] == pytest.approx(0.06 + 0.12)


def test_formula_is_elementwise_on_arrays():
    """The ranking bootstrap passes one value per draw."""
    trtr = np.array([0.40, 0.40])
    terms = gap_terms(trtr, np.array([0.35, 0.0]), np.array([0.55, 0.0]), np.array([0.33, 0.0]))
    assert terms["transfer_gap"] == pytest.approx([0.27, 0.40])


_score_values = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)


@settings(max_examples=200, derandomize=True, database=None, deadline=None)
@given(_score_values, _score_values, _score_values, _score_values, _score_values)
def test_formula_properties(trtr, tstr, tsts, part_tstr, shift):
    """For any four scores: no term is negative; the total is the sum of the
    two terms; it is 0 only when ``tstr`` equals ``trtr`` and ``tsts`` equals
    ``part_tstr``; and adding one constant to all four scores changes
    nothing, so the gap does not depend on where chance level sits."""
    terms = gap_terms(trtr, tstr, tsts, part_tstr)
    assert terms["tstr_gap"] >= 0 and terms["tsts_gap"] >= 0
    assert terms["transfer_gap"] == pytest.approx(terms["tstr_gap"] + terms["tsts_gap"])
    assert (terms["transfer_gap"] == 0) == (trtr == tstr and tsts == part_tstr)
    shifted = gap_terms(trtr + shift, tstr + shift, tsts + shift, part_tstr + shift)
    assert shifted["transfer_gap"] == pytest.approx(terms["transfer_gap"], abs=1e-12)


@settings(max_examples=200, derandomize=True, database=None, deadline=None)
@given(_score_values, _score_values, _score_values)
def test_total_bounds_the_distance_between_validation_and_real_score(trtr, tstr, tsts):
    """When the 80% fit scores on the holdout as the full fit does, the total
    is at least ``|trtr - tsts|`` (triangle inequality): a dataset cannot
    have a small transfer gap while its own validation score sits far from
    the real-data score."""
    terms = gap_terms(trtr, tstr, tsts, part_tstr=tstr)
    assert terms["transfer_gap"] >= abs(trtr - tsts) - 1e-12


# ---------------------------------------------------------------------------
# The four scores against an independent computation
# ---------------------------------------------------------------------------


def test_scores_match_an_independent_computation(real):
    """Each of the four scores equals the one obtained here from
    ``tstr_scores`` (whose kappa and AUPRC are scikit-learn's, tested in
    test_tstr.py) on a split made with scikit-learn directly, and the terms
    equal the formula applied to them."""
    reference, holdout = real
    dataset = _draw(1500, 3)
    out = _score(dataset, real)

    kw = {"target_column": "y", "nominal_columns": ["site"], "classes": CLASSES, "seeds": [0]}
    fit, own = train_test_split(dataset, test_size=0.2, random_state=0, stratify=dataset["y"])
    expected = {
        "trtr": tstr_scores(reference, holdout, **kw),
        "tstr": tstr_scores(dataset, holdout, **kw),
        "tsts": tstr_scores(fit, own, **kw),
        "part_tstr": tstr_scores(fit, holdout, **kw),
    }
    for score in SCORES:
        values = {name: getattr(result, score) for name, result in expected.items()}
        for name, value in values.items():
            assert out[score][name] == pytest.approx(value, abs=1e-12), (score, name)
        terms = gap_terms(**values)
        for name, value in terms.items():
            assert out[score][name] == pytest.approx(value, abs=1e-12), (score, name)
    assert set(out) == set(SCORES)


def test_same_seed_gives_the_same_scores(real):
    dataset = _draw(600, 3)
    assert _score(dataset, real) == _score(dataset, real)


# ---------------------------------------------------------------------------
# Planted answers
# ---------------------------------------------------------------------------


def test_real_reference_rows_have_no_tstr_gap(real):
    """A dataset that is the real reference rows gives the same fit as the
    reference, so ``tstr`` equals ``trtr`` exactly. Its ``tsts_gap`` is not
    0: two scores of one fit on two different finite test sets differ by
    their sampling noise. That noise floor is what a perfect generator has
    too, and it is small next to the gap of a dataset with a real fault."""
    reference, _ = real
    out = _score(reference, real)
    for score in SCORES:
        assert out[score]["tstr_gap"] == 0.0
        assert out[score]["tsts_gap"] < 0.06


def test_fresh_draw_of_the_real_process_stays_near_zero(real):
    """A perfect generator: new rows from the process the real rows came
    from. Both terms hold only sampling noise."""
    out = _score(_draw(1500, 3), real)
    for score in SCORES:
        assert out[score]["tstr_gap"] < 0.05
        assert out[score]["tsts_gap"] < 0.06


def test_independent_columns_lose_the_whole_real_score(real):
    """With every relationship removed, nothing transfers: ``tstr`` is at
    chance (kappa near 0), so ``tstr_gap`` is close to ``trtr`` itself, and
    the total is many times a fresh draw's."""
    out = _score(_independent_columns(real[0], 4), real)
    fresh = _score(_draw(1500, 3), real)
    kappa = out["kappa"]
    assert abs(kappa["tstr"]) < 0.1
    assert kappa["tstr_gap"] == pytest.approx(kappa["trtr"], abs=0.1)
    for score in SCORES:
        assert out[score]["transfer_gap"] > 5 * fresh[score]["transfer_gap"]


def test_too_clean_data_is_caught_by_the_tsts_term_only(real):
    """A generator that removes the noise in the target (every row gets its
    most likely class) still teaches a model that does well on real rows, so
    TSTR alone sees nothing wrong. But a model validated on that data looks
    far better than it is on real rows: the fault is in ``tsts_gap``."""
    out = _score(_draw(1500, 5, noisy_labels=False), real)
    for score in SCORES:
        assert out[score]["tstr_gap"] < 0.05
        assert out[score]["tsts"] > out[score]["part_tstr"]
    assert out["kappa"]["tsts_gap"] > 0.12
    assert out["macro_auprc"]["tsts_gap"] > 0.06


def test_noisier_data_is_caught_even_when_tstr_barely_moves(real):
    """A generator that draws 60% of the labels at random: the classifier
    still recovers most of the real signal from the rest (``tstr`` falls a
    little), but inside the dataset the target is far harder to predict than
    in real data, and the gap shows it in the other direction."""
    dataset = _draw(1500, 6)
    rng = np.random.default_rng(7)
    random_label = rng.random(len(dataset)) < 0.6
    dataset.loc[random_label, "y"] = rng.integers(0, 3, int(random_label.sum()))
    out = _score(dataset, real)
    for score in SCORES:
        assert out[score]["tstr_gap"] < 0.12
        assert out[score]["tsts"] < out[score]["part_tstr"]
        assert out[score]["tsts_gap"] > 0.2


def test_faulty_datasets_rank_behind_a_fresh_draw(real):
    """The order a reader expects: fresh draw, then the too-clean data, then
    independent columns."""
    fresh = _score(_draw(1500, 3), real)
    clean = _score(_draw(1500, 5, noisy_labels=False), real)
    independent = _score(_independent_columns(real[0], 4), real)
    for score in SCORES:
        assert (
            fresh[score]["transfer_gap"]
            < clean[score]["transfer_gap"]
            < independent[score]["transfer_gap"]
        )


def test_rows_of_one_patient_stay_on_one_side_of_the_dataset_split(real):
    """Only real rows have patients (the train copy). Here the features say
    nothing about the label and every patient's row appears four times.
    Split by row, the classifier recognises rows it was fitted on and
    ``tsts`` is high; split by patient (``groups``), ``tsts`` is at chance."""
    base = _draw(400, 8)
    base["y"] = np.random.default_rng(9).integers(0, 3, len(base))
    repeated = pd.concat([base] * 4, ignore_index=True)
    patients = pd.Series(np.tile(np.arange(len(base)), 4), index=repeated.index)
    by_row = _score(repeated, real)
    by_patient = _score(repeated, real, groups=patients)
    assert by_row["kappa"]["tsts"] > 0.5
    assert abs(by_patient["kappa"]["tsts"]) < 0.2


def test_ordinal_target_uses_quadratic_kappa(real):
    """As holdout TSTR does: with ``target_order`` the kappa of all four scores is
    quadratic-weighted; macro AUPRC does not change."""
    reference, holdout = real
    dataset = _draw(600, 3)
    plain = _score(dataset, real)
    ordinal = _score(dataset, real, target_order=CLASSES)
    kw = {"target_column": "y", "nominal_columns": ["site"], "classes": CLASSES, "seeds": [0]}
    expected = tstr_scores(dataset, holdout, target_order=CLASSES, **kw).kappa
    assert ordinal["kappa"]["tstr"] == pytest.approx(expected, abs=1e-12)
    assert ordinal["kappa"]["tstr"] != pytest.approx(plain["kappa"]["tstr"], abs=1e-6)
    assert ordinal["macro_auprc"] == pytest.approx(plain["macro_auprc"])


def test_dataset_that_cannot_be_split_has_no_tsts_term(real):
    """A single-class dataset has nothing to validate: the TSTS scores and
    the total are missing (NaN), never 0, which would read as "no gap". The
    TSTR term is still reported."""
    dataset = _draw(300, 3)
    dataset["y"] = 0
    out = _score(dataset, real)
    for score in SCORES:
        assert np.isnan(out[score]["tsts_gap"])
        assert np.isnan(out[score]["transfer_gap"])
        assert out[score]["tstr_gap"] > 0


# ---------------------------------------------------------------------------
# Noise model for the ranking bootstrap
# ---------------------------------------------------------------------------


def test_centred_draws_keep_the_point_value_and_the_spread():
    """``centred_gap_draws(point, signed)`` turns the bootstrap draws of a
    signed difference into draws of its absolute value. Away from 0 that is
    ``|signed|`` unchanged."""
    rng = np.random.default_rng(0)
    signed = 0.30 + 0.02 * rng.standard_normal(2000)
    point = 0.30
    draws = centred_gap_draws(point, signed)
    assert draws.mean() == pytest.approx(point, abs=1e-12)
    assert draws.std() == pytest.approx(np.abs(signed).std(), rel=1e-12)
    # The sign of the difference does not matter.
    assert centred_gap_draws(point, -signed) == pytest.approx(draws)


def test_centred_draws_remove_the_bootstrap_bias_near_zero():
    """Near 0 the absolute value of a resampled difference is larger on
    average than the absolute value of the difference it was resampled
    around (the noise is folded a second time). The draws are shifted so
    their mean is the point value, then kept at or above 0."""
    rng = np.random.default_rng(0)
    point = 0.004
    signed = point + 0.02 * rng.standard_normal(2000)
    naive = np.abs(signed)
    assert naive.mean() > 3 * point  # the bias a plain recomputation would carry
    draws = centred_gap_draws(point, signed)
    assert draws.min() >= 0.0
    # The shift puts the mean on the point value; cutting at 0 afterwards can
    # only raise it, by less than the bias removed.
    assert point <= draws.mean() < naive.mean()
    assert draws.mean() - point < 0.5 * (naive.mean() - point)


def _paired_predictions(accuracy_real: float, accuracy_other: float, n: int = 200_000):
    """A population with true classes and two classifiers' predictions.
    The classifiers find the same rows hard on 70% of the rows, as two
    models scored on one holdout do."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, n)
    difficulty = rng.random(n)
    other_difficulty = np.where(rng.random(n) < 0.7, difficulty, rng.random(n))

    def predict(accuracy, u):
        return np.where(u < accuracy, y, (y + rng.integers(1, 3, n)) % 3)

    return y, predict(accuracy_real, difficulty), predict(accuracy_other, other_difficulty)


def _spread_ratio(accuracy_real: float, accuracy_other: float) -> tuple[float, float]:
    """(mean bootstrap SD of the centred draws) / (SD of the point value over
    independent holdouts), and the mean point value. 300 independent
    holdouts of 800 rows from one population; a 400-draw bootstrap on the
    first 40."""
    y, real_pred, other_pred = _paired_predictions(accuracy_real, accuracy_other)
    rng = np.random.default_rng(1)
    n, points, boot_sd = 800, [], []
    for replication in range(300):
        rows = rng.choice(len(y), n, replace=False)

        def difference(w, rows=rows):
            return weighted_kappa(y[rows], real_pred[rows], 3, False, w) - weighted_kappa(
                y[rows], other_pred[rows], 3, False, w
            )

        point = abs(float(difference(np.ones((1, n)))[0]))
        points.append(point)
        if replication < 40:
            w = rng.multinomial(n, np.full(n, 1 / n), 400).astype(float)
            boot_sd.append(centred_gap_draws(point, difference(w)).std(ddof=1))
    return float(np.mean(boot_sd) / np.std(points, ddof=1)), float(np.mean(points))


def test_noise_model_matches_independent_holdouts_away_from_zero():
    """A real gap of 0.15 in kappa: the bootstrap spread of the centred draws
    is the spread the gap has over independent holdouts (within 15%)."""
    ratio, mean_point = _spread_ratio(0.75, 0.65)
    assert mean_point == pytest.approx(0.15, abs=0.01)
    assert 0.85 < ratio < 1.15


def test_noise_model_does_not_understate_the_noise_at_zero():
    """No real gap (two classifiers of equal accuracy). Two things the
    documentation must say, and this test pins: the point value is not 0 but
    a noise floor (about 0.015 here), because an absolute value cannot go
    below 0; and the bootstrap spread is somewhat wider than the true one
    (a resample is drawn around a noisy difference, not around 0), so ties
    are declared a little too often, never too rarely."""
    ratio, mean_point = _spread_ratio(0.75, 0.75)
    assert 0.005 < mean_point < 0.03
    assert 0.9 < ratio < 1.6
