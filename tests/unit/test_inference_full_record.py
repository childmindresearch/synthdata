"""Known answers of the whole-record inference attack (``anonymeter_inference_full_record_risk``).

The attacker knows every column of a person except one sensitive column and
copies that column's value from the nearest synthetic row. Written before the
code, from the attack's definition (Giomi et al., PoPETs 2023) and an
independent computation, not from the pipeline's output.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from synthdata.config import DEFAULT_PRIMARY_METRICS, AnonymeterConfig
from synthdata.evaluation import primary
from synthdata.evaluation.privacy_attacks import anonymeter_risks, summarize_anonymeter

pytestmark = pytest.mark.unit
pytest.importorskip("anonymeter")

ATTACK = "inference_full_record"
METRIC = "anonymeter_inference_full_record_risk"
QIS = ["age", "sex"]
SECRETS = ["diagnosis", "income"]
CATEGORICAL = ["sex", "diagnosis"]
N = 600


def _population(n: int, seed: int) -> pd.DataFrame:
    """Rows whose secrets depend on the other columns, with 10 quasi-identifier combinations.

    The continuous columns make every record unique and leave no tied distances.
    """
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.normal(size=(3, n))
    return pd.DataFrame(
        {
            "age": rng.integers(0, 5, n).astype(float),
            "sex": rng.choice(["f", "m"], n),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "diagnosis": np.where(x1 + rng.normal(size=n) > 0.5, "a", "b"),
            "income": np.exp(10 + 0.5 * x2 + 0.3 * rng.normal(size=n)),
        }
    )


TRAIN, CONTROL, FRESH = (_population(N, seed) for seed in (0, 1, 2))


def _attack(synthetic, secrets=SECRETS, qis=QIS, seed=0, ori=TRAIN, control=CONTROL, **config):
    return anonymeter_risks(
        ori, synthetic, control, CATEGORICAL, qis, secrets, AnonymeterConfig(**config), seed
    )


def _full(risks) -> dict:
    """The whole-record attack of each secret; fails when one is missing."""
    found = {r.secret: r for r in risks if r.attack == ATTACK}
    assert set(found) == set(SECRETS)
    return found


def _reference_successes(targets, synthetic, secret) -> int:
    """The attack recomputed with numpy only: range-scaled absolute differences for
    numbers, 0/1 for categories, nearest synthetic row, exact match or 5% for the secret."""
    distance = np.zeros((len(targets), len(synthetic)))
    for column in targets.columns.drop(secret):
        a, b = targets[column].to_numpy()[:, None], synthetic[column].to_numpy()[None, :]
        if column in CATEGORICAL:
            distance += a != b
        else:
            distance += np.abs(a - b) / (max(a.max(), b.max()) - min(a.min(), b.min()))
    guess = synthetic[secret].to_numpy()[distance.argmin(axis=1)]
    truth = targets[secret].to_numpy()
    if secret in CATEGORICAL:
        return int((guess == truth).sum())
    return int((np.abs(guess - truth) / guess <= 0.05).sum())


@pytest.mark.parametrize("name", ["copy", "fresh"])
def test_counts_match_an_independent_computation(name):
    synthetic = {"copy": TRAIN, "fresh": FRESH}[name]
    for secret, risk in _full(_attack(synthetic)).items():
        assert risk.n_success == _reference_successes(TRAIN, synthetic, secret), secret
        assert risk.n_control_success == _reference_successes(CONTROL, synthetic, secret), secret


def test_a_copy_is_fully_exposed_where_the_quasi_identifier_attack_sees_almost_nothing():
    risks = _attack(TRAIN)
    for secret, risk in _full(risks).items():
        # Every target finds itself, so every attack succeeds.
        assert risk.n_success == risk.n_attacks == N, secret
        assert risk.risk > 0.97, secret
    # 10 combinations for 600 rows: about 1 target in 60 meets its own row. This
    # is the case that left the ranking without an inference metric.
    assert summarize_anonymeter(risks)["anonymeter_inference_risk"] < 0.25


def test_an_independent_draw_shows_no_excess_risk():
    """Mean signed excess over fresh draws is 0 within 4 standard errors."""
    excess = {secret: [] for secret in SECRETS}
    for seed in range(10, 22):
        ori, control, synthetic = (_population(300, 100 * seed + i) for i in range(3))
        for secret, r in _full(_attack(synthetic, ori=ori, control=control)).items():
            excess[secret].append((r.n_success - r.n_control_success) / r.n_attacks)
    for secret, values in excess.items():
        error = np.std(values, ddof=1) / np.sqrt(len(values))
        assert abs(np.mean(values)) < 4 * error, secret


@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_risk_equals_the_share_of_training_records_copied(share):
    """If a share q of the targets is copied and the rest succeed at the control
    rate c, the attack rate is q + (1 - q) c and the risk is q, whatever c is."""
    n_copied = int(share * N)
    synthetic = pd.concat([TRAIN.iloc[:n_copied], FRESH.iloc[n_copied:]], ignore_index=True)
    for secret, r in _full(_attack(synthetic)).items():
        a, c = r.n_success / N, r.n_control_success / N
        error = np.sqrt(a * (1 - a) / N + ((1 - a) / (1 - c)) ** 2 * c * (1 - c) / N) / (1 - c)
        assert r.risk == pytest.approx(share, abs=4 * error), secret


def test_every_available_target_is_attacked():
    """``n_attacks`` limits the other attacks only: attacking fewer targets than
    there are only adds noise to a ranked metric, and all of them take seconds."""
    risks = _attack(FRESH, n_attacks=40, control=CONTROL.iloc[:350])
    assert {r.n_attacks for r in _full(risks).values()} == {350}
    assert {r.n_control_attacks for r in _full(risks).values()} == {350}
    assert {r.n_attacks for r in risks if r.attack == "inference"} == {40}


def test_the_order_of_the_synthetic_rows_does_not_matter():
    shuffled = FRESH.sample(frac=1, random_state=3)
    for secret, risk in _full(_attack(FRESH)).items():
        other = _full(_attack(shuffled))[secret]
        assert (other.n_success, other.n_control_success) == (
            risk.n_success,
            risk.n_control_success,
        )


def test_it_needs_a_sensitive_column_but_no_quasi_identifier():
    without_qis = _attack(FRESH, qis=[])
    _full(without_qis)  # both secrets are there
    assert not [r for r in without_qis if r.attack in ("inference", "linkability")]
    nothing = _attack(FRESH, secrets=[])
    assert not [r for r in nothing if r.attack == ATTACK]
    assert np.isnan(summarize_anonymeter(nothing)[METRIC])


def test_the_other_attacks_keep_their_numbers():
    """The quasi-identifier attack is the library call it was, with the same seed."""
    from anonymeter.evaluators import InferenceEvaluator

    for risk in (r for r in _attack(FRESH, n_attacks=200) if r.attack == "inference"):
        np.random.seed(0)
        library = InferenceEvaluator(
            ori=TRAIN,
            syn=FRESH,
            control=CONTROL,
            aux_cols=QIS,
            secret=risk.secret,
            regression=risk.secret not in CATEGORICAL,
            n_attacks=200,
        ).evaluate(n_jobs=1)
        assert risk.risk == library.risk().value


def test_the_summary_takes_the_worst_secret_of_each_attack():
    base = next(iter(_full(_attack(FRESH)).values()))
    risks = [
        dataclasses.replace(base, attack=attack, secret=secret, risk=risk)
        for attack, secret, risk in [
            ("inference", "income", 0.3),
            ("inference", "diagnosis", 0.1),
            (ATTACK, "income", 0.4),
            (ATTACK, "diagnosis", 0.7),
        ]
    ]
    summary = summarize_anonymeter(risks)
    assert summary["anonymeter_inference_risk"] == 0.3
    assert summary[METRIC] == 0.7


def test_it_replaces_the_quasi_identifier_attack_in_the_default_ranking():
    assert METRIC in DEFAULT_PRIMARY_METRICS
    assert "anonymeter_inference_risk" not in DEFAULT_PRIMARY_METRICS


def test_the_ranking_gives_it_a_scale_and_its_sampling_noise():
    """Copy and column-shuffled baselines through the ranking's own separation test."""
    rng = np.random.default_rng(5)
    shuffled = pd.DataFrame({c: rng.permutation(TRAIN[c].to_numpy()) for c in TRAIN})
    names = ["baseline_train_copy", "baseline_marginals", "model"]
    attacks, raw = [], {}
    for name, frame in zip(names, [TRAIN, shuffled, FRESH], strict=True):
        risks = _attack(frame)
        raw[name] = summarize_anonymeter(risks)[METRIC]
        attacks += [{"model": name, **dataclasses.asdict(r)} for r in risks]
    column = ("custom", "privacy", METRIC)
    table = pd.DataFrame({column: raw}).loc[names]
    table.columns = pd.MultiIndex.from_tuples([column])
    spec = primary.resolve_primary([METRIC], table, pd.DataFrame(columns=["direction"]))
    assert spec.signs[column] == -1.0
    rows = primary.holdout_rows(
        np.arange(N), None, None, {"attacks": pd.DataFrame(attacks)}, target_order=None
    )
    assert primary.noise_models(spec, rows, names) == {METRIC: primary.NOISE_ATTACK}
    draws = primary.bootstrap_draws(table, spec, {"privacy": 1.0}, rows, 300, seed=0)
    assert not primary.unseparated_metrics(draws["span"])
    anchored = primary.point_scores(table, spec, {"privacy": 1.0})["anchored"][column]
    assert anchored["baseline_train_copy"] == pytest.approx(0.0)
    assert anchored["baseline_marginals"] == pytest.approx(1.0)
    assert anchored["model"] > 0.8


# --- the random-guess baseline behind ``reliable`` ---------------------------


@pytest.mark.parametrize("attack", ["inference", ATTACK])
def test_the_baseline_is_the_chance_that_two_random_rows_agree(attack):
    """Guessing with a random synthetic row is right with probability sum(p_syn * p_real).

    Anonymeter's own rate was far below it (guesses paired with targets by row label).
    """
    shares = [f["diagnosis"].value_counts(normalize=True) for f in (FRESH, TRAIN)]
    expected = float((shares[0] * shares[1]).sum())
    rates = [
        r.baseline_rate
        for seed in range(5)
        for r in _attack(FRESH, secrets=["diagnosis"], seed=seed)
        if r.attack == attack
    ]
    error = np.sqrt(expected * (1 - expected) / (500 * len(rates)))
    assert np.mean(rates) == pytest.approx(expected, abs=4 * error)


def test_the_baseline_does_not_depend_on_the_row_labels():
    relabelled = FRESH.set_axis(np.arange(10_000, 10_000 + N))
    for a, b in zip(_attack(FRESH), _attack(relabelled), strict=True):
        if a.attack.startswith("inference"):
            assert (a.baseline_rate, a.reliable) == (b.baseline_rate, b.reliable)


def test_an_attack_no_better_than_guessing_is_not_reliable():
    """A secret unrelated to the rest and with one common value: the most an attack
    on fresh data can do is guess, and the flag says so for about half the draws."""

    def rows(seed):
        rng = np.random.default_rng(seed)
        frame = _population(300, seed)
        return frame.assign(diagnosis=np.where(rng.random(300) < 0.85, "none", "found"))

    flags = {"fresh": [], "copy": []}
    for seed in range(12):
        ori, control, fresh = (rows(1000 + 10 * seed + i) for i in range(3))
        for name, synthetic in (("fresh", fresh), ("copy", ori)):
            risks = _attack(synthetic, ["diagnosis"], ori=ori, control=control, seed=seed)
            flags[name] += [r.reliable for r in risks if r.attack == ATTACK]
    assert 0 < sum(flags["fresh"]) < 12
    assert all(flags["copy"])


# --- numeric secrets with negative values -------------------------------------


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_numeric_secret_scores_the_same_with_its_sign_flipped(sign):
    """5% of the guess's size either way. Anonymeter divides by the signed guess,
    so it counted every negative guess as right and a copy of train scored 0."""

    def flip(frame):
        return frame.assign(income=sign * frame["income"])

    for synthetic, expected in ((TRAIN, _attack(TRAIN)), (FRESH, _attack(FRESH))):
        found = _attack(flip(synthetic), ori=flip(TRAIN), control=flip(CONTROL))
        for a, b in zip(found, expected, strict=True):
            if a.attack.startswith("inference"):
                assert (a.n_success, a.n_control_success) == (b.n_success, b.n_control_success)
                assert (a.risk, a.baseline_rate) == (b.risk, b.baseline_rate)


def test_a_copy_is_exposed_when_the_secret_has_both_signs():
    ori, control = (f.assign(income=f["x2"] + 0.5 * f["x1"]) for f in (TRAIN, CONTROL))
    risk = _full(_attack(ori, ori=ori, control=control))["income"]
    assert risk.risk > 0.97
    assert risk.control_rate < 0.3
