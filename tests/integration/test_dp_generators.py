"""AIM and MST, the differentially private generators, with the real mechanisms (``-m slow``).

They run in their own environment, so CI leaves them out:

    uv sync --project envs/opendp
    uv run pytest tests/integration/test_dp_generators.py -m slow

A missing environment skips the tests, or fails them when
``SYNTHDATA_REQUIRE_SIDECARS=1`` (the scheduled run, scripts/scheduled_tests.sh).

OpenDP's noise cannot be seeded, so no test compares exact rows. The checks
are known answers that hold at any draw: the privacy budget against the
published conversion formula, and a planted dependence that both mechanisms
must find at a budget where the noise is small next to the counts.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import pytest

from synthdata import layout, sensitivity
from synthdata.config import DP_MECHANISM_DEFAULTS
from synthdata.generation import dp_backend, sidecar
from synthdata.generation.pipeline import PRIVACY_RECORD_SUFFIX

from .conftest import new_run, run_full_pipeline

pytestmark = [pytest.mark.integration, pytest.mark.slow]

ENV = sidecar.REPO_ROOT / "envs" / "opendp"
DELTA = 1e-9


@pytest.fixture(scope="module", autouse=True)
def _needs_env():
    if (ENV / ".venv").exists():
        return
    message = "needs its environment: uv sync --project envs/opendp"
    if os.environ.get("SYNTHDATA_REQUIRE_SIDECARS") == "1":
        pytest.fail(message, pytrace=False)
    pytest.skip(message)


def _delta_of(rho: float, epsilon: float) -> float:
    """The smallest delta at which rho-zCDP gives (epsilon, delta)-DP.

    Canonne, Kamath & Steinke, "The Discrete Gaussian for Differential
    Privacy" (arXiv 2004.00010), Proposition 12: the infimum over alpha > 1 of
    exp((alpha - 1)(alpha rho - epsilon)) / (alpha - 1) * (1 - 1/alpha)^alpha,
    written out here on a fine grid, independently of OpenDP's code.
    """
    alpha = 1 + np.logspace(-4, 4, 400_001)
    log_delta = (
        (alpha - 1) * (alpha * rho - epsilon) - np.log(alpha - 1) + alpha * np.log1p(-1 / alpha)
    )
    return float(np.exp(log_delta.min()))


def _planted(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Codes with one strong dependence (b follows a) and one column on its own.

    Column ``a`` never takes its last declared value, as a level that the
    schema lists and the private rows happen not to hold.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 3, n)
    b = np.where(rng.random(n) < 0.85, a, rng.integers(0, 4, n))
    return pd.DataFrame({"0": a, "1": b, "2": rng.integers(0, 5, n)})


SIZES = {"0": 4, "1": 4, "2": 5}


@pytest.fixture(scope="module", params=["mst", "aim"])
def planted_run(request, tmp_path_factory):
    codes = _planted()
    spec = {
        "mechanism": request.param,
        "epsilon": 5.0,
        "delta": DELTA,
        "rows_per_unit": 1,
        "domain": SIZES,
        "params": DP_MECHANISM_DEFAULTS[request.param],
        "seed": 3,
        "n_scored": 6000,
    }
    out = sidecar.run_in_env(
        ENV,
        dp_backend.RUNNER,
        codes,
        spec,
        request.param,
        scratch_dir=tmp_path_factory.mktemp(f"planted_{request.param}"),
        report_name=dp_backend.REPORT_FILENAME,
    )
    return codes, out, out.attrs["report"]


def test_the_budget_is_the_largest_within_epsilon_and_delta(planted_run):
    _, _, report = planted_run
    rho = report["rho"]
    # The zCDP budget the mechanism ran at gives (5, 1e-9)-DP by the published
    # conversion, and one a hundredth larger no longer does.
    assert _delta_of(rho, 5.0) <= DELTA * (1 + 1e-6)
    assert _delta_of(rho * 1.01, 5.0) > DELTA
    assert math.isclose(report["epsilon_check"], 5.0, rel_tol=1e-6)


def test_both_samples_come_back_inside_the_public_domain(planted_run):
    codes, out, report = planted_run
    release = out[out[dp_backend.SET_COLUMN] == dp_backend.RELEASE]
    scored = out[out[dp_backend.SET_COLUMN] == dp_backend.SCORED]
    assert len(scored) == 6000
    # The release has the model's own estimate of the row count, not the real one.
    assert len(release) == int(report["model_total"])
    assert abs(len(release) - len(codes)) < 50
    for column, size in SIZES.items():
        # 0 .. size-1 are the declared values, size is OpenDP's "missing" cell.
        assert out[column].between(0, size).all()
    # The declared value no private row holds can be sampled (it is a key of
    # the table), but only as noise.
    assert (release["0"] == 3).mean() < 0.02


def test_the_planted_dependence_is_found(planted_run):
    codes, out, _ = planted_run
    scored = out[out[dp_backend.SET_COLUMN] == dp_backend.SCORED]
    real = (codes["0"] == codes["1"]).mean()
    assert real > 0.85
    assert abs((scored["0"] == scored["1"]).mean() - real) < 0.05
    # The column on its own stays on its own: its match rate with a is chance.
    assert abs((scored["0"] == scored["2"]).mean() - (codes["0"] == codes["2"]).mean()) < 0.05
    for column in SIZES:
        real_share = codes[column].value_counts(normalize=True)
        made_share = scored[column].value_counts(normalize=True)
        gap = real_share.subtract(made_share, fill_value=0).abs().sum() / 2
        assert gap < 0.05, column


#: Both mechanisms on the fixture, next to one ordinary generator.
OVERRIDES = {
    "generation": {
        "synthcity": {"names": ["bayesian_network"]},
        "hpo": {"enabled": False},
        "dp": {"enabled": True, "mechanisms": ["mst", "aim"], "epsilons": [1.0]},
    },
}


@pytest.fixture(scope="module")
def dp_run(tmp_path_factory):
    return run_full_pipeline(new_run(tmp_path_factory, "dp", overrides=OVERRIDES))


def test_scored_sets_look_like_every_other_models(dp_run):
    made = dp_run.synthetic()
    reference = made["bayesian_network__rep1"]
    for name in ("mst_eps1__rep1", "aim_eps1__rep1"):
        frame = made[name]
        assert list(frame.columns) == list(reference.columns)
        assert len(frame) == dp_run.cfg.generation.n_samples
        assert not frame.isna().any().any()
        assert list(frame.dtypes) == list(reference.dtypes), name


def test_release_and_privacy_record_are_written(dp_run):
    released = layout.released_dir(dp_run.generation_dir)
    for name in ("mst_eps1__rep1", "aim_eps1__rep1"):
        release = pd.read_csv(released / f"{name}.csv")
        privacy = json.loads((released / f"{name}{PRIVACY_RECORD_SUFFIX}").read_text())
        assert len(release) == privacy["release_rows"]
        # No derived flag in the release, and its missing values kept.
        assert not [c for c in release.columns if c.endswith("__missing")]
        assert privacy["epsilon"] == 1.0 and privacy["delta"] == DELTA
        assert privacy["privacy_unit"] == "patient" and privacy["max_rows_per_unit"] == 1
        assert privacy["end_to_end_guarantee"] is True and privacy["caveats"] == []
        assert _delta_of(privacy["rho"], 1.0) <= DELTA * (1 + 1e-6)
        tier, _ = sensitivity.classify("released", f"{name}{PRIVACY_RECORD_SUFFIX}")
        assert tier == sensitivity.AGGREGATE
        card = dp_run.evaluation_dir / "model_cards" / f"{name.split('__')[0]}.md"
        caveats = card.read_text(encoding="utf-8").split("## Caveats")[1]
        assert "formal guarantee, each with epsilon 1, delta 1e-09, per patient" in caveats
        assert "no differential privacy" not in caveats


def test_both_are_evaluated_and_ranked(dp_run):
    combined = dp_run.combined()
    for name in ("mst_eps1__rep1", "aim_eps1__rep1"):
        assert name in combined.index
        assert np.isfinite(combined.loc[name, ("__all__", "overall", "rank")])


def test_class_shares_are_checked_against_the_rows_the_dp_models_learn_from(dp_run):
    checks = pd.read_csv(dp_run.evaluation_dir / "checks.csv")
    details = checks[checks["check"] == "class_shares_match_train"].set_index("model")["detail"]
    for name in ("mst_eps1__rep1", "aim_eps1__rep1"):
        assert "at most 1 per patient" in details[name]
    assert "per patient" not in details["bayesian_network__rep1"]
    report = layout.report_path(dp_run.evaluation_dir).read_text(encoding="utf-8")
    assert "`mst_eps1`, `aim_eps1` use at most 1 row(s) per patient" in report
    assert "uses the shares these models learn from" in report
    cards = dp_run.evaluation_dir / "model_cards"
    assert "At most 1 row(s) per patient" in (cards / "mst_eps1.md").read_text(encoding="utf-8")
    assert "per patient were used" not in (cards / "bayesian_network.md").read_text(
        encoding="utf-8"
    )
