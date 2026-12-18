"""The DP runner's rule for dropping JAX's compiled programs (envs/opendp/run_opendp.py).

The runner runs in its own environment, so only its plain-Python rule is
loaded here; the mechanisms themselves are in tests/integration/test_dp_generators.py.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[2] / "envs" / "opendp" / "run_opendp.py"


def _runner():
    spec = importlib.util.spec_from_file_location("run_opendp", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_programs_are_dropped_at_half_the_kernel_limit_or_the_fixed_bound():
    runner = _runner()
    bound = runner.MappingBound()
    assert runner.MAX_MAPPINGS == 30_000
    # A low kernel limit: half of it is the lower of the two.
    assert not bound.due(20_000, 40_000) and bound.due(20_001, 40_000)
    # The common kernel limit of 65,530: the fixed bound is just below half of it.
    assert not bound.due(30_000, 65_530) and bound.due(30_001, 65_530)
    # A high kernel limit (the Linux GPU box): the fixed bound decides.
    assert not bound.due(30_000, 1_048_576)
    assert bound.due(30_001, 1_048_576)


def test_bound_moves_up_when_a_drop_frees_too_little():
    runner = _runner()
    bound = runner.MappingBound()
    bound.cleared(4_000)  # the usual case: nearly everything was compiled programs
    assert (bound.clears, bound.bound) == (1, 30_000)
    bound.cleared(40_000)  # mappings that are not compiled programs stay
    assert (bound.clears, bound.bound) == (2, 80_000)
    assert not bound.due(60_000, 1_048_576) and bound.due(80_001, 1_048_576)
    # The kernel's limit is never traded away.
    assert bound.due(40_000, 65_530)
