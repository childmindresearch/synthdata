"""Fit AIM or MST (OpenDP Library) on one table of integer codes and sample from the model.

Runs inside envs/opendp (its own environment, see pyproject.toml); called by
synthdata.generation.dp_backend, which writes the inputs and reads the
outputs. It imports nothing from synthdata.

    python run_opendp.py --train train.parquet --spec spec.json --out synthetic.parquet

spec.json keys: ``mechanism`` ("aim" or "mst"), ``epsilon``, ``delta``,
``rows_per_unit``, ``domain`` (``{column: number of values}``), ``params``
(arguments of ``dp.mbi.MST`` or ``dp.mbi.AIM``), ``seed`` and ``n_scored``.

The train table holds, per column, the codes ``0 .. n-1`` of its ``n`` public
values and the code ``n`` for a missing value. Every column's values are
handed to OpenDP as its ``keys``, so no key is discovered from the data and
the release is pure zCDP. A missing value becomes a null, which OpenDP keeps
as a cell of its own in every column; it comes back as the code ``n``.

Everything private is done by the library: the budget conversion
(``make_zCDP_to_approxDP``), the sensitivity for ``rows_per_unit`` rows per
privacy unit (``dp.unit_of(contributions=...)``), the measurements and their
composition. This script only converts the target (epsilon, delta) to the
zCDP budget the library takes, and draws two samples from the fitted model:
the release (``synthesize()``: as many rows as the model's own noisy estimate
of the row count) and the scored set (``n_scored`` rows, for evaluation).

OpenDP draws its noise from the operating system's secure random source,
which cannot be seeded, so two runs give different models. Only the sampling
from the fitted model follows ``seed``.

The output holds both samples, told apart by the column ``__set`` (0: the
release, 1: the scored set). ``report.json``, next to it, records the budget.
"""

import argparse
import importlib.metadata
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

SET_COLUMN = "__set"


def epsilon_of(dp, rho: float, delta: float) -> float:
    """The epsilon OpenDP's conversion gives rho-zCDP at ``delta``."""
    space = dp.atom_domain(T=float, nan=False), dp.absolute_distance(T=float)
    # A Gaussian of this scale on a sensitivity-1 query is exactly rho-zCDP.
    gaussian = dp.m.make_gaussian(*space, scale=1 / math.sqrt(2 * rho))
    return dp.c.make_fix_delta(dp.c.make_zCDP_to_approxDP(gaussian), delta).map(1.0)[0]


def rho_for(dp, epsilon: float, delta: float) -> float:
    """The largest zCDP budget whose (epsilon, delta) guarantee is within the target."""
    return dp.binary_search(lambda rho: epsilon_of(dp, rho, delta) <= epsilon, bounds=(1e-12, 1e4))


#: Check the process's memory mappings every this many model projections.
MAPPING_CHECK_EVERY = 50
#: Drop the compiled programs above this many mappings, whatever the kernel allows.
MAX_MAPPINGS = 30_000


def _mapping_count() -> tuple[int, int] | None:
    """``(memory mappings of this process, the kernel's limit)``, or None off Linux."""
    try:
        with open("/proc/self/maps", "rb") as fh:
            count = sum(1 for _ in fh)
        return count, int(Path("/proc/sys/vm/max_map_count").read_text())
    except (OSError, ValueError):
        return None


class MappingBound:
    """When to drop the compiled programs, from the process's mapping count.

    Two limits: half the kernel's ``vm.max_map_count``, which must never be
    passed (the process dies there), and ``bound``, which keeps the memory the
    compiled programs hold in check on a machine whose kernel limit is far
    away. ``bound`` starts at ``MAX_MAPPINGS`` and moves up when dropping the
    programs leaves the count above half of it: mappings that are not compiled
    programs (arrays, libraries) would otherwise trigger a drop at every
    check, and the fit would compile every program again and again.
    """

    def __init__(self, bound: int = MAX_MAPPINGS):
        self.bound = bound
        self.clears = 0

    def due(self, count: int, kernel_limit: int) -> bool:
        """Whether to drop the compiled programs at this count."""
        return count > min(kernel_limit // 2, self.bound)

    def cleared(self, count_after: int) -> None:
        """Record a drop and the count it left behind."""
        self.clears += 1
        if count_after > self.bound // 2:
            self.bound = 2 * count_after


def keep_compiled_programs_bounded() -> MappingBound:
    """Drop JAX's compiled programs before their memory mappings get out of hand.

    mbi compiles a small program for every marginal it projects, and MST and
    AIM project every pair of columns. Each compiled program holds a few
    memory mappings, and a Linux process may hold ``vm.max_map_count`` of them
    (65,530 on many systems): at 60 columns a fit stopped with "LLVM
    compilation error: Cannot allocate memory" with most of the RAM free.
    The programs also hold memory: with a kernel limit of 1,048,576 a
    120-column fit grew to 97 GB of RAM, and peaked at 16 GB in the same
    time once the programs were dropped above 30,000 mappings
    (docs/verification.md, row "mst, aim"). Dropping the compiled programs
    only makes JAX compile them again; it changes no number. When it is done
    is :class:`MappingBound`'s rule; the returned object counts the drops.
    """
    import jax
    from mbi import MarkovRandomField

    project = MarkovRandomField.project
    calls = [0]
    bound = MappingBound()

    def bounded(self, *args, **kwargs):
        calls[0] += 1
        if calls[0] % MAPPING_CHECK_EVERY == 0:
            counted = _mapping_count()
            if counted is not None and bound.due(*counted):
                jax.clear_caches()
                after = _mapping_count()
                bound.cleared(after[0] if after is not None else 0)
        return project(self, *args, **kwargs)

    MarkovRandomField.project = bounded
    return bound


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.spec, encoding="utf-8") as fh:
        spec = json.load(fh)

    import jax

    # mbi warns that float32 can stall estimation on large tables.
    jax.config.update("jax_enable_x64", True)
    # mbi compiles many small programs; it advises against caching them on disk.
    jax.config.update("jax_enable_compilation_cache", False)
    import opendp.prelude as dp
    import polars as pl

    # AIM, MST and the contingency table are "contrib" features of OpenDP:
    # implemented and tested, not yet through its proof-vetting process.
    dp.enable_features("contrib")
    mapping_bound = keep_compiled_programs_bounded()

    columns = list(spec["domain"])
    sizes = {c: int(spec["domain"][c]) for c in columns}
    train = pl.read_parquet(args.train).select(
        pl.when(pl.col(c) >= sizes[c]).then(None).otherwise(pl.col(c)).cast(pl.Int32).alias(c)
        for c in columns
    )
    keys = {c: list(range(sizes[c])) for c in columns}

    rho = rho_for(dp, float(spec["epsilon"]), float(spec["delta"]))
    algorithms = {"mst": dp.mbi.MST, "aim": dp.mbi.AIM}
    if spec["mechanism"] not in algorithms:
        raise ValueError(f"unknown mechanism {spec['mechanism']!r}")
    algorithm = algorithms[spec["mechanism"]](**spec["params"])

    started = time.monotonic()
    context = dp.Context.compositor(
        data=train.lazy(),
        privacy_unit=dp.unit_of(contributions=int(spec["rows_per_unit"])),
        privacy_loss=dp.loss_of(rho=rho),
        split_evenly_over=1,
    )
    table = context.query().contingency_table(keys=keys, algorithm=algorithm).release()
    fit_seconds = time.monotonic() - started

    np.random.seed(int(spec["seed"]))
    parts = []
    for which, rows in enumerate((None, int(spec["n_scored"]))):
        sample = table.synthesize(rows=rows).to_pandas()
        part = pd.DataFrame(
            {c: sample[c].fillna(sizes[c]).to_numpy().astype("int64") for c in columns}
        )
        part[SET_COLUMN] = which
        parts.append(part)
    pd.concat(parts, ignore_index=True).to_parquet(args.out, index=False)

    report = {
        "opendp": importlib.metadata.version("opendp"),
        "mbi": importlib.metadata.version("mbi"),
        "rho": rho,
        "epsilon_check": epsilon_of(dp, rho, float(spec["delta"])),
        "model_total": float(table.model.total),
        "model_cliques": sum(len(clique) > 1 for clique in table.model.cliques),
        "fit_seconds": round(fit_seconds, 1),
        "compiled_program_drops": mapping_bound.clears,
    }
    Path(args.out).with_name("report.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
