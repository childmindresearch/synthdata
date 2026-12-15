"""Fit AIM or MST on one table of integer codes and sample from the fitted model.

Runs inside envs/privatepgm (its own environment, see pyproject.toml); called
by synthdata.generation.dp_backend, which writes the inputs and reads the
outputs. It imports nothing from synthdata. The mechanisms are the authors'
``mechanisms/aim.py`` and ``mechanisms/mst.py`` of private-pgm
(``spec["source_dir"]``, the submodules/private-pgm checkout).

    python run_privatepgm.py --train train.parquet --spec spec.json --out synthetic.parquet

spec.json keys: ``source_dir``, ``mechanism`` ("aim" or "mst"), ``epsilon``,
``delta``, ``rows_per_unit``, ``domain`` (``{column: number of codes}``),
``aim_params``, ``seed`` and ``n_scored``.

What this script adds to the authors' code, and why:

* Privacy unit. The mechanisms give rho-zCDP for tables that differ in one
  row. A table in which one unit (a patient) holds up to k rows then gets
  k-squared times rho for that unit (group privacy of zCDP, Bun & Steinke
  2016, Proposition 1.9). So for a target (epsilon, delta) per unit the
  mechanism is run at the row-level epsilon whose rho is rho(epsilon, delta)
  divided by k squared, found with the authors' ``cdp2adp`` conversions.
* Two samples from one fit. ``mst.MST`` returns one synthetic table, not the
  model, so its body is repeated here line for line (:func:`fit_mst`) to keep
  the model. The first sample is drawn exactly as ``mst.MST`` draws it (the
  model's own noisy estimate of the row count); tests/reference compares the
  two on one seed. The second has ``n_scored`` rows, for evaluation.
* Seeding. The mechanisms draw from NumPy's global generator, seeded here.

The output holds both samples, told apart by the column ``__set`` (0: the
release, 1: the scored set). ``report.json``, next to it, records the budget.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SET_COLUMN = "__set"


def row_level_epsilon(epsilon: float, delta: float, rows_per_unit: int, cdp_rho, cdp_eps) -> dict:
    """The epsilon to run a row-level mechanism at for (epsilon, delta) per unit of k rows."""
    rho_unit = cdp_rho(epsilon, delta)
    if rows_per_unit == 1:
        return {"rho_unit": rho_unit, "rho_row": rho_unit, "epsilon_row": epsilon}
    rho_row = rho_unit / rows_per_unit**2
    # cdp_eps gives the smallest epsilon that rho_row-zCDP implies at this
    # delta. The mechanism turns its epsilon back into a rho by bisection, so
    # the epsilon is shaved a little to keep that rho at or under rho_row.
    epsilon_row = cdp_eps(rho_row, delta) * (1 - 1e-9)
    if cdp_rho(epsilon_row, delta) > rho_row:
        raise RuntimeError("row-level budget conversion overshot; lower epsilon_row by hand")
    return {"rho_unit": rho_unit, "rho_row": rho_row, "epsilon_row": float(epsilon_row)}


def fit_mst(mst, data, epsilon: float, delta: float):
    """The body of ``mst.MST`` up to the fitted model; returns it with the decompression."""
    rho = mst.cdp_rho(epsilon, delta)
    sigma = np.sqrt(3 / (2 * rho))
    cliques = [(col,) for col in data.domain]
    log1 = mst.measure(data, cliques, sigma)
    data, log1, undo_compress_fn = mst.compress_domain(data, log1)
    cliques = mst.select(data, rho / 3.0, log1)
    log2 = mst.measure(data, cliques, sigma)
    est = mst.estimation.MirrorDescent().estimate(data.domain, log1 + log2, iters=10000)
    return est, undo_compress_fn, cliques


def aim_workload(domain, degree: int, max_cells: int, num_marginals: int | None) -> list:
    """The workload ``aim.py`` builds under ``__main__``: all marginals of ``degree`` columns."""
    workload = list(itertools.combinations(domain, degree))
    workload = [cl for cl in workload if domain.size(cl) <= max_cells]
    if num_marginals is not None and num_marginals < len(workload):
        workload = [
            workload[i] for i in np.random.choice(len(workload), num_marginals, replace=False)
        ]
    return [(cl, 1.0) for cl in workload]


def frame_of(dataset, columns: list) -> pd.DataFrame:
    return pd.DataFrame(dataset.to_dict(), columns=columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.spec, encoding="utf-8") as fh:
        spec = json.load(fh)
    sys.path.insert(0, str(Path(spec["source_dir"]) / "mechanisms"))

    import jax

    # mbi warns that float32 can stall estimation on large tables.
    jax.config.update("jax_enable_x64", True)
    import cdp2adp
    from mbi import Dataset, Domain

    train = pd.read_parquet(args.train)
    columns = list(spec["domain"])
    domain = Domain.fromdict({c: int(spec["domain"][c]) for c in columns})
    data = Dataset({c: train[c].to_numpy().astype(int) for c in columns}, domain)

    budget = row_level_epsilon(
        spec["epsilon"], spec["delta"], int(spec["rows_per_unit"]), cdp2adp.cdp_rho, cdp2adp.cdp_eps
    )
    seed, n_scored = int(spec["seed"]), int(spec["n_scored"])
    np.random.seed(seed)
    started = time.monotonic()
    report = {"mbi": getattr(sys.modules["mbi"], "__version__", None), **budget}

    if spec["mechanism"] == "mst":
        import mst

        model, undo_compress, cliques = fit_mst(mst, data, budget["epsilon_row"], spec["delta"])
        release = undo_compress(model.synthetic_data())
        scored = undo_compress(model.synthetic_data(rows=n_scored))
        report["measured_pairs"] = len(cliques)
    elif spec["mechanism"] == "aim":
        import aim

        params = dict(spec["aim_params"])
        workload = aim_workload(
            domain,
            int(params.pop("degree", 2)),
            int(params.pop("max_cells", 10000)),
            params.pop("num_marginals", None),
        )
        mech = aim.AIM(budget["epsilon_row"], spec["delta"], **params)
        model, release = mech.run(data, workload)
        scored = model.synthetic_data(rows=n_scored)
        report["workload_marginals"] = len(workload)
        report["model_cliques"] = len(model.cliques)
    else:
        raise ValueError(f"unknown mechanism {spec['mechanism']!r}")

    report["model_total"] = float(model.total)
    report["fit_seconds"] = round(time.monotonic() - started, 1)
    parts = []
    for which, sample in enumerate((release, scored)):
        part = frame_of(sample, columns)
        part[SET_COLUMN] = which
        parts.append(part)
    pd.concat(parts, ignore_index=True).astype("int64").to_parquet(args.out, index=False)
    Path(args.out).with_name("report.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
