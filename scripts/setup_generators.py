#!/usr/bin/env python
"""CLI: get models ready to run, and show which ones there are.

``synthdata-run`` and ``synthdata-generate`` install what their models need by
themselves. Run this first to have the downloads (several GB) done ahead of a
run, or when the machine that runs the models has no internet access.

For every chosen model it fetches missing submodules, installs the separate
environment if the model has one, checks that its packages import, and
downloads pretrained weights. It can be run again at any time: what is in
place is left alone.

Usage:
    synthdata-setup --config configs/config_sim.yaml   # the models of a config
    synthdata-setup --models tabpfn cdtd               # these models
    synthdata-setup --all                              # every model
    synthdata-setup --all --check                      # report only, install nothing
    synthdata-setup --list                             # the models and their names
"""

import argparse
import sys

from synthdata.config import GENERATOR_MODELS, GenerationConfig, load_config, select_models
from synthdata.generation.env_preflight import EnvPreflightError, check_generators
from synthdata.generation.registry import GENERATORS


def model_table() -> str:
    """The models ``generation.models`` accepts, one line each."""
    defaults = GenerationConfig()
    generators = {g.section: g for g in GENERATORS}
    rows = [("MODEL", "ENVIRONMENT", "TUNED", "DESCRIPTION")]
    for name, info in GENERATOR_MODELS.items():
        generator = generators[info.section]
        env = generator.environment(defaults)
        tuned = "yes" if generator.has_search(defaults, name) else "no"
        rows.append((name, env.env_dir if env else "main", tuned, info.description))
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    return "\n".join(
        "  ".join([*(cell.ljust(w) for cell, w in zip(row, widths, strict=False)), row[3]])
        for row in rows
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Install what the generators need, before a run.")
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--config", help="Set up the models this YAML config turns on.")
    chosen.add_argument("--models", nargs="+", metavar="MODEL", help="Set up these models.")
    chosen.add_argument("--all", action="store_true", help="Set up every model.")
    chosen.add_argument("--list", action="store_true", help="List the models and exit.")
    parser.add_argument(
        "--check", action="store_true", help="Only report what is missing; install nothing."
    )
    args = parser.parse_args(argv)

    if args.list:
        print(model_table())
        return
    if args.config:
        generation = load_config(args.config).generation
    else:
        generation = GenerationConfig()
        try:
            select_models(generation, args.models or list(GENERATOR_MODELS))
        except ValueError as exc:
            sys.exit(f"synthdata-setup: {exc}")
    try:
        ready = check_generators(
            generation,
            sync=not args.check,
            download=not args.check,
            log=lambda line: print(line, flush=True),
        )
    except EnvPreflightError as exc:
        sys.exit(f"synthdata-setup: {exc}")
    print("All models are ready." if ready else "No model is turned on; nothing to set up.")


if __name__ == "__main__":
    main()
