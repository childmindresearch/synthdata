#!/usr/bin/env python
"""CLI: copy the outputs that may leave the data environment into one folder.

Every output file has a sensitivity tier (see synthdata.sensitivity and
``sensitivity_index.csv``). This copies the files of the latest experiment (or
``--experiment-id``) at or below ``--max-tier`` to ``--dest``, laid out as
``<dest>/<area>/<file>``, with its own ``sensitivity_index.csv``. ``report.md``
and the model cards are rewritten so that a figure or link whose file stayed
behind reads as plain text: at the default tier that is the report without its
plots. Caches, checkpoints and locks are left behind. Real and synthetic rows
are never copied; the synthetic data to share is in ``released/``.

Nothing is changed in the output folders (``--list`` rewrites
``sensitivity_index.csv``). A file left by a version that did not suppress
small counts is treated as ``real-detail`` and stays behind until its stage is
run again. The tiers describe kinds of file,
not a scan of their content, and small counts are suppressed one cell at a
time: check the export folder against your data environment's output rules
before it leaves.

Usage:
    synthdata-export --config configs/config_diabetes.yaml --dest /path/to/export
                     [--max-tier no-data|aggregate|real-detail] [--experiment-id ID]
                     [--dataset-version VERSION] [--list]
"""

import argparse

from synthdata import sensitivity
from synthdata.config import load_config
from synthdata.experiment import existing_experiment_id, load_experiment
from synthdata.utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument(
        "--dest",
        default=None,
        help="Empty or new folder to copy into, outside the data and output folders.",
    )
    parser.add_argument(
        "--max-tier",
        default=sensitivity.AGGREGATE,
        choices=sensitivity.EXPORTABLE_TIERS,
        help="Most sensitive tier to copy (default: aggregate). real-detail files quote "
        "real values and need a person's review before they leave.",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Export a specific past experiment instead of the most recent one.",
    )
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="Override data.version and select that version's artifact lineage.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print every file with its tier and copy nothing (also rewrites the index).",
    )
    args = parser.parse_args()
    if not args.list and not args.dest:
        parser.error("--dest is required unless --list is given")

    cfg = load_config(args.config)
    if args.experiment_id:
        cfg.experiment.id = args.experiment_id
    if args.dataset_version:
        cfg.data.version = args.dataset_version

    data_dir = sensitivity.data_folder(cfg)
    experiment = None
    if existing_experiment_id(cfg) is not None:
        experiment = load_experiment(cfg, read_only=True)
    elif args.experiment_id:
        raise SystemExit(f"No experiment {args.experiment_id!r} found for this config.")
    else:
        logger.warning(
            "No experiment found: only the data, imputation, dataset-plot and log folders "
            "are covered. Run `synthdata-generate` and `synthdata-evaluate` for the rest."
        )

    if args.list:
        index_path = sensitivity.write_index(cfg, experiment, data_dir)
        index = sensitivity.build_index(sensitivity.area_folders(cfg, experiment, data_dir))
        print(index[["tier", "area", "file", "holds"]].to_string(index=False))
        print(f"\nIndex written to {index_path}")
        return

    copied = sensitivity.export(cfg, experiment, args.dest, args.max_tier, data_dir)
    print(
        f"Copied {len(copied)} file(s) up to tier '{args.max_tier}' to {args.dest}. "
        "Check them against your data environment's output rules before they leave."
    )


if __name__ == "__main__":
    main()
