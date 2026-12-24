#!/usr/bin/env python
"""CLI: load a dataset and fill its missing values with ``imputation.method``.

Usage:
    synthdata-impute --config configs/config_hepatitis.yaml [--plot] [--dataset-version v2]
"""

import argparse

from synthdata.config import load_config
from synthdata.data import load_dataset
from synthdata.data_readiness import save_readiness_report
from synthdata.experiment import dataset_plots_dir
from synthdata.imputation import run_imputation, save_validation_report
from synthdata.missing_blocks import save_blocks_report
from synthdata.sensitivity import write_index_safely
from synthdata.utils import get_logger, one_archive_run, set_global_seed

logger = get_logger("run_imputation")


@one_archive_run
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load a dataset and fill its missing values (imputation.method)."
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument("--plot", action="store_true", help="Also save data + imputation QA plots.")
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="Override data.version from the config (e.g. 'v2', '2024-06-01'). "
        "Cached raw/imputed/split CSVs are nested under data_dir/<version>/, "
        "and every downstream experiment manifest records which version was used.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset_version:
        cfg.data.version = args.dataset_version
    set_global_seed(cfg.seed)

    dataset = load_dataset(cfg)
    # Advisory only: columns likely to be hard to model, on the train split.
    save_readiness_report(cfg, dataset)
    if cfg.imputation.enabled:
        # Advisory: columns missing together and what kind of gap each looks like.
        save_blocks_report(cfg, dataset)
    dataset = run_imputation(cfg, dataset)

    validation_df = None
    if cfg.imputation.enabled:
        validation_df = save_validation_report(cfg, dataset)

    if args.plot:
        from synthdata.plotting.data_plots import save_data_plots
        from synthdata.plotting.imputation_plots import save_imputation_plots

        plots_dir = dataset_plots_dir(cfg)
        save_data_plots(dataset, plots_dir, cfg.plots.dpi, cfg.plots.formats)
        if cfg.imputation.enabled and validation_df is not None:
            save_imputation_plots(cfg, dataset, validation_df, plots_dir)

    write_index_safely(cfg, data_dir=dataset.data_dir)
    logger.info(
        "Done. Imputed data cached under %s (dataset version=%s)",
        dataset.paths()["full_imputed"].parent,
        dataset.version or "unversioned",
    )


if __name__ == "__main__":
    main()
