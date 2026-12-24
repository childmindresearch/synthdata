#!/usr/bin/env python
"""CLI: generate synthetic data with the models in ``generation.models``, with
optional Optuna hyperparameter optimization.

Every run is tracked as a new, timestamped "experiment" (see
:mod:`synthdata.experiment`); pass ``--tag`` to label it or ``--experiment-id``
to resume/extend a specific past one. `synthdata-evaluate`/`synthdata-plot`
automatically pick up the most recent experiment unless told otherwise.

Usage:
    synthdata-generate --config configs/config_hepatitis.yaml [--plot] [--tag baseline] [--dataset-version v2]

Requires imputed data (run `synthdata-impute` first). Models that need an
environment of their own get it installed on first use (see `synthdata-setup`).
"""

import argparse
from pathlib import Path

from synthdata import layout
from synthdata.config import NO_GENERATOR_MESSAGE, load_config
from synthdata.data import load_dataset, load_imputed_splits
from synthdata.evaluation.tstr import tstr_xgb_params
from synthdata.experiment import start_experiment
from synthdata.generation import run_generation
from synthdata.generation.env_preflight import EnvPreflightError, run_preflight
from synthdata.generation.pipeline import FAILURES_FILE, needs_imputed_data, read_failures
from synthdata.generation.record import record_path
from synthdata.sensitivity import write_index_safely
from synthdata.utils import get_logger, one_archive_run, set_global_seed, superseded_folders

logger = get_logger("run_generation")


@one_archive_run
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic data with the configured models, with optional Optuna HPO."
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save real-vs-synthetic + HPO plots inline as models complete.",
    )
    parser.add_argument(
        "--tag", default=None, help="Freeform label for this experiment (overrides experiment.tag)."
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Resume/extend a specific past experiment instead of starting a new one "
        "(overrides experiment.id).",
    )
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="Override data.version for this artifact lineage (e.g. 'v2', '2024-06-01').",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not cfg.generation.enabled_generators():
        raise SystemExit(NO_GENERATOR_MESSAGE.format(path=cfg.config_path))
    if args.tag:
        cfg.experiment.tag = args.tag
    if args.experiment_id:
        cfg.experiment.id = args.experiment_id
    if args.dataset_version:
        cfg.data.version = args.dataset_version
    set_global_seed(cfg.seed)

    dataset = load_dataset(cfg)
    dataset = load_imputed_splits(dataset)
    if dataset.train_imputed_df is None and needs_imputed_data(cfg.generation):
        raise SystemExit("No imputed data found. Run `synthdata-impute --config <path>` first.")
    # Before the experiment folder exists, so a missing piece leaves nothing behind.
    try:
        run_preflight(cfg, log=logger.info, command="synthdata-generate")
    except EnvPreflightError as exc:
        raise SystemExit(f"synthdata-generate: {exc}") from None

    experiment = start_experiment(cfg)
    # Nest this run's artifacts under the experiment id (also relocates HPO
    # storage/best-params-cache defaults, which derive from output_dir).
    cfg.generation.output_dir = str(experiment.generation_dir)
    cfg.plots.output_dir = str(experiment.plots_dir)

    plot_callback = None
    if args.plot:
        from synthdata.plotting.generation_plots import save_model_comparison

        def plot_callback(name, df, extra):  # noqa: ARG001 - extra unused, kept for interface symmetry
            save_model_comparison(cfg, dataset, name, df, cfg.plots.output_dir)

    synthetic_datasets = run_generation(
        cfg, dataset, plot_callback=plot_callback, experiment=experiment
    )

    if args.plot:
        from synthdata.plotting.generation_plots import save_generation_plots, save_hpo_plots

        # Models loaded from a cache (a resumed run) were not plotted above;
        # draw the ones whose figure is missing.
        figures = Path(cfg.plots.output_dir) / "generation"
        unplotted = {
            name: df
            for name, df in synthetic_datasets.items()
            if not (figures / f"{name}.{cfg.plots.formats[0]}").exists()
        }
        if unplotted:
            save_generation_plots(cfg, dataset, unplotted, cfg.plots.output_dir)
        save_hpo_plots(cfg, cfg.plots.output_dir)

    failures = read_failures(cfg.generation.output_dir)
    experiment.record(
        "generation",
        artifacts={
            "synthetic_data_dir": str(experiment.generation_dir),
            "released_dir": str(experiment.released_dir),
            "generation_record": str(record_path(experiment.generation_dir)),
            "models": sorted(synthetic_datasets),
            "failed_models": sorted(failures),
            # Where this run moved what it replaced (sets fitted again, an
            # earlier run's failures list, figures drawn again).
            "superseded": sorted(
                {
                    str(folder)
                    for root in (experiment.generation_dir, experiment.plots_dir)
                    for folder in superseded_folders(root)
                }
            ),
        },
        n_models=len(synthetic_datasets),
        **(
            {"xgboost_params": tstr_xgb_params(cfg.evaluation.xgboost_params)}
            if cfg.generation.hpo.enabled
            else {}
        ),
    )
    write_index_safely(cfg, experiment, dataset.data_dir)
    released = experiment.released_dir.relative_to(layout.archive_root(experiment.generation_dir))
    sets_archived = any(
        (folder / released).is_dir() for folder in superseded_folders(experiment.generation_dir)
    )
    if experiment.report_path.exists() and sets_archived:
        # A set was fitted again or dropped: its shareable copy is in the archive.
        logger.warning(
            "%s is the report of the evaluation before this generation run: it describes the "
            "earlier sets, and links to files this run archived no longer open. Run "
            "`synthdata-evaluate` for a report of the current sets.",
            experiment.report_path,
        )
    if not synthetic_datasets:
        raise SystemExit(
            f"No synthetic dataset was generated; see {FAILURES_FILE} and the log for the errors."
        )

    logger.info(
        "Generated/loaded %d synthetic datasets under %s",
        len(synthetic_datasets),
        cfg.generation.output_dir,
    )
    logger.info(
        "Experiment id: %s (pass --experiment-id %s to `synthdata-evaluate`/`synthdata-plot` "
        "to target it explicitly, otherwise it is used automatically as the latest experiment).",
        experiment.id,
        experiment.id,
    )


if __name__ == "__main__":
    main()
