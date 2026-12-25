#!/usr/bin/env python
"""CLI: evaluate synthetic data with synthcity + SynthEval + custom (log
disparity / fork-only fairness) metrics, combined into a single ranked table.

Evaluates the most recent experiment started by `synthdata-generate` unless
``--experiment-id`` is given to target a specific past one (see
:mod:`synthdata.experiment`).

Usage:
    synthdata-evaluate --config configs/config_hepatitis.yaml [--plot] [--experiment-id ID] [--dataset-version v2]

Requires generated synthetic data (run `synthdata-generate` first).
"""

import argparse
from pathlib import Path

import pandas as pd

from synthdata.config import load_config
from synthdata.data import load_dataset, load_imputed_splits, read_like
from synthdata.evaluation import run_evaluation
from synthdata.evaluation.combine import simple_rank_summary
from synthdata.evaluation.tstr import tstr_xgb_params
from synthdata.experiment import load_experiment
from synthdata.sensitivity import write_index_safely
from synthdata.utils import (
    get_logger,
    one_archive_run,
    set_global_seed,
    split_replicate_name,
    superseded_folders,
)

logger = get_logger("run_evaluation")


def _load_synthetic_datasets(cfg, reference) -> dict:
    """The synthetic sets of the latest generation run (see ``generation.record``)."""
    from synthdata.generation.hpo import default_best_params_path, untuned_fallbacks
    from synthdata.generation.record import current_csvs

    output_dir = Path(cfg.generation.output_dir)
    # A tuned model whose search found no passing trial repeats its untuned
    # one; sets an earlier version saved for it are not evaluated.
    fallbacks = untuned_fallbacks(
        cfg.generation.hpo.best_params_path or default_best_params_path(output_dir)
    )
    datasets = {}
    for path in current_csvs(output_dir):
        if split_replicate_name(path.stem)[0] in fallbacks:
            logger.info("skipping %s: no HPO trial passed, it repeats the untuned model", path.name)
            continue
        try:
            df = read_like(path, reference)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        if df.empty:
            # Scoring it would only fail every metric in turn.
            logger.error(
                "skipping %s: it has no rows; rerun the generate stage to refit it", path.name
            )
            continue
        datasets[path.stem] = df
    return datasets


@one_archive_run
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate synthetic data with synthcity + SynthEval + custom fairness metrics."
    )
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save rank trade-off + log-disparity plots after evaluation.",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Evaluate a specific past experiment instead of the most recent one "
        "(overrides experiment.id).",
    )
    parser.add_argument(
        "--dataset-version",
        default=None,
        help="Override data.version and select that version's artifact lineage.",
    )
    parser.add_argument(
        "--strict-checks",
        action="store_true",
        help="Exit with an error if any output check warns (see checks.csv).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.experiment_id:
        cfg.experiment.id = args.experiment_id
    if args.dataset_version:
        cfg.data.version = args.dataset_version
    set_global_seed(cfg.seed)

    dataset = load_dataset(cfg)
    dataset = load_imputed_splits(dataset)
    if dataset.train_imputed_df is None:
        raise SystemExit("No imputed data found. Run `synthdata-impute --config <path>` first.")

    experiment = load_experiment(cfg)
    cfg.generation.output_dir = str(experiment.generation_dir)
    cfg.evaluation.output_dir = str(experiment.evaluation_dir)
    cfg.plots.output_dir = str(experiment.plots_dir)

    # Before any CSV is read: synthetic data made from another split or
    # imputation must not be scored against this holdout.
    from synthdata.generation.record import check_data

    check_data(dataset, cfg.generation.output_dir)
    synthetic_datasets = _load_synthetic_datasets(cfg, dataset.full_df)
    from synthdata.evaluation.external import (
        ExternalDatasetError,
        load_external_datasets,
        recorded_sources,
    )
    from synthdata.evaluation.sizes import EXTERNAL
    from synthdata.generation.record import read_record

    record = read_record(cfg.generation.output_dir)
    recorded_rows = ((record or {}).get("settings") or {}).get(
        "n_samples", cfg.generation.n_samples
    )
    if record is not None and "settings" in record and recorded_rows != cfg.generation.n_samples:
        # The reference size every dataset is scored on, and the baselines'
        # size, come from this key: with another value than the experiment
        # was generated with, its own datasets would be cut or left short.
        raise SystemExit(
            f"generation.n_samples is {cfg.generation.n_samples!r} in this config, but experiment "
            f"{experiment.id!r} was generated with {recorded_rows!r}. Evaluate it with the value "
            "it was generated with (it sets the number of rows every dataset is scored on)."
        )
    sources = recorded_sources(synthetic_datasets, record)
    try:
        external, external_info = load_external_datasets(
            cfg.evaluation.external_datasets,
            dataset.full_df,
            list(dataset.train_imputed_df.columns),
            set(synthetic_datasets),
            dataset.encoded_ordinal_orders,
        )
    except ExternalDatasetError as exc:
        raise SystemExit(str(exc)) from exc
    synthetic_datasets.update(external)
    sources.update(dict.fromkeys(external, EXTERNAL))
    if not synthetic_datasets:
        raise SystemExit(
            f"No synthetic datasets found in {cfg.generation.output_dir}. "
            "Run `synthdata-generate --config <path>` first, or name files made elsewhere in "
            "evaluation.external_datasets."
        )

    combined, extras = run_evaluation(
        cfg, dataset, synthetic_datasets, experiment=experiment, sources=sources
    )
    logger.info(
        "Combined evaluation summary (ranked, higher=better):\n%s",
        simple_rank_summary(combined).to_string(),
    )

    if args.plot:
        from synthdata.plotting.evaluation_plots import (
            save_log_disparity_plots,
            save_metric_overview_plots,
            save_rank_tradeoff_plots,
            save_top_features_plot,
        )

        save_rank_tradeoff_plots(cfg, combined, cfg.plots.output_dir)
        save_metric_overview_plots(
            cfg, combined, combined.attrs.get("metric_directions"), cfg.plots.output_dir
        )
        save_top_features_plot(cfg, cfg.evaluation.output_dir, cfg.plots.output_dir)
        save_log_disparity_plots(extras["log_disparity_reports"], cfg.plots.output_dir)
        # Native per-model SynthEval plots (SE_*.png) are produced as a side effect of
        # run_evaluation()'s syntheval benchmark pass above (via enable_syntheval_plots),
        # so no separate/redundant recomputation pass is needed here.

        if cfg.evaluation.generate_report:
            # The report was already written once inside run_evaluation(), but it
            # embeds plots that only exist *after* the plotting calls above --
            # re-save it now (cheap: re-renders markdown from computed results).
            from synthdata.evaluation.report import save_evaluation_report

            report_path = save_evaluation_report(cfg, dataset, combined, extras, experiment)
            extras["report_path"] = str(report_path)

    if "report_path" in extras:
        logger.info("Evaluation report written to %s", extras["report_path"])

    experiment.record(
        "evaluation",
        artifacts={
            "evaluation_dir": str(experiment.evaluation_dir),
            "combined_table": str(Path(cfg.evaluation.output_dir) / "combined_evaluation.csv"),
            "artifact_manifest": extras["artifact_manifest"],
            **({"report": extras["report_path"]} if "report_path" in extras else {}),
            # Where the outputs of an earlier evaluation of this experiment went.
            "superseded": sorted(
                {
                    str(folder)
                    for root in (experiment.evaluation_dir, experiment.plots_dir)
                    for folder in superseded_folders(root)
                }
            ),
        },
        n_models=len(synthetic_datasets),
        external_datasets=external_info,
        xgboost_params=tstr_xgb_params(cfg.evaluation.xgboost_params),
    )

    write_index_safely(cfg, experiment, dataset.data_dir)
    logger.info("Done. Combined table saved under %s", cfg.evaluation.output_dir)

    checks = extras.get("checks")
    if args.strict_checks and checks is not None and (checks["status"] == "warn").any():
        raise SystemExit(
            f"{int((checks['status'] == 'warn').sum())} output check(s) warned; see "
            f"{Path(cfg.evaluation.output_dir) / 'checks.csv'}."
        )


if __name__ == "__main__":
    main()
