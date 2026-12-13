"""Orchestrates the evaluation stage: synthcity + SynthEval + custom (log
disparity / fork-only fairness) evaluators, combined into one ranked table.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from synthdata import layout
from synthdata.config import Config
from synthdata.data import Dataset, in_reference_dtypes, in_reference_order
from synthdata.evaluation import (
    artifacts,
    baselines,
    checks,
    combine,
    custom_eval,
    fairness_gaps,
    primary,
    report,
    synthcity_eval,
    syntheval_eval,
)
from synthdata.utils import (
    SUPERSEDED_DIRNAME,
    archive_superseded,
    ensure_dir,
    get_logger,
    replicate_name,
    start_archive_run,
)

logger = get_logger(__name__)


def select_models(
    cfg: Config, synthetic_datasets: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Restrict to cfg.evaluation.models if set, else evaluate everything generated."""
    if not cfg.evaluation.models:
        return synthetic_datasets
    missing = [m for m in cfg.evaluation.models if m not in synthetic_datasets]
    if missing:
        logger.warning(
            "Requested evaluation models not found among generated datasets: %s", missing
        )
    return {k: v for k, v in synthetic_datasets.items() if k in cfg.evaluation.models}


#: Caches in the evaluation folder that a rerun reads again (SynthEval's
#: per-model checkpoints, valid only for the same data, preset and seed): the
#: archive gets a copy, the originals stay usable.
_REUSED_FOLDERS = ("syntheval_benchmark",)
#: Scratch of the evaluators, never read as a result.
_SCRATCH_FOLDERS = ("synthcity_workspace",)
#: SynthEval's own figures, drawn only when a model's checkpoint is computed.
_REUSED_PLOT_FOLDERS = ("syntheval_plots",)


def archive_previous_evaluation(
    output_dir: Path, plots_dir: Path | None = None, evaluated: set[str] | None = None
) -> list[Path]:
    """Move what an earlier evaluation left in ``output_dir`` to ``superseded/<UTC time>/``.

    An evaluation writes its report, tables, model cards and plot artifacts
    into one folder per experiment, so a second evaluation of the experiment
    (after more models were generated, a setting changed, or a new synthdata
    version) would overwrite the first one's files, and a table it no longer
    writes would be read next to the new results as if it belonged to them.
    The earlier outputs are evidence of what was reported then: they are
    moved, whole, before this evaluation writes anything, so the folder holds
    this evaluation's files only. The figures under ``plots_dir/evaluation``
    go the same way. Checkpoints this run may still read are copied
    (:data:`_REUSED_FOLDERS`), and so are SynthEval's own figures of the sets
    in ``evaluated`` (all of them when not given); those of a set this
    evaluation does not score are moved. Returns the archive folders (empty
    on a first evaluation).
    """
    reason = "outputs of an earlier evaluation of this experiment; evaluation ran again"
    kept_in_place = {SUPERSEDED_DIRNAME, *_REUSED_FOLDERS, *_SCRATCH_FOLDERS}
    moved = [
        path
        for path in sorted(output_dir.glob("*"))
        if path.name not in kept_in_place and not path.name.endswith((".lock", ".tmp"))
    ]
    # The report of that evaluation: next to the tables, or on top of the experiment folder.
    report = layout.report_path(output_dir)
    if report.exists() and report not in moved:
        moved.append(report)
    folders = []
    if moved:
        folders.append(archive_superseded(moved, output_dir, reason))
        archive_superseded(
            [layout.cache_dir(output_dir) / name for name in _REUSED_FOLDERS],
            output_dir,
            reason + " (copy: this run reuses the checkpoints that are still valid)",
            copy=True,
        )
    figures = plots_dir / "evaluation" if plots_dir is not None else None
    if figures is not None and figures.is_dir():
        redrawn = [p for p in sorted(figures.glob("*")) if p.name not in _REUSED_PLOT_FOLDERS]
        if redrawn or moved:
            folders.append(archive_superseded(redrawn, plots_dir, reason))
            # One folder per synthetic dataset inside each of these.
            native = [
                p for name in _REUSED_PLOT_FOLDERS for p in sorted((figures / name).glob("*"))
            ]
            dropped = [p for p in native if evaluated is not None and p.name not in evaluated]
            folders.append(
                archive_superseded(
                    dropped, plots_dir, reason + "; this evaluation does not score that set"
                )
            )
            folders.append(
                archive_superseded(
                    [p for p in native if p not in dropped],
                    plots_dir,
                    reason + " (copy: drawn again only for a model whose checkpoint is not reused)",
                    copy=True,
                )
            )
    return list(dict.fromkeys(folder for folder in folders if folder is not None))


def _write_table(table: pd.DataFrame | None, path: Path, **to_csv) -> None:
    """Write ``table`` to ``path`` unless there is nothing to write.

    The folder was cleared of an earlier evaluation's files before this one
    started (:func:`archive_previous_evaluation`), so a table this evaluation
    does not produce (its evaluator is off, or failed for every model) is
    simply not there for the report and the model cards to read back.
    """
    if table is not None and not table.empty:
        table.to_csv(path, **to_csv)


def run_evaluation(
    cfg: Config,
    dataset: Dataset,
    synthetic_datasets: dict[str, pd.DataFrame],
    experiment=None,
) -> tuple[pd.DataFrame, dict]:
    """Run the full evaluation stage.

    Returns ``(combined_table, extras)`` where ``combined_table`` is the single
    ranked, multi-index DataFrame (see :mod:`synthdata.evaluation.combine`) and
    ``extras`` holds the raw per-framework results (useful for plotting).

    When ``cfg.evaluation.save_per_model_syntheval_plots`` is enabled,
    SynthEval's native per-metric plots are always produced as a side effect
    of the single benchmark pass below. Callers must NOT run a second
    evaluation merely to obtain those diagnostics.

    ``experiment`` (optional :class:`synthdata.experiment.Experiment`) is only used to
    include the experiment id in the generated Markdown report (see
    ``cfg.evaluation.generate_report``); it has no effect on any other stage output.
    """
    eval_cfg = cfg.evaluation
    output_dir = ensure_dir(eval_cfg.output_dir)
    train_df = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
    test_df = dataset.require_imputed(dataset.test_imputed_df, "test_imputed_df")
    selected_datasets = select_models(cfg, synthetic_datasets)
    n_samples = cfg.generation.rows_for(len(train_df))
    # Baselines are replicated like the generators so their scores carry the
    # same seed-to-seed spread.
    # Each is logged like a generator's fit, so the run dashboard shows the
    # baselines' generation next to the generators'.
    built = {}
    for kind in eval_cfg.baselines:
        for replicate in range(cfg.generation.n_replicates):
            name = replicate_name(baselines.baseline_name(kind), replicate)
            logger.info(
                "[%s] generating synthetic data (n_samples=%d, seed=%d)",
                name,
                n_samples,
                cfg.seed + replicate,
            )
            rows = baselines.build_baselines([kind], train_df, n_samples, cfg.seed + replicate)
            built.update({replicate_name(n, replicate): frame for n, frame in rows.items()})
    if built:
        logger.info(
            "Generated/loaded %d synthetic datasets (baselines): %s", len(built), sorted(built)
        )
    # Every framework below gets the real splits' column order: scikit-learn
    # refuses permuted feature names, and metrics that drop to arrays would
    # silently compare different columns. Numeric columns also get the real
    # dtype where no value changes, so integer codes stored as floats are
    # not read as other categories by metrics that compare text or hashes.
    selected_datasets = {
        name: in_reference_dtypes(in_reference_order(frame, train_df), train_df, name)
        for name, frame in {**selected_datasets, **built}.items()
    }
    model_names = sorted(selected_datasets)
    logger.info("Evaluating %d models: %s", len(model_names), model_names)
    # Before anything is written, and after the checks above that can stop the
    # run: an earlier evaluation's outputs are kept, not overwritten.
    start_archive_run()
    superseded = archive_previous_evaluation(
        output_dir, Path(cfg.plots.output_dir), set(model_names)
    )

    synthcity_results = synthcity_eval.run_synthcity_evaluation(
        selected_datasets,
        train_df,
        test_df,
        dataset.target_column,
        dataset.sensitive_columns,
        eval_cfg.synthcity,
        seed=cfg.seed,
        workspace=layout.cache_dir(output_dir) / "synthcity_workspace",
        discrete_columns=dataset.all_categorical_columns,
        compute_cfg=cfg.compute,
    )

    # Native SynthEval diagnostics can only be created during SynthEval's
    # metric pass. Always produce them when this evaluation config enables
    # them, independent of the CLI's broader --plot switch, so a later
    # synthdata-plot run never needs to rerun evaluation merely to obtain
    # these diagnostics.
    want_syntheval_plots = eval_cfg.syntheval.enabled and eval_cfg.save_per_model_syntheval_plots
    plots_output_dir = (
        Path(cfg.plots.output_dir) / "evaluation" / "syntheval_plots"
        if want_syntheval_plots
        else None
    )
    n_classes = train_df[dataset.target_column].nunique()
    multiclass_target = dataset.target_is_categorical and n_classes > 2
    benchmark_results, benchmark_ranks = syntheval_eval.run_syntheval_evaluation(
        selected_datasets,
        dataset,
        eval_cfg.syntheval,
        preset_dir=output_dir,
        ranking_strategy=eval_cfg.ranking_strategy,
        output_folder=layout.cache_dir(output_dir) / "syntheval_benchmark",
        plots_output_dir=plots_output_dir,
        positive_class=eval_cfg.positive_class,
        execution_cfg=cfg.compute,
        seed=cfg.seed,
        multiclass_target=multiclass_target,
    )

    ovr_per_class = None
    if eval_cfg.class_averaging == "ovr_macro" and multiclass_target:
        ovr_results, ovr_ranks, ovr_per_class = syntheval_eval.run_ovr_macro_syntheval_evaluation(
            selected_datasets,
            dataset,
            eval_cfg.syntheval,
            preset_dir=output_dir,
            ranking_strategy=eval_cfg.ranking_strategy,
            output_folder=layout.cache_dir(output_dir) / "syntheval_benchmark",
            execution_cfg=cfg.compute,
            seed=cfg.seed,
        )
        benchmark_results, benchmark_ranks = syntheval_eval.merge_binary_target_results(
            benchmark_results, benchmark_ranks, ovr_results, ovr_ranks
        )
    _write_table(ovr_per_class, output_dir / "ovr_per_class.csv")

    if eval_cfg.class_averaging == "binary" and eval_cfg.binary_target.enabled:
        binary_results, binary_ranks = syntheval_eval.run_binary_target_syntheval_evaluation(
            selected_datasets,
            dataset,
            eval_cfg.syntheval,
            eval_cfg.binary_target,
            preset_dir=output_dir,
            ranking_strategy=eval_cfg.ranking_strategy,
            output_folder=layout.cache_dir(output_dir) / "syntheval_benchmark",
            execution_cfg=cfg.compute,
            seed=cfg.seed,
        )
        benchmark_results, benchmark_ranks = syntheval_eval.merge_binary_target_results(
            benchmark_results, benchmark_ranks, binary_results, binary_ranks
        )

    log_disparity_reports = custom_eval.run_log_disparity_evaluation(
        selected_datasets, dataset, eval_cfg.log_disparity, eval_cfg.custom
    )

    tstr_result = custom_eval.run_tstr_evaluation(
        selected_datasets,
        dataset,
        eval_cfg.custom,
        eval_cfg.tstr_seeds,
        cfg.seed,
        compute_cfg=cfg.compute,
        xgb_params=eval_cfg.xgboost_params,
    )
    tstr_table = custom_eval.build_tstr_table(tstr_result)
    _write_table(tstr_table, output_dir / "tstr_holdout.csv")

    privacy_result = custom_eval.run_privacy_evaluation(
        selected_datasets,
        dataset,
        eval_cfg.custom,
        eval_cfg.privacy_attacks,
        cfg.seed,
        compute_cfg=cfg.compute,
    )
    privacy_attacks_table = (privacy_result or {}).get("attacks")
    _write_table(privacy_attacks_table, output_dir / "privacy_attacks.csv", index=False)
    privacy_subgroups_table = (privacy_result or {}).get("subgroups")
    _write_table(privacy_subgroups_table, output_dir / "privacy_subgroups.csv", index=False)

    fairness_gap_result = custom_eval.run_fairness_gap_evaluation(
        selected_datasets,
        dataset,
        eval_cfg.custom,
        cfg.seed,
        compute_cfg=cfg.compute,
        xgb_params=eval_cfg.xgboost_params,
    )
    fairness_gap_table = fairness_gaps.build_fairness_gap_table(fairness_gap_result)
    _write_table(fairness_gap_table, output_dir / "fairness_gaps.csv")
    _write_table(
        fairness_gaps.build_fairness_gap_detail(fairness_gap_result)
        if not fairness_gap_table.empty
        else None,
        output_dir / "fairness_gaps_by_group.csv",
        index=False,
    )

    combined = combine.build_combined_table(
        synthcity_results,
        benchmark_results,
        benchmark_ranks,
        log_disparity_reports,
        model_names,
        rank_weights=eval_cfg.rank_weights,
        tstr_result=tstr_result,
        privacy_result=privacy_result,
        fairness_gap_table=fairness_gap_table,
        primary_metrics=eval_cfg.primary_metrics,
    )

    draws = None
    spec = combined.attrs.get("primary_spec")
    if spec is not None:
        rows = None
        if eval_cfg.ranking_bootstrap > 0:
            holdout_keys = (
                dataset.patient_ids.loc[test_df.index].to_numpy()
                if dataset.patient_ids is not None
                else np.arange(len(test_df))
            )
            rows = primary.holdout_rows(
                holdout_keys,
                tstr_result,
                fairness_gap_result,
                privacy_result,
                ordinal=dataset.target_column in dataset.ordinal_columns,
            )

            def bootstrap(table):
                spec = table.attrs["primary_spec"]
                return primary.bootstrap_draws(
                    table[spec.columns],
                    spec,
                    eval_cfg.rank_weights,
                    rows,
                    eval_cfg.ranking_bootstrap,
                    cfg.seed,
                )

            draws = bootstrap(combined)
            # A metric whose baselines are within noise of each other has no
            # stable scale: leave it out, rescore and redraw.
            unseparated = primary.unseparated_metrics(draws["span"])
            if unseparated:
                combined = combine.drop_primary_metrics(
                    combined, unseparated, eval_cfg.rank_weights
                )
                draws = bootstrap(combined) if "primary_spec" in combined.attrs else None
        if "primary_spec" in combined.attrs:
            # Which noise each kept metric had in the draws, so a reader can
            # tell a separation that was tested from one that rests on the
            # baselines' order alone.
            noise = primary.noise_models(combined.attrs["primary_spec"], rows, list(combined.index))
            combined.attrs["primary_noise"] = noise
            untested = sorted(m for m, label in noise.items() if label == primary.NOISE_NONE)
            if untested:
                logger.warning(
                    "[ranking] no noise estimate for the baselines' gap on %s (one seed "
                    "replicate and no noise model of its own): its scale rests on the "
                    "baselines' order alone",
                    untested,
                )
    _write_table(
        primary.primary_table(combined) if "primary_spec" in combined.attrs else None,
        output_dir / primary.PRIMARY_FILENAME,
    )
    combined.to_csv(output_dir / "combined_evaluation.csv")
    directions = combined.attrs.get("metric_directions")
    if directions is not None:
        directions.to_csv(output_dir / combine.METRIC_DIRECTIONS_FILENAME)
    ranking_summary = combine.summarize_replicates(combined, draws=draws)
    ranking_summary.to_csv(output_dir / "ranking_summary.csv")

    checks_table = None
    if eval_cfg.run_checks:
        checks_table = checks.run_output_checks(
            dataset,
            selected_datasets,
            combined,
            cfg.generation.match_class_prior,
            screens=cfg.generation.hpo.constraints,
            seed=cfg.seed,
            baselines=list(eval_cfg.baselines),
        )
        if eval_cfg.dependency_rules:
            from synthdata.dependencies import evaluate_rules

            try:
                extra = evaluate_rules(cfg, dataset, selected_datasets, output_dir)
                checks_table = pd.concat(
                    [checks_table, pd.DataFrame(extra, columns=checks_table.columns)],
                    ignore_index=True,
                )
            except Exception as exc:  # noqa: BLE001 -- a check must never stop the evaluation
                logger.warning("[checks] dependency rules could not be scored: %s", exc)
    _write_table(checks_table, output_dir / "checks.csv", index=False)

    artifact_manifest = artifacts.persist_evaluation_artifacts(
        output_dir,
        combined,
        log_disparity_reports,
        native_syntheval_plot_dir=plots_output_dir,
    )

    extras = {
        "selected_datasets": selected_datasets,
        "synthcity_results": synthcity_results,
        "syntheval_benchmark_results": benchmark_results,
        "syntheval_benchmark_ranks": benchmark_ranks,
        "log_disparity_reports": log_disparity_reports,
        "tstr_table": tstr_table,
        "privacy_result": privacy_result,
        "fairness_gaps": fairness_gap_table,
        "ovr_per_class": ovr_per_class,
        "ranking_summary": ranking_summary,
        "checks": checks_table,
        "artifact_manifest": str(artifact_manifest),
        "superseded": [str(folder) for folder in superseded],
    }

    if eval_cfg.generate_report:
        report_path = report.save_evaluation_report(cfg, dataset, combined, extras, experiment)
        extras["report_path"] = str(report_path)

    return combined, extras
