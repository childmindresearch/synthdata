"""Orchestrates synthetic data generation: synthcity, TabPFN, TabPFGen, TabularARGN, CDTD, AIM and MST.

For each enabled model family, generates a default synthetic dataset and,
if ``generation.hpo.enabled``, an Optuna-tuned ``*_hpo`` variant. Everything is
cached to CSV under ``generation.output_dir`` (skip regeneration unless
``generation.force_retrain``), and best hyperparameters are cached to a shared
JSON file (see :class:`synthdata.generation.hpo.BestParamsCache`). The stage
first checks that what is cached was made from the current data and settings
(see :mod:`synthdata.generation.record`) and stops if it was not.
"""

import contextlib
import copy
import os
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from filelock import FileLock

from synthdata import gpu_slots, layout
from synthdata.compute import logged_usage, resolve_workers, run_per_model
from synthdata.config import Config
from synthdata.data import (
    Dataset,
    in_reference_order,
    read_like,
    remask_synthetic,
)
from synthdata.generation import cart_fill, class_quota, numeric_format, record
from synthdata.generation import hpo as hpo_mod
from synthdata.generation import synthcity_backend as sc
from synthdata.generation import tabpfn_backend as tpfn
from synthdata.utils import (
    archive_superseded,
    ensure_dir,
    get_logger,
    load_json,
    replicate_name,
    resolve_device,
    save_json,
    set_global_seed,
    split_replicate_name,
    start_archive_run,
)

# tabpfgen_backend is imported lazily (see the `gen_cfg.tabpfgen.enabled` branch
# below) because it does `from tabpfgen import TabPFGen` at module scope (to
# subclass TabPFGenSGLDLabels), which requires the optional `tabpfn` extra.
# Keeping it out of this module's top-level imports lets `synthdata.generation`
# (and anything testing config/caching/other-backend logic) import cleanly with
# only the base dependencies installed.

logger = get_logger(__name__)

#: Ending of the privacy record written next to a differentially private
#: model's release (``released/<name>_privacy.json``).
PRIVACY_RECORD_SUFFIX = "_privacy.json"

#: Models whose generation failed in the latest run, by name, with the error
#: (in ``generation.output_dir``; not a CSV, so evaluation never reads it).
FAILURES_FILE = "generation_failures.json"


def sidecar_scratch_dir(dataset: Dataset) -> Path:
    """Where the separate-environment generators get their copy of the train rows.

    Under the dataset's data folder (``<data_dir>/scratch``), which already
    holds the real rows, rather than the system temp folder (see
    ``synthdata.generation.sidecar``).
    """
    from synthdata.generation import sidecar

    return sidecar.scratch_dir_for(dataset.data_dir)


def read_failures(output_dir) -> dict[str, str]:
    """Models that failed in the latest generation run of ``output_dir`` (empty if none)."""
    path = Path(output_dir) / FAILURES_FILE
    return load_json(path) if path.exists() else {}


def _record_failure(output_dir, name: str, error: str) -> None:
    """Add ``name`` to the failures file; parallel model processes share it."""
    path = Path(output_dir) / FAILURES_FILE
    with FileLock(f"{path}.lock"):
        failures = load_json(path) if path.exists() else {}
        failures[name] = error
        save_json(path, failures)


def _error_text(exc: BaseException) -> str:
    first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {first[:300]}"


def needs_imputed_data(gen_cfg) -> bool:
    """Whether any configured model actually requires the imputed train split.

    synthcity and TabPFGen always fit on ``train_imputed_df``. TabPFN can fit on
    either split (see ``TabPFNConfig.data_variants``); it only needs imputed data
    if "imputed" is one of the requested variants.
    """
    return (
        (gen_cfg.synthcity.enabled and bool(gen_cfg.synthcity.names))
        or gen_cfg.tabpfgen.enabled
        or gen_cfg.tabularargn.enabled
        or gen_cfg.cdtd.enabled
        or (gen_cfg.tabpfn.enabled and "imputed" in gen_cfg.tabpfn.data_variants)
    )


#: Name suffix of each TabPFN data variant (``generation.tabpfn.data_variants``):
#: "raw" fits on the train split with its missing values, which TabPFN handles
#: natively; "imputed" on the imputed split every other model uses.
TABPFN_DATA_SUFFIX = {"raw": "_raw", "imputed": "_imputed"}


def generation_units(gen_cfg) -> list[str]:
    """The independent pieces of work of a generation run, one process each.

    A unit is one model with everything it trains: its untuned fits, its HPO
    search and its tuned fits (a synthcity model or a TabPFGen variant), or
    one TabPFN variant on one data variant. Every unit's seeds are its own,
    so units give the same datasets in any order or process.
    """
    units = list(gen_cfg.synthcity.names) if gen_cfg.synthcity.enabled else []
    if gen_cfg.tabpfn.enabled:
        units += [
            f"tabpfn_{variant}{TABPFN_DATA_SUFFIX[data]}"
            for data in gen_cfg.tabpfn.data_variants
            for variant in gen_cfg.tabpfn.variants
        ]
    if gen_cfg.tabpfgen.enabled:
        units += [f"tabpfgen_{variant}" for variant in gen_cfg.tabpfgen.variants]
    if gen_cfg.tabularargn.enabled:
        units.append("tabularargn")
    if gen_cfg.cdtd.enabled:
        units.append("cdtd")
    if gen_cfg.dp.enabled:
        units += gen_cfg.dp.model_names()
    return units


def _only(gen_cfg, unit: str) -> None:
    """Restrict ``gen_cfg`` (a copy) to the one unit ``unit`` of :func:`generation_units`."""
    synthcity = unit in gen_cfg.synthcity.names and gen_cfg.synthcity.enabled
    gen_cfg.synthcity.names = [unit] if synthcity else []
    gen_cfg.synthcity.enabled = synthcity
    tabpfn = [
        (variant, data)
        for data in gen_cfg.tabpfn.data_variants
        for variant in gen_cfg.tabpfn.variants
        if unit == f"tabpfn_{variant}{TABPFN_DATA_SUFFIX[data]}"
    ]
    gen_cfg.tabpfn.enabled = gen_cfg.tabpfn.enabled and bool(tabpfn)
    if tabpfn:
        gen_cfg.tabpfn.variants, gen_cfg.tabpfn.data_variants = [tabpfn[0][0]], [tabpfn[0][1]]
    tabpfgen = unit.removeprefix("tabpfgen_") if unit.startswith("tabpfgen_") else None
    gen_cfg.tabpfgen.enabled = gen_cfg.tabpfgen.enabled and tabpfgen in gen_cfg.tabpfgen.variants
    if gen_cfg.tabpfgen.enabled:
        gen_cfg.tabpfgen.variants = [tabpfgen]
    gen_cfg.tabularargn.enabled = gen_cfg.tabularargn.enabled and unit == "tabularargn"
    gen_cfg.cdtd.enabled = gen_cfg.cdtd.enabled and unit == "cdtd"
    dp = [
        (mechanism, epsilon)
        for mechanism in gen_cfg.dp.mechanisms
        for epsilon in gen_cfg.dp.epsilons
        if type(gen_cfg.dp)(mechanisms=[mechanism], epsilons=[epsilon]).model_names() == [unit]
    ]
    gen_cfg.dp.enabled = gen_cfg.dp.enabled and bool(dp)
    if dp:
        gen_cfg.dp.mechanisms, gen_cfg.dp.epsilons = [dp[0][0]], [dp[0][1]]


def _unit_worker(cfg: Config, dataset: Dataset, unit: str, device: str):
    """Run one unit's whole chain (in its own process).

    Returns the unit's synthetic datasets and the names this run generated
    (not loaded from cache), which the parent plots.
    """
    sub = copy.deepcopy(cfg)
    sub.device = device
    sub.compute.workers = 1
    _only(sub.generation, unit)
    if device.startswith("cuda:"):
        # Backends that pick "cuda" themselves (TabPFN) use the current device.
        import torch

        torch.cuda.set_device(device)
    generated = []
    datasets = run_generation(
        sub, dataset, plot_callback=lambda n, df, extra: generated.append(n), _worker=True
    )
    return datasets, generated


#: Units without an HPO budget that still take long: TabPFN's fits grow with
#: the square of the column count (about 6 h per replicate on the 9,000-row
#: simulated clinical data), so they start first.
_SLOW_UNITS = ("tabpfn_",)


def _unit_priority(gen_cfg, unit: str) -> float:
    """Seconds of HPO budget (TabPFN first): the units that take longest start first."""
    if unit.startswith(_SLOW_UNITS):
        return float("inf")
    budget = (
        hpo_mod.model_budget(gen_cfg.hpo, unit)[1]
        if gen_cfg.hpo.enabled and unit in gen_cfg.synthcity.names
        else None
    )
    return float(budget or 0)


def _run_unit_workers(cfg: Config, dataset: Dataset, device: str) -> dict:
    """Train every unit (:func:`generation_units`) in its own process (see synthdata.compute).

    Each unit runs exactly the chain the sequential loop would run (its
    seeds do not depend on the other units), so the outputs match a
    sequential run with the same thread count. The units that take longest
    start first. Unless ``compute.fits_per_gpu`` is off, each synthcity fit
    runs on the least busy GPU, within the limit per GPU if one is set
    (synthdata.gpu_slots); otherwise units go round-robin across the GPUs.
    """
    gen_cfg = cfg.generation
    units = sorted(generation_units(gen_cfg), key=lambda u: -_unit_priority(gen_cfg, u))
    if gen_cfg.hpo.enabled:
        # Create the Optuna tables once, so parallel studies never race to.
        hpo_mod.create_storage(gen_cfg.hpo, ensure_dir(gen_cfg.output_dir))
    n_gpus = 0
    capacity = []
    if device == "cuda":
        import torch

        n_gpus = torch.cuda.device_count()
        capacity = [torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(n_gpus)]
    fits_per_gpu = gpu_slots.resolve_fits_per_gpu(cfg.compute.fits_per_gpu)
    if n_gpus and fits_per_gpu is not None:
        # Each fit goes to the least busy GPU with the memory for it (synthdata.gpu_slots).
        gpu_slots.setup(
            ensure_dir(layout.cache_dir(gen_cfg.output_dir)) / "gpu_slots",
            n_gpus,
            fits_per_gpu,
            capacity,
        )
        logger.info(
            "[generation] GPU fits: %d GPU(s) (%s GiB), each fit on the least busy one with "
            "the memory its model needs; %s",
            n_gpus,
            ", ".join(f"{c:.0f}" for c in capacity),
            "no limit per GPU"
            if fits_per_gpu == gpu_slots.UNLIMITED
            else f"at most {fits_per_gpu} per GPU, longest remaining work first",
        )
    try:
        run = run_per_model(
            _unit_worker,
            {
                unit: (cfg, dataset, unit, f"cuda:{i % n_gpus}" if n_gpus > 1 else device)
                for i, unit in enumerate(units)
            },
            cfg.compute,
            n_columns=len(dataset.train_df.columns),
            label="generation",
        )
    finally:
        gpu_slots.teardown()
    if run.failures:
        # Finished units are cached, so a rerun only redoes the failed ones.
        message = f"generation failed for {sorted(run.failures)}: " + "; ".join(
            f"{n}: {e}" for n, e in run.failures.items()
        )
        if not gen_cfg.continue_on_model_failure:
            raise RuntimeError(message)
        stale = [e for e in run.failures.values() if str(e).startswith("StaleOutputsError")]
        if stale:
            # Not one model's failure: stored outputs cannot be trusted.
            raise record.StaleOutputsError(stale[0].split(": ", 1)[-1])
        logger.error("[generation] %s; continuing with the other models", message)
        for name, error in run.failures.items():
            _record_failure(gen_cfg.output_dir, name, str(error)[:300])
    return run.results


def _plan_work(name: str, gen_cfg) -> None:
    """Tell the GPU slots (synthdata.gpu_slots) how much training ``name`` has ahead.

    Untuned and tuned fits at the top of the searched epoch range, trials at
    its middle; the slots turn this into seconds with the model's speed.
    """
    try:
        bounds = sc.length_range(name, gen_cfg.hpo)
    except Exception:  # noqa: BLE001 - a plugin that does not load fails in its own fit
        bounds = None
    top = float(bounds[1]) if bounds else 1.0
    middle = (bounds[0] + bounds[1]) / 2 if bounds else 1.0
    work = gpu_slots.plan(name)
    work.add(2 * gen_cfg.n_replicates, top)
    if gen_cfg.hpo.enabled:
        work.add(hpo_mod.model_budget(gen_cfg.hpo, name)[0], middle)


def _untuned_fit_seconds(output_dir, name: str, measured: float) -> float:
    """Seconds ``name``'s untuned fits took, remembered across resumed runs.

    A resumed run loads the untuned datasets from cache in no time, so the
    first measurement is kept in ``untuned_fit_seconds.json``.
    """
    path = Path(output_dir) / "untuned_fit_seconds.json"
    with FileLock(f"{path}.lock"):
        record = load_json(path, {})
        if measured >= 60 or name not in record:
            record[name] = round(measured)
            save_json(path, record)
        return float(record[name])


def run_generation(
    cfg: Config,
    dataset: Dataset,
    plot_callback: Callable | None = None,
    experiment=None,
    *,
    _worker: bool = False,
) -> dict[str, pd.DataFrame]:
    """Generate (or load cached) synthetic datasets for every configured model.

    ``plot_callback(name, synthetic_df, extra)`` is invoked right after each
    dataset is (re)generated (not when loaded from cache), so callers can save
    real-vs-synthetic figures inline; see :mod:`synthdata.plotting.generation_plots`.
    If ``experiment`` (a :class:`synthdata.experiment.Experiment`) is given, a
    failed plot callback is recorded to its manifest (``stage="generation_plot_failed"``)
    in addition to the console warning, so the skip is visible from the
    output directory alone.

    With ``generation.continue_on_model_failure`` (the default), a model
    whose search, fit or sampling raises is logged, listed in
    :data:`FAILURES_FILE` and skipped, and the other models carry on; the
    error is raised only when the option is off. ``_worker`` marks a call
    from one model's process (the parent clears the failures file).

    Raises :class:`synthdata.generation.record.StaleOutputsError` before any
    work when the output folder holds datasets, studies or best params made
    from other data or settings (a reused experiment id after a change).
    """
    if dataset.train_imputed_df is None and needs_imputed_data(cfg.generation):
        raise RuntimeError(
            "Dataset must be imputed before generation (run synthdata.imputation.run_imputation first)"
        )
    if cfg.generation.dp.enabled and not _worker:
        # An incomplete public domain stops the run here, before any model is
        # fitted, not hours later as one skipped model. Reads no data.
        from synthdata.generation import dp_backend

        dp_backend.build_domain(cfg, dataset)
    if cfg.generation.hpo.enabled and dataset.tuning_index.empty:
        raise RuntimeError(
            "generation.hpo.enabled needs a tuning split to score candidates on; set "
            "data.tuning_fraction above 0"
        )

    gen_cfg = cfg.generation
    hpo_mod.mark_stage_start()
    output_dir = ensure_dir(gen_cfg.output_dir)
    units = generation_units(gen_cfg)
    if not _worker:
        # One archive time for this run and its model processes.
        start_archive_run()
        # Before anything is read from the folder or written to it.
        latest = record.check_and_record(cfg, dataset, output_dir, units)
        _archive_before_run(output_dir, latest, Path(cfg.plots.output_dir))

    @contextlib.contextmanager
    def _skip_on_failure(name):
        """Log and record a failure of ``name`` and carry on (unless the option is off)."""
        try:
            yield
        except record.StaleOutputsError:
            # Not one model's failure: the stored outputs cannot be trusted.
            raise
        except Exception as exc:
            if not gen_cfg.continue_on_model_failure:
                raise
            logger.exception("[%s] generation failed; continuing with the other models", name)
            _record_failure(output_dir, name, _error_text(exc))

    # Final models draw as many rows as train has, HPO candidates as many as
    # search-train has (unless generation.n_samples fixes the count).
    n_samples = gen_cfg.rows_for(len(dataset.train_df))
    search_train = dataset.search_train_imputed_df
    hpo_n_samples = gen_cfg.rows_for(len(search_train)) if search_train is not None else n_samples
    seed = cfg.seed
    device = resolve_device(cfg.device)

    # With more than one compute worker, every unit (a model with its HPO
    # search and tuned fits, or one TabPFN variant) runs in its own process;
    # this process then only collects and plots their results.
    n_columns = len(dataset.train_df.columns)
    if (
        not _worker
        and len(units) > 1
        and resolve_workers(cfg.compute, n_models=len(units), n_columns=n_columns) > 1
    ):
        collected: dict[str, pd.DataFrame] = {}
        for datasets, generated in _run_unit_workers(cfg, dataset, device).values():
            collected.update(datasets)
            for name in generated:
                _plot_generated(plot_callback, experiment, name, datasets[name], None)
        return _finish(output_dir, collected, _worker)

    best_params_path = gen_cfg.hpo.best_params_path or hpo_mod.default_best_params_path(output_dir)
    best_params = hpo_mod.BestParamsCache(best_params_path)

    synthetic_datasets: dict[str, pd.DataFrame] = {}

    # Every synthetic dataset is drawn to the real train class shares (per-class
    # quotas, see class_quota), so no generator gains macro-F1 by rebalancing
    # the classes. HPO candidates get the search-train shares.
    match_prior = gen_cfg.match_class_prior and dataset.target_is_categorical
    train_prior = dataset.train_df[dataset.target_column].value_counts(normalize=True)
    class_prior = train_prior if match_prior else None
    search_prior = (
        dataset.search_train_imputed_df[dataset.target_column].value_counts(normalize=True)
        if match_prior and gen_cfg.hpo.enabled and dataset.search_train_imputed_df is not None
        else None
    )
    # Not in output_dir itself: every CSV there is read as a synthetic dataset.
    class_sampling_path = output_dir / "diagnostics" / "class_sampling.csv"

    def _record_class_sampling(name, report):
        """Keep each model's quotas, rows kept and raw class shares in class_sampling.csv."""
        rows = report.to_frame(name)
        ensure_dir(class_sampling_path.parent)
        # Models generated in parallel processes share this file.
        with FileLock(f"{class_sampling_path}.lock"):
            if class_sampling_path.exists():
                previous = pd.read_csv(class_sampling_path)
                rows = pd.concat([previous[previous["model"] != name], rows], ignore_index=True)
            rows.to_csv(class_sampling_path, index=False)

    # Hyperparameter search fits candidates on train minus tuning and scores
    # them on tuning. Final models (default and tuned) are fitted on all of
    # train, so the test split is only ever used by evaluation.
    hpo_eval_fn = None
    if gen_cfg.hpo.enabled and needs_imputed_data(gen_cfg):
        hpo_eval_fn = hpo_mod.build_hpo_eval_fn(
            dataset.require_imputed(dataset.search_train_imputed_df, "search_train_imputed_df"),
            dataset.require_imputed(dataset.tuning_imputed_df, "tuning_imputed_df"),
            dataset.target_column,
            dataset.nominal_columns,
            dataset.categorical_columns,
            dataset.target_is_categorical,
            dataset.sensitive_columns,
            gen_cfg.hpo,
            seed,
            match_prior=match_prior,
            workspace=layout.cache_dir(output_dir) / "synthcity_workspace",
            protected_columns=dataset.protected_columns,
            protected_bins=dataset.protected_bins,
            ordinal_target=dataset.target_column in dataset.ordinal_columns,
            xgb_params=cfg.evaluation.xgboost_params,
            n_samples=hpo_n_samples,
        )

    def _cached_or_build(name, build_fn, top_up=True, private=False):
        """Load or build every replicate of ``name``; ``build_fn(seed, count)`` makes one.

        Replicate ``r`` (from 0) is saved as ``replicate_name(name, r)``
        (``<name>__rep<r+1>``) and generated with seed ``cfg.seed + r``, so the spread across replicates measures how much a
        model's scores depend on its random seed. ``top_up=False`` keeps a
        class short instead of drawing more batches for it, for backends where
        each batch is a whole new fit (TabPFN: hours per fit on wide data).
        ``private=True`` is for the differentially private generators, whose
        output must not be adjusted with anything read from the real rows
        (see :func:`_build_one`).
        """
        for replicate in range(gen_cfg.n_replicates):
            with _skip_on_failure(replicate_name(name, replicate)):
                _build_one(
                    replicate_name(name, replicate), seed + replicate, build_fn, top_up, private
                )

    remask = cfg.imputation.missing_indicators.remask_synthetic and bool(
        dataset.missing_indicator_columns or dataset.missing_block_columns
    )

    cart = {}

    def _cart_fill(df, replicate_seed):
        """Values for indicator-only columns in "recorded" synthetic rows (CART leaf sampling)."""
        values = dataset.indicator_only_values
        if not cart:
            real = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df").set_axis(
                dataset.train_df.index
            )
            cart["reference"] = real
            categorical = set(dataset.variable_schema) - {
                c for c, e in dataset.variable_schema.items() if e.get("kind") == "continuous"
            }
            cart["categorical"] = categorical
            cart["models"] = cart_fill.fit_cart_fills(
                cart_fill.encode_predictors(real, real),
                values.loc[dataset.train_df.index],
                categorical,
                seed,
            )
        filled = cart_fill.fill(
            df,
            cart["models"],
            dataset.missing_indicator_columns,
            cart_fill.encode_predictors(df, cart["reference"]),
            replicate_seed,
        )
        report = cart_fill.recorded_rows_report(
            filled, values.loc[dataset.train_df.index], cart["categorical"]
        )
        return filled, pd.DataFrame(report)

    def _write_released(name, df, overwrite, replicate_seed):
        """Save the re-masked copy that is shared (evaluation scores the filled one)."""
        released = layout.released_dir(output_dir) / f"{name}.csv"
        if remask and (overwrite or not released.exists()):
            ensure_dir(released.parent)
            out = remask_synthetic(
                df, dataset.missing_indicator_columns, dataset.missing_block_columns
            )
            if not dataset.indicator_only_values.empty:
                filled, report = _cart_fill(df, replicate_seed)
                out = pd.concat([out, filled], axis=1)
                report.to_csv(released.with_name(f"{name}_recorded_values.csv"), index=False)
            out.to_csv(released, index=False)

    def _write_private_release(name, made):
        """Save a differentially private model's release and its privacy record."""
        released = ensure_dir(layout.released_dir(output_dir)) / f"{name}.csv"
        made["release"].to_csv(released, index=False)
        save_json(released.with_name(f"{name}{PRIVACY_RECORD_SUFFIX}"), made["report"])

    def _skip_untuned_repeat(name):
        """Leave ``<name>_hpo`` out when no HPO trial passed the screens.

        The tuned model would get the untuned settings and the same seeds, so
        it would only repeat the untuned fits (about 2 h for ddpm on the
        clinical data) and be evaluated twice. The empty entry in the
        best-params cache records the fallback (``hpo.untuned_fallbacks``);
        evaluation leaves out any ``<name>_hpo`` set an earlier version saved.
        The same holds when the headroom gate skipped the search
        (``hpo.skip_without_headroom``).
        """
        skip = hpo_mod.headroom_skip(gen_cfg.hpo, output_dir, f"hpo_{name}")
        if skip:
            logger.info(
                "[%s_hpo] no headroom: the search was skipped (%s), so %s_hpo would repeat "
                "%s; it is not fitted or evaluated",
                name,
                skip["reason"],
                name,
                name,
            )
            return
        logger.info(
            "[%s_hpo] none passed: no HPO trial passed the screens, so %s_hpo would repeat "
            "%s; it is not fitted or evaluated",
            name,
            name,
            name,
        )

    def _run_search(tuned_name, study_name, *args, **kwargs):
        """``hpo.run_study``, its use logged as the tuned model's "HPO search"."""
        with logged_usage(tuned_name, "HPO search"):
            return hpo_mod.run_study(
                study_name,
                *args,
                fingerprint=record.search_fingerprint(output_dir, study_name.removeprefix("hpo_")),
                **kwargs,
            )

    def _search_is_cached(family, name):
        """Whether ``name``'s best params are cached and stand for a finished search.

        An empty entry counts only when the stored study shows why the search
        has no best trial (``hpo.fallback_is_final``); one left by a search
        that crashed or ran out of time (written by an older version) is searched again.
        """
        if not best_params.has(family, name):
            return False
        study_name = f"hpo_{name}"
        hpo_mod.check_stored_study(
            gen_cfg.hpo, output_dir, study_name, record.search_fingerprint(output_dir, name)
        )
        if best_params.get(family, name) or hpo_mod.fallback_is_final(
            gen_cfg.hpo, output_dir, study_name
        ):
            return True
        logger.warning(
            "[%s_hpo] the cached best params are empty and the stored study has no completed "
            "trial and no headroom skip: the earlier search crashed or ran out of time, so "
            "the entry is dropped and the search is resumed",
            name,
        )
        # Otherwise evaluation would still read it as "no trial passed".
        best_params.remove(family, name)
        return False

    def _read_cached(name, path):
        """The cached set at ``path``, or None (with a warning) when it must be refitted.

        A header-only or unreadable CSV (an interrupted write, or one from before
        the CSV dtype fixes) would otherwise be evaluated as an empty dataset,
        and every metric fails on it one by one.
        """
        try:
            df = read_like(path, dataset.full_df)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            logger.warning("[%s] cached %s is unreadable (%s); refitting", name, path, exc)
            return None
        if df.empty or dataset.target_column not in df:
            logger.warning(
                "[%s] cached %s has %d rows%s; refitting",
                name,
                path,
                len(df),
                "" if dataset.target_column in df else f" and no {dataset.target_column!r} column",
            )
            return None
        return df

    formats = {}

    def _numeric_format():
        """Decimals and range of each numeric train column, learned once (numeric_format)."""
        if not formats:
            reference = (
                dataset.train_imputed_df
                if dataset.train_imputed_df is not None
                else dataset.train_df
            )
            categorical = set(dataset.all_categorical_columns)
            numeric = [c for c in reference.columns if c not in categorical]
            formats["train"] = numeric_format.learn_format(reference, numeric)
        return formats["train"]

    def _build_one(name, replicate_seed, build_fn, top_up=True, private=False):
        """Load or fit one dataset.

        ``private=True`` (AIM, MST): ``build_fn`` returns the scored frame and
        ``{"release": frame, "report": dict}``. The class quotas (the real
        class counts), the numeric format learned from train, the re-masking
        and the CART fill (fitted on real rows) are all skipped: the backend
        has already made the scored frame and the release from the mechanism's
        output alone, and the release is written as it is.
        """
        path = output_dir / f"{name}.csv"
        refit_reason = (
            "generation.force_retrain is on"
            if gen_cfg.force_retrain
            else "its synthetic CSV was no longer in the folder"
        )
        if path.exists() and not gen_cfg.force_retrain:
            trusted, reason = record.cache_is_trusted(output_dir, name, path)
            if trusted:
                df = _read_cached(name, path)
                refit_reason = "its cached CSV was unreadable, empty or had no target column"
            else:
                refit_reason = f"its cached CSV was not used: {reason}"
                logger.warning(
                    "[%s] not using %s as cached data: %s; refitting", name, path, reason
                )
                df = None
            if df is not None:
                logger.info("[%s] using cached synthetic data at %s", name, path)
                synthetic_datasets[name] = df
                if not private:
                    _write_released(name, df, overwrite=False, replicate_seed=replicate_seed)
                elif not (layout.released_dir(output_dir) / f"{name}.csv").exists():
                    logger.warning(
                        "[%s] the scored set is cached but its release is no longer in %s; "
                        "only a new fit can make it again (generation.force_retrain)",
                        name,
                        layout.released_dir(output_dir),
                    )
                record.record_dataset(output_dir, name, path)
                return df

        logger.info(
            "[%s] generating synthetic data (n_samples=%d, seed=%d)",
            name,
            n_samples,
            replicate_seed,
        )
        # A set left by an earlier fit is not this run's result, whether or not
        # the fit below succeeds, and neither is its shareable copy. They are
        # evidence of that fit, so they are moved to superseded/, not
        # overwritten or deleted.
        _archive_set(output_dir, name, refit_reason, class_sampling_path)
        record.forget_dataset(output_dir, name)
        # Backends without a seed argument draw from the global RNGs.
        set_global_seed(replicate_seed)
        # One row per fit on the run dashboard's resource table.
        with logged_usage(name, "fit"):
            result = build_fn(replicate_seed, n_samples)
            df, extra = result if isinstance(result, tuple) else (result, None)
            if match_prior and not private and dataset.target_column in df:
                report = df.attrs.get("class_sampling")
                if report is None:
                    # Backend without per-class sampling: draw whole new datasets
                    # (rejection sampling) until every class has its quota.
                    def sample(count, round_seed, labels):
                        set_global_seed(round_seed)
                        more = build_fn(round_seed, count)
                        return more[0] if isinstance(more, tuple) else more

                    df, report = class_quota.sample_to_quota(
                        sample,
                        dataset.target_column,
                        train_prior,
                        n_samples,
                        replicate_seed,
                        first_batch=df,
                        max_rounds=class_quota.MAX_ROUNDS if top_up else 1,
                    )
                df.attrs.pop("class_sampling", None)
                _record_class_sampling(name, report)
        if not private:
            df = numeric_format.apply_format(df, _numeric_format())
        df = in_reference_order(df, dataset.train_df)
        # Written whole or not at all: an interrupted write never leaves a
        # shortened CSV that reads as a valid, smaller dataset.
        partial = path.with_name(f"{path.name}.tmp")
        df.to_csv(partial, index=False)
        os.replace(partial, path)
        # Recorded at once: if the shareable copy below fails, the fit is not lost
        # (a rerun reads this CSV from cache and only writes the copy again).
        record.record_dataset(output_dir, name, path)
        if private:
            _write_private_release(name, extra)
            extra = None
        else:
            _write_released(name, df, overwrite=True, replicate_seed=replicate_seed)
        synthetic_datasets[name] = df
        base, replicate = split_replicate_name(name)
        first = replicate_name(base, 0)
        if replicate and df.equals(synthetic_datasets.get(first)):
            logger.warning(
                "[%s] replicate is identical to %s: this backend ignores the seed, so its "
                "replicates add no uncertainty information",
                name,
                first,
            )
        _plot(name, df, extra)
        return df

    def _plot(name, df, extra):
        _plot_generated(plot_callback, experiment, name, df, extra)

    # ------------------------------------------------------------------
    # synthcity models
    # ------------------------------------------------------------------
    if gen_cfg.synthcity.enabled and gen_cfg.synthcity.names:
        # synthcity's sensitive_features are the secrets its attribute-inference
        # and l-diversity metrics target; the fairness column is a protected group.
        fairness_column = dataset.protected_columns[0] if dataset.protected_columns else None
        train_loader = sc.make_loader(
            dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df"),
            dataset.target_column,
            dataset.sensitive_columns,
            random_state=seed,
            fairness_column=fairness_column,
        )
        search_loader = (
            sc.make_loader(
                dataset.require_imputed(dataset.search_train_imputed_df, "search_train_imputed_df"),
                dataset.target_column,
                dataset.sensitive_columns,
                random_state=seed,
                fairness_column=fairness_column,
            )
            if gen_cfg.hpo.enabled
            else None
        )

        for name in gen_cfg.synthcity.names:
            _plan_work(name, gen_cfg)
            # The untuned fits take about as long as the tuned ones will (same
            # training-length cap), so their time is what the search leaves for them.
            untuned_started = time.monotonic()
            _cached_or_build(
                name,
                lambda seed, count, name=name: sc.fit_generate(
                    name,
                    sc.untuned_params(name, gen_cfg.hpo),
                    train_loader,
                    count,
                    seed,
                    workspace=layout.cache_dir(output_dir) / "synthcity_workspace",
                    device=device,
                    classification=dataset.target_is_categorical,
                    class_prior=class_prior,
                    discrete_columns=dataset.all_categorical_columns,
                    kind="untuned",
                ),
            )

            untuned_seconds = _untuned_fit_seconds(
                output_dir, name, time.monotonic() - untuned_started
            )
            # A failed search skips the tuned model only; the untuned one is kept.
            with _skip_on_failure(f"{name}_hpo"):
                if gen_cfg.hpo.enabled and hpo_mod.model_budget(gen_cfg.hpo, name)[0] > 0:
                    if not _search_is_cached("synthcity", name):
                        assert hpo_eval_fn is not None  # synthcity models read imputed data
                        objective = sc.build_synthcity_objective(
                            name,
                            search_loader,
                            gen_cfg.hpo,
                            seed,
                            hpo_eval_fn,
                            hpo_n_samples,
                            workspace=layout.cache_dir(output_dir) / "synthcity_workspace",
                            device=device,
                            classification=dataset.target_is_categorical,
                            class_prior=search_prior,
                            discrete_columns=dataset.all_categorical_columns,
                        )
                        params = _run_search(
                            f"{name}_hpo",
                            f"hpo_{name}",
                            objective,
                            gen_cfg.hpo,
                            output_dir,
                            seed,
                            reserve_seconds=untuned_seconds,
                            default_params=sc.default_trial_params(name, gen_cfg.hpo),
                            max_length=sc.max_length(name, gen_cfg.hpo),
                            headroom=hpo_eval_fn.headroom,
                        )
                        best_params.set("synthcity", name, params)
                    # No feasible trial ({}): fit the untuned model's params, so the
                    # fallback keeps the capped training length instead of the
                    # library default (RTVAE diverged at 1000 epochs on LORIS).
                    tuned = sc.cap_length(
                        name, dict(best_params.get("synthcity", name)), gen_cfg.hpo
                    )
                    params = tuned or sc.untuned_params(name, gen_cfg.hpo)

                    # Decided before the training-length override below: with it
                    # the fallback would be fitted at another length than the
                    # untuned model, and evaluation leaves a fallback out by its
                    # empty best-params entry either way (``untuned_fallbacks``).
                    if not tuned or params == sc.untuned_params(name, gen_cfg.hpo):
                        _skip_untuned_repeat(name)
                        continue

                    override = gen_cfg.hpo.final_n_iter_override
                    if override and sc.plugin_accepts(name, "n_iter"):
                        params["n_iter"] = override

                    _cached_or_build(
                        f"{name}_hpo",
                        lambda seed, count, name=name, params=params: sc.fit_generate(
                            name,
                            params,
                            train_loader,
                            count,
                            seed,
                            workspace=layout.cache_dir(output_dir) / "synthcity_workspace",
                            device=device,
                            classification=dataset.target_is_categorical,
                            class_prior=class_prior,
                            discrete_columns=dataset.all_categorical_columns,
                            kind="tuned",
                        ),
                    )

    # ------------------------------------------------------------------
    # TabPFN models (no HPO; can fit on the original pre-imputation train
    # split and/or the imputed one -- see gen_cfg.tabpfn.data_variants)
    # ------------------------------------------------------------------
    if gen_cfg.tabpfn.enabled or gen_cfg.tabpfgen.enabled:
        tpfn.set_model_version(gen_cfg.tabpfn.model_version)
    if gen_cfg.tabpfn.enabled:
        tpfn.validate_tabpfn_target(dataset.target_column, dataset.target_is_categorical)
        for data_variant in gen_cfg.tabpfn.data_variants:
            suffix = TABPFN_DATA_SUFFIX[data_variant]
            if data_variant == "imputed":
                train_df_variant = dataset.require_imputed(
                    dataset.train_imputed_df, "train_imputed_df"
                )
            else:
                train_df_variant = dataset.train_df

            if "standard" in gen_cfg.tabpfn.variants:
                _cached_or_build(
                    f"tabpfn_standard{suffix}",
                    lambda seed, count, train_df_variant=train_df_variant: (
                        tpfn.generate_tabpfn_standard(
                            train_df_variant,
                            dataset.feature_columns,
                            dataset.categorical_columns,
                            dataset.target_column,
                            count,
                            target_is_categorical=dataset.target_is_categorical,
                            variable_schema_fingerprint=dataset.variable_schema_fingerprint,
                            seed=seed,
                        )
                    ),
                    top_up=False,
                )
            if "custom" in gen_cfg.tabpfn.variants:
                _cached_or_build(
                    f"tabpfn_custom{suffix}",
                    lambda seed, count, train_df_variant=train_df_variant: (
                        tpfn.generate_tabpfn_custom(
                            train_df_variant,
                            dataset.categorical_columns,
                            dataset.target_column,
                            count,
                            target_is_categorical=dataset.target_is_categorical,
                            variable_schema_fingerprint=dataset.variable_schema_fingerprint,
                            seed=seed,
                        )
                    ),
                    top_up=False,
                )

    # ------------------------------------------------------------------
    # TabPFGen models (use the imputed train split)
    # ------------------------------------------------------------------
    if gen_cfg.tabpfgen.enabled:
        from synthdata.generation import tabpfgen_backend as tpfgen

        eval_fn = hpo_eval_fn

        if "standard" in gen_cfg.tabpfgen.variants:
            _cached_or_build(
                "tabpfgen_standard",
                lambda seed, count: tpfgen.generate_tabpfgen_standard(
                    dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df"),
                    dataset.feature_columns,
                    dataset.categorical_columns,
                    dataset.target_column,
                    count,
                    tabpfgen_params=tpfgen.capped_params(
                        gen_cfg.tabpfgen.standard_params, "tabpfgen_standard", gen_cfg.hpo
                    ),
                ),
            )

            if (
                gen_cfg.hpo.enabled
                and hpo_mod.model_budget(gen_cfg.hpo, "tabpfgen_standard")[0] > 0
            ):
                with _skip_on_failure("tabpfgen_standard_hpo"):
                    if not _search_is_cached("tabpfgen", "tabpfgen_standard"):
                        objective = tpfgen.build_tabpfgen_standard_objective(
                            dataset.require_imputed(
                                dataset.search_train_imputed_df, "search_train_imputed_df"
                            ),
                            dataset.feature_columns,
                            dataset.categorical_columns,
                            dataset.target_column,
                            hpo_n_samples,
                            tpfgen.sgld_range("tabpfgen_standard", gen_cfg.hpo),
                            eval_fn,
                        )
                        params = _run_search(
                            "tabpfgen_standard_hpo",
                            "hpo_tabpfgen_standard",
                            objective,
                            gen_cfg.hpo,
                            output_dir,
                            seed,
                            headroom=getattr(eval_fn, "headroom", None),
                            max_length={
                                "n_sgld_steps": tpfgen.sgld_range("tabpfgen_standard", gen_cfg.hpo)[
                                    1
                                ]
                            },
                        )
                        best_params.set("tabpfgen", "tabpfgen_standard", params)
                    params = tpfgen.capped_params(
                        best_params.get("tabpfgen", "tabpfgen_standard"),
                        "tabpfgen_standard",
                        gen_cfg.hpo,
                    )

                    _cached_or_build(
                        "tabpfgen_standard_hpo",
                        lambda seed, count, params=params: tpfgen.generate_tabpfgen_standard(
                            dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df"),
                            dataset.feature_columns,
                            dataset.categorical_columns,
                            dataset.target_column,
                            count,
                            tabpfgen_params=params,
                            relabel_with_classifier=True,
                        ),
                    )

        if "custom" in gen_cfg.tabpfgen.variants:
            _cached_or_build(
                "tabpfgen_custom",
                lambda seed, count: tpfgen.generate_tabpfgen_custom(
                    dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df"),
                    dataset.feature_columns,
                    dataset.categorical_columns,
                    dataset.target_column,
                    count,
                    seed=seed,
                    sgld_params=tpfgen.capped_params(
                        gen_cfg.tabpfgen.custom_params or tpfgen.CUSTOM_DEFAULTS,
                        "tabpfgen_custom",
                        gen_cfg.hpo,
                    ),
                ),
            )

            if gen_cfg.hpo.enabled and hpo_mod.model_budget(gen_cfg.hpo, "tabpfgen_custom")[0] > 0:
                with _skip_on_failure("tabpfgen_custom_hpo"):
                    if not _search_is_cached("tabpfgen", "tabpfgen_custom"):
                        objective = tpfgen.build_tabpfgen_custom_objective(
                            dataset.require_imputed(
                                dataset.search_train_imputed_df, "search_train_imputed_df"
                            ),
                            dataset.feature_columns,
                            dataset.categorical_columns,
                            dataset.target_column,
                            hpo_n_samples,
                            tpfgen.sgld_range("tabpfgen_custom", gen_cfg.hpo),
                            eval_fn,
                            seed=seed,
                        )
                        params = _run_search(
                            "tabpfgen_custom_hpo",
                            "hpo_tabpfgen_custom",
                            objective,
                            gen_cfg.hpo,
                            output_dir,
                            seed,
                            headroom=getattr(eval_fn, "headroom", None),
                            max_length={
                                "n_sgld_steps": tpfgen.sgld_range("tabpfgen_custom", gen_cfg.hpo)[1]
                            },
                        )
                        best_params.set("tabpfgen", "tabpfgen_custom", params)
                    params = tpfgen.capped_params(
                        best_params.get("tabpfgen", "tabpfgen_custom") or tpfgen.CUSTOM_DEFAULTS,
                        "tabpfgen_custom",
                        gen_cfg.hpo,
                    )

                    _cached_or_build(
                        "tabpfgen_custom_hpo",
                        lambda seed, count, params=params: tpfgen.generate_tabpfgen_custom(
                            dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df"),
                            dataset.feature_columns,
                            dataset.categorical_columns,
                            dataset.target_column,
                            count,
                            seed=seed,
                            sgld_params=params,
                        ),
                    )

    # ------------------------------------------------------------------
    # TabularARGN (imputed train split; its own environment, no HPO)
    # ------------------------------------------------------------------
    if gen_cfg.tabularargn.enabled:
        from synthdata.generation import tabularargn_backend as argn

        train_imputed = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
        _cached_or_build(
            "tabularargn",
            lambda seed, count: argn.generate_tabularargn(
                train_imputed,
                dataset.all_categorical_columns,
                dataset.target_column,
                dataset.target_is_categorical,
                count,
                seed,
                device,
                gen_cfg.tabularargn.env_dir,
                params=gen_cfg.tabularargn.params,
                sample_params=gen_cfg.tabularargn.sample_params,
                class_prior=class_prior,
                scratch_dir=sidecar_scratch_dir(dataset),
            ),
        )

    # ------------------------------------------------------------------
    # CDTD (imputed train split; its own environment, no HPO)
    # ------------------------------------------------------------------
    if gen_cfg.cdtd.enabled:
        from synthdata.generation import cdtd_backend

        cdtd_cfg = gen_cfg.cdtd
        train_imputed = dataset.require_imputed(dataset.train_imputed_df, "train_imputed_df")
        _cached_or_build(
            "cdtd",
            lambda seed, count: cdtd_backend.generate_cdtd(
                train_imputed,
                dataset.all_categorical_columns,
                dataset.target_column,
                dataset.target_is_categorical,
                count,
                seed,
                cdtd_cfg.env_dir,
                cdtd_cfg.source_dir,
                params=cdtd_cfg.params,
                fit_params=cdtd_cfg.fit_params,
                sample_params=cdtd_cfg.sample_params,
                class_prior=class_prior,
                pool_factor=cdtd_cfg.pool_factor,
                scratch_dir=sidecar_scratch_dir(dataset),
            ),
        )

    # ------------------------------------------------------------------
    # AIM and MST (differentially private; train split before imputation;
    # their own environment, no HPO, no class quotas)
    # ------------------------------------------------------------------
    if gen_cfg.dp.enabled:
        from synthdata.generation import dp_backend

        dp_cfg = gen_cfg.dp
        n_fitted = len(dataset.train_df)
        if dp_cfg.delta > 1 / max(n_fitted, 1) ** 2:
            logger.warning(
                "[dp] generation.dp.delta %g is above 1 / (train rows squared) = %.2g; NIST SP "
                "800-226 asks for a delta well below that",
                dp_cfg.delta,
                1 / max(n_fitted, 1) ** 2,
            )
        if gen_cfg.n_replicates > 1:
            logger.warning(
                "[dp] each of the %d replicates is a new fit of the mechanism on the same rows; "
                "releasing more than one adds their epsilons",
                gen_cfg.n_replicates,
            )
        for mechanism in dp_cfg.mechanisms:
            for epsilon in dp_cfg.epsilons:
                name = type(dp_cfg)(mechanisms=[mechanism], epsilons=[epsilon]).model_names()[0]

                def build(seed, count, mechanism=mechanism, epsilon=epsilon):
                    scored, release, report = dp_backend.generate_dp(
                        cfg,
                        dataset,
                        mechanism,
                        epsilon,
                        count,
                        seed,
                        scratch_dir=sidecar_scratch_dir(dataset),
                    )
                    return scored, {"release": release, "report": report}

                _cached_or_build(name, build, private=True)

    return _finish(output_dir, synthetic_datasets, _worker)


#: Endings of the figures ``plotting.generation_plots.save_model_comparison`` draws per set.
_FIGURE_SUFFIXES = ("_top_columns", "_filled", "")


def _archive_before_run(output_dir: Path, latest: dict, plots_dir: Path | None = None) -> None:
    """Move what this run would delete or leave misleading to ``superseded/<UTC time>/``.

    The failures list of the earlier run (this run writes its own), and the
    shareable copies in ``released/`` of sets this run does not ask for (a
    model taken out of the config, a replicate beyond a lowered
    ``n_replicates``, a tuned set whose search is now off), so ``released/``
    holds the current sets only; their real-against-synthetic figures under
    ``plots_dir/generation`` go the same way. Their scored CSVs stay where they are: they
    are still listed in the record, a later run that asks for them again
    reads them from cache and writes their shareable copies again, and
    evaluation, plots and the report read the current sets only
    (``record.current_csvs``).
    """
    archive_superseded(
        [output_dir / FAILURES_FILE],
        output_dir,
        "the failures of the earlier generation run; this run lists its own",
    )
    released = layout.released_dir(output_dir)
    not_current = [
        path
        for path in sorted([*released.glob("*.csv"), *released.glob(f"*{PRIVACY_RECORD_SUFFIX}")])
        if not record.in_latest_run(
            latest, path.stem.removesuffix("_recorded_values").removesuffix("_privacy")
        )
    ]
    archive_superseded(
        not_current,
        output_dir,
        "shareable copies of sets that are not part of this run (model, replicate or search no "
        "longer configured); released/ holds the current sets only",
    )
    if plots_dir is None or not (plots_dir / "generation").is_dir():
        return
    known = set(latest.get("datasets", {})) | set(latest.get("adopted", []))
    figures = []
    for path in sorted((plots_dir / "generation").glob("*.*")):
        name = next(
            path.stem.removesuffix(suffix)
            for suffix in _FIGURE_SUFFIXES
            if path.stem.endswith(suffix)
        )
        # Only figures of sets this experiment recorded: anything else in the
        # folder (the differences table, a file put there by hand) is left.
        if name in known and not record.in_latest_run(latest, name):
            figures.append(path)
    archive_superseded(
        figures,
        plots_dir,
        "figures of sets that are not part of this generation run (model, replicate or search "
        "no longer configured)",
    )


def _archive_set(output_dir: Path, name: str, reason: str, class_sampling_path: Path) -> None:
    """Move the set ``name`` an earlier fit left, with its shareable copy, to ``superseded/``.

    The generation record and the class-sampling table are copied next to it
    as they were before this run changed them: the record holds the SHA-256
    of the archived CSV, the table its class quotas.
    """
    files = [
        output_dir / f"{name}.csv",
        layout.released_dir(output_dir) / f"{name}.csv",
        layout.released_dir(output_dir) / f"{name}_recorded_values.csv",
        layout.released_dir(output_dir) / f"{name}{PRIVACY_RECORD_SUFFIX}",
    ]
    if not any(path.exists() for path in files):
        return
    # Model processes rewrite the class-sampling table under this lock.
    with FileLock(f"{class_sampling_path}.lock"):
        archive_superseded(
            [record.record_path(output_dir), class_sampling_path],
            output_dir,
            "as it was before this run fitted sets again (copy)",
            copy=True,
        )
    archive_superseded(files, output_dir, f"{name} is fitted again: {reason}")


def _plot_generated(plot_callback, experiment, name, df, extra) -> None:
    """Call ``plot_callback`` for one generated dataset; a failed plot never stops generation."""
    if plot_callback is None:
        return
    try:
        plot_callback(name, df, extra)
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        # Skip just this figure, but persist the skip to the experiment
        # manifest so it's visible from the output directory, not just the console.
        logger.warning("[%s] plot callback failed: %s", name, exc)
        if experiment is not None:
            experiment.record(
                "generation_plot_failed",
                model=name,
                # Not its text, which can quote a value: the manifest can be shared.
                error_type=type(exc).__name__,
            )


def _finish(output_dir, synthetic_datasets: dict, _worker: bool) -> dict:
    """Log what was generated and, in the parent, which models failed."""
    logger.info(
        "Generated/loaded %d synthetic datasets: %s",
        len(synthetic_datasets),
        sorted(synthetic_datasets),
    )
    failures = read_failures(output_dir) if not _worker else {}
    if failures:
        logger.error(
            "[generation] %d model(s) failed and are left out of evaluation: %s (listed in %s; "
            "a rerun of the same experiment redoes only these)",
            len(failures),
            ", ".join(sorted(failures)),
            output_dir / FAILURES_FILE,
        )
    return synthetic_datasets
