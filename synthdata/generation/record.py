"""What an experiment's cached generation outputs were made from.

Synthetic CSVs, Optuna studies and best params are cached per experiment and
found again by name alone, so on their own they cannot tell a rerun with the
same settings from one where the seed, the split, the imputation or a model's
settings changed. ``generation_record.json``, in the experiment's generation
folder, closes that gap. It holds:

- ``data``: fingerprints of the split and of the imputed frames the
  generators read, and a digest of the column roles;
- ``settings``: the run-wide settings every dataset depends on (seed, rows,
  class quotas);
- ``units``: per model, the settings its fits depend on (``model``), the
  settings its HPO search depends on (``search``, None without a search) and
  the fingerprint of that search;
- ``latest``: the models, searches and replicate count of the latest
  generation run;
- ``datasets``: the SHA-256 of every synthetic CSV a run wrote or loaded
  from cache;
- ``adopted``: only in a folder taken over from an older version, the CSVs
  that were in it then and have no entry in ``datasets`` yet.

:func:`check_and_record` runs at the start of the generation stage and stops
it (:class:`StaleOutputsError`) when the folder holds outputs made from
something else. Evaluation and plots read :func:`current_csvs` (the recorded
sets that belong to the latest run's models and replicates) instead of every
CSV in the folder, and evaluation calls :func:`check_data` so synthetic data
is never scored against a split it was not made from.

Only values a run needs to be resumable may differ: trial and time budgets
(:data:`BUDGET_KEYS`), the model list, the replicate count, compute settings
and paths. No column name or data value is written to the file.
"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from filelock import FileLock

from synthdata.config import Config
from synthdata.data import Dataset, dataframe_fingerprint, file_fingerprint
from synthdata.utils import archive_superseded, get_logger, load_json, split_replicate_name

logger = get_logger(__name__)

RECORD_FILE = "generation_record.json"
#: Raised when the layout of the record or the meaning of a field changes.
RECORD_VERSION = 1

#: ``generation.hpo`` keys a resumed search may change: they say how long to
#: search or where the results are kept, not what a trial fits or how it is
#: scored. Every other key is part of the search fingerprint, so a key added
#: later is checked unless it is listed here.
BUDGET_KEYS = (
    "enabled",
    "n_trials",
    "timeout_seconds",
    "n_trials_per_model",
    "timeout_seconds_per_model",
    "stage_time_limit_hours",
    "storage",
    "best_params_path",
)
#: ``generation.hpo`` keys that hold one entry per model.
_PER_MODEL_KEYS = ("epoch_ranges", "search_params")
#: Sidecar generator keys that locate an environment, not a setting of the model.
_PATH_KEYS = ("enabled", "env_dir", "source_dir")
#: Fingerprints of imputed frames. One is None until the frame exists (no
#: imputation yet for a model that reads the raw split, or no search-phase
#: imputation while HPO is off), and nothing cached can depend on a frame that
#: did not exist, so None on either side is not a difference.
_IMPUTED_KEYS = ("train_imputed", "search_imputed", "full_imputed")
#: Data fingerprints evaluation needs to match (:func:`check_data`). The
#: column roles may differ there (evaluation has roles of its own), and the
#: search-phase imputation is read by HPO only.
_EVALUATION_DATA_KEYS = (
    "source",
    "train_split",
    "test_split",
    "tuning_split",
    "train_imputed",
    "full_imputed",
)
#: Stands for "key not there", so a missing key and a null value differ.
_ABSENT = "<absent>"


class StaleOutputsError(RuntimeError):
    """The experiment's cached outputs were not made from the current data or settings."""


def _synthdata_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("synthdata")
    except PackageNotFoundError:  # a source tree that is not installed
        return "unknown"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _plain(value):
    """``value`` as it comes back from JSON, so stored and current values compare equal."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _imputed_fingerprint(frame: pd.DataFrame | None) -> str | None:
    # Row labels are left out: which rows a frame holds is fixed by the split
    # fingerprints, and the labels of a loaded imputed frame are not stable
    # (positions or the source labels, depending on how it was loaded).
    return None if frame is None else dataframe_fingerprint(frame.reset_index(drop=True))


def data_fingerprint(dataset: Dataset) -> dict:
    """Fingerprints of everything in ``dataset`` that generation reads."""
    roles = {
        "target_column": dataset.target_column,
        "target_is_categorical": dataset.target_is_categorical,
        "feature_columns": list(dataset.feature_columns),
        "nominal_columns": sorted(dataset.nominal_columns),
        "ordinal_columns": sorted(dataset.ordinal_columns),
        "ordinal_orders": dataset.ordinal_category_orders,
        "sensitive_columns": sorted(dataset.sensitive_columns),
        "protected_columns": sorted(dataset.protected_columns),
        "protected_bins": dataset.protected_bins,
        "missing_indicator_columns": dataset.missing_indicator_columns,
        "missing_block_columns": dataset.missing_block_columns,
    }
    return {
        "dataset_version": dataset.version,
        "variable_schema": dataset.variable_schema_fingerprint,
        "source": dataset.source_fingerprint,
        "train_split": dataframe_fingerprint(dataset.train_df),
        "test_split": dataframe_fingerprint(dataset.test_df),
        "tuning_split": dataframe_fingerprint(dataset.tuning_df),
        "train_imputed": _imputed_fingerprint(dataset.train_imputed_df),
        "search_imputed": _imputed_fingerprint(dataset.search_imputed_df),
        "full_imputed": _imputed_fingerprint(dataset.full_imputed_df),
        # A digest: the record never holds column names.
        "column_roles": _digest(roles),
    }


def run_settings(cfg: Config) -> dict:
    """The settings every synthetic dataset of the run depends on."""
    return _plain(
        {
            "seed": cfg.seed,
            "n_samples": cfg.generation.n_samples,
            "match_class_prior": cfg.generation.match_class_prior,
            "remask_synthetic": cfg.imputation.missing_indicators.remask_synthetic,
        }
    )


def _search_settings(cfg: Config, unit: str) -> dict:
    hpo = dataclasses.asdict(cfg.generation.hpo)
    settings = {key: value for key, value in hpo.items() if key not in BUDGET_KEYS}
    for key in _PER_MODEL_KEYS:
        settings[key] = hpo[key].get(unit)
    # The fixed XGBoost that scores every trial.
    settings["xgboost_params"] = cfg.evaluation.xgboost_params
    return settings


def unit_settings(cfg: Config, unit: str) -> dict:
    """``{"model": ..., "search": ...}`` for one unit of ``generation_units``.

    ``model`` is what the unit's untuned fits depend on, ``search`` what its
    HPO search (and so its tuned fits) depends on, None when it has no search.
    """
    from synthdata.generation import hpo as hpo_mod

    gen = cfg.generation
    searched = False
    if unit in gen.synthcity.names and gen.synthcity.enabled:
        from synthdata.generation import synthcity_backend as sc

        # The top of the searched range caps the untuned training length.
        model = {"family": "synthcity", "epoch_range": gen.hpo.epoch_ranges.get(unit)}
        # Before 0.57.0 the library's own range did not cap it, and an entry for
        # a model without n_iter (ARF) did nothing. Only the models this changed
        # get the key, so other cached sets stay valid.
        listed = unit in gen.hpo.epoch_ranges
        if unit in sc.LENGTH_PARAMS or not (listed or unit in sc.EPOCH_RANGE_DEFAULTS):
            try:
                capped = sc.untuned_params(unit, gen.hpo)
            except Exception:  # noqa: BLE001 - a plugin that does not load fails in its own fit
                capped = {}
            if capped or listed:
                model["untuned_length"] = capped
        searched = True
    elif unit.startswith("tabpfn_"):
        model = {"family": "tabpfn", "model_version": gen.tabpfn.model_version}
    elif unit.startswith("tabpfgen_"):
        variant = unit.removeprefix("tabpfgen_")
        model = {
            "family": "tabpfgen",
            "model_version": gen.tabpfn.model_version,
            "params": getattr(gen.tabpfgen, f"{variant}_params", None),
        }
        # The limit is recorded only where it can shorten the untuned fit (1000
        # steps unless the params say otherwise), so other cached sets stay valid.
        steps = (model["params"] or {}).get("n_sgld_steps", 1000)
        if unit in gen.hpo.epoch_ranges and gen.hpo.epoch_ranges[unit][1] < steps:
            model["epoch_range"] = gen.hpo.epoch_ranges[unit]
        searched = True
    elif unit in ("tabularargn", "cdtd"):
        sidecar = dataclasses.asdict(getattr(gen, unit))
        model = {"family": unit} | {k: v for k, v in sidecar.items() if k not in _PATH_KEYS}
    elif gen.dp.enabled and unit in gen.dp.model_names():
        # Everything but the lists of mechanisms and budgets, which only
        # decide which units there are (the unit's name holds its own).
        settings = dataclasses.asdict(gen.dp)
        skipped = (
            *_PATH_KEYS,
            "mechanisms",
            "epsilons",
            "mst_params",
            "aim_params",
            "domain_path",
        )
        model = {"family": "dp", "unit": unit} | {
            k: v for k, v in settings.items() if k not in skipped
        }
        # The arguments the unit's own mechanism runs with, defaults included.
        model["params"] = gen.dp.params_for(unit.split("_eps")[0])
        # A domain file of its own is not part of the schema's fingerprint:
        # its content, not its path, decides whether a cached set still holds.
        if gen.dp.domain == "schema" and gen.dp.domain_path:
            model["domain_file"] = file_fingerprint(gen.dp.domain_path)
    else:
        raise ValueError(f"unknown generation unit {unit!r}")
    searched = searched and gen.hpo.enabled and hpo_mod.model_budget(gen.hpo, unit)[0] > 0
    return _plain({"model": model, "search": _search_settings(cfg, unit) if searched else None})


def _flat(value, prefix: str = "") -> dict:
    if isinstance(value, dict) and value:
        flat = {}
        for key, item in value.items():
            flat.update(_flat(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def _short(value) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= 80 else f"{text[:77]}..."


def _differences(label: str, stored, current) -> list[str]:
    old, new = _flat(stored, label), _flat(current, label)
    return [
        f"{key}: {_short(old.get(key, _ABSENT))} -> {_short(new.get(key, _ABSENT))}"
        for key in sorted(set(old) | set(new))
        if old.get(key, _ABSENT) != new.get(key, _ABSENT)
    ]


def _data_differences(stored: dict, current: dict, keys=None) -> list[str]:
    """Differences between two data fingerprints (see :data:`_IMPUTED_KEYS`)."""
    keys = list(current) if keys is None else keys
    skipped = {k for k in _IMPUTED_KEYS if stored.get(k) is None or current.get(k) is None}
    compared = [key for key in keys if key not in skipped]
    return _differences(
        "data",
        {key: stored.get(key, _ABSENT) for key in compared},
        {key: current.get(key, _ABSENT) for key in compared},
    )


def record_path(output_dir) -> Path:
    return Path(output_dir) / RECORD_FILE


def read_record(output_dir) -> dict | None:
    """The generation record of ``output_dir``, or None when it has none."""
    path = record_path(output_dir)
    return load_json(path) if path.exists() else None


def _save_record(output_dir, record: dict) -> None:
    # Written whole, then moved into place: parallel model processes read the
    # record without the lock, and a killed run must not leave half a file.
    path = record_path(output_dir)
    partial = path.with_name(f"{path.name}.tmp")
    with open(partial, "w") as f:
        json.dump(record, f, indent=2)
    os.replace(partial, path)


def _has_outputs(output_dir: Path) -> bool:
    return any(output_dir.glob("*.csv")) or any(
        (output_dir / name).exists() for name in ("optuna_studies.db", "hpo_best_params.json")
    )


def check_and_record(cfg: Config, dataset: Dataset, output_dir, units: list[str]) -> dict:
    """Stop when ``output_dir`` holds outputs made from other data or settings.

    Called once at the start of the generation stage (not by its per-model
    processes). Compares the data, the run settings and each current unit's
    settings with the record, raises :class:`StaleOutputsError` naming every
    difference, and otherwise writes the record back with this run's models,
    searches and replicate count as ``latest`` (see :func:`latest_datasets`).

    A folder with outputs and no record (made by an older version) cannot
    be checked: it is adopted with a warning and marked ``unverified``. A
    different synthdata version than the one that started the experiment is
    logged as a warning and listed under ``synthdata_versions``.
    """
    output_dir = Path(output_dir)
    current = {
        "data": data_fingerprint(dataset),
        "settings": run_settings(cfg),
        "units": {unit: unit_settings(cfg, unit) for unit in units},
    }
    version = _synthdata_version()
    with FileLock(f"{record_path(output_dir)}.lock"):
        existing = read_record(output_dir)
        before = _plain(existing) if existing is not None else None
        record: dict = existing or {
            "record_version": RECORD_VERSION,
            "units": {},
            "datasets": {},
        }
        if existing is None:
            if _has_outputs(output_dir):
                logger.warning(
                    "[generation] %s holds outputs but no %s (an experiment started with an "
                    "older synthdata): they cannot be checked against the current data and "
                    "settings and are reused as they are. Use a new experiment id if the seed, "
                    "split, imputation or generation settings changed since they were made",
                    output_dir,
                    RECORD_FILE,
                )
                record["unverified"] = True
                # The only CSVs without an entry that may still be read from cache.
                record["adopted"] = sorted(path.stem for path in output_dir.glob("*.csv"))
        else:
            if record.get("record_version") != RECORD_VERSION:
                raise StaleOutputsError(
                    f"{record_path(output_dir)} has record_version "
                    f"{record.get('record_version')!r}, this synthdata writes {RECORD_VERSION}: "
                    "its outputs cannot be checked. Use a new experiment id."
                )
            changed = _data_differences(record.get("data", {}), current["data"])
            changed += _differences("settings", record.get("settings"), current["settings"])
            for unit, settings in current["units"].items():
                stored = record["units"].get(unit)
                if stored is None:
                    continue
                changed += _differences(f"{unit}.model", stored["model"], settings["model"])
                if stored["search"] is not None and settings["search"] is not None:
                    changed += _differences(f"{unit}.search", stored["search"], settings["search"])
            if changed:
                raise StaleOutputsError(
                    f"The cached outputs in {output_dir} were made from different data or "
                    f"settings ({len(changed)} difference(s), recorded -> current):\n  "
                    + "\n  ".join(changed)
                    + "\nA rerun would mix old and new synthetic data, HPO trials and best "
                    "params under one experiment id. Start a new experiment (leave out "
                    "--experiment-id, or pass a new one), or restore the data and settings "
                    f"the experiment was started with (see {RECORD_FILE} and "
                    "config_snapshot.json)."
                )
            versions = record.get("synthdata_versions", [])
            if versions and version not in versions:
                logger.warning(
                    "[generation] this experiment was started with synthdata %s and is resumed "
                    "with %s: cached datasets and HPO trials were made by the older code",
                    versions[0],
                    version,
                )
        # An imputed frame that is not there now keeps its recorded fingerprint.
        data = dict(current["data"])
        for key in _IMPUTED_KEYS:
            if data[key] is None:
                data[key] = record.get("data", {}).get(key)
        record["data"], record["settings"] = data, current["settings"]
        for unit, settings in current["units"].items():
            stored = record["units"].get(unit, {})
            # A search turned off for this run keeps its recorded settings, so
            # turning it on again is still checked against them.
            search = settings["search"] if settings["search"] is not None else stored.get("search")
            record["units"][unit] = {
                "model": settings["model"],
                "search": search,
                "search_fingerprint": None
                if search is None
                else _digest([data, current["settings"], settings["model"], search]),
            }
        record["synthdata_versions"] = list(
            dict.fromkeys([*record.get("synthdata_versions", []), version])
        )
        record["latest"] = {
            "units": list(units),
            "searched": [u for u, settings in current["units"].items() if settings["search"]],
            "n_replicates": cfg.generation.n_replicates,
        }
        if existing is not None and _plain(record) != before:
            # The record as the earlier run left it (its models, replicates
            # and versions) is kept before this run's values replace them.
            archive_superseded(
                [record_path(output_dir)],
                output_dir,
                "as it was before this generation run changed it (copy)",
                copy=True,
            )
        _save_record(output_dir, record)
    return record


def search_fingerprint(output_dir, unit: str) -> str | None:
    """The recorded fingerprint of ``unit``'s HPO search (None without a record)."""
    record = read_record(output_dir) or {}
    return record.get("units", {}).get(unit, {}).get("search_fingerprint")


def record_dataset(output_dir, name: str, path) -> None:
    """Note that this run produced or loaded the synthetic CSV ``path`` as ``name``.

    Does nothing without a record (a direct call of a per-model worker).
    Parallel model processes share the file.
    """
    with FileLock(f"{record_path(output_dir)}.lock"):
        record = read_record(output_dir)
        if record is None:
            return
        record["datasets"][name] = {"sha256": file_fingerprint(path)}
        if name in record.get("adopted", []):
            record["adopted"].remove(name)
        _save_record(output_dir, record)


def forget_dataset(output_dir, name: str) -> None:
    """Drop ``name`` from the record, before it is fitted again.

    If the fit then fails, the CSV an earlier fit left is no longer a
    recorded set: evaluation does not score a model the run lists as failed,
    and a later run does not take that CSV for cached data
    (:func:`cache_is_trusted`).
    """
    with FileLock(f"{record_path(output_dir)}.lock"):
        record = read_record(output_dir)
        if record is None:
            return
        listed = record["datasets"].pop(name, None) is not None
        adopted = name in record.get("adopted", [])
        if adopted:
            record["adopted"].remove(name)
        if listed or adopted:
            _save_record(output_dir, record)


def cache_is_trusted(output_dir, name: str, path) -> tuple[bool, str]:
    """Whether the CSV ``path`` may be used as the cached set ``name``, and why not.

    A set the record lists must still have its recorded SHA-256. A CSV the
    record does not list was not written by a finished fit this record covers
    (a set whose refit failed or was interrupted, or a file put there by
    hand), so nothing ties it to the recorded data and settings and it is not
    used. The one exception is a CSV that was already in a folder taken over
    from an older version (``adopted``): it is used as it is, as the warning
    at adoption says, until it is fitted again. No record at all (a direct
    call of a per-model worker): nothing to check.
    """
    record = read_record(output_dir)
    if record is None:
        return True, ""
    entry = record.get("datasets", {}).get(name)
    if entry is not None:
        if file_fingerprint(path) == entry["sha256"]:
            return True, ""
        return False, f"it changed after it was written (its SHA-256 differs from {RECORD_FILE})"
    if name in record.get("adopted", []):
        return True, ""
    return False, (
        f"{RECORD_FILE} has no entry for it (a fit of it did not finish, or the file was not "
        "written by this experiment)"
    )


def recorded_sha256(output_dir, name: str) -> str | None:
    """The SHA-256 recorded for the synthetic CSV ``name``, or None."""
    record = read_record(output_dir) or {}
    return record.get("datasets", {}).get(name, {}).get("sha256")


def in_latest_run(record: dict, name: str) -> bool:
    """Whether the set ``name`` (``<model>[_hpo]__rep<n>``) is one the latest run asks for.

    Its model is one of that run's models, its replicate is within that
    run's ``n_replicates`` and, for a tuned set, the model's search was on.
    """
    latest = record.get("latest", {})
    units, searched = set(latest.get("units", [])), set(latest.get("searched", []))
    base, replicate = split_replicate_name(name)
    tuned = base.endswith("_hpo") and base not in units
    unit = base.removesuffix("_hpo") if tuned else base
    return (
        unit in units
        and replicate < latest.get("n_replicates", 0)
        and (not tuned or unit in searched)
    )


def latest_datasets(output_dir) -> dict[str, str] | None:
    """``{name: sha256}`` of the recorded sets that belong to the latest generation run.

    A recorded set belongs to it when its model is one of that run's models,
    its replicate is within that run's ``n_replicates`` and, for a tuned set
    (``<model>_hpo``), the model's search was on. Sets the run loaded from
    cache count like the ones it fitted, and so do sets a run that was
    interrupted had not reached yet: every recorded set was made from the
    recorded data and settings. None when the folder has no record (an
    experiment started with an older version), in which case every CSV in it
    has to be taken as it is.
    """
    record = read_record(output_dir)
    if record is None:
        return None
    return {
        name: entry["sha256"]
        for name, entry in record.get("datasets", {}).items()
        if in_latest_run(record, name)
    }


def current_csvs(output_dir) -> list[Path]:
    """The synthetic CSVs of ``output_dir`` to evaluate or plot, each verified.

    With a record: the sets of :func:`latest_datasets` only. Any other CSV (a
    set of a model or replicate the latest run no longer has, or one a failed
    refit left behind) is skipped with a warning, and a CSV whose bytes no
    longer match its recorded SHA-256 raises :class:`StaleOutputsError`.
    Without a record: every CSV, with a warning.
    """
    output_dir = Path(output_dir)
    paths = sorted(output_dir.glob("*.csv"))
    latest = latest_datasets(output_dir)
    if latest is None:
        if paths:
            logger.warning(
                "%s has no %s (an experiment started with an older synthdata): every CSV in it "
                "is read, whatever data and settings it was made from",
                output_dir,
                RECORD_FILE,
            )
        return paths
    stale = [path.name for path in paths if path.stem not in latest]
    if stale:
        logger.warning(
            "skipping %d synthetic CSV(s) that are not sets of the latest generation run (a "
            "model or replicate it no longer has, or a set whose refit failed): %s",
            len(stale),
            ", ".join(stale),
        )
    kept = [path for path in paths if path.stem in latest]
    changed = [path.name for path in kept if file_fingerprint(path) != latest[path.stem]]
    if changed:
        raise StaleOutputsError(
            f"{len(changed)} synthetic CSV(s) in {output_dir} changed after generation wrote "
            f"them (SHA-256 differs from {RECORD_FILE}): {', '.join(changed)}. Rerun the "
            "generate stage, which refits them."
        )
    return kept


def check_data(dataset: Dataset, output_dir) -> None:
    """Stop when the synthetic data in ``output_dir`` was made from another split.

    Used by evaluation: scoring synthetic data on a holdout drawn after it
    was generated can put its training rows in the holdout. The column roles
    are not compared (evaluation may set its own). No record: nothing to check
    (:func:`current_csvs` warns).
    """
    record = read_record(output_dir)
    if record is None:
        return
    changed = _data_differences(
        record.get("data", {}), data_fingerprint(dataset), _EVALUATION_DATA_KEYS
    )
    if changed:
        raise StaleOutputsError(
            f"The synthetic data in {output_dir} was generated from a different split or "
            f"imputation than the one loaded now ({len(changed)} difference(s), recorded -> "
            "current):\n  " + "\n  ".join(changed) + "\nEvaluating it could score a model on "
            "rows it was trained on. Rerun the generate stage under a new experiment id."
        )
