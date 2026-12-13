"""Experiment tracking: every pipeline run is versioned, tagged, and logged.

`synthdata-generate` starts a new :class:`Experiment` each time it runs (a
timestamped id, optionally suffixed with a user-supplied ``--tag``, or an
explicit ``--experiment-id`` to resume/extend a previous one). Everything the
experiment produces is in one folder,
``<output_dir>/data_v_<dataset-version>/exp_v_<experiment_id>/``, with one
subfolder per stage (see :mod:`synthdata.layout` for the whole tree). The id
is recorded as the "latest" experiment for this dataset *version*, so
`synthdata-evaluate` and `synthdata-plot` pick it up without the user passing
it again -- unless they target an earlier experiment via ``--experiment-id``.

``manifest.json`` in the experiment folder records what each stage produced
(dataset version, git commit, artifact paths) and its provenance
(:func:`synthdata.utils.provenance`: commit, submodule SHAs, lockfile hash,
installed packages, torch/CUDA build, GPUs) plus the hash of the config it
ran with, so any artifact can be traced back to exactly the code, environment
and settings that produced it.

Experiments made before 0.46.0 are spread over one tree per stage
(``synthetic_data/``, ``evaluation/``, ``plots/``, ``experiments/``). They are
found and used where they are (:func:`experiment_paths`); nothing moves unless
``synthdata-migrate-layout`` is run.
"""

import dataclasses
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from synthdata import layout
from synthdata.config import Config, pin_output_dirs
from synthdata.utils import ensure_dir, get_logger, git_commit, provenance

logger = get_logger(__name__)

_LATEST_FILENAME = "latest.json"
_UNVERSIONED_ARTIFACT_SCOPE = "data_v_unversioned"


def _data_version_scope_label(version: str | None) -> str:
    """Return the human-readable directory label for a dataset version."""
    return f"data_v_{version or 'unversioned'}"


def _timestamp_id(tag: str | None = None) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{tag}" if tag else ts


def dataset_version_scope(cfg: Config) -> str:
    """Return a path-safe, stable scope for artifacts derived from this dataset.

    The configured version is deliberately a directory component: changing it
    must create a new artifact lineage rather than reuse cached outputs from a
    prior dataset revision. ``None`` remains supported but is explicitly
    segregated under ``unversioned`` so it cannot collide with versioned runs.
    """
    version = cfg.data.version
    if version is None:
        return _UNVERSIONED_ARTIFACT_SCOPE
    if (
        not isinstance(version, str)
        or not version
        or Path(version).name != version
        or version in {".", ".."}
    ):
        raise ValueError(
            "data.version must be a non-empty, path-safe label without path separators; "
            f"got {version!r}."
        )
    return _data_version_scope_label(version)


def output_root(cfg: Config) -> Path:
    """The folder all outputs of this dataset are under.

    ``output_dir``, or for a config that does not give it (from before 0.46.0,
    or built in code) the parent of ``generation.output_dir``.
    """
    if cfg.output_dir is not None:
        return Path(cfg.output_dir)
    return Path(cfg.generation.output_dir).parent


def legacy_stage_dir(cfg: Config, stage: str) -> Path:
    """The ``stage`` tree (``generation``, ``evaluation``, ``plots``) of the layout before 0.46.0.

    The folder the config named, also after a command pointed the stage key
    at one experiment (:func:`synthdata.config.pin_output_dirs`).
    """
    if cfg.legacy_stage_dirs is not None:
        return Path(cfg.legacy_stage_dirs[stage])
    return Path(getattr(cfg, stage).output_dir)


def legacy_root(cfg: Config) -> Path:
    """Where the layout before 0.46.0 kept ``experiments/``, ``imputation/`` and ``logs/``.

    The folder above the generation tree. It is the output root unless a
    config gives ``output_dir`` and keeps ``generation.output_dir`` elsewhere.
    """
    return legacy_stage_dir(cfg, layout.GENERATION).parent


def version_root(cfg: Config) -> Path:
    """``<output_dir>/data_v_<version>/``: the experiments and data-level outputs of one data version."""
    return output_root(cfg) / dataset_version_scope(cfg)


def legacy_dataset_dirs(cfg: Config) -> tuple[Path, Path]:
    """``(reports, plots)`` of the data-level outputs in the layout before 0.46.0."""
    scope = dataset_version_scope(cfg)
    return (
        legacy_root(cfg) / "imputation" / scope,
        legacy_stage_dir(cfg, layout.PLOTS) / scope / layout.DATASET_DIRNAME,
    )


#: Study folders of ``synthdata-imputation-benchmark``. Its default folder is
#: the earlier layout's reports folder, and it is no data-level report.
BENCHMARK_PREFIX = "benchmark_"


def has_legacy_dataset_outputs(folder: Path) -> bool:
    """Whether ``folder`` (one of :func:`legacy_dataset_dirs`) holds outputs of the earlier layout."""
    return folder.is_dir() and any(
        not entry.name.startswith(BENCHMARK_PREFIX) for entry in folder.iterdir()
    )


def dataset_dirs(cfg: Config) -> tuple[Path, Path]:
    """``(reports, plots)`` folders of the data-level outputs, without creating them.

    ``dataset/reports`` and ``dataset/plots`` under :func:`version_root`. A
    data version whose reports or figures were written by an earlier synthdata
    (and not yet moved by ``synthdata-migrate-layout``) keeps using those
    folders, so its outputs stay in one place.
    """
    new = version_root(cfg) / layout.DATASET_DIRNAME
    if (new / layout.MIGRATION_MARKER).is_file():
        raise RuntimeError(
            f"The data-level outputs are half moved into {new} "
            f"({layout.MIGRATION_MARKER} is still there). Run `synthdata-migrate-layout` "
            "again to finish the move."
        )
    legacy = legacy_dataset_dirs(cfg)
    if not new.is_dir() and any(has_legacy_dataset_outputs(folder) for folder in legacy):
        return legacy
    return new / "reports", new / "plots"


def dataset_plots_dir(cfg: Config) -> Path:
    """Return the version-scoped destination for dataset-level QA figures."""
    return ensure_dir(dataset_dirs(cfg)[1])


def imputation_output_path(cfg: Config) -> Path:
    """:func:`imputation_output_dir` without creating the folder, for read-only commands."""
    return dataset_dirs(cfg)[0]


def imputation_output_dir(cfg: Config) -> Path:
    """Return the version-scoped folder for the data and imputation reports.

    The imputed data itself stays under ``data.data_dir`` (see
    :meth:`synthdata.data.Dataset.paths`).
    """
    return ensure_dir(dataset_dirs(cfg)[0])


def _legacy_experiments_root(cfg: Config) -> Path:
    return legacy_root(cfg) / "experiments" / dataset_version_scope(cfg)


@dataclasses.dataclass(frozen=True)
class ExperimentPaths:
    """Where one experiment's files are; see :func:`experiment_paths`."""

    #: The experiment folder; None in the layout before 0.46.0, which has none.
    root: Path | None
    generation_dir: Path
    evaluation_dir: Path
    plots_dir: Path
    manifest_path: Path
    #: Folder of the config snapshots.
    config_dir: Path

    @property
    def legacy(self) -> bool:
        return self.root is None


def legacy_experiment_paths(cfg: Config, experiment_id: str) -> ExperimentPaths:
    """An experiment's folders in the layout before 0.46.0 (one tree per stage)."""
    scope = dataset_version_scope(cfg)
    leaf = f"{layout.EXPERIMENT_PREFIX}{experiment_id}"
    records = _legacy_experiments_root(cfg) / leaf
    return ExperimentPaths(
        root=None,
        generation_dir=legacy_stage_dir(cfg, layout.GENERATION) / scope / leaf,
        evaluation_dir=legacy_stage_dir(cfg, layout.EVALUATION) / scope / leaf,
        plots_dir=legacy_stage_dir(cfg, layout.PLOTS) / scope / leaf,
        manifest_path=records / layout.MANIFEST_FILENAME,
        config_dir=records,
    )


def new_experiment_root(cfg: Config, experiment_id: str) -> Path:
    """The folder of an experiment in the one-folder-per-experiment layout."""
    return version_root(cfg) / f"{layout.EXPERIMENT_PREFIX}{experiment_id}"


def new_experiment_paths(cfg: Config, experiment_id: str) -> ExperimentPaths:
    """An experiment's folders in the one-folder-per-experiment layout."""
    root = new_experiment_root(cfg, experiment_id)
    return ExperimentPaths(
        root=root,
        generation_dir=root / layout.GENERATION,
        evaluation_dir=root / layout.EVALUATION,
        plots_dir=root / layout.PLOTS,
        manifest_path=root / layout.MANIFEST_FILENAME,
        config_dir=root / layout.CONFIG_DIRNAME,
    )


def experiment_paths(cfg: Config, experiment_id: str) -> ExperimentPaths:
    """Where the experiment ``experiment_id`` is (or will be), without creating anything.

    A new experiment gets one folder. An experiment that an earlier synthdata
    wrote, one tree per stage, is used where it is: its outputs are evidence
    and are not moved behind the user's back (``synthdata-migrate-layout``
    moves them on request).
    """
    new = new_experiment_paths(cfg, experiment_id)
    assert new.root is not None
    if new.root.is_dir():
        return new
    legacy = legacy_experiment_paths(cfg, experiment_id)
    if legacy.manifest_path.exists() or any(
        folder.is_dir() and any(folder.iterdir())
        for folder in (legacy.generation_dir, legacy.evaluation_dir)
    ):
        return legacy
    return new


@dataclasses.dataclass
class Experiment:
    """A single versioned pipeline run.

    Use :meth:`record` after each stage (generation/evaluation/plots) to
    append an entry to this experiment's ``manifest.json``.
    """

    id: str
    tag: str | None
    dataset_name: str
    dataset_version: str | None
    generation_dir: Path
    evaluation_dir: Path
    plots_dir: Path
    manifest_path: Path
    created_at: str
    git_commit: str | None
    #: Version-scoped data and imputation reports (:func:`imputation_output_dir`).
    imputation_dir: Path | None = None
    #: The experiment folder (None for an experiment in the layout before 0.46.0).
    root: Path | None = None
    #: Version-scoped data and imputation figures (:func:`dataset_plots_dir`).
    dataset_plots_dir: Path | None = None
    #: Folder of this experiment's config snapshots.
    config_dir: Path | None = None

    @property
    def report_path(self) -> Path:
        """``report.md`` of this experiment."""
        return layout.report_path(self.evaluation_dir)

    @property
    def released_dir(self) -> Path:
        """The shareable synthetic datasets of this experiment."""
        return layout.released_dir(self.generation_dir)

    #: SHA-256 of this stage's config (``config_hash``); the config itself is
    #: in ``config_snapshot.json``, or ``config_snapshot_<hash[:12]>.json``
    #: when a later stage ran with a different one.
    config_sha256: str | None = None

    def record(self, stage: str, artifacts: dict[str, Any] | None = None, **extra: Any) -> None:
        """Append a stage entry to this experiment's manifest.json."""
        entry = {
            "stage": stage,
            "timestamp": datetime.now(UTC).isoformat(),
            "git_commit": git_commit(),
            "config_sha256": self.config_sha256,
            "provenance": provenance(),
            "artifacts": artifacts or {},
            **extra,
        }
        manifest = self._load_manifest()
        manifest.setdefault("runs", []).append(entry)
        self._save_manifest(manifest)
        logger.info("[experiment %s] recorded stage=%s", self.id, stage)

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            with open(self.manifest_path) as f:
                return json.load(f)
        return {
            "experiment_id": self.id,
            "tag": self.tag,
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "created_at": self.created_at,
            "git_commit": self.git_commit,
            "runs": [],
        }

    def _save_manifest(self, manifest: dict) -> None:
        ensure_dir(self.manifest_path.parent)
        with open(self.manifest_path, "w") as f:
            json.dump(manifest, f, indent=2, default=str)


def _config_values(cfg: Config) -> dict:
    """The config's values as the snapshot and the hash hold them.

    Left out is what :func:`synthdata.config.pin_output_dirs` derives from the
    other keys (the remembered stage folders, and an ``output_dir`` that is
    the folder above the generation tree anyway), so the same config file
    gives the hash it gave before those existed.
    """
    values = dataclasses.asdict(cfg)
    values.pop("legacy_stage_dirs", None)
    if cfg.output_dir is None or Path(cfg.output_dir) == legacy_root(cfg):
        values.pop("output_dir", None)
    return values


def _config_json(cfg: Config) -> str:
    return json.dumps(_config_values(cfg), indent=2, default=str)


def config_hash(cfg: Config) -> str:
    """SHA-256 of the config's values (key order ignored)."""
    canonical = json.dumps(_config_values(cfg), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _build_experiment(experiment_id: str, cfg: Config, read_only: bool = False) -> Experiment:
    """The experiment's folders and record. ``read_only`` creates and writes nothing."""
    # Fixed before the commands point the stage folders of the config at the experiment.
    pin_output_dirs(cfg)
    paths = experiment_paths(cfg, experiment_id)
    interrupted = paths.config_dir / layout.MIGRATION_MARKER
    if interrupted.is_file():
        raise RuntimeError(
            f"Experiment '{experiment_id}' is half moved into the one-folder-per-experiment "
            f"layout ({interrupted} is still there). Run `synthdata-migrate-layout` with "
            f"--experiment-id {experiment_id} again to finish the move."
        )
    manifest_path = paths.manifest_path
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        actual_identity = (manifest.get("dataset_name"), manifest.get("dataset_version"))
        expected_identity = (cfg.name, cfg.data.version)
        if actual_identity != expected_identity:
            raise ValueError(
                f"Refusing to resume experiment '{experiment_id}' at {manifest_path}: "
                f"manifest belongs to dataset {actual_identity[0]!r}@{actual_identity[1]!r}, "
                f"not {expected_identity[0]!r}@{expected_identity[1]!r}."
            )
    if paths.legacy:
        logger.info(
            "[experiment %s] uses the output layout from before 0.46.0 (one tree per stage); "
            "`synthdata-migrate-layout` moves it into one folder",
            experiment_id,
        )

    generation_dir, evaluation_dir, plots_dir = (
        paths.generation_dir,
        paths.evaluation_dir,
        paths.plots_dir,
    )
    experiment_root = paths.config_dir
    if not read_only:
        for folder in (generation_dir, evaluation_dir, plots_dir, experiment_root):
            ensure_dir(folder)

    experiment = Experiment(
        id=experiment_id,
        tag=cfg.experiment.tag,
        dataset_name=cfg.name,
        dataset_version=cfg.data.version,
        generation_dir=generation_dir,
        evaluation_dir=evaluation_dir,
        plots_dir=plots_dir,
        manifest_path=manifest_path,
        created_at=datetime.now(UTC).isoformat(),
        git_commit=git_commit(),
        imputation_dir=imputation_output_path(cfg) if read_only else imputation_output_dir(cfg),
        root=paths.root,
        dataset_plots_dir=dataset_dirs(cfg)[1],
        config_dir=paths.config_dir,
        config_sha256=config_hash(cfg),
    )

    if read_only:
        return experiment

    # The first stage's config is the snapshot; a later stage resumed with a
    # different config keeps its own copy, named by its hash, next to it.
    config_snapshot_path = experiment_root / "config_snapshot.json"
    if config_snapshot_path.exists():
        with open(config_snapshot_path) as f:
            first = json.dumps(json.load(f), sort_keys=True, default=str)
        if hashlib.sha256(first.encode()).hexdigest() != experiment.config_sha256:
            assert experiment.config_sha256 is not None
            config_snapshot_path = (
                experiment_root / f"config_snapshot_{experiment.config_sha256[:12]}.json"
            )
            # Whether the change makes cached outputs stale is decided by the
            # generation record (synthdata.generation.record), not here.
            logger.info(
                "[experiment %s] this stage's config differs from the one the experiment "
                "started with; saved as %s",
                experiment_id,
                config_snapshot_path.name,
            )
    if not config_snapshot_path.exists():
        config_snapshot_path.write_text(_config_json(cfg))

    return experiment


def _write_latest_pointer(cfg: Config, experiment_id: str) -> None:
    path = ensure_dir(version_root(cfg)) / _LATEST_FILENAME
    with open(path, "w") as f:
        json.dump({"experiment_id": experiment_id}, f, indent=2)


def _read_latest_pointer(cfg: Config) -> str | None:
    # The pointer an earlier synthdata wrote is read until a run writes the new one.
    for path in (
        version_root(cfg) / _LATEST_FILENAME,
        _legacy_experiments_root(cfg) / _LATEST_FILENAME,
    ):
        if path.exists():
            with open(path) as f:
                return json.load(f).get("experiment_id")
    return None


def existing_experiment_id(cfg: Config) -> str | None:
    """The id :func:`load_experiment` would load, if that experiment has a manifest.

    For read-only commands (``synthdata-export``): :func:`load_experiment`
    creates the folders of an id it is given, so a mistyped id would leave an
    empty experiment behind.
    """
    experiment_id = cfg.experiment.id or _read_latest_pointer(cfg)
    if experiment_id is None:
        return None
    return experiment_id if experiment_paths(cfg, experiment_id).manifest_path.exists() else None


def start_experiment(cfg: Config) -> Experiment:
    """Start (or explicitly resume) an experiment; used by `synthdata-generate`.

    If ``cfg.experiment.id`` is not set, a new timestamped id is generated
    (suffixed with ``cfg.experiment.tag`` if given) and recorded as the
    "latest" experiment for this dataset's output directory.
    """
    experiment_id = cfg.experiment.id or _timestamp_id(cfg.experiment.tag)
    experiment = _build_experiment(experiment_id, cfg)
    _write_latest_pointer(cfg, experiment_id)
    logger.info(
        "Experiment '%s' (tag=%s, dataset=%s@%s)",
        experiment.id,
        experiment.tag or "-",
        experiment.dataset_name,
        experiment.dataset_version or "unversioned",
    )
    return experiment


def load_experiment(cfg: Config, read_only: bool = False) -> Experiment:
    """Load a previously-started experiment; used by `synthdata-evaluate`/`synthdata-plot`.

    Resolution order: ``cfg.experiment.id`` if explicitly set, else the
    "latest" experiment started by `synthdata-generate` for this dataset's
    output directory. Raises if neither is available. ``read_only`` (for
    ``synthdata-export``) creates no folder and writes no config snapshot.
    """
    experiment_id = cfg.experiment.id or _read_latest_pointer(cfg)
    if experiment_id is None:
        raise FileNotFoundError(
            "No experiment found to load. Run `synthdata-generate` first, or pass "
            "--experiment-id to target a specific past experiment."
        )
    experiment = _build_experiment(experiment_id, cfg, read_only=read_only)
    logger.info(
        "Loaded experiment '%s' (tag=%s, dataset=%s@%s)",
        experiment.id,
        experiment.tag or "-",
        experiment.dataset_name,
        experiment.dataset_version or "unversioned",
    )
    return experiment
