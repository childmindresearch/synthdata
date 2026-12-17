"""Experiment tracking: every pipeline run is versioned, tagged, and logged.

`synthdata-generate` starts a new :class:`Experiment` each time it runs (a
timestamped id, optionally suffixed with a user-supplied ``--tag``, or an
explicit ``--experiment-id`` to resume/extend a previous one), and nests its
synthetic-data output under
``generation.output_dir/data_v_<dataset-version>/exp_v_<experiment_id>/``. That experiment
id is recorded as the "latest" experiment for this dataset *version*, so
`synthdata-evaluate` and `synthdata-plot` automatically pick it up (nesting
their own artifacts the same way) without the user needing to pass it again --
unless they explicitly want to target a different, earlier experiment via
``--experiment-id``.

A JSON manifest at
``<generation.output_dir>/../experiments/data_v_<dataset-version>/exp_v_<experiment_id>/manifest.json``
records what each stage produced (dataset version, git commit, artifact paths)
and its provenance (:func:`synthdata.utils.provenance`: commit, submodule
SHAs, lockfile hash, installed packages, torch/CUDA build, GPUs) plus the hash
of the config it ran with, so any artifact can be traced back to exactly the
code, environment and settings that produced it.
"""

import dataclasses
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from synthdata.config import Config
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


def dataset_plots_dir(cfg: Config) -> Path:
    """Return the version-scoped destination for dataset-level QA figures."""
    return ensure_dir(Path(cfg.plots.output_dir) / dataset_version_scope(cfg) / "dataset")


def imputation_output_dir(cfg: Config) -> Path:
    """Return the version-scoped folder for imputation reports.

    ``output/<dataset>/imputation/data_v_<version>/``, next to the stage folders
    of ``generation.output_dir``. The imputed data itself stays under
    ``data.data_dir`` (see :meth:`synthdata.data.Dataset.paths`).
    """
    return ensure_dir(imputation_output_path(cfg))


def imputation_output_path(cfg: Config) -> Path:
    """:func:`imputation_output_dir` without creating the folder, for read-only commands."""
    return Path(cfg.generation.output_dir).parent / "imputation" / dataset_version_scope(cfg)


def _experiments_root(cfg: Config) -> Path:
    return Path(cfg.generation.output_dir).parent / "experiments" / dataset_version_scope(cfg)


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
    #: Version-scoped imputation reports (:func:`imputation_output_dir`),
    #: resolved before the scripts nest ``generation.output_dir`` under the
    #: experiment, which would otherwise move it.
    imputation_dir: Path | None = None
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


def _config_json(cfg: Config) -> str:
    return json.dumps(dataclasses.asdict(cfg), indent=2, default=str)


def config_hash(cfg: Config) -> str:
    """SHA-256 of the config's values (key order ignored)."""
    canonical = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _build_experiment(experiment_id: str, cfg: Config, read_only: bool = False) -> Experiment:
    """The experiment's folders and record. ``read_only`` creates and writes nothing."""
    scope = dataset_version_scope(cfg)
    experiment_scope = f"exp_v_{experiment_id}"
    experiment_root = _experiments_root(cfg) / experiment_scope
    manifest_path = experiment_root / "manifest.json"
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

    generation_dir = Path(cfg.generation.output_dir) / scope / experiment_scope
    evaluation_dir = Path(cfg.evaluation.output_dir) / scope / experiment_scope
    plots_dir = Path(cfg.plots.output_dir) / scope / experiment_scope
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
    path = ensure_dir(_experiments_root(cfg)) / _LATEST_FILENAME
    with open(path, "w") as f:
        json.dump({"experiment_id": experiment_id}, f, indent=2)


def _read_latest_pointer(cfg: Config) -> str | None:
    path = _experiments_root(cfg) / _LATEST_FILENAME
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f).get("experiment_id")


def existing_experiment_id(cfg: Config) -> str | None:
    """The id :func:`load_experiment` would load, if that experiment has a manifest.

    For read-only commands (``synthdata-export``): :func:`load_experiment`
    creates the folders of an id it is given, so a mistyped id would leave an
    empty experiment behind.
    """
    experiment_id = cfg.experiment.id or _read_latest_pointer(cfg)
    if experiment_id is None:
        return None
    manifest = _experiments_root(cfg) / f"exp_v_{experiment_id}" / "manifest.json"
    return experiment_id if manifest.exists() else None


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
