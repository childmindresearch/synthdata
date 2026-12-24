"""Move outputs written before 0.46.0 into the one-folder-per-experiment layout.

    synthdata-migrate-layout --config configs/config_diabetes.yaml --dry-run
    synthdata-migrate-layout --config configs/config_diabetes.yaml --experiment-id 20261201T101500Z_baseline
    synthdata-migrate-layout --config configs/config_diabetes.yaml --all

Experiments of the earlier layout (one tree per stage: ``synthetic_data/``,
``evaluation/``, ``plots/``, ``experiments/``) keep working where they are, so
this command is never required. It moves the files of the chosen experiments,
and the data-level reports and figures of the config's data version, to the
places :mod:`synthdata.layout` describes. Nothing is deleted or overwritten;
see :mod:`synthdata.migrate` for what is recorded. The config must be the one
the experiments were run with (same ``data.version`` and output folders).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from filelock import FileLock, Timeout

from synthdata import sensitivity
from synthdata.config import load_config
from synthdata.experiment import (
    _build_experiment,
    dataset_dirs,
    legacy_root,
    new_experiment_paths,
    output_root,
    version_root,
)
from synthdata.migrate import (
    MIGRATION_RECORD,
    MigrationError,
    Relocator,
    legacy_experiment_ids,
    migrate_dataset_outputs,
    migrate_experiment,
    move_latest_pointer,
)
from synthdata.utils import archive_superseded, get_logger, one_archive_run

logger = get_logger("migrate_layout")


def _refresh_index(cfg, experiment, folder: Path) -> None:
    """Write ``sensitivity_index.csv`` in ``folder`` again for the new places.

    The index names each area's folder relative to itself, so the moved one
    describes the earlier layout: it is kept in ``superseded/`` first.
    """
    index = folder / sensitivity.INDEX_FILENAME
    if not index.is_file():
        return
    archive_superseded(
        [index],
        folder,
        "lists the folders of the layout before 0.46.0 (synthdata-migrate-layout wrote "
        "the index again for the new places)",
    )
    sensitivity.write_index_safely(cfg, experiment, sensitivity.data_folder(cfg))


@one_archive_run
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to the experiment's YAML config.")
    chosen = parser.add_mutually_exclusive_group()
    chosen.add_argument(
        "--experiment-id",
        action="append",
        default=[],
        help="Experiment to move (repeat for several).",
    )
    chosen.add_argument(
        "--all",
        action="store_true",
        help="Move every experiment of this data version that is still in the earlier layout.",
    )
    parser.add_argument(
        "--dataset-version", default=None, help="Override data.version from the config."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List what would move; change nothing."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dataset_version:
        cfg.data.version = args.dataset_version
    found = legacy_experiment_ids(cfg)
    if args.all:
        experiment_ids = found
    else:
        experiment_ids = list(dict.fromkeys(args.experiment_id))
        unknown = sorted(set(experiment_ids) - set(found))
        if unknown:
            raise SystemExit(
                f"Not in the earlier layout (already moved, or no such experiment): {unknown}. "
                f"Still in the earlier layout: {found or 'none'}."
            )
    if not experiment_ids and not args.dry_run and not args.all:
        logger.info(
            "No experiment chosen (--experiment-id or --all): only the data-level reports and "
            "figures are moved. Experiments still in the earlier layout: %s",
            found or "none",
        )

    # Not while a synthdata-run is writing to these folders. (A stage command
    # started by hand takes no lock: do not migrate while one is running.)
    locks = []
    try:
        for root in dict.fromkeys((output_root(cfg), legacy_root(cfg))):
            if not root.is_dir():
                continue
            if args.dry_run and not (root / "logs").is_dir():
                continue  # a dry run creates nothing
            (root / "logs").mkdir(exist_ok=True)
            lock = FileLock(str(root / "logs" / "run.lock"))
            try:
                lock.acquire(timeout=0)
            except Timeout:
                raise SystemExit(
                    f"A run is using {root} (its lock {root / 'logs' / 'run.lock'} is held). "
                    "Move its outputs after it finished."
                ) from None
            locks.append(lock)
        # Only what this command moves is mapped to a new place: a page that
        # links an experiment that stays must keep pointing where that one is.
        relocator = Relocator(cfg, experiment_ids)
        try:
            # Everything is planned before anything moves, so a move that cannot
            # be done (a target that exists, another dataset's experiment) stops
            # the command with every file still where it was.
            migrate_dataset_outputs(cfg, relocator, dry_run=True)
            for experiment_id in experiment_ids:
                migrate_experiment(cfg, experiment_id, relocator, dry_run=True)
            moved = migrate_dataset_outputs(cfg, relocator, dry_run=args.dry_run)
            if moved and not args.dry_run:
                _refresh_index(cfg, None, dataset_dirs(cfg)[0])
            for experiment_id in experiment_ids:
                moves = migrate_experiment(cfg, experiment_id, relocator, dry_run=args.dry_run)
                moved += moves
                if not args.dry_run:
                    experiment = _build_experiment(experiment_id, cfg)
                    experiment.record(
                        "layout_migration",
                        artifacts={
                            "moved_entries": len(moves),
                            "record": str(
                                new_experiment_paths(cfg, experiment_id).config_dir
                                / MIGRATION_RECORD
                            ),
                        },
                        note=(
                            "Moved from the layout before 0.46.0 into one folder. Paths in "
                            "earlier entries of this manifest are the places of that layout."
                        ),
                    )
                    _refresh_index(cfg, experiment, experiment.manifest_path.parent)
        except MigrationError as error:
            raise SystemExit(str(error)) from None
        if args.dry_run:
            for move in moved:
                print(f"{move.source}\n  -> {move.target}")
            print(f"{len(moved)} entries would move (dry run, nothing changed).")
            return
        move_latest_pointer(cfg)
    finally:
        for lock in locks:
            lock.release()
    logger.info(
        "Done: %d entries moved under %s. Experiments still in the earlier layout: %s",
        len(moved),
        version_root(cfg),
        legacy_experiment_ids(cfg) or "none",
    )


if __name__ == "__main__":
    main()
