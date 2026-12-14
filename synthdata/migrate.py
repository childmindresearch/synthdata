"""Move outputs written before 0.46.0 into the one-folder-per-experiment layout.

Nothing here runs by itself: an experiment of the earlier layout keeps
working where it is (:func:`synthdata.experiment.experiment_paths`), and
``synthdata-migrate-layout`` moves it on request.

A migration only moves files (no file is deleted, overwritten or changed),
with these additions, which are recorded:

- ``report.md`` and the model cards link other outputs by relative path, so
  their links are rewritten for the new places. The pages as they were are
  kept in ``superseded/<UTC time>/`` first, like any output a run replaces.
- every move is listed in ``layout_migration.json`` (in the experiment's
  ``config/`` folder, and in ``dataset/`` for the data-level outputs), and the
  experiment's manifest gets an entry.

Archives the earlier layout kept per stage tree (``superseded/<UTC time>/`` in
each) are merged into the experiment's one archive, each file under the path
it would have had in the experiment folder. Pages inside an archive are not
rewritten: they are evidence of the run that wrote them.
"""

import dataclasses
import json
import os
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote

from synthdata import layout
from synthdata.config import Config
from synthdata.experiment import (
    BENCHMARK_PREFIX,
    ExperimentPaths,
    dataset_version_scope,
    has_legacy_dataset_outputs,
    legacy_dataset_dirs,
    legacy_experiment_paths,
    legacy_root,
    legacy_stage_dir,
    new_experiment_paths,
    new_experiment_root,
    output_root,
    version_root,
)
from synthdata.utils import SUPERSEDED_DIRNAME, get_logger, versioned_write

logger = get_logger(__name__)

#: File that lists what a migration moved.
MIGRATION_RECORD = "layout_migration.json"
#: Written before the first move and removed after the record is: while it is
#: there the migration was interrupted, and the same command finishes it.
MIGRATION_MARKER = layout.MIGRATION_MARKER
_README = "README.txt"
#: Recomputable folders of the earlier layout's stage trees (now under ``cache/<stage>/``).
_CACHE_FOLDERS = {
    layout.GENERATION: ("synthcity_workspace", "gpu_slots"),
    layout.EVALUATION: ("syntheval_benchmark", "synthcity_workspace"),
    layout.PLOTS: (),
}
_LINK = re.compile(r"(\]\()([^)#\s]+)((?:#[^)\s]*)?\))")


class MigrationError(RuntimeError):
    """The migration cannot be done as asked; nothing was moved."""


@dataclasses.dataclass(frozen=True)
class Move:
    source: Path
    target: Path


def _in_experiment(stage: str, relative: Path) -> Path:
    """Where ``relative`` (a path in the earlier ``stage`` tree) is in an experiment folder."""
    first, rest = relative.parts[0], relative.parts[1:]
    if stage == layout.GENERATION and first == layout.RELEASED_DIRNAME:
        return Path(layout.RELEASED_DIRNAME, *rest)
    if stage == layout.EVALUATION and relative == Path(layout.REPORT_FILENAME):
        return Path(layout.REPORT_FILENAME)
    if first in _CACHE_FOLDERS[stage]:
        return Path(layout.CACHE_DIRNAME, stage, *relative.parts)
    return Path(stage, *relative.parts)


def _relocate(path: Path, tree: Path, new_root: Path, base: str, place) -> Path | None:
    """New place of ``path`` when it is the earlier folder ``tree`` or inside it, else None.

    ``place`` maps a path relative to ``tree`` to one relative to ``new_root``
    (``base`` for the tree itself). A file in the tree's archive goes to
    ``new_root``'s archive of the same run, under the path ``place`` gives it.
    """
    try:
        relative = path.relative_to(tree)
    except ValueError:
        return None
    if not relative.parts:
        return new_root / base
    if relative.parts[0] != SUPERSEDED_DIRNAME:
        return new_root / place(relative)
    # The archive folder itself and one run's folder are merged, not moved as a whole.
    archive = new_root.joinpath(*relative.parts[:2])
    if len(relative.parts) < 3:
        return archive
    inner = Path(*relative.parts[2:])
    # Each earlier README is kept next to the merged one (see _merge_readmes).
    return archive / (f"README.{base}.txt" if inner == Path(_README) else place(inner))


class Relocator:
    """Maps a path of the earlier layout to its place in the new one."""

    def __init__(self, cfg: Config, experiment_ids: list[str]):
        self.cfg = cfg
        new_dataset = version_root(cfg) / layout.DATASET_DIRNAME
        reports, plots = legacy_dataset_dirs(cfg)
        #: ``(earlier folder, new root, its folder there, place)`` for every tree that moves.
        self.trees: list[tuple[Path, Path, str, Callable[[Path], Path]]] = [
            (reports, new_dataset, "reports", lambda relative: Path("reports", *relative.parts)),
            (plots, new_dataset, "plots", lambda relative: Path("plots", *relative.parts)),
        ]
        self.records: list[tuple[ExperimentPaths, ExperimentPaths]] = []
        for experiment_id in experiment_ids:
            old = legacy_experiment_paths(cfg, experiment_id)
            new = new_experiment_paths(cfg, experiment_id)
            assert new.root is not None
            self.records.append((old, new))
            for stage, folder in (
                (layout.GENERATION, old.generation_dir),
                (layout.EVALUATION, old.evaluation_dir),
                (layout.PLOTS, old.plots_dir),
            ):
                self.trees.append(
                    (
                        folder,
                        new.root,
                        stage,
                        lambda relative, stage=stage: _in_experiment(stage, relative),
                    )
                )

    def new_place(self, path: Path) -> Path | None:
        """Where ``path`` is after the migration, or None when it does not move."""
        for old, new in self.records:
            assert new.root is not None
            if path == old.manifest_path:
                return new.manifest_path
            if path.parent == old.config_dir and path.name.startswith("config_snapshot"):
                return new.config_dir / path.name
            if path.parent == old.config_dir and path.name != "latest.json":
                # What else was next to the manifest (sensitivity_index.csv) stays next to it.
                return new.root / path.name
        for tree, new_root, base, place in self.trees:
            target = _relocate(path, tree, new_root, base, place)
            if target is not None:
                return target
        return None


def _entries(tree: Path, skip_prefix: str | None = None) -> list[Path]:
    """What is moved out of ``tree``: its entries, and inside its archive each run's entries."""
    if not tree.is_dir():
        return []
    found = []
    for entry in sorted(tree.iterdir()):
        if entry.name.startswith(skip_prefix or "\0"):
            # A study of synthdata-imputation-benchmark: resumed where it is, not a report.
            continue
        if entry.name != SUPERSEDED_DIRNAME:
            found.append(entry)
            continue
        for run in sorted(entry.iterdir()):
            if run.is_dir():
                found += [inner for inner in sorted(run.iterdir()) if inner.name != _README]
            # The archive's lock file (and anything else that is not a run) stays.
    return found


def plan_moves(
    relocator: Relocator, trees: list[Path], files: list[Path], skip_prefix: str | None = None
) -> list[Move]:
    """The moves for ``trees`` (earlier folders) and single ``files``; checks none collides.

    Entries of a tree whose name starts with ``skip_prefix`` stay where they are.
    """
    moves = []
    for source in [*files, *(e for tree in trees for e in _entries(tree, skip_prefix))]:
        if not source.exists():
            continue
        target = relocator.new_place(source)
        if target is None:
            raise MigrationError(f"No place in the new layout for {source}")
        moves.append(Move(source, target))
    targets: dict[Path, Path] = {}
    for move in moves:
        if move.target.exists() and not (move.target.is_dir() and move.source.is_dir()):
            raise MigrationError(f"{move.target} already exists; not moving {move.source} over it")
        if move.target in targets and not move.source.is_dir():
            raise MigrationError(
                f"{move.source} and {targets[move.target]} would both become {move.target}"
            )
        targets[move.target] = move.source
    return moves


def _move(source: Path, target: Path) -> list[Move]:
    """Move ``source`` to ``target`` without replacing anything; returns what moved.

    Two archives of one run (the evaluation tree's and the plots tree's, say)
    can hold folders that become the same folder: those are merged entry by entry.
    """
    if source.is_dir() and target.is_dir():
        done = []
        for inner in sorted(source.iterdir()):
            done += _move(inner, target / inner.name)
        return done
    if target.exists():
        raise MigrationError(f"{target} already exists; not moving {source} over it")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    return [Move(source, target)]


def _merge_readmes(trees: list[tuple[str, Path]], new_root: Path) -> list[Move]:
    """Carry each earlier archive's ``README.txt`` into the one README of that run.

    The text is appended unchanged under a line naming the tree it was in, and
    the earlier file is moved next to it (``README.<tree>.txt``), so the note
    that explained each move is kept in both forms.
    """
    done = []
    for label, tree in trees:
        for readme in sorted((tree / SUPERSEDED_DIRNAME).glob(f"*/{_README}")):
            folder = new_root / SUPERSEDED_DIRNAME / readme.parent.name
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / _README, "a") as merged:
                merged.write(
                    f"\n--- from the {label} folder of the layout before 0.46.0 "
                    f"({readme.parent}); paths below are relative to that folder ---\n"
                )
                merged.write(readme.read_text())
            done += _move(readme, folder / f"README.{label}.txt")
    return done


def _prune_empty(folder: Path, stop: Path) -> None:
    """Remove ``folder`` and its parents up to ``stop`` while they are empty folders.

    The lock file of the folder's emptied archive goes with it: it is an empty
    file that only serializes writers and is made again on demand.
    """
    if folder.is_dir():
        for inner in sorted(folder.rglob("*"), reverse=True):
            kept = any(
                part.startswith(BENCHMARK_PREFIX) for part in inner.relative_to(folder).parts
            )
            # A benchmark study is left as it is, empty folders included.
            if inner.is_dir() and not kept and not any(inner.iterdir()):
                inner.rmdir()
    archive = folder / SUPERSEDED_DIRNAME
    if archive.is_dir() and all(inner.name == ".lock" for inner in archive.iterdir()):
        (archive / ".lock").unlink(missing_ok=True)
        archive.rmdir()
    while folder != stop and stop in folder.parents:
        if not folder.is_dir() or any(folder.iterdir()):
            break
        folder.rmdir()
        folder = folder.parent


def rewrite_links(
    page: Path, old_page: Path, relocator: "Relocator | _DatasetOnly", root: Path
) -> bool:
    """Point the relative links of ``page`` (moved from ``old_page``) at the new places.

    A link is resolved from the folder the page was written in; a target that
    moved gets its new place, one that did not (the data folder, the logs)
    keeps its place; either way the link is written relative to the page's new
    folder. The page as it was is kept in ``root``'s archive when it changes.
    """
    text = page.read_text()

    def repoint(match: re.Match) -> str:
        target = match.group(2)
        if "://" in target or os.path.isabs(target):
            return match.group(0)
        old_target = Path(os.path.normpath(old_page.parent / unquote(target)))
        new_target = relocator.new_place(old_target) or old_target
        return f"{match.group(1)}{layout.link_target(new_target, page.parent)}{match.group(3)}"

    rewritten = _LINK.sub(repoint, text)
    if rewritten == text:
        return False
    with versioned_write(
        page,
        root,
        "its links were rewritten for the one-folder-per-experiment layout "
        "(synthdata-migrate-layout); this is the page as the run wrote it",
    ) as draft:
        draft.write_text(rewritten)
    return True


def legacy_experiment_ids(cfg: Config) -> list[str]:
    """Ids of the experiments of this data version that are still in the earlier layout."""
    scope = dataset_version_scope(cfg)
    found = set()
    for base in (
        legacy_root(cfg) / "experiments",
        *(legacy_stage_dir(cfg, stage) for stage in layout.STAGE_FOLDERS),
    ):
        for folder in (base / scope).glob(f"{layout.EXPERIMENT_PREFIX}*"):
            if folder.is_dir():
                found.add(folder.name.removeprefix(layout.EXPERIMENT_PREFIX))
    # An experiment whose move was interrupted has its new folder already and
    # may have nothing left in the earlier trees; its marker says it is not done.
    for marker in version_root(cfg).glob(
        f"{layout.EXPERIMENT_PREFIX}*/{layout.CONFIG_DIRNAME}/{MIGRATION_MARKER}"
    ):
        found.add(marker.parents[1].name.removeprefix(layout.EXPERIMENT_PREFIX))
    return sorted(
        experiment_id
        for experiment_id in found
        if not new_experiment_root(cfg, experiment_id).is_dir()
        or (new_experiment_paths(cfg, experiment_id).config_dir / MIGRATION_MARKER).is_file()
    )


def _shown(path: Path, root: Path) -> str:
    path = path.resolve()
    return path.relative_to(root).as_posix() if root in path.parents else str(path)


def _begin(marker: Path, cfg: Config, planned: list[Move]) -> dict:
    """The state of the migration ``marker`` belongs to, written before anything moves.

    An interrupted migration leaves the marker behind with what it planned and
    which pages it already rewrote; the next run reads it and goes on from there.
    """
    if marker.is_file():
        return json.loads(marker.read_text())
    root = output_root(cfg).resolve()
    state = {
        "started_at": datetime.now(UTC).isoformat(),
        "paths_relative_to": str(root),
        "moved": [{"from": _shown(m.source, root), "to": _shown(m.target, root)} for m in planned],
        "links_rewritten_in": [],
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(state, indent=2))
    return state


def _note_moves(marker: Path, cfg: Config, state: dict, moves: list[Move]) -> None:
    """Add moves that were not planned one by one (the archives' README files) to ``state``."""
    root = output_root(cfg).resolve()
    for move in moves:
        entry = {"from": _shown(move.source, root), "to": _shown(move.target, root)}
        if entry not in state["moved"]:
            state["moved"].append(entry)
    marker.write_text(json.dumps(state, indent=2))


def _finish(marker: Path, record: Path, state: dict) -> None:
    """Add the finished migration to ``record`` and drop the marker (bookkeeping of this module)."""
    earlier = json.loads(record.read_text()) if record.exists() else []
    earlier.append({"migrated_at": datetime.now(UTC).isoformat(), **state})
    record.write_text(json.dumps(earlier, indent=2))
    marker.unlink()


def _pages(evaluation_dir: Path) -> list[Path]:
    """The pages of one evaluation that link other outputs: its report and model cards."""
    pages = [layout.report_path(evaluation_dir), *sorted(evaluation_dir.glob("model_cards/*.md"))]
    return [page for page in pages if page.is_file()]


def _evaluation_dirs(cfg: Config) -> list[Path]:
    """The evaluation folder of every experiment of this data version, in either layout."""
    scope = dataset_version_scope(cfg)
    prefix = f"{layout.EXPERIMENT_PREFIX}*"
    return sorted(
        folder
        for folder in (
            *(legacy_stage_dir(cfg, layout.EVALUATION) / scope).glob(prefix),
            *version_root(cfg).glob(f"{prefix}/{layout.EVALUATION}"),
        )
        if folder.is_dir()
    )


class _DatasetOnly:
    """A relocator's view of the data-level outputs alone (experiments stay where they are)."""

    def __init__(self, relocator: Relocator):
        self._trees = relocator.trees[:2]

    def new_place(self, path: Path) -> Path | None:
        for tree, new_root, base, place in self._trees:
            target = _relocate(path, tree, new_root, base, place)
            if target is not None:
                return target
        return None


def migrate_dataset_outputs(cfg: Config, relocator: Relocator, dry_run: bool = False) -> list[Move]:
    """Move the data-level reports and figures of this data version; returns the moves."""
    reports, plots = legacy_dataset_dirs(cfg)
    new_dataset = version_root(cfg) / layout.DATASET_DIRNAME
    trees = [tree for tree in (reports, plots) if has_legacy_dataset_outputs(tree)]
    marker = new_dataset / MIGRATION_MARKER
    if not trees and not marker.is_file():
        return []
    if new_dataset.exists() and not marker.is_file():
        raise MigrationError(
            f"{new_dataset} already exists next to data-level outputs of the earlier layout "
            f"({', '.join(str(t) for t in trees)}); move those by hand or remove the empty folder"
        )
    planned = plan_moves(relocator, trees, [], skip_prefix=BENCHMARK_PREFIX)
    if dry_run:
        return planned
    state = _begin(marker, cfg, planned)
    done = []
    for move in planned:
        done += _move(move.source, move.target)
    readmes = _merge_readmes([("reports", reports), ("plots", plots)], new_dataset)
    _note_moves(marker, cfg, state, readmes)
    done += readmes
    for tree in trees:
        _prune_empty(tree, legacy_root(cfg))
    # Every report of this data version links the data-level outputs, also the
    # reports of experiments this command does not move.
    root = output_root(cfg).resolve()
    moving = {old.evaluation_dir for old, _ in relocator.records}
    for evaluation_dir in _evaluation_dirs(cfg):
        if evaluation_dir in moving:
            continue  # rewritten once, for all its links, when the experiment moves
        for page in _pages(evaluation_dir):
            if rewrite_links(page, page, _DatasetOnly(relocator), evaluation_dir):
                state["links_rewritten_in"].append(_shown(page, root))
                marker.write_text(json.dumps(state, indent=2))
    _finish(marker, new_dataset / MIGRATION_RECORD, state)
    logger.info("[migrate] data-level outputs: %d entries moved to %s", len(done), new_dataset)
    return done


def migrate_experiment(
    cfg: Config, experiment_id: str, relocator: Relocator, dry_run: bool = False
) -> list[Move]:
    """Move one experiment of the earlier layout into its own folder; returns the moves.

    The data-level outputs move first (:func:`migrate_dataset_outputs`): the
    report links them, and its links are rewritten for their new place.
    """
    waiting = [tree for tree in legacy_dataset_dirs(cfg) if has_legacy_dataset_outputs(tree)]
    if waiting and not dry_run:
        raise MigrationError(
            f"The data-level outputs ({', '.join(str(t) for t in waiting)}) are still in the "
            "earlier layout; they are moved before an experiment that links them"
        )
    old = legacy_experiment_paths(cfg, experiment_id)
    new = new_experiment_paths(cfg, experiment_id)
    assert new.root is not None
    marker = new.config_dir / MIGRATION_MARKER
    if new.root.exists() and not marker.is_file():
        raise MigrationError(f"{new.root} already exists; experiment '{experiment_id}' not moved")
    for manifest_path in (old.manifest_path, new.manifest_path):
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            identity = (manifest.get("dataset_name"), manifest.get("dataset_version"))
            if identity != (cfg.name, cfg.data.version):
                raise MigrationError(
                    f"Experiment '{experiment_id}' at {manifest_path} belongs to dataset "
                    f"{identity[0]!r}@{identity[1]!r}, not {cfg.name!r}@{cfg.data.version!r}: "
                    "use the config it was run with. Nothing was moved."
                )
    trees = [old.generation_dir, old.evaluation_dir, old.plots_dir]
    records = sorted(p for p in old.config_dir.glob("*") if p.is_file())
    files = [old.manifest_path, *(p for p in records if p != old.manifest_path)]
    planned = plan_moves(relocator, trees, files)
    if not planned and not marker.is_file():
        raise MigrationError(
            f"No outputs of experiment '{experiment_id}' in the layout before 0.46.0 "
            f"(looked in {old.generation_dir}, {old.evaluation_dir}, {old.plots_dir})"
        )
    if dry_run:
        return planned
    # The pages whose links change, by the place they are written in today.
    old_report = layout.report_path(old.evaluation_dir)
    old_cards = sorted(
        {
            old.evaluation_dir / "model_cards" / card.name
            for folder in (old.evaluation_dir, new.evaluation_dir)
            for card in (folder / "model_cards").glob("*.md")
        }
    )
    state = _begin(marker, cfg, planned)
    root = output_root(cfg).resolve()
    done = []
    for move in planned:
        done += _move(move.source, move.target)
    readmes = _merge_readmes(
        [
            (layout.GENERATION, old.generation_dir),
            (layout.EVALUATION, old.evaluation_dir),
            (layout.PLOTS, old.plots_dir),
        ],
        new.root,
    )
    _note_moves(marker, cfg, state, readmes)
    done += readmes
    for folder in (*trees, old.config_dir):
        _prune_empty(folder, legacy_root(cfg))
    for old_page in (old_report, *old_cards):
        page = relocator.new_place(old_page)
        # A page an interrupted migration already rewrote is not read as if it were in its old place.
        if page is None or not page.is_file() or _shown(page, root) in state["links_rewritten_in"]:
            continue
        if rewrite_links(page, old_page, relocator, new.evaluation_dir):
            state["links_rewritten_in"].append(_shown(page, root))
            marker.write_text(json.dumps(state, indent=2))
    rewritten = state["links_rewritten_in"]
    _finish(marker, new.config_dir / MIGRATION_RECORD, state)
    logger.info(
        "[migrate] experiment %s: %d entries moved to %s, links rewritten in %d page(s)",
        experiment_id,
        len(done),
        new.root,
        len(rewritten),
    )
    return done


def move_latest_pointer(cfg: Config) -> None:
    """Carry the earlier layout's pointer to the latest experiment over, once that one moved.

    Commands run without ``--experiment-id`` read the new pointer first and
    the earlier one otherwise, so the earlier file stays while the experiment
    it names is still in the earlier layout, and when a newer experiment
    already has the new pointer.
    """
    pointer = version_root(cfg) / "latest.json"
    earlier = legacy_root(cfg) / "experiments" / dataset_version_scope(cfg) / "latest.json"
    if not earlier.is_file() or pointer.exists():
        return
    latest = json.loads(earlier.read_text()).get("experiment_id")
    if latest is not None and new_experiment_root(cfg, latest).is_dir():
        _move(earlier, pointer)
        _prune_empty(earlier.parent, legacy_root(cfg))
