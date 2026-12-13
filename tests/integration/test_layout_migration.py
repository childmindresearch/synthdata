"""Experiments from before 0.46.0 keep working, and ``synthdata-migrate-layout`` loses nothing.

One small experiment (``legacy`` in ``conftest.RUNS``) is put into the layout
synthdata wrote before 0.46.0 (one tree per stage), evaluated and plotted
again there, and then moved into the one-folder-per-experiment layout with the
real command. Every file must still exist, and every link of the report and
the model cards must point to a file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from synthdata.experiment import (
    legacy_dataset_dirs,
    legacy_experiment_paths,
    new_experiment_paths,
    output_root,
)
from synthdata.utils import SUPERSEDED_DIRNAME

pytestmark = pytest.mark.integration

MIGRATE = "scripts.migrate_layout"


def _digests(root: Path) -> dict[str, str]:
    """Relative path -> SHA-256 of every file under ``root`` (lock files and logs left out)."""
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.name.endswith(".lock") and "logs" not in path.parts
    }


def _broken_links(page: Path) -> list[str]:
    targets = re.findall(r"\]\(([^)#\s]+)\)", page.read_text())
    assert targets, page
    return [t for t in targets if "://" not in t and not (page.parent / t).exists()]


def _to_earlier_layout(run) -> None:
    """Put the run's outputs where synthdata before 0.46.0 wrote them."""
    cfg = run.cfg
    new, old = new_experiment_paths(cfg, "legacy"), legacy_experiment_paths(cfg, "legacy")
    reports, plots = legacy_dataset_dirs(cfg)
    moves = [
        (new.generation_dir, old.generation_dir),
        (new.evaluation_dir, old.evaluation_dir),
        (new.plots_dir, old.plots_dir),
        (new.root / "released", old.generation_dir / "released"),
        (new.root / "report.md", old.evaluation_dir / "report.md"),
        (new.manifest_path, old.manifest_path),
        (new.root / "sensitivity_index.csv", old.config_dir / "sensitivity_index.csv"),
        (run.dataset_dir / "reports", reports),
        (run.dataset_dir / "plots", plots),
        (run.version_dir / "latest.json", old.config_dir.parent / "latest.json"),
        *((path, old.config_dir / path.name) for path in sorted(new.config_dir.iterdir())),
        *(
            (path, getattr(old, f"{stage}_dir") / path.name)
            for stage in ("generation", "evaluation")
            for path in sorted((new.root / "cache" / stage).iterdir())
        ),
    ]
    for source, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists(), target
        os.replace(source, target)
    for folder in (
        new.root / "cache" / "generation",
        new.root / "cache" / "evaluation",
        new.root / "cache",
        new.config_dir,
        new.root,
        run.dataset_dir,
        run.version_dir,
    ):
        folder.rmdir()  # empty, or the list above missed something


@pytest.fixture(scope="module")
def migration(legacy_run):
    run = legacy_run
    root = output_root(run.cfg)
    written_in_one_folder = _digests(root)
    _to_earlier_layout(run)
    old = legacy_experiment_paths(run.cfg, "legacy")

    # An experiment of the earlier layout is used where it is: a second
    # evaluation archives the first inside the stage trees, and the report it
    # writes there links files that exist.
    run.run("evaluation", "--plot")
    run.run("plots")
    assert not new_experiment_paths(run.cfg, "legacy").root.exists()
    earlier_report = old.evaluation_dir / "report.md"
    assert _broken_links(earlier_report) == []
    before = _digests(root)

    listed = run.run_module(MIGRATE, "--all", "--dry-run", name="dry_run").stdout
    assert _digests(root) == before
    run.run_module(MIGRATE, "--all", name="migrate")
    return run, written_in_one_folder, before, earlier_report.parent, listed


def test_an_experiment_of_the_earlier_layout_ran_where_it_was(migration):
    _, _, before, _, _ = migration
    assert "evaluation/data_v_fixture-1/exp_v_legacy/report.md" in before
    assert (
        "synthetic_data/data_v_fixture-1/exp_v_legacy/released/bayesian_network__rep1.csv" in before
    )
    # The second evaluation there archived the first, one folder in each stage tree.
    archived = [path for path in before if f"/{SUPERSEDED_DIRNAME}/" in path]
    assert any(path.endswith("/report.md") and path.startswith("evaluation/") for path in archived)
    assert any(path.startswith("plots/") for path in archived)
    assert not any(path.startswith("data_v_fixture-1/") for path in before)


def test_the_dry_run_lists_the_moves_and_changes_nothing(migration):
    run, _, _, _, listed = migration
    assert "entries would move (dry run, nothing changed)" in listed
    assert str(run.experiment_root / "report.md") in listed


def test_no_file_is_lost_and_the_earlier_trees_are_gone(migration):
    run, _, before, _, _ = migration
    root = output_root(run.cfg)
    after = _digests(root)
    # Every file is there with the bytes it had: moved, or (the pages whose
    # links were rewritten, the notes of merged archives) kept beside the new one.
    # (The experiment's manifest only grows: the migration added its entry.)
    grew = "experiments/data_v_fixture-1/exp_v_legacy/manifest.json"
    gone = {digest: path for path, digest in before.items() if digest not in after.values()}
    assert sorted(gone.values()) == [grew]
    earlier_entries = json.loads((run.experiment_root / "manifest.json").read_text())["runs"]
    assert [entry["stage"] for entry in earlier_entries[-2:]] == ["plots", "layout_migration"]
    assert sorted(p.name for p in root.iterdir() if p.name != "logs") == [run.version_dir.name]
    assert sorted(p.name for p in run.experiment_root.iterdir()) == [
        "cache",
        "config",
        "evaluation",
        "generation",
        "manifest.json",
        "plots",
        "released",
        "report.md",
        "sensitivity_index.csv",
        SUPERSEDED_DIRNAME,
    ]
    assert {"reports", "plots", "layout_migration.json"} <= {
        p.name for p in run.dataset_dir.iterdir()
    }
    assert run.experiment_id == "legacy"


def test_the_layout_is_the_one_a_new_experiment_gets(migration):
    run, written_in_one_folder, _, _, _ = migration
    after = _digests(output_root(run.cfg))
    # Where the first run (made in the new layout) had a file, the migrated
    # experiment has a file again; the migration adds its record and archives.
    missing = sorted(
        path for path in written_in_one_folder if path not in after and "/cache/" not in path
    )
    assert missing == []


def test_report_and_model_card_links_point_to_the_new_places(migration):
    run, _, before, earlier_evaluation, _ = migration
    cards = sorted((run.evaluation_dir / "model_cards").glob("*.md"))
    assert cards
    for page in (run.report_path, *cards):
        assert _broken_links(page) == [], page
    report = run.report_path.read_text()
    assert "](evaluation/ranking_summary.csv)" in report
    assert "](plots/evaluation/utility_vs_privacy.png)" in report
    assert "](released)" in report
    assert "data_v_fixture-1/exp_v_legacy" not in report  # no path of the earlier trees
    assert "(../../report.md)" in cards[0].read_text()
    # The pages as the run wrote them are kept, byte for byte.
    record = json.loads((run.experiment_root / "config" / "layout_migration.json").read_text())
    assert "report.md" in " ".join(record[-1]["links_rewritten_in"])
    earlier = before[
        (earlier_evaluation / "report.md").relative_to(output_root(run.cfg)).as_posix()
    ]
    kept = [
        path
        for path in (run.experiment_root / SUPERSEDED_DIRNAME).glob("*/report.md")
        if hashlib.sha256(path.read_bytes()).hexdigest() == earlier
    ]
    assert len(kept) == 1
    assert "links were rewritten" in (kept[0].parent / "README.txt").read_text()


def test_archives_of_the_stage_trees_are_merged_into_the_experiments(migration):
    run, _, _, _, _ = migration
    (archive,) = (
        path.parents[1]
        for path in (run.experiment_root / SUPERSEDED_DIRNAME).glob(
            "*/evaluation/combined_evaluation.csv"
        )
    )
    # What the evaluation tree and the plots tree archived in that run, each
    # file under the path it would have had in the experiment folder.
    for name in (
        "report.md",
        "evaluation/ranking_summary.csv",
        "evaluation/model_cards/bayesian_network.md",
        "plots/evaluation/utility_vs_privacy.png",
        "cache/evaluation/syntheval_benchmark",
        "README.evaluation.txt",
        "README.plots.txt",
    ):
        assert (archive / name).exists(), name
    note = (archive / "README.txt").read_text()
    assert "from the evaluation folder of the layout before 0.46.0" in note
    assert "from the plots folder of the layout before 0.46.0" in note
    assert "evaluation ran again" in note


def test_the_manifest_records_the_migration_and_the_stages_still_run(migration):
    run, _, _, _, _ = migration
    entries = run.experiment_manifest["runs"]
    assert entries[-1]["stage"] == "layout_migration"
    assert entries[-1]["artifacts"]["moved_entries"] > 0
    report = run.report_path.read_text()
    # The plot stage reads the moved experiment, checks SynthEval's recorded
    # figures by their hash, and writes the report it would write anyway.
    run.run("plots")
    assert _broken_links(run.report_path) == []
    # It differs from the migrated page only in how the file index names the
    # one archive, and the migrated page is kept.
    assert (
        run.report_path.read_text().split("## 7. File index")[0]
        == report.split("## 7. File index")[0]
    )
    assert report in [
        path.read_text() for path in (run.experiment_root / SUPERSEDED_DIRNAME).glob("*/report.md")
    ]
    # Nothing is left to move.
    result = run.run_module(MIGRATE, "--all", name="migrate_again")
    assert "Experiments still in the earlier layout: none" in result.stdout + result.stderr
