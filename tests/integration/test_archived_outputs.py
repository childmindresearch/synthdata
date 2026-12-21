"""A rerun of an experiment keeps what the earlier run wrote.

One small experiment (``archive`` in ``conftest.RUNS``) is generated,
evaluated and plotted, then generated and evaluated again with one seed
replicate fewer. Nothing the first run wrote may be deleted or overwritten:
it has to be in a ``superseded/<UTC time>/`` folder, and the folders the
pipeline reads must hold the second run's outputs only.
"""

from __future__ import annotations

import hashlib
import json
import re

import pandas as pd
import pytest

from synthdata.utils import SUPERSEDED_DIRNAME

from .conftest import ARCHIVE, _deep_merge, render_config

pytestmark = pytest.mark.integration


def _files(root) -> dict[str, str]:
    """Relative path -> SHA-256 of every file under ``root`` (locks left out)."""
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.name.endswith(".lock")
    }


def _links(markdown_path) -> list[str]:
    """Relative link and image targets of a Markdown file."""
    targets = re.findall(r"\]\(([^)#\s]+)\)", markdown_path.read_text())
    return [target for target in targets if "://" not in target]


@pytest.fixture(scope="module")
def rerun(archive_run):
    """The files of the first run, then the same experiment run again with one replicate."""
    run = archive_run
    roots = {"experiment": run.experiment_root, "dataset": run.dataset_dir, "data": run.data_dir}
    before = {name: _files(root) for name, root in roots.items()}
    render_config(run.root, _deep_merge(ARCHIVE, {"generation": {"n_replicates": 1}}))
    run.run("generation", "--plot")
    run.run("evaluation", "--plot")
    return run, roots, before, {name: _files(root) for name, root in roots.items()}


def test_no_file_of_the_first_run_is_lost(rerun):
    _, _, before, after = rerun
    lost = {}
    for name, files in before.items():
        still_there = set(after[name].values())
        # Updated in place by design: files that only grow (the experiment's
        # manifest), the dataset manifest's load time and commit, the
        # remembered fit times, and the cache, which holds no result.
        lost[name] = sorted(
            path
            for path, digest in files.items()
            if digest not in still_there
            and not path.startswith("cache/")
            and path
            not in (
                "manifest.json",
                "generation/untuned_fit_seconds.json",
                "dataset_manifest.json",
                # A listing of the files that exist now, written again by every stage.
                "sensitivity_index.csv",
                "reports/sensitivity_index.csv",
            )
        )
    assert lost == {"experiment": [], "dataset": [], "data": []}


def test_one_folder_holds_everything_of_the_experiment(rerun):
    run, _, _, after = rerun
    top = sorted(path.name for path in run.experiment_root.iterdir())
    assert top == [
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
    # Results and what can be computed again are apart: no scratch, checkpoint
    # or archive inside a stage folder.
    for stage in ("generation", "evaluation", "plots"):
        names = {path.name for path in (run.experiment_root / stage).iterdir()}
        assert not names & {
            "synthcity_workspace",
            "syntheval_benchmark",
            "gpu_slots",
            "released",
            "report.md",
            SUPERSEDED_DIRNAME,
        }, (stage, names)
    assert (run.experiment_root / "cache" / "evaluation" / "syntheval_benchmark").is_dir()
    # The data-level outputs have their own folder and their own archive.
    assert {"reports", "plots"} <= {path.name for path in run.dataset_dir.iterdir()}
    # The output root holds this data version's folder and the logs, nothing per stage.
    assert sorted(p.name for p in run.version_dir.parent.iterdir()) == [run.version_dir.name]


def test_the_earlier_evaluation_is_archived_whole(rerun):
    run, _, before, _ = rerun
    (archive,) = (
        path.parents[1]
        for path in (run.experiment_root / SUPERSEDED_DIRNAME).glob(
            "*/evaluation/combined_evaluation.csv"
        )
    )
    earlier = pd.read_csv(
        archive / "evaluation" / "combined_evaluation.csv", header=[0, 1, 2], index_col=0
    )
    assert "bayesian_network__rep2" in earlier.index
    assert "bayesian_network__rep2" not in run.combined().index
    # Each file under the path it had in the experiment folder, byte for byte.
    for name in (
        "report.md",
        "evaluation/ranking_summary.csv",
        "evaluation/checks.csv",
        "evaluation/model_cards/bayesian_network.md",
        "plots/evaluation/utility_vs_privacy.png",
    ):
        assert (archive / name).is_file(), name
        digest = hashlib.sha256((archive / name).read_bytes()).hexdigest()
        assert digest == before["experiment"][name], name
    assert "evaluation ran again" in (archive / "README.txt").read_text()
    # The checkpoints the second evaluation could reuse were copied, not moved.
    checkpoints = "cache/evaluation/syntheval_benchmark"
    assert any((archive / checkpoints).rglob("status.json"))
    assert any((run.experiment_root / checkpoints).rglob("status.json"))


def test_links_of_the_current_and_the_archived_report_resolve(rerun):
    run, _, before, _ = rerun
    # The current report and model cards: every link is a file that is there.
    for page in (run.report_path, *sorted((run.evaluation_dir / "model_cards").glob("*.md"))):
        targets = _links(page)
        assert targets, page
        broken = [t for t in targets if not (page.parent / t).exists()]
        assert not broken, (page, broken)
    # The archived report was written in the experiment folder, and its archive
    # keeps the paths files had there. So each of its links is a file the first
    # run wrote, found in the same archive, or (when its run did not replace
    # it) still at that path in the experiment folder, or at that path in the
    # archive of the later run that did replace it.
    (archived,) = (run.experiment_root / SUPERSEDED_DIRNAME).glob("*/report.md")
    archives = sorted((run.experiment_root / SUPERSEDED_DIRNAME).glob("*/"))
    for target in _links(archived):
        in_archive = (archived.parent / target).exists()
        in_place = (run.experiment_root / target).exists()
        archived_later = any((folder / target).exists() for folder in archives)
        assert in_archive or in_place or archived_later, target
        inside = (run.experiment_root / target).resolve().is_relative_to(run.experiment_root)
        if inside and not target.endswith("/") and (run.experiment_root / target).is_file():
            relative = (run.experiment_root / target).resolve().relative_to(run.experiment_root)
            assert relative.as_posix() in before["experiment"], target
    # What the earlier evaluation itself wrote is in the archive, links included.
    for target in ("evaluation/ranking_summary.csv", "plots/evaluation/utility_vs_privacy.png"):
        assert target in _links(archived) and (archived.parent / target).is_file(), target
    card = archived.parent / "evaluation" / "model_cards" / "bayesian_network.md"
    assert [(card.parent / t).resolve() for t in _links(card)] == [archived.resolve()]


def test_the_folders_in_use_hold_the_current_run_only(rerun):
    run, _, _, _ = rerun
    assert sorted(p.name for p in run.released_dir.glob("*.csv")) == ["bayesian_network__rep1.csv"]
    kept = list((run.experiment_root / SUPERSEDED_DIRNAME).glob("*/released/*.csv"))
    assert [p.name for p in kept] == ["bayesian_network__rep2.csv"]
    # The scored set of the dropped replicate stays as recorded cache, unread.
    assert (run.generation_dir / "bayesian_network__rep2.csv").is_file()
    report = run.report_path.read_text()
    assert "bayesian_network__rep2" not in report.split("## 7. File index")[0]
    index = report.split("## 7. File index")[1]
    assert "Not this run's results" in index
    assert f"{SUPERSEDED_DIRNAME}/ (evaluation, synthetic data, plots)" in index


def test_the_manifest_says_where_earlier_outputs_went(rerun):
    run, _, _, _ = rerun
    entries = run.experiment_manifest["runs"]
    archive = str(run.experiment_root / SUPERSEDED_DIRNAME)
    evaluations = [e for e in entries if e["stage"] == "evaluation"]
    assert len(evaluations) == 2
    assert evaluations[0]["artifacts"]["superseded"] == []
    # One archive folder per stage run, for the whole experiment.
    (folder,) = evaluations[1]["artifacts"]["superseded"]
    assert folder.startswith(archive)
    generations = [e for e in entries if e["stage"] == "generation"]
    assert generations[0]["artifacts"]["superseded"] == []
    (folder,) = generations[1]["artifacts"]["superseded"]
    assert folder.startswith(archive)
    record = json.loads((run.generation_dir / "generation_record.json").read_text())
    assert record["latest"]["n_replicates"] == 1
