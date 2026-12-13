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


@pytest.fixture(scope="module")
def rerun(archive_run):
    """The files of the first run, then the same experiment run again with one replicate."""
    run = archive_run
    roots = {
        "generation": run.generation_dir,
        "evaluation": run.evaluation_dir,
        "plots": run.plots_dir,
        "data": run.data_dir,
    }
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
        # Updated in place by design: the dataset manifest's load time and
        # commit, the remembered fit times, and scratch that is not a result.
        lost[name] = sorted(
            path
            for path, digest in files.items()
            if digest not in still_there
            and not path.startswith(("synthcity_workspace/", "gpu_slots/"))
            and path not in ("untuned_fit_seconds.json", "dataset_manifest.json")
        )
    assert lost == {"generation": [], "evaluation": [], "plots": [], "data": []}


def test_the_earlier_evaluation_is_archived_whole(rerun):
    run, _, before, _ = rerun
    (archive,) = (
        path.parent
        for path in (run.evaluation_dir / SUPERSEDED_DIRNAME).glob("*/combined_evaluation.csv")
    )
    earlier = pd.read_csv(archive / "combined_evaluation.csv", header=[0, 1, 2], index_col=0)
    assert "bayesian_network__rep2" in earlier.index
    assert "bayesian_network__rep2" not in run.combined().index
    for name in (
        "report.md",
        "ranking_summary.csv",
        "checks.csv",
        "model_cards/bayesian_network.md",
    ):
        assert (archive / name).is_file(), name
        digest = hashlib.sha256((archive / name).read_bytes()).hexdigest()
        assert digest == before["evaluation"][name], name
    assert "evaluation ran again" in (archive / "README.txt").read_text()
    # The checkpoints the second evaluation could reuse were copied, not moved.
    assert any((archive / "syntheval_benchmark").rglob("status.json"))
    assert any((run.evaluation_dir / "syntheval_benchmark").rglob("status.json"))


def test_the_folders_in_use_hold_the_current_run_only(rerun):
    run, _, _, _ = rerun
    released = run.generation_dir / "released"
    assert sorted(p.name for p in released.glob("*.csv")) == ["bayesian_network__rep1.csv"]
    kept = list((run.generation_dir / SUPERSEDED_DIRNAME).glob("*/released/*.csv"))
    assert [p.name for p in kept] == ["bayesian_network__rep2.csv"]
    # The scored set of the dropped replicate stays as recorded cache, unread.
    assert (run.generation_dir / "bayesian_network__rep2.csv").is_file()
    report = (run.evaluation_dir / "report.md").read_text()
    assert "bayesian_network__rep2" not in report.split("## 7. File index")[0]
    index = report.split("## 7. File index")[1]
    assert "Not this run's results" in index
    assert f"{SUPERSEDED_DIRNAME}/ (evaluation)" in index
    assert f"{SUPERSEDED_DIRNAME}/ (synthetic data)" in index


def test_the_manifest_says_where_earlier_outputs_went(rerun):
    run, _, _, _ = rerun
    entries = run.experiment_manifest["runs"]
    evaluations = [e for e in entries if e["stage"] == "evaluation"]
    assert len(evaluations) == 2
    assert evaluations[0]["artifacts"]["superseded"] == []
    folders = evaluations[1]["artifacts"]["superseded"]
    assert any(str(run.evaluation_dir / SUPERSEDED_DIRNAME) in folder for folder in folders)
    generations = [e for e in entries if e["stage"] == "generation"]
    assert generations[0]["artifacts"]["superseded"] == []
    assert any(
        str(run.generation_dir / SUPERSEDED_DIRNAME) in folder
        for folder in generations[1]["artifacts"]["superseded"]
    )
    record = json.loads((run.generation_dir / "generation_record.json").read_text())
    assert record["latest"]["n_replicates"] == 1
