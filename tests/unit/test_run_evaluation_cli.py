"""The evaluate CLI's loading of generated sets."""

import types

import pandas as pd
import pytest

from scripts.run_evaluation import _load_synthetic_datasets

pytestmark = pytest.mark.unit


def test_empty_synthetic_sets_are_skipped(tmp_path):
    reference = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
    reference.to_csv(tmp_path / "ctgan.csv", index=False)
    reference.head(0).to_csv(tmp_path / "tvae.csv", index=False)  # header only
    (tmp_path / "arf.csv").write_text("")  # no header either
    cfg = types.SimpleNamespace(
        generation=types.SimpleNamespace(
            output_dir=str(tmp_path), hpo=types.SimpleNamespace(best_params_path=None)
        )
    )

    datasets = _load_synthetic_datasets(cfg, reference)

    assert list(datasets) == ["ctgan"]


def test_tuned_sets_of_a_search_with_no_passing_trial_are_skipped(tmp_path):
    reference = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
    for name in ("ctgan__rep1", "ctgan_hpo__rep1", "tvae__rep1", "tvae_hpo__rep1"):
        reference.to_csv(tmp_path / f"{name}.csv", index=False)
    # ctgan's search found no passing trial (an empty entry); tvae's did.
    (tmp_path / "hpo_best_params.json").write_text(
        '{"synthcity": {"ctgan": {}, "tvae": {"lr": 1}}}'
    )
    cfg = types.SimpleNamespace(
        generation=types.SimpleNamespace(
            output_dir=str(tmp_path), hpo=types.SimpleNamespace(best_params_path=None)
        )
    )

    datasets = _load_synthetic_datasets(cfg, reference)

    assert sorted(datasets) == ["ctgan__rep1", "tvae__rep1", "tvae_hpo__rep1"]


def test_an_earlier_evaluation_is_archived_whole_before_the_next_one_writes(tmp_path):
    # The report and model cards read the tables back from the folder: one
    # left by an earlier evaluation of the same experiment would be shown as
    # this run's, and the files this run writes would overwrite the rest.
    import pandas as pd

    from synthdata.evaluation import _write_table, archive_previous_evaluation
    from synthdata.utils import SUPERSEDED_DIRNAME, start_archive_run

    evaluation, plots = tmp_path / "evaluation", tmp_path / "plots"
    assert archive_previous_evaluation(evaluation, plots) == []  # a first evaluation

    files = {
        evaluation / "report.md": "old report",
        evaluation / "privacy_attacks.csv": "model,risk\nold,0.9\n",
        evaluation / "model_cards" / "ctgan.md": "old card",
        evaluation / "syntheval_benchmark" / "checkpoints-v1" / "status.json": "{}",
        evaluation / "synthcity_workspace" / "scratch.bkp": "scratch",
        plots / "evaluation" / "metrics_utility.png": "old figure",
        plots / "evaluation" / "syntheval_plots" / "ctgan" / "pca.png": "old native figure",
        plots / "evaluation" / "syntheval_plots" / "ctgan__rep2" / "pca.png": "dropped set",
        plots / "generation" / "ctgan__rep1.png": "generation figure",
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    start_archive_run()
    eval_archive, plots_archive = archive_previous_evaluation(evaluation, plots, {"ctgan"})

    # Results moved, each with its relative path and a note saying why.
    assert sorted(p.name for p in evaluation.iterdir() if not p.name.startswith(".")) == [
        SUPERSEDED_DIRNAME,
        "synthcity_workspace",
        "syntheval_benchmark",
    ]
    assert eval_archive.parent == evaluation / SUPERSEDED_DIRNAME
    assert (eval_archive / "report.md").read_text() == "old report"
    assert (eval_archive / "model_cards" / "ctgan.md").read_text() == "old card"
    assert "evaluation ran again" in (eval_archive / "README.txt").read_text()
    # Checkpoints the next run can reuse are copied, and stay usable in place.
    checkpoint = "syntheval_benchmark/checkpoints-v1/status.json"
    assert (eval_archive / checkpoint).exists() and (evaluation / checkpoint).exists()
    # The evaluation figures go with it; other sections' figures are not its own.
    assert plots_archive.parent == plots / SUPERSEDED_DIRNAME
    assert (plots_archive / "evaluation" / "metrics_utility.png").read_text() == "old figure"
    assert not (plots / "evaluation" / "metrics_utility.png").exists()
    native = "evaluation/syntheval_plots/ctgan/pca.png"
    assert (plots_archive / native).exists() and (plots / native).exists()
    # But not those of a set this evaluation does not score.
    dropped = "evaluation/syntheval_plots/ctgan__rep2"
    assert (plots_archive / dropped / "pca.png").exists() and not (plots / dropped).exists()
    assert (plots / "generation" / "ctgan__rep1.png").exists()

    # So a table this evaluation does not produce is not there to be read back.
    path = evaluation / "privacy_attacks.csv"
    for nothing in (None, pd.DataFrame()):
        _write_table(nothing, path, index=False)
        assert not path.exists()
    _write_table(pd.DataFrame({"model": ["a"], "risk": [0.1]}), path, index=False)
    assert pd.read_csv(path)["risk"].tolist() == [0.1]

    # A third evaluation gets a folder of its own; the first archive is untouched.
    start_archive_run()
    (third,) = archive_previous_evaluation(evaluation, plots)[:1]
    assert third != eval_archive
    assert pd.read_csv(third / "privacy_attacks.csv")["risk"].tolist() == [0.1]
    assert (eval_archive / "privacy_attacks.csv").read_text() == "model,risk\nold,0.9\n"
