"""Unit tests for synthdata.sensitivity: tiers, the index and the export."""

import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from synthdata import sensitivity
from synthdata.sensitivity import (
    AGGREGATE,
    NO_DATA,
    REAL_DETAIL,
    REAL_ROWS,
    SYNTHETIC_ROWS,
    UNCLASSIFIED,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("area", "path", "tier"),
    [
        ("data", "train.csv", REAL_ROWS),
        ("data", "imputation_final/train_imputed.csv", REAL_ROWS),
        ("data", "raw/features.csv", REAL_ROWS),
        ("data", "scratch/synthdata_cdtd_ab12/train.parquet", REAL_ROWS),
        ("data", "split_report.csv", REAL_DETAIL),
        ("data", "dataset_manifest.json", AGGREGATE),
        ("imputation", "data_readiness.csv", AGGREGATE),
        ("generation", "generation_record.json", AGGREGATE),
        ("generation", "generation_record.json.lock", NO_DATA),
        ("imputation", "data_readiness_levels.csv", REAL_DETAIL),
        ("imputation", "missing_blocks.csv", REAL_DETAIL),
        ("imputation", "missing_blocks_summary.csv", AGGREGATE),
        ("imputation", "dependencies_rules.parquet", REAL_DETAIL),
        ("dataset_plots", "data/column_distributions.png", REAL_DETAIL),
        ("generation", "ctgan__rep1.csv", SYNTHETIC_ROWS),
        ("generation", "released/ctgan__rep1.csv", SYNTHETIC_ROWS),
        ("generation", "released/ctgan__rep1_recorded_values.csv", REAL_DETAIL),
        ("generation", "optuna_studies.db", REAL_DETAIL),
        ("evaluation", "tstr_holdout.csv", AGGREGATE),
        ("evaluation", "a_new_table.csv", UNCLASSIFIED),
        ("generation", "diagnostics/class_sampling.csv", REAL_DETAIL),
        ("generation", "generation_failures.json", REAL_DETAIL),
        ("generation", "gpu_slots/fits.csv", NO_DATA),
        ("evaluation", "report.md", AGGREGATE),
        ("evaluation", "combined_evaluation.csv", AGGREGATE),
        ("evaluation", "model_cards/ctgan.md", AGGREGATE),
        (
            "evaluation",
            "evaluation_artifacts-v1/log_disparity/m-1/leaf_results.parquet",
            REAL_DETAIL,
        ),
        ("plots", "generation/ctgan__rep1.png", REAL_DETAIL),
        ("plots", "generation/column_differences.csv", AGGREGATE),
        ("plots", "evaluation/metrics_utility.png", AGGREGATE),
        ("plots", "evaluation/log_disparity/ctgan__rep1.html", REAL_DETAIL),
        ("plots", "evaluation/syntheval_plots/ctgan/SE_pca.png", REAL_DETAIL),
        ("logs", "20260101T000000Z_run.log", REAL_DETAIL),
        ("logs", "20260101T000000Z_resources.csv", NO_DATA),
        ("experiment", "config_snapshot_0123456789ab.json", AGGREGATE),
    ],
)
def test_each_kind_of_file_has_its_tier(area, path, tier):
    assert sensitivity.classify(area, path)[0] == tier


def test_a_file_no_rule_matches_is_unclassified_and_ranks_with_real_rows():
    tier, holds = sensitivity.classify("evaluation", "something_new.bin")
    assert tier == UNCLASSIFIED and "real patient rows" in holds
    # A new plot folder is not waved through as a metric figure.
    assert sensitivity.classify("plots", "new_section/figure.png")[0] == UNCLASSIFIED


def test_rules_use_known_tiers_and_areas():
    for rule in sensitivity.RULES:
        assert rule.tier in sensitivity.TIERS, rule
        assert rule.area in sensitivity.AREAS, rule
        assert rule.holds, rule
    # Rows can never be exported, whatever a rule says.
    assert not {REAL_ROWS, SYNTHETIC_ROWS} & set(sensitivity.EXPORTABLE_TIERS)


def test_small_counts_are_banded_or_blanked():
    assert sensitivity.band_count(4, 5) == "<5"
    assert sensitivity.band_count(0, 5) == "<5"
    assert sensitivity.band_count(5, 5) == "5"
    assert sensitivity.band_count(3, 1) == "3"  # 1 turns suppression off
    blanked = sensitivity.suppress_small(pd.Series([0, 4, 5, 120]), 5)
    assert blanked.isna().tolist() == [True, True, False, False]
    assert blanked.dropna().tolist() == [5, 120]


# ---------------------------------------------------------------------------
# Index and export on a small output tree
# ---------------------------------------------------------------------------


def _touch(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def run_tree(tmp_path):
    """An output tree shaped like a real run, with an experiment stand-in."""
    root = tmp_path / "output" / "demo"
    data = tmp_path / "data" / "demo" / "data_v_1"
    scope, exp = "data_v_1", "exp_v_a"
    experiment = SimpleNamespace(
        manifest_path=root / "experiments" / scope / exp / "manifest.json",
        imputation_dir=root / "imputation" / scope,
        generation_dir=root / "synthetic_data" / scope / exp,
        evaluation_dir=root / "evaluation" / scope / exp,
        plots_dir=root / "plots" / scope / exp,
    )
    _touch(data / "train.csv")
    _touch(data / "split_report.csv")
    _touch(experiment.imputation_dir / "data_readiness.csv")
    _touch(experiment.imputation_dir / "data_readiness_levels.csv")
    _touch(experiment.generation_dir / "ctgan__rep1.csv")
    _touch(experiment.generation_dir / "released" / "ctgan__rep1.csv")
    _touch(experiment.generation_dir / "hpo_best_params.json")
    _touch(experiment.evaluation_dir / "combined_evaluation.csv")
    _touch(experiment.evaluation_dir / "syntheval_benchmark" / "main_results.parquet")
    _touch(experiment.evaluation_dir / "model_cards" / "ctgan.md", "[report](../report.md)")
    _touch(experiment.plots_dir / "evaluation" / "metrics_utility.png")
    _touch(experiment.plots_dir / "generation" / "ctgan__rep1.png")
    _touch(root / "plots" / scope / "dataset" / "data" / "column_distributions.png")
    _touch(root / "logs" / "20260101T000000Z_run.log")
    _touch(root / "logs" / "20260101T000000Z_resources.csv")
    _touch(experiment.manifest_path, "{}")
    _touch(
        experiment.evaluation_dir / "report.md",
        "\n".join(
            [
                "# Report",
                "![utility](../../../plots/data_v_1/exp_v_a/evaluation/metrics_utility.png)",
                "![columns](../../../plots/data_v_1/exp_v_a/generation/ctgan__rep1.png)",
                "Table: [combined](combined_evaluation.csv), "
                "[split](../../../../../data/demo/data_v_1/split_report.csv), "
                "[cards](model_cards), [docs](https://example.org/x), [top](#report)",
                sensitivity.REPORT_INDEX_HEADER,
            ]
        ),
    )
    cfg = SimpleNamespace(
        data=SimpleNamespace(version="1", data_dir=str(tmp_path / "data" / "demo")),
        generation=SimpleNamespace(output_dir=str(root / "synthetic_data")),
        plots=SimpleNamespace(output_dir=str(root / "plots")),
    )
    return SimpleNamespace(cfg=cfg, experiment=experiment, data=data, root=root, tmp=tmp_path)


def test_index_lists_every_file_most_sensitive_first(run_tree):
    path = sensitivity.write_index(run_tree.cfg, run_tree.experiment, run_tree.data)
    assert path == run_tree.experiment.manifest_path.parent / sensitivity.INDEX_FILENAME
    index = pd.read_csv(path)
    assert list(index.columns) == sensitivity.INDEX_COLUMNS
    n_files = sum(1 for p in run_tree.tmp.rglob("*") if p.is_file())
    assert len(index) == n_files  # the index lists itself too
    assert UNCLASSIFIED not in set(index["tier"])
    ranks = index["tier"].map({t: i for i, t in enumerate(sensitivity.TIERS)}).tolist()
    assert ranks == sorted(ranks, reverse=True)
    by_file = index.set_index(["area", "file"])["tier"]
    assert by_file["data", "train.csv"] == REAL_ROWS
    assert by_file["generation", "released/ctgan__rep1.csv"] == SYNTHETIC_ROWS
    assert by_file["experiment", sensitivity.INDEX_FILENAME] == AGGREGATE
    # The folder column leads from the index to each file.
    row = index[index["file"] == "train.csv"].iloc[0]
    assert (path.parent / row["folder"] / row["file"]).resolve() == run_tree.data / "train.csv"


def test_index_flags_a_file_without_a_rule(run_tree, caplog):
    _touch(run_tree.experiment.evaluation_dir / "mystery.bin")
    with caplog.at_level("WARNING"):
        path = sensitivity.write_index(run_tree.cfg, run_tree.experiment, run_tree.data)
    index = pd.read_csv(path)
    assert index.iloc[0]["tier"] == UNCLASSIFIED and index.iloc[0]["file"] == "mystery.bin"
    assert "no sensitivity rule" in caplog.text


def test_imputation_stage_index_goes_to_the_imputation_folder(run_tree):
    path = sensitivity.write_index(run_tree.cfg, None, run_tree.data)
    assert path.parent == run_tree.experiment.imputation_dir
    assert set(pd.read_csv(path)["area"]) == {"data", "imputation", "dataset_plots", "logs"}


def test_index_failure_does_not_fail_the_stage(run_tree, monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(sensitivity, "write_index", boom)
    assert sensitivity.write_index_safely(run_tree.cfg, run_tree.experiment) is None
    assert "Could not write" in caplog.text


def test_export_copies_up_to_the_tier_and_rewrites_the_report(run_tree):
    dest = run_tree.tmp / "export"
    copied = sensitivity.export(run_tree.cfg, run_tree.experiment, dest, data_dir=run_tree.data)
    exported = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    assert exported == {
        "sensitivity_index.csv",
        "evaluation/report.md",
        "evaluation/combined_evaluation.csv",
        "evaluation/model_cards/ctgan.md",
        "experiment/manifest.json",
        "generation/hpo_best_params.json",
        "imputation/data_readiness.csv",
        "logs/20260101T000000Z_resources.csv",
        "plots/evaluation/metrics_utility.png",
    }
    assert set(copied["tier"]) <= {AGGREGATE, NO_DATA}
    assert set(pd.read_csv(dest / "sensitivity_index.csv")["tier"]) <= {AGGREGATE, NO_DATA}

    report = (dest / "evaluation" / "report.md").read_text()
    # Kept figure and table: links point into the export folder.
    assert "![utility](../plots/evaluation/metrics_utility.png)" in report
    assert "[combined](combined_evaluation.csv)" in report
    assert "[cards](model_cards)" in report
    # Figure and table that stayed behind: plain text, no path.
    assert "_Figure not exported: columns_" in report
    assert "split (not exported)" in report and "split_report.csv" not in report
    # Web links and anchors are untouched.
    assert "[docs](https://example.org/x)" in report and "[top](#report)" in report
    for target in ("../plots/evaluation/metrics_utility.png", "combined_evaluation.csv"):
        assert (dest / "evaluation" / target).exists()
    assert "[report](../report.md)" in (dest / "evaluation/model_cards/ctgan.md").read_text()


def test_export_of_real_detail_includes_reviewable_files_but_never_rows(run_tree):
    dest = run_tree.tmp / "export"
    sensitivity.export(run_tree.cfg, run_tree.experiment, dest, REAL_DETAIL, run_tree.data)
    exported = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    assert "data/split_report.csv" in exported
    assert "plots/generation/ctgan__rep1.png" in exported
    assert not any(name.endswith("train.csv") for name in exported)
    assert not any(name.startswith("generation/") and name.endswith(".csv") for name in exported)


def test_export_refuses_rows_unsafe_folders_and_unclassified_files(run_tree):
    for tier in (SYNTHETIC_ROWS, REAL_ROWS, UNCLASSIFIED):
        with pytest.raises(ValueError, match="rows are never exported"):
            sensitivity.export(run_tree.cfg, run_tree.experiment, run_tree.tmp / "e", tier)
    inside = run_tree.experiment.evaluation_dir / "export"
    with pytest.raises(ValueError, match="inside the evaluation folder"):
        sensitivity.export(run_tree.cfg, run_tree.experiment, inside, data_dir=run_tree.data)
    full = run_tree.tmp / "full"
    _touch(full / "old.txt")
    with pytest.raises(FileExistsError):
        sensitivity.export(run_tree.cfg, run_tree.experiment, full, data_dir=run_tree.data)
    # A file with no rule stays behind even at the widest tier.
    _touch(run_tree.experiment.evaluation_dir / "mystery.bin")
    dest = run_tree.tmp / "export"
    sensitivity.export(run_tree.cfg, run_tree.experiment, dest, REAL_DETAIL, run_tree.data)
    assert not list(dest.rglob("mystery.bin"))


def test_tier_of_path_uses_the_deepest_folder(tmp_path):
    folders = {"plots": tmp_path / "plots", "dataset_plots": tmp_path / "plots" / "dataset"}
    inner = tmp_path / "plots" / "dataset" / "data" / "x.png"
    assert sensitivity.tier_of_path(inner, folders) == ("dataset_plots", REAL_DETAIL)
    outer = tmp_path / "plots" / "evaluation" / "metrics_utility.png"
    assert sensitivity.tier_of_path(outer, folders) == ("plots", AGGREGATE)
    assert sensitivity.tier_of_path(tmp_path / "elsewhere.csv", folders) is None
    assert os.path.isabs(str(inner))


@pytest.mark.parametrize(
    ("share", "total", "expected"),
    [
        (0.998, 1000, True),  # the rest is 2 rows
        (0.002, 1000, True),  # 2 rows
        (0.5, 1000, False),
        (1.0, 1000, False),  # every row: not a small count
        (0.0, 1000, False),
        (0.995, 1000, False),  # the rest is exactly the minimum
        (float("nan"), 1000, False),
        (0.5, float("inf"), False),
    ],
)
def test_share_gives_small_count(share, total, expected):
    assert sensitivity.share_gives_small_count(share, total, 5) is expected


def test_band_share_prints_a_bound_instead_of_a_share_that_gives_a_count_away():
    assert sensitivity.band_share(0.998, 1000, 5) == ">0.995"
    assert sensitivity.band_share(0.002, 1000, 5) == "<0.005"
    assert sensitivity.band_share(0.9981, 1000, 1) == 0.998  # a minimum of 1 switches it off
    assert sensitivity.band_share(0.61234, 1000, 5) == 0.612
    assert sensitivity.band_share(1.0, 1000, 5) == 1.0
    # Over very few rows the bound stays inside [0, 1].
    assert sensitivity.band_share(2 / 3, 3, 5) == ">0"
    assert sensitivity.band_share(1 / 3, 3, 5) == "<1"


def test_drop_small_groups_leaves_out_the_whole_row():
    table = pd.DataFrame({"group": ["a", "b", "c"], "n1": [40, 3, 9], "n2": [12, 50, None]})
    kept = sensitivity.drop_small_groups(table, ["n1", "n2"], 5)
    assert kept["group"].tolist() == ["a"]


def test_profiler_files_are_not_all_shareable():
    assert sensitivity.classify("profile", "summary.csv")[0] == sensitivity.NO_DATA
    assert sensitivity.classify("profile", "trials.csv")[0] == sensitivity.REAL_DETAIL
    assert sensitivity.classify("profile", "synthcity_workspace/x.bkp")[0] == sensitivity.REAL_ROWS
    assert sensitivity.classify("profile", "anything_else.bin")[0] == sensitivity.UNCLASSIFIED


def test_a_shareable_file_left_by_an_older_version_is_real_detail(tmp_path):
    (tmp_path / "data_readiness.csv").write_text("check\n")
    (tmp_path / "privacy_subgroups.csv").write_text("model\n")
    (tmp_path / "report.md").write_text("# Report\n\n| File | What it holds |\n")
    for area, name in (
        ("imputation", "data_readiness.csv"),
        ("evaluation", "privacy_subgroups.csv"),
        ("evaluation", "report.md"),
    ):
        assert sensitivity.classify(area, name)[0] == sensitivity.AGGREGATE
        tier, holds = sensitivity.classify(area, name, tmp_path)
        assert (tier, holds) == (sensitivity.REAL_DETAIL, sensitivity.STALE_HOLDS), name

    # This version writes each of them with its companion file or its tier index.
    (tmp_path / "data_readiness_levels.csv").write_text("check\n")
    (tmp_path / "privacy_subgroups_detail.csv").write_text("model\n")
    (tmp_path / "report.md").write_text(f"# Report\n\n{sensitivity.REPORT_INDEX_HEADER}\n")
    for area, name in (
        ("imputation", "data_readiness.csv"),
        ("evaluation", "privacy_subgroups.csv"),
        ("evaluation", "report.md"),
    ):
        assert sensitivity.classify(area, name, tmp_path)[0] == sensitivity.AGGREGATE, name


def test_index_marks_an_older_versions_report_and_the_report_being_written_is_trusted(tmp_path):
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "report.md").write_text("# Old report\n")
    index = sensitivity.build_index({"evaluation": evaluation})
    assert index.set_index("file").loc["report.md", "tier"] == sensitivity.REAL_DETAIL
    folders = {"evaluation": evaluation}
    report = evaluation / "report.md"
    assert sensitivity.tier_of_path(report, folders) == ("evaluation", sensitivity.REAL_DETAIL)
    assert sensitivity.tier_of_path(report, folders, check_text=False) == (
        "evaluation",
        sensitivity.AGGREGATE,
    )
