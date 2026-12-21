"""Outputs of an earlier run are kept: ``utils.archive_superseded`` and ``utils.versioned_write``."""

import pytest

from synthdata.utils import (
    SUPERSEDED_DIRNAME,
    archive_stamp,
    archive_superseded,
    start_archive_run,
    superseded_folders,
    versioned_write,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _new_run():
    start_archive_run()


def test_files_and_folders_move_with_their_relative_path_and_the_reason(tmp_path):
    card = tmp_path / "model_cards" / "small.md"
    card.parent.mkdir()
    card.write_text("old card")
    kept = tmp_path / "model_cards" / "ctgan.md"
    kept.write_text("current card")
    bundle = tmp_path / "artifacts" / "log_disparity" / "table.parquet"
    bundle.parent.mkdir(parents=True)
    bundle.write_text("table")

    folder = archive_superseded(
        [card, tmp_path / "missing.csv", tmp_path / "artifacts"], tmp_path, "no longer ranked"
    )

    assert folder == tmp_path / SUPERSEDED_DIRNAME / archive_stamp()
    assert superseded_folders(tmp_path) == [folder]
    assert not card.exists() and not (tmp_path / "artifacts").exists()
    assert kept.read_text() == "current card"
    assert (folder / "model_cards" / "small.md").read_text() == "old card"
    assert (folder / "artifacts" / "log_disparity" / "table.parquet").read_text() == "table"
    readme = (folder / "README.txt").read_text()
    assert "no longer ranked" in readme and "model_cards/small.md" in readme
    # Nothing to archive: no empty folder is left behind.
    assert archive_superseded([tmp_path / "missing.csv"], tmp_path / "other", "x") is None
    assert not (tmp_path / "other").exists()


def test_all_batches_of_one_run_share_a_folder_and_a_new_run_gets_its_own(tmp_path):
    for name in ("a.csv", "b.csv", "c.csv"):
        (tmp_path / name).write_text(name)
    first = archive_superseded([tmp_path / "a.csv"], tmp_path, "first reason")
    assert archive_superseded([tmp_path / "b.csv"], tmp_path, "second reason") == first
    readme = (first / "README.txt").read_text()
    assert "first reason" in readme and "second reason" in readme

    start_archive_run()
    later = archive_superseded([tmp_path / "c.csv"], tmp_path, "third reason")
    assert later != first and (later / "c.csv").read_text() == "c.csv"
    assert "third reason" not in (first / "README.txt").read_text()


def test_nothing_in_an_archive_is_overwritten(tmp_path):
    path = tmp_path / "report.md"
    path.write_text("first")
    folder = archive_superseded([path], tmp_path, "rerun")
    path.write_text("second")
    again = archive_superseded([path], tmp_path, "rerun again")

    assert again != folder and again.name == f"{folder.name}-2"
    assert (folder / "report.md").read_text() == "first"
    assert (again / "report.md").read_text() == "second"
    # And what is already archived is never archived into itself.
    assert archive_superseded([folder / "report.md"], tmp_path, "x") is None


def test_a_copy_leaves_the_original_and_keeps_the_state_before_the_first_change(tmp_path):
    record = tmp_path / "generation_record.json"
    record.write_text("before")
    folder = archive_superseded([record], tmp_path, "as it was", copy=True)
    record.write_text("after the run's first change")
    archive_superseded([record], tmp_path, "as it was", copy=True)

    assert record.read_text() == "after the run's first change"
    assert (folder / "generation_record.json").read_text() == "before"
    assert "copied generation_record.json" in (folder / "README.txt").read_text()


def test_a_file_written_again_with_the_same_bytes_is_left_alone(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("a,b\n1,2\n")
    before = path.stat().st_mtime_ns
    with versioned_write(path, tmp_path) as draft:
        draft.write_text("a,b\n1,2\n")
    assert path.stat().st_mtime_ns == before
    assert not (tmp_path / SUPERSEDED_DIRNAME).exists()
    assert [p.name for p in tmp_path.iterdir()] == ["table.csv"]


def test_a_file_written_again_with_other_bytes_keeps_the_earlier_one(tmp_path):
    path = tmp_path / "tables" / "table.csv"
    with versioned_write(path, tmp_path) as draft:  # a first write: nothing to keep
        draft.write_text("old")
    assert not (tmp_path / SUPERSEDED_DIRNAME).exists()

    start_archive_run()  # a later run
    with versioned_write(path, tmp_path, "it changed") as draft:
        draft.write_text("new")
    (folder,) = superseded_folders(tmp_path)
    assert path.read_text() == "new"
    assert (folder / "tables" / "table.csv").read_text() == "old"
    assert "it changed" in (folder / "README.txt").read_text()

    # The same run writing its own file again replaces its draft, nothing more.
    with versioned_write(path, tmp_path) as draft:
        draft.write_text("newer")
    assert path.read_text() == "newer"
    assert sorted(p.name for p in folder.rglob("*.csv")) == ["table.csv"]
    assert len(list((tmp_path / SUPERSEDED_DIRNAME).glob("2*"))) == 1


def test_a_failed_write_leaves_the_earlier_file_and_no_temporary_file(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("old")
    with pytest.raises(RuntimeError), versioned_write(path, tmp_path) as draft:
        draft.write_text("half")
        raise RuntimeError("disk full")
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["table.csv"]


def test_the_archive_goes_next_to_the_file_when_no_root_is_given(tmp_path):
    path = tmp_path / "reports" / "table.csv"
    path.parent.mkdir()
    path.write_text("old")
    with versioned_write(path) as draft:
        draft.write_text("new")
    (kept,) = (path.parent / SUPERSEDED_DIRNAME).glob("*/table.csv")
    assert kept.read_text() == "old"


# ------------------------------------------------------------ at the stages


def _kept(root, relative):
    return sorted((root / SUPERSEDED_DIRNAME).glob(f"*/{relative}"))


def test_imputed_data_is_kept_when_the_data_is_imputed_again(make_config, make_dataset, mocker):
    from synthdata.imputation.pipeline import run_imputation

    cfg = make_config()
    cfg.imputation.method = "tabimpute"
    dataset = make_dataset()
    fill = mocker.patch(
        "synthdata.imputation.tabimpute_backend.impute_dataframe",
        side_effect=lambda frame, *args, **kwargs: frame.fillna(0),
    )
    run_imputation(cfg, dataset)
    paths = dataset.paths()
    first = paths["train_imputed"].read_bytes()
    first_key = paths["imputation_cache_key"].read_bytes()

    # The cache is used: nothing is written again, nothing is archived.
    run_imputation(cfg, dataset)
    assert not (dataset.data_dir / SUPERSEDED_DIRNAME).exists()

    # Another imputation of the same split (a changed setting): other values.
    cfg.imputation.round_to_int_default = not cfg.imputation.round_to_int_default
    fill.side_effect = lambda frame, *args, **kwargs: frame.fillna(1)
    run_imputation(cfg, dataset)

    assert paths["train_imputed"].read_bytes() != first
    relative = paths["train_imputed"].relative_to(dataset.data_dir).as_posix()
    assert [p.read_bytes() for p in _kept(dataset.data_dir, relative)] == [first]
    # With the cache key that says what the kept files were made from.
    key = paths["imputation_cache_key"].relative_to(dataset.data_dir).as_posix()
    assert [p.read_bytes() for p in _kept(dataset.data_dir, key)] == [first_key]


def test_splits_are_kept_when_a_reload_gives_other_data(tmp_path):
    import pandas as pd

    from synthdata.config import Config, DataConfig
    from synthdata.data import load_dataset

    raw = tmp_path / "raw.csv"
    frame = pd.DataFrame({"age": range(40), "target": [0, 1] * 20})
    frame.to_csv(raw, index=False)
    schema = tmp_path / "schema.csv"
    schema.write_text("column,kind,ordinal_order\nage,continuous,\ntarget,categorical,\n")
    cfg = Config(
        name="toy",
        data=DataConfig(
            source="csv",
            path=str(raw),
            target_column="target",
            variable_schema_path=str(schema),
            data_dir=str(tmp_path / "derived"),
            train_fraction=0.5,
            tuning_fraction=0.0,
            holdout_fraction=0.5,
        ),
    )
    dataset = load_dataset(cfg)
    train = dataset.paths()["train"]
    first = train.read_bytes()

    start_archive_run()
    load_dataset(cfg)  # the same data: the files are not touched
    assert not (dataset.data_dir / SUPERSEDED_DIRNAME).exists()

    start_archive_run()
    frame.assign(age=frame["age"] + 100).to_csv(raw, index=False)
    load_dataset(cfg)
    assert train.read_bytes() != first
    assert [p.read_bytes() for p in _kept(dataset.data_dir, train.name)] == [first]
    # The manifest that described the earlier data is kept with it.
    assert len(_kept(dataset.data_dir, "dataset_manifest.json")) == 1


def test_a_figure_drawn_again_is_kept_only_when_it_differs(tmp_path):
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go

    from synthdata.plotting import save_matplotlib_figure, save_plotly_figure

    def draw(values):
        fig, ax = plt.subplots()
        ax.plot(values)
        # PDF and SVG carry the time of saving unless it is left out.
        save_matplotlib_figure(
            fig, tmp_path / "generation" / "ctgan", formats=("png", "pdf", "svg"), root=tmp_path
        )
        plt.close(fig)
        save_plotly_figure(
            go.Figure(go.Scatter(y=values)), tmp_path / "hpo" / "history", root=tmp_path
        )

    draw([1, 2, 3])
    start_archive_run()
    draw([1, 2, 3])
    assert not (tmp_path / SUPERSEDED_DIRNAME).exists()

    start_archive_run()
    draw([3, 2, 1])
    (folder,) = superseded_folders(tmp_path)
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.*")) == [
        "README.txt",
        "generation/ctgan.pdf",
        "generation/ctgan.png",
        "generation/ctgan.svg",
        "hpo/history.html",
    ]


def test_a_command_and_the_stage_it_calls_are_one_run(tmp_path):
    from synthdata.utils import one_archive_run

    for name in ("a.csv", "b.csv", "c.csv"):
        (tmp_path / name).write_text(name)
    before = archive_stamp()

    @one_archive_run
    def command():
        first = archive_superseded([tmp_path / "a.csv"], tmp_path, "loading the data")
        start_archive_run()  # the stage function the command calls
        assert archive_superseded([tmp_path / "b.csv"], tmp_path, "the stage") == first
        return first

    folder = command()
    assert folder.name != before  # the command's own time, not its caller's
    # Outside a command a stage starts its own run again.
    start_archive_run()
    assert archive_superseded([tmp_path / "c.csv"], tmp_path, "later") != folder


def test_same_size_content_written_twice_in_a_row_is_compared_by_its_bytes(tmp_path):
    import os

    path = tmp_path / "table.csv"
    path.write_text("a,1\n")
    for text in ("a,1\n", "a,2\n"):
        start_archive_run()
        with versioned_write(path, tmp_path) as draft:
            draft.write_text(text)
            os.utime(draft, (1, 1))  # a clock too coarse to tell the two drafts apart
        os.utime(path, (1, 1))
    assert path.read_text() == "a,2\n"


def test_a_report_and_cards_written_again_keep_the_earlier_ones(make_config, make_dataset, mocker):
    from datetime import datetime
    from pathlib import Path

    import pandas as pd

    from synthdata.evaluation.model_cards import CARDS_DIRNAME
    from synthdata.evaluation.report import save_evaluation_report

    cfg = make_config()
    dataset = make_dataset()

    def combined(score):
        table = pd.DataFrame(index=["ctgan__rep1", "tvae__rep1"])
        for kind in ("overall", "utility", "privacy"):
            table[("__all__", kind, "rank")] = [score, 0.4]
        table.columns = pd.MultiIndex.from_tuples(table.columns)
        return table

    report = save_evaluation_report(cfg, dataset, combined(0.9), {})
    evaluation = report.parent
    first = report.read_bytes()
    # Written again in the same run (after the plots): this run's own draft.
    save_evaluation_report(cfg, dataset, combined(0.9), {})
    start_archive_run()
    save_evaluation_report(cfg, dataset, combined(0.9), {})
    assert report.read_bytes() == first
    assert not (evaluation / SUPERSEDED_DIRNAME).exists()

    # Written on a later day with nothing else changed: the cards are the same cards.
    card = evaluation / CARDS_DIRNAME / "ctgan.md"
    dated = card.read_text()
    assert " on 20" in dated
    mocker.patch(
        "synthdata.evaluation.model_cards.datetime",
        mocker.Mock(now=lambda tz=None: datetime(2031, 1, 2, tzinfo=tz)),
    )
    start_archive_run()
    save_evaluation_report(cfg, dataset, combined(0.9), {})
    assert card.read_text() == dated and report.read_bytes() == first
    assert not (evaluation / SUPERSEDED_DIRNAME).exists()

    # A later run (synthdata-plot after an upgrade, say) that words it differently.
    start_archive_run()
    save_evaluation_report(cfg, dataset, combined(0.8), {})
    assert [p.read_bytes() for p in _kept(evaluation, "report.md")] == [first]
    # The cards came out the same (they read the tables on disk), so they stay.
    assert (evaluation / CARDS_DIRNAME / "ctgan.md").exists()
    assert not _kept(evaluation, f"{CARDS_DIRNAME}/ctgan.md")
    # A report says where earlier outputs are, and that they are not its results.
    start_archive_run()
    save_evaluation_report(cfg, dataset, combined(0.7), {})
    assert len(_kept(evaluation, "report.md")) == 2
    index = report.read_text().split("## 8. File index")[1]
    assert f"{SUPERSEDED_DIRNAME}/ (evaluation)" in index and "Not this run's results" in index
    assert Path(cfg.evaluation.output_dir) == evaluation


def test_a_first_identical_write_does_not_make_the_file_this_runs_own(tmp_path):
    # A table written once per model: unchanged for the first, changed for the second.
    table = tmp_path / "column_differences.csv"
    table.write_text("earlier run")
    start_archive_run()
    with versioned_write(table, tmp_path) as draft:
        draft.write_text("earlier run")
    assert superseded_folders(tmp_path) == []
    with versioned_write(table, tmp_path) as draft:
        draft.write_text("this run")
    (folder,) = superseded_folders(tmp_path)
    assert (folder / table.name).read_text() == "earlier run"
    # From here on it is this run's own draft.
    with versioned_write(table, tmp_path) as draft:
        draft.write_text("this run, again")
    assert superseded_folders(tmp_path) == [folder] and table.read_text() == "this run, again"


def test_link_targets_are_encoded_so_a_space_or_parenthesis_does_not_end_the_link(tmp_path):
    from urllib.parse import unquote

    from synthdata import layout

    figure = tmp_path / "plots" / "col (a) b.png"
    target = layout.link_target(figure, tmp_path / "evaluation")
    assert target == "../plots/col%20%28a%29%20b.png"
    assert (tmp_path / "evaluation" / unquote(target)).resolve() == figure.resolve()
    assert layout.link_target(tmp_path / "a" / "b.csv", tmp_path) == "a/b.csv"
