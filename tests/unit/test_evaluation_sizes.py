"""Scoring every dataset on the reference number of rows (synthdata.evaluation.sizes)."""

import numpy as np
import pandas as pd
import pytest

from synthdata.evaluation import sizes
from synthdata.evaluation.checks import _size_checks

pytestmark = pytest.mark.unit


def _frame(n: int, seed: int = 0, share: float = 0.25) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = np.zeros(n, dtype=int)
    target[: round(n * share)] = 1
    return pd.DataFrame({"x": rng.normal(size=n), "target": rng.permutation(target)})


def test_a_larger_dataset_is_cut_to_the_reference_and_the_others_are_untouched():
    datasets = {
        "ctgan__rep1": _frame(100),
        "ensemble__rep1": _frame(400, seed=1),
        "small__rep1": _frame(60, seed=2),
        "short_fit__rep1": _frame(97, seed=4),
        "baseline_train_copy__rep1": _frame(100, seed=3),
    }
    sources = {"ensemble__rep1": sizes.EXTERNAL, "small__rep1": sizes.EXTERNAL}
    scored, table = sizes.equalize(datasets, 100, seed=7, sources=sources, stratify_column="target")

    assert {name: len(frame) for name, frame in scored.items()} == {
        "ctgan__rep1": 100,
        "ensemble__rep1": 100,
        "small__rep1": 60,
        "short_fit__rep1": 97,
        "baseline_train_copy__rep1": 100,
    }
    assert scored["ctgan__rep1"] is datasets["ctgan__rep1"]
    table = table.set_index("model")
    assert table.loc["ensemble__rep1", ["source", "rows_supplied", "rows_scored"]].tolist() == [
        sizes.EXTERNAL,
        400,
        100,
    ]
    assert table.loc["ensemble__rep1", "note"].startswith(sizes.NOTE_SUBSAMPLED)
    assert table.loc["small__rep1", "note"] == sizes.NOTE_SMALLER
    assert table.loc["ctgan__rep1", ["source", "note"]].tolist() == [sizes.GENERATED, ""]
    assert table.loc["baseline_train_copy__rep1", "source"] == sizes.BASELINE
    # A set the generate stage wrote short (a class quota it could not fill) is
    # flagged but stays ranked; a hand-made short set is left out.
    assert table.loc["short_fit__rep1", "note"] == sizes.NOTE_SMALLER_RANKED
    assert set(sizes.mismatched(table.reset_index())["model"]) == {
        "ensemble__rep1",
        "small__rep1",
        "short_fit__rep1",
    }
    assert sizes.unranked_models(table.reset_index()) == ["small"]

    _, kept = sizes.equalize(
        datasets, 100, seed=7, sources=sources, stratify_column="target", enabled=False
    )
    assert kept.set_index("model").loc["ensemble__rep1", "note"] == sizes.NOTE_KEPT_LARGER
    assert sizes.unranked_models(kept) == ["ensemble", "small"]


def test_a_short_baseline_is_noted_as_such_and_stays_ranked():
    _, table = sizes.equalize({"baseline_train_copy__rep1": _frame(80)}, 100, seed=7)
    assert table.loc[0, "note"] == sizes.NOTE_BASELINE_SMALLER
    assert sizes.unranked_models(table) == []


def test_a_model_with_one_short_replicate_is_left_out_whole_and_baselines_never_are():
    rows = [
        ["ctgan__rep1", sizes.GENERATED, 100, 100, 100, ""],
        ["mixed__rep1", sizes.EXTERNAL, 100, 100, 100, ""],
        ["mixed__rep2", sizes.EXTERNAL, 90, 90, 100, sizes.NOTE_SMALLER],
        ["baseline_train_copy__rep1", sizes.BASELINE, 80, 80, 100, ""],
    ]
    table = pd.DataFrame(rows, columns=sizes.COLUMNS)
    assert sizes.unranked_models(table) == ["mixed"]
    # The full-size replicate says why it is missing from the ranking.
    checks = pd.DataFrame(_size_checks(table)).astype(str)
    assert checks.apply(
        lambda r: "mixed__rep1" in r.values and r.str.contains("left out").any(), axis=1
    ).any()
    assert sizes.unranked_models(table.head(1)) == [] and sizes.unranked_models(None) == []


def test_the_subsample_is_rows_of_the_dataset_keeps_class_shares_and_repeats():
    full = _frame(400, seed=1, share=0.25)
    kept, stratified = sizes.subsample(full, 100, 7, "target")
    again, _ = sizes.subsample(full, 100, 7, "target")
    other, _ = sizes.subsample(full, 100, 8, "target")

    assert stratified
    pd.testing.assert_frame_equal(kept, again)
    assert not kept.index.equals(other.index)
    # Rows of the supplied file, each at most once, in their original order.
    assert kept.index.is_unique and kept.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(kept, full.loc[kept.index])
    # scikit-learn's stratified split keeps each class's share exactly here.
    assert kept["target"].mean() == full["target"].mean() == 0.25

    # What evaluation scores is that draw, numbered from 0 like a file read back.
    scored, _ = sizes.equalize({"e__rep1": full}, 100, seed=7, stratify_column="target")
    pd.testing.assert_frame_equal(scored["e__rep1"], kept.reset_index(drop=True))


def test_replicates_of_one_model_draw_different_rows():
    full = _frame(400, seed=1)
    scored, _ = sizes.equalize({"e__rep1": full, "e__rep2": full}, 100, seed=7)
    assert not scored["e__rep1"].equals(scored["e__rep2"])


def test_a_class_too_small_to_stratify_falls_back_to_a_plain_random_sample():
    full = _frame(400, seed=1)
    full.loc[0, "target"] = 9  # a class with one row
    scored, table = sizes.equalize({"e__rep1": full}, 100, seed=7, stratify_column="target")
    assert len(scored["e__rep1"]) == 100
    assert table["note"].iloc[0] == f"{sizes.NOTE_SUBSAMPLED} (random rows)"


def test_switched_off_keeps_every_row_and_says_so():
    full = _frame(400, seed=1)
    scored, table = sizes.equalize({"e__rep1": full}, 100, seed=7, enabled=False)
    assert scored["e__rep1"] is full
    assert table[["rows_scored", "note"]].iloc[0].tolist() == [400, sizes.NOTE_KEPT_LARGER]


def test_a_baseline_is_never_cut():
    scored, table = sizes.equalize({"baseline_marginals__rep1": _frame(400)}, 100, seed=7)
    assert len(scored["baseline_marginals__rep1"]) == 400
    assert table["note"].iloc[0] == ""


def test_size_checks_warn_for_each_off_size_dataset_and_once_per_short_baseline():
    datasets = {
        "ctgan__rep1": _frame(100),
        "ensemble__rep1": _frame(400),
        "small__rep1": _frame(60),
        "baseline_train_copy__rep1": _frame(80),
        "baseline_train_copy__rep2": _frame(80),
        "baseline_marginals__rep1": _frame(100),
    }
    _, table = sizes.equalize(datasets, 100, seed=7)
    rows = pd.DataFrame(_size_checks(table)).set_index("model")

    assert (rows["check"] == "rows_match_reference").all()
    assert rows["status"].to_dict() == {
        "ctgan__rep1": "pass",
        "ensemble__rep1": "warn",
        "small__rep1": "warn",
        "baseline_train_copy": "warn",
    }
    assert "describes that subsample, not the full file" in rows.loc["ensemble__rep1", "detail"]
    assert "not comparable" in rows.loc["small__rep1", "detail"]
    assert rows.loc["baseline_train_copy", ["value", "limit"]].tolist() == [80, 100]
    assert _size_checks(None) == []


def test_superseded_outputs_are_archived_with_their_reason_not_deleted(tmp_path):
    from synthdata.utils import SUPERSEDED_DIRNAME, archive_superseded

    card = tmp_path / "model_cards" / "small.md"
    card.parent.mkdir()
    card.write_text("old card")
    kept = tmp_path / "model_cards" / "ctgan.md"
    kept.write_text("current card")

    folder = archive_superseded([card, tmp_path / "missing.csv"], tmp_path, "no longer ranked")

    assert folder is not None and folder.parent == tmp_path / SUPERSEDED_DIRNAME
    assert not card.exists() and kept.read_text() == "current card"
    assert (folder / "model_cards" / "small.md").read_text() == "old card"
    assert "no longer ranked" in (folder / "README.txt").read_text()
    # Nothing to archive: no empty folder is left behind.
    assert archive_superseded([tmp_path / "missing.csv"], tmp_path, "x") is None


def test_a_real_reference_is_cut_to_the_synthetic_row_count_and_never_padded():
    real = _frame(200)
    cut = sizes.size_matched_real_rows(real, 80, seed=3, stratify_column="target")
    assert len(cut) == 80 and set(cut.index) < set(real.index)
    # Stratified: the minority class keeps its quarter of the rows.
    assert cut["target"].sum() == 20
    again = sizes.size_matched_real_rows(real, 80, seed=3, stratify_column="target")
    assert list(cut.index) == list(again.index)
    for n_rows in (200, 500, None):
        assert sizes.size_matched_real_rows(real, n_rows, 3, "target") is real


def test_library_metrics_are_flagged_when_the_datasets_are_smaller_than_train():
    from synthdata.evaluation.checks import _real_reference_size_check

    _, table = sizes.equalize({"ctgan__rep1": _frame(100)}, 100, seed=7)
    rows = _real_reference_size_check(table, _frame(160))
    assert [(r["check"], r["status"], r["value"], r["limit"]) for r in rows] == [
        ("library_real_reference_rows", "warn", 160, 100)
    ]
    # Same size, or more synthetic rows than train (the baseline check covers that): no row.
    assert _real_reference_size_check(table, _frame(100)) == []
    assert _real_reference_size_check(table, _frame(90)) == []
    assert _real_reference_size_check(None, _frame(100)) == []
