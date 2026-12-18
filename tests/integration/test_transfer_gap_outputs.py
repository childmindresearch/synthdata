"""The transfer gap in a real run of the CLIs on the fixture: its columns are
written, follow the formula, sit where the baselines put them and stay out
of the ranking unless asked for."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthdata.evaluation.transfer_gap import GAP_METRICS, REPORTED_COLUMNS, SCORES

pytestmark = pytest.mark.integration


def test_transfer_gap_is_reported_and_not_ranked_by_default(pipeline_run):
    table = pd.read_csv(pipeline_run.evaluation_dir / "tstr_holdout.csv", index_col=0)
    assert set(GAP_METRICS) | set(REPORTED_COLUMNS) <= set(table.columns)
    for score in SCORES:
        trtr, tstr = table[f"trtr_{score}"], table[f"tstr_{score}"]
        tsts, part = table[f"tsts_{score}"], table[f"part_tstr_{score}"]
        assert trtr.nunique() == 1 and np.isfinite(trtr).all()
        np.testing.assert_allclose(table[f"tstr_gap_{score}"], (trtr - tstr).abs(), atol=1e-12)
        np.testing.assert_allclose(table[f"tsts_gap_{score}"], (tsts - part).abs(), atol=1e-12)
        np.testing.assert_allclose(
            table[f"transfer_gap_{score}"],
            (trtr - tstr).abs() + (tsts - part).abs(),
            atol=1e-12,
        )

    combined = pipeline_run.combined()
    directions = pd.read_csv(pipeline_run.evaluation_dir / "metric_directions.csv", index_col=2)
    for metric in GAP_METRICS:
        assert ("custom", "utility", metric) in combined.columns
        assert directions.loc[metric, "direction"] == "unranked"
    primary_table = pd.read_csv(pipeline_run.evaluation_dir / "primary_metrics.csv")
    assert not primary_table.astype(str).apply(lambda c: c.str.contains("transfer_gap")).any().any()
    assert "transfer_gap_kappa" in pipeline_run.report_path.read_text()


def test_train_copy_is_closer_to_real_data_than_the_marginals(pipeline_run):
    """The fixture draws fewer rows than the train split has, so the copy and
    the reference are two subsamples of the real rows: the copy's TSTR term
    is small, not 0 (it is exactly 0 when both are all train rows, see the
    unit tests). With every relationship removed the marginals lose the
    real score."""
    table = pd.read_csv(pipeline_run.evaluation_dir / "tstr_holdout.csv", index_col=0)
    copy = table[table.index.str.startswith("baseline_train_copy")]
    marginals = table[table.index.str.startswith("baseline_marginals")]
    assert len(copy) and len(marginals)
    for score in SCORES:
        assert copy[f"tstr_gap_{score}"].mean() < marginals[f"tstr_gap_{score}"].mean()
        assert copy[f"transfer_gap_{score}"].mean() < marginals[f"transfer_gap_{score}"].mean()
