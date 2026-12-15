"""Known-answer checks: metrics must rank planted "generators" correctly.

Two synthetic datasets with known properties go through the real evaluation
path (``synthdata.evaluation.run_evaluation``):

* ``copy`` -- rows copied verbatim from the real train split. Perfect fidelity
  and utility, and the worst possible privacy (every row is a real record).
* ``shuffle`` -- the same rows with every column permuted independently.
  Marginals are identical to ``copy``, but all joint structure, including
  the feature/target relationship, is destroyed and no real row survives.

A sign flip, a swapped train/test role or a misaligned column shows up as one
of these orderings failing, without needing exact reference values.
"""

from __future__ import annotations

import copy as copy_module
import dataclasses

import numpy as np
import pandas as pd
import pytest

from synthdata.data import load_dataset, load_imputed_splits
from synthdata.evaluation import run_evaluation

pytestmark = pytest.mark.integration

N_ROWS = 120


@pytest.fixture(scope="module")
def known_answer_run(imputed_run, tmp_path_factory) -> tuple[pd.DataFrame, dict]:
    cfg = copy_module.deepcopy(imputed_run.cfg)
    cfg.evaluation.output_dir = str(tmp_path_factory.mktemp("known_answers"))
    cfg.evaluation.generate_report = False
    cfg.evaluation.save_per_model_syntheval_plots = False
    # The planted copy and shuffle are this module's references already.
    cfg.evaluation.baselines = []
    dataset = load_imputed_splits(load_dataset(cfg))

    real = dataset.train_imputed_df.reset_index(drop=True)
    copied = real.sample(n=N_ROWS, random_state=0).reset_index(drop=True)
    rng = np.random.default_rng(0)
    shuffled = pd.DataFrame(
        {column: rng.permutation(copied[column].to_numpy()) for column in copied.columns}
    )
    # A second seed replicate of the shuffle (a fresh permutation) gives the
    # ranking summary one model with a real spread to put an interval on.
    reshuffled = pd.DataFrame(
        {column: rng.permutation(copied[column].to_numpy()) for column in copied.columns}
    )
    return run_evaluation(
        cfg,
        dataset,
        {
            "copy": copied,
            # Same rows with the columns reversed: every metric must match by
            # name, so its scores must equal the copy's.
            "copy_twin": copied[copied.columns[::-1]].copy(),
            "shuffle": shuffled,
            "shuffle__rep1": reshuffled,
        },
    )


@pytest.fixture(scope="module")
def known_answers(known_answer_run) -> pd.DataFrame:
    return known_answer_run[0]


@pytest.fixture(scope="module")
def train_size(imputed_run) -> int:
    return len(load_dataset(imputed_run.cfg).train_df)


def _metric(combined: pd.DataFrame, metric: str) -> pd.Series:
    matches = [c for c in combined.columns if c[2] == metric]
    assert len(matches) == 1, (metric, matches)
    return combined[matches[0]].astype(float)


def test_copied_rows_are_at_zero_distance_from_real_rows(known_answers):
    dcr = _metric(known_answers, "median_DCR")
    assert dcr["copy"] == pytest.approx(0.0, abs=1e-9)
    assert dcr["shuffle"] > 0


def test_synthcity_detects_rows_copied_from_train(known_answers, train_size):
    # synthcity scores equal-size samples: it draws N_ROWS of the train rows and
    # reports the share found among the N_ROWS copies. At most
    # train_size - N_ROWS of those draws can fall outside the copied rows.
    common = _metric(known_answers, "sanity.common_rows_proportion.score")
    assert common["copy"] >= 1 - (train_size - N_ROWS) / N_ROWS - 1e-9
    assert common["shuffle"] <= 0.1


def test_hit_rate_counts_reproduced_real_records(known_answers, train_size):
    # Every copied row matches a real train row, so the share of real records
    # hit equals the share of train that was copied.
    hit_rate = _metric(known_answers, "hit_rate")
    assert hit_rate["copy"] == pytest.approx(N_ROWS / train_size, abs=1e-9)
    assert hit_rate["shuffle"] < hit_rate["copy"]


def test_syntheval_marginals_cannot_tell_shuffle_from_copy(known_answers):
    # Shuffling preserves every marginal exactly, so marginal fidelity must be
    # identical for both; it must not be what separates them.
    for metric in ("ks_tvd_stat", "avg_h_dist"):
        values = _metric(known_answers, metric)
        assert values["shuffle"] == pytest.approx(values["copy"], abs=1e-12), metric


def test_synthcity_marginals_cannot_tell_shuffle_from_copy(known_answers):
    ks = _metric(known_answers, "stats.ks_test.marginal")
    assert ks["shuffle"] == pytest.approx(ks["copy"], abs=1e-12)


def test_joint_structure_metrics_prefer_the_copy(known_answers):
    corr = _metric(known_answers, "corr_mat_diff")
    assert corr["copy"] < corr["shuffle"]
    # The ranked version measures against the holdout: the copy is no longer
    # at zero (two samples of the same patients' population differ), and the
    # shuffle, with no joint structure left, is still further away.
    holdout = _metric(known_answers, "corr_mat_diff_holdout")
    assert 0 < holdout["copy"] < holdout["shuffle"]
    detection = _metric(known_answers, "detection.detection_xgb.mean")
    assert detection["shuffle"] > 0.5
    # Cross-validation splits each copied row from its real twin, so the
    # classifier learns the twin's opposite label (raw AUC near 0). Detection
    # is reported two-sided, so copies count as detectable, not as perfect.
    assert detection["copy"] > 0.9


def test_train_on_synthetic_utility_tracks_the_target_signal(known_answers):
    tstr = _metric(known_answers, "performance.xgb.syn_id")
    assert tstr["copy"] - tstr["shuffle"] >= 0.15
    assert abs(tstr["shuffle"] - 0.5) <= 0.2


def test_ranking_puts_copy_above_shuffle_on_utility(known_answers):
    utility = known_answers[("__all__", "utility", "rank")].astype(float)
    assert utility["copy"] > utility["shuffle"]


def test_ranking_puts_copy_above_shuffle_on_fidelity(known_answers):
    # Fidelity is its own type score. Its ranked metric is the correlation
    # difference against the holdout, which the shuffle (no joint structure)
    # loses although its marginals are the copy's.
    fidelity = known_answers[("__all__", "fidelity", "rank")].astype(float)
    assert fidelity["copy"] > fidelity["shuffle"]


def test_distribution_comparisons_are_filed_under_fidelity(known_answers):
    types = {metric: type_ for _, type_, metric in known_answers.columns}
    for metric in (
        "corr_mat_diff_holdout",
        "corr_mat_diff",
        "ks_tvd_stat",
        "avg_h_dist",
        "stats.ks_test.marginal",
        "detection.detection_xgb.mean",
    ):
        assert types[metric] == "fidelity", metric
    # Fitting a model and scoring it stays utility; closeness to training
    # records is privacy.
    for metric in ("performance.xgb.syn_id", "tstr_macro_f1"):
        assert types[metric] == "utility", metric
    assert types["hit_rate"] == "privacy"


def test_identical_inputs_get_identical_scores(known_answers):
    numeric = known_answers.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, numeric.notna().any()]
    first, twin = numeric.loc["copy"], numeric.loc["copy_twin"]
    differs = [c for c in numeric.columns if not np.isclose(first[c], twin[c], equal_nan=True)]
    assert not differs, differs


def test_ranking_summary_pools_seed_replicates(known_answer_run):
    combined, extras = known_answer_run
    summary = extras["ranking_summary"]
    assert sorted(summary.index) == ["copy", "copy_twin", "shuffle"]
    shuffle = summary.loc["shuffle"]
    assert shuffle["n_replicates"] == 2
    utility = combined[("__all__", "utility", "rank")].astype(float)
    assert shuffle["utility_mean"] == pytest.approx(utility[["shuffle", "shuffle__rep1"]].mean())
    assert shuffle["utility_ci_low"] <= shuffle["utility_mean"] <= shuffle["utility_ci_high"]
    # Two seeds give a wide interval (t = 12.7 at one degree of freedom), so
    # only check that the copy beats every shuffle replicate.
    assert (utility[["shuffle", "shuffle__rep1"]] < summary.loc["copy", "utility_mean"]).all()


def test_class_metrics_track_the_target_signal(known_answers):
    # Holdout TSTR (XGBoost fit on each dataset, scored on the real test split).
    # Prior matching keeps the shuffle's macro-F1 well above zero, so only
    # its order is checked; balanced accuracy has a fixed chance level.
    f1 = _metric(known_answers, "tstr_macro_f1")
    assert f1["copy"] > f1["shuffle"]
    balanced = _metric(known_answers, "tstr_balanced_accuracy")
    assert balanced["copy"] > balanced["shuffle"]
    assert abs(balanced["shuffle"] - 0.5) <= 0.2


def test_holdout_distances_flag_the_copy_as_closer_to_train(known_answers):
    # The share is taken against a train sample as large as the test split
    # (0.5 = no memorization). Copies of sampled rows sit at distance 0, so
    # the copy lands well above 0.5; a shuffle has no such pull.
    closer = _metric(known_answers, "dcr_closer_to_train_share")
    assert closer["copy"] - closer["shuffle"] >= 0.15
    assert abs(closer["shuffle"] - 0.5) <= 0.15
    auc = _metric(known_answers, "distance_mia_auc")
    assert auc["copy"] > auc["shuffle"]
    ratio = _metric(known_answers, "dcr_holdout_ratio")
    assert ratio["copy"] == pytest.approx(0.0, abs=1e-9)


@pytest.fixture(scope="module")
def roleless_run(imputed_run, tmp_path_factory) -> pd.DataFrame:
    """The copy scored with no sensitive or protected columns declared."""
    cfg = copy_module.deepcopy(imputed_run.cfg)
    cfg.evaluation.output_dir = str(tmp_path_factory.mktemp("no_roles"))
    cfg.evaluation.generate_report = False
    cfg.evaluation.baselines = []
    cfg.evaluation.synthcity.enabled = False
    cfg.evaluation.log_disparity.protected_columns = []
    cfg.evaluation.log_disparity.protected_map = []
    cfg.evaluation.log_disparity.protected_bins = []
    cfg.data.sensitive_columns = []
    cfg.data.protected_columns = []
    dataset = dataclasses.replace(
        load_imputed_splits(load_dataset(imputed_run.cfg)),
        sensitive_columns=[],
        protected_columns=[],
    )
    real = dataset.train_imputed_df.reset_index(drop=True)
    return run_evaluation(cfg, dataset, {"copy": real.sample(n=N_ROWS, random_state=0)})[0]


def test_role_metrics_are_skipped_when_their_role_is_empty(roleless_run):
    metrics = set(roleless_run.columns.get_level_values("metric"))
    # SynthEval's attribute disclosure needs sensitive columns and its
    # fairness metrics need protected ones; both are left out, not NaN.
    assert "att_discl_risk" not in metrics
    assert not {"statistical_parity", "equalized_odds", "equal_opportunity"} & metrics
    # Anonymeter falls back to singling out, which needs no roles.
    assert np.isfinite(_metric(roleless_run, "anonymeter_singling_out_risk")["copy"])
    assert "mia_recall" in metrics


@pytest.fixture(scope="module")
def collapsed_run(imputed_run, tmp_path_factory) -> tuple[pd.DataFrame, dict]:
    """The copy next to a collapsed "generator" whose rows all hold one target class.

    A collapsed generator leaves the one-vs-rest target constant in its
    synthetic data, so SynthEval's AUROC difference refuses it in every pass.
    The run must finish and score that model as missing, not stop.

    The fixture's target is binary, so the positive class is split by ``SEX``
    into two classes in every frame: with three classes the evaluation runs
    the one-vs-rest passes (``class_averaging: ovr_macro``) this test is about.
    No protected columns are declared, so the fairness metrics (which still
    score a one-class synthetic set) leave the passes and ``auroc_diff`` is
    their only metric: every metric refuses the collapsed model, the case that
    stopped the stage.
    """
    cfg = copy_module.deepcopy(imputed_run.cfg)
    cfg.evaluation.output_dir = str(tmp_path_factory.mktemp("collapsed"))
    cfg.evaluation.generate_report = False
    cfg.evaluation.save_per_model_syntheval_plots = False
    cfg.evaluation.baselines = []
    cfg.evaluation.synthcity.enabled = False
    cfg.evaluation.class_averaging = "ovr_macro"
    cfg.evaluation.log_disparity.protected_columns = []
    cfg.evaluation.log_disparity.protected_map = []
    cfg.evaluation.log_disparity.protected_bins = []
    cfg.data.protected_columns = []
    dataset = dataclasses.replace(load_imputed_splits(load_dataset(cfg)), protected_columns=[])
    target = dataset.target_column
    sex = dataset.train_imputed_df["SEX"]
    first_sex = sorted(sex.dropna().unique())[0]

    def three_classes(frame):
        if frame is None or target not in frame or "SEX" not in frame:
            return frame
        frame = frame.copy()
        split = (frame[target] == 1) & (frame["SEX"] != first_sex)
        frame.loc[split, target] = 2
        return frame

    dataset = dataclasses.replace(
        dataset,
        **{
            field.name: three_classes(getattr(dataset, field.name))
            for field in dataclasses.fields(dataset)
            if isinstance(getattr(dataset, field.name), pd.DataFrame)
        },
    )
    real = dataset.train_imputed_df.reset_index(drop=True)
    assert real[target].nunique() == 3
    majority = real[target].value_counts().idxmax()
    one_class = real[real[target] == majority]
    collapsed = one_class.sample(n=N_ROWS, replace=len(one_class) < N_ROWS, random_state=0)
    return run_evaluation(
        cfg,
        dataset,
        {
            "copy": real.sample(n=N_ROWS, random_state=0).reset_index(drop=True),
            "collapsed": collapsed.reset_index(drop=True),
        },
    )


def test_a_collapsed_model_is_scored_as_missing_not_a_crash(collapsed_run):
    combined, extras = collapsed_run
    assert {"copy", "collapsed"} <= set(combined.index)
    auroc = _metric(combined, "auroc")
    assert np.isfinite(auroc["copy"]) and np.isnan(auroc["collapsed"])
    per_class = extras["ovr_per_class"]
    assert per_class.loc["collapsed"].xs("auroc", level="metric").isna().all()
    assert per_class.loc["copy"].xs("auroc", level="metric").notna().all()


@pytest.fixture(scope="module")
def oversize_runs(imputed_run, tmp_path_factory) -> dict:
    """The whole train split scored as a dataset, with and without size equalising.

    The reference size is ``N_ROWS`` (the fixture's ``generation.n_samples``)
    and the train split is larger, so the "generator" hands in more rows than
    every other dataset has.
    """
    results = {}
    for equalize in (True, False):
        cfg = copy_module.deepcopy(imputed_run.cfg)
        folder = tmp_path_factory.mktemp(f"oversize_{equalize}")
        cfg.evaluation.output_dir = str(folder)
        cfg.evaluation.generate_report = False
        cfg.evaluation.save_per_model_syntheval_plots = False
        cfg.evaluation.baselines = []
        cfg.evaluation.synthcity.enabled = False
        cfg.evaluation.custom.enabled = False
        cfg.evaluation.syntheval.metrics = ["hit_rate"]
        cfg.evaluation.equalize_size = equalize
        dataset = load_imputed_splits(load_dataset(cfg))
        real = dataset.train_imputed_df.reset_index(drop=True)
        combined, extras = run_evaluation(
            cfg,
            dataset,
            {
                "copy": real.sample(n=N_ROWS, random_state=0),
                "whole_train": real,
                "short": real.sample(n=N_ROWS // 2, random_state=1),
            },
            sources={"whole_train": "external", "short": "external"},
        )
        unranked = pd.read_csv(folder / "unranked_datasets.csv", header=[0, 1, 2], index_col=0)
        results[equalize] = (
            combined,
            {**extras, "unranked_file": unranked},
            pd.read_csv(folder / "dataset_sizes.csv"),
        )
    return results


def test_a_larger_dataset_is_scored_on_the_reference_number_of_rows(oversize_runs, train_size):
    """Known answer: SynthEval's hit rate is the share of real records reproduced.

    A copy of all train rows reproduces every record (hit rate 1), a copy of
    ``N_ROWS`` of them ``N_ROWS / train_size``: the metric moves with the
    number of synthetic rows alone. With equalising, the larger copy is cut
    to ``N_ROWS`` rows first and scores what the reference-size copy scores.
    """
    assert train_size > N_ROWS
    combined, extras, table = oversize_runs[True]
    hit_rate = _metric(combined, "hit_rate")
    assert hit_rate["whole_train"] == pytest.approx(N_ROWS / train_size, abs=1e-9)
    assert hit_rate["whole_train"] == pytest.approx(hit_rate["copy"], abs=1e-9)
    table = table.set_index("model")
    assert table.loc["whole_train", ["source", "rows_supplied", "rows_scored"]].tolist() == [
        "external",
        train_size,
        N_ROWS,
    ]
    assert table.loc["copy", ["source", "rows_supplied", "rows_scored"]].tolist() == [
        "generated",
        N_ROWS,
        N_ROWS,
    ]
    checks = extras["checks"].set_index(["check", "model"])["status"]
    assert checks[("rows_match_reference", "whole_train")] == "warn"
    assert checks[("rows_match_reference", "copy")] == "pass"


def test_a_smaller_dataset_is_scored_but_left_out_of_the_ranking(oversize_runs, train_size):
    """Half the reference rows reproduce half as many records: scored, not ranked."""
    combined, extras, _ = oversize_runs[True]
    assert "short" not in combined.index and set(combined.index) == {"copy", "whole_train"}
    unranked = extras["unranked_file"]
    assert list(unranked.index) == ["short"]
    assert _metric(unranked, "hit_rate")["short"] == pytest.approx(
        (N_ROWS // 2) / train_size, abs=1e-9
    )
    checks = extras["checks"].set_index(["check", "model"])["status"]
    assert checks[("rows_match_reference", "short")] == "warn"


def test_without_equalising_the_larger_dataset_scores_on_its_size(oversize_runs, train_size):
    combined, extras, table = oversize_runs[False]
    # Scored on its own size, so not comparable: kept out of the ranked table.
    assert list(combined.index) == ["copy"]
    assert set(extras["unranked_file"].index) == {"whole_train", "short"}
    hit_rate = {**_metric(combined, "hit_rate"), **_metric(extras["unranked_file"], "hit_rate")}
    assert hit_rate["whole_train"] == pytest.approx(1.0, abs=1e-9)
    assert hit_rate["copy"] == pytest.approx(N_ROWS / train_size, abs=1e-9)
    assert table.set_index("model").loc["whole_train", "rows_scored"] == train_size
    checks = extras["checks"].set_index(["check", "model"])["status"]
    assert checks[("rows_match_reference", "whole_train")] == "warn"
