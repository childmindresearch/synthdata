"""End-to-end checks on one real impute → generate → evaluate → plot run.

Every assertion here reads artifacts the real CLIs wrote for the committed
clinic fixture (see ``fixtures/make_fixture.py``). Tests marked
``xfail(strict=True)`` pin a known validity bug in the current pipeline: they
fail today, and the strict marker makes the suite go red the moment the bug
is fixed so the marker gets removed and the check starts guarding the fix.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthdata.config import Config
from synthdata.data import load_dataset, load_imputed_splits
from synthdata.evaluation.fairness_gaps import FAIRNESS_GAP_METRICS
from synthdata.generation.hpo import SCREENS

from .conftest import FIXTURE_CSV

pytestmark = pytest.mark.integration

FEATURES = ["AGE", "SEX", "SITE", "SMOKER", "BMI", "LAB_A", "LAB_B", "SEVERITY", "DIAGNOSIS"]
COLUMNS = [*FEATURES, "target"]
CATEGORICAL = ["SEX", "SITE", "SMOKER", "SEVERITY", "DIAGNOSIS", "target"]
NUMERIC = ["AGE", "BMI", "LAB_A", "LAB_B"]
HPO_MODELS = ["arf", "ctgan"]
MODELS = sorted([*HPO_MODELS, *(f"{m}_hpo" for m in HPO_MODELS)])
#: Dataset names: one replicate each (``<model>__rep1``).
DATASETS = [f"{m}__rep1" for m in MODELS]
BASELINES = ["baseline_marginals", "baseline_train_copy"]


@pytest.fixture(scope="module")
def dataset(pipeline_run):
    return load_imputed_splits(load_dataset(pipeline_run.cfg))


@pytest.fixture(scope="module")
def source():
    return pd.read_csv(FIXTURE_CSV)


def _category_set(values: pd.Series) -> set[str]:
    """Category labels with numeric codes normalised (1 == 1.0)."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        return {repr(float(v)) for v in numeric}
    return set(values.astype(str))


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


def test_split_is_disjoint_complete_and_stratified(dataset, pipeline_run, source):
    cfg = pipeline_run.cfg
    train, test = dataset.train_df, dataset.test_df
    assert set(train.index).isdisjoint(test.index)
    assert sorted([*train.index, *test.index]) == list(range(len(dataset.full_df)))
    # Fractions are row shares built from whole patients; train includes tuning.
    n_patients = source["patient_id"].nunique()
    assert dataset.n_patients["train"] + dataset.n_patients["test"] == n_patients
    assert abs(len(test) / len(dataset.full_df) - cfg.data.holdout_fraction) <= 0.03
    # Stratified on the row-level target; balance stays close.
    assert abs(train["target"].mean() - test["target"].mean()) <= 0.05


def test_patient_identifier_never_reaches_models(dataset, pipeline_run):
    frames = {
        "full": dataset.full_df,
        "train_imputed": dataset.train_imputed_df,
        "test_imputed": dataset.test_imputed_df,
        **pipeline_run.synthetic(),
    }
    for name, frame in frames.items():
        assert "patient_id" not in frame.columns, name


def test_patients_do_not_span_train_and_test(dataset, source):
    train_patients = set(source.loc[dataset.train_df.index, "patient_id"])
    test_patients = set(source.loc[dataset.test_df.index, "patient_id"])
    assert train_patients.isdisjoint(test_patients)


def test_reloaded_imputed_splits_keep_their_patients(dataset, source):
    """Evaluation looks patients up by the row labels of the reloaded imputed frames."""
    assert dataset.train_imputed_df.index.equals(dataset.train_df.index)
    assert dataset.test_imputed_df.index.equals(dataset.test_df.index)
    assert dataset.full_imputed_df.index.equals(dataset.full_df.index)
    looked_up = dataset.patient_ids.loc[dataset.test_imputed_df.index]
    assert looked_up.tolist() == source.loc[dataset.test_df.index, "patient_id"].tolist()
    train_patients = set(dataset.patient_ids.loc[dataset.train_imputed_df.index])
    assert train_patients.isdisjoint(looked_up)


def test_tuning_split_is_a_patient_disjoint_part_of_train(dataset, source, pipeline_run):
    tuning = dataset.tuning_df
    search = dataset.search_train_df
    assert set(tuning.index) <= set(dataset.train_df.index)
    tuning_patients = set(source.loc[tuning.index, "patient_id"])
    assert tuning_patients.isdisjoint(source.loc[search.index, "patient_id"])
    assert tuning_patients.isdisjoint(source.loc[dataset.test_df.index, "patient_id"])
    share = len(tuning) / len(dataset.full_df)
    assert abs(share - pipeline_run.cfg.data.tuning_fraction) <= 0.03


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------


def test_imputation_fills_every_missing_feature(dataset):
    assert dataset.full_df[FEATURES].isna().any().any(), "fixture must contain missing values"
    for name in ("full_imputed_df", "train_imputed_df", "test_imputed_df"):
        frame = getattr(dataset, name)
        assert not frame[COLUMNS].isna().any().any(), name


def test_imputation_preserves_observed_values(dataset):
    raw, imputed = dataset.full_df, dataset.full_imputed_df
    assert raw.index.equals(imputed.index)
    for column in COLUMNS:
        observed = raw[column].notna()
        if column in NUMERIC:
            np.testing.assert_allclose(
                imputed.loc[observed, column].astype(float),
                raw.loc[observed, column].astype(float),
                rtol=0,
                atol=1e-5,
                err_msg=column,
            )
        else:
            assert (
                imputed.loc[observed, column].astype(str) == raw.loc[observed, column].astype(str)
            ).all(), column


def test_imputed_values_are_valid_and_rounded(dataset, pipeline_run):
    raw, imputed = dataset.full_df, dataset.full_imputed_df
    round_rules = pipeline_run.cfg.imputation.round_rules
    for column in FEATURES:
        missing = raw[column].isna()
        if not missing.any():
            continue
        filled = imputed.loc[missing, column]
        if column in CATEGORICAL:
            assert set(filled.astype(str)) <= set(raw[column].dropna().astype(str)), column
        else:
            values = filled.astype(float)
            assert np.isfinite(values).all(), column
            if column in round_rules:
                decimals = round_rules[column]
                np.testing.assert_allclose(values, values.round(decimals), atol=1e-9)


def test_imputed_splits_hold_the_same_rows_as_raw_splits(dataset):
    # Compare on columns that are never missing, as row multisets: the imputed
    # split files are not stored in the raw split's row order.
    complete = [c for c in COLUMNS if dataset.full_df[c].notna().all()]

    def rows(frame):
        values = frame[complete].copy()
        for column in complete:
            if column in NUMERIC:
                values[column] = values[column].astype(float).round(4)
            else:
                values[column] = values[column].astype(str)
        return sorted(map(tuple, values.to_numpy().tolist()))

    assert rows(dataset.train_imputed_df) == rows(dataset.train_df)
    assert rows(dataset.test_imputed_df) == rows(dataset.test_df)


def test_default_imputer_fills_with_observed_train_values(dataset, pipeline_run):
    # The fixture runs the default imputer, miceforest, whose mean matching
    # copies each fill from an observed train value of the same column, so
    # every imputed value is one that was observed in train or kept as observed
    # in test (MissForest's averaged predictions would not be).
    assert pipeline_run.cfg.imputation.method == Config().imputation.method == "miceforest"
    round_rules = pipeline_run.cfg.imputation.round_rules
    for column in NUMERIC:
        if not dataset.full_df[column].isna().any():
            continue
        decimals = round_rules.get(column, 6)
        observed = pd.concat([dataset.train_df[column], dataset.test_df[column]]).dropna()
        imputed = pd.concat([dataset.train_imputed_df[column], dataset.test_imputed_df[column]])
        values = imputed.astype(float).round(decimals)
        assert values.isin(observed.astype(float).round(decimals)).all(), column


def test_missforest_fills_every_gap(imputed_run):
    assert imputed_run.cfg.imputation.method == "missforest"
    split = load_imputed_splits(load_dataset(imputed_run.cfg))
    assert split.full_df[FEATURES].isna().any().any()
    for frame in (split.train_imputed_df, split.test_imputed_df):
        assert not frame[COLUMNS].isna().any().any()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def test_every_configured_model_produced_valid_synthetic_data(pipeline_run, dataset):
    synthetic = pipeline_run.synthetic()
    assert sorted(synthetic) == sorted(DATASETS)
    n_samples = pipeline_run.cfg.generation.n_samples
    train = dataset.train_imputed_df
    indicators = list(dataset.missing_indicator_columns)
    for name, frame in synthetic.items():
        assert list(frame.columns) == [*COLUMNS, *indicators], name
        assert set(frame[indicators].stack().unique()) <= {0, 1}, name
        assert len(frame) == n_samples, name
        assert not frame.isna().any().any(), name
        for column in NUMERIC:
            assert np.isfinite(frame[column].astype(float)).all(), (name, column)
        for column in CATEGORICAL:
            generated = _category_set(frame[column])
            categories = _category_set(train[column])
            assert generated <= categories, (name, column, generated - categories)
        # Both classes present, so downstream classifiers are trainable.
        assert frame["target"].nunique() == 2, name


def test_class_quotas_match_the_real_train_shares(pipeline_run, dataset):
    # match_class_prior (default on): each class gets its train share of the
    # rows, recorded per model in diagnostics/class_sampling.csv.
    n_samples = pipeline_run.cfg.generation.n_samples
    shares = dataset.train_imputed_df["target"].astype(str).value_counts(normalize=True)
    report = pd.read_csv(pipeline_run.generation_dir / "diagnostics" / "class_sampling.csv")
    assert sorted(report["model"].unique()) == sorted(DATASETS)
    assert (report["filled"] == report["quota"]).all(), report
    for name, frame in pipeline_run.synthetic().items():
        counts = frame["target"].astype(str).value_counts()
        for label, share in shares.items():
            assert abs(counts.get(label, 0) - share * n_samples) <= 1, (name, label)


def test_missing_indicators_and_released_copies(pipeline_run, dataset):
    indicators = dataset.missing_indicator_columns
    assert indicators, "fixture columns with missing values must get indicators"
    for name, column in indicators.items():
        assert (dataset.full_df[name] == dataset.full_df[column].isna()).all(), name
    for name, frame in pipeline_run.synthetic().items():
        released = pd.read_csv(pipeline_run.released_dir / f"{name}.csv")
        assert list(released.columns) == COLUMNS, name
        for indicator, column in indicators.items():
            flagged = frame[indicator] == 1
            assert released.loc[flagged, column].isna().all(), (name, column)
            assert released.loc[~flagged, column].notna().all(), (name, column)


def test_hpo_uses_an_imputer_fitted_without_tuning_rows(pipeline_run, dataset):
    assert dataset.search_imputed_df is not None
    assert (dataset.data_dir / "imputation_initial" / "train_imputed.csv").exists()
    assert (dataset.data_dir / "imputation_final" / "train_imputed.csv").exists()
    drift = pd.read_csv(pipeline_run.dataset_dir / "reports" / "imputation_drift.csv")
    assert set(drift["column"]) <= set(FEATURES)
    assert (drift["drift"] >= 0).all()


def test_hpo_studies_ran_and_recorded_best_params(pipeline_run):
    optuna = pytest.importorskip("optuna")
    best = json.loads((pipeline_run.generation_dir / "hpo_best_params.json").read_text())
    assert set(best["synthcity"]) == set(HPO_MODELS)
    storage = f"sqlite:///{pipeline_run.generation_dir / 'optuna_studies.db'}"
    for model in HPO_MODELS:
        study = optuna.load_study(study_name=f"hpo_{model}", storage=storage)
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        assert len(complete) == pipeline_run.cfg.generation.hpo.n_trials, model
        assert all(math.isfinite(t.value) for t in complete), model
        # The winner is the best mean over the refitted top trials, and its
        # training length is kept like any other hyperparameter.
        feasible = [t for t in complete if all(v <= 0 for v in t.user_attrs["constraints"])]
        assert feasible, model
        refit = study.user_attrs["refit"]
        assert len(refit) == min(2, len(feasible)), model
        assert all(len(values) == 2 for values in refit.values()), model
        chosen = max(refit, key=lambda number: sum(refit[number]))
        # Held hyperparameters (ARF's delta and early_stop) are not trial params.
        winner = study.trials[int(chosen)]
        fitted_with = winner.params | winner.user_attrs.get("held_params", {})
        assert fitted_with == best["synthcity"][model], model


def _hpo_studies(run, models=HPO_MODELS):
    optuna = pytest.importorskip("optuna")
    storage = f"sqlite:///{run.generation_dir / 'optuna_studies.db'}"
    return optuna, {
        model: optuna.load_study(study_name=f"hpo_{model}", storage=storage) for model in models
    }


def test_hpo_trials_score_tstr_on_tuning_rows_and_record_screens(pipeline_run):
    optuna, studies = _hpo_studies(pipeline_run)
    for model, study in studies.items():
        for trial in study.trials:
            if trial.state != optuna.trial.TrialState.COMPLETE:
                continue
            attrs = trial.user_attrs
            # objective: auto stores its choice; the value is that TSTR score,
            # and the other scores are logged next to it.
            objective = study.user_attrs["objective"]
            assert objective in study.user_attrs["objective_selection"], model
            assert trial.value == pytest.approx(attrs[objective]), model
            for key in (
                "tstr_macro_auprc",
                "tstr_macro_auroc",
                "tstr_balanced_accuracy",
                "trtr_macro_f1",
                "dcr_closer_to_train",
            ):
                assert 0 <= attrs[key] <= 1, (model, key)
            assert set(attrs["tstr_boot_se"]) >= {"macro_auprc", "macro_f1"}, model
            assert 0 <= attrs["fid_detection_auc"] <= 1, model
            assert sorted(attrs["tstr_per_class_f1"]) == ["0", "1"], model
            # Every sanity screen is passed to Optuna as a constraint.
            assert len(attrs["constraints"]) == len(SCREENS), model
            assert set(attrs["screens"]) == set(SCREENS), model


def test_hpo_searches_epochs_in_range_and_reports_to_the_pruner(pipeline_run):
    optuna, studies = _hpo_studies(pipeline_run)
    low, high, step = pipeline_run.cfg.generation.hpo.epoch_ranges["ctgan"]
    ctgan = studies["ctgan"].trials
    epochs = {t.params["n_iter"] for t in ctgan}
    assert epochs <= set(range(low, high + 1, step)), epochs
    # CTGAN's early-stopping metric is reported to Optuna's median pruner.
    assert all(t.intermediate_values for t in ctgan), [t.number for t in ctgan]


def test_experiment_manifest_records_each_stage(pipeline_run):
    manifest = pipeline_run.experiment_manifest
    assert manifest["dataset_name"] == "clinic"
    assert manifest["dataset_version"] == "fixture-1"
    stages = [entry["stage"] for entry in manifest["runs"]]
    assert stages[:2] == ["generation", "evaluation"]
    assert "plots" in stages
    generation = manifest["runs"][0]
    assert sorted(generation["artifacts"]["models"]) == sorted(DATASETS)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

#: Metrics that must be present for every model, with their valid range.
BOUNDED_METRICS = {
    ("synthcity", "fidelity", "stats.ks_test.marginal"): (0, 1),
    ("synthcity", "fidelity", "stats.prdc.precision"): (0, 1),
    ("synthcity", "fidelity", "stats.prdc.recall"): (0, 1),
    ("synthcity", "fidelity", "stats.prdc.coverage"): (0, 1),
    ("synthcity", "privacy", "stats.alpha_precision.authenticity_OC"): (0, 1),
    ("synthcity", "utility", "performance.xgb.gt"): (0, 1),
    ("synthcity", "utility", "performance.xgb.syn_id"): (0, 1),
    ("synthcity", "utility", "performance.xgb.syn_ood"): (0, 1),
    ("synthcity", "fidelity", "detection.detection_xgb.mean"): (0, 1),
    ("synthcity", "privacy", "privacy.identifiability_score.score"): (0, 1),
    ("syntheval", "fidelity", "avg_h_dist"): (0, 1),
    ("syntheval", "fidelity", "ks_tvd_stat"): (0, 1),
    ("syntheval", "privacy", "hit_rate"): (0, 1),
    ("syntheval", "fidelity", "nnaa"): (0, 1),
    ("custom", "fairness", "log_disparity_share_significant"): (0, 1),
    ("custom", "fairness", "demographic_parity_gap_error"): (0, 1),
    ("custom", "fairness", "equalized_odds_gap_error"): (0, 1),
    ("custom", "fairness", "equal_opportunity_gap_error"): (0, 1),
    ("custom", "fairness", "fairness_signal"): (0, 1),
    ("custom", "utility", "tstr_macro_f1"): (0, 1),
    ("custom", "utility", "tstr_balanced_accuracy"): (0, 1),
    ("custom", "utility", "tstr_macro_auprc"): (0, 1),
    ("custom", "privacy", "anonymeter_singling_out_risk"): (0, 1),
    ("custom", "privacy", "anonymeter_linkability_risk"): (0, 1),
    ("custom", "privacy", "anonymeter_inference_risk"): (0, 1),
    ("custom", "privacy", "anonymeter_inference_full_record_risk"): (0, 1),
    ("custom", "privacy", "dcr_closer_to_train_share"): (0, 1),
    ("custom", "privacy", "distance_mia_auc"): (0, 1),
    ("custom", "privacy", "domias_mia_auc"): (0, 1),
    ("custom", "privacy", "dcr_holdout_ratio"): (0, math.inf),
    ("custom", "privacy", "nndr_holdout_ratio"): (0, math.inf),
}


def test_combined_table_has_one_complete_row_per_model(pipeline_run):
    combined = pipeline_run.combined()
    assert sorted(combined.index) == sorted(DATASETS + [f"{b}__rep1" for b in BASELINES])
    assert set(combined.columns.get_level_values("framework")) >= {
        "synthcity",
        "syntheval",
        "custom",
        "__all__",
    }
    metrics = list(combined.columns)
    all_missing = [c for c in metrics if combined[c].isna().all()]
    assert not all_missing, all_missing


@pytest.mark.parametrize("column", sorted(BOUNDED_METRICS), ids=lambda c: c[2])
def test_bounded_metrics_are_present_finite_and_in_range(pipeline_run, column):
    combined = pipeline_run.combined()
    assert column in combined.columns
    low, high = BOUNDED_METRICS[column]
    values = combined[column].astype(float)
    assert np.isfinite(values).all()
    assert ((values >= low) & (values <= high)).all(), values.to_dict()


def test_tstr_has_signal_on_the_fixture(pipeline_run, dataset):
    # The fixture's target follows a known logistic model, so a model trained on
    # real train must clearly beat chance on test. Guards against target/feature
    # misalignment. (SynthCity's performance.xgb.gt cross-validates inside the
    # small test split, so it is too noisy to threshold here.)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    def features(frame):
        nominal = ["SEX", "SITE", "SMOKER", "DIAGNOSIS"]
        encoded = frame[FEATURES].astype({c: str for c in nominal})
        return pd.get_dummies(encoded, columns=nominal).astype(float)

    train, test = dataset.train_imputed_df, dataset.test_imputed_df
    x_train = features(train)
    x_test = features(test).reindex(columns=x_train.columns, fill_value=0.0)
    model = LogisticRegression(max_iter=2000).fit(x_train, train["target"])
    auc = roc_auc_score(test["target"], model.predict_proba(x_test)[:, 1])
    assert auc > 0.65, auc
    real_auc = pipeline_run.combined()[("synthcity", "utility", "performance.xgb.gt")]
    assert real_auc.astype(float).between(0, 1).all()


def test_ranks_are_normalised_and_overall_is_their_geometric_mean(pipeline_run):
    combined = pipeline_run.combined()
    weights = pipeline_run.cfg.evaluation.rank_weights
    # The earlier composite, kept as "legacy": min-max scores in [0, 1].
    dims = ["fidelity", "utility", "privacy", "fairness"]
    for dim in dims:
        rank = combined[("legacy", dim, "rank")].astype(float)
        assert ((rank >= 0) & (rank <= 1)).all(), dim
    # The ranking: anchored type scores, overall = their weighted geometric
    # mean with each clipped to [0.01, 1].
    present = [d for d in dims if ("__all__", d, "rank") in combined.columns]
    assert {"fidelity", "utility", "privacy"} <= set(present), present
    logs = sum(
        weights[d] * np.log(combined[("__all__", d, "rank")].astype(float).clip(0.01, 1.0))
        for d in present
    )
    expected = np.exp(logs / sum(weights[d] for d in present))
    overall = combined[("__all__", "overall", "rank")].astype(float)
    np.testing.assert_allclose(overall, expected, rtol=1e-6)


def test_primary_scores_are_anchored_to_the_baselines(pipeline_run):
    combined = pipeline_run.combined()
    for dim, copy_score in (("fidelity", 1.0), ("utility", 1.0), ("privacy", 0.0)):
        score = combined[("__all__", dim, "rank")].astype(float)
        copies = score[[m for m in score.index if m.startswith("baseline_train_copy")]]
        marginals = score[[m for m in score.index if m.startswith("baseline_marginals")]]
        # Anchors are the means over replicates, so the replicate means sit on them.
        assert copies.mean() == pytest.approx(copy_score, abs=1e-9), dim
        assert marginals.mean() == pytest.approx(1.0 - copy_score, abs=1e-9), dim
    table = pd.read_csv(pipeline_run.evaluation_dir / "primary_metrics.csv")
    assert {"tstr_macro_auprc", "distance_mia_auc"} <= set(table["metric"])
    summary = pd.read_csv(pipeline_run.evaluation_dir / "ranking_summary.csv", index_col=0)
    assert {"diff_vs_best", "diff_ci_low", "pareto_front", "legacy_overall_mean"} <= set(
        summary.columns
    )
    candidates = summary[~summary.index.str.startswith("baseline_")]
    assert candidates["pareto_front"].astype(bool).any()
    assert (summary["overall_ci_low"] <= summary["overall_ci_high"]).all()


def test_report_rewritten_by_the_plot_stage_keeps_the_bootstrap_ranking(pipeline_run):
    # The run ends with synthdata-plot, which rewrites report.md from the saved
    # tables. It used to replace the bootstrap intervals and ties with
    # Student-t and Welch ones recomputed from the combined table.
    report = (pipeline_run.report_path).read_text()
    ranking = report.split("## 2. Ranking")[1].split("\n## ")[0]
    assert "bootstrap draws" in ranking
    assert "Welch" not in ranking
    assert "behind best" in ranking
    summary = pd.read_csv(pipeline_run.evaluation_dir / "ranking_summary.csv", index_col=0)
    best = summary[~summary.index.str.startswith("baseline_")].iloc[0]
    assert f"{best['overall_mean']:.3f} [{best['overall_ci_low']:.3f}" in ranking


def test_every_kept_primary_metric_names_its_noise_model(pipeline_run):
    table = pd.read_csv(pipeline_run.evaluation_dir / "primary_metrics.csv")
    kept = table[table["dropped"].isna()]
    noise = kept.drop_duplicates("metric").set_index("metric")["noise_model"]
    assert noise.notna().all()
    for metric in ("tstr_macro_auprc", "distance_mia_auc"):
        if metric in noise.index:
            assert noise[metric] == "holdout resample"
    for metric in noise.index[noise.index.str.startswith("anonymeter_")]:
        assert noise[metric] == "attack sampling"
    attacks = pd.read_csv(pipeline_run.evaluation_dir / "privacy_attacks.csv")
    counts = attacks[["n_attacks", "n_success", "n_control_attacks", "n_control_success"]]
    assert counts.notna().all().all()
    assert (counts["n_success"] <= counts["n_attacks"]).all()


def test_model_ranking_agreement_is_reported_for_every_dataset(pipeline_run):
    folder = pipeline_run.evaluation_dir
    table = pd.read_csv(folder / "ranking_agreement.csv")
    models = pd.read_csv(folder / "ranking_agreement_models.csv")
    ceiling = pd.read_csv(folder / "ranking_agreement_ceiling.csv")
    scored = set(pipeline_run.combined().index)
    resamples = {f"real_{kind}_{i}" for kind in ("resample", "resplit") for i in range(3)}
    # Every evaluated dataset both ways, and the fixture's three ceiling runs of each kind.
    assert set(table["dataset"]) == scored | resamples
    assert set(table["comparison"]) == {"tstr", "synthetic_only"}
    both = table[table["dataset"].isin(scored)].groupby("dataset")["comparison"].nunique()
    assert (both == 2).all()
    assert set(models["dataset"]) == scored | resamples | {"real_train"}
    assert models["panel_model"].nunique() == 16
    assert models["error"].isna().all()
    assert (table["n_models"] == 16).all()
    assert table["size_matched"].all()
    assert table[["kendall_tau", "spearman_rho"]].abs().le(1).all().all()
    assert table["ranking_agreement"].between(0, 1).all()
    assert (table["selection_regret"] >= 0).all()
    tau = table.dropna(subset=["kendall_tau_low"])
    assert not tau.empty
    assert (tau["kendall_tau_low"] <= tau["kendall_tau_high"]).all()
    assert (ceiling["n_resamples"] == 3).all()
    # Reported, never ranked: no column of the combined table comes from it.
    columns = [str(c[-1]) for c in pipeline_run.combined().columns]
    assert not any("ranking_agreement" in c or "kendall" in c for c in columns)
    checks = pd.read_csv(folder / "checks.csv")
    names = set(checks["check"])
    assert "ranking_agreement_copy_at_ceiling" in names
    assert "ranking_agreement_marginals_below_ceiling" in names
    report = pipeline_run.report_path.read_text()
    assert "Does the ranking of predictive models carry over?" in report
    assert "ranking_agreement.csv" in report


def test_feature_importance_agreement_is_reported_for_every_dataset(pipeline_run):
    folder = pipeline_run.evaluation_dir
    table = pd.read_csv(folder / "feature_importance_agreement.csv")
    ceiling = pd.read_csv(folder / "feature_importance_ceiling.csv")
    importance = pd.read_csv(folder / "feature_importance.csv")
    scored = set(pipeline_run.combined().index)
    # Every evaluated dataset, and the fixture's two splits of the real rows.
    splits = {f"real_half_split_{k}" for k in range(2)}
    halves = {f"real_half_{k}_{side}" for k in range(2) for side in "ab"}
    assert set(table["dataset"]) == scored | splits
    assert set(importance["dataset"]) == scored | halves
    # The consensus, the single-model mean and the 16 panel models.
    assert table.groupby("dataset")["scope"].nunique().eq(18).all()
    assert table["rank_biased_overlap"].between(0, 1).all()
    assert table["top10_overlap"].dropna().between(0, 1).all()
    datasets = table[table["dataset"].isin(scored)]
    assert (datasets["n_comparisons"] == 4).all()
    assert (ceiling["n_splits"] == 2).all()
    assert set(ceiling["scope"]) == {"consensus", "single_model_mean"}
    assert importance["importance"].notna().all()
    assert importance.groupby(["dataset", "model"])["feature"].nunique().nunique() == 1
    # Reported, never ranked: no column of the combined table comes from it.
    columns = [str(c[-1]) for c in pipeline_run.combined().columns]
    assert not any("importance" in c or "overlap" in c for c in columns)
    names = set(pd.read_csv(folder / "checks.csv")["check"])
    assert "feature_importance_copy_at_ceiling" in names
    assert "feature_importance_marginals_below_ceiling" in names
    report = pipeline_run.report_path.read_text()
    assert "Do the same features matter?" in report
    assert "feature_importance_agreement.csv" in report
    # The report gives agreement values only: it names no feature in this section.
    section = report.split("Do the same features matter?")[1].split("\n### ")[0]
    features = set(importance["feature"])
    assert not any(f"`{name}`" in section or f"| {name} |" in section for name in features)


def test_copying_training_rows_does_not_pay_off_overall(pipeline_run):
    # The copy has the best utility and the worst privacy; a sum of the two
    # ranked it above every generator but one. Its privacy must now keep it
    # below the best generator. (The fixture's generators are tiny, so a
    # stricter "below every generator" would test the fixture, not the score.)
    overall = pipeline_run.combined()[("__all__", "overall", "rank")].astype(float)
    generators = overall[[m for m in overall.index if not m.startswith("baseline_")]]
    assert overall["baseline_train_copy__rep1"] < generators.max(), overall.to_dict()


def test_combined_table_has_no_privacy_gate(pipeline_run):
    assert "privacy_gate" not in pipeline_run.combined().columns.get_level_values("type")


def test_syntheval_fairness_metrics_are_reported(pipeline_run):
    columns = set(pipeline_run.combined().columns.get_level_values("metric"))
    assert {"statistical_parity", "equalized_odds", "equal_opportunity"} <= columns


def test_syntheval_privacy_results_are_classified_as_privacy(pipeline_run):
    combined = pipeline_run.combined()
    types = {
        metric: kind for framework, kind, metric in combined.columns if framework == "syntheval"
    }
    for metric in ("mia_recall", "mia_precision", "att_discl_risk", "median_DCR", "avg_nndr"):
        assert types.get(metric) == "privacy", (metric, types.get(metric))


def test_feature_importance_rank_distance_is_reported(pipeline_run):
    metrics = set(pipeline_run.combined().columns.get_level_values("metric"))
    assert any(m.startswith("performance.feat_rank_distance") for m in metrics)


def test_holdout_tstr_is_ranked_and_reported_per_class(pipeline_run):
    combined = pipeline_run.combined()
    tstr = combined[("custom", "utility", "tstr_macro_f1")]
    assert tstr.notna().all() and tstr.between(0, 1).all()
    assert ("custom", "utility", "rank") in combined.columns
    table = pd.read_csv(pipeline_run.evaluation_dir / "tstr_holdout.csv", index_col=0)
    assert "trtr (real train)" not in table.index
    assert {"f1_0", "f1_1", "tsts_macro_f1", "tstr_kappa"} <= set(table.columns)
    kappa = table["tstr_kappa"].astype(float)
    assert np.isfinite(kappa).all() and kappa.between(-1, 1).all(), kappa.to_dict()
    # TSTS is reported next to TSTR but not ranked.
    assert ("custom", "utility", "tsts_macro_f1") in combined.columns
    directions = pd.read_csv(pipeline_run.evaluation_dir / "metric_directions.csv", index_col=2)
    assert directions.loc["tsts_macro_f1", "direction"] == "unranked"
    # S12: macro AUPRC and kappa are ranked, the threshold scores reported only.
    assert directions.loc["tstr_macro_auprc", "direction"] == "higher"
    assert directions.loc["tstr_kappa", "direction"] == "higher"
    assert directions.loc["tstr_macro_f1", "direction"] == "unranked"
    assert "tsts_macro_f1" in (pipeline_run.report_path).read_text()


def test_holdout_fairness_gaps_are_reported_for_every_dataset(pipeline_run):
    # One row per dataset in fairness_gaps.csv, groups from data.protected_columns
    # (AGE binned by data.protected_bins); the gap errors reach the combined table.
    combined = pipeline_run.combined()
    table = pd.read_csv(pipeline_run.evaluation_dir / "fairness_gaps.csv", index_col=0)
    assert sorted(table.index) == sorted(combined.index)
    by_group = pd.read_csv(pipeline_run.evaluation_dir / "fairness_gaps_by_group.csv")
    assert not by_group.empty
    for metric in FAIRNESS_GAP_METRICS:
        np.testing.assert_allclose(
            table.loc[combined.index, metric].astype(float),
            combined[("custom", "fairness", metric)].astype(float),
        )


def test_ranking_summary_has_one_row_per_model(pipeline_run):
    summary = pd.read_csv(pipeline_run.evaluation_dir / "ranking_summary.csv", index_col=0)
    assert sorted(summary.index) == sorted(MODELS + BASELINES)
    assert (summary["n_replicates"] == 1).all()
    assert summary.loc[summary["baseline"], "eligible"].eq(False).all()
    report = (pipeline_run.report_path).read_text()
    assert "Single seed" in report


def test_report_covers_every_model(pipeline_run):
    report = (pipeline_run.report_path).read_text()
    for model in MODELS:
        assert model in report


def test_model_cards_cover_every_candidate_and_are_linked(pipeline_run):
    from synthdata.evaluation.model_cards import SECTIONS

    folder = pipeline_run.evaluation_dir / "model_cards"
    assert sorted(p.stem for p in folder.glob("*.md")) == MODELS
    card = (folder / "ctgan_hpo.md").read_text()
    assert [line[3:] for line in card.splitlines() if line.startswith("## ")] == list(SECTIONS)
    # Filled from the run: the tuned settings, the baselines next to the model.
    assert '"n_iter"' in card and "`baseline_train_copy`" in card and "n/a | n/a" not in card
    report = (pipeline_run.report_path).read_text()
    assert "(evaluation/model_cards/ctgan_hpo.md)" in report


def test_dependency_rules_are_scored_per_model_and_on_the_holdout(pipeline_run):
    table = pd.read_csv(pipeline_run.evaluation_dir / "dependency_violations.csv")
    assert table["kind"].tolist() == ["fd", "cfd", "any_rule"]
    assert {"holdout", *DATASETS} <= set(table.columns)
    assert all(any(c.startswith(b) for c in table.columns) for b in BASELINES)
    shares = table.drop(columns=["kind", "lhs", "rhs"])
    assert shares.notna().all().all() and ((shares >= 0) & (shares <= 1)).all().all()
    # The FD applies to every row, so the share breaking any rule is at least its error.
    assert (shares.iloc[2] >= shares.iloc[0] - 1e-12).all()
    checks = pd.read_csv(pipeline_run.evaluation_dir / "checks.csv")
    rows = checks[checks["check"] == "dependency_rules"]
    assert sorted(rows["model"]) == DATASETS


def test_privacy_attacks_table_has_every_attack_with_an_interval(pipeline_run):
    table = pd.read_csv(pipeline_run.evaluation_dir / "privacy_attacks.csv")
    assert set(table["model"]) == set(DATASETS + [f"{b}__rep1" for b in BASELINES])
    sensitive = pipeline_run.cfg.data.sensitive_columns
    for model, rows in table.groupby("model"):
        # inference_full_record was added on purpose in 0.58.0 (docs/verification.md).
        assert set(rows["attack"]) == {
            "singling_out",
            "linkability",
            "inference",
            "inference_full_record",
        }, model
        assert set(rows.loc[rows["attack"] == "inference", "secret"]) == set(sensitive), model
        assert (rows["ci_low"] <= rows["risk"]).all() and (rows["risk"] <= rows["ci_high"]).all()


def test_output_checks_ran_and_the_baselines_sit_where_they_must(pipeline_run):
    table = pd.read_csv(pipeline_run.evaluation_dir / "checks.csv")
    assert set(table.loc[table["model"].isin(DATASETS), "model"]) == set(DATASETS)
    baseline_rows = table[table["model"].isin(BASELINES)]
    assert set(baseline_rows["check"]) == {
        "train_copy_has_the_lowest_privacy",
        "train_copy_beats_marginals_on_fidelity",
        "train_copy_beats_marginals_on_utility",
        "train_copy_beats_marginals_on_tstr",
    }
    assert (baseline_rows["status"] == "pass").all(), baseline_rows
    assert "**Output checks**" in (pipeline_run.report_path).read_text()


def test_report_has_its_eight_sections_and_working_links(pipeline_run):
    report_path = pipeline_run.report_path
    report = report_path.read_text()
    headings = [line for line in report.splitlines() if line.startswith("## ")]
    assert headings == [
        "## 1. At a glance",
        "## 2. Ranking",
        "## 3. Fidelity",
        "## 4. Utility",
        "## 5. Privacy evidence",
        "## 6. Fairness",
        "## 7. Data and preparation",
        "## 8. File index",
    ]
    # Every embedded plot and linked file resolves (no privacy gate left).
    targets = re.findall(r"\]\(([^)#\s]+)\)", report)
    assert targets
    broken = [t for t in targets if "://" not in t and not (report_path.parent / t).exists()]
    assert not broken, broken
    assert "privacy gate" not in report.lower()


# ---------------------------------------------------------------------------
# Plots and housekeeping
# ---------------------------------------------------------------------------


def test_plots_were_written_for_each_section(pipeline_run):
    dataset_plots = pipeline_run.dataset_dir / "plots"
    expected = [
        dataset_plots / "data" / "column_distributions.png",
        dataset_plots / "data" / "missingness.png",
        dataset_plots / "imputation" / "observed_vs_imputed.png",
        pipeline_run.plots_dir / "evaluation" / "utility_vs_privacy.png",
        pipeline_run.plots_dir / "evaluation" / "fidelity_vs_utility.png",
        pipeline_run.plots_dir / "evaluation" / "fidelity_vs_privacy.png",
        pipeline_run.plots_dir / "evaluation" / "metrics_fidelity.png",
        *(pipeline_run.plots_dir / "generation" / f"{model}.png" for model in DATASETS),
        *(pipeline_run.plots_dir / "hpo" / f"hpo_{m}_history.html" for m in ("ctgan",)),
    ]
    missing = [str(p) for p in expected if not p.is_file() or p.stat().st_size == 0]
    assert not missing, missing


def test_nothing_is_written_outside_the_configured_roots(pipeline_run):
    assert list(pipeline_run.cwd.iterdir()) == []


def test_indicator_only_columns_are_filled_in_recorded_rows_only(indicator_only_run, source):
    dataset = load_dataset(indicator_only_run.cfg)
    sparse = dataset.indicator_only_values.columns.tolist()
    assert sorted(sparse) == ["BMI", "LAB_A"]
    synthetic = indicator_only_run.synthetic()["arf__rep1"]
    assert not set(sparse) & set(synthetic.columns), "values are never generated directly"
    released_dir = indicator_only_run.released_dir
    released = pd.read_csv(released_dir / "arf__rep1.csv")
    for column in sparse:
        recorded = synthetic[f"{column}__missing"] == 0
        assert released.loc[recorded, column].notna().all(), column
        assert released.loc[~recorded, column].isna().all(), column
        observed = source[column].dropna()
        assert released[column].min() >= observed.min(), column
    report = pd.read_csv(released_dir / "arf__rep1_recorded_values.csv")
    assert sorted(report["column"]) == sorted(sparse)


def test_holdout_rows_do_not_influence_the_cart_fill(indicator_only_run, cart_canary_run):
    for name in ("arf__rep1.csv", "arf__rep1_recorded_values.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(indicator_only_run.released_dir / name),
            pd.read_csv(cart_canary_run.released_dir / name),
        )


def test_arf_and_its_search_run_with_delta_held_at_arfpys_default(indicator_only_run):
    assert sorted(indicator_only_run.synthetic()) == ["arf__rep1", "arf_hpo__rep1"]
    # synthcity searches delta over 0-50 but arfpy only accepts 0-0.5, so it is
    # held at 0 instead of searched; every trial must then complete.
    optuna, studies = _hpo_studies(indicator_only_run, ["arf"])
    trials = studies["arf"].trials
    assert len(trials) == indicator_only_run.cfg.generation.hpo.n_trials
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
    assert all("delta" not in t.params for t in trials)


# ---------------------------------------------------------------------------
# Sensitivity tiers and the export
# ---------------------------------------------------------------------------


def _experiment(pipeline_run):
    from synthdata.experiment import load_experiment

    return load_experiment(pipeline_run.cfg)


def test_every_output_file_has_a_sensitivity_tier(pipeline_run):
    """A new output file needs a rule in synthdata/sensitivity.py, or this fails."""
    from synthdata import sensitivity

    written = pd.read_csv(pipeline_run.experiment_root / sensitivity.INDEX_FILENAME)
    assert list(written.columns) == sensitivity.INDEX_COLUMNS
    assert sensitivity.UNCLASSIFIED not in set(written["tier"])
    assert set(written["tier"]) == set(sensitivity.TIERS)

    # Listed afresh, so files other tests added to this run are covered too.
    folders = sensitivity.area_folders(
        pipeline_run.cfg, _experiment(pipeline_run), pipeline_run.data_dir
    )
    index = sensitivity.build_index(folders)
    unclassified = index[index["tier"] == sensitivity.UNCLASSIFIED]
    assert unclassified.empty, unclassified[["area", "file"]].to_string()
    listed = {
        (Path(folder) / file).resolve()
        for folder, file in zip(index["folder"], index["file"], strict=True)
    }
    on_disk = {
        path.resolve()
        for top in ("data", "output")
        for path in (pipeline_run.root / top).rglob("*")
        if path.is_file()
    }
    assert on_disk - listed == set(), sorted(map(str, on_disk - listed))[:10]

    tier = index.set_index(["area", "file"])["tier"]
    assert tier["data", "train.csv"] == sensitivity.REAL_ROWS
    assert tier["released", f"{DATASETS[0]}.csv"] == sensitivity.SYNTHETIC_ROWS
    assert tier["generation", f"{DATASETS[0]}.csv"] == sensitivity.SYNTHETIC_ROWS
    assert tier["imputation", "missing_blocks.csv"] == sensitivity.REAL_DETAIL
    assert tier["imputation", "missing_blocks_summary.csv"] == sensitivity.AGGREGATE
    assert tier["evaluation", "feature_importance.csv"] == sensitivity.REAL_DETAIL
    assert tier["evaluation", "feature_importance_agreement.csv"] == sensitivity.AGGREGATE
    assert tier["experiment", "report.md"] == sensitivity.AGGREGATE
    assert tier["experiment", "manifest.json"] == sensitivity.AGGREGATE
    assert tier["config", "config_snapshot.json"] == sensitivity.AGGREGATE
    assert set(index.loc[index["area"] == "cache", "tier"]) <= {
        sensitivity.AGGREGATE,
        sensitivity.NO_DATA,
    }


def test_report_file_index_shows_tiers(pipeline_run):
    report = pipeline_run.report_path.read_text()
    index = report.split("## 8. File index")[1]
    assert "| File | Tier | What it holds |" in index
    assert re.search(r"\| \[train.csv\]\([^)]+\) \| `real-rows` \|", index)
    assert (
        "| [combined_evaluation.csv](evaluation/combined_evaluation.csv) | `aggregate` |" in index
    )
    rows = [line for line in index.splitlines() if line.startswith("| [")]
    assert rows and all(re.search(r"\| `[a-z-]+` \|", line) for line in rows), rows


def test_export_takes_the_shareable_files_and_a_report_without_plots(pipeline_run, tmp_path):
    from synthdata import sensitivity

    dest = tmp_path / "export"
    copied = sensitivity.export(
        pipeline_run.cfg, _experiment(pipeline_run), dest, data_dir=pipeline_run.data_dir
    )
    assert set(copied["tier"]) == {sensitivity.AGGREGATE, sensitivity.NO_DATA}
    exported = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    assert {
        "experiment/report.md",
        "evaluation/combined_evaluation.csv",
        "imputation/data_readiness.csv",
        "imputation/missing_blocks_summary.csv",
        "plots/evaluation/metrics_utility.png",
        "plots/evaluation/metrics_fidelity.png",
        "sensitivity_index.csv",
    } <= exported
    # No rows, no per-level table, no figure of a real column, no cache.
    assert not [name for name in exported if name.startswith("data/") and name.endswith(".csv")]
    assert not [name for name in exported if re.fullmatch(r"generation/[^/]+\.csv", name)]
    assert not [
        name
        for name in exported
        if name.startswith(("released/", "generation/released/", "plots/generation/"))
        and name.endswith((".png", ".csv"))
        and "column_differences" not in name
    ]
    assert not {"imputation/missing_blocks.csv", "data/split_report.csv"} & exported
    assert not [name for name in exported if "synthcity_workspace" in name]
    assert not [name for name in exported if name.startswith(("cache/", "superseded/"))]

    report = (dest / "experiment" / "report.md").read_text()
    targets = re.findall(r"\]\(([^)#\s]+)\)", report)
    broken = [t for t in targets if "://" not in t and not (dest / "experiment" / t).exists()]
    assert targets and not broken, broken
    assert "_Figure not exported: column distributions_" in report
    assert "split_report.csv (not exported)" in report
    assert "![metrics utility](../plots/evaluation/metrics_utility.png)" in report
    for card in (dest / "evaluation" / "model_cards").glob("*.md"):
        for target in re.findall(r"\]\(([^)#\s]+)\)", card.read_text()):
            assert "://" in target or (card.parent / target).exists(), (card.name, target)


def test_shared_subgroup_table_lists_no_small_group(pipeline_run):
    minimum = pipeline_run.cfg.disclosure.min_cell_count
    counts = ["n_train_patients", "n_test_patients"]
    shared = pd.read_csv(pipeline_run.evaluation_dir / "privacy_subgroups.csv")
    exact = pd.read_csv(pipeline_run.evaluation_dir / "privacy_subgroups_detail.csv")
    assert (shared[counts] >= minimum).all().all()
    kept = exact[(exact[counts] >= minimum).all(axis=1)]
    assert len(shared) == len(kept)
