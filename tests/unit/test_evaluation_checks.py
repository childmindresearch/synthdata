"""Output sanity checks (synthdata.evaluation.checks)."""

import types

import numpy as np
import pandas as pd
import pytest

from synthdata.evaluation.checks import run_output_checks, without_error_text


@pytest.fixture
def dataset():
    rng = np.random.default_rng(0)
    n = 200

    def frame():
        return pd.DataFrame(
            {
                "age": rng.uniform(20, 80, n).round(1),
                "sex": rng.integers(0, 2, n),
                "target": np.repeat([0, 1], n // 2),
            }
        )

    return types.SimpleNamespace(
        train_imputed_df=frame(),
        test_imputed_df=frame(),
        target_column="target",
        target_is_categorical=True,
        all_categorical_columns=["sex", "target"],
    )


def _status(table, check, model):
    row = table[(table["check"] == check) & (table["model"] == model)]
    assert len(row) == 1, (check, model)
    return row["status"].iloc[0]


def _combined(scores: dict) -> pd.DataFrame:
    """Combined-table stand-in: model -> (utility, privacy, tstr_macro_auprc)."""
    frame = pd.DataFrame(
        {
            ("__all__", "utility", "rank"): {m: v[0] for m, v in scores.items()},
            ("__all__", "privacy", "rank"): {m: v[1] for m, v in scores.items()},
            ("custom", "utility", "tstr_macro_auprc"): {m: v[2] for m, v in scores.items()},
        }
    )
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def test_clean_synthetic_data_passes(dataset):
    rng = np.random.default_rng(1)
    synthetic = dataset.test_imputed_df.copy()
    synthetic["age"] = (synthetic["age"] + rng.normal(0, 0.01, len(synthetic))).clip(21, 79)
    table = run_output_checks(dataset, {"good": synthetic}, pd.DataFrame(), True)
    assert (table["status"] == "pass").all(), table


def test_copied_invented_and_out_of_range_rows_warn(dataset):
    bad = dataset.train_imputed_df.copy()  # every row is a training row
    bad.loc[:9, "sex"] = 7  # 5% of categorical cells hold an unseen code
    bad.loc[:9, "age"] = 500.0
    bad["target"] = 0  # one class only
    table = run_output_checks(dataset, {"bad": bad}, pd.DataFrame(), True)
    for check in (
        "exact_copies_of_train_rows",
        "unseen_categories",
        "out_of_train_range",
        "class_shares_match_train",
    ):
        assert _status(table, check, "bad") == "warn", check


def test_hpo_screens_are_reported_on_final_datasets(dataset):
    from synthdata.config import HPOConstraintsConfig

    dataset.protected_columns = ["sex"]
    good = dataset.test_imputed_df.copy()
    bad = dataset.train_imputed_df.copy()  # copies: nearer to train than to holdout
    bad["sex"] = 0  # one protected group only
    screens = HPOConstraintsConfig(enforce=False)
    table = run_output_checks(dataset, {"good": good, "bad": bad}, pd.DataFrame(), True, screens)
    for check in ("screen_protected_coverage", "screen_protected_share_gap"):
        assert _status(table, check, "good") == "pass", check
        assert _status(table, check, "bad") == "warn", check
    assert _status(table, "screen_dcr_closer_to_train", "bad") == "warn"
    assert _status(table, "screen_category_coverage", "good") == "pass"
    assert "screen_copies" not in set(table["check"])  # exact_copies_of_train_rows covers it


def test_missing_column_is_reported_and_stops_the_other_data_checks(dataset):
    synthetic = dataset.test_imputed_df.drop(columns="age")
    table = run_output_checks(dataset, {"m": synthetic}, pd.DataFrame(), True)
    assert table["check"].tolist() == ["columns_match"]
    assert _status(table, "columns_match", "m") == "warn"


def test_baselines_are_skipped_by_the_data_checks(dataset):
    table = run_output_checks(
        dataset, {"baseline_train_copy": dataset.train_imputed_df}, pd.DataFrame(), True
    )
    assert table.empty


def test_baselines_in_their_expected_places_pass():
    combined = _combined(
        {
            "baseline_train_copy": (1.0, 0.0, 0.8),
            "baseline_marginals": (0.0, 1.0, 0.5),
            "ctgan": (0.6, 0.6, 0.7),
            "ctgan__rep1": (0.5, 0.5, 0.6),
        }
    )
    dataset = types.SimpleNamespace(train_imputed_df=None, test_imputed_df=None)
    table = run_output_checks(dataset, {}, combined, True)
    assert len(table) == 3
    assert (table["status"] == "pass").all(), table


def test_baselines_out_of_place_warn():
    combined = _combined(
        {
            "baseline_train_copy": (0.2, 0.9, 0.4),
            "baseline_marginals": (0.3, 1.0, 0.5),
            "ctgan": (0.6, 0.6, 0.7),
        }
    )
    dataset = types.SimpleNamespace(train_imputed_df=None, test_imputed_df=None)
    table = run_output_checks(dataset, {}, combined, True)
    assert (table["status"] == "warn").all(), table
    assert len(table) == 3


def test_baseline_checks_read_the_composite_when_the_primary_scores_rank():
    from synthdata.evaluation.checks import _baseline_checks

    combined = pd.DataFrame(
        {
            # Anchored scores put the baselines at 0 and 1 whatever the metrics do...
            ("__all__", "utility", "rank"): {"baseline_train_copy": 1.0, "baseline_marginals": 0.0},
            ("__all__", "privacy", "rank"): {"baseline_train_copy": 0.0, "baseline_marginals": 1.0},
            # ...so the checks read the min-max composite, where the copy fails here.
            ("legacy", "utility", "rank"): {"baseline_train_copy": 0.2, "baseline_marginals": 0.8},
            ("legacy", "privacy", "rank"): {"baseline_train_copy": 0.9, "baseline_marginals": 0.1},
        }
    )
    combined.columns = pd.MultiIndex.from_tuples(combined.columns)
    table = pd.DataFrame(_baseline_checks(combined))
    assert len(table) == 2
    assert (table["status"] == "warn").all(), table


def _with_metrics(scores: dict, privacy_metric: dict) -> pd.DataFrame:
    """As ``_combined`` plus one raw privacy metric column."""
    frame = _combined(scores)
    frame[("custom", "privacy", "distance_mia_auc")] = pd.Series(privacy_metric)
    return frame


def test_a_configured_baseline_that_is_absent_is_reported_not_skipped():
    from synthdata.evaluation.checks import _baseline_checks

    combined = _combined({"ctgan": (0.6, 0.6, 0.7), "tvae": (0.5, 0.5, 0.6)})
    # Callers that do not pass the configured baselines get no row, as before.
    assert _baseline_checks(combined) == []
    rows = pd.DataFrame(_baseline_checks(combined, ["train_copy", "marginals"]))
    assert sorted(rows["check"]) == [
        "train_copy_beats_marginals_on_tstr",
        "train_copy_beats_marginals_on_utility",
        "train_copy_has_the_lowest_privacy",
    ]
    assert (rows["status"] == "warn").all()
    assert rows["detail"].str.startswith("check could not run").all()
    # A run configured without baselines has nothing to check.
    assert _baseline_checks(combined, []) == []


def test_a_copy_that_no_privacy_metric_scored_does_not_pass_the_privacy_check():
    from synthdata.evaluation.checks import _baseline_checks

    scores = {
        # Its missing metrics score worst, so the composite puts it at 0.
        "baseline_train_copy": (1.0, 0.0, 0.8),
        "baseline_marginals": (0.0, 1.0, 0.5),
        "ctgan": (0.6, 0.6, 0.7),
    }
    scored = {"baseline_train_copy": 0.9, "baseline_marginals": 0.5, "ctgan": 0.6}
    ran = pd.DataFrame(_baseline_checks(_with_metrics(scores, scored), ["train_copy", "marginals"]))
    assert (ran["status"] == "pass").all()
    failed = {**scored, "baseline_train_copy": np.nan}
    rows = pd.DataFrame(
        _baseline_checks(_with_metrics(scores, failed), ["train_copy", "marginals"])
    )
    privacy = rows[rows["check"] == "train_copy_has_the_lowest_privacy"].iloc[0]
    assert privacy["status"] == "warn"
    assert "baseline_train_copy has no privacy metric" in privacy["detail"]


def test_a_type_no_evaluator_scored_has_no_baseline_check():
    # Privacy evaluators not selected: there is nothing to check, so no warning.
    from synthdata.evaluation.checks import _baseline_checks

    combined = _combined(
        {
            "baseline_train_copy": (1.0, 0.0, 0.8),
            "baseline_marginals": (0.0, 1.0, 0.5),
            "ctgan": (0.6, 0.6, 0.7),
        }
    ).drop(columns=[("__all__", "privacy", "rank")])
    rows = pd.DataFrame(_baseline_checks(combined, ["train_copy", "marginals"]))
    assert "train_copy_has_the_lowest_privacy" not in set(rows["check"])
    assert (rows["status"] == "pass").all()


def test_an_errors_text_goes_to_the_log_not_to_the_shareable_table(dataset, mocker, caplog):
    """checks.csv is shareable, and an error's text can quote a value of a patient."""
    from synthdata.config import HPOConstraintsConfig

    secret = "could not convert string to float: 'patient 17'"
    mocker.patch("synthdata.generation.hpo.build_screen_fn", side_effect=ValueError(secret))
    mocker.patch("synthdata.evaluation.checks._dataset_checks", side_effect=ValueError(secret))

    with caplog.at_level("WARNING"):
        table = run_output_checks(
            dataset, {"m": dataset.test_imputed_df}, pd.DataFrame(), True, HPOConstraintsConfig()
        )

    assert _status(table, "screens_ran", "") == "warn"
    assert _status(table, "data_checks_ran", "m") == "warn"
    assert table["detail"].str.startswith("ValueError").all()
    assert table["detail"].str.contains("log").all()
    assert "patient 17" not in table.to_csv()
    assert caplog.text.count("patient 17") >= 2
    # A table written before 0.55.2 is not quoted; a new one is, unchanged.
    assert without_error_text(table).equals(table)
    old = without_error_text(table.assign(detail=secret))
    assert not old["detail"].str.contains("patient 17").any()


def test_a_protected_column_no_metric_covers_is_a_named_warning(dataset):
    table = run_output_checks(
        dataset,
        {},
        pd.DataFrame(),
        True,
        uncovered_protected={"fairness_gaps": ["bracket"], "subgroup_privacy": ["bracket"]},
    )
    for check in (
        "fairness_gaps_cover_protected_columns",
        "subgroup_privacy_covers_protected_columns",
    ):
        assert _status(table, check, "every dataset") == "warn"
    assert table["detail"].str.contains("bracket").all()
    assert run_output_checks(dataset, {}, pd.DataFrame(), True, uncovered_protected={}).empty


def test_dp_models_are_held_to_the_class_shares_they_learn_from(dataset):
    from synthdata.generation.dp_backend import LearnedPopulation

    learned = LearnedPopulation(
        models=["mst_eps1"],
        max_rows_per_patient=1,
        rows_used=150,
        rows_total=200,
        class_shares=pd.Series({0: 0.7, 1: 0.3}),
        class_share_gap=0.2,
    )
    as_learned = dataset.test_imputed_df.copy()
    as_learned["target"] = np.repeat([0, 1], [140, 60])
    as_train = dataset.test_imputed_df.copy()  # 50/50, the train split's shares
    datasets = {
        "mst_eps1": as_learned,
        "mst_eps1__rep2": as_train,
        "ctgan": as_train,
        "ctgan__rep2": as_learned,
    }

    table = run_output_checks(
        dataset, datasets, pd.DataFrame(), True, learned_population=learned
    ).set_index(["check", "model"])

    rows = table.loc["class_shares_match_train"]
    assert rows["status"].to_dict() == {
        "mst_eps1": "pass",
        "mst_eps1__rep2": "warn",  # wrong for this model, although it matches train
        "ctgan": "pass",
        "ctgan__rep2": "warn",
    }
    assert "at most 1 per patient" in rows.loc["mst_eps1", "detail"]
    assert rows.loc["ctgan", "detail"] == "largest gap between a class's train and synthetic share"


def test_dp_models_are_not_held_to_the_train_shares_when_theirs_are_unknown(dataset):
    as_train = dataset.test_imputed_df.copy()  # 50/50: would pass against the train split
    skewed = dataset.test_imputed_df.copy()
    skewed["target"] = np.repeat([0, 1], [140, 60])
    datasets = {"mst_eps1__rep1": as_train, "aim_eps10": skewed, "ctgan": as_train, "arf": skewed}

    table = run_output_checks(
        dataset, datasets, pd.DataFrame(), True, learned_population_failure="KeyError"
    )

    rows = table[table["check"] == "class_shares_match_train"].set_index("model")
    for name in ("mst_eps1__rep1", "aim_eps10"):
        assert rows.loc[name, "status"] == "warn"
        assert np.isnan(rows.loc[name, "value"])
        assert "check could not run" in rows.loc[name, "detail"]
        assert "KeyError" in rows.loc[name, "detail"]
    # Every other model is compared with the train split as always.
    assert rows.loc["ctgan", "status"] == "pass"
    assert rows.loc["arf", "value"] == pytest.approx(0.2)
    # The other data checks of the DP models still ran.
    assert _status(table, "columns_match", "aim_eps10") == "pass"
    assert _status(table, "out_of_train_range", "aim_eps10") in ("pass", "warn")
    # Without the class-share check there is nothing to say.
    unmatched = run_output_checks(
        dataset, datasets, pd.DataFrame(), False, learned_population_failure="KeyError"
    )
    assert "class_shares_match_train" not in set(unmatched["check"])
