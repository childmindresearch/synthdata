"""A reused experiment id never mixes outputs made from different data or settings.

Covers ``synthdata.generation.record`` (the generation record), its use by
the generation stage and by evaluation's loading of synthetic sets, and the
search outcomes that may be cached as "no best params".
"""

import dataclasses
import json
import logging
import types
from pathlib import Path

import optuna
import pandas as pd
import pytest

from scripts.run_evaluation import _load_synthetic_datasets
from synthdata.config import HPOConfig
from synthdata.data import file_fingerprint
from synthdata.generation import record
from synthdata.generation.hpo import (
    SCREENS,
    STUDY_FINGERPRINT_ATTR,
    SearchIncomplete,
    TrialScore,
    default_storage_url,
    fallback_is_final,
    run_study,
    score_candidate,
)
from synthdata.generation.pipeline import FAILURES_FILE, read_failures, run_generation
from synthdata.generation.record import BUDGET_KEYS, RECORD_FILE, StaleOutputsError
from synthdata.utils import SUPERSEDED_DIRNAME

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _no_tabpfn_weights(mocker):
    return mocker.patch("synthdata.generation.pipeline.tpfn.set_model_version")


@pytest.fixture
def one_model(make_config, make_dataset, mocker):
    """ctgan only, its fit replaced by a draw that depends on the seed alone."""
    cfg = make_config()
    cfg.generation.tabpfn.enabled = False
    cfg.generation.tabpfgen.enabled = False
    cfg.generation.tabularargn.enabled = False
    cfg.generation.cdtd.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.synthcity.names = ["ctgan"]
    cfg.generation.match_class_prior = False
    dataset = make_dataset()
    dataset.train_imputed_df = dataset.train_df.copy()
    mocker.patch("synthdata.generation.pipeline.sc.make_loader")
    fit = mocker.patch(
        "synthdata.generation.pipeline.sc.fit_generate",
        side_effect=lambda name, *args, **kwargs: dataset.train_df.assign(age=float(args[3])),
    )
    return cfg, dataset, fit


def _output(cfg) -> Path:
    return Path(cfg.generation.output_dir)


def _archived(cfg, relative: str) -> list[Path]:
    """Copies of ``relative`` under the generation folder's ``superseded/<UTC time>/``."""
    return sorted((_output(cfg) / SUPERSEDED_DIRNAME).glob(f"*/{relative}"))


def _with_search(cfg, dataset, mocker, outcome):
    """Turn ctgan's search on, with ``run_study`` replaced by ``outcome``."""
    cfg.generation.hpo.enabled = True
    cfg.generation.hpo.final_n_iter_override = None
    dataset.tuning_index = dataset.train_df.index[:5]
    dataset.full_imputed_df = dataset.full_df
    mocker.patch("synthdata.generation.pipeline.hpo_mod.build_hpo_eval_fn")
    mocker.patch("synthdata.generation.pipeline.sc.build_synthcity_objective")
    mocker.patch("synthdata.generation.pipeline.sc.untuned_params", return_value={})
    return mocker.patch("synthdata.generation.pipeline.hpo_mod.run_study", **outcome)


# ---------------------------------------------------------------- the record


def test_a_rerun_with_the_same_data_and_settings_reuses_the_cache(one_model):
    cfg, dataset, fit = one_model
    first = run_generation(cfg, dataset)
    again = run_generation(cfg, dataset)

    assert fit.call_count == 1
    pd.testing.assert_frame_equal(
        first["ctgan__rep1"].reset_index(drop=True), again["ctgan__rep1"], check_dtype=False
    )
    stored = json.loads((_output(cfg) / RECORD_FILE).read_text())
    assert stored["latest"] == {"units": ["ctgan"], "searched": [], "n_replicates": 1}
    assert list(stored["datasets"]) == ["ctgan__rep1"]
    assert "unverified" not in stored
    assert not list(_output(cfg).glob("*.tmp"))


def _change_seed(cfg, dataset):
    cfg.seed += 1


def _change_rows(cfg, dataset):
    cfg.generation.n_samples = 7


def _change_class_quotas(cfg, dataset):
    cfg.generation.match_class_prior = True


def _change_split(cfg, dataset):
    moved = dataset.test_df.index[0]
    dataset.train_df = pd.concat([dataset.train_df, dataset.test_df.loc[[moved]]])
    dataset.test_df = dataset.test_df.drop(index=moved)


def _change_imputation(cfg, dataset):
    dataset.train_imputed_df = dataset.train_imputed_df.assign(
        age=dataset.train_imputed_df["age"] + 1.0
    )


def _change_roles(cfg, dataset):
    dataset.sensitive_columns = ["age"]


def _change_training_length(cfg, dataset):
    cfg.generation.hpo.epoch_ranges = {"ctgan": [10, 20, 10]}


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (_change_seed, "settings.seed"),
        (_change_rows, "settings.n_samples"),
        (_change_class_quotas, "settings.match_class_prior"),
        (_change_split, "data.train_split"),
        (_change_imputation, "data.train_imputed"),
        (_change_roles, "data.column_roles"),
        (_change_training_length, "ctgan.model.epoch_range"),
    ],
)
def test_a_rerun_after_a_change_stops_before_any_work(one_model, change, named):
    cfg, dataset, fit = one_model
    run_generation(cfg, dataset)
    csv = _output(cfg) / "ctgan__rep1.csv"
    before = csv.read_bytes()
    record_before = (_output(cfg) / RECORD_FILE).read_text()

    change(cfg, dataset)
    with pytest.raises(StaleOutputsError, match=named):
        run_generation(cfg, dataset)

    # Nothing was fitted, overwritten or re-recorded.
    assert fit.call_count == 1
    assert csv.read_bytes() == before
    assert (_output(cfg) / RECORD_FILE).read_text() == record_before


def test_the_error_is_raised_even_when_failures_are_skipped(one_model):
    cfg, dataset, _ = one_model
    cfg.generation.continue_on_model_failure = True
    run_generation(cfg, dataset)
    cfg.seed += 1
    with pytest.raises(StaleOutputsError):
        run_generation(cfg, dataset)
    assert not (_output(cfg) / FAILURES_FILE).exists()


def test_models_replicates_and_force_retrain_may_change_on_a_rerun(one_model):
    cfg, dataset, fit = one_model
    cfg.generation.n_replicates = 2
    run_generation(cfg, dataset)

    cfg.generation.synthcity.names = ["ctgan", "tvae"]
    cfg.generation.n_replicates = 1
    cfg.compute.cores_per_worker = 2
    result = run_generation(cfg, dataset)

    assert sorted(result) == ["ctgan__rep1", "tvae__rep1"]
    assert fit.call_count == 3  # ctgan twice in the first run, tvae once now
    cfg.generation.force_retrain = True
    run_generation(cfg, dataset)
    assert fit.call_count == 5


def test_the_record_holds_no_column_names_or_values(one_model):
    cfg, dataset, _ = one_model
    dataset.sensitive_columns = ["age"]
    dataset.protected_columns = ["smoker"]
    run_generation(cfg, dataset)
    text = (_output(cfg) / RECORD_FILE).read_text()
    for column in dataset.full_df.columns:
        assert f'"{column}"' not in text


def test_imputed_fingerprints_ignore_row_labels_but_not_values(make_dataset):
    dataset = make_dataset()
    dataset.train_imputed_df = dataset.train_df.copy()
    labelled = record.data_fingerprint(dataset)
    dataset.train_imputed_df = dataset.train_df.reset_index(drop=True)
    assert record.data_fingerprint(dataset) == labelled
    dataset.train_imputed_df = dataset.train_imputed_df.iloc[::-1].reset_index(drop=True)
    assert record.data_fingerprint(dataset)["train_imputed"] != labelled["train_imputed"]


def test_an_imputed_frame_that_did_not_exist_is_not_a_difference(one_model):
    """Turning HPO on later adds the search-phase imputation; nothing cached
    can depend on a frame that was not there."""
    cfg, dataset, fit = one_model
    run_generation(cfg, dataset)
    assert json.loads((_output(cfg) / RECORD_FILE).read_text())["data"]["search_imputed"] is None

    dataset.search_imputed_df = dataset.train_df.copy()
    run_generation(cfg, dataset)
    record.check_data(dataset, _output(cfg))
    assert fit.call_count == 1

    # Once recorded it is checked, also after a run without it in between.
    recorded = json.loads((_output(cfg) / RECORD_FILE).read_text())["data"]["search_imputed"]
    dataset.search_imputed_df = None
    run_generation(cfg, dataset)
    assert (
        json.loads((_output(cfg) / RECORD_FILE).read_text())["data"]["search_imputed"] == recorded
    )
    dataset.search_imputed_df = dataset.train_df.assign(age=dataset.train_df["age"] + 1.0)
    with pytest.raises(StaleOutputsError, match=r"data\.search_imputed"):
        run_generation(cfg, dataset)
    # Evaluation does not read the search-phase imputation.
    record.check_data(dataset, _output(cfg))


def test_a_missing_key_and_a_null_value_are_different_settings():
    changed = record._differences(
        "cdtd.model", {"fit_params": {"a": None}}, {"fit_params": {"b": None}}
    )
    assert len(changed) == 2 and "<absent>" in changed[0]
    assert record._differences("x", {"a": None}, {"a": None}) == []


def test_a_stale_study_found_by_a_model_process_stops_the_whole_run(one_model, mocker):
    from synthdata.compute import PerModelRun
    from synthdata.generation.pipeline import _run_unit_workers

    cfg, dataset, _ = one_model
    cfg.generation.continue_on_model_failure = True
    mocker.patch(
        "synthdata.generation.pipeline.run_per_model",
        return_value=PerModelRun({}, {"ctgan": "StaleOutputsError: The stored Optuna study"}),
    )
    with pytest.raises(StaleOutputsError, match="The stored Optuna study"):
        _run_unit_workers(cfg, dataset, "cpu")


def test_outputs_without_a_record_are_adopted_with_a_warning(one_model, caplog):
    cfg, dataset, fit = one_model
    _output(cfg).mkdir(parents=True, exist_ok=True)
    dataset.train_df.to_csv(_output(cfg) / "ctgan__rep1.csv", index=False)

    with caplog.at_level(logging.WARNING):
        run_generation(cfg, dataset)

    fit.assert_not_called()
    assert "cannot be checked" in caplog.text
    stored = json.loads((_output(cfg) / RECORD_FILE).read_text())
    assert stored["unverified"] is True
    # From here on the folder is checked like any other.
    cfg.seed += 1
    with pytest.raises(StaleOutputsError, match=r"settings\.seed"):
        run_generation(cfg, dataset)


def test_a_record_of_another_layout_is_refused(one_model):
    cfg, dataset, _ = one_model
    run_generation(cfg, dataset)
    path = _output(cfg) / RECORD_FILE
    stored = json.loads(path.read_text())
    stored["record_version"] = 0
    path.write_text(json.dumps(stored))
    with pytest.raises(StaleOutputsError, match="record_version"):
        run_generation(cfg, dataset)


def test_a_newer_synthdata_version_is_warned_about(one_model, caplog, mocker):
    cfg, dataset, _ = one_model
    mocker.patch("synthdata.generation.record._synthdata_version", return_value="0.1.0")
    run_generation(cfg, dataset)
    mocker.patch("synthdata.generation.record._synthdata_version", return_value="0.2.0")
    with caplog.at_level(logging.WARNING):
        run_generation(cfg, dataset)
    assert "started with synthdata 0.1.0 and is resumed with 0.2.0" in caplog.text
    stored = json.loads((_output(cfg) / RECORD_FILE).read_text())
    assert stored["synthdata_versions"] == ["0.1.0", "0.2.0"]


# ------------------------------------------------- which HPO keys are checked


def _changed(value, key):
    """A value of the same kind as ``value`` that differs from it."""
    if dataclasses.is_dataclass(value):
        field = dataclasses.fields(value)[0].name
        return dataclasses.replace(value, **{field: _changed(getattr(value, field), field)})
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return value + 1
    if isinstance(value, str):
        return f"{value}_other"
    if isinstance(value, list):
        return [*value, "other"]
    if isinstance(value, dict):
        return {**value, "ctgan": 4}
    assert value is None, (key, value)
    return 3


@pytest.mark.parametrize("key", [field.name for field in dataclasses.fields(HPOConfig)])
def test_every_hpo_key_is_part_of_the_search_fingerprint_unless_it_is_a_budget(make_config, key):
    """A key added to ``HPOConfig`` later is checked on resume unless it is
    listed in ``BUDGET_KEYS`` on purpose."""
    cfg = make_config()
    cfg.generation.synthcity.names = ["ctgan"]
    cfg.generation.hpo.enabled = True
    before = record.unit_settings(cfg, "ctgan")
    assert before["search"] is not None

    hpo = cfg.generation.hpo
    if key == "enabled":
        return  # turning the search off leaves nothing to compare
    setattr(hpo, key, _changed(getattr(hpo, key), key))
    after = record.unit_settings(cfg, "ctgan")

    assert (before == after) == (key in BUDGET_KEYS), key


def test_another_models_settings_do_not_touch_this_models_fingerprint(make_config):
    cfg = make_config()
    cfg.generation.synthcity.names = ["ctgan", "tvae"]
    cfg.generation.hpo.enabled = True
    before = record.unit_settings(cfg, "ctgan")
    cfg.generation.hpo.epoch_ranges = {"tvae": [10, 20, 10]}
    cfg.generation.hpo.search_params = {"tvae": ["lr"]}
    assert record.unit_settings(cfg, "ctgan") == before
    assert record.unit_settings(cfg, "tvae")["model"]["epoch_range"] == [10, 20, 10]


def test_a_changed_search_setting_stops_a_rerun_and_a_budget_does_not(one_model, mocker):
    cfg, dataset, _ = one_model
    search = _with_search(cfg, dataset, mocker, {"return_value": {"lr": 0.01}})
    run_generation(cfg, dataset)
    assert search.call_count == 1
    assert search.call_args.kwargs["fingerprint"] == record.search_fingerprint(
        _output(cfg), "ctgan"
    )

    cfg.generation.hpo.n_trials += 5
    cfg.generation.hpo.stage_time_limit_hours = 2.0
    run_generation(cfg, dataset)

    cfg.generation.hpo.objective = "tstr_kappa"
    with pytest.raises(StaleOutputsError, match=r"ctgan\.search\.objective"):
        run_generation(cfg, dataset)

    # Turning the search off does not forget what it was run with.
    cfg.generation.hpo.enabled = False
    run_generation(cfg, dataset)
    cfg.generation.hpo.enabled = True
    with pytest.raises(StaleOutputsError, match=r"ctgan\.search\.objective"):
        run_generation(cfg, dataset)


# -------------------------------------------------- CSVs read by later stages


def _eval_cfg(output_dir):
    return types.SimpleNamespace(
        generation=types.SimpleNamespace(
            output_dir=str(output_dir), hpo=types.SimpleNamespace(best_params_path=None)
        )
    )


def test_evaluation_reads_only_the_sets_of_the_latest_generation_run(one_model, caplog):
    cfg, dataset, _ = one_model
    cfg.generation.synthcity.names = ["ctgan", "tvae"]
    cfg.generation.n_replicates = 2
    run_generation(cfg, dataset)
    cfg.generation.synthcity.names = ["ctgan"]
    cfg.generation.n_replicates = 1
    run_generation(cfg, dataset)

    with caplog.at_level(logging.WARNING):
        datasets = _load_synthetic_datasets(_eval_cfg(_output(cfg)), dataset.full_df)

    assert sorted(datasets) == ["ctgan__rep1"]
    assert "ctgan__rep2.csv, tvae__rep1.csv, tvae__rep2.csv" in caplog.text


def test_sets_an_interrupted_rerun_did_not_reach_are_still_evaluated(one_model):
    cfg, dataset, _ = one_model
    cfg.generation.synthcity.names = ["ctgan", "tvae"]
    run_generation(cfg, dataset)

    # A rerun that is killed right after its start-of-stage check.
    record.check_and_record(cfg, dataset, _output(cfg), ["ctgan", "tvae"])

    datasets = _load_synthetic_datasets(_eval_cfg(_output(cfg)), dataset.full_df)
    assert sorted(datasets) == ["ctgan__rep1", "tvae__rep1"]


def test_tuned_sets_are_left_out_once_the_search_is_turned_off(one_model, mocker):
    cfg, dataset, _ = one_model
    _with_search(cfg, dataset, mocker, {"return_value": {"lr": 0.01}})
    run_generation(cfg, dataset)
    assert sorted(record.latest_datasets(_output(cfg))) == ["ctgan__rep1", "ctgan_hpo__rep1"]

    cfg.generation.hpo.enabled = False
    run_generation(cfg, dataset)
    assert sorted(record.latest_datasets(_output(cfg))) == ["ctgan__rep1"]


def test_a_failed_forced_refit_leaves_the_old_set_out_of_evaluation(one_model, mocker):
    cfg, dataset, _ = one_model
    run_generation(cfg, dataset)
    csv = _output(cfg) / "ctgan__rep1.csv"
    before = csv.read_bytes()

    cfg.generation.force_retrain = True
    mocker.patch(
        "synthdata.generation.pipeline.sc.fit_generate", side_effect=RuntimeError("out of memory")
    )
    assert run_generation(cfg, dataset) == {}

    assert "ctgan__rep1" in read_failures(_output(cfg))
    # The earlier set is intact, but it is not a result of this run: it is
    # kept in superseded/ next to the record that holds its SHA-256, out of
    # the folder evaluation reads.
    assert not csv.exists()
    (kept,) = _archived(cfg, "ctgan__rep1.csv")
    assert kept.read_bytes() == before
    recorded = json.loads((kept.parent / RECORD_FILE).read_text())
    assert recorded["datasets"]["ctgan__rep1"]["sha256"] == file_fingerprint(kept)
    assert "force_retrain" in (kept.parent / "README.txt").read_text()
    assert not list(_output(cfg).glob("*.tmp"))
    assert _load_synthetic_datasets(_eval_cfg(_output(cfg)), dataset.full_df) == {}


def test_a_set_changed_after_it_was_written_is_refitted_and_never_evaluated(one_model, caplog):
    cfg, dataset, fit = one_model
    run_generation(cfg, dataset)
    csv = _output(cfg) / "ctgan__rep1.csv"
    written = csv.read_bytes()
    # A shortened file still parses as a valid, smaller dataset.
    csv.write_bytes(b"".join(written.splitlines(keepends=True)[:-3]))

    with pytest.raises(StaleOutputsError, match=r"ctgan__rep1\.csv"):
        _load_synthetic_datasets(_eval_cfg(_output(cfg)), dataset.full_df)

    with caplog.at_level(logging.WARNING):
        run_generation(cfg, dataset)
    assert fit.call_count == 2 and "changed after it was written" in caplog.text
    assert csv.read_bytes() == written


def test_a_csv_the_record_does_not_list_is_not_taken_for_cached_data(one_model, caplog):
    """A file with a model's name proves nothing about what it was made from."""
    cfg, dataset, fit = one_model
    cfg.generation.synthcity.names = ["ctgan"]
    run_generation(cfg, dataset)
    planted = _output(cfg) / "tvae__rep1.csv"
    dataset.train_df.assign(age=-1.0).to_csv(planted, index=False)

    cfg.generation.synthcity.names = ["ctgan", "tvae"]
    with caplog.at_level(logging.WARNING):
        result = run_generation(cfg, dataset)

    assert fit.call_count == 2 and "has no entry for it" in caplog.text
    assert (result["tvae__rep1"]["age"] != -1.0).all()
    assert record.recorded_sha256(_output(cfg), "tvae__rep1") is not None


@pytest.mark.parametrize("legacy", [False, True], ids=["recorded folder", "adopted folder"])
def test_a_changed_set_whose_refit_failed_is_not_adopted_by_the_next_run(one_model, mocker, legacy):
    cfg, dataset, fit = one_model
    csv = _output(cfg) / "ctgan__rep1.csv"
    if legacy:
        # An experiment of an older version: the CSV is there, the record is not.
        _output(cfg).mkdir(parents=True, exist_ok=True)
        dataset.train_df.assign(age=float(cfg.seed)).to_csv(csv, index=False)
    run_generation(cfg, dataset)
    written = csv.read_bytes()
    csv.write_bytes(b"".join(written.splitlines(keepends=True)[:-3]))
    shortened = csv.read_bytes()

    failing = mocker.patch(
        "synthdata.generation.pipeline.sc.fit_generate", side_effect=RuntimeError("out of memory")
    )
    assert run_generation(cfg, dataset) == {}
    # The changed file is kept as evidence, out of the folder that is read.
    assert not csv.exists() and failing.call_count == 1
    assert [p.read_bytes() for p in _archived(cfg, "ctgan__rep1.csv")] == [shortened]

    assert run_generation(cfg, dataset) == {}
    assert failing.call_count == 2
    assert record.latest_datasets(_output(cfg)) == {}

    failing.side_effect = lambda name, *args, **kwargs: dataset.train_df.assign(age=1.0)
    result = run_generation(cfg, dataset)
    assert len(result["ctgan__rep1"]) == len(dataset.train_df)
    assert csv.read_bytes() != shortened
    # Recorded again, it is cached data like any other set.
    run_generation(cfg, dataset)
    assert failing.call_count == 3


def test_a_set_whose_forced_refit_failed_is_fitted_again_without_force(one_model, mocker):
    cfg, dataset, fit = one_model
    run_generation(cfg, dataset)
    cfg.generation.force_retrain = True
    failing = mocker.patch(
        "synthdata.generation.pipeline.sc.fit_generate", side_effect=RuntimeError("out of memory")
    )
    assert run_generation(cfg, dataset) == {}

    cfg.generation.force_retrain = False
    failing.side_effect = lambda name, *args, **kwargs: dataset.train_df.assign(age=2.0)
    result = run_generation(cfg, dataset)
    assert failing.call_count == 2
    assert list(result) == ["ctgan__rep1"]
    assert "ctgan__rep1" not in read_failures(_output(cfg))


def test_an_adopted_folder_trusts_only_the_csvs_it_held_when_adopted(one_model, caplog):
    cfg, dataset, fit = one_model
    _output(cfg).mkdir(parents=True, exist_ok=True)
    dataset.train_df.to_csv(_output(cfg) / "ctgan__rep1.csv", index=False)
    dataset.train_df.to_csv(_output(cfg) / "tvae__rep1.csv", index=False)
    run_generation(cfg, dataset)
    fit.assert_not_called()
    # tvae was not in this run's models, so its CSV has no entry yet.
    stored = json.loads((_output(cfg) / RECORD_FILE).read_text())
    assert stored["adopted"] == ["tvae__rep1"] and list(stored["datasets"]) == ["ctgan__rep1"]

    # A file that arrives after the adoption is not covered by it.
    dataset.train_df.to_csv(_output(cfg) / "rtvae__rep1.csv", index=False)
    cfg.generation.synthcity.names = ["ctgan", "tvae", "rtvae"]
    with caplog.at_level(logging.WARNING):
        run_generation(cfg, dataset)
    assert [call.args[0] for call in fit.call_args_list] == ["rtvae"]
    assert "rtvae__rep1.csv as cached data" in caplog.text
    assert json.loads((_output(cfg) / RECORD_FILE).read_text())["adopted"] == []


def test_a_fit_is_recorded_before_its_shareable_copy_is_written(one_model, mocker):
    """A failure after the CSV is written must not cost the fit."""
    cfg, dataset, fit = one_model
    cfg.imputation.missing_indicators.remask_synthetic = True
    dataset.missing_indicator_columns = {"score": "score_missing"}
    remask = mocker.patch(
        "synthdata.generation.pipeline.remask_synthetic", side_effect=OSError("disk full")
    )
    assert run_generation(cfg, dataset) == {}
    assert remask.call_count == 1 and fit.call_count == 1
    assert record.recorded_sha256(_output(cfg), "ctgan__rep1") is not None

    remask.side_effect = lambda df, *args: df
    assert list(run_generation(cfg, dataset)) == ["ctgan__rep1"]
    assert fit.call_count == 1
    assert (_output(cfg) / "released" / "ctgan__rep1.csv").exists()


def test_a_failed_refit_does_not_leave_the_earlier_shareable_copy(one_model, mocker):
    cfg, dataset, _ = one_model
    cfg.imputation.missing_indicators.remask_synthetic = True
    dataset.missing_indicator_columns = {"score": "score_missing"}
    run_generation(cfg, dataset)
    released = _output(cfg) / "released" / "ctgan__rep1.csv"
    assert released.exists()

    cfg.generation.force_retrain = True
    mocker.patch(
        "synthdata.generation.pipeline.sc.fit_generate", side_effect=RuntimeError("out of memory")
    )
    before = released.read_bytes()
    assert run_generation(cfg, dataset) == {}
    assert not released.exists()
    # Not deleted: the shareable copy of the earlier fit is kept with the set.
    assert [p.read_bytes() for p in _archived(cfg, "released/ctgan__rep1.csv")] == [before]
    assert len(_archived(cfg, "ctgan__rep1.csv")) == 1


def test_folders_without_a_record_are_read_whole_with_a_warning(tmp_path, caplog):
    reference = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
    reference.to_csv(tmp_path / "ctgan__rep1.csv", index=False)
    with caplog.at_level(logging.WARNING):
        datasets = _load_synthetic_datasets(_eval_cfg(tmp_path), reference)
    assert list(datasets) == ["ctgan__rep1"]
    assert "every CSV in it is read" in caplog.text


def test_evaluation_refuses_synthetic_data_made_from_another_split(one_model):
    cfg, dataset, _ = one_model
    run_generation(cfg, dataset)
    record.check_data(dataset, _output(cfg))

    # Evaluation may use other column roles than generation did.
    dataset.sensitive_columns = ["age"]
    record.check_data(dataset, _output(cfg))

    # A holdout drawn again: rows the generators were fitted on are now in it.
    _change_split(cfg, dataset)
    with pytest.raises(StaleOutputsError, match=r"data\.test_split"):
        record.check_data(dataset, _output(cfg))


def test_evaluation_refuses_synthetic_data_made_from_another_imputation(one_model):
    cfg, dataset, _ = one_model
    run_generation(cfg, dataset)
    _change_imputation(cfg, dataset)
    with pytest.raises(StaleOutputsError, match=r"data\.train_imputed"):
        record.check_data(dataset, _output(cfg))


# --------------------------------------------- search outcomes and their cache


def _crashing(trial):
    trial.suggest_float("p", 0, 1)
    raise RuntimeError("CUDA out of memory")


def _infeasible(trial):
    trial.suggest_float("p", 0, 1)
    failed = [1.0] + [-1.0] * (len(SCREENS) - 1)
    return score_candidate(trial, lambda _: TrialScore(0.5, failed), None)


def _hpo(**kwargs):
    return HPOConfig(
        n_trials=2,
        timeout_seconds=None,
        objective="tstr_macro_f1",
        refit_seeds=0,
        skip_without_headroom=False,
        **kwargs,
    )


def test_a_search_whose_trials_all_crashed_is_not_a_result(tmp_path):
    with pytest.raises(SearchIncomplete, match="all 2 trial.s. of its budget ran") as error:
        run_study("hpo_x", _crashing, _hpo(), tmp_path, 0)
    # The budget is spent, so the message does not promise that a rerun helps.
    assert "a rerun cannot add trials" in str(error.value)
    assert not fallback_is_final(_hpo(), tmp_path, "hpo_x")
    with pytest.raises(SearchIncomplete):
        run_study("hpo_x", _crashing, _hpo(), tmp_path, 0)
    study = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    assert len(study.trials) == 2


def test_a_search_out_of_time_before_its_first_trial_is_not_a_result(tmp_path, monkeypatch):
    from synthdata.generation import hpo

    # The stage started 3 h ago under a 1 h limit.
    monkeypatch.setenv(hpo.STAGE_START_ENV_VAR, f"{hpo.time.time() - 3 * 3600:.0f}")
    cfg = _hpo(stage_time_limit_hours=1.0)
    with pytest.raises(SearchIncomplete, match="0 of 2 trial.*stopped at its time budget") as error:
        run_study("hpo_x", _infeasible, cfg, tmp_path, 0)
    assert "a rerun of the same experiment resumes the search" in str(error.value)
    assert not fallback_is_final(cfg, tmp_path, "hpo_x")


@pytest.mark.parametrize("objective", ["auto", "tstr_macro_f1"])
def test_a_search_resumed_after_running_out_of_time_starts_as_a_new_one(
    tmp_path, monkeypatch, objective
):
    """Nothing is decided from zero trials: no objective is stored, and the
    rerun still runs the library defaults first."""
    from synthdata.generation import hpo

    monkeypatch.setenv(hpo.STAGE_START_ENV_VAR, f"{hpo.time.time() - 3 * 3600:.0f}")
    cfg = dataclasses.replace(_hpo(stage_time_limit_hours=1.0), objective=objective)
    defaults = {"p": 0.25}
    with pytest.raises(SearchIncomplete):
        run_study("hpo_x", _infeasible, cfg, tmp_path, 0, default_params=defaults)
    study = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    assert hpo.STUDY_OBJECTIVE_ATTR not in study.user_attrs and not study.trials
    assert hpo._stored_study(cfg, tmp_path, "hpo_x_probe") is None

    monkeypatch.setenv(hpo.STAGE_START_ENV_VAR, f"{hpo.time.time():.0f}")
    assert run_study("hpo_x", _infeasible, cfg, tmp_path, 0, default_params=defaults) == {}
    study = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    assert study.trials[0].params == defaults
    assert study.user_attrs[hpo.STUDY_OBJECTIVE_ATTR] in ("tstr_macro_f1", "tstr_macro_auprc")


def test_a_search_with_no_passing_trial_is_a_result(tmp_path):
    assert run_study("hpo_x", _infeasible, _hpo(), tmp_path, 0) == {}
    assert fallback_is_final(_hpo(), tmp_path, "hpo_x")


def test_a_study_run_on_other_data_or_settings_is_refused(tmp_path):
    run_study("hpo_x", _infeasible, _hpo(), tmp_path, 0, fingerprint="a" * 64)
    study = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    assert study.user_attrs[STUDY_FINGERPRINT_ATTR] == "a" * 64
    n_trials = len(study.trials)

    run_study("hpo_x", _infeasible, _hpo(), tmp_path, 0, fingerprint="a" * 64)
    with pytest.raises(StaleOutputsError, match="hpo_x"):
        run_study("hpo_x", _infeasible, _hpo(n_startup_trials=3), tmp_path, 0, fingerprint="b" * 64)

    study = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    assert len(study.trials) == n_trials


def test_a_crashed_search_is_listed_as_failed_and_run_again_on_a_rerun(one_model, mocker):
    cfg, dataset, fit = one_model
    search = _with_search(
        cfg, dataset, mocker, {"side_effect": SearchIncomplete("hpo_ctgan: no completed trial")}
    )

    result = run_generation(cfg, dataset)

    assert sorted(result) == ["ctgan__rep1"]  # the untuned model is kept
    assert read_failures(_output(cfg)) == {
        "ctgan_hpo": "SearchIncomplete: hpo_ctgan: no completed trial"
    }
    best = _output(cfg) / "hpo_best_params.json"
    assert not best.exists() or "ctgan" not in json.loads(best.read_text()).get("synthcity", {})

    search.side_effect = None
    search.return_value = {"lr": 0.01}
    result = run_generation(cfg, dataset)

    assert search.call_count == 2
    assert sorted(result) == ["ctgan__rep1", "ctgan_hpo__rep1"]
    assert json.loads(best.read_text())["synthcity"]["ctgan"] == {"lr": 0.01}
    assert fit.call_count == 2


@pytest.mark.parametrize(
    ("objective", "searched_again"),
    [(None, True), (_crashing, True), (_infeasible, False)],
    ids=["no study", "every trial crashed", "no trial passed"],
)
def test_an_empty_cached_entry_counts_only_when_the_study_explains_it(
    one_model, mocker, objective, searched_again
):
    """Older versions cached ``{}`` for a crashed or timed-out search too."""
    cfg, dataset, _ = one_model
    search = _with_search(cfg, dataset, mocker, {"return_value": {"lr": 0.01}})
    cfg.generation.hpo.n_trials, cfg.generation.hpo.timeout_seconds = 2, None
    cfg.generation.hpo.objective, cfg.generation.hpo.refit_seeds = "tstr_macro_f1", 0
    cfg.generation.hpo.skip_without_headroom = False
    output_dir = _output(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "hpo_best_params.json").write_text('{"synthcity": {"ctgan": {}}}')
    if objective is not None:
        study = optuna.create_study(
            study_name="hpo_ctgan", storage=default_storage_url(output_dir), direction="maximize"
        )
        study.optimize(objective, n_trials=2, catch=(RuntimeError,))

    result = run_generation(cfg, dataset)

    assert search.call_count == int(searched_again)
    assert ("ctgan_hpo__rep1" in result) == searched_again


def test_an_unexplained_empty_entry_is_dropped_so_it_is_not_read_as_none_passed(one_model, mocker):
    from synthdata.generation.hpo import untuned_fallbacks

    cfg, dataset, _ = one_model
    _with_search(cfg, dataset, mocker, {"side_effect": SearchIncomplete("hpo_ctgan: again")})
    best = _output(cfg) / "hpo_best_params.json"
    best.parent.mkdir(parents=True, exist_ok=True)
    best.write_text('{"synthcity": {"ctgan": {}, "tvae": {"lr": 1}}}')
    assert untuned_fallbacks(best) == {"ctgan_hpo": "ctgan"}

    run_generation(cfg, dataset)

    assert json.loads(best.read_text()) == {"synthcity": {"tvae": {"lr": 1}}}
    assert untuned_fallbacks(best) == {}
    assert "ctgan_hpo" in read_failures(_output(cfg))


def test_a_tabpfgen_search_without_a_completed_trial_only_drops_its_tuned_model(
    make_config, make_dataset, mocker
):
    tpfgen = pytest.importorskip(
        "synthdata.generation.tabpfgen_backend", reason="needs the tabpfn extra"
    )
    cfg = make_config()
    gen = cfg.generation
    gen.synthcity.enabled = gen.tabpfn.enabled = gen.tabularargn.enabled = gen.cdtd.enabled = False
    gen.tabpfgen.enabled, gen.tabpfgen.variants = True, ["standard", "custom"]
    gen.hpo.enabled, gen.match_class_prior = True, False
    dataset = make_dataset()
    dataset.train_imputed_df = dataset.full_imputed_df = None
    dataset.train_imputed_df = dataset.train_df.copy()
    dataset.full_imputed_df = dataset.full_df
    dataset.tuning_index = dataset.train_df.index[:5]
    mocker.patch("synthdata.generation.pipeline.hpo_mod.build_hpo_eval_fn")
    for name in ("standard", "custom"):
        mocker.patch.object(tpfgen, f"generate_tabpfgen_{name}", return_value=dataset.train_df)
        mocker.patch.object(tpfgen, f"build_tabpfgen_{name}_objective")
    mocker.patch(
        "synthdata.generation.pipeline.hpo_mod.run_study",
        side_effect=SearchIncomplete("no completed trial"),
    )

    result = run_generation(cfg, dataset)

    # Both untuned variants were made; the stage did not stop at the first search.
    assert sorted(result) == ["tabpfgen_custom__rep1", "tabpfgen_standard__rep1"]
    assert sorted(read_failures(_output(cfg))) == ["tabpfgen_custom_hpo", "tabpfgen_standard_hpo"]


# ------------------------------------------------- earlier outputs are kept


def test_shareable_copies_of_sets_a_run_no_longer_asks_for_leave_released(one_model):
    """``released/`` holds the current sets only; nothing is deleted."""
    cfg, dataset, fit = one_model
    cfg.imputation.missing_indicators.remask_synthetic = True
    dataset.missing_indicator_columns = {"score": "score_missing"}
    cfg.generation.n_replicates = 2
    run_generation(cfg, dataset)
    released = _output(cfg) / "released"
    second = (released / "ctgan__rep2.csv").read_bytes()

    cfg.generation.n_replicates = 1
    run_generation(cfg, dataset)

    assert sorted(p.name for p in released.glob("*.csv")) == ["ctgan__rep1.csv"]
    assert [p.read_bytes() for p in _archived(cfg, "released/ctgan__rep2.csv")] == [second]
    # The scored set stays: it is recorded, and a run that asks for it again
    # reads it from cache and writes its shareable copy again.
    assert (_output(cfg) / "ctgan__rep2.csv").exists()
    cfg.generation.n_replicates = 2
    run_generation(cfg, dataset)
    assert fit.call_count == 2
    assert (released / "ctgan__rep2.csv").read_bytes() == second


def test_a_rerun_that_changes_nothing_archives_nothing(one_model):
    cfg, dataset, _ = one_model
    cfg.imputation.missing_indicators.remask_synthetic = True
    dataset.missing_indicator_columns = {"score": "score_missing"}
    run_generation(cfg, dataset)
    run_generation(cfg, dataset)
    assert not (_output(cfg) / SUPERSEDED_DIRNAME).exists()


def test_the_failures_of_an_earlier_run_are_kept_when_a_run_lists_its_own(one_model, mocker):
    cfg, dataset, fit = one_model
    fit.side_effect = RuntimeError("out of memory")
    assert run_generation(cfg, dataset) == {}
    first = (_output(cfg) / FAILURES_FILE).read_bytes()

    fit.side_effect = lambda name, *args, **kwargs: dataset.train_df.assign(age=1.0)
    assert list(run_generation(cfg, dataset)) == ["ctgan__rep1"]

    assert not (_output(cfg) / FAILURES_FILE).exists()
    assert [p.read_bytes() for p in _archived(cfg, FAILURES_FILE)] == [first]


def test_best_params_that_are_replaced_or_dropped_are_kept(tmp_path):
    from synthdata.generation.hpo import BestParamsCache

    path = tmp_path / "hpo_best_params.json"
    cache = BestParamsCache(path)
    cache.set("synthcity", "ctgan", {"lr": 0.1})
    cache.set("synthcity", "tvae", {"lr": 0.2})  # a first entry only adds to the file
    cache.set("synthcity", "ctgan", {"lr": 0.1})  # the same value changes nothing
    assert not (tmp_path / SUPERSEDED_DIRNAME).exists()

    cache.set("synthcity", "ctgan", {"lr": 0.3})
    (kept,) = (tmp_path / SUPERSEDED_DIRNAME).glob("*/hpo_best_params.json")
    assert json.loads(kept.read_text())["synthcity"] == {"ctgan": {"lr": 0.1}, "tvae": {"lr": 0.2}}
    # One copy per run: the state from before the run's first change.
    cache.remove("synthcity", "tvae")
    assert json.loads(kept.read_text())["synthcity"]["ctgan"] == {"lr": 0.1}
    assert json.loads(path.read_text())["synthcity"] == {"ctgan": {"lr": 0.3}}


def test_the_record_is_kept_as_it_was_before_a_run_changes_it(one_model):
    cfg, dataset, _ = one_model
    cfg.generation.n_replicates = 2
    run_generation(cfg, dataset)
    first = (_output(cfg) / RECORD_FILE).read_bytes()

    cfg.generation.n_replicates = 1
    run_generation(cfg, dataset)

    assert json.loads((_output(cfg) / RECORD_FILE).read_text())["latest"]["n_replicates"] == 1
    assert [p.read_bytes() for p in _archived(cfg, RECORD_FILE)] == [first]


def test_a_failed_plots_error_text_stays_out_of_the_shareable_manifest(one_model, mocker, caplog):
    cfg, dataset, _ = one_model
    experiment = mocker.Mock()

    def draw(name, df, extra):
        raise ValueError("patient 17")

    with caplog.at_level("WARNING"):
        run_generation(cfg, dataset, plot_callback=draw, experiment=experiment)

    (call,) = [c for c in experiment.record.call_args_list if c.args[0] == "generation_plot_failed"]
    assert call.kwargs["error_type"] == "ValueError"
    assert "patient 17" not in str(experiment.record.call_args_list)
    assert "patient 17" in caplog.text


def test_figures_of_sets_a_run_no_longer_asks_for_leave_the_figure_folder(one_model):
    cfg, dataset, _ = one_model
    cfg.generation.n_replicates = 2
    figures = Path(cfg.plots.output_dir) / "generation"

    def draw(name, df, extra):
        figures.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "_top_columns", "_filled"):
            (figures / f"{name}{suffix}.png").write_text(name)
        (figures / "column_differences.csv").write_text("column,ctgan__rep1,ctgan__rep2\n")
        (figures / "notes.png").write_text("put there by hand")

    run_generation(cfg, dataset, plot_callback=draw)
    cfg.generation.n_replicates = 1
    run_generation(cfg, dataset, plot_callback=draw)

    assert sorted(p.name for p in figures.iterdir()) == [
        "column_differences.csv",
        "ctgan__rep1.png",
        "ctgan__rep1_filled.png",
        "ctgan__rep1_top_columns.png",
        "notes.png",
    ]
    kept = (Path(cfg.plots.output_dir) / SUPERSEDED_DIRNAME).glob("*/generation/*.png")
    assert sorted(p.name for p in kept) == [
        "ctgan__rep2.png",
        "ctgan__rep2_filled.png",
        "ctgan__rep2_top_columns.png",
    ]


def test_a_changed_untuned_length_is_in_the_fingerprint_of_the_models_it_changed(make_config):
    # 0.57.0 caps models without an epoch_ranges entry at the library's own
    # range. Sets an earlier version made with a longer fit must not pass as
    # current, and sets of the models it did not change must stay valid.
    pytest.importorskip("synthcity.plugins")
    cfg = make_config()
    cfg.generation.synthcity.names = ["tvae", "adsgan", "ddpm", "arf"]
    cfg.generation.hpo.epoch_ranges = {}
    model = {name: record.unit_settings(cfg, name)["model"] for name in ("tvae", "arf")}
    assert model["tvae"]["untuned_length"] == {"n_iter": 500}
    assert model["arf"]["untuned_length"] == {"max_iters": 5}
    for name in ("adsgan", "ddpm"):
        unchanged = record.unit_settings(cfg, name)["model"]
        assert unchanged == {"family": "synthcity", "epoch_range": None}
    cfg.generation.hpo.epoch_ranges = {"tvae": [10, 20, 10]}
    assert "untuned_length" not in record.unit_settings(cfg, "tvae")["model"]


def test_an_arf_entry_that_did_nothing_before_now_changes_the_fingerprint(make_config):
    pytest.importorskip("synthcity.plugins")
    cfg = make_config()
    cfg.generation.synthcity.names = ["arf"]
    cfg.generation.hpo.epoch_ranges = {"arf": [1, 20, 1]}
    # Also when the library default (10 rounds) is under the top: the search differs.
    assert record.unit_settings(cfg, "arf")["model"]["untuned_length"] == {}


def test_a_plugin_that_does_not_load_is_left_to_its_own_fit(make_config, mocker):
    cfg = make_config()
    cfg.generation.synthcity.names = ["tvae"]
    mocker.patch(
        "synthdata.generation.synthcity_backend.get_plugin_class", side_effect=ValueError("no")
    )
    assert record.unit_settings(cfg, "tvae")["model"] == {
        "family": "synthcity",
        "epoch_range": None,
    }


def test_a_tabpfgen_limit_is_recorded_only_where_it_shortens_the_untuned_fit(make_config):
    cfg = make_config()
    cfg.generation.tabpfgen.enabled = True
    cfg.generation.hpo.epoch_ranges = {"tabpfgen_custom": [100, 1500, 100]}
    assert "epoch_range" not in record.unit_settings(cfg, "tabpfgen_custom")["model"]
    cfg.generation.hpo.epoch_ranges = {"tabpfgen_custom": [100, 500, 100]}
    assert record.unit_settings(cfg, "tabpfgen_custom")["model"]["epoch_range"] == [100, 500, 100]
