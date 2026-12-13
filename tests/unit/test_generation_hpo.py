"""Unit tests for the explicit scope of resumable HPO artifacts."""

from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

from synthdata.config import HPOConfig, HPOConstraintsConfig
from synthdata.generation.hpo import (
    SCREENS,
    BestParamsCache,
    TrialScore,
    _trial_constraints,
    build_hpo_eval_fn,
    default_best_params_path,
    default_storage_url,
    exact_match_rate,
    run_study,
    score_candidate,
    screen_violations,
)

pytestmark = pytest.mark.unit


def test_default_hpo_artifacts_live_inside_the_experiment_directory(tmp_path):
    experiment_dir = tmp_path / "output" / "dataset" / "synthetic_data" / "v2" / "exp-1"

    storage_url = default_storage_url(experiment_dir)

    assert storage_url == f"sqlite:///{experiment_dir / 'optuna_studies.db'}"
    assert default_best_params_path(experiment_dir) == experiment_dir / "hpo_best_params.json"
    assert Path(experiment_dir).exists()


def test_completed_hpo_keeps_best_and_latest_generator_checkpoints(tmp_path):
    workspace = tmp_path / "synthcity_workspace"
    output_dir = tmp_path / "output"
    values = [3.0, 1.0, 2.0]

    def objective(trial):
        for suffix in ("base_cache", "augmentation_cache"):
            path = workspace / (f"data_trial_{trial.number}_tvae_{suffix}_3.11.15_generator_0.bkp")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"checkpoint")
        return values[trial.number]

    run_study(
        "hpo_tvae",
        objective,
        HPOConfig(n_trials=3, timeout_seconds=None, objective="synthcity_composite"),
        output_dir,
        seed=0,
        drop_keys=(),
        checkpoint_workspace=workspace,
        checkpoint_plugin="tvae",
    )

    assert (workspace / "data_trial_1_tvae_base_cache_3.11.15_generator_0.bkp").exists()
    assert (workspace / "data_trial_1_tvae_augmentation_cache_3.11.15_generator_0.bkp").exists()
    assert (workspace / "data_trial_2_tvae_base_cache_3.11.15_generator_0.bkp").exists()
    assert (workspace / "data_trial_2_tvae_augmentation_cache_3.11.15_generator_0.bkp").exists()
    assert not (workspace / "data_trial_0_tvae_base_cache_3.11.15_generator_0.bkp").exists()
    assert not (workspace / "data_trial_0_tvae_augmentation_cache_3.11.15_generator_0.bkp").exists()


def test_partial_hpo_keeps_best_and_latest_generator_checkpoints(tmp_path):
    workspace = tmp_path / "synthcity_workspace"

    def objective(trial):
        path = workspace / f"data_trial_{trial.number}_tvae_cache_3.11.15_generator_0.bkp"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")
        if trial.number == 0:
            return 1.0
        raise optuna.TrialPruned()

    run_study(
        "hpo_tvae",
        objective,
        HPOConfig(n_trials=3, timeout_seconds=None, objective="synthcity_composite"),
        tmp_path / "output",
        seed=0,
        drop_keys=(),
        checkpoint_workspace=workspace,
        checkpoint_plugin="tvae",
    )

    assert (workspace / "data_trial_0_tvae_cache_3.11.15_generator_0.bkp").exists()
    assert (workspace / "data_trial_2_tvae_cache_3.11.15_generator_0.bkp").exists()
    assert not (workspace / "data_trial_1_tvae_cache_3.11.15_generator_0.bkp").exists()


def _real(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "color": rng.choice(["red", "blue", "green"], size=n),
            "target": np.where(x > 0.8, 2, np.where(x > -0.8, 0, 1)),
        }
    )


def test_screens_pass_for_fresh_real_rows():
    train, tuning, fresh = _real(seed=0), _real(seed=1), _real(seed=2)
    violations = screen_violations(
        fresh, train, tuning, "target", ["color"], HPOConstraintsConfig()
    )
    assert all(v <= 0 for v in violations.values()), violations


def test_screens_flag_copies_collapse_and_out_of_range():
    train, tuning = _real(seed=0), _real(seed=1)
    copies = train.sample(100, random_state=0)
    assert exact_match_rate(copies, train) == 1.0
    assert (
        screen_violations(copies, train, tuning, "target", ["color"], HPOConstraintsConfig())[
            "copies"
        ]
        > 0
    )

    collapsed = train.assign(color="red", target=0)
    details: dict = {}
    violations = screen_violations(
        collapsed, train, tuning, "target", ["color"], HPOConstraintsConfig(), details
    )
    assert violations["missing_classes"] == 2
    assert violations["category_coverage"] > 0
    # The dashboard shows each failed screen's value against its limit.
    coverage = details["category_coverage"]
    assert coverage["bound"] == "min" and coverage["value"] == pytest.approx(1 / 3)
    assert coverage["limit"] - coverage["value"] == pytest.approx(violations["category_coverage"])
    assert details["missing_classes"] == {"value": 2.0, "limit": 0.0, "bound": "max"}
    for name in ("copies", "out_of_range"):
        detail = details[name]
        assert detail["value"] - detail["limit"] == pytest.approx(violations[name])

    wild = train.assign(x=train["x"] * 100)
    assert (
        screen_violations(wild, train, tuning, "target", ["color"], HPOConstraintsConfig())[
            "out_of_range"
        ]
        > 0
    )


def test_screens_can_be_turned_off():
    train = _real()
    off = HPOConstraintsConfig(copy_margin=None, min_category_coverage=None, max_out_of_range=None)
    violations = screen_violations(train.assign(target=0), train, train, "target", ["color"], off)
    assert all(v == -1.0 for v in violations.values())


def test_exact_match_ignores_int_float_spelling():
    a = pd.DataFrame({"x": [1, 2], "c": ["a", "b"]})
    b = pd.DataFrame({"x": [1.0, 3.0], "c": ["a", "b"]})
    assert exact_match_rate(a, b) == 0.5


def test_tstr_objective_scores_tuning_and_logs_the_ceiling():
    train, tuning = _real(seed=0), _real(seed=1)
    eval_fn = build_hpo_eval_fn(
        train, tuning, "target", ["color"], ["color"], True, [], HPOConfig(tstr_seeds=2), seed=0
    )
    good = eval_fn(_real(seed=2))
    noise = eval_fn(
        _real(seed=3).assign(target=lambda d: np.random.default_rng(0).permutation(d.target))
    )
    assert good.value == good.attrs["tstr_macro_f1"] > noise.value
    assert 0 < good.attrs["tstr_macro_auprc"] <= 1
    assert good.attrs["trtr_macro_f1"] > 0.8
    assert len(good.constraints) == len(SCREENS)


def test_class_share_gap_screen_fails_a_short_candidate_and_is_only_logged_when_off():
    train, tuning = _real(seed=0), _real(seed=1)
    short = train.drop(train.index[train.target == 2][::2])
    gap = SCREENS.index("class_share_gap")

    def eval_fn(match_prior=True, **constraints):
        cfg = HPOConfig(tstr_seeds=1, constraints=HPOConstraintsConfig(**constraints))
        args = (train, tuning, "target", ["color"], ["color"], True, [], cfg, 0)
        return build_hpo_eval_fn(*args, match_prior=match_prior)

    enforced = eval_fn()
    assert enforced(train).constraints[gap] == pytest.approx(-0.02)
    enforced_short = enforced(short)
    assert enforced_short.constraints[gap] > 0
    # Without class quotas the screen does not apply.
    assert eval_fn(match_prior=False)(short).constraints[gap] == -1.0
    # enforce: false logs the screen but leaves the trial feasible, same score.
    logged = eval_fn(enforce=False)(short)
    assert all(v <= 0 for v in logged.constraints)
    assert logged.attrs["screens"]["class_share_gap"] > 0
    assert logged.attrs["screen_details"]["class_share_gap"]["value"] > 0.02
    assert logged.attrs["screens_enforced"] is False
    assert logged.value == enforced_short.value


def test_trials_stored_before_a_screen_was_added_stay_comparable():
    trial = optuna.trial.create_trial(
        value=0.5, user_attrs={"constraints": [-1.0, -1.0, -1.0, -1.0]}
    )
    assert _trial_constraints(trial) == [-1.0] * 4 + [0.0] * (len(SCREENS) - 4)


def test_auprc_objective_is_a_config_switch():
    train, tuning = _real(seed=0), _real(seed=1)
    cfg = HPOConfig(objective="tstr_macro_auprc", tstr_seeds=1)
    score = build_hpo_eval_fn(train, tuning, "target", ["color"], ["color"], True, [], cfg, 0)(
        _real(seed=2)
    )
    assert score.value == score.attrs["tstr_macro_auprc"]


def test_tstr_objective_needs_a_categorical_target():
    train = _real()
    with pytest.raises(ValueError, match="categorical target"):
        build_hpo_eval_fn(train, train, "target", [], [], False, [], HPOConfig(), 0)


def test_best_params_come_from_feasible_trials_only(tmp_path):
    # Trial 0 scores highest but fails a screen; trial 2 is the best feasible one.
    feasible = [-1.0] * len(SCREENS)
    outcomes = [(0.9, [1.0] + feasible[1:]), (0.5, feasible), (0.7, feasible)]

    def objective(trial):
        trial.suggest_float("p", 0, 1)
        value, constraints = outcomes[trial.number]
        return score_candidate(trial, lambda _: TrialScore(value, constraints), None)

    best = run_study(
        "hpo_x", objective, HPOConfig(n_trials=3, timeout_seconds=None), tmp_path, 0, drop_keys=()
    )
    study = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    assert best == study.trials[2].params
    assert study.trials[0].user_attrs["constraints"][0] == 1.0


def test_crashed_trials_are_failed_and_infeasible_studies_fall_back(tmp_path):
    def objective(trial):
        trial.suggest_float("p", 0, 1)
        if trial.number == 0:
            raise RuntimeError("generator crashed")
        failed_one_screen = [1.0] + [-1.0] * (len(SCREENS) - 1)
        return score_candidate(trial, lambda _: TrialScore(0.5, failed_one_screen), None)

    best = run_study(
        "hpo_y", objective, HPOConfig(n_trials=2, timeout_seconds=None), tmp_path, 0, drop_keys=()
    )
    study = optuna.load_study(study_name="hpo_y", storage=default_storage_url(tmp_path))
    assert study.trials[0].state == optuna.trial.TrialState.FAIL
    # The second trial completed and failed a screen: "none passed" is a result.
    assert study.trials[1].state == optuna.trial.TrialState.COMPLETE
    assert best == {}


def test_per_model_budget_and_zero_trials_skip(tmp_path):
    from synthdata.generation.hpo import model_budget

    cfg = HPOConfig(
        n_trials=5,
        timeout_seconds=100,
        n_trials_per_model={"ctgan": 2, "tvae": 0},
        timeout_seconds_per_model={"ctgan": 7},
        objective="synthcity_composite",
        refit_seeds=0,
    )
    assert model_budget(cfg, "ctgan") == (2, 7)
    assert model_budget(cfg, "rtvae") == (5, 100)

    calls = []

    def objective(trial):
        calls.append(trial.number)
        return trial.suggest_float("p", 0, 1)

    assert run_study("hpo_tvae", objective, cfg, tmp_path, 0) == {}
    assert calls == []
    run_study("hpo_ctgan", objective, cfg, tmp_path, 0)
    assert calls == [0, 1]


def test_median_pruner_stops_weak_trials_and_they_count_towards_the_budget(tmp_path):
    cfg = HPOConfig(
        n_trials=8,
        timeout_seconds=None,
        pruner="median",
        pruner_startup_trials=2,
        pruner_warmup_steps=0,
        objective="tstr_macro_f1",
        refit_seeds=0,
        patience=None,
    )

    def objective(trial):
        x = trial.suggest_float("p", 0, 1)
        # Trials 0-1 learn well; later ones report a flat, lower curve.
        level = 1.0 if trial.number < 2 else 0.1
        for step in range(3):
            trial.report(level * (step + 1), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return level + x * 0

    run_study("hpo_p", objective, cfg, tmp_path, 0)
    study = optuna.load_study(study_name="hpo_p", storage=default_storage_url(tmp_path))
    states = [t.state for t in study.trials]
    assert states.count(optuna.trial.TrialState.PRUNED) == 6
    # Resuming does not rerun pruned trials: the budget is already used.
    run_study("hpo_p", objective, cfg, tmp_path, 0)
    assert (
        len(optuna.load_study(study_name="hpo_p", storage=default_storage_url(tmp_path)).trials)
        == 8
    )


def test_pruner_off_and_removed_cap_keys():
    from synthdata.config import _from_dict, _validate_hpo
    from synthdata.generation.hpo import make_pruner

    assert isinstance(make_pruner(HPOConfig(pruner=None)), optuna.pruners.NopPruner)
    with pytest.raises(ValueError, match="pruner"):
        _validate_hpo(HPOConfig(pruner="hyperband"))
    with pytest.raises(ValueError, match="epoch_ranges"):
        _validate_hpo(HPOConfig(epoch_ranges={"ctgan": [100, 10, 10]}))
    with pytest.raises(ValueError, match="n_trials_per_model"):
        _validate_hpo(HPOConfig(n_trials_per_model={"ctgan": -1}))
    with pytest.raises(ValueError, match="epoch_ranges"):
        _from_dict(HPOConfig, {"n_iter_cap": 100})


def test_best_params_cache_keeps_writes_from_other_instances(tmp_path):
    # Models tuned in parallel processes each hold their own cache object.
    path = tmp_path / "hpo_best_params.json"
    first, second = BestParamsCache(path), BestParamsCache(path)
    first.set("synthcity", "ctgan", {"n_iter": 50})
    second.set("synthcity", "tvae", {"n_iter": 75})
    reread = BestParamsCache(path)
    assert reread.get("synthcity", "ctgan") == {"n_iter": 50}
    assert reread.get("synthcity", "tvae") == {"n_iter": 75}


def _timed_study(tmp_path, monkeypatch, *, limit_hours, reserve, started_ago, trial_seconds):
    """Run a 10-trial study on a fake clock where each trial takes ``trial_seconds``."""
    from synthdata.generation import hpo

    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(hpo.time, "time", lambda: clock["now"])
    monkeypatch.setenv(hpo.STAGE_START_ENV_VAR, str(clock["now"] - started_ago))
    messages = []
    monkeypatch.setattr(hpo.logger, "info", lambda msg, *a: messages.append(msg % a))
    monkeypatch.setattr(hpo.logger, "warning", lambda msg, *a: messages.append(msg % a))

    def objective(trial):
        clock["now"] += trial_seconds
        return float(trial.number)

    cfg = HPOConfig(
        n_trials=10,
        timeout_seconds=None,
        stage_time_limit_hours=limit_hours,
        objective="tstr_macro_f1",
        refit_seeds=0,
        patience=None,
    )
    run_study("hpo_tvae", objective, cfg, tmp_path, seed=0, reserve_seconds=reserve)
    study = optuna.load_study(study_name="hpo_tvae", storage=default_storage_url(tmp_path))
    return len(study.trials), messages


def test_every_finished_trial_is_logged(tmp_path, monkeypatch):
    n, messages = _timed_study(
        tmp_path, monkeypatch, limit_hours=None, reserve=0, started_ago=0, trial_seconds=90
    )
    trial_lines = [m for m in messages if "] trial " in m]
    assert n == 10 and len(trial_lines) == 10
    # Durations come from Optuna's own clock, so only the shape is checked here.
    assert trial_lines[2].startswith("[hpo_tvae] trial 2 tstr_macro_f1=2.0000 after ")
    assert trial_lines[2].endswith(" (3 of 10 done); best 2.0000 (trial 2)")


def test_stage_time_limit_leaves_the_reserve_for_the_final_fits(tmp_path, monkeypatch):
    # 10 h limit, 2 h already used, 3 h reserved: 5 h for 1-hour trials.
    n, messages = _timed_study(
        tmp_path,
        monkeypatch,
        limit_hours=10,
        reserve=3 * 3600,
        started_ago=2 * 3600,
        trial_seconds=3600,
    )
    assert n == 5
    assert any("search stops in 0 min" in m for m in messages)
    assert any("stopping the search at the stage time limit" in m for m in messages)


def test_stage_time_limit_already_used_up_skips_the_search(tmp_path, monkeypatch):
    from synthdata.generation.hpo import SearchIncomplete

    # No trial ran, so there is no tuning result to cache: the search is
    # reported as incomplete and a rerun (with time left) takes it up again.
    with pytest.raises(SearchIncomplete, match="0 of 10 trial.*stopped at its time budget"):
        _timed_study(
            tmp_path, monkeypatch, limit_hours=1, reserve=0, started_ago=2 * 3600, trial_seconds=60
        )
    study = optuna.load_study(study_name="hpo_tvae", storage=default_storage_url(tmp_path))
    assert len(study.trials) == 0


# --- resumed studies do not repeat earlier trials -------------------------------


def _draws(study_name, output_dir) -> list[tuple]:
    study = optuna.load_study(study_name=study_name, storage=default_storage_url(output_dir))
    return [(t.params["x"], t.params["k"]) for t in study.trials]


def _random_objective(trial):
    return trial.suggest_float("x", 0, 1) + trial.suggest_int("k", 1, 100) / 100


def _resume_cfg(n_trials, **overrides):
    defaults = dict(
        n_trials=n_trials,
        timeout_seconds=None,
        objective="synthcity_composite",
        refit_seeds=0,
        patience=None,
        skip_without_headroom=False,
    )
    return HPOConfig(**(defaults | overrides))


def test_a_resumed_study_draws_new_trials_and_is_reproducible(tmp_path):
    # 2026-12 review: the sampler restarted at its seed on resume, so trials
    # 4-7 had exactly the params of trials 0-3.
    for folder in ("a", "b"):
        run_study("hpo_x", _random_objective, _resume_cfg(4), tmp_path / folder, 0)
        run_study("hpo_x", _random_objective, _resume_cfg(8), tmp_path / folder, 0)
    resumed = _draws("hpo_x", tmp_path / "a")
    assert len(resumed) == 8 and len(set(resumed)) == 8
    # The same interruption point gives the same search.
    assert resumed == _draws("hpo_x", tmp_path / "b")

    # An uninterrupted search keeps the stream of the plain seed.
    run_study("hpo_x", _random_objective, _resume_cfg(8), tmp_path / "whole", 0)
    whole = _draws("hpo_x", tmp_path / "whole")
    assert whole[:4] == resumed[:4] and len(set(whole)) == 8


def test_a_twice_resumed_study_still_draws_new_trials(tmp_path):
    for n_trials in (2, 4, 6):
        run_study("hpo_x", _random_objective, _resume_cfg(n_trials), tmp_path, 0)
    draws = _draws("hpo_x", tmp_path)
    assert len(draws) == 6 and len(set(draws)) == 6


def test_a_resumed_search_past_start_up_does_not_reuse_the_first_stream(tmp_path):
    cfg = dict(n_startup_trials=3)
    run_study("hpo_x", _random_objective, _resume_cfg(5, **cfg), tmp_path, 0)
    run_study("hpo_x", _random_objective, _resume_cfg(10, **cfg), tmp_path, 0)
    draws = _draws("hpo_x", tmp_path)
    assert len(draws) == 10 and len(set(draws)) == 10


def test_sampler_seed_is_unchanged_without_earlier_trials_and_new_with_them():
    from synthdata.generation.hpo import make_sampler

    def first_draws(sampler):
        study = optuna.create_study(sampler=sampler)
        return [study.ask().suggest_float("x", 0, 1) for _ in range(3)]

    cfg = HPOConfig()
    for random in (False, True):
        reference = (
            optuna.samplers.RandomSampler(seed=7)
            if random
            else optuna.samplers.TPESampler(seed=7, n_startup_trials=cfg.n_startup_trials)
        )
        fresh = first_draws(make_sampler(cfg, 7, random=random))
        assert fresh == first_draws(reference)
        after_4 = first_draws(make_sampler(cfg, 7, 4, random=random))
        after_5 = first_draws(make_sampler(cfg, 7, 5, random=random))
        assert not set(fresh) & set(after_4) and not set(after_4) & set(after_5)
        assert after_4 == first_draws(make_sampler(cfg, 7, 4, random=random))
        assert not set(after_4) & set(first_draws(make_sampler(cfg, 8, 4, random=random)))


def _auto_objective(fail_calls=()):
    calls = {"n": 0}

    def objective(trial):
        calls["n"] += 1
        x = trial.suggest_float("x", 0, 1)
        trial.suggest_int("k", 1, 100)
        if calls["n"] in fail_calls:
            raise RuntimeError("generator crashed")
        trial.set_user_attr("constraints", [-1.0] * len(SCREENS))
        trial.set_user_attr("tstr_macro_auprc", x)
        trial.set_user_attr("tstr_boot_se", {"macro_auprc": 0.01})
        return x

    return objective


def _auto_cfg(**overrides):
    defaults = dict(
        objective="auto",
        objective_candidates=["tstr_macro_auprc"],
        n_startup_trials=4,
        n_bootstrap=50,
    )
    return _resume_cfg(8, **(defaults | overrides))


_AUTO_HEADROOM = {"tstr_macro_auprc": {"z": 5.0}}


def test_a_failed_start_up_trial_is_not_replaced_by_a_repeat(tmp_path):
    # With objective: auto the start-up trials run in a probe study with a
    # random sampler of the same seed. Two of them fail, so the main study's
    # TPE sampler is still two trials short of its start-up count and draws
    # at random: before the fix, the probe's first two draws again.
    objective = _auto_objective(fail_calls=(2, 3))
    run_study("hpo_x", objective, _auto_cfg(), tmp_path, 0, headroom=_AUTO_HEADROOM)
    draws = _draws("hpo_x", tmp_path)
    assert len(draws) == 8 and len(set(draws)) == 8
    assert draws[:4] == _draws("hpo_x_probe", tmp_path)


def test_auto_search_without_failures_keeps_the_plain_seed_stream(tmp_path):
    # No start-up trial failed: the main study's sampler keeps the config
    # seed, as before the fix (results of such runs do not change).
    run_study("hpo_x", _auto_objective(), _auto_cfg(), tmp_path, 0, headroom=_AUTO_HEADROOM)
    draws = _draws("hpo_x", tmp_path)
    assert len(set(draws)) == 8

    # Reference: plain Optuna, a TPE sampler seeded with the config seed on
    # a study that holds the four start-up trials.
    from synthdata.generation.hpo import make_sampler

    source = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    reference = optuna.create_study(direction="maximize", sampler=make_sampler(_auto_cfg(), 0))
    for trial in source.trials[:4]:
        reference.add_trial(trial)
    reference.optimize(_auto_objective(), n_trials=4)
    assert [(t.params["x"], t.params["k"]) for t in reference.trials] == draws


def test_an_interrupted_probe_resumes_with_new_start_up_trials(tmp_path):
    # Interrupted during start-up: only the probe study has trials.
    from synthdata.generation.hpo import create_study

    probe = create_study("hpo_x_probe", _auto_cfg(), tmp_path, 0, random=True)
    probe.optimize(_auto_objective(), n_trials=2)
    run_study("hpo_x", _auto_objective(), _auto_cfg(), tmp_path, 0, headroom=_AUTO_HEADROOM)
    draws = _draws("hpo_x", tmp_path)
    assert len(draws) == 8 and len(set(draws)) == 8


def test_a_resumed_probe_and_the_main_study_do_not_share_a_stream(tmp_path):
    # The probe is killed in its last start-up trial (left RUNNING) after one
    # trial failed. Resumed, it holds four trials; the main study then also
    # holds four (three counted by TPE), so both samplers are seeded for the
    # same count and must still differ.
    from synthdata.generation.hpo import create_study

    probe = create_study("hpo_x_probe", _auto_cfg(), tmp_path, 0, random=True)
    probe.optimize(_auto_objective(fail_calls=(2,)), n_trials=3, catch=(RuntimeError,))
    killed = probe.ask()
    killed.suggest_float("x", 0, 1)
    killed.suggest_int("k", 1, 100)

    run_study("hpo_x", _auto_objective(), _auto_cfg(), tmp_path, 0, headroom=_AUTO_HEADROOM)
    draws = _draws("hpo_x", tmp_path)
    assert len(draws) == 8 and len(set(draws)) == 8


def test_copied_start_up_trials_carry_constraint_values_for_tpe(tmp_path):
    # Optuna's constrained TPE reads a trial's constraint values from a system
    # attribute that only a sampler with constraints_func writes. The probe's
    # random sampler does not, so the copies had none and TPE ranked every
    # start-up trial, whatever its score, below any main-study trial.
    import warnings

    from optuna.samplers._base import _CONSTRAINTS_KEY

    from synthdata.generation.hpo import OPTUNA_CONSTRAINTS_KEY

    assert OPTUNA_CONSTRAINTS_KEY == _CONSTRAINTS_KEY
    objective = _auto_objective(fail_calls=(2,))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_study("hpo_x", objective, _auto_cfg(), tmp_path, 0, headroom=_AUTO_HEADROOM)
    assert not [w for w in caught if "constraint values" in str(w.message)]

    study = optuna.load_study(study_name="hpo_x", storage=default_storage_url(tmp_path))
    copied, native = study.trials[:4], study.trials[4:]
    assert [t.state.name for t in copied] == ["COMPLETE", "FAIL", "COMPLETE", "COMPLETE"]
    for trial in copied:
        if trial.state == optuna.trial.TrialState.FAIL:
            assert _CONSTRAINTS_KEY not in trial.system_attrs
        else:
            assert trial.system_attrs[_CONSTRAINTS_KEY] == _trial_constraints(trial)
    # The same form Optuna stores for a trial the constrained sampler ran.
    assert all(t.system_attrs[_CONSTRAINTS_KEY] == _trial_constraints(t) for t in native)


def test_only_a_search_that_continues_a_stored_study_logs_the_new_stream(tmp_path, caplog):
    import logging

    caplog.set_level(logging.INFO)
    run_study("hpo_x", _random_objective, _resume_cfg(2), tmp_path, 0)
    assert "continuing a study" not in caplog.text
    # Reopened only to read the best trial: nothing is drawn.
    run_study("hpo_x", _random_objective, _resume_cfg(2), tmp_path, 0)
    assert "continuing a study" not in caplog.text
    run_study("hpo_x", _random_objective, _resume_cfg(4), tmp_path, 0)
    assert "continuing a study that holds 2 trial(s)" in caplog.text
