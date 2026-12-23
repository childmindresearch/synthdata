"""Unit tests for synthdata.generation.synthcity_backend's HPO search space."""

import optuna
import pytest

from synthdata.generation.synthcity_backend import (
    HPO_FIXED_PARAMS,
    HPO_PARAM_RANGES,
    _SearchSpaceTrial,
    get_plugin_class,
)

pytestmark = pytest.mark.unit


def _sampled(name: str, n_trials: int) -> list[dict]:
    plugin_cls = get_plugin_class(name)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    sampled = []

    def objective(trial):
        sampled.append(
            plugin_cls.sample_hyperparameters_optuna(
                _SearchSpaceTrial(
                    trial,
                    fixed=HPO_FIXED_PARAMS.get(name),
                    ranges=HPO_PARAM_RANGES.get(name),
                )
            )
        )
        return 0.0

    study.optimize(objective, n_trials=n_trials)
    return sampled


def test_arf_search_holds_delta_at_zero_and_fits():
    """synthcity searches ARF's delta over 0-50; arfpy rejects anything above 0.5."""
    pytest.importorskip("arfpy")
    import numpy as np
    import pandas as pd

    from synthdata.generation.synthcity_backend import fit_generate, make_loader

    sampled = _sampled("arf", 20)
    assert {params["delta"] for params in sampled} == {0}
    assert {params["early_stop"] for params in sampled} == {True}
    trees = {params["num_trees"] for params in sampled}
    assert len(trees) > 1 and trees <= {10, 20, 30, 40, 50}

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60), "c": rng.integers(0, 3, 60)})
    df["y"] = (df["x"] > 0).astype(int)
    params = sampled[0] | {"num_trees": 10, "max_iters": 1, "verbose": False}
    loader = make_loader(df, "y", [])
    syn = fit_generate("arf", params, loader, 30, random_state=1, discrete_columns=["c", "y"])
    assert syn.shape == (30, 3)
    # A declared-continuous column with few distinct values stays continuous.
    syn = fit_generate("arf", params, loader, 30, random_state=1, discrete_columns=["y"])
    assert syn.shape == (30, 3)


def test_pategan_search_holds_gan_epochs_per_round():
    pytest.importorskip("synthcity.plugins")
    sampled = _sampled("pategan", 10)
    assert {params["generator_n_iter"] for params in sampled} == {10}


def test_ranges_narrow_an_integer_search():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    values = set()
    for _ in range(20):
        proxy = _SearchSpaceTrial(study.ask(), ranges={"k": (10, 30, 10)})
        values.add(proxy.suggest_int("k", 10, 100, 10))
    assert values <= {10, 20, 30} and len(values) > 1


def test_fixed_params_skip_the_search():
    study = optuna.create_study()
    proxy = _SearchSpaceTrial(study.ask(), fixed={"d": 0, "k": "a"})
    assert proxy.suggest_int("d", 0, 50, 2) == 0
    assert proxy.suggest_categorical("k", ["a", "b"]) == "a"
    assert proxy.params == {}


def test_other_trial_attributes_pass_through():
    study = optuna.create_study()
    trial = study.ask()
    proxy = _SearchSpaceTrial(trial)
    assert proxy.number == trial.number
    assert proxy.suggest_categorical("x", ["a"]) == "a"
    assert proxy.suggest_int("n", 1, 1) == 1


def test_epoch_range_replaces_the_n_iter_range():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    values = []
    for _ in range(20):
        proxy = _SearchSpaceTrial(study.ask(), epochs=(5, 15, 5))
        values.append(proxy.suggest_int("n_iter", 100, 1000, 100))
        assert proxy.suggest_int("other", 100, 100, 100) == 100
    assert set(values) <= {5, 10, 15} and len(set(values)) > 1


def _objective_params(name: str, hpo_cfg) -> dict:
    """Params one trial of ``name``'s objective passes to fit_generate."""
    from unittest import mock

    from synthdata.generation import synthcity_backend as sc

    captured = {}

    def fake_fit(name, params, *args, **kwargs):
        captured.update(params)
        return "synthetic"

    objective = sc.build_synthcity_objective(
        name, None, hpo_cfg, 0, lambda df: None, 10, device="cpu", discrete_columns=[]
    )
    trial = optuna.create_study().ask()
    with (
        mock.patch.object(sc, "fit_generate", fake_fit),
        mock.patch.object(sc, "score_candidate", lambda *a: 0.0),
    ):
        objective(trial)
    return captured | {"_trial_params": trial.params}


@pytest.mark.parametrize(
    ("name", "low", "high"), [("ctgan", 100, 1000), ("tvae", 100, 500), ("adsgan", 100, 1000)]
)
def test_epochs_are_searched_not_capped(name, low, high):
    pytest.importorskip("synthcity.plugins")
    from synthdata.config import HPOConfig

    params = _objective_params(name, HPOConfig(pruner=None))
    assert low <= params["n_iter"] <= high
    # The searched value is the stored trial param, so the final fit reuses it.
    assert params["_trial_params"]["n_iter"] == params["n_iter"]
    assert "patience_metric" not in params


def test_config_epoch_range_and_pruning_metric():
    pytest.importorskip("synthcity.plugins")
    from synthdata.config import HPOConfig

    params = _objective_params(
        "ctgan", HPOConfig(epoch_ranges={"ctgan": [2, 4, 1]}, pruner="median")
    )
    assert 2 <= params["n_iter"] <= 4
    assert type(params["patience_metric"]).__name__ == "PruningPatienceMetric"


def test_pruning_metric_reports_and_prunes():
    pytest.importorskip("synthcity.plugins")
    from unittest import mock

    from synthcity.metrics.weighted_metrics import WeightedMetrics

    from synthdata.generation.synthcity_backend import _pruning_patience_metric_class

    trial = mock.Mock()
    trial.should_prune.side_effect = [False, True]
    metric = _pruning_patience_metric_class()(trial)
    with mock.patch.object(WeightedMetrics, "evaluate", return_value=0.7):
        assert metric.evaluate(None, None) == 0.7
        with pytest.raises(optuna.TrialPruned):
            metric.evaluate(None, None)
    # detection is "lower is better"; Optuna gets it negated (higher is better).
    trial.report.assert_has_calls([mock.call(-0.7, 1), mock.call(-0.7, 2)])


def test_plugin_accepts_follows_kwargs_to_the_base_plugin():
    from synthdata.generation.synthcity_backend import plugin_accepts

    assert plugin_accepts("marginal_distributions", "workspace")
    assert not plugin_accepts("marginal_distributions", "n_iter")


def test_fit_generate_seeds_training_not_only_sampling(mocker):
    from synthcity.plugins import Plugins

    from synthdata.generation import synthcity_backend as sc

    get = mocker.patch.object(Plugins, "get")
    sc.fit_generate("ctgan", {}, mocker.Mock(), 5, random_state=11, discrete_columns=[])
    _, kwargs = get.call_args
    assert kwargs["random_state"] == 11


def test_fit_generate_conditions_ddpm_on_a_categorical_target(mocker):
    from synthcity.plugins import Plugins

    from synthdata.generation import synthcity_backend as sc

    get = mocker.patch.object(Plugins, "get")
    sc.fit_generate("ddpm", {}, mocker.Mock(), 5, classification=True, discrete_columns=[])
    assert get.call_args.kwargs["is_classification"] is True
    sc.fit_generate("ddpm", {}, mocker.Mock(), 5, discrete_columns=[])
    assert "is_classification" not in get.call_args.kwargs
    # Plugins without the argument never receive it.
    sc.fit_generate("ctgan", {}, mocker.Mock(), 5, classification=True, discrete_columns=[])
    assert "is_classification" not in get.call_args.kwargs


def test_fit_generate_uses_the_declared_column_types(mocker):
    """synthcity sees the schema's types, not its own distinct-value guess."""
    import pandas as pd
    from synthcity.plugins import Plugins
    from synthcity.utils.dataframe import discrete_columns

    from synthdata.generation import synthcity_backend as sc

    df = pd.DataFrame({"few": [0.5, 1.5] * 10, "code": range(20), "y": [0, 1] * 10})
    seen = {}

    def fit(loader):
        seen["discrete"] = discrete_columns(df)

    model = mocker.Mock()
    model.fit.side_effect = fit
    mocker.patch.object(Plugins, "get", return_value=model)
    sc.fit_generate("ctgan", {}, mocker.Mock(), 5, discrete_columns=["code", "y"])
    assert seen["discrete"] == ["code", "y"]
    # Outside the call synthcity falls back to its own guess.
    assert discrete_columns(df) == ["few", "y"]


def test_ddpm_searches_the_reference_mlp_size():
    pytest.importorskip("synthcity.plugins")
    from synthcity.plugins import Plugins

    from synthdata.generation.synthcity_backend import get_plugin_class

    names = {d.name for d in get_plugin_class("ddpm").hyperparameter_space()}
    assert {"n_layers_hidden", "n_units_hidden"} <= names
    plugin = Plugins().get("ddpm", n_layers_hidden=4, n_units_hidden=512, n_iter=1)
    assert plugin.model.model_params == {
        "n_layers_hidden": 4,
        "n_units_hidden": 512,
        "dropout": 0.0,
    }


@pytest.mark.parametrize(
    "levels",
    [
        [3 * i + 1 for i in range(20)],  # codes with gaps
        list(range(1, 21)),  # no gap, but not starting at 0
        [i / 2 for i in range(21)],  # half steps: rounded down to codes no row has
        list(range(-5, 15)),
        [f"code_{i}" for i in range(20)],
    ],
    ids=["gaps", "from_one", "half_steps", "negative", "text"],
)
def test_ddpm_takes_any_category_codes(levels):
    """synthcity label-encodes text, but leaves whole-number codes of 15+ values as they are."""
    pytest.importorskip("synthcity.plugins")
    import numpy as np
    import pandas as pd

    from synthdata.generation.synthcity_backend import fit_generate, make_loader

    rng = np.random.default_rng(0)
    code = [*levels, *rng.choice(levels, 200 - len(levels))]
    df = pd.DataFrame({"x": rng.normal(size=200), "code": code, "y": rng.integers(0, 2, 200)})
    params = {"n_iter": 2, "num_timesteps": 10, "n_layers_hidden": 2, "n_units_hidden": 16}
    syn = fit_generate(
        "ddpm",
        params,
        make_loader(df, "y", []),
        100,
        random_state=1,
        device="cpu",
        classification=True,
        discrete_columns=["code", "y"],
    )
    assert len(syn) == 100
    assert set(syn["code"]) <= set(levels)
    assert syn["code"].nunique() > 1
    assert syn["code"].dtype == df["code"].dtype


def test_ddpm_builds_its_network_for_the_device_asked_for(mocker):
    """synthcity's MLP moves its input to the GPU, if there is one, unless told the device.

    With ``device: cpu`` on a machine with a GPU, DDPM stopped for that reason.
    CI has no GPU, so this checks that the device is passed on.
    """
    pytest.importorskip("synthcity.plugins")
    import torch
    from synthcity.plugins.core.models.tabular_ddpm import modules
    from synthcity.plugins.core.models.tabular_ddpm.gaussian_multinomial_diffsuion import (
        GaussianMultinomialDiffusion,
    )

    built = mocker.spy(modules, "get_model")
    GaussianMultinomialDiffusion(
        num_numerical_features=2,
        num_categorical_features=(3,),
        model_type="mlp",
        model_params={"n_layers_hidden": 2, "n_units_hidden": 16, "dropout": 0.0},
        num_timesteps=10,
        device=torch.device("cpu"),
    )
    assert built.call_args.args[1]["device"] == torch.device("cpu")


def test_ddpm_slice_normalizer_keeps_small_slices_finite():
    """TabDDPM's per-feature log-normalizer must not cancel to -inf with many features."""
    import torch
    from synthcity.plugins.core.models.tabular_ddpm.utils import sliced_logsumexp

    x = torch.zeros(1, 2000)
    x[:, -2:] = -30.0  # the last feature's two classes are far below the running total
    slices = torch.arange(0, 2001, 2)
    out = sliced_logsumexp(x, slices)
    expected = torch.cat(
        [
            torch.logsumexp(x[:, a:b], 1, keepdim=True).expand(-1, b - a)
            for a, b in zip(slices[:-1], slices[1:], strict=True)
        ],
        dim=1,
    )
    assert torch.isfinite(out).all()
    assert torch.allclose(out, expected, atol=1e-5)


def test_untuned_params_cap_training_length_at_the_searched_top():
    pytest.importorskip("synthcity.plugins")
    from synthdata.config import HPOConfig
    from synthdata.generation.synthcity_backend import untuned_params

    cfg = HPOConfig(epoch_ranges={"ctgan": [25, 150, 25], "ddpm": [100, 1000, 100]})
    assert untuned_params("ctgan", cfg) == {"n_iter": 150}
    assert untuned_params("adsgan", cfg) == {"n_iter": 1000}  # EPOCH_RANGE_DEFAULTS
    assert untuned_params("ddpm", cfg) == {}  # library default is not longer
    # Not listed: the library's own searched range caps them (0.57.0). Before,
    # they trained for the library default: 1000 epochs where the search stops
    # at 500, and 10 adversarial rounds where it stops at 5.
    assert untuned_params("tvae", cfg) == {"n_iter": 500}
    assert untuned_params("rtvae", cfg) == {"n_iter": 500}
    assert untuned_params("arf", cfg) == {"max_iters": 5}


ALL_MODELS = ["ctgan", "tvae", "rtvae", "adsgan", "pategan", "ddpm", "arf"]


def _length_of(name, params):
    """Training length a fit of ``name`` with ``params`` gets (the plugin default if unset)."""
    import inspect

    from synthdata.generation.synthcity_backend import length_param

    default = inspect.signature(get_plugin_class(name).__init__).parameters[length_param(name)]
    return params.get(length_param(name), default.default)


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("name", ALL_MODELS)
def test_no_fit_trains_longer_than_the_range(name, configured, tmp_path):
    """The rule itself, for every model: one limit for the untuned, searched and tuned fit."""
    pytest.importorskip("synthcity.plugins")
    from synthdata.generation.synthcity_backend import (
        default_trial_params,
        length_param,
        length_range,
        untuned_params,
    )

    cfg = _held_cfg(epoch_ranges={name: [1, 4, 1]} if configured else {})
    bounds = length_range(name, cfg)
    assert bounds is not None
    low, high, step = bounds
    if configured:
        assert (low, high, step) == (1, 4, 1)
    untuned = _length_of(name, untuned_params(name, cfg))
    assert untuned <= high
    best, fitted = _search(name, cfg, tmp_path)
    assert all(low <= params[length_param(name)] <= high for params in fitted)
    assert low <= _length_of(name, best) <= high
    # The trial meant to be the untuned model has its training length too.
    if (untuned - low) % step == 0:
        assert default_trial_params(name, cfg)[length_param(name)] == untuned


def test_epoch_range_models_are_the_plugins_with_a_training_length():
    pytest.importorskip("synthcity.plugins")
    from synthdata.config import EPOCH_RANGE_MODELS
    from synthdata.generation.synthcity_backend import length_param

    assert set(ALL_MODELS) == set(EPOCH_RANGE_MODELS)
    assert all(length_param(name) for name in ALL_MODELS)


def test_best_params_from_a_file_are_held_to_the_configured_top():
    pytest.importorskip("synthcity.plugins")
    from synthdata.config import HPOConfig
    from synthdata.generation.synthcity_backend import cap_length

    cfg = HPOConfig(epoch_ranges={"ctgan": [25, 150, 25]})
    assert cap_length("ctgan", {"n_iter": 400, "lr": 0.1}, cfg) == {"n_iter": 150, "lr": 0.1}
    assert cap_length("ctgan", {"n_iter": 100}, cfg) == {"n_iter": 100}
    # The config sets no limit for tvae: the file it points to is used as it is.
    assert cap_length("tvae", {"n_iter": 900}, cfg) == {"n_iter": 900}


def test_arf_samples_stay_in_range_on_wide_data():
    """Edge leaves are bounded by the training range, so strict sampling keeps rows."""
    pytest.importorskip("arfpy")
    import numpy as np
    import pandas as pd

    from synthdata.generation.synthcity_backend import fit_generate, make_loader

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.gamma(2, size=(300, 40)), columns=[f"c{i}" for i in range(40)])
    df["y"] = rng.integers(0, 2, 300)
    params = {"num_trees": 10, "verbose": False, "sampling_patience": 3}
    syn = fit_generate("arf", params, make_loader(df, "y", []), 200, 1, discrete_columns=["y"])
    assert len(syn) == 200
    features = df.columns.drop("y")
    assert (syn[features] >= df[features].min()).all().all()
    assert (syn[features] <= df[features].max()).all().all()


def test_large_draws_are_chunked_with_their_own_seeds(monkeypatch):
    import numpy as np
    import pandas as pd

    from synthdata.generation import synthcity_backend as sc

    monkeypatch.setattr(sc, "CHUNK_ROWS", 4)
    calls = []

    def generate(count, seed, cond):
        calls.append((count, seed, None if cond is None else list(cond)))
        return pd.DataFrame({"x": np.arange(count)})

    # Up to one chunk: a single call with the draw's own seed, as before.
    assert len(sc.generate_in_chunks(generate, 3, 7)) == 3
    assert calls == [(3, 7, None)]
    calls.clear()
    out = sc.generate_in_chunks(generate, 10, 7, cond=np.arange(10))
    assert len(out) == 10 and list(out.index) == list(range(10))
    assert [c[0] for c in calls] == [4, 4, 2]
    assert calls[0][1] == 7 and len({c[1] for c in calls}) == 3
    assert [c[2] for c in calls] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_out_of_memory_chunk_is_retried_with_the_same_seed(monkeypatch):
    import pandas as pd

    from synthdata.generation import synthcity_backend as sc

    monkeypatch.setattr(sc, "OOM_WAIT_SECONDS", 0)
    seeds = []

    def generate(count, seed, cond):
        seeds.append(seed)
        if len(seeds) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.42 GiB")
        return pd.DataFrame({"x": range(count)})

    assert len(sc.generate_in_chunks(generate, 3, 5)) == 3
    assert seeds == [5, 5]


def test_fit_out_of_memory_is_retried_on_the_gpu_only(mocker, monkeypatch):
    from synthcity.plugins import Plugins

    from synthdata import gpu_slots
    from synthdata.generation import synthcity_backend as sc

    monkeypatch.setattr(sc, "OOM_WAIT_SECONDS", 0)
    noted = mocker.patch.object(gpu_slots, "note_oom")
    get = mocker.patch.object(Plugins, "get")
    get.return_value.fit.side_effect = [RuntimeError("CUDA out of memory"), None]
    sc.fit_generate("ctgan", {}, mocker.Mock(), 5, device="cuda", discrete_columns=[])
    assert get.call_count == 2 and noted.call_count == 1
    # On the CPU (or for another error) the error is raised at once.
    get.reset_mock()
    get.return_value.fit.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError):
        sc.fit_generate("ctgan", {}, mocker.Mock(), 5, discrete_columns=[])
    assert get.call_count == 1


# --- held hyperparameters reach the final fit -----------------------------------

#: Keys the objective adds per fit; not hyperparameters of the tuned model.
_RUNTIME_KEYS = ("random_state", "device", "patience_metric")


def _search(name: str, hpo_cfg, tmp_path) -> tuple[dict, list[dict]]:
    """Run ``name``'s real objective through run_study with the fit replaced.

    Returns the best params and, per trial, the params fit_generate received.
    """
    from unittest import mock

    from synthdata.generation import synthcity_backend as sc
    from synthdata.generation.hpo import run_study

    fitted = []

    def fake_fit(name, params, *args, **kwargs):
        fitted.append({k: v for k, v in params.items() if k not in _RUNTIME_KEYS})
        return "synthetic"

    def fake_score(trial, eval_fn, synthetic):
        return float(trial.number)

    objective = sc.build_synthcity_objective(
        name, None, hpo_cfg, 0, lambda df: None, 10, device="cpu", discrete_columns=[]
    )
    with (
        mock.patch.object(sc, "fit_generate", fake_fit),
        mock.patch.object(sc, "score_candidate", fake_score),
    ):
        best = run_study(
            f"hpo_{name}", objective, hpo_cfg, tmp_path, 0, default_params=None, model=name
        )
    return best, fitted


def _held_cfg(**kwargs):
    from synthdata.config import HPOConfig

    return HPOConfig(
        n_trials=3,
        timeout_seconds=None,
        objective="synthcity_composite",
        pruner=None,
        skip_without_headroom=False,
        **kwargs,
    )


@pytest.mark.parametrize("name", ["ctgan", "adsgan", "rtvae", "tvae"])
def test_search_params_hold_the_capped_epochs_and_the_final_fit_gets_them(name, tmp_path):
    # Review finding F3: with hpo.search_params the unsearched n_iter was held
    # at the capped length during the search but left out of the best params,
    # so the tuned model trained for the plugin's default (ctgan 2000 epochs).
    pytest.importorskip("synthcity.plugins")
    import inspect

    from synthdata.generation.hpo import HELD_PARAMS_ATTR, default_storage_url

    cfg = _held_cfg(search_params={name: ["lr"]}, epoch_ranges={name: [25, 150, 25]})
    best, fitted = _search(name, cfg, tmp_path)

    plugin_default = inspect.signature(get_plugin_class(name).__init__).parameters["n_iter"]
    assert plugin_default.default > 150
    assert {params["n_iter"] for params in fitted} == {150}
    assert best["n_iter"] == 150
    study = optuna.load_study(study_name=f"hpo_{name}", storage=default_storage_url(tmp_path))
    for trial in study.trials:
        assert set(trial.params) == {"lr"}
        assert trial.user_attrs[HELD_PARAMS_ATTR]["n_iter"] == 150
    # Minimized objective valued by trial number: trial 0 is the best.
    assert best == fitted[0]


@pytest.mark.parametrize(
    ("name", "search_params"),
    [
        ("ctgan", {}),
        ("tvae", {}),
        ("adsgan", {}),
        ("rtvae", {}),
        ("arf", {}),
        ("pategan", {}),
        ("ddpm", {}),
        ("ctgan", {"ctgan": []}),
        ("arf", {"arf": ["num_trees"]}),
        ("pategan", {"pategan": ["lr", "n_iter"]}),
    ],
)
def test_best_params_are_what_the_best_trial_was_fitted_with(name, search_params, tmp_path):
    pytest.importorskip("synthcity.plugins")
    best, fitted = _search(name, _held_cfg(search_params=search_params), tmp_path)
    assert best == fitted[0]
    for key, value in HPO_FIXED_PARAMS.get(name, {}).items():
        assert best[key] == value


def test_held_params_survive_the_refit_of_the_top_trials(tmp_path):
    # The refits go through a FixedTrial of trial.params; held values must be
    # the same there, and the chosen trial still returns them.
    pytest.importorskip("synthcity.plugins")
    cfg = _held_cfg(search_params={"ctgan": ["lr"]}, epoch_ranges={"ctgan": [25, 150, 25]})
    cfg.refit_top_k, cfg.refit_seeds = 2, 1
    best, fitted = _search("ctgan", cfg, tmp_path)
    assert len(fitted) == 3 + 2
    assert {params["n_iter"] for params in fitted} == {150}
    assert best["n_iter"] == 150 and set(best) == set(fitted[0])


def test_the_proxy_collects_only_the_held_values_it_returned():
    study = optuna.create_study()
    proxy = _SearchSpaceTrial(
        study.ask(), fixed={"d": 0}, searched={"lr"}, defaults={"k": "a", "lr": 0.1, "unused": 1}
    )
    assert proxy.held == {}
    assert proxy.suggest_int("d", 0, 50, 2) == 0
    assert proxy.suggest_categorical("k", ["a", "b"]) == "a"
    assert 0.0 <= proxy.suggest_float("lr", 0.0, 1.0) <= 1.0
    assert proxy.held == {"d": 0, "k": "a"}
    assert set(proxy.params) == {"lr"}
