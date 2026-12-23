"""Unit tests for generation pipeline schema wiring."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthdata.generation.class_quota import class_quotas
from synthdata.generation.pipeline import generation_units, run_generation
from synthdata.generation.registry import restrict_to

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _no_tabpfn_weights(mocker):
    """Selecting TabPFN weights imports tabpfn, which CI does not install."""
    return mocker.patch("synthdata.generation.tabpfn_backend.set_model_version")


def _configure_tabpfn_only(cfg):
    cfg.generation.synthcity.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.tabpfn.enabled = True
    cfg.generation.tabpfn.variants = ["custom"]
    cfg.generation.tabpfn.data_variants = ["raw"]
    cfg.generation.match_class_prior = False


def _set_schema(dataset, *, target_kind):
    dataset.variable_schema = {
        column: {
            "kind": (
                target_kind
                if column == "target"
                else "categorical"
                if column == "smoker"
                else "continuous"
            ),
            "ordinal_order": None,
        }
        for column in dataset.feature_columns + [dataset.target_column]
    }
    dataset.nominal_columns = ["smoker"]
    dataset.ordinal_columns = []


def test_tabpfn_generation_forwards_schema_derived_feature_roles(make_config, make_dataset, mocker):
    cfg = make_config()
    _configure_tabpfn_only(cfg)
    dataset = make_dataset(nominal_columns=["smoker"])
    _set_schema(dataset, target_kind="categorical")
    generated = dataset.train_df.copy()
    mock_generate = mocker.patch(
        "synthdata.generation.tabpfn_backend.generate_tabpfn_custom",
        return_value=(generated, None),
    )

    result = run_generation(cfg, dataset)

    mock_generate.assert_called_once()
    arguments, keyword_arguments = mock_generate.call_args
    assert arguments[1] == ["smoker"]
    assert "group" not in arguments[1]
    assert arguments[2] == "target"
    assert arguments[3] == len(dataset.train_df)  # n_samples: null matches train
    assert keyword_arguments["target_is_categorical"] is True
    assert keyword_arguments["variable_schema_fingerprint"] is None
    assert result["tabpfn_custom_raw__rep1"].equals(generated)


def test_continuous_target_fails_before_tabpfn_cache_lookup(make_config, make_dataset, mocker):
    cfg = make_config()
    _configure_tabpfn_only(cfg)
    dataset = make_dataset()
    _set_schema(dataset, target_kind="continuous")

    output_path = Path(cfg.generation.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    cached_path = output_path / "tabpfn_custom_raw__rep1.csv"
    cached_contents = "cached,target\n1,0\n"
    cached_path.write_text(cached_contents)
    mock_generate = mocker.patch("synthdata.generation.tabpfn_backend.generate_tabpfn_custom")

    with pytest.raises(ValueError, match="target column 'target'.*continuous"):
        run_generation(cfg, dataset)

    mock_generate.assert_not_called()
    assert cached_path.read_text() == cached_contents


def test_each_replicate_is_built_with_its_own_seed(make_config, make_dataset, mocker):
    cfg = make_config()
    cfg.generation.tabpfn.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.synthcity.names = ["ctgan"]
    cfg.generation.n_replicates = 3
    cfg.generation.match_class_prior = False
    dataset = make_dataset()
    dataset.train_imputed_df = dataset.train_df
    mocker.patch("synthdata.generation.synthcity_backend.make_loader")
    mock_fit = mocker.patch(
        "synthdata.generation.synthcity_backend.fit_generate",
        side_effect=lambda *args, **kwargs: dataset.train_df.assign(seed=args[4]),
    )

    result = run_generation(cfg, dataset)

    assert sorted(result) == ["ctgan__rep1", "ctgan__rep2", "ctgan__rep3"]
    assert [call.args[4] for call in mock_fit.call_args_list] == [
        cfg.seed,
        cfg.seed + 1,
        cfg.seed + 2,
    ]
    assert result["ctgan__rep3"]["seed"].eq(cfg.seed + 2).all()
    output_dir = Path(cfg.generation.output_dir)
    assert (output_dir / "ctgan__rep1.csv").exists()


def test_generated_numbers_get_the_train_decimals_and_range(make_config, make_dataset, mocker):
    cfg = make_config()
    cfg.generation.tabpfn.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.synthcity.names = ["arf"]
    cfg.generation.match_class_prior = False
    dataset = make_dataset(nominal_columns=["smoker"])
    dataset.train_imputed_df = dataset.train_df.fillna(dataset.train_df.median(numeric_only=True))
    generated = dataset.train_imputed_df.copy()
    generated["age"] = generated["age"] + 0.4  # whole numbers in train
    generated["group"] = generated["group"].astype(float)
    generated.loc[generated.index[0], "group"] = 7.6  # above the train max of 2
    mocker.patch("synthdata.generation.synthcity_backend.make_loader")
    mocker.patch("synthdata.generation.synthcity_backend.fit_generate", return_value=generated)

    result = run_generation(cfg, dataset)["arf__rep1"]

    train = dataset.train_imputed_df
    assert (result["age"] % 1 == 0).all()
    assert result["age"].between(train["age"].min(), train["age"].max()).all()
    assert result["group"].iloc[0] == train["group"].max()
    assert result["group"].dtype == train["group"].dtype
    assert result["smoker"].equals(generated["smoker"])
    saved = pd.read_csv(Path(cfg.generation.output_dir) / "arf__rep1.csv")
    assert (saved["age"] % 1 == 0).all()


def test_synthcity_models_are_drawn_to_the_train_class_shares(make_config, make_dataset, mocker):
    from synthdata.generation.class_quota import ClassSamplingReport

    cfg = make_config()
    cfg.generation.tabpfn.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.synthcity.names = ["ctgan"]
    dataset = make_dataset()
    dataset.train_imputed_df = dataset.train_df
    generated = dataset.train_df.copy()
    generated.attrs["class_sampling"] = ClassSamplingReport(
        "rejection", {0: 3, 1: 2}, {0: 3, 1: 1}, {0: 0.9, 1: 0.1}, 4
    )
    mocker.patch("synthdata.generation.synthcity_backend.make_loader")
    fit = mocker.patch(
        "synthdata.generation.synthcity_backend.fit_generate", return_value=generated
    )

    run_generation(cfg, dataset)

    expected = dataset.train_df[dataset.target_column].value_counts(normalize=True)
    pd.testing.assert_series_equal(fit.call_args.kwargs["class_prior"], expected)
    record = pd.read_csv(Path(cfg.generation.output_dir) / "diagnostics" / "class_sampling.csv")
    assert record[["model", "class", "quota", "filled", "rounds"]].values.tolist() == [
        ["ctgan__rep1", 0, 3, 3, 4],
        ["ctgan__rep1", 1, 2, 1, 4],
    ]


def test_tabpfn_keeps_its_first_batch_without_refitting_for_short_classes(
    make_config, make_dataset, mocker
):
    cfg = make_config()
    _configure_tabpfn_only(cfg)
    cfg.generation.match_class_prior = True
    cfg.generation.n_samples = 100
    dataset = make_dataset()
    _set_schema(dataset, target_kind="categorical")
    target = dataset.target_column
    calls = iter(range(100))
    counts = []

    def generate(train_df, categorical_columns, target_column, n_samples, **kwargs):
        # A generator that makes class 1 only 10% of the time.
        counts.append(n_samples)
        rng = np.random.default_rng(next(calls))
        frame = pd.DataFrame(
            {c: rng.normal(size=n_samples) for c in dataset.feature_columns}
        ).assign(**{target: (rng.random(n_samples) < 0.1).astype(int)})
        return frame, None

    mocker.patch("synthdata.generation.tabpfn_backend.generate_tabpfn_custom", side_effect=generate)

    result = run_generation(cfg, dataset)["tabpfn_custom_raw__rep1"]

    # Each extra batch would be a whole TabPFN refit: the short class stays short.
    quotas = class_quotas(dataset.train_df[target].value_counts(normalize=True), 100)
    got = result[target].value_counts().reindex(quotas.index, fill_value=0)
    assert (got <= quotas).all() and (got < quotas).any()
    assert not result.duplicated().any()
    record = pd.read_csv(Path(cfg.generation.output_dir) / "diagnostics" / "class_sampling.csv")
    assert set(record["method"]) == {"rejection"}
    assert (record["rounds"] == 1).all()
    assert counts == [100]


def _two_synthcity_models(make_config, make_dataset, mocker):
    cfg = make_config()
    cfg.generation.tabpfn.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.synthcity.names = ["ctgan", "pategan"]
    cfg.generation.match_class_prior = False
    dataset = make_dataset()
    dataset.train_imputed_df = dataset.train_df
    mocker.patch("synthdata.generation.synthcity_backend.make_loader")

    def fit(name, *args, **kwargs):
        if name == "pategan":
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.42 GiB")
        return dataset.train_df

    mocker.patch("synthdata.generation.synthcity_backend.fit_generate", side_effect=fit)
    return cfg, dataset


def test_a_failed_model_is_recorded_and_the_others_continue(make_config, make_dataset, mocker):
    from synthdata.generation.pipeline import FAILURES_FILE, read_failures

    cfg, dataset = _two_synthcity_models(make_config, make_dataset, mocker)
    output_dir = Path(cfg.generation.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / FAILURES_FILE).write_text('{"old": "from an earlier run"}')

    result = run_generation(cfg, dataset)

    assert sorted(result) == ["ctgan__rep1"]
    assert read_failures(output_dir) == {
        "pategan__rep1": "RuntimeError: CUDA out of memory. Tried to allocate 1.42 GiB"
    }
    # The earlier run's list is kept, not deleted.
    (kept,) = (output_dir / "superseded").glob(f"*/{FAILURES_FILE}")
    assert "from an earlier run" in kept.read_text()


def test_a_failed_model_stops_the_run_when_continuing_is_off(make_config, make_dataset, mocker):
    cfg, dataset = _two_synthcity_models(make_config, make_dataset, mocker)
    cfg.generation.continue_on_model_failure = False
    with pytest.raises(RuntimeError, match="out of memory"):
        run_generation(cfg, dataset)


def _one_synthcity_model(make_config, make_dataset, mocker):
    cfg = make_config()
    cfg.generation.tabpfn.enabled = False
    cfg.generation.hpo.enabled = False
    cfg.generation.synthcity.names = ["ctgan"]
    cfg.generation.match_class_prior = False
    dataset = make_dataset()
    dataset.train_imputed_df = dataset.train_df
    mocker.patch("synthdata.generation.synthcity_backend.make_loader")
    fit = mocker.patch(
        "synthdata.generation.synthcity_backend.fit_generate",
        side_effect=lambda *args, **kwargs: dataset.train_df.assign(seed=args[4]),
    )
    return cfg, dataset, fit


def test_a_header_only_cached_set_is_refitted(make_config, make_dataset, mocker):
    cfg, dataset, fit = _one_synthcity_model(make_config, make_dataset, mocker)
    output_dir = Path(cfg.generation.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset.train_df.head(0).to_csv(output_dir / "ctgan__rep1.csv", index=False)

    result = run_generation(cfg, dataset)

    assert fit.call_count == 1
    assert len(result["ctgan__rep1"]) == len(dataset.train_df)
    assert len(pd.read_csv(output_dir / "ctgan__rep1.csv")) == len(dataset.train_df)


def test_a_valid_cached_set_is_reused(make_config, make_dataset, mocker):
    cfg, dataset, fit = _one_synthcity_model(make_config, make_dataset, mocker)
    output_dir = Path(cfg.generation.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset.train_df.to_csv(output_dir / "ctgan__rep1.csv", index=False)

    run_generation(cfg, dataset)

    fit.assert_not_called()


@pytest.mark.parametrize("override", [None, 50])
def test_hpo_without_a_feasible_trial_skips_the_tuned_model(
    make_config, make_dataset, mocker, override
):
    # With a training-length override the fallback used to be fitted at that
    # length and then left out of the evaluation, which reported it as not fitted.
    cfg, dataset, fit = _one_synthcity_model(make_config, make_dataset, mocker)
    cfg.generation.hpo.enabled = True
    cfg.generation.hpo.final_n_iter_override = override
    cfg.generation.n_replicates = 2
    dataset.tuning_index = dataset.train_df.index[:5]
    dataset.full_imputed_df = dataset.full_df
    mocker.patch("synthdata.generation.pipeline.hpo_mod.build_hpo_eval_fn")
    mocker.patch("synthdata.generation.synthcity_backend.build_synthcity_objective")
    mocker.patch("synthdata.generation.pipeline.hpo_mod.run_study", return_value={})

    result = run_generation(cfg, dataset)

    # Only the untuned fits: the tuned model would repeat them, so it is
    # neither fitted nor saved (and so not evaluated).
    assert [call.args[4] for call in fit.call_args_list] == [cfg.seed, cfg.seed + 1]
    assert sorted(result) == ["ctgan__rep1", "ctgan__rep2"]
    assert not list(Path(cfg.generation.output_dir).glob("ctgan_hpo*.csv"))


def test_every_model_and_tabpfn_variant_is_a_generation_unit(make_config):
    cfg = make_config()
    gen = cfg.generation
    gen.synthcity.names = ["ctgan", "tvae"]
    gen.tabpfn.enabled = True
    gen.tabpfn.variants = ["standard", "custom"]
    gen.tabpfn.data_variants = ["raw", "imputed"]
    gen.tabularargn.enabled = True
    gen.cdtd.enabled = False

    units = generation_units(gen)

    assert units == [
        "ctgan",
        "tvae",
        "tabpfn_standard_raw",
        "tabpfn_custom_raw",
        "tabpfn_standard_imputed",
        "tabpfn_custom_imputed",
        "tabularargn",
    ]
    for unit in units:
        sub = copy.deepcopy(gen)
        restrict_to(sub, unit)
        # Restricted to one unit, the config has exactly that unit.
        assert generation_units(sub) == [unit]


def test_best_params_from_a_file_are_held_to_the_listed_range(
    make_config, make_dataset, mocker, tmp_path
):
    cfg, dataset, fit = _one_synthcity_model(make_config, make_dataset, mocker)
    cfg.generation.hpo.enabled = True
    cfg.generation.hpo.epoch_ranges = {"ctgan": [25, 150, 25]}
    dataset.tuning_index = dataset.train_df.index[:5]
    dataset.full_imputed_df = dataset.full_df
    mocker.patch("synthdata.generation.pipeline.hpo_mod.build_hpo_eval_fn")
    path = tmp_path / "best.json"
    cfg.generation.hpo.best_params_path = str(path)

    path.write_text(json.dumps({"synthcity": {"ctgan": {"n_iter": 900, "lr": 0.001}}}))
    run_generation(cfg, dataset)
    # The untuned fit (library default 2000 epochs) and the tuned one.
    assert [call.args[1] for call in fit.call_args_list] == [
        {"n_iter": 150},
        {"n_iter": 150, "lr": 0.001},
    ]

    # A file that differs from the untuned settings only by its length is still
    # fitted, so that the report does not lose the tuned model without a word.
    fit.reset_mock()
    cfg.generation.output_dir = str(tmp_path / "other")
    path.write_text(json.dumps({"synthcity": {"ctgan": {"n_iter": 900}}}))
    assert "ctgan_hpo__rep1" in run_generation(cfg, dataset)


def test_a_model_whose_limit_was_unknown_at_the_check_waits_for_the_next_run(
    make_config, make_dataset, mocker
):
    # Its plugin loads again by the time of the fit. Fitted then, sets of two
    # training lengths could end up in one experiment without an error.
    cfg, dataset, fit = _one_synthcity_model(make_config, make_dataset, mocker)
    cfg.generation.synthcity.names = ["tvae"]
    cfg.generation.hpo.epoch_ranges = {}
    limit = mocker.patch(
        "synthdata.generation.synthcity_backend.untuned_params",
        side_effect=[ValueError("does not load"), *[{"n_iter": 500}] * 20],
    )
    assert run_generation(cfg, dataset) == {}
    fit.assert_not_called()

    limit.side_effect = lambda *args: {"n_iter": 500}
    assert "tvae__rep1" in run_generation(cfg, dataset)
