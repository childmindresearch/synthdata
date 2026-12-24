"""Every registered generator keeps the promises of the common interface.

These tests loop over the registry, so a generator added later is held to
them without a new test.
"""

import copy
import dataclasses
import json
from pathlib import Path

import pytest

from synthdata.config import GENERATOR_MODELS, GenerationConfig, load_config, select_models
from synthdata.generation import record
from synthdata.generation.registry import (
    GENERATORS,
    enabled_generators,
    generation_units,
    generator_of,
    restrict_to,
    searched_units,
)
from synthdata.generation.sidecar import REPO_ROOT

pytestmark = pytest.mark.unit


@pytest.fixture
def everything():
    """A config with every model on, and each generator that makes several sets making several."""
    gen = GenerationConfig()
    select_models(gen, list(GENERATOR_MODELS))
    gen.tabpfn.data_variants = ["raw", "imputed"]
    gen.dp.epsilons = [0.5, 1.0]
    return gen


def test_the_config_and_the_registry_list_the_same_generators(everything):
    sections = [g.section for g in GENERATORS]
    assert everything.enabled_generators() == sections
    assert [g.section for g in enabled_generators(everything)] == sections
    assert {info.section for info in GENERATOR_MODELS.values()} == set(sections)


@pytest.mark.parametrize("name", GENERATOR_MODELS)
def test_a_model_is_run_by_its_name_alone(name):
    gen = GenerationConfig()
    select_models(gen, [name])
    assert [g.section for g in enabled_generators(gen)] == [GENERATOR_MODELS[name].section]
    units = generation_units(gen)
    assert units and all(unit.startswith(name) for unit in units)


def test_each_unit_can_run_alone_with_the_same_settings(everything, make_config):
    units = generation_units(everything)
    assert len(set(units)) == len(units)
    cfg = make_config()
    cfg.generation = everything
    for unit in units:
        alone = copy.deepcopy(cfg)
        restrict_to(alone.generation, unit)
        assert generation_units(alone.generation) == [unit]
        # Its own process must not see a cached set as stale.
        assert record.unit_settings(alone, unit) == record.unit_settings(cfg, unit)


def test_environments_exist_in_the_repository(everything):
    for generator in GENERATORS:
        env = generator.environment(everything)
        if env is not None:
            assert (REPO_ROOT / env.env_dir / "pyproject.toml").exists()
            assert (REPO_ROOT / env.env_dir / "uv.lock").exists()


def test_searched_units_follow_the_search_budget(everything):
    everything.hpo.enabled = True
    everything.hpo.n_trials_per_model = {"arf": 0}
    searched = searched_units(everything)
    assert "ctgan" in searched and "arf" not in searched
    assert all(generator_of(everything, unit).section == "synthcity" for unit in searched)
    everything.hpo.enabled = False
    assert searched_units(everything) == []


class TestModelList:
    def _load(self, tmp_path: Path, generation: str):
        path = tmp_path / "cfg.yaml"
        path.write_text(f"data: {{source: uci, uci_id: 46}}\ngeneration:\n{generation}")
        return load_config(path).generation

    def test_only_the_listed_models_run(self, tmp_path):
        gen = self._load(
            tmp_path,
            "  models: [cdtd, mst, arf]\n  dp: {epsilons: [3]}\n  cdtd: {pool_factor: 2}\n",
        )
        assert generation_units(gen) == ["arf", "cdtd", "mst_eps3"]
        assert gen.cdtd.pool_factor == 2

    def test_without_a_list_the_sections_decide(self, tmp_path):
        gen = self._load(
            tmp_path,
            "  synthcity: {names: [tvae]}\n  tabpfn: {enabled: false}\n  cdtd: {enabled: false}\n",
        )
        assert gen.models is None
        assert generation_units(gen) == ["tvae", "tabularargn"]

    def test_a_config_snapshot_loads_as_the_config_it_was_made_from(self, tmp_path):
        # The snapshot holds the list and the switches the list set.
        gen = self._load(tmp_path, "  models: [cdtd, mst]\n")
        raw = {"data": {"source": "uci", "uci_id": 46}, "generation": dataclasses.asdict(gen)}
        path = tmp_path / "config_snapshot.json"
        path.write_text(json.dumps(raw))
        assert load_config(path).generation == gen

    def test_an_empty_list_turns_everything_off(self, tmp_path):
        assert self._load(tmp_path, "  models: []\n").enabled_generators() == []

    @pytest.mark.parametrize(
        ("generation", "message"),
        [
            ("  models: [ctgn]\n", "Did you mean 'ctgan'"),
            ("  models: [arf, arf]\n", "twice"),
            ("  models: arf\n", "must be a list"),
            ("  models: [bayesian_network]\n", "was removed"),
            ("  models: [tabpfgen]\n", "was removed"),
            ("  models: [arf]\n  cdtd: {enabled: true}\n", "remove generation.cdtd.enabled"),
            (
                "  models: [arf]\n  synthcity: {names: [tvae]}\n",
                "remove generation.synthcity.names",
            ),
        ],
    )
    def test_mistakes_are_explained(self, tmp_path, generation, message):
        with pytest.raises(ValueError, match=message):
            self._load(tmp_path, generation)

    def test_the_removed_tabpfgen_section_is_accepted_only_when_off(self, tmp_path):
        rest = "  models: [arf]\n  hpo: {epoch_ranges: {tabpfgen_custom: [100, 500, 100]}}\n"
        gen = self._load(tmp_path, rest + "  tabpfgen: {enabled: false, variants: [custom]}\n")
        assert generation_units(gen) == ["arf"]
        with pytest.raises(ValueError, match="tabpfgen was removed"):
            self._load(tmp_path, rest + "  tabpfgen: {enabled: true}\n")

    # The sim and LORIS configs were removed in 0.60.0; diabetes took their place.
    @pytest.mark.parametrize("name", ["hepatitis", "diabetes"])
    def test_the_shipped_configs_run_the_models_they_list(self, name):
        gen = load_config(REPO_ROOT / "configs" / f"config_{name}.yaml").generation
        assert gen.enabled_generators() == ["synthcity", "tabpfn", "tabularargn", "cdtd"]


class TestSetupCommand:
    @pytest.fixture
    def checked(self, monkeypatch):
        """The models and options ``synthdata-setup`` hands to the check."""
        from scripts import setup_generators

        calls = []

        def check(gen, *, sync, log):
            calls.append((generation_units(gen), sync))
            return ["ready"]

        monkeypatch.setattr(setup_generators, "check_generators", check)
        return calls

    def test_models_and_check_only(self, checked):
        from scripts.setup_generators import main

        main(["--models", "cdtd", "arf"])
        main(["--models", "cdtd", "--check"])
        assert checked == [(["arf", "cdtd"], True), (["cdtd"], False)]

    def test_all_covers_every_model(self, checked):
        from scripts.setup_generators import main

        main(["--all"])
        assert {u.split("_")[0] for u in checked[0][0]} == set(GENERATOR_MODELS)

    def test_a_misspelt_model_stops_it(self, checked):
        from scripts.setup_generators import main

        with pytest.raises(SystemExit, match="unknown model 'cdt'"):
            main(["--models", "cdt"])
        assert checked == []

    def test_list_names_every_model(self, capsys):
        from scripts.setup_generators import main

        main(["--list"])
        lines = capsys.readouterr().out.splitlines()
        assert [line.split()[0] for line in lines[1:]] == list(GENERATOR_MODELS)


def test_generate_stops_before_the_experiment_when_a_model_cannot_run(
    make_config, make_dataset, monkeypatch
):
    from scripts import run_generation
    from synthdata.generation.env_preflight import EnvPreflightError

    cfg, dataset = make_config(), make_dataset()
    dataset.train_imputed_df = dataset.train_df

    def broken(*args, **kwargs):
        raise EnvPreflightError("cdtd: broken")

    monkeypatch.setattr("sys.argv", ["synthdata-generate", "--config", "x.yaml"])
    monkeypatch.setattr(run_generation, "load_config", lambda path: cfg)
    monkeypatch.setattr(run_generation, "load_dataset", lambda cfg: dataset)
    monkeypatch.setattr(run_generation, "load_imputed_splits", lambda dataset: dataset)
    monkeypatch.setattr(run_generation, "run_preflight", broken)
    monkeypatch.setattr(
        run_generation, "start_experiment", lambda cfg: pytest.fail("no experiment should start")
    )
    with pytest.raises(SystemExit, match="cdtd: broken"):
        run_generation.main()
