"""The generators the pipeline knows, in the order they run.

To add one, write its backend with a :class:`~synthdata.generation.generator.Generator`
subclass and list it here ("Adding a generator" in ``docs/user-manual.md``).
"""

from synthdata.config import GenerationConfig
from synthdata.generation.cdtd_backend import CDTDGenerator
from synthdata.generation.dp_backend import DPGenerator
from synthdata.generation.generator import Generator
from synthdata.generation.synthcity_backend import SynthcityGenerator
from synthdata.generation.tabpfn_backend import TabPFNGenerator
from synthdata.generation.tabularargn_backend import TabularARGNGenerator

GENERATORS: tuple[Generator, ...] = (
    SynthcityGenerator(),
    TabPFNGenerator(),
    TabularARGNGenerator(),
    CDTDGenerator(),
    DPGenerator(),
)


def enabled_generators(gen_cfg: GenerationConfig) -> list[Generator]:
    """The generators ``gen_cfg`` turns on, in run order."""
    return [g for g in GENERATORS if g.enabled(gen_cfg)]


def generation_units(gen_cfg: GenerationConfig) -> list[str]:
    """The independent pieces of work of a generation run, one process each.

    A unit is one model with everything it trains: its untuned fits, its HPO
    search and its tuned fits (a synthcity model), or one TabPFN variant on
    one data variant. Every unit's seeds are its own, so units give the same
    datasets in any order or process.
    """
    return [unit for g in enabled_generators(gen_cfg) for unit in g.units(gen_cfg)]


def generator_of(gen_cfg: GenerationConfig, unit: str) -> Generator:
    """The generator that makes ``unit``, one of :func:`generation_units`."""
    for generator in enabled_generators(gen_cfg):
        if unit in generator.units(gen_cfg):
            return generator
    raise ValueError(f"unknown generation unit {unit!r}")


def restrict_to(gen_cfg: GenerationConfig, unit: str) -> None:
    """Restrict ``gen_cfg`` (a copy) to the one unit ``unit`` of :func:`generation_units`."""
    owner = generator_of(gen_cfg, unit)
    for generator in GENERATORS:
        generator.settings(gen_cfg).enabled = generator is owner
    owner.restrict(gen_cfg, unit)


def searched_units(gen_cfg: GenerationConfig) -> list[str]:
    """The units whose hyperparameters this run searches, in run order."""
    from synthdata.generation.hpo import model_budget

    if not gen_cfg.hpo.enabled:
        return []
    return [
        unit
        for g in enabled_generators(gen_cfg)
        for unit in g.units(gen_cfg)
        if g.has_search(gen_cfg, unit) and model_budget(gen_cfg.hpo, unit)[0] > 0
    ]
