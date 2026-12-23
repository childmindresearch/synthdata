"""The interface every generator implements, and what a run hands to it.

A :class:`Generator` is one section of the ``generation`` config (``synthcity``,
``tabpfn``, ``cdtd``, ...): one library, with one or more models. It answers
the questions the rest of the package has about a model, so none of them names
a model itself:

- the pipeline: which units of work there are, whether they need imputed
  data, and how to fit them (:meth:`Generator.run`);
- the setup check (:mod:`synthdata.generation.env_preflight`): the separate
  environment the models run in, and what else must be in place;
- the generation record: which settings a cached dataset depends on;
- the dashboard and the plots: which units have a hyperparameter search.

Each backend file (``<name>_backend.py``) defines its own subclass, and
:mod:`synthdata.generation.registry` lists them. ``docs/user-manual.md``,
"Adding a generator", has the steps.
"""

import dataclasses
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from synthdata import layout
from synthdata.config import Config, GenerationConfig
from synthdata.data import Dataset
from synthdata.scratch import scratch_dir_for

#: Section keys that switch a generator on or locate its environment. They do
#: not change what a model produces, so the generation record leaves them out.
PATH_KEYS = ("enabled", "env_dir", "source_dir")

#: Run in an environment's Python: torch's version and what CUDA it sees.
TORCH_PROBE = (
    "import json, torch; "
    "print(json.dumps({'torch': torch.__version__, 'cuda': torch.cuda.is_available(), "
    "'devices': torch.cuda.device_count() if torch.cuda.is_available() else 0}))"
)


@dataclasses.dataclass
class SidecarEnv:
    """The separate environment (a uv project under ``envs/``) a generator runs in."""

    model: str
    env_dir: str
    #: Checkouts the runner reads (git submodules), relative to the repo root.
    sources: list = dataclasses.field(default_factory=list)
    #: The import check run in the environment's Python (torch by default). It
    #: prints a JSON object with ``torch``, ``cuda`` and ``devices``.
    probe: str = TORCH_PROBE
    #: What messages call it: the names of its models in ``generation.models``.
    label: str = ""

    def __post_init__(self) -> None:
        self.label = self.label or self.model


@dataclasses.dataclass
class RunContext:
    """What a generator needs to fit its models in one run.

    The callables are the pipeline's: caching, replicates, class quotas,
    archiving and failure handling live there, once, for every generator.
    """

    cfg: Config
    dataset: Dataset
    #: "cuda", "cuda:1", "cpu", ...
    device: str
    output_dir: Path
    #: Train class shares to draw to, or None (no quotas).
    class_prior: pd.Series | None
    #: The same for hyperparameter-search candidates (search-train shares).
    search_prior: pd.Series | None
    #: Rows a hyperparameter-search candidate draws.
    hpo_n_samples: int
    #: Scores one candidate dataset; None when no search can run.
    hpo_eval_fn: Any
    #: The cached best hyperparameters (``hpo.BestParamsCache``).
    best_params: Any
    #: ``build(name, fn, top_up=True, private=False)``: load or make every
    #: replicate of ``name``. ``fn(seed, count)`` returns the synthetic rows.
    build: Callable[..., None]
    #: ``run_search(tuned_name, study_name, objective, ...)``: ``hpo.run_study``
    #: with its resource use logged and its data fingerprint attached.
    run_search: Callable[..., dict]
    #: ``search_is_cached(family, name)``: whether a finished search is stored.
    search_is_cached: Callable[[str, str], bool]
    #: ``with skip_on_failure(name):`` a failure inside skips ``name`` only.
    skip_on_failure: Callable[[str], AbstractContextManager]
    #: ``skip_untuned_repeat(name)``: log why ``<name>_hpo`` is not fitted.
    skip_untuned_repeat: Callable[[str], None]

    @property
    def gen_cfg(self) -> GenerationConfig:
        return self.cfg.generation

    @property
    def seed(self) -> int:
        return self.cfg.seed

    @property
    def train_imputed(self) -> pd.DataFrame:
        """The imputed train split (raises when imputation has not run)."""
        return self.dataset.require_imputed(self.dataset.train_imputed_df, "train_imputed_df")

    @property
    def search_train_imputed(self) -> pd.DataFrame:
        """The imputed train split without the tuning rows, for search candidates."""
        return self.dataset.require_imputed(
            self.dataset.search_train_imputed_df, "search_train_imputed_df"
        )

    @property
    def workspace(self) -> Path:
        """Cache folder for libraries that keep one."""
        return layout.cache_dir(self.output_dir) / "synthcity_workspace"

    @property
    def scratch_dir(self) -> Path:
        """Where separate-environment generators get their copy of the train rows.

        Under the dataset's data folder (``<data_dir>/scratch``), which already
        holds the real rows, rather than the system temp folder (see
        :mod:`synthdata.generation.sidecar`).
        """
        return scratch_dir_for(self.dataset.data_dir)


class Generator:
    """One generator family. Subclasses set :attr:`section` and define :meth:`run`.

    The defaults describe the simplest case: one model, named like its config
    section, fitted on the imputed train split, without a search, in the main
    environment. Override what differs.
    """

    #: The key under ``generation`` in the config; also the family's name in
    #: the generation record and the best-params cache.
    section: ClassVar[str]
    #: Whether its fits take hours without a search budget to say so, so that
    #: a parallel run starts them first.
    slow: ClassVar[bool] = False

    def settings(self, gen_cfg: GenerationConfig) -> Any:
        """This generator's config section."""
        return getattr(gen_cfg, self.section)

    def label(self, gen_cfg: GenerationConfig) -> str:
        """The generator's models as ``generation.models`` names them, for messages."""
        return self.section

    def enabled(self, gen_cfg: GenerationConfig) -> bool:
        return self.settings(gen_cfg).enabled

    def units(self, gen_cfg: GenerationConfig) -> list[str]:
        """The independent pieces of work, by name, when enabled.

        A unit is one model with everything it trains (untuned fits, search,
        tuned fits). Units run in any order and in separate processes.
        """
        return [self.section]

    def restrict(self, gen_cfg: GenerationConfig, unit: str) -> None:
        """Narrow this generator's section of ``gen_cfg`` (a copy) to its own unit ``unit``."""

    def needs_imputed(self, gen_cfg: GenerationConfig) -> bool:
        """Whether an enabled model reads the imputed train split."""
        return True

    def has_search(self, gen_cfg: GenerationConfig, unit: str) -> bool:
        """Whether ``unit`` can have a hyperparameter search (its budget may still be 0)."""
        return False

    def record_settings(self, cfg: Config, unit: str) -> dict:
        """What ``unit``'s untuned fits depend on, for the generation record.

        A change to a returned value makes cached datasets of the unit stale,
        so leave out what cannot change the output.
        """
        section = dataclasses.asdict(self.settings(cfg.generation))
        return {"family": self.section} | {k: v for k, v in section.items() if k not in PATH_KEYS}

    def environment(self, gen_cfg: GenerationConfig) -> SidecarEnv | None:
        """The separate environment the models run in; None for the main one."""
        return None

    def setup_problem(self, gen_cfg: GenerationConfig, may_download: bool) -> str | None:
        """Anything else that would stop a fit (a missing token), checked before a run.

        ``may_download`` says whether :meth:`download` runs next; without it,
        files still to be downloaded are a problem too.
        """
        return None

    def download(self, gen_cfg: GenerationConfig, log: Callable[[str], None]) -> None:
        """Fetch files the first fit would download, such as pretrained weights."""

    def prepare(self, cfg: Config, dataset: Dataset) -> None:
        """Checks against the loaded dataset, before any model is fitted. Raises to stop the run."""

    def run(self, ctx: RunContext) -> None:
        """Make every dataset of every unit in ``ctx.gen_cfg`` through ``ctx.build``."""
        raise NotImplementedError
