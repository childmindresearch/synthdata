"""Harness for end-to-end pipeline tests on the committed clinic fixture.

Each pipeline run renders ``fixtures/clinic_config.yaml`` into its own scratch
root and runs the real CLI entry points (``python -m scripts.run_*``) as
subprocesses, exactly as a user would. Subprocesses keep each stage's global
state (seeds, logging, torch threads) isolated and exercise the real exit
codes. Session-scoped fixtures share each run across many assertions, and the
independent runs execute concurrently (see ``RUNS``), so the expensive
training happens once per pytest session and in parallel. What a test module
does to a finished run before its tests read it (running a stage again,
scoring planted datasets) is a follow-up of that run (see ``after_run``) and
executes on the same pool, next to the runs still going.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest
import yaml

from synthdata.config import Config, load_config
from synthdata.data import load_dataset

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG_TEMPLATE = FIXTURES / "clinic_config.yaml"
FIXTURE_CSV = FIXTURES / "clinic.csv"
REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE_TIMEOUT_SECONDS = 1800
#: The runs execute side by side (see ``RUNS``), so each stage process gets one
#: math thread. Left at the default, every torch/BLAS/OpenMP pool claims every
#: core and the oversubscribed runner crawls. A value already set wins.
THREAD_LIMITS = {
    var: os.environ.get(var, "1")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT")
}


#: The environment as it was before any test ran. Loading a dataset in this
#: process points its temporary files at that dataset's folder
#: (``synthdata.scratch``), which must not reach another run.
BASE_ENV = dict(os.environ)
WRITE_AUDIT = Path(__file__).parent / "write_audit"


def stage_env(root: Path) -> dict[str, str]:
    """The environment of a pipeline process of the run in ``root``.

    ``<root>/system_temp`` stands in for the system temp folder, and every file
    created outside ``root`` is logged (``write_audit/sitecustomize.py``) for
    ``test_files_stay_inside.py``.
    """
    system_temp = root / "system_temp"
    system_temp.mkdir(exist_ok=True)
    python_path = [str(WRITE_AUDIT), *filter(None, [BASE_ENV.get("PYTHONPATH")])]
    return {
        **BASE_ENV,
        **THREAD_LIMITS,
        "MPLBACKEND": "Agg",
        **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(system_temp)),
        "PYTHONPATH": os.pathsep.join(python_path),
        "SYNTHDATA_WRITE_AUDIT": str(root / "write_audit.log"),
        "SYNTHDATA_WRITE_AUDIT_ROOT": str(root),
    }


def _deep_merge(base: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def render_config(root: Path, overrides: dict | None = None, data_path: Path | None = None) -> Path:
    """Write a runnable config for ``root`` and return its path."""
    text = CONFIG_TEMPLATE.read_text()
    text = text.replace("{root}", root.as_posix()).replace("{fixtures}", FIXTURES.as_posix())
    raw = yaml.safe_load(text)
    if data_path is not None:
        raw["data"]["path"] = str(data_path)
    if overrides:
        raw = _deep_merge(raw, overrides)
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return config_path


@dataclasses.dataclass
class PipelineRun:
    """Paths and logs for one isolated pipeline run."""

    root: Path
    config_path: Path
    #: Empty working directory the CLIs run from; must stay empty.
    cwd: Path
    logs: dict[str, str] = dataclasses.field(default_factory=dict)

    @property
    def cfg(self) -> Config:
        return load_config(self.config_path)

    def run(self, stage: str, *args: str) -> subprocess.CompletedProcess:
        """Run ``scripts.run_<stage>`` and fail the test with its log on error."""
        return self.run_module(f"scripts.run_{stage}", *args, name=stage)

    def run_module(self, module: str, *args: str, name: str | None = None):
        """Run a command module with this run's config; its log is kept under ``name``."""
        stage = name or module
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                module,
                "--config",
                str(self.config_path),
                *args,
            ],
            cwd=self.cwd,
            env=stage_env(self.root),
            capture_output=True,
            text=True,
            timeout=STAGE_TIMEOUT_SECONDS,
            check=False,
        )
        self.logs[stage] = result.stdout + result.stderr
        if result.returncode != 0:
            tail = "\n".join(self.logs[stage].splitlines()[-60:])
            pytest.fail(f"synthdata {stage} exited {result.returncode}:\n{tail}", pytrace=False)
        return result

    # -- artifact locations -------------------------------------------------
    @property
    def data_dir(self) -> Path:
        cfg = self.cfg
        return Path(cfg.data.data_dir) / f"data_v_{cfg.data.version}"

    @property
    def version_dir(self) -> Path:
        """``<output root>/data_v_<version>``: the experiments and the data-level outputs."""
        from synthdata.experiment import version_root

        return version_root(self.cfg)

    @property
    def experiment_id(self) -> str:
        return json.loads((self.version_dir / "latest.json").read_text())["experiment_id"]

    @property
    def experiment_root(self) -> Path:
        """The one folder of the latest experiment."""
        return self.version_dir / f"exp_v_{self.experiment_id}"

    @property
    def generation_dir(self) -> Path:
        return self.experiment_root / "generation"

    @property
    def evaluation_dir(self) -> Path:
        return self.experiment_root / "evaluation"

    @property
    def plots_dir(self) -> Path:
        return self.experiment_root / "plots"

    @property
    def released_dir(self) -> Path:
        return self.experiment_root / "released"

    @property
    def report_path(self) -> Path:
        return self.experiment_root / "report.md"

    @property
    def dataset_dir(self) -> Path:
        """Reports and figures about the data, shared by every experiment."""
        return self.version_dir / "dataset"

    @property
    def experiment_manifest(self) -> dict:
        return json.loads((self.experiment_root / "manifest.json").read_text())

    def synthetic(self) -> dict[str, pd.DataFrame]:
        return {path.stem: pd.read_csv(path) for path in sorted(self.generation_dir.glob("*.csv"))}

    def combined(self) -> pd.DataFrame:
        return pd.read_csv(
            self.evaluation_dir / "combined_evaluation.csv", header=[0, 1, 2], index_col=0
        )


def new_run(
    tmp_path_factory: pytest.TempPathFactory,
    name: str,
    *,
    overrides: dict | None = None,
    data_path: Path | None = None,
) -> PipelineRun:
    root = tmp_path_factory.mktemp(name)
    cwd = root / "cwd"
    cwd.mkdir()
    return PipelineRun(root, render_config(root, overrides, data_path), cwd)


def run_full_pipeline(run: PipelineRun) -> PipelineRun:
    run.run("imputation", "--plot")
    run.run("generation", "--plot")
    run.run("evaluation", "--plot")
    run.run("plots")
    return run


#: Feature shifts applied to held-out rows only by the leakage canaries.
HOLDOUT_SHIFTS = {"BMI": 15.0, "LAB_A": 3.0, "LAB_B": 40.0}

#: BMI and LAB_A (about 10% missing) treated as mostly missing, to exercise the
#: CART fill. Median/mode imputation here, so both imputers run in the suite,
#: and ARF with its search, so the leakage canary covers a second generator.
INDICATOR_ONLY = {
    "imputation": {"method": "simple", "missing_indicators": {"indicator_only_fraction": 0.08}},
    "generation": {"synthcity": {"names": ["arf"]}},
}

#: One process for a run whose tests are not about the parallel scheduler.
#: With more workers every per-dataset step of the evaluation starts a fresh
#: process (seconds of imports each, dozens per evaluation), which on this
#: small fixture costs more than the work itself. The "baseline" run keeps the
#: fixture's two workers, "rerun" has one, and their metrics must be identical
#: (``test_reproducibility_and_leakage.py``).
ONE_WORKER = {"compute": {"workers": 1}}

#: One cheap model, twice, so a rerun can drop a replicate (see ``test_archived_outputs.py``).
ARCHIVE = {
    **ONE_WORKER,
    "experiment": {"id": "archive"},
    "generation": {
        "n_replicates": 2,
        "synthcity": {"names": ["bayesian_network"]},
        "hpo": {"enabled": False},
    },
}

LEGACY = {
    **ONE_WORKER,
    "experiment": {"id": "legacy"},
    "generation": {
        "n_replicates": 1,
        "synthcity": {"names": ["bayesian_network"]},
        "hpo": {"enabled": False},
    },
}

IMPUTATION = ("imputation",)
IMPUTE_AND_GENERATE = ("imputation", "generation")
FULL = ("imputation", "generation", "evaluation")


@dataclasses.dataclass(frozen=True)
class RunSpec:
    """One independent pipeline run the suite needs."""

    stages: tuple = FULL
    overrides: dict | None = None
    #: Shift held-out feature values before running (a leakage canary).
    perturb_holdout: bool = False
    #: Pass ``--plot`` to each stage and finish with ``synthdata-plot``.
    plots: bool = False


#: Every pipeline run in the non-slow suite. They don't depend on each other,
#: so they start together on a thread pool (each run is a chain of subprocess
#: stages) and the suite takes about as long as its CPU work divided by the
#: cores, not the sum of the runs. Each test asks for its run by fixture name
#: (``<name>_run``).
RUNS: dict[str, RunSpec] = {
    "baseline": RunSpec(plots=True),
    # One model at a time, so the identical-data and identical-metric checks
    # against "baseline" (two worker processes) also cover parallel runs.
    "rerun": RunSpec(overrides=ONE_WORKER),
    "holdout_canary": RunSpec(IMPUTE_AND_GENERATE, perturb_holdout=True),
    "indicator_only": RunSpec(IMPUTE_AND_GENERATE, INDICATOR_ONLY),
    "cart_canary": RunSpec(IMPUTE_AND_GENERATE, INDICATOR_ONLY, perturb_holdout=True),
    # Imputed splits only, for in-process evaluation of planted datasets.
    # MissForest here, so the imputer the baseline replaced stays covered.
    "imputed": RunSpec(IMPUTATION, {"imputation": {"method": "missforest"}, **ONE_WORKER}),
    # A small experiment the archive test runs again with a changed config:
    # one model without a search, two seed replicates, figures drawn.
    "archive": RunSpec(overrides=ARCHIVE, plots=True),
    # A small experiment the migration test puts into the layout from before
    # 0.46.0, runs on there, and moves back with synthdata-migrate-layout.
    "legacy": RunSpec(overrides=LEGACY, plots=True),
}


def _perturbed_source(tmp_path_factory, name: str, overrides: dict | None) -> Path:
    """A copy of the fixture where only the held-out rows' features changed.

    Feature values (never the target) are shifted, so the stratified patient
    split is unchanged and only held-out information differs.
    """
    probe = new_run(tmp_path_factory, f"{name}_split", overrides=overrides)
    test_rows = load_dataset(probe.cfg).test_df.index
    source = pd.read_csv(FIXTURE_CSV)
    for column, shift in HOLDOUT_SHIFTS.items():
        source.loc[test_rows, column] = source.loc[test_rows, column] + shift
    data_path = probe.root / "clinic_perturbed.csv"
    source.to_csv(data_path, index=False)
    return data_path


def _start(tmp_path_factory, name: str, spec: RunSpec) -> PipelineRun:
    data_path = (
        _perturbed_source(tmp_path_factory, name, spec.overrides) if spec.perturb_holdout else None
    )
    return new_run(tmp_path_factory, name, overrides=spec.overrides, data_path=data_path)


def _execute(run: PipelineRun, spec: RunSpec) -> PipelineRun:
    flags = ("--plot",) if spec.plots else ()
    for stage in spec.stages:
        run.run(stage, *flags)
    if spec.plots:
        run.run("plots")
    return run


#: ``{fixture name: (run name, function)}``: see :func:`after_run`.
FOLLOW_UPS: dict[str, tuple[str, Callable]] = {}


def after_run(run_name: str):
    """Make ``fn(run)`` a session fixture computed on the pool once ``run_name`` ends.

    For what a test module does to a finished run before its tests read the
    result: run a stage again, move the outputs, score planted datasets. As
    the body of an ordinary fixture that work would start when the module's
    first test is reached, one module after another on the main thread, with
    the other cores idle. A follow-up starts the moment its run finishes,
    beside the runs still going. The fixture has the function's name and
    returns what the function returns; an exception in it is raised in every
    test that asks for the fixture, as from an ordinary fixture.

    Several follow-ups of one run execute side by side, so each must leave
    the run's folders as the others expect them: at most one follow-up per
    run may write there.
    """

    def decorate(fn: Callable):
        name = fn.__name__
        assert name not in FOLLOW_UPS, name
        FOLLOW_UPS[name] = (run_name, fn)

        @pytest.fixture(scope="session", name=name)
        def follow_up(pipeline_runs):
            return pipeline_runs.after(name)

        return follow_up

    return decorate


def run_planted_case(run: PipelineRun, case: str):
    """Score one case of ``planted.py`` in its own process; return what the case returns.

    The case reads its own byte copy of the run's data folder. Loading a
    dataset refreshes ``dataset_manifest.json`` in its data folder (and
    archives it when the column roles differ, as two cases make them), so
    processes that load from one folder at the same moment could meet a
    half-written manifest.
    """
    case_root = run.root / "planted" / case
    folder = case_root / "evaluation"
    folder.mkdir(parents=True)
    raw = yaml.safe_load(run.config_path.read_text())
    data_dir = Path(raw["data"]["data_dir"])
    raw["data"]["data_dir"] = str(case_root / "data" / data_dir.name)
    shutil.copytree(data_dir, raw["data"]["data_dir"])
    config_path = case_root / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    result_path = case_root / "result.pkl"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.integration.planted",
            case,
            str(config_path),
            str(folder),
            str(result_path),
        ],
        cwd=REPO_ROOT,
        env=stage_env(run.root),
        capture_output=True,
        text=True,
        timeout=STAGE_TIMEOUT_SECONDS,
        check=False,
    )
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-60:])
        pytest.fail(f"planted case {case} exited {result.returncode}:\n{tail}", pytrace=False)
    with open(result_path, "rb") as f:
        return pickle.load(f)


class PipelineRuns:
    """The session's runs and their follow-ups on one thread pool.

    At most ``max(8, 2 x cores)`` of them execute at once (the eight runs
    always did): each is a chain of single-threaded processes that also wait
    on files, and more would only add memory pressure.
    """

    def __init__(self, tmp_path_factory, runs: set[str], follow_ups: set[str]):
        self._tmp_path_factory = tmp_path_factory
        self._lock = threading.Lock()
        self._follow_ups = follow_ups
        self._runs: dict[str, Future] = {}
        self._after: dict[str, Future] = {}
        limit = max(8, 2 * (os.cpu_count() or 1))
        self._pool = ThreadPoolExecutor(max_workers=max(1, min(len(runs) + len(follow_ups), limit)))
        for name in sorted(runs):
            self._submit(name)

    def _submit(self, name: str) -> Future:
        with self._lock:
            if name not in self._runs:
                run = _start(self._tmp_path_factory, name, RUNS[name])
                self._runs[name] = self._pool.submit(self._execute, name, run)
            return self._runs[name]

    def _execute(self, name: str, run: PipelineRun) -> PipelineRun:
        _execute(run, RUNS[name])
        # Queued here, so a follow-up never holds a thread while its run is going.
        for fixture in sorted(self._follow_ups):
            if FOLLOW_UPS[fixture][0] == name:
                self._start_follow_up(fixture, run)
        return run

    def _start_follow_up(self, fixture: str, run: PipelineRun) -> Future:
        with self._lock:
            if fixture not in self._after:
                self._after[fixture] = self._pool.submit(FOLLOW_UPS[fixture][1], run)
            return self._after[fixture]

    def __call__(self, name: str) -> PipelineRun:
        """The finished run ``name`` (started now if no selected test announced it)."""
        return self._submit(name).result()

    def after(self, fixture: str):
        """What the follow-up behind ``fixture`` returned."""
        run = self(FOLLOW_UPS[fixture][0])
        return self._start_follow_up(fixture, run).result()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


@pytest.fixture(scope="session")
def pipeline_runs(request, tmp_path_factory):
    """Start every run and follow-up some selected test needs, in parallel.

    Only what is reachable from the collected tests' fixtures is started, so
    ``-k`` selections stay cheap. Call it with a run's name for the finished
    run, or ``.after(<fixture name>)`` for a follow-up's result.
    """
    pytest.importorskip("catboost", reason="RefiDiff imputation needs catboost")
    # Work the tests do in this process shares the cores with the runs too.
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    limits = threadpool_limits(1)
    wanted = {name for item in request.session.items for name in getattr(item, "fixturenames", ())}
    follow_ups = {name for name in FOLLOW_UPS if name in wanted}
    needed = {name for name in RUNS if f"{name}_run" in wanted}
    needed |= {FOLLOW_UPS[name][0] for name in follow_ups}
    if "pipeline_run" in wanted:
        needed.add("baseline")
    runs = PipelineRuns(tmp_path_factory, needed, follow_ups)
    yield runs
    runs.shutdown()
    limits.restore_original_limits()


@pytest.fixture(scope="session")
def pipeline_run(pipeline_runs) -> PipelineRun:
    """One complete impute → generate → evaluate → plot run on the fixture."""
    return pipeline_runs("baseline")


@pytest.fixture(scope="session")
def rerun_run(pipeline_runs) -> PipelineRun:
    """An independent second run of the identical config in a fresh root."""
    return pipeline_runs("rerun")


@pytest.fixture(scope="session")
def holdout_canary_run(pipeline_runs) -> PipelineRun:
    return pipeline_runs("holdout_canary")


@pytest.fixture(scope="session")
def indicator_only_run(pipeline_runs) -> PipelineRun:
    return pipeline_runs("indicator_only")


@pytest.fixture(scope="session")
def cart_canary_run(pipeline_runs) -> PipelineRun:
    return pipeline_runs("cart_canary")


@pytest.fixture(scope="session")
def archive_run(pipeline_runs) -> PipelineRun:
    return pipeline_runs("archive")


@pytest.fixture(scope="session")
def legacy_run(pipeline_runs) -> PipelineRun:
    return pipeline_runs("legacy")


@pytest.fixture(scope="session")
def imputed_run(pipeline_runs) -> PipelineRun:
    return pipeline_runs("imputed")
