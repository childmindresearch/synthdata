"""Planted datasets with known properties, scored by the real evaluation.

``test_metric_known_answers.py`` scores hand-made "generators" (a copy of
train rows, a column shuffle, a one-class dataset, datasets of another size)
through ``synthdata.evaluation.run_evaluation``. Each case below builds its
datasets from the imputed splits of a finished imputation run and returns
what the tests read.

Every case runs in a process of its own (``python -m tests.integration.planted
<case> <config> <folder> <result file>``, started by ``conftest.py``), so the
cases are scored side by side with the pipeline runs instead of one after
another in the test process. A thread would not do: the evaluation sets
process-wide state (thread limits in the environment, seeds).
"""

from __future__ import annotations

import dataclasses
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: Rows of every planted dataset: the fixture's ``generation.n_samples``.
N_ROWS = 120


def _config(config_path: Path, folder: Path):
    from synthdata.config import load_config

    cfg = load_config(config_path)
    cfg.evaluation.output_dir = str(folder)
    cfg.evaluation.generate_report = False
    # The planted datasets are each case's references already.
    cfg.evaluation.baselines = []
    return cfg


def known_answers(config_path: Path, folder: Path) -> tuple[pd.DataFrame, dict]:
    """A copy of train rows, its column-reversed twin and two column shuffles."""
    from synthdata.data import load_dataset, load_imputed_splits
    from synthdata.evaluation import run_evaluation

    cfg = _config(config_path, folder)
    cfg.evaluation.save_per_model_syntheval_plots = False
    dataset = load_imputed_splits(load_dataset(cfg))

    real = dataset.train_imputed_df.reset_index(drop=True)
    copied = real.sample(n=N_ROWS, random_state=0).reset_index(drop=True)
    rng = np.random.default_rng(0)
    shuffled = pd.DataFrame(
        {column: rng.permutation(copied[column].to_numpy()) for column in copied.columns}
    )
    # A second seed replicate of the shuffle (a fresh permutation) gives the
    # ranking summary one model with a real spread to put an interval on.
    reshuffled = pd.DataFrame(
        {column: rng.permutation(copied[column].to_numpy()) for column in copied.columns}
    )
    return run_evaluation(
        cfg,
        dataset,
        {
            "copy": copied,
            # Same rows with the columns reversed: every metric must match by
            # name, so its scores must equal the copy's.
            "copy_twin": copied[copied.columns[::-1]].copy(),
            "shuffle": shuffled,
            "shuffle__rep1": reshuffled,
        },
    )


def roleless(config_path: Path, folder: Path) -> pd.DataFrame:
    """The copy scored with no sensitive or protected columns declared."""
    from synthdata.config import load_config
    from synthdata.data import load_dataset, load_imputed_splits
    from synthdata.evaluation import run_evaluation

    cfg = _config(config_path, folder)
    cfg.evaluation.synthcity.enabled = False
    cfg.evaluation.log_disparity.protected_columns = []
    cfg.evaluation.log_disparity.protected_map = []
    cfg.evaluation.log_disparity.protected_bins = []
    cfg.data.sensitive_columns = []
    cfg.data.protected_columns = []
    dataset = dataclasses.replace(
        load_imputed_splits(load_dataset(load_config(config_path))),
        sensitive_columns=[],
        protected_columns=[],
    )
    real = dataset.train_imputed_df.reset_index(drop=True)
    return run_evaluation(cfg, dataset, {"copy": real.sample(n=N_ROWS, random_state=0)})[0]


def collapsed(config_path: Path, folder: Path) -> tuple[pd.DataFrame, dict]:
    """The copy next to a collapsed "generator" whose rows all hold one target class.

    A collapsed generator leaves the one-vs-rest target constant in its
    synthetic data, so SynthEval's AUROC difference refuses it in every pass.
    The run must finish and score that model as missing, not stop.

    The fixture's target is binary, so the positive class is split by ``SEX``
    into two classes in every frame: with three classes the evaluation runs
    the one-vs-rest passes (``class_averaging: ovr_macro``) this case is about.
    No protected columns are declared, so the fairness metrics (which still
    score a one-class synthetic set) leave the passes and ``auroc_diff`` is
    their only metric: every metric refuses the collapsed model, the case that
    stopped the stage.
    """
    from synthdata.data import load_dataset, load_imputed_splits
    from synthdata.evaluation import run_evaluation

    cfg = _config(config_path, folder)
    cfg.evaluation.save_per_model_syntheval_plots = False
    cfg.evaluation.synthcity.enabled = False
    cfg.evaluation.class_averaging = "ovr_macro"
    cfg.evaluation.log_disparity.protected_columns = []
    cfg.evaluation.log_disparity.protected_map = []
    cfg.evaluation.log_disparity.protected_bins = []
    cfg.data.protected_columns = []
    dataset = dataclasses.replace(load_imputed_splits(load_dataset(cfg)), protected_columns=[])
    target = dataset.target_column
    sex = dataset.train_imputed_df["SEX"]
    first_sex = sorted(sex.dropna().unique())[0]

    def three_classes(frame):
        if frame is None or target not in frame or "SEX" not in frame:
            return frame
        frame = frame.copy()
        split = (frame[target] == 1) & (frame["SEX"] != first_sex)
        frame.loc[split, target] = 2
        return frame

    dataset = dataclasses.replace(
        dataset,
        **{
            field.name: three_classes(getattr(dataset, field.name))
            for field in dataclasses.fields(dataset)
            if isinstance(getattr(dataset, field.name), pd.DataFrame)
        },
    )
    real = dataset.train_imputed_df.reset_index(drop=True)
    assert real[target].nunique() == 3
    majority = real[target].value_counts().idxmax()
    one_class = real[real[target] == majority]
    one_class_rows = one_class.sample(n=N_ROWS, replace=len(one_class) < N_ROWS, random_state=0)
    return run_evaluation(
        cfg,
        dataset,
        {
            "copy": real.sample(n=N_ROWS, random_state=0).reset_index(drop=True),
            "collapsed": one_class_rows.reset_index(drop=True),
        },
    )


def _oversize(config_path: Path, folder: Path, equalize: bool) -> tuple:
    """The whole train split scored as a dataset, next to the copy and a short one.

    The reference size is ``N_ROWS`` and the train split is larger, so the
    "generator" hands in more rows than every other dataset has.
    """
    from synthdata.data import load_dataset, load_imputed_splits
    from synthdata.evaluation import run_evaluation

    cfg = _config(config_path, folder)
    cfg.evaluation.save_per_model_syntheval_plots = False
    cfg.evaluation.synthcity.enabled = False
    cfg.evaluation.custom.enabled = False
    cfg.evaluation.syntheval.metrics = ["hit_rate"]
    cfg.evaluation.equalize_size = equalize
    dataset = load_imputed_splits(load_dataset(cfg))
    real = dataset.train_imputed_df.reset_index(drop=True)
    combined, extras = run_evaluation(
        cfg,
        dataset,
        {
            "copy": real.sample(n=N_ROWS, random_state=0),
            "whole_train": real,
            "short": real.sample(n=N_ROWS // 2, random_state=1),
        },
        sources={"whole_train": "external", "short": "external"},
    )
    unranked = pd.read_csv(folder / "unranked_datasets.csv", header=[0, 1, 2], index_col=0)
    return (
        combined,
        {**extras, "unranked_file": unranked},
        pd.read_csv(folder / "dataset_sizes.csv"),
    )


def oversize_equalized(config_path: Path, folder: Path) -> tuple:
    """:func:`_oversize` with every dataset cut to the reference size first."""
    return _oversize(config_path, folder, equalize=True)


def oversize_as_supplied(config_path: Path, folder: Path) -> tuple:
    """:func:`_oversize` with every dataset scored on the rows it has."""
    return _oversize(config_path, folder, equalize=False)


def dp_rows_unknown(config_path: Path, folder: Path) -> dict:
    """A dataset under a DP model's name, when the rows such a model learns from are unknown.

    The step that works them out is made to raise; the evaluation must finish
    and say so in its shareable outputs.
    """
    from unittest import mock

    from synthdata import layout
    from synthdata.data import load_dataset, load_imputed_splits
    from synthdata.evaluation import run_evaluation

    cfg = _config(config_path, folder)
    cfg.evaluation.generate_report = True
    cfg.evaluation.save_per_model_syntheval_plots = False
    cfg.evaluation.synthcity.enabled = False
    cfg.evaluation.custom.enabled = False
    cfg.evaluation.syntheval.metrics = ["hit_rate"]
    dataset = load_imputed_splits(load_dataset(cfg))
    copied = dataset.train_imputed_df.sample(n=N_ROWS, random_state=0)
    with mock.patch(
        "synthdata.generation.dp_backend.learned_population", side_effect=KeyError("patient 17")
    ):
        run_evaluation(cfg, dataset, {"mst_eps1": copied, "copy": copied.copy()})
    return {
        "checks": pd.read_csv(folder / "checks.csv"),
        "report": layout.report_path(folder).read_text(encoding="utf-8"),
        "card": (folder / "model_cards" / "mst_eps1.md").read_text(encoding="utf-8"),
    }


CASES = {
    case.__name__: case
    for case in (
        known_answers,
        roleless,
        collapsed,
        oversize_equalized,
        oversize_as_supplied,
        dp_rows_unknown,
    )
}


def main(argv: list[str]) -> None:
    case, config_path, folder, result_path = argv
    result = CASES[case](Path(config_path), Path(folder))
    with open(result_path, "wb") as f:
        pickle.dump(result, f)


if __name__ == "__main__":
    main(sys.argv[1:])
