"""Where outputs live on disk.

Since 0.46.0 everything one experiment produces is in one folder::

    <output root>/data_v_<version>/
      latest.json
      dataset/                    about the data, shared by every experiment
        reports/                  readiness, missing blocks, drift, validation, dependencies
        plots/                    data and imputation figures
        superseded/<UTC time>/
      exp_v_<id>/
        manifest.json
        config/                   config snapshots
        report.md
        released/                 the synthetic datasets to share
        generation/               synthetic CSVs as scored, record, search files
        evaluation/               tables, model cards, plot artifacts
        plots/                    generation/, hpo/, evaluation/
        cache/<stage>/            recomputable scratch and checkpoints
        superseded/<UTC time>/    what a rerun of any stage replaced

Experiments made before that keep their layout (one tree per stage:
``synthetic_data/``, ``evaluation/``, ``plots/``, ``experiments/``) until
``synthdata-migrate-layout`` moves them; see :mod:`synthdata.experiment`.

The functions here answer "where does this belong" from a stage folder
alone, so code that is handed ``generation.output_dir`` or
``evaluation.output_dir`` works with either layout: a stage folder named
after its stage inside an ``exp_v_<id>`` folder is in the experiment layout,
anything else (an experiment of the earlier layout, a bare folder in a test or
a notebook) keeps everything inside the stage folder, as before.
"""

import os
from pathlib import Path
from urllib.parse import quote

#: Stage folders of an experiment, by the name of the stage.
GENERATION, EVALUATION, PLOTS = "generation", "evaluation", "plots"
STAGE_FOLDERS = (GENERATION, EVALUATION, PLOTS)
#: Folders of the data-level outputs (``dataset/``).
DATASET_DIRNAME = "dataset"
DATASET_FOLDERS = ("reports", "plots")
EXPERIMENT_PREFIX = "exp_v_"
VERSION_PREFIX = "data_v_"
RELEASED_DIRNAME = "released"
CACHE_DIRNAME = "cache"
CONFIG_DIRNAME = "config"
REPORT_FILENAME = "report.md"
MANIFEST_FILENAME = "manifest.json"
#: Left in an experiment's ``config/`` folder (or in ``dataset/``) while
#: ``synthdata-migrate-layout`` is moving it; see :mod:`synthdata.migrate`.
MIGRATION_MARKER = "layout_migration.in_progress.json"


def link_target(path: str | Path, page_dir: str | Path) -> str:
    """``path`` as the target of a Markdown link on a page in ``page_dir``.

    Relative, with ``/`` separators, and percent-encoded: a space or a
    parenthesis in a file name would end the link early (a reader of the
    page, ``synthdata-migrate-layout`` and ``synthdata-export`` decode it).
    """
    return quote(Path(os.path.relpath(path, page_dir)).as_posix(), safe="/")


def experiment_root(stage_dir: str | Path) -> Path | None:
    """The experiment folder ``stage_dir`` is a stage of, or None (earlier layout, bare folder)."""
    stage_dir = Path(stage_dir)
    if stage_dir.name in STAGE_FOLDERS and stage_dir.parent.name.startswith(EXPERIMENT_PREFIX):
        return stage_dir.parent
    return None


def dataset_root(folder: str | Path) -> Path | None:
    """The ``dataset/`` folder ``folder`` is part of, or None."""
    folder = Path(folder)
    if (
        folder.name in DATASET_FOLDERS
        and folder.parent.name == DATASET_DIRNAME
        and folder.parent.parent.name.startswith(VERSION_PREFIX)
    ):
        return folder.parent
    return None


def archive_root(folder: str | Path) -> Path:
    """The folder whose ``superseded/`` keeps what a rerun replaces in ``folder``.

    One per experiment and one for the data-level outputs, so a rerun's
    archive holds the report, tables, figures and sets together with the paths
    they had relative to each other, and the links between them still resolve.
    """
    folder = Path(folder)
    return experiment_root(folder) or dataset_root(folder) or folder


def released_dir(generation_dir: str | Path) -> Path:
    """Where the shareable synthetic datasets of ``generation_dir`` are."""
    root = experiment_root(generation_dir)
    return (root if root is not None else Path(generation_dir)) / RELEASED_DIRNAME


def report_path(evaluation_dir: str | Path) -> Path:
    """Where the report of the evaluation in ``evaluation_dir`` is."""
    root = experiment_root(evaluation_dir)
    return (root if root is not None else Path(evaluation_dir)) / REPORT_FILENAME


def cache_dir(stage_dir: str | Path) -> Path:
    """Where ``stage_dir``'s recomputable files go (scratch, checkpoints, slot files).

    Nothing in it is a result: it can be deleted, at the cost of computing again.
    """
    root = experiment_root(stage_dir)
    if root is None:
        return Path(stage_dir)
    return root / CACHE_DIRNAME / Path(stage_dir).name
