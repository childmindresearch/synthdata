"""How sensitive each output file is, and what may leave the data environment.

The pipeline writes real rows, synthetic rows, tables that quote real values
and tables of model-level metrics into neighbouring folders. This module gives
every file one of five tiers, so a person deciding what to take out of the
data environment does not have to open each file to find out:

``real-rows``
    Real patient rows (splits, imputed data, scratch copies). Never leaves.
``synthetic-rows``
    Synthetic rows. ``released/`` is the release candidate, after the privacy
    section of the report has been read.
``real-detail``
    Not rows, but a real value, the name of a level that few rows hold, an
    exact count that can be small, or one column's real distribution (plots,
    logs, per-level tables). Stays unless a person has reviewed the file.
``aggregate``
    Model-level metrics, column names and whatever the user typed into the
    config. No count of fewer than ``disclosure.min_cell_count`` real rows and
    no level that fewer than that many rows hold is named. Fit for
    collaborators; not public, because it names columns.
``no-data``
    Timings, resource use, package versions, locks.

A tier is fixed per kind of file (:data:`RULES`) and is the worst case of what
that kind can hold, not a scan of one file's content. :func:`write_index`
lists every file of a run with its tier in ``sensitivity_index.csv``;
:func:`export` copies the files at or below a tier into one folder. A file no
rule matches is ``unclassified`` and treated as the most sensitive tier; the
integration tests fail when the pipeline writes one.

The ``aggregate`` tier applies primary suppression only (:func:`band_count`,
:func:`suppress_small`, :func:`band_share`): a small count is not printed, nor
a share that gives one away next to its total. It does not attempt
complementary suppression, so a small count can sometimes still be worked out
by subtracting printed counts from a printed total. Check an export against
the data environment's own output rules before it leaves.
"""

import csv
import dataclasses
import fnmatch
import io
import json
import math
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pandas as pd

from synthdata import layout
from synthdata.utils import (
    ERROR_LEFT_OUT,
    SEE_THE_LOG,
    SUPERSEDED_DIRNAME,
    ensure_dir,
    get_logger,
)

logger = get_logger(__name__)

INDEX_FILENAME = "sensitivity_index.csv"
#: Header of the report's file index, which only reports with tiers have.
REPORT_INDEX_HEADER = "| File | Tier | What it holds |"
#: What an output file left by a version without small-count suppression holds.
STALE_HOLDS = (
    "Written by a version that did not suppress small counts (before 0.43.0); "
    "re-run the stage that writes it before sharing"
)
#: What a shareable file holds in which a version before 0.55.2 stored an error's message.
ERROR_TEXT_HOLDS = (
    "Holds the message of an error (stored before 0.55.2), which can quote a real value; "
    "have a person read it before sharing"
)
INDEX_COLUMNS = ["area", "file", "tier", "holds", "folder"]

REAL_ROWS = "real-rows"
SYNTHETIC_ROWS = "synthetic-rows"
REAL_DETAIL = "real-detail"
AGGREGATE = "aggregate"
NO_DATA = "no-data"
UNCLASSIFIED = "unclassified"

#: Least to most sensitive. ``unclassified`` ranks with the most sensitive.
TIERS = (NO_DATA, AGGREGATE, REAL_DETAIL, SYNTHETIC_ROWS, REAL_ROWS)
_RANK = {tier: rank for rank, tier in enumerate(TIERS)} | {UNCLASSIFIED: len(TIERS)}
#: Tiers :func:`export` may copy. Rows never go through it.
EXPORTABLE_TIERS = (NO_DATA, AGGREGATE, REAL_DETAIL)

TIER_MEANING = {
    REAL_ROWS: "real patient rows; never leaves the data environment",
    SYNTHETIC_ROWS: "synthetic rows; only released/ leaves, after the privacy review",
    REAL_DETAIL: "real values, rare level names, exact small counts or one column's real "
    "distribution; stays unless reviewed by a person",
    AGGREGATE: "model-level metrics and column names, small counts suppressed; for "
    "collaborators, not public",
    NO_DATA: "timings, resource use, versions; nothing about the data",
    UNCLASSIFIED: "no rule matches this file; treat it as real patient rows",
}


# ---------------------------------------------------------------------------
# Small counts
# ---------------------------------------------------------------------------


def band_count(count: Any, min_cell_count: int) -> str:
    """``count`` as text, or ``<k`` when it is under ``min_cell_count``.

    Zero is banded too: printing 0 next to ``<k`` elsewhere would say which
    cells are not empty.
    """
    count = int(count)
    return f"<{min_cell_count}" if count < min_cell_count else str(count)


def share_gives_small_count(share: Any, total: Any, min_cell_count: int) -> bool:
    """Whether ``share`` of ``total`` rows, or the rest of them, is 1 to ``min_cell_count - 1`` rows.

    A share printed next to its total gives a count away as surely as the
    count itself, and so does its complement. Exact 0 and exact 1 are not
    small counts in this sense: "no row" and "every row" are what several
    checks exist to report (a column that is wholly missing, a block always
    missing as a whole).
    """
    if pd.isna(share) or pd.isna(total) or not math.isfinite(float(total)):
        return False
    part = round(float(share) * float(total))
    rest = round(float(total)) - part
    return 0 < part < min_cell_count or 0 < rest < min_cell_count


def band_share(share: Any, total: Any, min_cell_count: int, digits: int = 3) -> float | str:
    """``share`` rounded, or a bound (``<x`` or ``>x``) when it gives a small count away.

    ``total`` is the number of rows the share is taken over. See
    :func:`share_gives_small_count`.
    """
    if not share_gives_small_count(share, total, min_cell_count):
        return round(float(share), digits)
    # Over fewer than 2 * min_cell_count rows the bound would leave [0, 1]: say nothing.
    edge = min(min_cell_count / float(total), 1.0)
    if float(share) < 0.5:
        return f"<{math.ceil(edge * 10**digits) / 10**digits:g}"
    return f">{math.floor((1 - edge) * 10**digits) / 10**digits:g}"


def suppress_small(counts: pd.Series, min_cell_count: int) -> pd.Series:
    """``counts`` as nullable integers, blank where under ``min_cell_count``.

    For count columns of CSV tables, which stay numeric: a blank cell means
    "fewer than ``min_cell_count``".
    """
    values = pd.to_numeric(counts, errors="coerce")
    return values.where(values >= min_cell_count).astype("Int64")


def drop_small_groups(
    table: pd.DataFrame, count_columns: list[str], min_cell_count: int
) -> pd.DataFrame:
    """``table`` without the rows whose count is blank or under ``min_cell_count``.

    For tables with one row per group of real rows: a group smaller than
    ``min_cell_count`` in any of ``count_columns`` is left out altogether, so
    the shareable table neither counts nor names it.
    """
    counts = table[count_columns].apply(pd.to_numeric, errors="coerce")
    return table[(counts >= min_cell_count).all(axis=1)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rules: which tier each kind of file has
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Rule:
    """Files of one ``area`` whose path matches ``pattern`` have ``tier``.

    ``pattern`` is matched against the file's POSIX path relative to the
    area's folder with :func:`fnmatch.fnmatchcase`, where ``*`` also crosses
    ``/``. The first matching rule wins, so narrow rules come first.
    ``export`` is False for caches, checkpoints and locks, which
    :func:`export` leaves behind whatever their tier.

    ``written_with`` and ``contains`` guard a file kind whose name is older
    than its suppression of small counts: a copy left by an earlier version
    still names rare levels and exact counts. The file has the rule's tier
    only if the file named ``written_with`` sits next to it (this version
    writes the two together), or if its text has ``contains``; otherwise it is
    ``real-detail`` (:func:`classify`).

    ``error_text`` tells from a file's text whether a version before 0.55.2
    stored an error's message in it; such a file is ``real-detail`` too.
    """

    area: str
    pattern: str
    tier: str
    holds: str
    export: bool = True
    written_with: str | None = None
    contains: str | None = None
    error_text: Callable[[str], bool] | None = None


def _checks_hold_error_text(text: str) -> bool:
    """Whether a ``checks.csv`` quotes an error (:func:`synthdata.utils.shareable_error` does not)."""
    return any(
        row.get("check") in ("screens_ran", "data_checks_ran")
        and not str(row.get("detail") or "").endswith(SEE_THE_LOG)
        for row in csv.DictReader(io.StringIO(text))
    )


def _page_holds_error_text(text: str) -> bool:
    """Whether a report or model card quotes an error: of a check, or in the log-disparity table."""
    for line in text.splitlines():
        if re.search(r"`(screens_ran|data_checks_ran)` on .*\(limit ", line) and not (
            SEE_THE_LOG in line or ERROR_LEFT_OUT in line
        ):
            return True
    section = text.partition("\n### Log disparity\n")[2].partition("\n#")[0]
    has_errors = re.search(r"^\|.*\| error +\|", section, re.MULTILINE) is not None
    return has_errors and SEE_THE_LOG not in section


def _checkpoint_holds_error_text(text: str) -> bool:
    """Whether a SynthEval ``status.json`` quotes the error of a failed model."""
    return '"exception":' in text or '"traceback":' in text


def _manifest_holds_error_text(text: str) -> bool:
    """Whether a ``manifest.json`` quotes the error of a failed plot, or cannot be read."""
    try:
        runs = json.loads(text).get("runs", [])
        return any("error" in run for run in runs if run["stage"] == "generation_plot_failed")
    except (ValueError, AttributeError, KeyError, TypeError):
        return True


#: Area -> what its folder is, for the manual and the index.
#: The folders are those of the one-folder-per-experiment layout
#: (:mod:`synthdata.layout`); an experiment from before 0.46.0 has the same
#: areas in its per-stage trees, with ``released/``, the caches and each
#: ``superseded/`` inside the stage folders (the rules cover both).
AREAS = {
    "data": "data.data_dir/data_v_<version>",
    "imputation": "<output_dir>/data_v_<version>/dataset/reports",
    "dataset_plots": "<output_dir>/data_v_<version>/dataset/plots",
    "dataset": "<output_dir>/data_v_<version>/dataset (its own files only)",
    "dataset_superseded": "<output_dir>/data_v_<version>/dataset/superseded",
    "generation": "<experiment folder>/generation",
    "released": "<experiment folder>/released",
    "evaluation": "<experiment folder>/evaluation",
    "plots": "<experiment folder>/plots",
    "cache": "<experiment folder>/cache",
    "config": "<experiment folder>/config",
    "superseded": "<experiment folder>/superseded",
    "experiment": "<experiment folder> (its own files only: report, manifest, this index)",
    "experiments": "<output_dir>/data_v_<version> (its own files only)",
    "logs": "<output_dir>/logs",
    "profile": "<output_dir>/profile",
}

#: Areas whose subfolders belong to other areas (or other experiments): only
#: the files directly in the folder are listed.
_TOP_LEVEL_ONLY = frozenset({"experiments", "experiment", "dataset"})

_ARCHIVED = "Outputs of earlier runs that a later run replaced, kept as evidence"
_REPORT_HOLDS = "The report text; its figures are separate files"

_FIGURES = ("png", "pdf", "svg", "jpg", "jpeg", "html")

RULES: tuple[Rule, ...] = (
    # -- data folder: real rows unless listed -------------------------------
    Rule("data", "dataset_manifest.json", AGGREGATE, "Dataset version, column roles, fingerprints"),
    Rule("data", "split_report.csv", REAL_DETAIL, "Exact rows per level and split"),
    Rule("data", "*.imputation_cache_key.json", NO_DATA, "Imputation cache key", export=False),
    Rule("data", "*.lock", NO_DATA, "Lock file", export=False),
    Rule(
        "data",
        "scratch/*",
        REAL_ROWS,
        "Temporary files of a run, which can hold train rows",
    ),
    Rule("data", "*", REAL_ROWS, "Real rows: source cache, splits, imputed data"),
    # -- imputation reports ---------------------------------------------------
    Rule(
        "imputation",
        "data_readiness.csv",
        AGGREGATE,
        "Readiness findings per column; no level names, small counts banded",
        written_with="data_readiness_levels.csv",
    ),
    Rule(
        "imputation",
        "data_readiness_levels.csv",
        REAL_DETAIL,
        "The levels behind the readiness findings, with exact row counts",
    ),
    Rule(
        "imputation",
        "missing_blocks_summary.csv",
        AGGREGATE,
        "Missingness patterns: columns, label, shares; no rule values or small counts",
    ),
    Rule(
        "imputation",
        "missing_blocks.csv",
        REAL_DETAIL,
        "Missingness patterns with the rule's real values and exact row counts",
    ),
    Rule(
        "imputation",
        "imputation_validation_report.csv",
        REAL_DETAIL,
        "Per column: exact count of missing cells, observed mean and spread",
    ),
    Rule(
        "imputation",
        "imputation_drift.csv",
        REAL_DETAIL,
        "Per column: exact count of imputed cells and drift",
    ),
    Rule(
        "imputation",
        "dependencies*",
        REAL_DETAIL,
        "Column rules found in the data, with real values and supports",
    ),
    Rule(
        "imputation",
        "skip_logic_comparison.csv",
        REAL_DETAIL,
        "Skip-logic candidates with real values",
    ),
    Rule("imputation", INDEX_FILENAME, AGGREGATE, "This index"),
    # The archive of the earlier layout is inside the reports folder.
    Rule("imputation", "superseded/*", REAL_DETAIL, _ARCHIVED, export=False),
    # -- what is around the data-level reports and figures (0.46.0 layout) ------
    Rule("dataset", "layout_migration*.json", NO_DATA, "Paths moved by synthdata-migrate-layout"),
    # Of unknown age, so it can predate the suppression of small counts.
    Rule("dataset_superseded", "*", REAL_DETAIL, _ARCHIVED, export=False),
    # -- dataset plots ----------------------------------------------------------
    # The archive of the earlier layout is inside the figures folder.
    Rule("dataset_plots", "superseded/*", REAL_DETAIL, _ARCHIVED, export=False),
    Rule(
        "dataset_plots",
        "*",
        REAL_DETAIL,
        "Figures of the real columns: every level and extreme value is drawn",
    ),
    # -- generation -----------------------------------------------------------
    # First: an archive of the earlier layout is inside the stage folder, and
    # holds the synthetic sets a refit replaced.
    Rule("generation", "superseded/*", SYNTHETIC_ROWS, _ARCHIVED, export=False),
    Rule(
        "generation",
        "released/*_privacy.json",
        AGGREGATE,
        "Privacy record of a differentially private release: budget, unit, caveats",
    ),
    Rule(
        "generation",
        "released/*_recorded_values.csv",
        REAL_DETAIL,
        "Per column: exact share of real rows with a value, which can be a few rows",
    ),
    Rule(
        "generation",
        "released/*.csv",
        SYNTHETIC_ROWS,
        "Synthetic rows with missing values put back: the release candidate",
    ),
    Rule(
        "generation",
        "diagnostics/class_sampling.csv",
        REAL_DETAIL,
        "Rows wanted per class, which equal the real class counts",
    ),
    Rule(
        "generation",
        "generation_failures.json",
        REAL_DETAIL,
        "Error text of failed models; an error can quote data values",
    ),
    Rule("generation", "hpo_best_params.json", AGGREGATE, "Best hyperparameters per model"),
    Rule(
        "generation",
        "generation_record.json",
        AGGREGATE,
        "Settings and SHA-256 fingerprints of the data and of each synthetic file",
    ),
    Rule(
        "generation",
        "optuna_studies.db*",
        REAL_DETAIL,
        "Optuna trials: settings, scores and the error text of failed trials",
    ),
    Rule("generation", "untuned_fit_seconds.json", NO_DATA, "Fit times of the untuned models"),
    Rule("generation", "gpu_slots/*", NO_DATA, "Which fit ran on which GPU and for how long"),
    Rule(
        "generation",
        "synthcity_workspace/*",
        AGGREGATE,
        "Cached metric scores of HPO trials",
        export=False,
    ),
    Rule("generation", "*.lock", NO_DATA, "Lock file", export=False),
    Rule("generation", "*.csv", SYNTHETIC_ROWS, "Synthetic rows, imputed (what evaluation scores)"),
    # -- evaluation -----------------------------------------------------------
    # First: whatever an earlier evaluation left is of unknown age, so it can
    # predate the suppression of small counts.
    Rule(
        "evaluation",
        "superseded/*",
        REAL_DETAIL,
        "Files of earlier evaluations that the current one no longer produces, kept as evidence",
        export=False,
    ),
    Rule(
        "evaluation",
        "dataset_sizes.csv",
        AGGREGATE,
        "Each scored dataset's origin, rows supplied, rows scored and the reference row count",
    ),
    Rule(
        "evaluation",
        "report.md",
        AGGREGATE,
        _REPORT_HOLDS,
        contains=REPORT_INDEX_HEADER,
        error_text=_page_holds_error_text,
    ),
    Rule(
        "evaluation",
        "model_cards/*.md",
        AGGREGATE,
        "One model card per candidate model",
        error_text=_page_holds_error_text,
    ),
    Rule(
        "evaluation",
        "privacy_subgroups.csv",
        AGGREGATE,
        "Membership AUC per protected group; groups under the minimum count left out",
        written_with="privacy_subgroups_detail.csv",
    ),
    Rule(
        "evaluation",
        "privacy_subgroups_detail.csv",
        REAL_DETAIL,
        "Membership AUC for every protected group, with exact patient counts",
    ),
    Rule(
        "evaluation",
        "dependency_violations.csv",
        AGGREGATE,
        "Share of rows breaking each accepted rule, per model",
    ),
    Rule(
        "evaluation",
        "evaluation_artifacts-v1/manifest.json",
        NO_DATA,
        "Checksums of the plot inputs",
        export=False,
    ),
    Rule(
        "evaluation",
        "evaluation_artifacts-v1/log_disparity/*",
        REAL_DETAIL,
        "Exact real counts of every protected group by outcome cell",
    ),
    Rule(
        "evaluation",
        "syntheval_benchmark/*status.json",
        AGGREGATE,
        "Whether SynthEval finished for a model",
        export=False,
        error_text=_checkpoint_holds_error_text,
    ),
    Rule(
        "evaluation",
        "syntheval_benchmark/*",
        AGGREGATE,
        "SynthEval's raw results per model",
        export=False,
    ),
    Rule(
        "evaluation",
        "synthcity_workspace/*",
        AGGREGATE,
        "Cached synthcity metric scores",
        export=False,
    ),
    Rule("evaluation", "syntheval_preset.json", AGGREGATE, "The SynthEval metrics that ran"),
    # One per class of a 3+ class target, or one for binary_target: the same
    # fixed metric settings (syntheval_eval.build_binary_preset), nothing from the data.
    *(
        Rule("evaluation", name, AGGREGATE, "The two-class SynthEval metrics that ran")
        for name in ("syntheval_ovr_*_preset.json", "syntheval_binary_target_preset.json")
    ),
    Rule("evaluation", "*.lock", NO_DATA, "Lock file", export=False),
    Rule(
        "evaluation",
        "feature_importance.csv",
        REAL_DETAIL,
        "Importance of every feature to predictive models, by column name",
    ),
    Rule(
        "evaluation",
        "checks.csv",
        AGGREGATE,
        "Metric table: one value per model and metric",
        error_text=_checks_hold_error_text,
    ),
    # Named one by one: a new table is unclassified until someone decides its tier.
    *(
        Rule("evaluation", name, AGGREGATE, "Metric table: one value per model and metric")
        for name in (
            "combined_evaluation.csv",
            "fairness_gaps.csv",
            "fairness_gaps_by_group.csv",
            "feature_importance_agreement.csv",
            "feature_importance_ceiling.csv",
            "metric_directions.csv",
            "ovr_per_class.csv",
            "primary_metrics.csv",
            "privacy_attacks.csv",
            "ranking_agreement.csv",
            "ranking_agreement_ceiling.csv",
            "ranking_agreement_models.csv",
            "ranking_summary.csv",
            "tstr_holdout.csv",
            "unranked_datasets.csv",
        )
    ),
    # -- experiment plots -------------------------------------------------------
    Rule(
        "plots",
        "generation/column_differences.csv",
        AGGREGATE,
        "Distance between real and synthetic, per column and model",
    ),
    Rule("plots", "superseded/*", REAL_DETAIL, _ARCHIVED, export=False),
    Rule("plots", "*.lock", NO_DATA, "Lock file", export=False),
    Rule(
        "plots",
        "generation/*",
        REAL_DETAIL,
        "Real against synthetic distribution of each column",
    ),
    Rule(
        "plots",
        "evaluation/log_disparity/*",
        REAL_DETAIL,
        "Names every protected group by outcome cell, however few rows it has",
    ),
    Rule(
        "plots",
        "evaluation/syntheval_plots/*",
        REAL_DETAIL,
        "SynthEval's own figures, which draw real values",
    ),
    Rule(
        "plots",
        "evaluation/top_features.*",
        REAL_DETAIL,
        "Names the features predictive models rely on, on real and synthetic data",
    ),
    *(
        Rule("plots", f"evaluation/*.{suffix}", AGGREGATE, "Metric figures: one mark per model")
        for suffix in _FIGURES
    ),
    *(
        Rule("plots", f"hpo/*.{suffix}", AGGREGATE, "Hyperparameter search history")
        for suffix in _FIGURES
    ),
    # -- experiment record ------------------------------------------------------
    Rule(
        "experiment",
        "manifest.json",
        AGGREGATE,
        "What each stage ran: code, packages, paths",
        error_text=_manifest_holds_error_text,
    ),
    Rule(
        "experiment",
        "config_snapshot*.json",
        AGGREGATE,
        "The configuration: column names and the levels it lists",
    ),
    Rule("experiment", INDEX_FILENAME, AGGREGATE, "This index"),
    Rule(
        "experiment",
        "report.md",
        AGGREGATE,
        _REPORT_HOLDS,
        contains=REPORT_INDEX_HEADER,
        error_text=_page_holds_error_text,
    ),
    # -- the folders of an experiment outside its stage folders (0.46.0 layout) --
    Rule(
        "released",
        "*_privacy.json",
        AGGREGATE,
        "Privacy record of a differentially private release: budget, unit, caveats",
    ),
    Rule(
        "released",
        "*_recorded_values.csv",
        REAL_DETAIL,
        "Per column: exact share of real rows with a value, which can be a few rows",
    ),
    Rule(
        "released",
        "*.csv",
        SYNTHETIC_ROWS,
        "Synthetic rows with missing values put back: the release candidate",
    ),
    Rule(
        "config",
        "config_snapshot*.json",
        AGGREGATE,
        "The configuration: column names and the levels it lists",
    ),
    Rule("config", "layout_migration*.json", NO_DATA, "Paths moved by synthdata-migrate-layout"),
    Rule(
        "cache",
        "generation/gpu_slots/*",
        NO_DATA,
        "Which fit ran on which GPU and for how long",
        export=False,
    ),
    Rule(
        "cache",
        "generation/synthcity_workspace/*",
        AGGREGATE,
        "Cached metric scores of HPO trials",
        export=False,
    ),
    Rule(
        "cache",
        "evaluation/syntheval_benchmark/*status.json",
        AGGREGATE,
        "Whether SynthEval finished for a model",
        export=False,
        error_text=_checkpoint_holds_error_text,
    ),
    Rule(
        "cache",
        "evaluation/syntheval_benchmark/*",
        AGGREGATE,
        "SynthEval's raw results per model",
        export=False,
    ),
    Rule(
        "cache",
        "evaluation/synthcity_workspace/*",
        AGGREGATE,
        "Cached synthcity metric scores",
        export=False,
    ),
    Rule("cache", "*.lock", NO_DATA, "Lock file", export=False),
    # The whole experiment's archive: it can hold the synthetic sets a refit
    # replaced, and reports and tables of unknown age.
    Rule("superseded", "*", SYNTHETIC_ROWS, _ARCHIVED, export=False),
    Rule("experiments", "latest.json", NO_DATA, "Id of the latest experiment", export=False),
    # -- logs -------------------------------------------------------------------
    Rule("logs", "*_resources.csv", NO_DATA, "Memory, CPU and GPU use over time"),
    Rule("logs", "*_resources_by_task.csv", NO_DATA, "Memory, CPU and GPU use per task"),
    Rule("logs", "run.lock", NO_DATA, "Lock file", export=False),
    Rule("logs", "run.owner", NO_DATA, "Process holding the run lock", export=False),
    Rule(
        "logs",
        "*_run.log",
        REAL_DETAIL,
        "Everything the stages printed; a warning or error can quote data values",
    ),
    Rule("logs", "*_dashboard.html", REAL_DETAIL, "Status page, which shows log lines"),
    # -- HPO profiling ------------------------------------------------------------
    Rule(
        "profile",
        "synthcity_workspace/*",
        REAL_ROWS,
        "synthcity cache; not checked file by file, so treated as rows",
        export=False,
    ),
    Rule(
        "profile",
        "optuna_profile.db*",
        REAL_DETAIL,
        "Optuna trials: settings, scores and the error text of failed trials",
    ),
    Rule(
        "profile",
        "trials.csv",
        REAL_DETAIL,
        "One row per trial; a failed trial's error message can quote data values",
    ),
    Rule("profile", "superseded/*", REAL_DETAIL, _ARCHIVED, export=False),
    Rule("profile", "system.json", AGGREGATE, "Machine, library versions and split sizes"),
    Rule("profile", "summary.csv", NO_DATA, "Fit time and peak memory per model"),
    Rule("profile", "gpu.csv", NO_DATA, "GPU use over time"),
)


def _find_rule(area: str, relative: str) -> Rule | None:
    for rule in RULES:
        if rule.area == area and fnmatch.fnmatchcase(relative, rule.pattern):
            return rule
    return None


def _holds_error_text(rule: Rule, path: Path, check_text: bool) -> bool:
    if rule.error_text is None or not check_text:
        return False
    try:
        return rule.error_text(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, csv.Error):
        return True


def _is_stale(rule: Rule, path: Path, check_text: bool) -> bool:
    """Whether ``path`` was left by a version before its rule's suppression (see :class:`Rule`)."""
    if rule.written_with is not None and not path.with_name(rule.written_with).exists():
        return True
    if rule.contains is not None and check_text:
        try:
            return rule.contains not in path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True
    return False


def classify(
    area: str,
    relative_path: str | Path,
    folder: str | Path | None = None,
    check_text: bool = True,
) -> tuple[str, str]:
    """``(tier, what it holds)`` of a file, by its area and path inside the area.

    With ``folder`` (the area's folder) the file on disk is also checked for
    being a leftover of a version that did not suppress small counts, or that
    stored an error's message in it; such a file is ``real-detail``. ``check_text`` False skips the checks that read
    the file, for a file that is about to be rewritten.
    """
    rule = _find_rule(area, Path(relative_path).as_posix())
    if rule is None:
        return UNCLASSIFIED, TIER_MEANING[UNCLASSIFIED]
    if folder is not None and _RANK[rule.tier] < _RANK[REAL_DETAIL]:
        path = Path(folder) / relative_path
        if _is_stale(rule, path, check_text):
            return REAL_DETAIL, STALE_HOLDS
        if _holds_error_text(rule, path, check_text):
            return REAL_DETAIL, ERROR_TEXT_HOLDS
    return rule.tier, rule.holds


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------


def data_folder(cfg) -> Path:
    """``data.data_dir/data_v_<version>``, where the dataset's real rows are cached."""
    from synthdata.experiment import dataset_version_scope

    return Path(cfg.data.data_dir) / dataset_version_scope(cfg)


def area_folders(cfg, experiment=None, data_dir: str | Path | None = None) -> dict[str, Path]:
    """The folder of each area for this config, and for ``experiment`` if given.

    Call it before a script nests the output folders under the experiment, or
    pass the experiment: its folders are used for the three stage areas.
    """
    from synthdata.experiment import dataset_dirs, output_root

    folders: dict[str, Path] = {}
    if data_dir is not None:
        folders["data"] = Path(data_dir)
    reports, figures = dataset_dirs(cfg)
    if experiment is not None:
        reports = Path(experiment.imputation_dir or reports)
        figures = Path(getattr(experiment, "dataset_plots_dir", None) or figures)
    folders |= dataset_area_folders(reports, figures)
    if experiment is not None:
        folders |= experiment_area_folders(
            experiment.generation_dir,
            experiment.evaluation_dir,
            experiment.plots_dir,
            experiment.manifest_path,
        )
    folders["logs"] = output_root(cfg) / "logs"
    folders["profile"] = output_root(cfg) / "profile"
    return folders


def dataset_area_folders(reports: str | Path, figures: str | Path) -> dict[str, Path]:
    """The areas of the data-level outputs, given their reports and figures folders."""
    folders = {"imputation": Path(reports), "dataset_plots": Path(figures)}
    dataset = layout.dataset_root(reports)
    if dataset is not None:
        folders["dataset"] = dataset
        folders["dataset_superseded"] = dataset / SUPERSEDED_DIRNAME
    return folders


def experiment_area_folders(
    generation_dir: str | Path,
    evaluation_dir: str | Path,
    plots_dir: str | Path,
    manifest_path: str | Path | None = None,
) -> dict[str, Path]:
    """The areas of one experiment, in the layout its stage folders are in.

    In the one-folder-per-experiment layout the shareable sets, the caches,
    the config snapshots and the archive are folders of their own next to the
    stage folders; before 0.46.0 they were inside the stage folders, where the
    stage areas' rules cover them.
    """
    folders = {
        "generation": Path(generation_dir),
        "evaluation": Path(evaluation_dir),
        "plots": Path(plots_dir),
    }
    root = layout.experiment_root(evaluation_dir)
    if root is not None:
        folders |= {
            "released": root / layout.RELEASED_DIRNAME,
            "cache": root / layout.CACHE_DIRNAME,
            "config": root / layout.CONFIG_DIRNAME,
            "superseded": root / SUPERSEDED_DIRNAME,
            "experiment": root,
            "experiments": root.parent,
        }
    elif manifest_path is not None:
        folders["experiment"] = Path(manifest_path).parent
        folders["experiments"] = Path(manifest_path).parents[1]
    return folders


def build_index(folders: dict[str, Path], relative_to: Path | None = None) -> pd.DataFrame:
    """One row per file under ``folders``: area, path in the area, tier, what it holds.

    ``folder`` is the area's folder, relative to ``relative_to`` (the folder
    the index is written to) so the index still reads right after the output
    tree is moved.
    """
    rows = []
    for area, folder in folders.items():
        folder = Path(folder)
        if not folder.is_dir():
            continue
        shown = (
            Path(os.path.relpath(folder, relative_to)).as_posix()
            if relative_to is not None
            else folder.as_posix()
        )
        found = folder.glob("*") if area in _TOP_LEVEL_ONLY else folder.rglob("*")
        for path in sorted(p for p in found if p.is_file()):
            relative = path.relative_to(folder).as_posix()
            tier, holds = classify(area, relative, folder)
            rows.append(
                {"area": area, "file": relative, "tier": tier, "holds": holds, "folder": shown}
            )
    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    order = index["tier"].map(_RANK)
    return (
        index.assign(_rank=-order)
        .sort_values(["_rank", "area", "file"], kind="stable")
        .drop(columns="_rank")
        .reset_index(drop=True)
    )


def write_index(cfg, experiment=None, data_dir: str | Path | None = None) -> Path:
    """Write ``sensitivity_index.csv`` for this run and return its path.

    With an experiment it goes next to ``manifest.json`` and lists every area;
    without one (``synthdata-impute``) it goes to the imputation folder and
    lists the data, imputation, dataset-plot and log folders. Each call lists
    the files that exist now, so every stage ends by calling it.
    """
    folders = area_folders(cfg, experiment, data_dir)
    target = folders["experiment"] if experiment is not None else folders["imputation"]
    ensure_dir(target)
    path = target / INDEX_FILENAME
    # The index lists itself, so it has to exist before the folders are read.
    if not path.exists():
        pd.DataFrame(columns=INDEX_COLUMNS).to_csv(path, index=False)
    index = build_index(folders, relative_to=target)
    index.to_csv(path, index=False)
    counts = index["tier"].value_counts()
    logger.info(
        "Sensitivity index: %s (%s)",
        path,
        ", ".join(f"{int(counts[t])} {t}" for t in (*reversed(TIERS), UNCLASSIFIED) if t in counts),
    )
    unclassified = index[index["tier"] == UNCLASSIFIED]
    if not unclassified.empty:
        logger.warning(
            "%d file(s) have no sensitivity rule and are treated as real rows: %s%s. Add a "
            "rule to synthdata/sensitivity.py.",
            len(unclassified),
            ", ".join((unclassified["area"] + "/" + unclassified["file"]).head(5)),
            ", ..." if len(unclassified) > 5 else "",
        )
    return path


def write_index_safely(cfg, experiment=None, data_dir: str | Path | None = None) -> Path | None:
    """:func:`write_index` for the end of a stage: a failure is logged, not raised.

    The index is a listing of files that already exist, so failing to write it
    must not turn a finished stage (hours of fitting) into a failed one.
    """
    try:
        return write_index(cfg, experiment, data_dir)
    except Exception:
        logger.exception(
            "Could not write %s; the stage's own outputs are unaffected", INDEX_FILENAME
        )
        return None


def tier_of_path(
    path: str | Path, folders: dict[str, Path], check_text: bool = True
) -> tuple[str, str] | None:
    """``(area, tier)`` of ``path`` if it lies in one of ``folders``, else None.

    The deepest folder containing the path decides, since some area folders
    sit inside others. ``check_text`` is passed to :func:`classify`.
    """
    path = Path(os.path.abspath(path))
    best: tuple[int, str, str, Path] | None = None
    for area, folder in folders.items():
        folder = Path(os.path.abspath(folder))
        if area in _TOP_LEVEL_ONLY and path.parent != folder:
            continue
        if path == folder or folder in path.parents:
            depth = len(folder.parts)
            if best is None or depth > best[0]:
                relative = path.relative_to(folder).as_posix() if path != folder else ""
                best = (depth, area, relative, folder)
    if best is None:
        return None
    _, area, relative, folder = best
    if not relative or not path.is_file():
        return area, classify(area, relative)[0]
    return area, classify(area, relative, folder, check_text)[0]


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")


def _rewrite_markdown(text: str, source: Path, destination: Path, exported: dict[Path, Path]):
    """``text`` with links to exported files re-pointed and the others written out as text.

    ``exported`` maps each source file to its copy, and each source folder
    that had a file copied to the folder of the copies. A figure that is not
    exported becomes a line saying so; a link that is not exported keeps its
    label, followed by "(not exported)".
    """

    def resolve(target: str) -> Path | None:
        if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            return None
        return Path(os.path.abspath(source.parent / unquote(target.split("#", 1)[0])))

    def relink(target: str) -> str | None:
        original = resolve(target)
        if original is None:
            return target
        if original in exported:
            return layout.link_target(exported[original], destination.parent)
        return None

    def image(match: re.Match) -> str:
        target = relink(match.group(2))
        if target is None:
            return f"_Figure not exported: {match.group(1)}_"
        return f"![{match.group(1)}]({target})"

    def link(match: re.Match) -> str:
        target = relink(match.group(2))
        if target is None:
            return f"{match.group(1)} (not exported)"
        return f"[{match.group(1)}]({target})"

    return _LINK.sub(link, _IMAGE.sub(image, text))


def export(
    cfg,
    experiment,
    destination: str | Path,
    max_tier: str = AGGREGATE,
    data_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Copy every file at or below ``max_tier`` into ``destination``; return what was copied.

    Files land in ``<destination>/<area>/<path in the area>``. Markdown files
    (``report.md``, the model cards) are rewritten so that a link or figure
    whose file was not copied reads as plain text, which gives the report
    without its plots at the default tier. Caches, checkpoints and locks are
    left behind. ``destination`` gets its own ``sensitivity_index.csv`` of the
    copied files. Rows (real or synthetic) cannot be exported here.
    """
    if max_tier not in EXPORTABLE_TIERS:
        raise ValueError(
            f"max_tier must be one of {list(EXPORTABLE_TIERS)}, got {max_tier!r}: rows are "
            "never exported by this command (synthetic rows to share are in released/)"
        )
    destination = Path(os.path.abspath(destination))
    folders = area_folders(cfg, experiment, data_dir)
    for area, folder in folders.items():
        folder = Path(os.path.abspath(folder))
        if destination == folder or folder in destination.parents:
            raise ValueError(
                f"the export folder {destination} is inside the {area} folder {folder}; "
                "choose a folder outside the pipeline's data and output folders"
            )
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"the export folder {destination} is not empty")

    index = build_index(folders)
    unclassified = index[index["tier"] == UNCLASSIFIED]
    if not unclassified.empty:
        logger.warning(
            "%d file(s) have no sensitivity rule and are not exported: %s",
            len(unclassified),
            ", ".join((unclassified["area"] + "/" + unclassified["file"]).head(5)),
        )
    stale = index[index["holds"] == STALE_HOLDS]
    if not stale.empty:
        logger.warning(
            "%d file(s) were written by a version that did not suppress small counts and are "
            "treated as real-detail; re-run their stage to share them: %s",
            len(stale),
            ", ".join(stale["area"] + "/" + stale["file"]),
        )
    quoted = index[index["holds"] == ERROR_TEXT_HOLDS]
    if not quoted.empty:
        logger.warning(
            "%d file(s) hold an error's message and are treated as real-detail: %s",
            len(quoted),
            ", ".join(quoted["area"] + "/" + quoted["file"]),
        )
    limit = _RANK[max_tier]
    plan: dict[Path, Path] = {}
    kept = []
    for area, file, tier, holds, folder in index.itertuples(index=False, name=None):
        rule = _find_rule(area, file)
        if rule is None or not rule.export or _RANK[tier] > limit:
            continue
        source = Path(os.path.abspath(Path(folder) / file))
        plan[source] = destination / area / file
        kept.append((area, file, tier, holds, folder))
    # A link to a folder (the model cards) follows the folder's copied files.
    links: dict[Path, Path] = dict(plan)
    for source, target in plan.items():
        for source_parent, target_parent in zip(source.parents, target.parents, strict=False):
            if target_parent == destination:
                break
            links.setdefault(source_parent, target_parent)

    ensure_dir(destination)
    for source, target in plan.items():
        ensure_dir(target.parent)
        if source.suffix.lower() == ".md":
            text = source.read_text(encoding="utf-8")
            target.write_text(_rewrite_markdown(text, source, target, links), encoding="utf-8")
        else:
            shutil.copy2(source, target)

    copied = pd.DataFrame(kept, columns=INDEX_COLUMNS)
    copied["folder"] = copied["area"]
    copied.to_csv(destination / INDEX_FILENAME, index=False)
    counts = copied["tier"].value_counts() if len(copied) else pd.Series(dtype=int)
    logger.info(
        "Exported %d file(s) up to tier %r to %s (%s); %d file(s) stayed behind",
        len(copied),
        max_tier,
        destination,
        ", ".join(f"{int(n)} {t}" for t, n in counts.items()) or "none",
        len(index) - len(copied),
    )
    return copied


def tier_table_markdown() -> str:
    """The tiers and their meaning as a Markdown table (most sensitive first)."""
    lines = ["| Tier | Meaning |", "| --- | --- |"]
    lines += [f"| `{tier}` | {TIER_MEANING[tier]} |" for tier in reversed(TIERS)]
    return "\n".join(lines)


__all__ = [
    "AGGREGATE",
    "AREAS",
    "EXPORTABLE_TIERS",
    "INDEX_FILENAME",
    "NO_DATA",
    "REAL_DETAIL",
    "REAL_ROWS",
    "RULES",
    "SYNTHETIC_ROWS",
    "TIERS",
    "UNCLASSIFIED",
    "Rule",
    "area_folders",
    "band_count",
    "band_share",
    "share_gives_small_count",
    "drop_small_groups",
    "build_index",
    "classify",
    "data_folder",
    "export",
    "suppress_small",
    "tier_of_path",
    "tier_table_markdown",
    "write_index",
    "write_index_safely",
]
