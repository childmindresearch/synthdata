"""``report.md``: the one page to open after a run.

It summarizes the outcome first (recommended model, how it compares with the
baselines, what to be careful about), then walks through ranking, fidelity,
utility, privacy evidence, fairness and data preparation, embedding every plot that
exists and linking every table behind it. Each section shows its main result;
explanations and detail are in collapsed blocks (:func:`_fold`). A file index at the end lists every
output of the run. ``synthdata-evaluate`` writes it and ``synthdata-plot``
rewrites it once the plots exist; tables the caller did not pass (the
ranking summary with its bootstrap intervals among them) are read back from
the evaluation directory, so both writes give the same page.
"""

import contextlib
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from synthdata import layout, sensitivity
from synthdata.config import Config
from synthdata.data import Dataset
from synthdata.evaluation import feature_importance, ranking_agreement, sizes
from synthdata.evaluation.baselines import is_baseline
from synthdata.evaluation.catalog import HOLDOUT_CORRELATION_METRIC, METRIC_TYPES
from synthdata.evaluation.checks import LEARNED_SHARES_DETAIL, without_error_text
from synthdata.evaluation.combine import (
    UNRANKED_FILENAME,
    mean_and_interval,
    simple_rank_summary,
    summarize_replicates,
)
from synthdata.evaluation.fairness_gaps import FAIRNESS_GAP_METRICS, FAIRNESS_SIGNAL_COLUMN
from synthdata.evaluation.model_cards import _REWRITTEN, CARDS_DIRNAME, write_model_cards
from synthdata.evaluation.primary import (
    BEST_ANCHOR,
    COPY,
    NOISE_NONE,
    NOISE_OFF,
    NOISE_SEEDS,
    PRIMARY_FILENAME,
    pareto_dims,
    primary_table,
)
from synthdata.evaluation.privacy_attacks import (
    ANONYMETER_METRICS,
    MEMBERSHIP_METRICS,
    SUBGROUP_MIN_PATIENTS,
    SUBGROUP_PRIVACY_METRICS,
)
from synthdata.sensitivity import band_count, drop_small_groups
from synthdata.utils import (
    SEE_THE_LOG,
    SUPERSEDED_DIRNAME,
    get_logger,
    model_sort_key,
    split_replicate_name,
    versioned_write,
)

logger = get_logger(__name__)

_IMAGE_SUFFIXES = (".png", ".svg", ".jpg", ".jpeg")
#: Images taller than this (pixels) are linked, not embedded: a per-column
#: grid of a wide dataset is thousands of panels tall and buries the report.
MAX_EMBED_HEIGHT_PX = 3000


def _png_height(path: Path) -> int | None:
    """Pixel height from a PNG header, or None when ``path`` is not a PNG."""
    try:
        with open(path, "rb") as f:
            header = f.read(24)
    except OSError:
        return None
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return int.from_bytes(header[20:24], "big")


_DIMS = ("overall", *METRIC_TYPES)


def _front_dims(summary) -> list:
    """The dimensions the Pareto front of ``summary`` was taken over."""
    if summary is None:
        return []
    return pareto_dims(d for d in METRIC_TYPES if f"{d}_mean" in summary)


def _front_text(dims: list) -> str:
    """ "fidelity, utility and privacy" (or the two the run has)."""
    if not dims:
        # A summary without type scores (written by hand, or by a version
        # that named the front's dimensions differently).
        return "the front's scores"
    return ", ".join(dims[:-1]) + " and " + dims[-1]


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt_metric(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a flat (single-level-column) DataFrame as a Markdown table.

    Avoids depending on the optional ``tabulate`` package that
    ``pandas.DataFrame.to_markdown`` requires (not part of this repo's core
    dependency set).
    """
    if df.empty:
        return "_(no data)_"
    headers = [str(c) for c in df.columns]

    def _fmt(value) -> str:
        if isinstance(value, float):
            return f"{value:.4g}" if pd.notna(value) else "NaN"
        return str(value)

    rows = [[_fmt(v) for v in row] for row in df.itertuples(index=False, name=None)]
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *row_lines])


class _Links:
    """Builds links relative to the directory ``report.md`` is written to."""

    def __init__(self, report_dir: Path):
        self.report_dir = report_dir

    def rel(self, path: Path) -> str:
        return layout.link_target(path, self.report_dir)

    def file(self, path: Path, label: str | None = None) -> str:
        return f"[{label or path.name}]({self.rel(path)})"

    def maybe(self, path: Path, label: str | None = None) -> str:
        """A link when ``path`` exists, else the name marked as not produced."""
        if path.exists():
            return self.file(path, label)
        return f"`{label or path.name}` (not produced this run)"

    def plots(self, directory: Path, pattern: str = "*", embed_large: bool = False) -> list[str]:
        """Images in ``directory`` embedded inline, interactive HTML pages linked.

        A PNG taller than MAX_EMBED_HEIGHT_PX is linked instead of embedded,
        unless ``embed_large``.
        """
        if not directory.is_dir():
            return []
        lines = []
        for path in sorted(directory.glob(pattern)):
            title = path.stem.replace("_", " ")
            if path.suffix.lower() in _IMAGE_SUFFIXES:
                height = _png_height(path)
                if not embed_large and height is not None and height > MAX_EMBED_HEIGHT_PX:
                    lines += [f"- {self.file(path, title)} (large figure, open it on its own)", ""]
                else:
                    lines += [f"**{title}**", "", f"![{title}]({self.rel(path)})", ""]
            elif path.suffix.lower() == ".html":
                lines += [f"- {self.file(path, title + ' (interactive)')}", ""]
        return lines


class _Paths:
    """Where each stage of this run wrote its outputs."""

    def __init__(self, cfg: Config, dataset: Dataset, experiment, evaluation_dir: Path):
        from synthdata.experiment import dataset_dirs

        self.evaluation = evaluation_dir
        self.generation = Path(cfg.generation.output_dir)
        self.released = layout.released_dir(self.generation)
        self.plots = Path(cfg.plots.output_dir)
        self.evaluation_plots = self.plots / "evaluation"
        #: Checkpoints and scratch of the evaluation (not results).
        self.cache = layout.cache_dir(evaluation_dir)
        # The scripts point the stage folders of the config at the experiment
        # before evaluating, so what is shared by every experiment is taken
        # from the experiment when there is one.
        reports, figures = dataset_dirs(cfg)
        self.dataset_plots = Path(getattr(experiment, "dataset_plots_dir", None) or figures)
        data_dir = getattr(dataset, "data_dir", None)
        self.data = Path(data_dir) if data_dir else None
        self.imputation = Path(getattr(experiment, "imputation_dir", None) or reports)
        manifest = getattr(experiment, "manifest_path", None)
        self.manifest = Path(manifest) if manifest else None
        config_dir = getattr(experiment, "config_dir", None)
        self.config = (
            Path(config_dir) if config_dir else self.manifest.parent if self.manifest else None
        )


def _saved_ranking_summary(evaluation_dir: Path, combined: pd.DataFrame) -> pd.DataFrame | None:
    """``ranking_summary.csv`` as evaluation wrote it, or None when it is missing,
    unreadable or not about the models of ``combined``."""
    path = evaluation_dir / "ranking_summary.csv"
    if not path.exists():
        return None
    try:
        summary = pd.read_csv(path, index_col=0)
    except (ValueError, pd.errors.ParserError) as exc:
        logger.warning("[report] could not read %s: %s", path, exc)
        return None
    # The summary must be about this evaluation table: the same models with
    # the same mean overall score (an evaluation stopped between writing the
    # two files leaves a summary of the one before).
    key = ("__all__", "overall", "rank")
    matches = "overall_mean" in summary.columns and key in combined.columns
    if matches:
        models = [split_replicate_name(str(name))[0] for name in combined.index]
        means = combined[key].astype(float).groupby(models).mean()
        summary.index = summary.index.astype(str)
        matches = set(summary.index) == set(means.index) and np.allclose(
            summary["overall_mean"].astype(float).reindex(means.index),
            means,
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )
    if not matches:
        logger.warning(
            "[report] %s is not about the models and scores of the evaluation table; the "
            "ranking intervals are recomputed from the seed replicates",
            path,
        )
        return None
    summary.index.name = "model"
    return summary


def _load_extras(evaluation_dir: Path, combined: pd.DataFrame, extras: dict) -> dict:
    """Fill tables the caller did not pass from the files evaluation wrote."""
    extras = dict(extras)
    if extras.get("ranking_summary") is None:
        # The summary evaluation saved holds the ranking bootstrap's intervals,
        # ties and Pareto columns, which cannot be rebuilt from the combined
        # table. Recomputing here gave a report rewritten by synthdata-plot
        # Student-t intervals and Welch ties in their place.
        extras["ranking_summary"] = _saved_ranking_summary(evaluation_dir, combined)
    if extras.get("ranking_summary") is None and (
        ("__all__", "overall", "rank") in combined.columns
    ):
        extras["ranking_summary"] = summarize_replicates(combined)
    readers = {
        "tstr_table": ("tstr_holdout.csv", {"index_col": 0}),
        "fairness_gaps": ("fairness_gaps.csv", {"index_col": 0}),
        "ovr_per_class": ("ovr_per_class.csv", {"index_col": 0, "header": [0, 1]}),
        "privacy_attacks": ("privacy_attacks.csv", {}),
        "privacy_subgroups": ("privacy_subgroups.csv", {}),
        "ranking_agreement": (ranking_agreement.AGREEMENT_FILENAME, {}),
        "ranking_agreement_ceiling": (ranking_agreement.CEILING_FILENAME, {}),
        "feature_importance_agreement": (feature_importance.AGREEMENT_FILENAME, {}),
        "feature_importance_ceiling": (feature_importance.CEILING_FILENAME, {}),
        "checks": ("checks.csv", {}),
        "dataset_sizes": (sizes.SIZES_FILENAME, {}),
        "unranked": (UNRANKED_FILENAME, {"index_col": 0, "header": [0, 1, 2]}),
    }
    for key, (name, kwargs) in readers.items():
        path = evaluation_dir / name
        if extras.get(key) is None and path.exists():
            try:
                extras[key] = pd.read_csv(path, **kwargs)  # ty: ignore[no-matching-overload]
            except (ValueError, pd.errors.ParserError) as exc:
                logger.warning("[report] could not read %s: %s", path, exc)
    extras["checks"] = without_error_text(extras.get("checks"))
    for key, result_key in (("privacy_attacks", "attacks"), ("privacy_subgroups", "subgroups")):
        if extras.get(key) is None:
            table = (extras.get("privacy_result") or {}).get(result_key)
            if table is not None and not table.empty:
                extras[key] = table
    return extras


def _candidates(index) -> list:
    return [m for m in index if not is_baseline(m)]


def _summary(combined: pd.DataFrame, ranking_summary) -> pd.DataFrame:
    """One row per model with ``<dim>_mean`` columns, best first."""
    if ranking_summary is not None and "overall_mean" in ranking_summary.columns:
        return ranking_summary
    flat = simple_rank_summary(combined)
    return flat.rename(columns={d: f"{d}_mean" for d in flat.columns})


def _has_replicates(ranking_summary) -> bool:
    """Whether the ranking carries intervals: seed replicates, or the bootstrap's."""
    if ranking_summary is None or "overall_mean" not in ranking_summary.columns:
        return False
    if (
        "overall_ci_low" in ranking_summary.columns
        and ranking_summary["overall_ci_low"].notna().any()
    ):
        return True
    return ranking_summary["n_replicates"].max() >= 2


def _anchored(combined: pd.DataFrame) -> bool:
    """Whether the scores are baseline-anchored primary scores (evaluation.primary)."""
    return "legacy" in combined.columns.get_level_values(0)


def _collapse_replicates(table: pd.DataFrame) -> pd.DataFrame:
    """One row per model: seed replicates (``<model>__rep<r>``) folded together.

    Numeric columns become ``mean [95% interval]`` over the replicates (the
    plain value for a single seed); other columns keep the first replicate's
    value. A ``seeds`` column counts the rows folded into each. Rows keep the
    order of each model's first appearance.
    """
    if table.empty:
        return table
    models = pd.Series([split_replicate_name(str(m))[0] for m in table.index], index=table.index)
    if models.nunique() == len(models):
        return table
    rows = {}
    for model, names in models.groupby(models, sort=False).groups.items():
        group = table.loc[names]
        row: dict = {"seeds": len(group)}
        for column in table.columns:
            values = pd.to_numeric(group[column], errors="coerce")
            # A column of numbers held as objects (SynthEval's results, before
            # they are written and read back) is numeric too: the report must
            # read the same whether evaluation or synthdata-plot writes it.
            numeric = pd.api.types.is_numeric_dtype(table[column]) or (
                values.notna().sum() == group[column].notna().sum()
                and not group[column].map(lambda v: isinstance(v, (str, bool))).any()
            )
            if numeric and values.notna().any():
                mean, low, high = mean_and_interval(values, 0.95)
                row[column] = (
                    _fmt_metric(mean) if pd.isna(low) else f"{mean:.3f} [{low:.3f}, {high:.3f}]"
                )
            else:
                row[column] = group[column].iloc[0]
        rows[model] = row
    collapsed = pd.DataFrame.from_dict(rows, orient="index")
    collapsed.index.name = table.index.name
    return collapsed


def _metric_plots(paths: "_Paths", links: "_Links", metric_type: str) -> list[str]:
    """The metric overview figure of one type (plotting.save_metric_overview_plots)."""
    # Embedded however tall: these are the report's main figures.
    plots = links.plots(paths.evaluation_plots, f"metrics_{metric_type}.*", embed_large=True)
    # Linked, not embedded: reported values that no score reads.
    unranked = [
        f"Metrics reported without a rank: {links.file(path)}."
        for path in sorted(paths.evaluation_plots.glob(f"metrics_{metric_type}_unranked.*"))
    ]
    if not plots:
        return unranked or ["_Metric overview plot not rendered yet: run `synthdata-plot`._"]
    body = [
        f"Every ranked {metric_type} metric, one panel each, most important first: the large mark "
        "is the mean over seeds (diamond: tuned model), the small dots are the single seeds, the "
        "title says which direction is better, a green dashed line marks the ideal value where "
        "one exists, and grey squares are the baselines (train copy = real data, marginals = no "
        "relationships between columns). Models are in the same order in every figure.",
        "",
        *plots,
        *unranked,
    ]
    return _fold(f"Show the figure of every ranked {metric_type} metric", body)


def _tradeoff_plots(paths: "_Paths", links: "_Links") -> list[str]:
    """The score trade-off figures (plotting.save_rank_tradeoff_plots) and how to read them."""
    plots = links.plots(paths.evaluation_plots, "*_vs_*") + links.plots(
        paths.evaluation_plots, "rank_tradeoff*"
    )
    if not plots:
        return ["_Trade-off plots not rendered yet: run `synthdata-plot`._"]
    return [
        "**Trade-off plots.** One point per model at its mean over seeds; darker means a higher "
        "overall score, a dotted line joins a tuned model to its untuned version, and a name in "
        "bold is on the Pareto front. Bars are 95% intervals over seeds: where the bars of two "
        "models overlap widely, these seeds do not settle which one is better. A crowded part "
        "of a plot is enlarged in a second panel. The interactive 3D page has a button for "
        "every combination of three dimensions.",
        "",
        *plots,
    ]


def _fold(title: str, lines: list) -> list[str]:
    """``lines`` in a collapsed block, so a section opens on its answer.

    The blank lines around the body are what make Markdown render inside
    ``<details>``. Headings stay outside folds, so anchors keep working.
    """
    body = list(lines)
    while body and body[0] == "":
        body.pop(0)
    while body and body[-1] == "":
        body.pop()
    return ["<details>", f"<summary>{title}</summary>", "", *body, "", "</details>"]


_HOW_TO_READ = "How to read this"


def _fold_if_long(title: str, lines: list) -> list[str]:
    """Fold a block that holds a table or a figure. A note that one was not
    computed or not rendered stays in view."""
    shows = any(line.lstrip().startswith(("|", "![")) or "](" in line for line in lines)
    return _fold(title, lines) if shows else list(lines)


def _key_columns(table: pd.DataFrame, wanted: tuple) -> pd.DataFrame | None:
    """The ``wanted`` columns of a wide table, or None when showing them hides nothing."""
    columns = [c for c in wanted if c in table.columns]
    if not columns or len(table.columns) <= len(columns) + 1:
        return None
    return table[[table.columns[0], *columns]]


# ---------------------------------------------------------------------------
# 1. At a glance
# ---------------------------------------------------------------------------


def _recommendation(summary: pd.DataFrame) -> tuple[str | None, list]:
    """The best non-baseline model by mean overall score, and the models tied with it."""
    if "overall_mean" not in summary.columns:
        return None, []
    candidates = summary.loc[_candidates(summary.index)].sort_values(
        "overall_mean", ascending=False
    )
    if candidates.empty:
        return None, []
    best = candidates.index[0]
    tied = []
    if "tied_with_best" in candidates.columns:
        tied = [
            m
            for m in candidates.index[1:]
            if pd.notna(candidates.loc[m, "tied_with_best"])
            and bool(candidates.loc[m, "tied_with_best"])
        ]
    return best, tied


def _score_with_interval(row: pd.Series, dim: str) -> str:
    mean = row.get(f"{dim}_mean")
    low, high = row.get(f"{dim}_ci_low"), row.get(f"{dim}_ci_high")
    if low is None or pd.isna(low):
        return _fmt_metric(mean)
    return f"{mean:.3f} [{low:.3f}, {high:.3f}]"


def _privacy_flags(attacks) -> list[str]:
    """Anonymeter attacks that measurably beat their control, per candidate model."""
    flags = []
    if attacks is not None and not attacks.empty and "ci_low" in attacks.columns:
        hits = attacks[(attacks["ci_low"] > 0) & attacks["reliable"].astype(bool)]
        hits = hits[~hits["model"].map(is_baseline).astype(bool)]
        for model, group in hits.groupby("model", sort=True):
            names = ", ".join(
                sorted(
                    {
                        a if pd.isna(s) or s == "" else f"{a} ({s})"
                        for a, s in zip(group["attack"], group["secret"], strict=True)
                    }
                )
            )
            flags.append(
                f"`{model}`: Anonymeter {names} succeeded more often on training rows than "
                "on unseen rows (95% interval above 0)."
            )
    return flags


def _off_size_text(dataset_sizes) -> str:
    """Datasets supplied with another number of rows than the reference, for the top of the page."""
    off = sizes.mismatched(dataset_sizes)
    if off.empty:
        return ""
    parts = [
        f"`{row['model']}` {int(row['rows_supplied'])}"
        + (
            f" (scored on {int(row['rows_scored'])})"
            if int(row["rows_scored"]) != int(row["rows_supplied"])
            else " (scored as supplied)"
        )
        for row in off.to_dict("records")
    ]
    return ", ".join(parts)


def _unranked_names(unranked) -> list[str]:
    """Models in the table of datasets left out of the ranking, without replicate suffix."""
    if unranked is None or unranked.empty:
        return []
    return list(dict.fromkeys(split_replicate_name(str(m))[0] for m in unranked.index))


def _without_unranked(extras: dict) -> dict:
    """Drop the datasets left out of the ranking from the per-model evidence tables.

    The files (``tstr_holdout.csv`` and the like) hold every scored dataset,
    but in the report a left-out dataset appears in its own table only: next
    to the ranked models, unmarked, its values would be read as comparable.
    """
    left_out = set(_unranked_names(extras.get("unranked")))
    if not left_out:
        return extras
    extras = dict(extras)

    def kept(name) -> bool:
        return split_replicate_name(str(name))[0] not in left_out

    for key in ("tstr_table", "fairness_gaps", "ovr_per_class"):
        table = extras.get(key)
        if table is not None and not table.empty:
            extras[key] = table[[kept(m) for m in table.index]]
    for key in ("privacy_attacks", "privacy_subgroups"):
        table = extras.get(key)
        if table is not None and not table.empty and "model" in table.columns:
            extras[key] = table[[kept(m) for m in table["model"]]]
    for key in ("ranking_agreement", "feature_importance_agreement"):
        table = extras.get(key)
        if table is not None and not table.empty:
            extras[key] = table[[kept(m) for m in table["dataset"]]]
    reports = extras.get("log_disparity_reports")
    if reports:
        extras["log_disparity_reports"] = {m: r for m, r in reports.items() if kept(m)}
    return extras


def _unranked_lines(unranked, dataset_sizes) -> list[str]:
    """The datasets scored but left out of the ranking, as their own labelled table."""
    if unranked is None or unranked.empty:
        return []
    table = unranked.apply(pd.to_numeric, errors="coerce")
    bases = [split_replicate_name(str(m))[0] for m in table.index]
    dims = [d for d in _DIMS if ("__all__", d, "rank") in table.columns]
    rows = []
    for model in dict.fromkeys(bases):
        own = table[[b == model for b in bases]]
        entry: dict = {"dataset": model, "files": len(own)}
        if dataset_sizes is not None and not dataset_sizes.empty:
            sized = dataset_sizes[dataset_sizes["model"].isin(own.index)]
            if not sized.empty:
                low, high = int(sized["rows_supplied"].min()), int(sized["rows_supplied"].max())
                entry["rows"] = str(low) if low == high else f"{low} to {high}"
                entry["reference rows"] = int(sized["reference_rows"].iloc[0])
        for dim in dims:
            entry[dim] = f"{own[('__all__', dim, 'rank')].mean():.3f}"
        rows.append(entry)
    lines = [
        "",
        "### Scored but not ranked: another number of rows than the reference",
        "",
        "These datasets were not scored on the number of rows every ranked dataset was scored "
        "on: they have fewer rows, and rows cannot be added without the generator (or they "
        "have more and `evaluation.equalize_size` is off). Many metrics move with the number "
        "of synthetic rows alone (a classifier trained on fewer rows scores lower, "
        "record-matching privacy risks are lower with fewer rows), so they are kept out of "
        "the ranking above and out of the tables of the sections below: they have no rank, "
        "interval, tie or model card, and they do not enter the recommendation. "
        + (
            "The scores below use the same baselines and primary metrics as the ranking, "
            "**but are not comparable with it**. "
            if dims
            else ""
        )
        + f"Every metric value is in `{UNRANKED_FILENAME}` and the per-metric files. To rank "
        "such a dataset, supply it with at least the reference number of rows.",
        "",
        _dataframe_to_markdown(pd.DataFrame(rows)),
    ]
    return lines


def _origin_lines(dataset_sizes) -> list[str]:
    """Header lines naming the datasets this experiment's generate stage cannot vouch for."""
    if dataset_sizes is None or dataset_sizes.empty:
        return []
    lines = []
    external = dataset_sizes.loc[dataset_sizes["source"] == sizes.EXTERNAL, "model"]
    if len(external):
        lines.append(
            "- **Made outside this experiment** (`evaluation.external_datasets`): "
            + ", ".join(
                f"`{m}`" for m in dict.fromkeys(split_replicate_name(str(m))[0] for m in external)
            )
            + ". The pipeline did not generate them and cannot check that they were made "
            "from this train split; their scores are only valid if they were."
        )
    unrecorded = dataset_sizes.loc[dataset_sizes["source"] == sizes.UNRECORDED, "model"]
    if len(unrecorded):
        lines.append(
            f"- **No generation record**: the generation folder has no verified `generation_record.json`, "
            f"so nothing says which run or tool wrote its {len(unrecorded)} CSV(s), or from "
            "which data and settings. They are scored as found."
        )
    return lines


#: The baselines the at-a-glance table sets next to the recommendation.
_GLANCE_BASELINES = {
    "baseline_train_copy": "real training rows",
    "baseline_marginals": "columns sampled independently",
}


def _glance_table(summary: pd.DataFrame, models: list) -> list[str]:
    """The recommended model and those tied with it, next to the two baselines."""
    dims = [d for d in _DIMS if f"{d}_mean" in summary.columns]
    rows = []
    for model in [*models, *(b for b in _GLANCE_BASELINES if b in summary.index)]:
        note = _GLANCE_BASELINES.get(model) or ("recommended" if model == models[0] else "tied")
        row = summary.loc[model]
        rows.append(
            {
                "model": f"`{model}` ({note})",
                **{d: _fmt_metric(row.get(f"{d}_mean")) for d in dims},
            }
        )
    return [
        _dataframe_to_markdown(pd.DataFrame(rows)),
        "",
        "Higher is better in every column. A useful generator beats the marginals on fidelity "
        "and utility and the train copy on privacy.",
    ]


def _caution_lines(cautions: list, checks) -> list[str]:
    """The warnings, with the output checks gathered into one line per check."""
    lines = [f"- {c}" for c in cautions]
    if checks is None or checks.empty:
        return lines
    warned = checks[checks["status"] == "warn"]
    for check, group in warned.groupby("check", sort=False):
        names = ", ".join(f"`{m}`" for m in dict.fromkeys(group["model"].astype(str)))
        lines.append(f"- Check `{check}` warns on {names}.")
    if not warned.empty:
        detail = [
            f"- `{row.check}` on `{row.model}`: {_fmt_metric(row.value)} "
            f"(limit {_fmt_metric(row.limit)})" + (f"; {row.detail}" if row.detail else "") + "."
            for row in warned.itertuples()
        ]
        lines += ["", *_fold("Value and limit of every check warning", detail)]
    return lines


def _glance_section(cfg, dataset, combined, extras, model_names, experiment, paths, links) -> str:
    summary = _summary(combined, extras.get("ranking_summary"))
    lines = ["## 1. At a glance", ""]
    meta = [
        f"- **Dataset**: `{dataset.name}`"
        + (f" (version `{dataset.version}`)" if dataset.version else "")
        + f", target `{dataset.target_column}`",
    ]
    if experiment is not None:
        meta.append(f"- **Experiment**: `{experiment.id}`")
    replicates = int(summary["n_replicates"].max()) if "n_replicates" in summary else 1
    meta += [
        f"- **Seed**: `{cfg.seed}`; **seed replicates per model**: {replicates}; "
        f"**synthetic rows per model**: {cfg.generation.rows_for(len(dataset.train_df))}"
        + (" (train size)" if cfg.generation.n_samples is None else ""),
        f"- **Models evaluated ({len(model_names)})**: " + ", ".join(f"`{m}`" for m in model_names),
    ]
    # What limits how far a dataset's scores can be trusted stays in view: the
    # recommendation below can be one of these datasets.
    notes = _origin_lines(extras.get("dataset_sizes"))
    off_size = _off_size_text(extras.get("dataset_sizes"))
    if off_size:
        notes.append(f"- **Supplied with another number of rows**: {off_size}.")
    left_out = _unranked_names(extras.get("unranked"))
    if left_out:
        notes.append(
            "- **Scored but not ranked** (not scored on the reference number of rows): "
            + ", ".join(f"`{m}`" for m in left_out)
            + ". See the end of [Ranking](#2-ranking)."
        )
    lines += [*_fold("Run details: dataset, seeds, rows and models", meta), ""]
    lines += [*notes, ""] if notes else []

    best, tied = _recommendation(summary)
    if best is None:
        lines.append("**No candidate model to recommend** (only baselines, or no overall score).")
    else:
        row = summary.loc[best]
        scale = (
            "anchored to the baselines: on each primary metric 0 is the worse and 1 the "
            "better of `baseline_marginals` and `baseline_train_copy`"
            if _anchored(combined)
            else "0 to 1, higher is better; relative to the other models in this run"
        )
        lines.append(
            f"**Recommended model: `{best}`**, overall score "
            f"{_score_with_interval(row, 'overall')} ({scale})."
        )
        front = (
            summary.index[summary["pareto_front"].astype(bool)] if "pareto_front" in summary else []
        )
        if len(front):
            lines += [
                "",
                f"Pareto front over {_front_text(_front_dims(summary))} (no other candidate is "
                "at least as good on each and better on one): "
                + ", ".join(f"`{m}`" for m in front)
                + ". The overall score picks one point on it with `evaluation.rank_weights`; "
                "another weighting can pick another.",
            ]
        if tied:
            lines += [
                "",
                "Tied with it within noise: "
                + ", ".join(f"`{m}`" for m in tied)
                + ". Choose among these on cost or on the score that matters most to you.",
            ]
        lines += ["", *_glance_table(summary, [best, *tied])]

    cards = sorted((paths.evaluation / CARDS_DIRNAME).glob("*.md"))
    if cards:
        lines += [
            "",
            "**Model cards** (what each model is, its evidence and known issues, on one page): "
            + ", ".join(links.file(card, card.stem) for card in cards)
            + ".",
        ]

    cautions = []
    from synthdata.generation.pipeline import FAILURES_FILE, read_failures

    failed = read_failures(cfg.generation.output_dir)
    if failed:
        cautions.append(
            f"Generation failed for {', '.join(f'`{m}`' for m in sorted(failed))}, so "
            f"{'it is' if len(failed) == 1 else 'they are'} missing from every table "
            f"(errors in `{FAILURES_FILE}`). A rerun of the same experiment redoes only "
            f"{'it' if len(failed) == 1 else 'them'}."
        )
    if not _has_replicates(extras.get("ranking_summary")):
        cautions.append(
            "Single seed: scores carry no uncertainty estimate, so small gaps may be noise. "
            "Set `generation.n_replicates` to 2 or more for confidence intervals."
        )
    elif "n_replicates" in summary and int(summary["n_replicates"].max()) < 2:
        cautions.append(
            "Single seed: the intervals cover holdout sampling only, not generator seed "
            "variance. Set `generation.n_replicates` to 2 or more to include it."
        )
    raw = combined[
        [c for c in combined.columns if c[0] not in ("__all__", "legacy") and c[2] != "rank"]
    ]
    raw = raw.loc[_candidates(raw.index), raw.notna().any()]
    missing = raw.isna().sum(axis=1)
    for model in missing.index[missing > 0]:
        cautions.append(
            f"`{model}`: {int(missing[model])} metric(s) missing (failed or skipped), scored as the worst model on each."
        )
    cautions += _privacy_flags(extras.get("privacy_attacks"))
    checks = extras.get("checks")
    if checks is not None and not checks.empty:
        warned = checks[checks["status"] == "warn"]
        lines += [
            "",
            f"**Output checks**: {len(checks) - len(warned)} passed, {len(warned)} "
            "warning(s) (`checks.csv`).",
        ]
    warnings = _caution_lines(cautions, checks)
    if warnings:
        lines += ["", "**Read with care**", "", *warnings]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Ranking
# ---------------------------------------------------------------------------


def _untuned_fallbacks(cfg) -> dict[str, str]:
    from synthdata.generation.hpo import default_best_params_path, untuned_fallbacks

    path = cfg.generation.hpo.best_params_path or default_best_params_path(
        cfg.generation.output_dir
    )
    return untuned_fallbacks(path)


def _below_floor_note(means: pd.DataFrame) -> str:
    """Name the anchored primary scores below 0, so they read as results, not bugs.

    ``means`` has one row per model and ``(type, metric)`` columns. Below 0
    a model did worse than the baseline anchored at 0: the marginals for
    fidelity, utility and fairness, the train copy for privacy. Values are
    not clipped.
    """
    parts = []
    for key, column in means.items():
        type_, metric = cast(tuple[str, str], key)
        floor = (
            "`baseline_marginals`"
            if BEST_ANCHOR.get(type_, COPY) == COPY
            else "a copy of the training rows"
        )
        for model, value in column.items():
            if pd.notna(value) and value < 0:
                parts.append(f"`{model}` {type_} `{metric}` {value:.3f} (worse than {floor})")
    if not parts:
        return ""
    return (
        "Below 0, i.e. worse than the baseline anchored at 0 (a result, not an error; with "
        "small reference sets check the bootstrap interval before reading it as real): "
        + "; ".join(parts)
        + "."
    )


def _primary_lines(combined, ranking_summary, weights: str, paths, links) -> list[str]:
    """The primary metrics, how the anchored scores are built, and the composite for comparison."""
    lines: list[str] = []
    how = [
        "**How the scores are built.** The ranking reads a short, pre-registered set of "
        "primary metrics (`evaluation.primary_metrics`); every other metric is a diagnostic "
        "(section 3 onwards). Each primary metric is placed on the scale the two baselines "
        "span: for fidelity, utility and fairness 0 = `baseline_marginals` (no relationship "
        "between columns kept) and 1 = `baseline_train_copy` (real rows); for privacy 0 = the "
        "train copy and 1 = the marginals. A utility score of 0.6 means the model recovers 60% "
        "of what separates the real data from the marginals, whatever else was run. Scores can "
        "fall below 0 or rise above 1. Fidelity asks whether the synthetic data resembles the "
        "real data as a distribution, utility whether a model fitted on it predicts real "
        "patients. The metrics of one type are averaged into its score; "
        f"the overall score is the weighted geometric mean of the type scores (weights: {weights}; "
        "`evaluation.rank_weights`), each clipped to [0.01, 1] there, so a near-zero score on "
        "one dimension cannot be bought back by the others.",
    ]
    # From the run's attributes, or primary_metrics.csv when the report is
    # rewritten from the saved tables (synthdata-plot).
    table = None
    if combined.attrs.get("primary_spec") is not None:
        table = primary_table(combined)
    elif (paths.evaluation / PRIMARY_FILENAME).exists():
        table = pd.read_csv(paths.evaluation / PRIMARY_FILENAME)
    if table is not None and not table.empty:
        kept = table[table["dropped"].isna()] if "dropped" in table else table
        means = kept.pivot_table(
            index="model", columns=["type", "metric"], values="anchored", aggfunc="mean", sort=False
        )
        if ranking_summary is not None:
            means = means.reindex([m for m in ranking_summary.index if m in means.index])
        below = _below_floor_note(means)
        means.columns = [f"{t}: {m}" for t, m in means.columns]
        lines += [
            "**Primary metrics**, the ones that decide the ranking (mean over seeds, 0 and 1 "
            "are the two baselines):",
            "",
            _dataframe_to_markdown(means.round(3).reset_index(names="model")),
        ]
        if below:
            lines += ["", below]
        if "dropped" in table:
            dropped = table.dropna(subset=["dropped"]).drop_duplicates("metric")
            if not dropped.empty:
                lines += [
                    "",
                    "Left out of the primary set in this run: "
                    + "; ".join(
                        f"`{m}` ({why})"
                        for m, why in zip(dropped["metric"], dropped["dropped"], strict=True)
                    )
                    + ".",
                ]
        noise = _noise_note(kept)
        # A "Read with care" about a metric's noise stays in view.
        how += noise[:2]
        lines += noise[2:]
        how += ["", f"Raw values and anchors: {links.maybe(paths.evaluation / PRIMARY_FILENAME)}."]
    if ranking_summary is not None and "legacy_overall_mean" in ranking_summary.columns:
        legacy = ranking_summary["legacy_overall_mean"].sort_values(ascending=False)
        order = ", ".join(f"`{m}` {v:.3f}" for m, v in legacy.items() if pd.notna(v))
        how += [
            "",
            "**For comparison, the earlier composite** (every ranked metric min-max scaled "
            "across this run's models, averaged by framework and type, geometric mean; kept for "
            f"one release, columns `legacy` in `combined_evaluation.csv`): {order}.",
        ]
    lines += [
        "",
        f"Tables: {links.maybe(paths.evaluation / 'ranking_summary.csv')} (one row per model), "
        f"{links.maybe(paths.evaluation / 'combined_evaluation.csv')} (every metric, raw and "
        "per-group scores).",
        "",
        *_fold("How the scores are built", how),
    ]
    return lines


def _noise_note(kept: pd.DataFrame) -> list:
    """Which noise the ranking bootstrap gave each primary metric (``noise_model``
    of ``primary_metrics.csv``), and which metrics' scale it could not test."""
    if "noise_model" not in kept or kept["noise_model"].isna().all():
        return []
    noise = kept.dropna(subset=["noise_model"]).drop_duplicates("metric")
    noise = dict(zip(noise["metric"], noise["noise_model"], strict=True))
    if set(noise.values()) == {NOISE_OFF}:
        return [
            "",
            "The ranking bootstrap is off (`evaluation.ranking_bootstrap: 0`), so no primary "
            "metric's baselines were tested for separation beyond noise: each scale was accepted "
            "on the order of the two baselines.",
        ]
    lines = [
        "",
        "Noise each primary metric carries in the bootstrap (on top of the seed replicates): "
        + "; ".join(f"`{m}`: {label}" for m, label in noise.items())
        + ".",
    ]
    seeds_only = [m for m, label in noise.items() if label == NOISE_SEEDS]
    untested = [m for m, label in noise.items() if label == NOISE_NONE]
    if seeds_only:
        lines += [
            "",
            "**Read with care:** "
            + ", ".join(f"`{m}`" for m in seeds_only)
            + " has no noise model of its own, so its interval and the test that its two "
            "baselines are separated see only the spread between seed replicates.",
        ]
    if untested:
        lines += [
            "",
            "**Read with care:** "
            + ", ".join(f"`{m}`" for m in untested)
            + " is the same number in every bootstrap draw (no noise model of its own and one "
            "seed replicate per baseline), so its scale was accepted on the order of the two "
            "baselines alone, however small their gap. Compare the anchors in `primary_metrics.csv` "
            "before relying on its anchored score.",
        ]
    return lines


def _ranking_section(cfg, combined, extras, paths: _Paths, links: _Links) -> str:
    ranking_summary = extras.get("ranking_summary")
    lines = ["## 2. Ranking", ""]
    fallbacks = _untuned_fallbacks(cfg)
    if _has_replicates(ranking_summary):
        dims = [d for d in _DIMS if f"{d}_mean" in ranking_summary]
        rows = []
        for model, row in ranking_summary.iterrows():
            tied = row.get("tied_with_best")
            rows.append(
                {
                    "rank": row["rank"],
                    "model": f"{model} (untuned)" if model in fallbacks else model,
                    "seeds": row["n_replicates"],
                    **{dim: _score_with_interval(row, dim) for dim in dims},
                    "tied with best": "" if pd.isna(tied) else ("yes" if tied else "no"),
                }
            )
        if "diff_ci_low" in ranking_summary.columns:
            for entry, (model, row) in zip(rows, ranking_summary.iterrows(), strict=True):
                if not pd.isna(row.get("diff_vs_best")):
                    entry["behind best"] = (
                        f"{row['diff_vs_best']:.3f} [{row['diff_ci_low']:.3f}, {row['diff_ci_high']:.3f}]"
                    )
                if "pareto_front" in row:
                    # Baselines are references, not candidates: blank, as in "tied with best".
                    entry["Pareto"] = (
                        "" if is_baseline(model) else ("yes" if bool(row["pareto_front"]) else "no")
                    )
            explanation = (
                "Each score is the mean over seed replicates with a 95% percentile interval from "
                f"{cfg.evaluation.ranking_bootstrap} bootstrap draws; each draw resamples the "
                "holdout patients (the same resample for every model) and each model's seed "
                "replicates, redraws the Anonymeter risks from their attack counts, then "
                'recomputes every score. "Behind best" is the best '
                "candidate's overall score minus this model's, with its interval from the same "
                'draws (a paired difference). "Tied with best" is yes when the one-sided 95% '
                'bound of that difference reaches 0. "Pareto" marks the candidates no other '
                f"candidate beats on {_front_text(_front_dims(ranking_summary))} together."
            )
        else:
            explanation = (
                "Each score is the mean over seed replicates with its 95% confidence interval. "
                '"Tied with best" is yes when a one-sided Welch t-test (5% level) cannot place '
                "the model's overall score below the best candidate's."
            )
        lines += [
            _dataframe_to_markdown(pd.DataFrame(rows)),
            "",
            *_fold(_HOW_TO_READ, [explanation]),
        ]
        index = ranking_summary.index
    else:
        summary = simple_rank_summary(combined)
        if summary.empty:
            lines.append("No ranking columns were produced.")
        else:
            lines += [
                "Single seed: no confidence intervals.",
                "",
                _dataframe_to_markdown(summary.reset_index()),
            ]
        index = summary.index
    shown = [m for m in index if m in fallbacks]
    if shown:
        pairs = ", ".join(f"`{m}` = `{fallbacks[m]}`" for m in shown)
        lines += [
            "",
            f"**(untuned)**: no HPO trial passed the screens, so these were fitted with the "
            f"untuned settings and repeat the untuned model ({pairs}). Read them as one model "
            "listed twice, not as a tuning result; check the `hpo` log lines for why every "
            "trial failed.",
        ]
    skipped = sorted(m for m in fallbacks if m not in index and fallbacks[m] in index)
    if skipped:
        names = ", ".join(f"`{m}`" for m in skipped)
        lines += [
            "",
            f"Not ranked: {names}. No HPO trial passed the screens, so the tuned model would "
            "only repeat the untuned one with the same settings and seeds; it was neither "
            "refitted nor evaluated. Check the `hpo` log lines for why every trial failed.",
        ]
    if any(is_baseline(m) for m in index):
        lines += [
            "",
            "Rows named `baseline_*` are fixed references, never recommended. "
            "`baseline_train_copy` is real training data: the fidelity and utility a generator "
            "can at best reach, and the privacy it must stay well above. `baseline_marginals` "
            "samples each column independently: the fidelity and utility floor a useful "
            "generator must beat.",
        ]
    lines += _unranked_lines(extras.get("unranked"), extras.get("dataset_sizes"))
    weights = ", ".join(f"{k} {v:g}" for k, v in cfg.evaluation.rank_weights.items())
    if _anchored(combined):
        lines += ["", *_primary_lines(combined, ranking_summary, weights, paths, links)]
        lines += ["", *_tradeoff_plots(paths, links)]
        return "\n".join(lines).rstrip()
    how = [
        "**How the scores are built.** Every metric is oriented so higher is better and "
        "min-max scaled across the models of this run, so a score says how a model compares "
        "with the others here, not how good it is in absolute terms. Metrics are averaged "
        "within each framework, then across frameworks into the fidelity, utility, privacy and "
        f"fairness scores. The overall score is their weighted geometric mean (weights: {weights}; "
        "`evaluation.rank_weights`), so a near-zero score on one dimension cannot be bought "
        "back by the others.",
    ]
    lines += [
        "",
        f"Tables: {links.maybe(paths.evaluation / 'ranking_summary.csv')} (one row per model), "
        f"{links.maybe(paths.evaluation / 'combined_evaluation.csv')} (every metric, raw and "
        "per-group scores).",
        "",
        *_fold("How the scores are built", how),
        "",
    ]
    lines += _tradeoff_plots(paths, links)
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------
# 3. Fidelity
# ---------------------------------------------------------------------------


def _distribution_summary(
    directory: Path, links: _Links, models: list[str] | None = None
) -> list[str]:
    """Per model: how far its columns are from the real ones, its worst columns, links.

    Only the datasets in ``models`` (the ones this evaluation scored) are
    shown: the table and the figure folder also keep sets of earlier
    generation runs (a replicate or model since taken out of the config).

    Reads ``column_differences.csv`` (columns x models, written with the
    figures; see synthdata.plotting.generation_plots.column_differences) and
    embeds each model's ``<model>_top_columns`` figure; the every-column
    figure is linked. Falls back to listing the figures for older runs.
    """
    table_path = directory / "column_differences.csv"
    if not table_path.exists():
        return links.plots(directory)
    table = pd.read_csv(table_path, index_col=0)
    if models is not None:
        table = table[[column for column in table.columns if column in set(models)]]
        if table.empty:
            return []
    how = [
        "How far each column's synthetic distribution is from the real train split: total "
        "variation distance for categorical columns, Kolmogorov-Smirnov statistic for "
        "continuous ones (0 identical, 1 disjoint). Both sides leave out blank cells: real "
        "values that were missing and synthetic values blanked by their missing indicator "
        "(as in `released/`), so imputed values are not compared. Each model's figure "
        "shows the columns that differ most for its first seed; the full figure has every "
        "column, and "
        "`<model>_filled` compares the filled data the metrics score. Every column and "
        f"model: {links.file(table_path)}.",
    ]
    summary = pd.DataFrame(
        {
            "model": table.columns,
            "median": table.median().values,
            "mean": table.mean().values,
            "columns above 0.1": (table > 0.1).sum().values,
            "worst columns": [
                ", ".join(f"{c} ({v:.2f})" for c, v in table[m].nlargest(3).items())
                for m in table.columns
            ],
        }
    ).sort_values("mean", kind="stable")
    lines = [
        "Distance of each column's synthetic distribution from the real one (0 identical, "
        "1 disjoint), closest model first.",
        "",
        _dataframe_to_markdown(summary),
        "",
        *_fold(_HOW_TO_READ, how),
        "",
    ]
    figures: list[str] = []
    # One figure per model: with several seeds the others are linked, since
    # they show the same model's habits and would fill most of the page.
    seeds: dict[str, list] = {}
    for name in summary["model"]:
        seeds.setdefault(split_replicate_name(str(name))[0], []).append(str(name))
    for model, names in seeds.items():
        figures += [f"**{model}**", ""]
        names = sorted(names, key=model_sort_key)
        for i, name in enumerate(names):
            top = next(iter(sorted(directory.glob(f"{name}_top_columns.*"))), None)
            full = next(iter(sorted(directory.glob(f"{name}.*"))), None)
            if top is not None and i == 0:
                figures += [f"![{name}: columns that differ most]({links.rel(top)})", ""]
            parts = []
            if top is not None and i > 0:
                parts.append(f"columns that differ most: {links.file(top)}")
            if full is not None:
                parts.append(f"every column: {links.file(full)}")
            if parts:
                figures += [f"- `{name}`: {', '.join(parts)}"]
        figures += [""]
    lines += _fold("Show each model's columns that differ most", figures)
    return lines


def _feature_importance_lines(extras, paths: _Paths, links: _Links) -> list:
    """Whether the panel's models rely on the same features on each dataset as
    on real data. The text gives agreement values only and names no feature;
    the embedded figure does (tier ``real-detail``)."""
    lines = ["", "#### Do the same features matter?", ""]
    table = extras.get("feature_importance_agreement")
    if table is None or table.empty:
        return [
            *lines,
            "Feature-importance agreement was not computed this run "
            "(`evaluation.ranking_agreement.feature_importance`).",
        ]
    fi = feature_importance
    how = [
        "A user of the data may also ask which features a model relies on. Each panel model "
        "is fitted on a dataset and every feature's **permutation importance** is measured on "
        "the real holdout: how much the model's macro AUPRC drops when that feature's values "
        "are shuffled among the holdout rows. Two lists of features ordered by importance are "
        "compared at their top. The **rank-biased overlap** is 1 when the two lists are in the "
        "same order and falls toward the chance level below when they are unrelated; the first "
        "ten places carry 86% of its weight. The **top-10 overlap** is the share of the ten "
        "most important features the two lists have in common.",
        "",
        "Two samples of real patients do not give the same list either, so the real training "
        "rows are split several times into two halves that share no patient. Each dataset "
        "gives a random piece as large as one half, and its lists are compared with those of "
        "every real half. The **ceiling** is the agreement of the two real halves of a split: "
        "what a second sample of real patients reaches. **Consensus** compares the lists "
        "averaged over the panel, the one to read; **single model** compares model by model "
        "and averages, which is lower but steadier. **Between models** is the rank-biased "
        "overlap between two different panel models fitted on the same rows: how much the "
        "choice of model alone moves the list. Reported, not part of the generator ranking. "
        "On test data the measure told a dataset with about a third of its relationships "
        "destroyed from a sound one, and did not detect a tenth.",
    ]
    lines += [
        "Would a user of the synthetic data conclude that the same features drive the "
        "prediction? Higher overlap is closer to real data. Reported, not ranked.",
        "",
    ]
    is_split = table["dataset"].astype(str).str.startswith(fi.SPLIT_PREFIX)
    datasets = table[~is_split]
    if fi.separates_marginals(table, extras.get("feature_importance_ceiling")) is False:
        lines += [
            "**No resolution on this data.** The independent-marginals baseline, which holds no "
            "relation between the features and the target, agrees with the real halves as "
            "well as the real halves agree with each other. The values below therefore cannot "
            "tell a sound dataset from one without any such relation; the usual reason is a "
            "weak signal or few rows.",
            "",
        ]
    if "size_matched" in datasets.columns and not datasets["size_matched"].astype(bool).all():
        off = sorted(
            set(datasets.loc[~datasets["size_matched"].astype(bool), "dataset"].astype(str))
        )
        lines += [
            f"**Not size-matched:** {', '.join(f'`{name}`' for name in off)}. These have fewer "
            "rows than one half of the real rows, so their models were fitted on fewer rows "
            "than the real ones they are compared with.",
            "",
        ]

    def number(value, digits=2):
        return "n/a" if pd.isna(value) else f"{value:.{digits}f}"

    by_scope = {
        scope: part.set_index("dataset") for scope, part in datasets.groupby("scope", sort=False)
    }
    rows = []
    if fi.CONSENSUS in by_scope and fi.SINGLE_MODEL_MEAN in by_scope:
        single = by_scope[fi.SINGLE_MODEL_MEAN]
        for name, row in by_scope[fi.CONSENSUS].iterrows():
            spread = row.get("rank_biased_overlap_sd")
            rows.append(
                {
                    "model": name,
                    "consensus overlap": number(row["rank_biased_overlap"])
                    + ("" if pd.isna(spread) else f" (sd {spread:.2f})"),
                    "consensus top 10": number(row["top10_overlap"]),
                    "single model overlap": number(single.loc[name, "rank_biased_overlap"])
                    if name in single.index
                    else "n/a",
                    "single model top 10": number(single.loc[name, "top10_overlap"])
                    if name in single.index
                    else "n/a",
                    "between models": number(row["between_models"]),
                }
            )
    if rows:
        lines += [
            _dataframe_to_markdown(pd.DataFrame(rows)),
            "",
            "Overlap is the rank-biased overlap, averaged over the real halves; sd is its "
            "standard deviation over them.",
            "",
        ]
    ceiling = extras.get("feature_importance_ceiling")
    if ceiling is not None and not ceiling.empty:
        labels = {fi.CONSENSUS: "consensus", fi.SINGLE_MODEL_MEAN: "single model"}
        measures = {
            "rank_biased_overlap": "rank-biased overlap",
            "top10_overlap": "top-10 overlap",
            "top20_overlap": "top-20 overlap",
        }
        how += [
            "",
            "**Ceiling.** Agreement between the two halves of the real rows (mean, lowest and "
            "highest over the splits), and the chance level: the mean for two unrelated lists "
            "of as many features. A dataset near the ceiling points its users to the same "
            "features as real data of that size. The floor to read a low value against is the "
            "independent-marginals baseline in the table above, not the chance level: models "
            "fitted on data without any relation to the target are still measured on real "
            "rows, where a feature they happen to use can carry a real effect, so that "
            "baseline sits above chance.",
            "",
            _dataframe_to_markdown(
                ceiling.assign(
                    scope=ceiling["scope"].map(labels), measure=ceiling["measure"].map(measures)
                ).rename(columns={"scope": "readout", "n_splits": "splits"})
            ),
        ]
    # The figure names features, the text of this page does not: the figure
    # has its own sensitivity tier and synthdata-export leaves it out.
    figure = links.plots(paths.evaluation_plots, "top_features.*", embed_large=True)
    if figure:
        lines += [
            "**Which features?** The features the panel relies on most when it is fitted on real "
            "rows (first column) and on each dataset, by the consensus list. The number is the "
            "feature's place in that dataset's list, the shade its share of the importance. A "
            "sound dataset repeats the first column's leading places. Importance says what the "
            "models use to predict, not what causes the outcome.",
            "",
            *figure,
        ]
    lines += [
        f"Tables: {links.file(paths.evaluation / fi.AGREEMENT_FILENAME)}, "
        f"{links.maybe(paths.evaluation / fi.CEILING_FILENAME)}. Every feature's importance "
        "per panel model and dataset, with the consensus list: "
        f"{links.maybe(paths.evaluation / fi.IMPORTANCE_FILENAME)} (sensitivity tier "
        "`real-detail`: it shows how each real column relates to the target).",
        "",
        *_fold("How to read this, with the ceiling", how),
    ]
    return lines


def _ranking_agreement_lines(extras, paths: _Paths, links: _Links) -> list:
    """Whether a panel of predictive models ranks on each dataset as on real data."""
    lines = ["", "### Does the ranking of predictive models carry over?", ""]
    table = extras.get("ranking_agreement")
    if table is None or table.empty:
        return [
            *lines,
            "Model-ranking agreement was not computed this run "
            "(`evaluation.ranking_agreement.enabled`).",
        ]
    how = [
        "A fixed panel of predictive models (linear models, trees, forests, boosted trees and "
        "neural networks, each with class-balanced weights and scored by macro AUPRC) is ranked "
        "on real data: fitted on the real training rows, scored on the holdout. The same panel "
        "is then ranked on each dataset in two ways. **TSTR**: fitted on the dataset, scored on "
        "the holdout. **Synthetic only**: fitted on 80% of the dataset and scored on its other "
        "20%, which is all a user of the released data can do. Each is compared with a real "
        "ranking fitted on as many rows (all the real training rows for TSTR, 80% of them for "
        "synthetic only), because the number of training rows moves a ranking by itself. "
        "Kendall's tau and Spearman's rho "
        "are 1 when a ranking matches the real one and about 0 when it is unrelated; the "
        "ranking agreement is the share of model pairs put in the same order (Jordon et al. "
        "2018; 0.5 when unrelated); the selection regret is the real macro AUPRC lost by "
        "choosing the model that looks best on that ranking. Brackets hold the 95% bootstrap "
        "interval over the scored rows. Reported, not part of the generator ranking.",
    ]
    lines += [
        "If one predictive model beats another on a dataset, does it also win on real data? "
        "1 = the same ranking. Reported, not part of the generator ranking.",
        "",
    ]
    is_ceiling = table["dataset"].astype(str).str.startswith(ranking_agreement.CEILING_PREFIXES)
    datasets = table[~is_ceiling]
    if "size_matched" in datasets.columns and not datasets["size_matched"].astype(bool).all():
        off = sorted(
            set(datasets.loc[~datasets["size_matched"].astype(bool), "dataset"].astype(str))
        )
        lines += [
            f"**Not size-matched:** {', '.join(f'`{name}`' for name in off)}. These have another "
            "number of rows than the real rows their ranking is compared with, so part of any "
            "disagreement is the size, not the data.",
            "",
        ]
    is_resample = table["dataset"].astype(str).str.startswith(ranking_agreement.CEILING_PREFIXES)
    shown = table[~is_resample]

    def cell(row, measure):
        value, low, high = row[measure], row.get(f"{measure}_low"), row.get(f"{measure}_high")
        if pd.isna(value):
            return "n/a"
        if pd.isna(low) or pd.isna(high):
            return f"{value:.2f}"
        return f"{value:.2f} [{low:.2f}, {high:.2f}]"

    labels = {
        ranking_agreement.TSTR: "TSTR",
        ranking_agreement.SYNTHETIC_ONLY: "synthetic only",
    }
    rows = [
        {
            "model": row["dataset"],
            "ranking": labels.get(row["comparison"], row["comparison"]),
            "Kendall tau": cell(row, "kendall_tau"),
            "Spearman rho": cell(row, "spearman_rho"),
            "ranking agreement": cell(row, "ranking_agreement"),
            "selection regret": cell(row, "selection_regret"),
            "optimism": "" if pd.isna(row.get("optimism")) else f"{row['optimism']:+.3f}",
            "panel models": int(row["n_models"]),
        }
        for _, row in shown.iterrows()
    ]
    lines += [_dataframe_to_markdown(pd.DataFrame(rows)), ""]
    ceiling = extras.get("ranking_agreement_ceiling")
    if ceiling is not None and not ceiling.empty:
        how += [
            "",
            "**Ceiling.** A second sample of real patients would not reproduce the real ranking "
            "exactly either. The panel was fitted again on real rows: on bootstrap resamples of "
            "the training patients for the TSTR ranking, and on other 80/20 splits of the "
            "training rows for the synthetic-only ranking. The table gives the agreement of "
            "those rankings with the real one (median, lowest and highest). A dataset inside "
            "this range ranks models as well as real data of the same size would.",
            "",
            _dataframe_to_markdown(
                ceiling.assign(comparison=ceiling["comparison"].map(labels)).rename(
                    columns={"comparison": "ranking", "n_resamples": "resamples"}
                )
            ),
        ]
    how += [
        "",
        "Optimism is the mean macro AUPRC of the 80% fits on the dataset's own held-back rows "
        "minus the same fits' macro AUPRC on the holdout: positive when the dataset makes "
        "models look better than they are on real data.",
    ]
    lines += [
        f"Tables: {links.file(paths.evaluation / ranking_agreement.AGREEMENT_FILENAME)}, "
        f"{links.maybe(paths.evaluation / ranking_agreement.MODELS_FILENAME)}, "
        f"{links.maybe(paths.evaluation / ranking_agreement.CEILING_FILENAME)}",
        "",
        *_fold("How to read this, with the ceiling", how),
    ]
    return lines


#: Output checks (checks.csv) on whether the synthetic values are valid ones.
_VALIDITY_CHECKS = (
    "columns_match",
    "unseen_categories",
    "out_of_train_range",
    "class_shares_match_train",
)


def _association_lines(combined: pd.DataFrame, paths: _Paths, links: _Links) -> list:
    """The two correlation differences per model (holdout and train reference)."""
    # By metric name, whatever type the table files it under: a table written
    # before 0.50.0 has both under utility.
    wanted = {HOLDOUT_CORRELATION_METRIC: "holdout reference", "corr_mat_diff": "train reference"}
    columns = {
        c[2]: c
        for c in combined.columns
        if c[2] in wanted and c[0] in ("custom", "syntheval") and c[1] in METRIC_TYPES
    }
    if not columns:
        return ["The correlation difference was not computed this run."]
    table = pd.DataFrame(
        {f"{name} ({wanted[name]})": combined[columns[name]] for name in wanted if name in columns}
    )
    table.index.name = "model"
    how = [
        "One association value per pair of columns (Pearson correlation, correlation ratio or "
        "Cramér's V), computed on each dataset and on real rows; the score is the overall size "
        "of the differences, lower is better.",
    ]
    if HOLDOUT_CORRELATION_METRIC in columns:
        how += [
            f"`{HOLDOUT_CORRELATION_METRIC}` compares with the holdout, which no generator has "
            "seen: `baseline_train_copy` shows the value two real samples reach by chance, and "
            "a generator near it keeps the associations as well as real data does. It is the "
            "primary fidelity metric.",
        ]
    if "corr_mat_diff" in columns:
        how += [
            "`corr_mat_diff` compares with the train split, where a copy of train scores 0 and "
            "an honest generator cannot; it is a diagnostic.",
        ]
    return [
        "Whether columns still relate to each other as in the real data (lower is better).",
        "",
        _dataframe_to_markdown(_collapse_replicates(table).reset_index()),
        "",
        f"Table: {links.maybe(paths.evaluation / 'combined_evaluation.csv')}",
        "",
        *_fold(_HOW_TO_READ, how),
    ]


def _validity_lines(checks, paths: _Paths, links: _Links) -> list:
    """Pass and warning counts of the output checks on valid values, per check."""
    if checks is None or checks.empty:
        return ["Output checks were not run (`evaluation.run_checks`)."]
    rows = checks[checks["check"].isin(_VALIDITY_CHECKS)]
    if rows.empty:
        return ["No validity check applied to this run."]
    counts = (
        rows.assign(warn=rows["status"] == "warn")
        .groupby("check", sort=False)
        .agg(datasets=("model", "nunique"), warnings=("warn", "sum"))
        .reset_index()
    )
    warned = sorted(rows.loc[rows["status"] == "warn", "model"].astype(str).unique())
    shares = "the training class shares"
    if _checked_on_learned_shares(checks):
        shares += " (for a differentially private model, those of the rows it learns from)"
    lines = [
        "Whether each dataset has the training columns, only categories and numeric ranges the "
        f"training rows have, and {shares}. Pass or warn, not scored.",
        "",
        _dataframe_to_markdown(counts),
    ]
    if warned:
        lines += ["", "Datasets with a warning: " + ", ".join(f"`{m}`" for m in warned) + "."]
    # Only a check that could not run has no value.
    not_run = rows.loc[(rows["check"] == "class_shares_match_train") & rows["value"].isna()]
    if not not_run.empty:
        names = ", ".join(f"`{m}`" for m in sorted(not_run["model"].astype(str)))
        lines += ["", f"The class shares of {names} were not compared: the check could not run."]
    lines += ["", f"Table: {links.maybe(paths.evaluation / 'checks.csv')}"]
    return lines


def _checked_on_learned_shares(checks) -> bool:
    """Whether the saved checks held the DP models to the class shares they learn from.

    False for a run without that check, and for checks saved before 0.55.1,
    which a report written again by ``synthdata-plot`` still reads.
    """
    if checks is None or checks.empty:
        return False
    details = checks.loc[checks["check"] == "class_shares_match_train", "detail"]
    return bool(details.astype(str).str.contains(LEARNED_SHARES_DETAIL, regex=False).any())


def _learned_population_lines(
    learned, evaluated, min_cell_count: int, checks=None, failure: str | None = None
) -> list:
    """What to know when the DP models learned from fewer rows per patient than the others.

    ``learned`` is ``dp_backend.learned_population``'s result. Only its models
    among the ``evaluated`` datasets are named. The report is shareable, so
    when fewer than ``min_cell_count`` rows were left out it gives neither
    the rows used nor the change in class shares, which together with the
    total would give that number away. ``failure`` is why ``learned`` could
    not be worked out, which the report then says.
    """
    from synthdata.generation.dp_backend import is_dp_model

    scored = {split_replicate_name(str(name))[0] for name in evaluated or []}
    if failure is not None:
        models = sorted(m for m in scored if is_dp_model(m))
        if not models:
            return []
        return [
            "**Which rows the differentially private models learned from could not be worked out** "
            f"({failure}; see the log). {', '.join(f'`{m}`' for m in models)} may have used only "
            "some of each patient's rows (`generation.dp.max_rows_per_patient`), so part of their "
            "distance from the real data can be that difference rather than noise or a poor fit.",
            "",
        ]
    if learned is None:
        return []
    models = [m for m in learned.models if m in scored]
    if not models:
        return []
    used = f"{learned.rows_used:,} of the {learned.rows_total:,}"
    few_left_out = learned.few_left_out(min_cell_count)
    if few_left_out:
        used = f"all but fewer than {min_cell_count} of the {learned.rows_total:,}"
    text = (
        "**The differentially private models learn from a different population.** "
        f"{', '.join(f'`{m}`' for m in models)} use at most "
        f"{learned.max_rows_per_patient} row(s) per patient (`generation.dp.max_rows_per_patient`), "
        f"{used} training rows, so patients with many rows "
        "count for less than they do in the training split."
    )
    if learned.class_share_gap is not None and not few_left_out:
        text += (
            " This alone moves the share of a target class by up to "
            f"{100 * learned.class_share_gap:.1f} percentage points."
        )
    text += (
        " Every score still compares these models with the whole training split or holdout, as it "
        "does the other models, so part of their distance from the real data can be this "
        "difference rather than noise or a poor fit."
    )
    if _checked_on_learned_shares(checks):
        text += (
            " Only the output check on class shares (`class_shares_match_train`) uses the shares "
            "these models learn from."
        )
    return [text, ""]


def _fidelity_section(
    combined,
    extras,
    paths: _Paths,
    links: _Links,
    models=None,
    learned=None,
    min_cell_count=0,
    learned_failure=None,
) -> str:
    lines = [
        "## 3. Fidelity",
        "",
        "Does the synthetic data resemble the real data as a distribution, whatever it is used "
        "for? Metrics that compare with the train split score a copy of train as perfect; read "
        "them next to the privacy evidence.",
        "",
        *_learned_population_lines(
            learned, models, min_cell_count, extras.get("checks"), learned_failure
        ),
        "### Real vs synthetic distributions",
        "",
    ]
    lines += _distribution_summary(paths.plots / "generation", links, models) or [
        "_Not rendered yet: run `synthdata-plot` with the `generation` section._"
    ]
    lines += [
        "",
        "### Relationships between columns",
        "",
        *_association_lines(combined, paths, links),
    ]
    lines += ["", "### Valid values", "", *_validity_lines(extras.get("checks"), paths, links)]
    lines += ["", "### All fidelity metrics", "", *_metric_plots(paths, links, "fidelity")]
    native = paths.evaluation_plots / "syntheval_plots"
    if native.is_dir():
        lines += [
            "",
            f"SynthEval's own per-metric diagnostic plots: {links.file(native, 'folder')}",
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Utility
# ---------------------------------------------------------------------------

#: The holdout TSTR columns shown before unfolding the full table.
_KEY_TSTR_COLUMNS = (
    "seeds",
    "tstr_macro_auprc",
    "tstr_macro_f1",
    "tstr_balanced_accuracy",
    "tstr_kappa",
)


def _utility_section(cfg, extras, paths: _Paths, links: _Links) -> str:
    lines = [
        "## 4. Utility",
        "",
        "Does an analysis run on the synthetic data give the answer the real data gives? "
        "Here: predictive models fitted on each dataset and scored on real patients.",
        "",
        "### Train on synthetic, test on real (holdout, imbalance-aware)",
        "",
    ]
    tstr_table = extras.get("tstr_table")
    if tstr_table is not None and not tstr_table.empty:
        table = _collapse_replicates(tstr_table).reset_index()
        table = table.rename(columns={table.columns[0]: "model"})
        key = _key_columns(table, _KEY_TSTR_COLUMNS)
        lines += [
            "A fixed classifier is trained on each dataset and tested on real held-out patients. "
            "Higher is better, and the `baseline_train_copy` row (trained on real rows) is the "
            "ceiling.",
            "",
            _dataframe_to_markdown(table if key is None else key),
            "",
            f"Table: {links.file(paths.evaluation / 'tstr_holdout.csv')}",
        ]
        if key is not None:
            lines += [
                "",
                *_fold(
                    "Every column: per class, TSTS and the transfer gap",
                    [_dataframe_to_markdown(table)],
                ),
            ]
        how = [
            "A fixed XGBoost classifier is fitted on each dataset and scored on the held-out "
            "test split. Macro-F1 and balanced accuracy weigh every class equally, so a minority "
            "class the synthetic data gets wrong pulls them down; `f1_<class>` shows which "
            "class. The `baseline_train_copy` rows are the same classifier fitted on real "
            "training rows (train on real, test on real): the ceiling. `tsts_*` columns fit "
            "and score the classifier inside each synthetic dataset (80/20 split, by patient for the train copy): a TSTS far "
            "above TSTR means the synthetic data holds a signal that does not carry over to "
            "real rows; TSTS is reported, not ranked. The transfer gap columns measure that: "
            "`tstr_gap_*` is |TRTR - TSTR| (`trtr_*` is the classifier fitted on as many real "
            "training rows as the datasets have), `tsts_gap_*` is |TSTS - the same 80% fit scored "
            "on the test split| (`part_tstr_*`), and `transfer_gap_*` their sum: 0 means "
            "modelling on the dataset behaves like modelling on real data. A gap is not exactly 0 "
            "even for real rows (compare with the `baseline_train_copy` row), and it is ranked "
            "only when `evaluation.primary_metrics` names it.",
        ]
        lines += ["", *_fold(_HOW_TO_READ, how)]
    else:
        lines.append("Holdout TSTR was not computed this run.")
    ovr = extras.get("ovr_per_class")
    if cfg.evaluation.class_averaging == "ovr_macro" and ovr is not None and not ovr.empty:
        flat = ovr.copy()
        flat.columns = [f"{metric} [{cls}]" for metric, cls in flat.columns]
        flat.index.name = "model"
        flat = _collapse_replicates(flat)
        per_class = [
            "SynthEval metrics that need two classes (AUROC difference, subgroup gaps) ran once "
            "per class against the rest and are averaged with equal weight per class. Values "
            "per class:",
            "",
            _dataframe_to_markdown(flat.reset_index()),
            "",
            f"Table: {links.maybe(paths.evaluation / 'ovr_per_class.csv')}",
        ]
        lines += ["", *_fold("SynthEval metrics per class", per_class)]
    elif cfg.evaluation.class_averaging == "binary" and cfg.evaluation.binary_target.enabled:
        bt = cfg.evaluation.binary_target
        lines += [
            "",
            "SynthEval metrics that need two classes ran on the target collapsed to "
            f"positive {bt.positive_classes} versus negative {bt.negative_classes}.",
        ]
    lines += _ranking_agreement_lines(extras, paths, links)
    lines += _feature_importance_lines(extras, paths, links)
    lines += ["", "### All utility metrics", "", *_metric_plots(paths, links, "utility")]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Privacy evidence
# ---------------------------------------------------------------------------

#: What each Anonymeter attack assumes and does (anonymeter 1.1.0 and
#: ``privacy_attacks.anonymeter_risks``).
_ANONYMETER_TABLE = [
    "**The Anonymeter attacks.** Each is run against the training rows and, the same "
    "way, against holdout rows the generator never saw. The risk is only the extra success "
    "against the training rows: 0 = none, 1 = always succeeds.",
    "",
    "| Attack | The attacker starts with | What the attack does | It succeeds when |",
    "| --- | --- | --- | --- |",
    "| Singling out | Only the synthetic data | Finds rules over a few columns that match "
    "exactly one synthetic row | The rule also matches exactly one real row |",
    "| Linkability | The quasi-identifiers of some people in one file, all their other "
    "columns in another | Looks up the nearest synthetic rows for each half | The two lists "
    "share a row, so the halves can be joined |",
    "| Inference | A person's quasi-identifiers | Takes the sensitive value of the nearest "
    "synthetic row | The guess is right (a number within 5%) |",
    "| Inference, whole record | Everything about a person except one sensitive column (a worst "
    "case) | The same | The same |",
]


def _privacy_section(cfg, combined, extras, paths: _Paths, links: _Links) -> str:
    lines = [
        "## 5. Privacy evidence",
        "",
        "Could the synthetic data expose a real training patient? These are empirical attacks "
        "and distance checks, not guarantees: a low risk means **these** attacks found little. "
        "No threshold is applied. Compare each model with `baseline_train_copy` (real rows, the "
        "worst case), and get a privacy review before releasing any data.",
        "",
    ]
    from synthdata.generation.dp_backend import is_dp_model

    table = extras.get("dataset_sizes")
    # A set made elsewhere, or without a verified record, has no privacy record of its own.
    others = set() if table is None else set(table.loc[table["source"] != sizes.GENERATED, "model"])
    private = sorted({split_replicate_name(str(m))[0] for m in combined.index if m not in others})
    private = [f"`{m}`" for m in private if is_dp_model(m)]
    if private:
        lines += [
            f"For the differentially private models ({', '.join(private)}), "
            "`released/<name>_privacy.json` says whether a formal guarantee holds and on what "
            "terms. It is separate from the results below.",
            "",
        ]
    caveats = [
        "These are empirical attacks and distance checks, not guarantees. A low risk here "
        "means these particular attacks, with these settings and this many records, did not "
        "find a leak; it does not prove that no other attack would. Anonymeter's risk "
        "estimates in particular depend on the attack configuration and sample size and have "
        "been criticised as unreliable proof of safety. No threshold is applied: compare each "
        "model with `baseline_train_copy` (the worst case, real rows released as is) and with "
        "the other models, and get a privacy review before releasing any data.",
        "",
    ]
    metrics = [*ANONYMETER_METRICS, *MEMBERSHIP_METRICS]
    columns = [("custom", "privacy", m) for m in metrics if ("custom", "privacy", m) in combined]
    if columns:
        table = combined[columns].copy()
        table.columns = [c[2] for c in columns]
        table.index.name = "model"
        unit = cfg.evaluation.privacy_attacks.unit
        guide = [
            f"Individuals are counted per **{unit}**. How to read each column:",
            "",
            "- `anonymeter_*_risk`: attack success on the training rows above its success on "
            "unseen test rows (0 = no extra success, 1 = every attack succeeds). The inference "
            "risks are the worst sensitive column's. With few, coarse quasi-identifiers "
            "`anonymeter_inference_risk` can read near 0 even for `baseline_train_copy`; "
            "`anonymeter_inference_full_record_risk` does not depend on them.",
            "- `dcr_closer_to_train_share`, `distance_mia_auc`: near 0.5 when synthetic rows "
            "are no closer to the training rows than to unseen real rows; higher means closer "
            "to training rows.",
            "- `domias_mia_auc`: the DOMIAS membership attack, which looks for places where "
            "the synthetic data is denser than real data from the same population; 0.5 = it "
            "cannot tell training patients from unseen ones, higher = membership leaks. It "
            "catches local overfitting that the distance checks can miss.",
            "- `dcr_holdout_ratio`, `nndr_holdout_ratio`: near or above 1 when synthetic rows "
            "keep the same distance from training rows as unseen real rows do; below 1 means "
            "closer.",
            "- Singling-out risk is diluted, even for `baseline_train_copy`: Anonymeter's "
            "targets are subsampled to the size of the test split (its control set), so most "
            "records a released copy of train singles out are not among the targets and do "
            "not count. Read it as a lower bound; linkability, whole-record inference and the "
            "distance checks are the "
            "copy-sensitive evidence (see docs/verification.md).",
        ]
        lines += [
            *_ANONYMETER_TABLE,
            "",
            "**Results** (0 is safest for `anonymeter_*`, 0.5 for the `_auc` and `_share` "
            "columns, 1 or above for the `_ratio` columns):",
            "",
            _dataframe_to_markdown(_collapse_replicates(table).reset_index()),
            "",
            "Every Anonymeter attack with its 95% interval, its attack, baseline and control "
            "success rates, and whether Anonymeter judged it reliable: "
            f"{links.maybe(paths.evaluation / 'privacy_attacks.csv')}.",
            "",
            *_fold(
                "How to read each column, and the limits of these checks", [*caveats, "", *guide]
            ),
        ]
        if extras.get("privacy_subgroups") is not None:
            lines += [
                "",
                "How these risks differ between protected groups is under "
                "[Privacy by protected group](#privacy-by-protected-group) in the fairness section.",
            ]
    else:
        lines.append("Anonymeter and holdout-distance checks were not run this run.")
    other = [
        c
        for c in combined.columns
        if c[1] == "privacy" and c[0] in ("syntheval", "synthcity") and c[2] != "rank"
    ]
    if other:
        lines += [
            "",
            f"SynthEval and synthcity add {len(other)} more privacy metrics (membership "
            "inference, attribute disclosure, distances to closest record, identifiability, "
            f"k-anonymity); their raw values are in "
            f"{links.maybe(paths.evaluation / 'combined_evaluation.csv')} and in the plot below.",
        ]
    lines += ["", "### All privacy metrics", "", *_metric_plots(paths, links, "privacy")]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Fairness
# ---------------------------------------------------------------------------

#: (framework, metric) -> (display label, description). All lower is better.
_FAIRNESS_GAP_METRICS = [
    (
        ("syntheval", "statistical_parity"),
        "Statistical parity gap",
        "Gap in positive-outcome rate across protected subgroups (0 = equal rates).",
    ),
    (
        ("custom", "equalized_odds"),
        "Equalized odds gap",
        "Gap in true-positive/false-positive rates across protected subgroups "
        "(0 = equal error rates).",
    ),
    (
        ("custom", "equal_opportunity"),
        "Equal opportunity gap",
        "Gap in true-positive rate across protected subgroups (0 = equal recall).",
    ),
]


def _subgroup_privacy_lines(
    combined, extras, paths: _Paths, links: _Links, min_cell: int = 5
) -> list:
    """The fairness-of-privacy subsection: the distance membership attack per group."""
    lines = ["### Privacy by protected group", ""]
    columns = [
        ("custom", "fairness", m)
        for m in SUBGROUP_PRIVACY_METRICS
        if ("custom", "fairness", m) in combined.columns
    ]
    groups = extras.get("privacy_subgroups")
    if groups is not None:
        # The report is a shareable file: no group under the minimum count is named.
        groups = drop_small_groups(groups, ["n_train_patients", "n_test_patients"], min_cell)
    if not columns or groups is None or groups.empty:
        return [
            *lines,
            "Not computed this run: it needs the `holdout_distance` check and at least one "
            f"protected column with a group of {min_cell} or more patients in train and in test.",
        ]
    summary = combined[columns].copy()
    summary.columns = [c[2] for c in columns]
    summary.index.name = "model"
    groups = groups.assign(group_label=groups["column"] + " = " + groups["group"].astype(str))
    auc = groups.pivot_table(
        index="model", columns="group_label", values="distance_mia_auc", sort=False
    )
    auc.columns.name = None
    counts = groups.drop_duplicates("group_label").set_index("group_label")
    sizes = ", ".join(
        f"{label} {int(row.n_train_patients)}/{int(row.n_test_patients)}"
        for label, row in counts.iterrows()
    )
    lines += [
        "Does the synthetic data leak more about some protected groups than others? The "
        "distance membership attack from the privacy section (`distance_mia_auc`: can an "
        "attacker tell a training patient from an unseen one by how close the synthetic data "
        "comes to them?) is run separately inside each protected group, using the same groups "
        "as the gap metrics above. Each group's AUC is 0.5 when it leaks nothing.",
        "",
        "- `subgroup_distance_mia_auc_gap`: the largest AUC difference between two groups of "
        "the same protected column (0 = every group equally exposed). A large gap with a low "
        "overall `distance_mia_auc` means one group carries most of the risk.",
        "- `subgroup_distance_mia_auc_max`: the most exposed group's AUC (0.5 = no leak).",
        "- Both are reported, not ranked: a copy of train leaks in every group alike, so its "
        "gap is near 0 just like an independent draw's; compare with `baseline_train_copy` "
        "and `baseline_marginals`.",
        "",
        _dataframe_to_markdown(_collapse_replicates(summary).reset_index()),
        "",
        "AUC per group (lower is safer, 0.5 = no leak):",
        "",
        _dataframe_to_markdown(_collapse_replicates(auc).reset_index()),
        "",
        f"Patients per group (train/test): {sizes}. Groups with fewer than {min_cell} "
        "patients on either side are not listed here (the exact table, for use inside the "
        "data environment, is "
        f"{links.maybe(paths.evaluation / 'privacy_subgroups_detail.csv')}). Groups with fewer "
        f"than {SUBGROUP_MIN_PATIENTS} patients on either side get no AUC. Small groups give noisy "
        "AUCs: read a gap smaller than about two standard errors (`auc_se` in "
        f"{links.maybe(paths.evaluation / 'privacy_subgroups.csv')}) as noise.",
    ]
    return lines


def _fairness_gap_lines(extras, paths: _Paths, links: _Links) -> list:
    """The ranked holdout fairness gaps (synthdata.evaluation.fairness_gaps)."""
    lines = ["### Holdout fairness gaps (0 = the real data's gaps kept)", ""]
    table = extras.get("fairness_gaps")
    if table is None or table.empty:
        return [*lines, "Holdout fairness gaps were not computed this run."]
    columns = [
        "holdout_balanced_accuracy",
        "balanced_accuracy_ci_low",
        FAIRNESS_SIGNAL_COLUMN,
        *FAIRNESS_GAP_METRICS,
    ]
    shown = table[[c for c in columns if c in table.columns]].astype(float)
    chance = table["chance_balanced_accuracy"].dropna()
    how = [
        "The holdout TSTR classifier (the same fixed, class-balanced XGBoost) is fitted on each "
        "synthetic dataset and on the real train split, and both predict the holdout. For each "
        "class against the rest and each protected group against everyone else (the groups of "
        "the gap metrics below), fairlearn gives each side's selection rate, true-positive rate "
        "and false-positive rate. A gap is the group's rate minus the rest's. Each score is the "
        "mean absolute difference between the synthetic-trained and the real-trained gap: "
        "`demographic_parity_gap_error` (selection rate), `equal_opportunity_gap_error` "
        "(true-positive rate) and `equalized_odds_gap_error` (the larger of the true- and "
        "false-positive differences). 0 means the synthetic data keeps the real data's "
        "disparities; erasing or inverting them scores high.",
        "",
        "`fairness_signal` is 0 when the bootstrap 95% interval of the synthetic-trained "
        "classifier's holdout balanced accuracy reaches chance"
        + (f" ({chance.iloc[0]:.3f})" if len(chance) else "")
        + ". Such a classifier predicts much the same for every group, so its errors are about "
        "the size of the real gaps: the score of a dataset that erased the disparities.",
    ]
    lines += [
        _dataframe_to_markdown(_collapse_replicates(shown).reset_index()),
        "",
        f"Tables: {links.maybe(paths.evaluation / 'fairness_gaps.csv')} (one row per model), "
        f"{links.maybe(paths.evaluation / 'fairness_gaps_by_group.csv')} (every synthetic and "
        "real gap per class and group).",
        "",
        *_fold(_HOW_TO_READ, how),
    ]
    return lines


def _fairness_section(combined, extras, paths: _Paths, links: _Links, min_cell: int = 5) -> str:
    lines = [
        "## 6. Fairness",
        "",
        "Does the synthetic data treat protected groups as the real data does? For every gap "
        "and disparity below, lower is better. By default the ranking reads one of them, "
        "`demographic_parity_gap_error` in the first table.",
        "",
    ]
    how = [
        "Four views: **holdout fairness gaps** (whether a model trained on the synthetic data "
        "treats protected groups as one trained on the real data does; ranked), SynthEval's "
        "subgroup **gap metrics** (reported only), **log disparity** (Bhanot et al. 2021: how "
        "far each protected subgroup x outcome is over- or under-represented; ranked) and "
        "**privacy by protected group** (whether some groups' patients are easier to identify "
        "as training members). Lower is better for every number below.",
    ]
    lines += [
        *_fold(_HOW_TO_READ, how),
        "",
        *_fairness_gap_lines(extras, paths, links),
        "",
        "### Subgroup gap metrics (reported, not ranked)",
        "",
    ]
    first_gap = len(lines)
    lines += [
        "SynthEval fits these metrics' classifier and scores it inside the synthetic data, so a "
        "dataset with no class signal predicts one class for every row and every gap is 0. "
        "Read them next to the holdout fairness gaps above.",
        "",
    ]
    available = [
        (col, label, desc)
        for col, label, desc in _FAIRNESS_GAP_METRICS
        if (col[0], "fairness", col[1]) in combined.columns
    ]
    if available:
        gaps = pd.DataFrame(
            {label: combined[(fw, "fairness", metric)] for (fw, metric), label, _ in available},
            index=combined.index,
        )
        gaps.index.name = "model"
        lines += [
            "A protected column with more than two groups is compared one group against the "
            "rest, for each group with at least 5% of the rows, and the gaps are averaged; a "
            "numeric one (such as age) is cut into the bins set in `data.protected_bins`, "
            "and left out when it has none.",
            "",
            _dataframe_to_markdown(_collapse_replicates(gaps).reset_index()),
            "",
        ]
        lines += [f"- **{label}**: {desc}" for _, label, desc in available]
    else:
        lines.append("Subgroup gap metrics were not computed this run.")
    lines[first_gap:] = _fold_if_long("Show the SynthEval gap metrics", lines[first_gap:])
    lines += ["", "### Log disparity", ""]
    start = len(lines)
    reports = extras.get("log_disparity_reports") or {}
    if reports:
        rows = []
        for model, report in sorted(reports.items()):
            if "error" in report:
                # The type only: the report can be shared, and the text can quote a value.
                kind = report.get("error_type") or "failed"
                rows.append({"model": model, "error": f"{kind}; {SEE_THE_LOG}"})
                continue
            stats = report["summary_stats"]
            page = paths.evaluation_plots / "log_disparity" / f"{model}.html"
            rows.append(
                {
                    "model": model,
                    "mean_abs_log_disparity": stats.get("mean_abs_log_disparity"),
                    "median_abs_log_disparity": stats.get("median_abs_log_disparity"),
                    "share_significant_bh": stats.get("share_significant_bh"),
                    "subgroups": links.file(page, "sunburst") if page.exists() else "",
                }
            )
        lines += [
            "`mean`/`median_abs_log_disparity` is the typical drift (log-odds) of a subgroup's "
            "share from its real-data share; `share_significant_bh` is the fraction of subgroups "
            "whose drift is significant after Benjamini-Hochberg correction. The sunburst page "
            "shows which subgroups are over- or under-represented.",
            "",
            _dataframe_to_markdown(
                _collapse_replicates(pd.DataFrame(rows).set_index("model")).reset_index()
            ),
        ]
    else:
        lines.append("Log disparity was not computed this run.")
    lines[start:] = _fold_if_long("Show log disparity per model", lines[start:])
    heading, blank, *groups = _subgroup_privacy_lines(combined, extras, paths, links, min_cell)
    lines += ["", heading, blank, *_fold_if_long("Show the gap between groups", groups)]
    lines += ["", "### All fairness metrics", "", *_metric_plots(paths, links, "fairness")]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. Data and preparation
# ---------------------------------------------------------------------------


def _min_cell(cfg) -> int:
    """``disclosure.min_cell_count``: the smallest real count the report prints exactly."""
    return int(getattr(getattr(cfg, "disclosure", None), "min_cell_count", 5))


def _split_table(path: Path, min_cell: int, max_rows: int = 30) -> list[str]:
    """``split_report.csv`` for the report, with no level of fewer than ``min_cell`` rows.

    The file itself keeps every level and exact count (it sits with the real
    rows). Here the levels of one column and split that hold fewer than
    ``min_cell`` rows are pooled into one unnamed line, whose count is shown
    only when it reaches ``min_cell`` itself.
    """
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
    except (ValueError, pd.errors.ParserError):
        return []
    needed = {"split", "column", "level", "n_rows", "share"}
    if df.empty or not needed <= set(df.columns):
        return []
    rows = []
    for key, group in df.groupby(["split", "column"], sort=False):
        split, column = cast(tuple, key)
        small = (group["n_rows"] < min_cell) & (column != "(all)")
        rows += (
            group.loc[~small].assign(n_rows=lambda g: g["n_rows"].astype(str)).to_dict("records")
        )
        if small.any():
            pooled = int(group.loc[small, "n_rows"].sum())
            rows.append(
                {
                    "split": split,
                    "column": column,
                    "level": f"({int(small.sum())} level(s) under {min_cell} rows)",
                    "n_rows": band_count(pooled, min_cell),
                    "share": float(group.loc[small, "share"].sum()) if pooled >= min_cell else "",
                }
            )
    table = pd.DataFrame(rows, columns=["split", "column", "level", "n_rows", "share"])
    if len(table) > max_rows:
        return []
    return [_dataframe_to_markdown(table), ""]


def _readiness_lines(path: Path, links: _Links) -> list[str]:
    """Counts per data-readiness check (synthdata.data_readiness), with example columns."""
    if not path.exists():
        return ["_Not run (`data.readiness.enabled` is off, or imputation has not run)._"]
    findings = pd.read_csv(path)
    if findings.empty:
        return [f"No findings. Table: {links.file(path)}"]
    summary = (
        findings.groupby(["check", "status"], sort=False)["column"]
        .agg(
            columns="nunique",
            examples=lambda c: ", ".join(list(dict.fromkeys(c.astype(str)))[:5]),
        )
        .reset_index()
    )
    return [
        "Columns likely to be hard to model, checked on the train split before any fitting "
        "(advisory: nothing was changed). If results are weak, start here; each row of "
        f"{links.file(path)} says what to change.",
        "",
        _dataframe_to_markdown(summary),
        "",
    ]


def _data_section(cfg, paths: _Paths, links: _Links) -> str:
    lines = [
        "## 7. Data and preparation",
        "",
        "What went in: the split, the columns that may be hard to model, imputation and the "
        "hyperparameter search.",
        "",
        "### Patient-level split",
        "",
    ]
    start = len(lines)
    if paths.data is not None:
        split = paths.data / "split_report.csv"
        lines += _split_table(split, _min_cell(cfg))
        lines.append(f"Table: {links.maybe(split)}")
    lines[start:] = _fold_if_long("Show rows per split", lines[start:])
    lines += ["", "### Data readiness", ""]
    lines += _readiness_lines(paths.imputation / "data_readiness.csv", links)
    lines += ["", "### Columns and missingness", ""]
    plots = links.plots(paths.dataset_plots / "data")
    lines += (
        _fold("Show the data figures", plots)
        if plots
        else ["_Not rendered yet: run `synthdata-plot` with the `data` section._"]
    )
    lines += ["", "### Imputation", ""]
    plots = links.plots(paths.dataset_plots / "imputation")
    lines += (
        _fold("Show the imputation figures", plots)
        if plots
        else ["_Not rendered yet: run `synthdata-plot` with the `imputation` section._"]
    )
    lines += [
        "",
        "Plausibility of each column's imputed values: "
        f"{links.maybe(paths.imputation / 'imputation_validation_report.csv')}",
        "",
        "Drift of each column between the HPO-phase and final imputation: "
        + (
            f"{links.maybe(paths.imputation / 'imputation_drift.csv')}"
            if cfg.generation.hpo.enabled
            else "_skipped: HPO is off, so only the final imputation ran (fitted on all "
            "train rows)._"
        ),
    ]
    lines += ["", "### Hyperparameter search", ""]
    lines.append(
        f"Best parameters per model: {links.maybe(paths.generation / 'hpo_best_params.json')}"
    )
    lines.append("")
    plots = links.plots(paths.plots / "hpo")
    lines += (
        _fold("Show the search figures", plots)
        if plots
        else ["_No HPO plots (HPO off, or not rendered yet: run `synthdata-plot`)._"]
    )
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------
# 8. File index
# ---------------------------------------------------------------------------

#: File name -> what it holds, for the file index.
_FILE_DESCRIPTIONS = {
    "combined_evaluation.csv": "Every metric for every model: raw values and per-group scores.",
    "ranking_summary.csv": "One row per model: mean scores, intervals, gap to the best, ties, Pareto front.",
    "primary_metrics.csv": "Each primary metric per replicate: raw value, the two baseline anchors, anchored score.",
    "tstr_holdout.csv": "Holdout TSTR scores per class, and TSTS (train and test on synthetic).",
    "ranking_agreement.csv": "Agreement of each dataset's ranking of the predictive-model panel with the real ranking, with intervals.",
    "ranking_agreement_models.csv": "Macro AUPRC of every panel model per dataset: on the holdout, and on the dataset's own held-back rows.",
    "ranking_agreement_ceiling.csv": "The same agreement for resamples of the real training rows: the ceiling.",
    "feature_importance_agreement.csv": "Agreement of each dataset's most important features with those of halves of the real rows, for the panel's consensus and per panel model.",
    "feature_importance_ceiling.csv": "The same agreement between two halves of the real rows (the ceiling), and the level of unrelated lists.",
    "feature_importance.csv": "Permutation importance of every feature, per panel model and dataset. Names every column.",
    "fairness_gaps.csv": "Holdout fairness gap errors per model, with the classifier's holdout balanced accuracy and interval.",
    "fairness_gaps_by_group.csv": "Synthetic- and real-trained subgroup gaps per model, class and protected group.",
    "metric_directions.csv": "Whether higher, lower or closer to 0 is better for each metric, and its ideal value.",
    "ovr_per_class.csv": "Two-class SynthEval metrics per class (one vs rest).",
    "privacy_attacks.csv": "Every Anonymeter attack with interval and success rates.",
    "privacy_subgroups.csv": "Distance membership AUC per protected group, with patient counts and standard error; groups under the minimum count are left out.",
    "privacy_subgroups_detail.csv": "The same for every protected group, with exact patient counts.",
    "checks.csv": "Output sanity checks: pass or warn per model, with value and limit.",
    UNRANKED_FILENAME: (
        "Datasets scored but left out of the ranking (not scored on the reference number of "
        "rows): every "
        "metric value, and their anchored scores, not comparable with the ranked models'"
    ),
    "dataset_sizes.csv": (
        "Each scored dataset's origin, the rows supplied, the rows scored and the reference "
        "number of rows."
    ),
    "split_report.csv": "Rows, patients and class balance of each split.",
    "imputation_drift.csv": "Per-column drift between the HPO-phase and final imputation.",
    "imputation_validation_report.csv": "Per-column check that imputed values are plausible.",
    "data_readiness.csv": "Columns likely to be hard to model, with a suggested change (advisory).",
    "data_readiness_levels.csv": "The levels behind the readiness findings, with exact row counts.",
    "missing_blocks.csv": "Columns missing together and each missingness pattern's candidate label (advisory).",
    "missing_blocks_summary.csv": "The same patterns without the rules' values or small counts: the cut to share.",
    "dependency_violations.csv": "Share of rows breaking each accepted dependency rule, per model.",
    "sensitivity_index.csv": "Every file of this run with its sensitivity tier.",
    "syntheval_preset.json": "The SynthEval metrics that ran, with their settings.",
    "hpo_best_params.json": "Best hyperparameters found per model.",
    "generation_failures.json": "Models whose generation failed in this run, with the error.",
    "generation_record.json": (
        "Fingerprints of the data and settings the synthetic data was made from, and each "
        "CSV's SHA-256."
    ),
    "optuna_studies.db": "Optuna studies (open with optuna-dashboard).",
    "manifest.json": "What each stage of this experiment ran and produced.",
    "config_snapshot.json": "The full configuration this experiment ran with.",
    "full.csv": "Full dataset after cleaning.",
    "train.csv": "Training split (before imputation).",
    "test.csv": "Held-out test split (before imputation).",
    "train_imputed.csv": "Training split after the final imputation (what generators learn from).",
    "test_imputed.csv": "Test split after the final imputation (what evaluation scores against).",
}


def _area_folders(paths: _Paths) -> dict[str, Path]:
    """This run's folders by sensitivity area (see ``synthdata.sensitivity.AREAS``)."""
    folders = sensitivity.dataset_area_folders(paths.imputation, paths.dataset_plots)
    folders |= sensitivity.experiment_area_folders(
        paths.generation, paths.evaluation, paths.plots, paths.manifest
    )
    if paths.data is not None:
        folders["data"] = paths.data
    return folders


def _tier(path: Path, folders: dict[str, Path]) -> str:
    """A file's sensitivity tier; for a folder, the most sensitive tier inside it."""
    if path.is_dir():
        found = {
            hit[1]
            for hit in (
                sensitivity.tier_of_path(p, folders) for p in path.rglob("*") if p.is_file()
            )
            if hit is not None
        }
        order = [*sensitivity.TIERS, sensitivity.UNCLASSIFIED]
        return max(found, key=order.index) if found else ""
    # check_text False: the report on disk is the one being replaced by this one.
    hit = sensitivity.tier_of_path(path, folders, check_text=False)
    return hit[1] if hit is not None else ""


def _file_index_section(paths: _Paths, links: _Links, report_path: Path) -> str:
    folders = _area_folders(paths)
    lines = [
        "## 8. File index",
        "",
        "<details>",
        "<summary>Show every file, with its sensitivity tier</summary>",
        "",
        "Each file has a sensitivity tier, which says how far it may travel. This report's "
        "text is `aggregate`; the figures and tables it links to have their own tier, and a "
        "folder is listed with the most sensitive tier inside it.",
        "",
        sensitivity.tier_table_markdown(),
        "",
    ]
    if paths.manifest is not None:
        lines += [
            "Every file of this run is listed with its tier in "
            f"`{sensitivity.INDEX_FILENAME}` next to `manifest.json`; `synthdata-export` "
            "copies the files up to a tier into one folder.",
            "",
        ]
    lines += [
        sensitivity.REPORT_INDEX_HEADER,
        "| --- | --- | --- |",
    ]

    def add(path: Path, description: str | None = None):
        if path.exists() and path != report_path:
            desc = description or _FILE_DESCRIPTIONS.get(path.name, "")
            tier = _tier(path, folders)
            lines.append(f"| {links.file(path, path.name)} | {tier and f'`{tier}`'} | {desc} |")

    for path in sorted(paths.evaluation.glob("*")):
        if path.is_file():
            add(path)
    for directory, description in (
        (paths.evaluation / CARDS_DIRNAME, "One model card per candidate model."),
        (paths.cache / "syntheval_benchmark", "SynthEval's raw benchmark output."),
        (paths.evaluation_plots / "syntheval_plots", "SynthEval's per-metric diagnostic plots."),
    ):
        add(directory, description)
    # Not results of this run: what earlier runs of the experiment left, kept as evidence.
    # One archive for the whole experiment, or one per stage tree in the layout before 0.46.0.
    archives: dict[Path, list[str]] = {}
    for folder, label in (
        (paths.evaluation, "evaluation"),
        (paths.generation, "synthetic data"),
        (paths.plots, "plots"),
    ):
        archives.setdefault(layout.archive_root(folder) / SUPERSEDED_DIRNAME, []).append(label)
    for archive, labels in archives.items():
        if archive.is_dir():
            label = f"{SUPERSEDED_DIRNAME}/ ({', '.join(labels)})"
            lines.append(
                f"| {links.file(archive, label)} | `{_tier(archive, folders)}` | "
                "**Not this run's results.** Outputs of earlier runs of this experiment that "
                "a later run replaced or no longer produces (reports, tables, model cards, "
                "synthetic data fitted again, shareable copies, figures), one folder per run "
                "(UTC time), each with a `README.txt` saying why. |"
            )
    from synthdata.generation.record import latest_datasets

    # Only the sets evaluation read (see record.current_csvs); a folder
    # without a record is listed whole, as it was evaluated.
    scored = latest_datasets(paths.generation)
    sizes_path = paths.evaluation / sizes.SIZES_FILENAME
    subsampled = {}
    if sizes_path.exists():
        with contextlib.suppress(ValueError, KeyError, pd.errors.ParserError):
            table = pd.read_csv(sizes_path)
            table = table[table["rows_scored"] != table["rows_supplied"]]
            subsampled = dict(zip(table["model"], table["rows_scored"], strict=True))
    for path in sorted(paths.generation.glob("*.csv")):
        if scored is None or path.stem in scored:
            add(
                path,
                f"Synthetic data from `{path.stem}` (imputed; the scores are for a "
                f"{int(subsampled[path.stem])}-row subsample of it)."
                if path.stem in subsampled
                else f"Synthetic data from `{path.stem}` (imputed, as scored).",
            )
    add(
        paths.released,
        "Synthetic data to share: missing values put back where the real data has them.",
    )
    for name in (
        "hpo_best_params.json",
        "optuna_studies.db",
        "generation_failures.json",
        "generation_record.json",
    ):
        add(paths.generation / name)
    add(
        paths.generation / "diagnostics" / "class_sampling.csv",
        "Rows wanted and kept per class and model, and each model's own class shares "
        "(`generation.match_class_prior`).",
    )
    if paths.manifest is not None:
        add(paths.manifest)
        add(paths.manifest.parent / sensitivity.INDEX_FILENAME)
    if paths.config is not None:
        add(paths.config / "config_snapshot.json")
    for name in (
        "data_readiness.csv",
        "data_readiness_levels.csv",
        "missing_blocks_summary.csv",
        "missing_blocks.csv",
        "imputation_validation_report.csv",
        "imputation_drift.csv",
    ):
        add(paths.imputation / name)
    if paths.data is not None:
        for name in ("split_report.csv", "full.csv", "train.csv", "test.csv"):
            add(paths.data / name)
        for name in ("train_imputed.csv", "test_imputed.csv"):
            add(paths.data / "imputation_final" / name)
    add(paths.plots, "All plots of this experiment.")
    add(paths.dataset_plots, "Data and imputation plots (shared by every experiment).")
    lines += ["", "</details>"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

_CONTENTS = "\n".join(
    [
        "| Section | The question it answers |",
        "| --- | --- |",
        "| [1. At a glance](#1-at-a-glance) | Which model should I use, and what should I watch out for? |",
        "| [2. Ranking](#2-ranking) | How do the models compare? |",
        "| [3. Fidelity](#3-fidelity) | Does the synthetic data look like the real data? |",
        "| [4. Utility](#4-utility) | Do analyses on it give the real answers? |",
        "| [5. Privacy evidence](#5-privacy-evidence) | Could it expose a real patient? |",
        "| [6. Fairness](#6-fairness) | Are protected groups treated as in the real data? |",
        "| [7. Data and preparation](#7-data-and-preparation) | What went in? |",
        "| [8. File index](#8-file-index) | Where is every output, and who may see it? |",
    ]
)


def build_evaluation_report(
    cfg: Config,
    dataset: Dataset,
    combined: pd.DataFrame,
    extras: dict,
    experiment=None,
    report_dir: Path | None = None,
    evaluation_dir: Path | None = None,
) -> str:
    """Build the full Markdown evaluation report as a single string.

    ``evaluation_dir`` (default ``cfg.evaluation.output_dir``) is where the
    evaluation's tables are; those missing from ``extras`` are read from it.
    ``report_dir`` is the directory the report will be written to, and links
    are relative to it: by default where :func:`synthdata.layout.report_path`
    puts the report of that evaluation (the experiment folder, or the
    evaluation folder itself for a bare folder).
    """
    from synthdata.generation.dp_backend import learned_population_or_failure

    learned, learned_failure = learned_population_or_failure(cfg, dataset)
    evaluation_dir = Path(evaluation_dir or cfg.evaluation.output_dir)
    report_dir = Path(report_dir) if report_dir else layout.report_path(evaluation_dir).parent
    extras = _without_unranked(_load_extras(evaluation_dir, combined, extras))
    # The evaluated datasets, baselines included: the caller's
    # ``selected_datasets`` is the generation folder when synthdata-plot
    # rewrites the report, which is not the same list.
    model_names = sorted(str(m) for m in combined.index)
    paths = _Paths(cfg, dataset, experiment, evaluation_dir)
    links = _Links(report_dir)
    sections = [
        f"# Evaluation report: {dataset.name}",
        "",
        "The single page for this run. Each section opens on its answer; click a ▸ line for "
        "the explanation and the detail behind it.",
        "",
        _CONTENTS,
        "",
        _glance_section(cfg, dataset, combined, extras, model_names, experiment, paths, links),
        "",
        _ranking_section(cfg, combined, extras, paths, links),
        "",
        _fidelity_section(
            combined,
            extras,
            paths,
            links,
            model_names,
            learned,
            _min_cell(cfg),
            learned_failure,
        ),
        "",
        _utility_section(cfg, extras, paths, links),
        "",
        _privacy_section(cfg, combined, extras, paths, links),
        "",
        _fairness_section(combined, extras, paths, links, _min_cell(cfg)),
        "",
        _data_section(cfg, paths, links),
        "",
        _file_index_section(paths, links, report_dir / "report.md"),
        "",
    ]
    return "\n".join(sections)


def save_evaluation_report(
    cfg: Config,
    dataset: Dataset,
    combined: pd.DataFrame,
    extras: dict,
    experiment=None,
    path: Path | None = None,
) -> Path:
    """Build and write the Markdown evaluation report, returning its path.

    By default the report of the evaluation in ``cfg.evaluation.output_dir``,
    where :func:`synthdata.layout.report_path` puts it. With ``path`` the
    report is written there and its folder is taken as the evaluation folder.
    """
    if path:
        report_path = Path(path)
        evaluation_dir = report_path.parent
    else:
        evaluation_dir = Path(cfg.evaluation.output_dir)
        report_path = layout.report_path(evaluation_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg.evaluation.model_cards:
        paths = _Paths(cfg, dataset, experiment, evaluation_dir)
        try:
            write_model_cards(
                cfg,
                dataset,
                combined,
                evaluation_dir,
                paths.generation,
                paths.manifest,
                experiment,
                report_path=report_path,
            )
        except Exception as exc:  # noqa: BLE001 -- the cards must never stop the report
            logger.warning("[model cards] could not be written: %s", exc)
    report_text = build_evaluation_report(
        cfg,
        dataset,
        combined,
        extras,
        experiment,
        report_dir=report_path.parent,
        evaluation_dir=evaluation_dir,
    )
    # The plot stage writes the report again once the figures exist. A report
    # an earlier run left is not overwritten by one that reads differently.
    with versioned_write(report_path, evaluation_dir, _REWRITTEN) as draft:
        draft.write_text(report_text)
    logger.info("[report] wrote evaluation report to %s", report_path)
    return report_path
