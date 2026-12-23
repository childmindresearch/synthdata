"""Evaluation figures: interactive rank trade-offs and log-disparity reports."""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from synthdata.config import Config
from synthdata.evaluation.catalog import METRIC_TYPES
from synthdata.plotting import (
    save_matplotlib_figure,
    save_plotly_figure,
    shorten_label,
    wrapped_title,
)
from synthdata.utils import get_logger, model_sort_key, split_replicate_name

logger = get_logger(__name__)


def _is_hpo(name: str) -> bool:
    return split_replicate_name(name)[0].endswith("_hpo")


def _base_model(name: str) -> str:
    """Generator a row belongs to: ``"ctgan_hpo__rep2"`` -> ``"ctgan"``."""
    name = split_replicate_name(name)[0]
    return name[: -len("_hpo")] if name.endswith("_hpo") else name


#: Score columns of the ranked table: ``("__all__", <dimension>, "rank")``.
def _score_key(dim: str) -> tuple:
    return ("__all__", dim, "rank")


#: Marker of each kind of dataset, the same in the 2D and 3D trade-offs and
#: the metric overviews: (matplotlib marker, plotly symbol, legend text).
_KINDS = {
    "untuned": ("o", "circle", "Model, not tuned here"),
    "tuned": ("D", "diamond", "Model tuned by HPO"),
    "baseline": ("s", "square", "Baseline (reference)"),
}
_BASELINE_COLOR = "#8a8a8a"
#: Light to dark blue for the overall score. The lightest steps of the
#: matplotlib ramp are cut off: they vanish on a white page.
_SCORE_COLORS = ("#9dc8f7", "#519ced", "#2370cd", "#0e3d7e")


def _kind(model: str) -> str:
    from synthdata.evaluation.baselines import is_baseline

    return "baseline" if is_baseline(model) else "tuned" if _is_hpo(model) else "untuned"


def _score_colormap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("overall_score", _SCORE_COLORS)


def score_summary(combined: pd.DataFrame, front_keys: list | None = None) -> pd.DataFrame:
    """One row per model (seed replicates folded) with what the trade-off
    plots draw: for every score of the ranked table the mean over seeds and
    its 95% interval (``<dim>``, ``<dim>_low``, ``<dim>_high``), ``kind``
    (a key of :data:`_KINDS`), ``base`` (the generator, without ``_hpo``) and
    ``on_front``: whether no other candidate beats it on all ``front_keys``
    (synthdata.evaluation.primary.pareto_front; baselines are not candidates).
    """
    from synthdata.evaluation.combine import mean_and_interval
    from synthdata.evaluation.primary import pareto_front

    dims = [d for d in ("overall", *METRIC_TYPES) if _score_key(d) in combined.columns]
    groups = pd.Series(
        [split_replicate_name(name)[0] for name in combined.index], index=combined.index
    )
    rows = {}
    by_model = groups.groupby(groups, sort=False).groups
    for model in sorted(by_model, key=lambda m: model_sort_key(str(m))):
        row: dict = {"kind": _kind(str(model)), "base": _base_model(str(model))}
        for dim in dims:
            values = pd.to_numeric(combined.loc[by_model[model], _score_key(dim)], errors="coerce")
            row[dim], row[f"{dim}_low"], row[f"{dim}_high"] = mean_and_interval(values, 0.95)
        rows[str(model)] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["on_front"] = False
    front_dims = [key[1] for key in front_keys or []]
    candidates = table[table["kind"] != "baseline"]
    if front_dims and len(candidates):
        front = pareto_front(candidates[front_dims].astype(float))
        table.loc[front.index, "on_front"] = front.astype(bool)
    return table


def zoom_box(x: pd.Series, y: pd.Series) -> tuple | None:
    """``(x_low, x_high, y_low, y_high)`` of the crowded part of a scatter
    plot, or None when a second, enlarged panel would show little more.

    The crowded part holds the points inside Tukey's fences (quartiles plus
    or minus 1.5 interquartile ranges) on both axes. It is worth a panel when
    some point lies outside it and it covers less than half of the area that
    all points span. Every point is drawn in the full panel either way.
    """
    points = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(points) < 6:
        return None
    low, high = points.quantile(0.25), points.quantile(0.75)
    fence = 1.5 * (high - low)
    inside = points[((points >= low - fence) & (points <= high + fence)).all(axis=1)]
    span, crowded = points.max() - points.min(), inside.max() - inside.min()
    if len(inside) == len(points) or (span <= 0).any():
        return None
    if (crowded / span).prod() >= 0.5:
        return None
    pad = (crowded * 0.12).clip(lower=0.01)
    return (
        inside["x"].min() - pad["x"],
        inside["x"].max() + pad["x"],
        inside["y"].min() - pad["y"],
        inside["y"].max() + pad["y"],
    )


def _place_labels(ax, table: pd.DataFrame, x: str, y: str) -> None:
    """Name every row of ``table`` at its point, moved apart where names would overlap."""
    from adjustText import adjust_text
    from matplotlib.patheffects import withStroke

    texts = [
        ax.text(
            row[x],
            row[y],
            str(model),
            fontsize=8.5,
            fontweight="bold" if row["on_front"] else "normal",
            color="#555555" if row["kind"] == "baseline" else "#191919",
            zorder=6,
            path_effects=[withStroke(linewidth=2.5, foreground="white")],
        )
        for model, row in table.iterrows()
    ]
    if texts:
        # A fixed number of steps, not the default time limit: with that
        # the same scores would give another picture on a busy machine.
        adjust_text(
            texts,
            x=table[x].to_numpy(dtype=float),
            y=table[y].to_numpy(dtype=float),
            ax=ax,
            iter_lim=400,
            expand=(1.1, 1.6),
            force_text=(0.3, 0.5),
            force_static=(0.3, 0.6),
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.6},
        )


def plot_rank_tradeoff(
    combined: pd.DataFrame,
    x_key: tuple,
    y_key: tuple,
    x_label: str,
    y_label: str,
    title: str,
    front_keys: list | None = None,
):
    """Build a two-dimensional score trade-off scatter plot.

    One named point per model at its mean over seed replicates, with 95%
    interval bars when it has two or more. The shape says whether the model
    was tuned (diamond) or not (circle), a line joins a tuned model to its
    untuned version, and the shade is the overall score. Baselines are grey
    squares. Names in bold are on the Pareto front over ``front_keys`` (the
    candidates no other candidate beats on all those scores). Both scores are
    higher-is-better, so the top-right corner is best.

    When most models crowd one part of the plot, a second panel enlarges it
    (:func:`zoom_box`) and each model is named in one panel only.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    x, y = x_key[1], y_key[1]
    table = score_summary(combined, front_keys)
    unscored = [str(m) for m in table.index[table[[x, y]].isna().any(axis=1)]]
    table = table.drop(index=unscored)
    box = zoom_box(table[x], table[y])

    fig, axes = plt.subplots(
        1, 2 if box else 1, figsize=(15 if box else 11, 7), squeeze=False, layout="constrained"
    )
    panels = list(axes.flat)
    # The scale covers the models' own overall scores, so its ends are in use.
    has_overall = "overall" in table and table["overall"].notna().any()
    candidates = table[table["kind"] != "baseline"]
    shades = None
    if has_overall and len(candidates):
        low, high = candidates["overall"].min(), candidates["overall"].max()
        shades = plt.Normalize(low, high if high > low else low + 1e-9)
    cmap = _score_colormap()

    def color(row):
        if row["kind"] == "baseline":
            return _BASELINE_COLOR
        return cmap(shades(row["overall"])) if shades is not None else _SCORE_COLORS[2]

    any_interval = any_pair = False
    for ax in panels:
        for model, row in table.iterrows():
            shade = color(row)
            if pd.notna(row[f"{x}_low"]) and pd.notna(row[f"{y}_low"]):
                any_interval = True
                ax.errorbar(
                    row[x],
                    row[y],
                    xerr=[[row[x] - row[f"{x}_low"]], [row[f"{x}_high"] - row[x]]],
                    yerr=[[row[y] - row[f"{y}_low"]], [row[f"{y}_high"] - row[y]]],
                    fmt="none",
                    ecolor=shade,
                    elinewidth=0.9,
                    alpha=0.35,
                    zorder=2,
                )
            untuned = row["base"]
            if row["kind"] == "tuned" and untuned in table.index:
                any_pair = True
                ax.plot(
                    [table.loc[untuned, x], row[x]],
                    [table.loc[untuned, y], row[y]],
                    color="#666666",
                    lw=1.0,
                    ls=":",
                    zorder=3,
                )
            ax.scatter(
                row[x],
                row[y],
                s=95 if row["kind"] == "untuned" else 80,
                marker=_KINDS[row["kind"]][0],
                color=[shade],
                edgecolors="white",
                linewidths=1.0,
                zorder=4,
                label=str(model),
            )
        ax.set_xlabel(f"{x_label} (higher is better →)", fontsize=11)
        ax.set_ylabel(f"{y_label} (higher is better →)", fontsize=11)
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    # The full panel covers every point and its whole interval, so no bar is
    # cut off without a sign.
    full = panels[0]
    for dim, limit in ((x, full.set_xlim), (y, full.set_ylim)):
        ends = table[[dim, f"{dim}_low", f"{dim}_high"]].to_numpy(dtype=float)
        ends = ends[~pd.isna(ends)]
        if len(ends):
            low, high = min(0.0, ends.min()), max(1.0, ends.max())
            limit(low - 0.05 * (high - low), high + 0.05 * (high - low))
    # Anchored scores: 0 is the marginals baseline, 1 the reference level.
    for value in (0.0, 1.0):
        full.axvline(value, color="#bdbdbd", lw=0.9, zorder=1)
        full.axhline(value, color="#bdbdbd", lw=0.9, zorder=1)
    if box is not None:
        x_low, x_high, y_low, y_high = box
        # Room for the whole outline of the box.
        full.set_xlim(min(full.get_xlim()[0], x_low - 0.02), max(full.get_xlim()[1], x_high + 0.02))
        full.set_ylim(min(full.get_ylim()[0], y_low - 0.02), max(full.get_ylim()[1], y_high + 0.02))
        zoomed = panels[1]
        zoomed.set_xlim(x_low, x_high)
        zoomed.set_ylim(y_low, y_high)
        inside = table[x].between(x_low, x_high) & table[y].between(y_low, y_high)
        full.add_patch(
            Rectangle(
                (x_low, y_low),
                x_high - x_low,
                y_high - y_low,
                facecolor="none",
                edgecolor="#191919",
                lw=1.0,
                zorder=5,
            )
        )
        full.set_title("All models (the box is enlarged on the right)", fontsize=11)
        zoomed.set_title("Enlarged: bars may run past the panel", fontsize=11)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    grey = {"linestyle": "none", "color": "#666666", "markersize": 8, "markeredgecolor": "white"}
    handles = [
        Line2D([0], [0], marker=marker, label=text, **grey)
        for kind, (marker, _, text) in _KINDS.items()
        if (table["kind"] == kind).any()
    ]
    if any_pair:
        handles.append(
            Line2D([0], [0], color="#666666", lw=1.0, ls=":", label="Same model, untuned to tuned")
        )
    if any_interval:
        handles.append(
            Line2D([0], [0], color="#666666", lw=0.9, alpha=0.5, label="95% interval over seeds")
        )
    if table["on_front"].any():
        names = ", ".join(str(key[1]) for key in front_keys or [])
        handles.append(
            Line2D([], [], linestyle="none", label=f"Bold name: on the Pareto front ({names})")
        )
    # Below the axes, where it cannot cover a point.
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=9, frameon=False)
    if shades is not None:
        bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=shades, cmap=cmap), ax=panels, fraction=0.03, pad=0.01
        )
        bar.set_label("Overall score")
        bar.ax.spines[:].set_visible(False)
    if unscored:
        full.annotate(
            f"Not shown, a score is missing: {', '.join(unscored)}",
            (0, 1.005),
            xycoords="axes fraction",
            fontsize=8,
            va="bottom",
        )
    # Names last: they are placed by the final size of the axes.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    if box is not None:
        _place_labels(full, table[~inside], x, y)
        _place_labels(panels[1], table[inside], x, y)
    else:
        _place_labels(full, table, x, y)
    return fig


def tradeoff_triples(combined: pd.DataFrame) -> list[tuple]:
    """Every combination of three dimensions ``combined`` has scores of, in
    the order of ``METRIC_TYPES``: four for a run with all four dimensions."""
    present = [
        d
        for d in METRIC_TYPES
        if _score_key(d) in combined.columns
        and pd.to_numeric(combined[_score_key(d)], errors="coerce").notna().any()
    ]
    return list(combinations(present, 3))


def plot_rank_tradeoff_3d(combined: pd.DataFrame):
    """Build one interactive 3D scatter plot with a button per combination of
    three dimensions (:func:`tradeoff_triples`).

    Points, shapes and shades mean the same as in :func:`plot_rank_tradeoff`:
    one point per model at its mean over seeds, shade by overall score, grey
    baselines, a line from a tuned model to its untuned version. Single seeds
    are small dots. Hover shows every score of a point, including the
    dimension that is not on an axis; a click on a legend entry hides that
    kind of point, and a second row of buttons picks which models are named.
    A model without one of the three scores is left out of that view and
    named under the title.
    """
    import plotly.graph_objects as go

    from synthdata.evaluation.primary import pareto_dims

    triples = tradeoff_triples(combined)
    if not triples:
        raise ValueError("Cannot plot 3D score trade-off; fewer than three dimensions have scores")
    dims = [d for d in METRIC_TYPES if any(d in triple for triple in triples)]
    front = pareto_dims(dims)
    table = score_summary(combined, [_score_key(d) for d in front])
    has_overall = "overall" in table and table["overall"].notna().any()
    shown = [*(["overall"] if has_overall else []), *dims]
    candidates = table[table["kind"] != "baseline"]

    def hover(name, row, intervals: bool) -> str:
        lines = [f"<b>{name}</b>"]
        for dim in shown:
            text = "n/a" if pd.isna(row[dim]) else f"{row[dim]:.3f}"
            if intervals and pd.notna(row[f"{dim}_low"]):
                text += f" [{row[f'{dim}_low']:.2f}, {row[f'{dim}_high']:.2f}]"
            lines.append(f"{dim.title()}: {text}")
        if intervals and row["on_front"]:
            lines.append(f"On the Pareto front ({', '.join(front)})")
        return "<br>".join(lines)

    # Each layer is one trace: (trace without coordinates, its scores).
    layers: list[tuple] = []
    seeds = pd.DataFrame(
        {d: pd.to_numeric(combined[_score_key(d)], errors="coerce") for d in shown}
    )
    replicated = pd.Series(
        [split_replicate_name(str(name))[0] for name in seeds.index], index=seeds.index
    ).duplicated(keep=False)
    if replicated.any():
        seeds = seeds[replicated]
        layers.append(
            (
                {
                    "mode": "markers",
                    "name": "Single seed",
                    "marker": {"size": 2.5, "color": "#666666", "opacity": 0.45},
                    "hovertext": [hover(name, row, False) for name, row in seeds.iterrows()],
                    "hoverinfo": "text",
                },
                seeds,
            )
        )
    pairs = [
        (row["base"], model)
        for model, row in table.iterrows()
        if row["kind"] == "tuned" and row["base"] in table.index
    ]
    if pairs:
        # A blank row after each pair breaks the line.
        names = [name for pair in pairs for name in (*pair, None)]
        ends = table[dims].astype(float).reindex(names)
        layers.append(
            (
                {
                    "mode": "lines",
                    "name": "Untuned to tuned",
                    "line": {"color": "#8a8a8a", "width": 3},
                    "hoverinfo": "skip",
                },
                ends,
            )
        )
    for kind, (_, symbol, text) in _KINDS.items():
        part = table[table["kind"] == kind]
        if part.empty:
            continue
        marker: dict = {
            "size": 5 if kind == "tuned" else 7,
            "symbol": symbol,
            "line": {"color": "white", "width": 1},
        }
        if kind == "baseline" or not has_overall:
            marker["color"] = _BASELINE_COLOR if kind == "baseline" else _SCORE_COLORS[2]
        else:
            marker |= {"color": part["overall"].tolist(), "coloraxis": "coloraxis"}
        layers.append(
            (
                {
                    "mode": "markers",
                    "name": text,
                    "marker": marker,
                    "hovertext": [hover(name, row, True) for name, row in part.iterrows()],
                    "hoverinfo": "text",
                },
                part,
            )
        )

    # Which models are named: a layer of text per choice, one shown at a time.
    # (Changing the text of a layer that is already drawn leaves the new names
    # at another size.) The first choice is the one shown on opening: names of
    # every model on a crowded plot cover each other, and hover names any point.
    baseline = table["kind"] == "baseline"
    choices: list[tuple] = []
    if has_overall and len(candidates):
        top = candidates["overall"].astype(float).nlargest(5).index
        choices.append(("Name top 5 overall", baseline | table.index.isin(top)))
    if table["on_front"].any():
        choices.append(("Name Pareto front", baseline | table["on_front"].astype(bool)))
    choices.append(("Name all", pd.Series(True, index=table.index)))
    first_name_layer = len(layers)
    for number, (_, named) in enumerate(choices):
        part = table[named]
        layers.append(
            (
                {
                    "mode": "text",
                    "text": [str(m) for m in part.index],
                    "textposition": "top center",
                    "textfont": {"size": 10, "color": "#191919"},
                    "hoverinfo": "skip",
                    "showlegend": False,
                    "visible": number == 0,
                },
                part,
            )
        )
    name_layers = list(range(first_name_layer, len(layers)))

    def coordinates(triple: tuple) -> dict:
        return {
            axis: [[None if pd.isna(v) else float(v) for v in scores[dim]] for _, scores in layers]
            for axis, dim in zip("xyz", triple, strict=True)
        }

    def title(triple: tuple) -> str:
        text = f"{', '.join(d.title() for d in triple[:-1])} and {triple[-1].title()} trade-off"
        left_out = table.index[table[list(triple)].isna().any(axis=1)]
        if len(left_out):
            text += f"<br><sup>Not shown, a score is missing: {', '.join(map(str, left_out))}</sup>"
        return text

    def axis_titles(triple: tuple) -> dict:
        return {
            f"scene.{axis}axis.title.text": f"{dim.title()} (higher is better)"
            for axis, dim in zip("xyz", triple, strict=True)
        }

    first = coordinates(triples[0])
    fig = go.Figure(
        [
            go.Scatter3d(x=first["x"][i], y=first["y"][i], z=first["z"][i], **trace)
            for i, (trace, _) in enumerate(layers)
        ]
    )
    views = [
        {
            "label": " · ".join(d.title() for d in triple),
            "method": "update",
            "args": [coordinates(triple), {"title.text": title(triple), **axis_titles(triple)}],
        }
        for triple in triples
    ]
    wall = {"backgroundcolor": "white", "gridcolor": "#d9d9d9", "zerolinecolor": "#8a8a8a"}
    buttons = {
        "type": "buttons",
        "direction": "right",
        "xanchor": "left",
        "x": 0,
        "showactive": True,
    }
    fig.update_layout(
        title={"text": title(triples[0]), "x": 0.01, "y": 0.98, "yanchor": "top"},
        scene={
            **{
                f"{axis}axis": {"title": {"text": text}, **wall}
                for axis, text in zip("xyz", axis_titles(triples[0]).values(), strict=True)
            },
            "camera": {"eye": {"x": 1.5, "y": 1.5, "z": 0.8}},
            "aspectmode": "cube",
        },
        updatemenus=[
            {**buttons, "y": 1.1, "yanchor": "top", "buttons": views},
            {
                **buttons,
                "y": 1.03,
                "yanchor": "top",
                "buttons": [
                    {
                        "label": label,
                        "method": "restyle",
                        "args": [{"visible": [i == shown_layer for i in name_layers]}, name_layers],
                    }
                    for label, shown_layer in [
                        *zip([label for label, _ in choices], name_layers, strict=True),
                        ("No names", None),
                    ]
                ],
            },
        ],
        legend={"x": 0.01, "y": 0.01, "yanchor": "bottom", "bgcolor": "rgba(255,255,255,0.8)"},
        coloraxis={
            "colorscale": list(_SCORE_COLORS),
            "colorbar": {"title": {"text": "Overall score"}, "thickness": 14, "len": 0.6},
        },
        margin={"l": 0, "r": 0, "b": 0, "t": 130},
    )
    return fig


def save_rank_tradeoff_plots(cfg: Config, combined: pd.DataFrame, output_dir: str | Path) -> None:
    """Save the interactive 3D and the static pairwise score trade-off plots."""
    from synthdata.evaluation.primary import pareto_dims

    root = Path(output_dir)
    output_dir = root / "evaluation"
    if tradeoff_triples(combined):
        fig = plot_rank_tradeoff_3d(combined)
        save_plotly_figure(fig, output_dir / "rank_tradeoff_3d", ("html",), root=root)
    else:
        logger.warning("Skipping rank_tradeoff_3d; fewer than three dimensions have scores")

    present = [d for d in METRIC_TYPES if _score_key(d) in combined.columns]
    front = pareto_dims(present)
    for x, y in combinations(METRIC_TYPES, 2):
        filename = f"{x}_vs_{y}"
        missing = [d for d in (x, y) if d not in present]
        if missing:
            logger.warning("Skipping %s; missing score columns: %s", filename, missing)
            continue
        figure = plot_rank_tradeoff(
            combined,
            _score_key(x),
            _score_key(y),
            f"{x.title()} score",
            f"{y.title()} score",
            f"{x.title()} vs {y.title()}",
            front_keys=[_score_key(d) for d in front],
        )
        try:
            save_matplotlib_figure(
                figure, output_dir / filename, cfg.plots.dpi, cfg.plots.formats, root=root
            )
        finally:
            plt.close(figure)


def save_log_disparity_plots(
    log_disparity_reports: dict[str, dict], output_dir: str | Path
) -> None:
    root = Path(output_dir)
    output_dir = root / "evaluation" / "log_disparity"
    for name, report in log_disparity_reports.items():
        fig = report.get("report_figure")
        if fig is None and "error" not in report:
            from synthdata.log_disparity.metric_log_disparity import (
                build_log_disparity_report_figure,
            )

            fig = build_log_disparity_report_figure(report)
        if fig is None:
            if "error" in report:
                logger.warning(
                    "[plot] skipping persisted failed log-disparity report for model %s: %s",
                    name,
                    report["error"],
                )
            continue
        save_plotly_figure(fig, output_dir / name, ("html",), root=root)


#: Short note shown with each direction in the metric overview titles.
_DIRECTION_NOTE = {
    "higher": "higher is better",
    "lower": "lower is better",
    "closer to 0": "closer to 0 is better",
    "unranked": "reported, not ranked",
    "unknown": "direction unknown",
}


#: Metrics of each type, most important first (the panel order of the
#: overview figures). Each entry is a name or a name prefix; metrics matching
#: none keep their order after the listed ones. Fidelity: associations
#: between columns against the holdout, then whether real and synthetic rows
#: can be told apart, then joint and marginal distances. Utility: how well
#: models trained on synthetic data predict real holdout rows, then the
#: synthetic-only scores and real-data references. Privacy: attacks
#: with a calibrated baseline (Anonymeter, distance MIA), then distance to
#: train against holdout, then the other attack and distance scores, then
#: the k-anonymity family. Fairness: how far a synthetic-trained model's group
#: gaps are from the real-trained model's, then subgroup privacy, then the
#: within-synthetic gaps.
METRIC_PRIORITY = {
    "fidelity": [
        "corr_mat_diff_holdout",
        "corr_mat_diff",
        "mutual_inf_diff",
        "detection.detection_xgb",
        "avg_pMSE",
        "detection.",
        "nnaa",
        "stats.alpha_precision",
        "stats.prdc",
        "stats.max_mean_discrepancy",
        "stats.wasserstein_dist",
        "pca_",
        "avg_dwm_diff",
        "avg_cio",
        "ks_tvd_stat",
        "frac_ks_sigs",
        "avg_h_dist",
        "stats.",
        "avg_qMSE",
        "sanity.",
    ],
    "utility": [
        "tstr_macro_auprc",
        "tstr_kappa",
        "tstr_macro_f1",
        "tstr_balanced_accuracy",
        "avg_F1_diff_hout",
        "performance.xgb.syn_ood",
        "performance.mlp.syn_ood",
        "performance.linear_model.syn_ood",
        "auroc",
        "performance.feat_rank_distance",
        "avg_F1_diff",
        "performance.",
        "tsts_",
    ],
    "privacy": [
        "anonymeter_",
        "domias_mia_auc",
        "distance_mia_auc",
        "dcr_closer_to_train_share",
        "dcr_holdout_ratio",
        "nndr_holdout_ratio",
        "mia_",
        "priv_loss_nnaa",
        "priv_loss_nndr",
        "eps_identif_risk",
        "priv_loss_eps",
        "privacy.identifiability_score",
        "stats.alpha_precision.authenticity",
        "sanity.common_rows_proportion",
        "att_discl_risk",
        "attack.",
        "hit_rate",
        "median_DCR",
        "avg_nndr",
        "privacy.delta-presence",
        "privacy.k-map",
        "privacy.k-anonymization",
        "privacy.distinct l-diversity",
    ],
    "fairness": [
        "equalized_odds_gap_error",
        "equal_opportunity_gap_error",
        "demographic_parity_gap_error",
        "subgroup_distance_mia_auc_gap",
        "subgroup_distance_mia_auc_max",
        "log_disparity_mean_abs",
        "log_disparity_share_significant",
        "log_disparity_",
        "equalized_odds",
        "eqo_",
        "equal_opportunity",
        "eo_",
        "statistical_parity",
        "sp_",
        "fairness_signal",
    ],
}


def metric_priority(metric_type: str, metric: str) -> int:
    """Position of ``metric`` in :data:`METRIC_PRIORITY` (unlisted metrics last)."""
    order = METRIC_PRIORITY.get(metric_type, [])
    for i, entry in enumerate(order):
        if metric == entry or metric.startswith(entry):
            return i
    return len(order)


def metric_overview_table(combined: pd.DataFrame, metric: tuple) -> pd.DataFrame:
    """Mean and 95% interval over seed replicates of one raw metric, per model.

    Rows are base models (``"ctgan__rep2"`` counts as ``"ctgan"``); columns
    ``mean``, ``ci_low``, ``ci_high`` and ``n`` (NaN interval for one seed).
    """
    from synthdata.evaluation.combine import mean_and_interval

    values = pd.to_numeric(combined[metric], errors="coerce")
    models = pd.Series(
        [split_replicate_name(name)[0] for name in combined.index], index=combined.index
    )
    rows = {}
    for model, names in models.groupby(models, sort=False).groups.items():
        mean, low, high = mean_and_interval(values[names], 0.95)
        rows[model] = {
            "mean": mean,
            "ci_low": low,
            "ci_high": high,
            "n": values[names].notna().sum(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _is_unranked(directions: pd.DataFrame | None, key: tuple) -> bool:
    return directions is not None and directions["direction"].get(key) == "unranked"


def plot_metric_overview(
    combined: pd.DataFrame,
    directions: pd.DataFrame | None,
    metric_type: str,
    n_cols: int = 3,
    ranked: bool | None = None,
):
    """One small panel per raw metric of ``metric_type``: every seed replicate
    as a faint dot, each model's mean over them as a larger mark (circle:
    untuned, diamond: tuned, grey square: baseline), the better direction in
    the title and the ideal value as a green line where one exists.
    ``ranked`` keeps only the metrics that are ranked (True) or only those
    reported without a rank (False). Returns None when no metric is left.

    The seeds themselves are drawn, not a 95% interval of their mean: from
    three seeds a Student-t interval is about 4.3 standard errors to each
    side, which runs past what a share or an AUC can be and flattens the
    differences between models. The scores' intervals are in
    ``ranking_summary.csv``.
    """
    import math

    metrics = [
        key
        for key in combined.columns
        if key[0] not in ("__all__", "legacy")
        and key[1] == metric_type
        and key[2] != "rank"
        and pd.to_numeric(combined[key], errors="coerce").notna().any()
        and (ranked is None or _is_unranked(directions, key) != ranked)
    ]
    if not metrics:
        return None
    metrics = sorted(metrics, key=lambda key: metric_priority(metric_type, key[2]))
    replicate_of = pd.Series(
        [split_replicate_name(name)[0] for name in combined.index], index=combined.index
    )
    models = sorted(replicate_of.unique(), key=model_sort_key)
    n_cols = min(n_cols, len(metrics))
    n_rows = math.ceil(len(metrics) / n_cols)
    height = max(1.8, 0.2 * len(models) + 0.9)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.8 + 3.6 * n_cols, height * n_rows + 0.4),
        squeeze=False,
        sharey=True,
    )
    position = {model: i for i, model in enumerate(models)}
    for ax, key in zip(axes.flat, metrics, strict=False):
        values = pd.to_numeric(combined[key], errors="coerce")
        direction = (
            directions["direction"].get(key, "unknown") if directions is not None else "unknown"
        )
        ideal = (
            directions["ideal"].get(key, float("nan")) if directions is not None else float("nan")
        )
        for model, i in position.items():
            seeds = values[replicate_of == model].dropna()
            if seeds.empty:
                continue
            kind = _kind(str(model))
            color = _BASELINE_COLOR if kind == "baseline" else _SCORE_COLORS[2]
            if len(seeds) > 1:
                ax.plot(seeds, [i] * len(seeds), "o", color=color, ms=3, alpha=0.4, mew=0)
            ax.plot(seeds.mean(), i, _KINDS[kind][0], color=color, ms=5.5, mec="white", mew=0.6)
        if pd.notna(ideal):
            ax.axvline(ideal, color="#2e8b57", lw=1.2, ls="--", zorder=1)
        arrow = {"higher": " →", "lower": " ←"}.get(direction, "")
        note = _DIRECTION_NOTE.get(direction, direction)
        if key[2].startswith("performance.") and key[2].endswith(".gt"):
            # synthcity's "ground truth" score never sees the synthetic data.
            note, arrow = "reference: trained on real data", ""
        ax.set_title(f"{wrapped_title(key[2], 40)}\n{note}{arrow}", fontsize=9)
        ax.tick_params(labelsize=8.5)
        ax.locator_params(axis="x", nbins=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e0e0", lw=0.8)
        # A faint line per model leads the eye from the name to its marks.
        ax.grid(axis="y", color="#f0f0f0", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(metrics) :]:
        ax.set_visible(False)
    axes[0, 0].set_yticks(list(position.values()), models)
    # Once for the whole figure: the panels share the axis, so a call per row
    # turned it back over in a figure with an even number of rows.
    axes[0, 0].set_ylim(len(models) - 0.5, -0.5)
    # No figure title: report.md explains the panels, and a title overlapped
    # the first row of panel titles.
    fig.tight_layout()
    return fig


def save_metric_overview_plots(
    cfg: Config, combined: pd.DataFrame, directions: pd.DataFrame | None, output_dir: str | Path
) -> None:
    """Save ``metrics_<type>`` (the ranked metrics of the type) and
    ``metrics_<type>_unranked`` (those reported without a rank) under
    ``<output_dir>/evaluation``. Apart, so that the figure the report embeds
    holds what the ranking reads, not dozens of per-group gaps."""
    root = Path(output_dir)
    output_dir = root / "evaluation"
    for metric_type in METRIC_TYPES:
        for ranked, suffix in ((True, ""), (False, "_unranked")):
            fig = plot_metric_overview(combined, directions, metric_type, ranked=ranked)
            if fig is None:
                continue
            try:
                save_matplotlib_figure(
                    fig,
                    output_dir / f"metrics_{metric_type}{suffix}",
                    cfg.plots.dpi,
                    cfg.plots.formats,
                    root=root,
                )
            finally:
                plt.close(fig)


#: Features of the real data's list in the top-features figure.
TOP_FEATURES = 15
#: A feature outside that list gets a row when a model has it this high.
_MODEL_TOP = 5
#: Most rows of the figure; it says how many features it leaves out.
_MAX_FEATURE_ROWS = 30
#: Column that stands for the real data in the top-features figure.
REAL_LABEL = "real data"


def top_feature_table(importance: pd.DataFrame) -> pd.DataFrame:
    """Features x models: each model's consensus importance, the mean over its
    seed replicates, with the mean over the halves of the real rows as the
    first column (:data:`REAL_LABEL`).

    ``importance`` is ``feature_importance.csv``. Consensus values are shares:
    each panel model's importances are scaled to sum to 1 and averaged.
    Models come in the order of every other figure, features by their
    importance on the real data.
    """
    from synthdata.evaluation.feature_importance import CONSENSUS, HALF_PREFIX

    rows = importance[importance["model"] == CONSENSUS]
    names = rows["dataset"].astype(str)
    group = names.map(
        lambda n: REAL_LABEL if n.startswith(HALF_PREFIX) else split_replicate_name(n)[0]
    )
    table = rows.assign(group=group).pivot_table(
        index="feature", columns="group", values="importance", aggfunc="mean"
    )
    if REAL_LABEL not in table:
        return pd.DataFrame()
    models = sorted((c for c in table.columns if c != REAL_LABEL), key=model_sort_key)
    table.index = table.index.astype(str)
    return table[[REAL_LABEL, *models]].sort_values(REAL_LABEL, ascending=False, kind="stable")


def plot_top_features(importance: pd.DataFrame):
    """Heatmap of the features predictive models rely on, real data against
    each synthetic dataset. Returns None when there is nothing to compare.

    A row per feature: the real data's :data:`TOP_FEATURES` most important
    ones, then those some generator's dataset puts in its first five although
    the real data does not. The shade is the feature's share of the
    importance, the number its place in that dataset's list (1 to 10).
    """
    from synthdata.evaluation.baselines import is_baseline

    table = top_feature_table(importance)
    if table.shape[1] < 2:
        return None
    # No place for a feature of zero importance: many are, and a place among
    # equals would follow the real data's order and look like agreement.
    places = table.where(table > 0).rank(ascending=False, method="min")
    main = list(table.index[:TOP_FEATURES])
    # Baselines do not add rows: what a dataset without any relation to the
    # target relies on is noise.
    generators = [c for c in table.columns[1:] if not is_baseline(c)]
    lifted = places.loc[table.index[TOP_FEATURES:], generators].min(axis=1)
    extra = table.loc[lifted.index[lifted <= _MODEL_TOP], generators].max(axis=1)
    extra = extra.sort_values(ascending=False, kind="stable")
    shown = list(extra.index[: _MAX_FEATURE_ROWS - len(main)])
    features = main + shown
    data = table.loc[features]

    fig, ax = plt.subplots(
        figsize=(3.2 + 0.42 * data.shape[1], 2.2 + 0.3 * len(features)), layout="constrained"
    )
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("importance", ("#ffffff", *_SCORE_COLORS))
    top = max(float(data.max().max()), 1e-9)
    image = ax.imshow(data, cmap=cmap, vmin=0, vmax=top, aspect="auto")
    for i, feature in enumerate(features):
        for j, column in enumerate(data.columns):
            place = places.loc[feature, column]
            if place <= 10 and pd.notna(data.iloc[i, j]):
                ax.text(
                    j,
                    i,
                    f"{place:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if data.iloc[i, j] > 0.45 * top else "#191919",
                )
    ax.set_xticks(range(data.shape[1]), list(data.columns), rotation=90, fontsize=8.5)
    ax.set_yticks(range(len(features)), [shorten_label(f, 40) for f in features], fontsize=8.5)
    ax.get_xticklabels()[0].set_fontweight("bold")
    # Lines set the real data, the generators and the baselines apart, and
    # the real data's own features from those only generators rank high.
    ax.axvline(0.5, color="#191919", lw=1.2)
    if generators and len(generators) < data.shape[1] - 1:
        ax.axvline(len(generators) + 0.5, color="#191919", lw=1.2)
    if shown:
        ax.axhline(len(main) - 0.5, color="#191919", lw=1.2)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    note = f"Above the line: the real data's top {len(main)}." if shown else ""
    if shown:
        note += f" Below: others in the top {_MODEL_TOP} of some generator"
        note += f" ({len(extra) - len(shown)} more not shown)." if len(extra) > len(shown) else "."
    ax.set_title(
        f"Which features predictive models rely on\nNumber: place in that dataset's list, first 10 only. {note}",
        fontsize=10,
        loc="left",
    )
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01)
    bar.set_label("Share of the importance (mean over the panel)")
    bar.ax.spines[:].set_visible(False)
    return fig


def save_top_features_plot(cfg: Config, evaluation_dir: str | Path, output_dir: str | Path) -> None:
    """Save ``top_features`` under ``<output_dir>/evaluation`` when the run
    measured feature importance (``feature_importance.csv``). The figure
    names columns, so its sensitivity tier is ``real-detail``. Datasets kept
    out of the ranking (``unranked_datasets.csv``) are left out, as in the
    report's tables: next to the ranked models they would read as comparable."""
    from synthdata.evaluation.combine import UNRANKED_FILENAME
    from synthdata.evaluation.feature_importance import IMPORTANCE_FILENAME

    path = Path(evaluation_dir) / IMPORTANCE_FILENAME
    if not path.exists():
        return
    importance = pd.read_csv(path)
    unranked = Path(evaluation_dir) / UNRANKED_FILENAME
    if unranked.exists():
        names = importance["dataset"].astype(str)
        table = pd.read_csv(unranked, index_col=0, header=[0, 1, 2])
        left_out = {split_replicate_name(str(name))[0] for name in table.index}
        importance = importance[
            ~names.map(lambda name: split_replicate_name(name)[0]).isin(left_out)
        ]
    fig = plot_top_features(importance)
    if fig is None:
        return
    root = Path(output_dir)
    try:
        save_matplotlib_figure(
            fig, root / "evaluation" / "top_features", cfg.plots.dpi, cfg.plots.formats, root=root
        )
    finally:
        plt.close(fig)
