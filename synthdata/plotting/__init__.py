"""Shared plotting helpers: figure saving for both matplotlib and Plotly figures."""

import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from synthdata.utils import ensure_dir, get_logger, versioned_write

logger = get_logger(__name__)


def _label_sort_key(value) -> tuple:
    """Sort numbers (and labels that read as numbers, e.g. "10.0") by value, then
    text, with the numbers inside a text by value too ("code_2" before "code_10")."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float("nan")
    if number == number:
        return (0, number, ())
    # Alternates text and digits, so equal positions always hold the same type.
    parts = re.split(r"([0-9]+)", str(value))
    return (1, 0.0, tuple(int(p) if i % 2 else p for i, p in enumerate(parts)))


def ordered_categories(values: set, configured_order: list | None = None) -> list:
    """Return category labels in configured order, then the rest sorted.

    Labels outside the configured order sort by numeric value when they read
    as numbers, so codes stored as text come out 1, 2, ..., 10 rather than
    1, 10, 11, 2.
    """
    present = set(values)
    ordered = [value for value in configured_order or [] if value in present]
    extras = present - set(ordered)
    return ordered + sorted(extras, key=_label_sort_key)


def shorten_label(text: str, width: int) -> str:
    """Cut ``text`` to ``width`` characters, ending in "..." when cut.

    Unlike ``textwrap.shorten`` this also works on names without spaces.
    """
    return text if len(text) <= width else text[: width - 3] + "..."


def wrapped_title(text: str, width: int = 32, max_lines: int = 3) -> str:
    """Wrap a long column name so it fits over one subplot.

    ``tight_layout`` keeps every title inside its grid cell, so a single-line
    title wider than the axes squeezes the axes to a sliver. Wrapping (and
    shortening past ``max_lines``) keeps the plot area at full width. Names
    break after ``_``, ``.``, ``-`` or a space, inside a word only when the
    word alone is wider than a line.
    """
    lines = [""]
    for part in re.findall(r"[^_.\s-]*[_.\s-]+|[^_.\s-]+$", str(text)):
        for piece in textwrap.wrap(part, width, drop_whitespace=False):
            if len((lines[-1] + piece).rstrip()) <= width:
                lines[-1] += piece
            else:
                lines.append(piece)
    lines = [line.strip() for line in lines]
    if len(lines) > max_lines:
        lines = [*lines[: max_lines - 1], lines[max_lines - 1][: width - 3] + "..."]
    return "\n".join(lines)


#: Most categories a panel of normal width labels one by one. A column with
#: more gets a panel as wide as the figure (see panel_grid).
MAX_PANEL_CATEGORIES = 20

#: Most labels a panel as wide as the figure can hold side by side.
MAX_WIDE_LABELS = 110


def set_category_ticks(ax, positions, categories, max_labels: int = MAX_PANEL_CATEGORIES) -> None:
    """Label categorical bars so the labels stay inside the subplot.

    Long or many labels are shortened and rotated, and past ``max_labels`` only
    every k-th bar is labelled. Unrotated labels wider than the axes would make
    ``tight_layout`` shrink every plot in that grid column.
    """
    labels = [str(c) for c in categories]
    step = -(-len(labels) // max_labels) if labels else 1
    ax.set_xticks(list(positions)[::step])
    shown = labels[::step]
    if step > 1:
        ax.set_xlabel(f"{len(labels)} levels, every {step}. one named", fontsize=7)
    # The longest label decides: each has the same share of the width.
    if len(shown) > MAX_PANEL_CATEGORIES:
        ax.set_xticklabels([shorten_label(label, 28) for label in shown], rotation=90, fontsize=6.5)
        ax.set_xlim(-1, len(labels))
    elif len(shown) > 6 or max(map(len, shown), default=0) * len(shown) > 28:
        shown = [shorten_label(label, 18) for label in shown]
        ax.set_xticklabels(shown, rotation=45, ha="right", fontsize=7)
    else:
        ax.set_xticklabels(shown)


def panel_grid(wide: list[bool], ncols: int, panel_size: tuple[float, float]):
    """A figure with one panel per entry of ``wide``, ``ncols`` to a row.

    An entry that is True gets a row of its own, as wide as the figure, below
    the others: a column with dozens of categories cannot name its bars in a
    normal panel, and naming only some of them makes a reader take a bar for
    its neighbour. Returns the figure and the axes in the order of ``wide``.
    """
    import matplotlib.pyplot as plt

    n_narrow, n_wide = wide.count(False), wide.count(True)
    # Three panels wide when a full-width panel needs the room.
    ncols = max(min(ncols, n_narrow), 1 if not n_wide else min(ncols, 3))
    narrow_rows = -(-n_narrow // ncols)
    nrows = max(narrow_rows + n_wide, 1)
    fig = plt.figure(figsize=(panel_size[0] * ncols, panel_size[1] * nrows))
    grid = fig.add_gridspec(nrows, ncols)
    axes, narrow_seen, wide_seen = [], 0, 0
    for is_wide in wide:
        if is_wide:
            axes.append(fig.add_subplot(grid[narrow_rows + wide_seen, :]))
            wide_seen += 1
        else:
            axes.append(fig.add_subplot(grid[narrow_seen // ncols, narrow_seen % ncols]))
            narrow_seen += 1
    return fig, axes


#: Colors of the first and second sample in every comparison (real or
#: observed first, synthetic or imputed second).
SAMPLE_COLORS = ("#257de0", "#f47230")


def figure_legend(fig, labels: tuple[str, str]) -> None:
    """One legend above all panels, for panels that share their colors.

    A legend in every panel covers bars and says the same thing each time.
    Call after ``tight_layout``: the legend goes above the layout, and the
    figure is saved with a tight bounding box.
    """
    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(facecolor=color, label=label)
            for label, color in zip(labels, SAMPLE_COLORS, strict=True)
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=len(labels),
        frameon=False,
        fontsize=10,
    )


def draw_categories(ax, samples: dict[str, pd.Series], order: list | None = None) -> None:
    """Side-by-side bars of each sample's category shares.

    ``samples`` maps a legend label to category shares (index: category).
    """
    categories = ordered_categories(set().union(*(s.index for s in samples.values())), order)
    positions = np.arange(len(categories))
    width = 0.8 / len(samples)
    for i, ((label, shares), color) in enumerate(zip(samples.items(), SAMPLE_COLORS, strict=False)):
        # A dict, because Series.get reads a whole-number label as a position
        # when the index mixes numbers and text.
        share_of = shares.to_dict()
        ax.bar(
            positions + (i - (len(samples) - 1) / 2) * width,
            [share_of.get(c, 0) for c in categories],
            width,
            color=color,
            label=label,
            zorder=3,
        )
    wide = len(categories) > MAX_PANEL_CATEGORIES
    set_category_ticks(ax, positions, categories, MAX_WIDE_LABELS if wide else MAX_PANEL_CATEGORIES)


#: A whole-number column with at most this many values between its lowest and
#: highest gets one bar per value.
MAX_UNIT_BARS = 60


def draw_numbers(ax, samples: dict[str, pd.Series], bins: int = 20) -> None:
    """Histograms of numeric samples on the same bin edges.

    Shared edges make bar heights comparable: with edges of its own, a sample
    with one far-off value gets wider bars than the other. Whole numbers over
    a short range get one bar per value (their share of the rows) and no
    smooth curve, which would show dips between values that cannot occur.
    Other columns get densities with a kernel density estimate.

    The panel covers the first sample (real or observed) and up to its whole
    range again on either side. Values of the second sample further out are
    counted in a note with the furthest one: on the axis, one of them would
    press everything else into a single bar.
    """
    clean = {}
    for label, values in samples.items():
        numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        clean[label] = numbers[np.isfinite(numbers)]
    every = np.concatenate(list(clean.values()))
    if not every.size:
        ax.text(0.5, 0.5, "no values", ha="center", va="center", transform=ax.transAxes)
        return
    low, high = every.min(), every.max()
    first = next(iter(clean.values()))
    if first.size and np.ptp(first) > 0:
        low = max(low, first.min() - np.ptp(first))
        high = min(high, first.max() + np.ptp(first))
    inside = {label: v[(v >= low) & (v <= high)] for label, v in clean.items()}
    notes = []
    for label, numbers in clean.items():
        beyond = numbers[(numbers < low) | (numbers > high)]
        if beyond.size:
            furthest = beyond[np.argmax(np.abs(beyond - (low + high) / 2))]
            notes.append(
                f"{label}: {beyond.size} of {numbers.size} values further out, up to {furthest:.4g}"
            )
    if notes:
        ax.set_xlabel("; ".join(notes), fontsize=7)
    every = np.concatenate(list(inside.values()))
    if high - low < MAX_UNIT_BARS and np.all(every == np.round(every)):
        width = 0.8 / len(clean)
        for i, ((label, numbers), color) in enumerate(
            zip(inside.items(), SAMPLE_COLORS, strict=False)
        ):
            levels, counts = np.unique(numbers, return_counts=True)
            ax.bar(
                levels + (i - (len(clean) - 1) / 2) * width,
                counts / max(len(clean[label]), 1),
                width,
                color=color,
                label=label,
                zorder=3,
            )
        ax.set_ylabel("share of rows")
        ax.xaxis.get_major_locator().set_params(integer=True)
        return
    edges = np.histogram_bin_edges(every, bins=bins)
    for (label, numbers), color in zip(inside.items(), SAMPLE_COLORS, strict=False):
        add_histogram_with_kde(
            ax,
            pd.Series(numbers),
            bins=edges,
            label=label,
            alpha=0.4,
            color=color,
            share=len(numbers) / max(len(clean[label]), 1),
        )
    ax.set_ylabel("density")


def column_bar_chart(labels, values, *, xlabel: str, title: str, colors=None, xmax=None):
    """Horizontal bar chart with one bar per column, first label on top.

    Horizontal bars keep long column names readable however many there are, and
    the axis is clipped to the bars: the default 5% margin turns into a wide
    empty band once a chart has hundreds of columns.
    """
    import matplotlib.pyplot as plt

    labels = [shorten_label(str(label), 48) for label in labels]
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.22 * len(labels) + 1.2)))
    positions = np.arange(len(labels))
    ax.barh(positions, values, color=colors, zorder=3)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=8 if len(labels) > 30 else 10)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    if xmax is not None:
        ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4, axis="x", zorder=0)
    fig.tight_layout()
    return fig, ax


def add_histogram_with_kde(
    ax,
    values: pd.Series,
    *,
    bins,
    label: str | None = None,
    alpha: float = 0.5,
    color: str | None = None,
    share: float = 1.0,
) -> None:
    """Draw a density histogram and KDE when a continuous sample supports it.

    KDE cannot be estimated for empty, constant, or singleton samples. The
    histogram remains useful in those cases, so it is retained and the omitted
    KDE is logged rather than replaced with a misleading artificial curve.
    ``share`` is the part of the sample that ``values`` holds: the areas sum
    to it, so leaving values out does not raise the bars of the others.
    """
    numeric_values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    numeric_values = numeric_values[np.isfinite(numeric_values)]
    histogram_label = f"{label} histogram" if label else None
    heights, edges = np.histogram(numeric_values, bins=bins, density=len(numeric_values) > 0)
    ax.hist(
        edges[:-1],
        bins=edges,
        weights=heights * share,
        alpha=alpha,
        color=color,
        label=histogram_label,
    )

    if len(numeric_values) < 2 or np.unique(numeric_values).size < 2:
        logger.info("Skipping KDE for %s: fewer than two distinct finite values", label or "series")
        return

    try:
        density = gaussian_kde(numeric_values)
    except (np.linalg.LinAlgError, ValueError) as exc:
        logger.warning("Skipping KDE for %s: %s", label or "series", exc)
        return

    x_values = np.linspace(numeric_values.min(), numeric_values.max(), 200)
    ax.plot(
        x_values,
        density(x_values) * share,
        color=color,
        linewidth=1.8,
        label=f"{label} KDE" if label else "KDE",
    )


#: Why a figure went to ``superseded/``: it was drawn again and came out different.
_REDRAWN = "the figure was drawn again and came out different"


#: Matplotlib writes the time of saving into these formats unless told not to.
_UNDATED_METADATA = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}


def save_matplotlib_figure(
    fig, path: str | Path, dpi: int = 150, formats=("png",), root: str | Path | None = None
) -> None:
    """Save ``fig`` as ``path`` with each suffix of ``formats``.

    A figure an earlier run left under the same name is not overwritten: when
    the new one differs it is moved to ``root/superseded/<UTC time>/`` first
    (``root`` is the plots folder the figure belongs to; the figure's own
    folder when not given), and when it is the same nothing changes.
    """
    import matplotlib

    path = Path(path)
    ensure_dir(path.parent)
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        # No creation time and fixed element ids in the file, so the same
        # figure gives the same bytes and is not taken for a new one.
        with (
            versioned_write(out, root, _REDRAWN) as draft,
            matplotlib.rc_context({"svg.hashsalt": "synthdata"}),
        ):
            fig.savefig(
                draft,
                dpi=dpi,
                bbox_inches="tight",
                format=fmt,
                metadata=_UNDATED_METADATA.get(fmt),
            )
        logger.info("Saved figure: %s", out)


def _write_plotly_html(fig, out: Path, root) -> None:
    # A fixed element id: Plotly's default is random, so the same figure
    # would give other bytes on every run and always look redrawn.
    with versioned_write(out, root, _REDRAWN) as draft:
        fig.write_html(str(draft), div_id="synthdata-figure")


def save_plotly_figure(
    fig, path: str | Path, formats=("html",), root: str | Path | None = None
) -> None:
    """Save a Plotly figure. Falls back to HTML if 'png'/'pdf' requested but
    kaleido (the static-image exporter) isn't installed. An earlier run's
    figure is kept as :func:`save_matplotlib_figure` keeps it."""
    path = Path(path)
    ensure_dir(path.parent)
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        try:
            if fmt == "html":
                _write_plotly_html(fig, out, root)
            else:
                with versioned_write(out, root, _REDRAWN) as draft:
                    fig.write_image(str(draft), format=fmt)
            logger.info("Saved figure: %s", out)
        except (ValueError, ImportError) as exc:
            logger.warning(
                "Could not save %s (%s); falling back to HTML. Install 'kaleido' for "
                "static image export of Plotly figures.",
                out,
                exc,
            )
            fallback = path.with_suffix(".html")
            _write_plotly_html(fig, fallback, root)
            logger.info("Saved figure: %s", fallback)
