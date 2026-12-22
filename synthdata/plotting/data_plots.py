"""Figures describing the raw/loaded dataset: column distributions and missingness."""

from pathlib import Path

import pandas as pd

from synthdata.data import Dataset
from synthdata.plotting import (
    MAX_PANEL_CATEGORIES,
    column_bar_chart,
    draw_categories,
    draw_numbers,
    panel_grid,
    save_matplotlib_figure,
    wrapped_title,
)


def plot_column_distributions(
    df: pd.DataFrame,
    columns: list,
    categorical_columns: list,
    ncols: int = 5,
    category_orders: dict | None = None,
):
    """Grid of categorical bars and continuous density histograms with KDEs."""
    wide = [c in categorical_columns and df[c].nunique() > MAX_PANEL_CATEGORIES for c in columns]
    fig, axes = panel_grid(wide, ncols, (3.2, 3))

    for ax, col in zip(axes, columns, strict=True):
        series = df[col].dropna()
        if col in categorical_columns:
            order = category_orders.get(col) if category_orders else None
            draw_categories(ax, {"data": series.value_counts()}, order)
            ax.set_ylabel("rows")
        else:
            draw_numbers(ax, {"data": series})
        ax.set_title(wrapped_title(col), fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color="#e6e6e6", lw=0.8)

    fig.tight_layout()
    return fig


def plot_missingness(df: pd.DataFrame, feature_columns: list):
    """Bar chart of missing-value fractions per feature column."""
    import matplotlib.pyplot as plt

    missing = df[feature_columns].isna().mean()
    missing = missing[missing > 0].sort_values(ascending=False, kind="stable")

    if not len(missing):
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    fig, _ = column_bar_chart(
        missing.index.astype(str),
        missing.values,
        xlabel="Fraction missing",
        title="Missing values per column",
    )
    return fig


def save_data_plots(
    dataset: Dataset, output_dir: str | Path, dpi: int = 150, formats=("png",)
) -> None:
    output_dir = Path(output_dir)
    full_df = dataset.decode_ordinal_frame(dataset.full_df)
    fig1 = plot_column_distributions(
        full_df,
        [*dataset.feature_columns, dataset.target_column],
        dataset.all_categorical_columns,
        category_orders=dataset.ordinal_category_orders,
    )
    save_matplotlib_figure(
        fig1, output_dir / "data" / "column_distributions", dpi, formats, root=output_dir
    )

    fig2 = plot_missingness(dataset.full_df, dataset.feature_columns)
    save_matplotlib_figure(fig2, output_dir / "data" / "missingness", dpi, formats, root=output_dir)

    import matplotlib.pyplot as plt

    plt.close("all")
