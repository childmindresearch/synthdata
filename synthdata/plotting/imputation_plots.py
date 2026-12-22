"""Figures validating imputation quality: observed-vs-imputed distributions."""

from pathlib import Path

import numpy as np
import pandas as pd

from synthdata.config import Config
from synthdata.data import Dataset
from synthdata.plotting import (
    MAX_PANEL_CATEGORIES,
    column_bar_chart,
    draw_categories,
    draw_numbers,
    figure_legend,
    panel_grid,
    save_matplotlib_figure,
    wrapped_title,
)


def plot_observed_vs_imputed(
    full_df: pd.DataFrame,
    full_imputed_df: pd.DataFrame,
    columns_with_missing: list,
    categorical_columns: list,
    ncols: int = 4,
    category_orders: dict | None = None,
):
    """For each column with missing values: observed vs. imputed distribution."""
    import matplotlib.pyplot as plt

    n = len(columns_with_missing)
    if n == 0:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "No missing values to validate", ha="center", va="center")
        ax.axis("off")
        return fig

    wide = [
        c in categorical_columns
        and len(set(full_df[c].dropna()) | set(full_imputed_df[c].dropna())) > MAX_PANEL_CATEGORIES
        for c in columns_with_missing
    ]
    fig, axes = panel_grid(wide, ncols, (3.5, 3.2))

    for ax, col in zip(axes, columns_with_missing, strict=True):
        missing_mask = full_df[col].isna()
        observed = full_df.loc[~missing_mask, col]
        imputed = full_imputed_df.loc[missing_mask, col]
        n_imputed = int(missing_mask.sum())

        if col in categorical_columns:
            draw_categories(
                ax,
                {
                    "observed": observed.value_counts(normalize=True),
                    "imputed": imputed.value_counts(normalize=True),
                },
                category_orders.get(col) if category_orders else None,
            )
            ax.set_ylabel("share of values")
        else:
            draw_numbers(ax, {"observed": observed, "imputed": imputed}, bins=15)
        # The count under the name: with a handful of filled values their bars
        # say nothing about the imputer.
        ax.set_title(f"{wrapped_title(col)}\n{n_imputed:,} of {len(full_df):,} filled", fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color="#e6e6e6", lw=0.8)

    fig.tight_layout()
    figure_legend(fig, ("observed", "imputed"))
    return fig


def plot_validation_summary(validation_df: pd.DataFrame):
    """Bar chart of per-column imputation validation pass rates."""
    import matplotlib.pyplot as plt

    if not len(validation_df):
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, "No imputed values to validate", ha="center", va="center")
        ax.axis("off")
        return fig
    pass_rate = validation_df["n_valid"] / validation_df["n_imputed"].replace(0, np.nan)
    colors = ["#2a9d8f" if ok else "#e76f51" for ok in validation_df["all_valid"]]
    fig, _ = column_bar_chart(
        validation_df["column"].astype(str),
        pass_rate.fillna(1.0),
        xlabel="Fraction of imputed values within plausible range",
        title="Imputation validation summary",
        colors=colors,
        xmax=1.05,
    )
    return fig


def save_imputation_plots(
    cfg: Config, dataset: Dataset, validation_df: pd.DataFrame, output_dir: str | Path
) -> None:
    output_dir = Path(output_dir)
    full_imputed_model_df = dataset.full_imputed_df
    if full_imputed_model_df is None:
        raise RuntimeError("save_imputation_plots() requires imputed data")
    full_df = dataset.decode_ordinal_frame(dataset.full_df)
    full_imputed_df = dataset.full_imputed_decoded_df
    if full_imputed_df is None:
        full_imputed_df = dataset.decode_ordinal_frame(full_imputed_model_df)
    columns_with_missing = [c for c in dataset.feature_columns if full_df[c].isna().any()]
    fig1 = plot_observed_vs_imputed(
        full_df,
        full_imputed_df,
        columns_with_missing,
        dataset.categorical_columns,
        category_orders=dataset.ordinal_category_orders,
    )
    save_matplotlib_figure(
        fig1,
        output_dir / "imputation" / "observed_vs_imputed",
        cfg.plots.dpi,
        cfg.plots.formats,
        root=output_dir,
    )

    fig2 = plot_validation_summary(validation_df)
    save_matplotlib_figure(
        fig2,
        output_dir / "imputation" / "validation_summary",
        cfg.plots.dpi,
        cfg.plots.formats,
        root=output_dir,
    )

    import matplotlib.pyplot as plt

    plt.close("all")
