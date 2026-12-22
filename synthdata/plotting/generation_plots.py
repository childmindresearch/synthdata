"""Figures produced during synthetic data generation: real-vs-synthetic per-column
comparisons and Optuna HPO diagnostic plots (optimization history, parameter
importances, slice plots).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from synthdata.config import Config
from synthdata.data import Dataset, remask_synthetic
from synthdata.generation.hpo import (
    OPTUNA_CONSTRAINTS_KEY,
    STUDY_OBJECTIVE_ATTR,
    default_storage_url,
)
from synthdata.plotting import (
    MAX_PANEL_CATEGORIES,
    draw_categories,
    draw_numbers,
    figure_legend,
    panel_grid,
    save_matplotlib_figure,
    save_plotly_figure,
    wrapped_title,
)
from synthdata.utils import get_logger, versioned_write

logger = get_logger(__name__)


def _category_value_counts(series: pd.Series) -> pd.Series:
    """Frequency table for one categorical column's observed values.

    Most nominal/ordinal columns are integer-coded (round+cast to int to collapse
    float noise like 1.0000001 before counting), but some nominal columns are
    genuinely text-valued (e.g. ``Pegboard__peg_dom_hand``: 'Left'/'Right'/
    'Ambidexterous' -- unlike most categorical columns, no upstream step maps
    it to numeric codes). Rounding/casting those raises
    ``TypeError: Expected numeric dtype, got object instead.`` from
    ``Series.round()``, so only do it for numeric-dtype columns.
    """
    values = series.dropna()
    if pd.api.types.is_numeric_dtype(values):
        values = values.round().astype(int)
    return values.value_counts(normalize=True)


def _percent(share: float) -> str:
    """A share in whole percent; a small share that is not 0 says so."""
    return "<1%" if 0 < share < 0.005 else f"{share:.0%}"


def plot_real_vs_synthetic(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    feature_columns: list,
    categorical_columns: list,
    ncols: int = 4,
    category_orders: dict | None = None,
    missing_shares: dict | None = None,
    differences: pd.Series | None = None,
):
    """Per-column comparison with categorical bars and continuous KDEs.

    Blank cells are left out of both sides. ``missing_shares`` maps a column
    to its (real, synthetic) share of blank cells, shown in the title when
    either is above 0. ``differences`` (:func:`column_differences`) adds each
    column's distance to its title.
    """
    shares: dict = {}
    for col in feature_columns:
        if col in categorical_columns and col in real_df.columns and col in synth_df.columns:
            shares[col] = {
                "real": _category_value_counts(real_df[col]),
                "synthetic": _category_value_counts(synth_df[col]),
            }
    wide = [
        col in shares
        and len(shares[col]["real"].index.union(shares[col]["synthetic"].index, sort=False))
        > MAX_PANEL_CATEGORIES
        for col in feature_columns
    ]
    fig, axes = panel_grid(wide, ncols, (4, 3.5))

    for ax, col in zip(axes, feature_columns, strict=True):
        if col not in real_df.columns or col not in synth_df.columns:
            ax.axis("off")
            continue
        if col in shares:
            draw_categories(ax, shares[col], category_orders.get(col) if category_orders else None)
            ax.set_ylabel("share of rows")
        else:
            draw_numbers(ax, {"real": real_df[col], "synthetic": synth_df[col]})
        title = wrapped_title(col)
        if differences is not None and col in differences.index:
            title += f"\ndifference {differences[col]:.2f}"
        real_missing, synth_missing = (missing_shares or {}).get(col, (0.0, 0.0))
        if real_missing or synth_missing:
            title += (
                f"\nmissing: real {_percent(real_missing)}, synthetic {_percent(synth_missing)}"
            )
        ax.set_title(title, fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color="#e6e6e6", lw=0.8)

    fig.tight_layout()
    figure_legend(fig, ("real", "synthetic"))
    return fig


#: Columns in each model's summary figure (the ones that differ most).
TOP_COLUMNS = 12


def column_differences(
    real_df: pd.DataFrame, synth_df: pd.DataFrame, columns: list, categorical_columns: list
) -> pd.Series:
    """How far each column's synthetic distribution is from the real one, in [0, 1].

    Categorical (or text) columns: total variation distance between the
    category shares.
    Numeric columns outside ``categorical_columns``: the two-sample Kolmogorov-Smirnov statistic
    (``scipy.stats.ks_2samp``). 0 is identical, 1 disjoint; a column missing
    from the synthetic data scores 1.
    """
    from scipy.stats import ks_2samp

    out = {}
    for col in columns:
        if col not in real_df.columns:
            continue
        real, synth = real_df[col].dropna(), synth_df[col].dropna() if col in synth_df else None
        if synth is None or synth.empty or real.empty:
            out[col] = 1.0
        elif col in categorical_columns or not pd.api.types.is_numeric_dtype(real):
            a, b = _category_value_counts(real), _category_value_counts(synth)
            keys = a.index.union(b.index)
            out[col] = float(
                (a.reindex(keys, fill_value=0) - b.reindex(keys, fill_value=0)).abs().sum() / 2
            )
        else:
            out[col] = float(
                ks_2samp(
                    pd.to_numeric(real, errors="coerce").dropna(),
                    pd.to_numeric(synth, errors="coerce").dropna(),
                ).statistic
            )
    return pd.Series(out, name="difference", dtype=float)


def released_views(
    cfg: Config, dataset: Dataset, synth_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """The real train split as recorded and the synthetic data as released.

    Real cells that were missing stay blank, and synthetic cells are blanked
    where the synthetic missing indicator is 1 (the ``released/`` copy), so
    imputed values appear on neither side. Returns both frames with ordinal
    labels restored, and the columns to compare (features without their
    indicators, plus the target).
    """
    indicators, blocks = dataset.missing_indicator_columns, dataset.missing_block_columns
    if (indicators or blocks) and cfg.imputation.missing_indicators.remask_synthetic:
        synth_df = remask_synthetic(synth_df, indicators, blocks)
    flags = set(indicators) | set(blocks)
    columns = [c for c in dataset.feature_columns if c not in flags]
    columns.append(dataset.target_column)
    real_df = dataset.decode_ordinal_frame(dataset.train_df)
    return real_df, dataset.decode_ordinal_frame(synth_df), columns


def flags_exist(dataset: Dataset) -> bool:
    """Whether the dataset has any missing flags (column or block)."""
    return bool(dataset.missing_indicator_columns or dataset.missing_block_columns)


def save_model_comparison(
    cfg: Config, dataset: Dataset, name: str, synth_df: pd.DataFrame, output_dir: str | Path
) -> None:
    """One model's real-vs-synthetic figures and its column differences.

    Writes ``<name>.png`` (every column), ``<name>_top_columns.png`` (the
    TOP_COLUMNS columns that differ most) and the model's column of
    ``column_differences.csv``, all under ``output_dir/generation``. These
    compare the observed real train values with the released synthetic values
    (see :func:`released_views`), and titles show each side's share of blank
    cells. When there are missing indicators, ``<name>_filled.png`` also
    compares the imputed train split with the filled synthetic data, which is
    what the evaluation metrics score.
    """
    import matplotlib.pyplot as plt

    root = Path(output_dir)
    output_dir = root / "generation"
    real_df, released_df, columns = released_views(cfg, dataset, synth_df)
    categorical = dataset.all_categorical_columns
    differences = column_differences(real_df, released_df, columns, categorical)
    _record_differences(output_dir / "column_differences.csv", name, differences, root)
    missing = {
        c: (float(real_df[c].isna().mean()), float(released_df[c].isna().mean()))
        for c in columns
        if c in released_df.columns
    }
    top = differences.sort_values(ascending=False, kind="stable").index[:TOP_COLUMNS].tolist()
    figures = [
        ("", real_df, released_df, columns, missing),
        ("_top_columns", real_df, released_df, top, missing),
    ]
    if flags_exist(dataset) and dataset.train_imputed_df is not None:
        figures.append(
            (
                "_filled",
                dataset.decode_ordinal_frame(dataset.train_imputed_df),
                dataset.decode_ordinal_frame(synth_df),
                dataset.feature_columns + [dataset.target_column],
                None,
            )
        )
    for suffix, real, synth, cols, shares in figures:
        fig = plot_real_vs_synthetic(
            real,
            synth,
            cols,
            categorical,
            category_orders=dataset.ordinal_category_orders,
            missing_shares=shares,
            differences=None if suffix == "_filled" else differences,
        )
        try:
            save_matplotlib_figure(
                fig, output_dir / f"{name}{suffix}", cfg.plots.dpi, cfg.plots.formats, root=root
            )
        finally:
            plt.close(fig)


def _record_differences(
    path: Path, name: str, differences: pd.Series, root: Path | None = None
) -> None:
    """Put one model's column differences into the columns x models table.

    The table an earlier run left is kept (``superseded/``) the first time
    this run changes it.
    """
    from filelock import FileLock

    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{path}.lock"):
        # Read back exactly as written, so the other models' columns do not
        # change in their last digit and the file only differs when a value does.
        # pandas documents "round_trip"; its type hints list only the other two.
        table = (
            pd.read_csv(path, index_col=0, float_precision="round_trip")  # ty: ignore[no-matching-overload]
            if path.exists()
            else pd.DataFrame()
        )
        table = table.reindex(table.index.union(differences.index, sort=False))
        table[name] = differences
        table.index.name = "column"
        with versioned_write(path, root, "column differences were recorded again") as draft:
            table.to_csv(draft)


def save_generation_plots(
    cfg: Config,
    dataset: Dataset,
    synthetic_datasets: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> None:
    """Save each model's real-vs-synthetic figures (see :func:`save_model_comparison`)."""
    import matplotlib.pyplot as plt

    for name, synth_df in synthetic_datasets.items():
        try:
            save_model_comparison(cfg, dataset, name, synth_df, output_dir)
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            logger.warning("real-vs-synthetic plot failed for %s: %s", name, exc)
        finally:
            plt.close("all")


# ---------------------------------------------------------------------------
# Optuna HPO plots
# ---------------------------------------------------------------------------


def _load_study(study_name: str, storage: str):
    import optuna

    try:
        return optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        return None


#: Name of the grey trials on the search pages (Optuna: "Infeasible Trial").
SCREENED_OUT = "Failed a sanity screen (cannot be chosen)"


def _complete_slices(fig, study):
    """Add the screened-out trials that Optuna's slice plot leaves out.

    Optuna 4 draws trials that broke a constraint in grey, but not in the
    panels of categorical settings: it does not collect their trial numbers
    there, and the loop over values and numbers then ends at once. Without
    them such a panel looks as if fewer trials had run. A panel that has its
    grey trials already is left as it is.
    """
    from optuna.distributions import CategoricalDistribution
    from optuna.trial import TrialState

    screened = [
        t
        for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if any(v > 0 for v in t.system_attrs.get(OPTUNA_CONSTRAINTS_KEY) or ())
    ]
    # plot_slice draws the finite scores only.
    screened = [t for t in screened if t.value is not None and np.isfinite(t.value)]
    drawn = {trace.xaxis for trace in fig.data if trace.name == "Infeasible Trial"}
    for name in [a for a in fig.layout if a.startswith("xaxis")]:
        axis, param = "x" + name[5:], fig.layout[name].title.text
        rows = [t for t in screened if param in t.params]
        categorical = any(isinstance(t.distributions[param], CategoricalDistribution) for t in rows)
        if not categorical or axis in drawn or (axis == "x" and None in drawn):
            continue
        fig.add_scatter(
            x=[repr(t.params[param]) for t in rows],
            y=[t.value for t in rows],
            mode="markers",
            name="Infeasible Trial",
            marker={"color": "#cccccc"},
            showlegend=False,
            xaxis=axis,
            yaxis="y" + name[5:],
        )
    return fig


def _explain_screened(fig):
    """One legend entry, below the panels, that says what the grey trials are."""
    first = True
    for trace in fig.data:
        if trace.name == "Infeasible Trial":
            trace.update(
                name=SCREENED_OUT,
                legendgroup="screened",
                showlegend=first,
                marker={"color": "#a6a6a6"},
            )
            first = False
    if not first:
        fig.update_layout(
            showlegend=True,
            legend={"orientation": "h", "x": 0, "xanchor": "left", "y": 1.0, "yanchor": "bottom"},
        )
    return fig


def _wrap_slices(fig, per_row: int = 4):
    """Lay Optuna's slice plot out in rows of ``per_row`` panels.

    Optuna puts every hyperparameter side by side, which for a model with a
    dozen of them is a page four screens wide. Only the axes' places change.
    """
    x_axes = sorted((a for a in fig.layout if a.startswith("xaxis")), key=lambda a: int(a[5:] or 1))
    if len(x_axes) <= per_row:
        return fig
    n_rows = -(-len(x_axes) // per_row)
    cell_width, cell_height = 1 / per_row, 1 / n_rows
    for i, name in enumerate(x_axes):
        row, col = divmod(i, per_row)
        top = 1 - row * cell_height
        number = name[5:]
        left = col * cell_width
        fig.layout[name].domain = [left + 0.035, left + cell_width - 0.015]
        y_axis = fig.layout[f"yaxis{number}"]
        y_axis.domain = [top - cell_height * 0.72, top]
        # Each row starts with labelled ticks; Optuna labels the first panel only.
        y_axis.showticklabels = col == 0
        if col == 0:
            y_axis.title.text = fig.layout.yaxis.title.text
    fig.update_layout(width=1250, height=280 * n_rows + 120)
    return fig


def save_hpo_plots(cfg: Config, output_dir: str | Path) -> None:
    """Save Optuna optimization-history/param-importance/slice plots per HPO'd model."""
    from optuna.importance import FanovaImportanceEvaluator
    from optuna.visualization import (
        plot_optimization_history,
        plot_param_importances,
        plot_slice,
    )

    gen_cfg = cfg.generation
    if not gen_cfg.hpo.enabled:
        logger.info("HPO disabled; skipping HPO plots")
        return

    storage = gen_cfg.hpo.storage or default_storage_url(gen_cfg.output_dir)
    root = Path(output_dir)
    output_dir = root / "hpo"

    study_names = []
    if gen_cfg.synthcity.enabled:
        study_names += [f"hpo_{name}" for name in gen_cfg.synthcity.names]
    if gen_cfg.tabpfgen.enabled:
        if "standard" in gen_cfg.tabpfgen.variants:
            study_names.append("hpo_tabpfgen_standard")
        if "custom" in gen_cfg.tabpfgen.variants:
            study_names.append("hpo_tabpfgen_custom")

    for study_name in study_names:
        study = _load_study(study_name, storage)
        if study is None or not study.trials:
            continue
        objective = study.user_attrs.get(STUDY_OBJECTIVE_ATTR) or gen_cfg.hpo.objective
        better = "lower" if study.direction.name == "MINIMIZE" else "higher"
        axis = f"{objective} ({better} is better)"
        model = study_name.removeprefix("hpo_")
        n_trials = len([t for t in study.trials if t.state.name == "COMPLETE"])
        draws = {
            "history": lambda study=study, axis=axis: plot_optimization_history(
                study, target_name=axis
            ),
            # Seeded: the default evaluator's random forest is not, so the
            # same study would give another figure on every redraw.
            "param_importances": lambda study=study, objective=objective: plot_param_importances(
                study,
                evaluator=FanovaImportanceEvaluator(seed=cfg.seed),
                target_name=objective,
            ),
            # The page title names the objective; its name is longer than a
            # panel is high.
            "slice": lambda study=study, better=better: _wrap_slices(
                _complete_slices(
                    plot_slice(study, target_name=f"Objective<br>({better} is better)"), study
                )
            ),
        }
        titles = {
            "history": "search history",
            "param_importances": "which hyperparameters moved the objective",
            "slice": "objective by hyperparameter value",
        }
        # The objective is chosen per model, so scores of two models' pages
        # are on different scales; each page names its own.
        for kind, draw in draws.items():
            # One at a time: a search whose trials all scored the same has no
            # parameter importances, but still a history and slices.
            try:
                figure = _explain_screened(draw())
                figure.update_layout(
                    title=f"{model}: {titles[kind]}<br><sup>Objective: {objective}, "
                    f"{n_trials} completed trials</sup>",
                    margin={"t": 110},
                )
                save_plotly_figure(
                    figure, output_dir / f"{study_name}_{kind}", ("html",), root=root
                )
            except (ValueError, RuntimeError, OSError) as exc:
                logger.warning("HPO %s plot failed for %s: %s", kind, study_name, exc)
