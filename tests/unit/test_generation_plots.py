"""Unit tests for real-vs-synthetic plots."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from synthdata.plotting import (
    draw_numbers,
    ordered_categories,
    set_category_ticks,
    wrapped_title,
)
from synthdata.plotting.generation_plots import column_differences, plot_real_vs_synthetic

pytestmark = pytest.mark.unit

LONG_NAMES = [
    f"Questionnaire section {i} - an item described by a long sentence of text" for i in range(4)
]


def test_long_column_names_do_not_squeeze_the_axes():
    # tight_layout keeps titles inside their grid cell, so an unwrapped title
    # wider than the axes used to shrink each plot to a sliver.
    rng = np.random.default_rng(0)
    real = pd.DataFrame({c: rng.integers(0, 7, 200).astype(float) for c in LONG_NAMES})
    synth = real.sample(frac=1, random_state=1).reset_index(drop=True)

    fig = plot_real_vs_synthetic(real, synth, LONG_NAMES, LONG_NAMES)

    cell = 1 / 4
    for ax in fig.axes:
        assert ax.get_position().width > 0.6 * cell
    plt.close(fig)


def test_wrapped_title_breaks_between_the_parts_of_a_name():
    name = "stats.alpha_precision.delta_precision_alpha_OC"
    lines = wrapped_title(name, 40).split("\n")
    assert lines == ["stats.alpha_precision.delta_precision_", "alpha_OC"]
    assert wrapped_title("x" * 50, 32) == "x" * 32 + "\n" + "x" * 18


def test_wrapped_title_keeps_short_names_and_caps_long_ones():
    assert wrapped_title("age") == "age"
    lines = wrapped_title("word " * 40).split("\n")
    assert len(lines) == 3 and lines[-1].endswith("...")


def test_long_category_labels_are_rotated_and_many_get_a_wide_panel():
    rng = np.random.default_rng(0)
    answers = [f"Very long free text answer number {i} about something" for i in range(5)]
    real = pd.DataFrame(
        {
            "a": rng.integers(0, 7, 200).astype(float),
            "b": rng.integers(0, 7, 200).astype(float),
            "answer": rng.choice(answers, 200),
            "site": rng.integers(0, 80, 200).astype(float),
        }
    )
    fig = plot_real_vs_synthetic(real, real, list(real.columns), list(real.columns))

    for ax in fig.axes:
        assert ax.get_position().width > 0.6 / 4
    answer_ax, site_ax = fig.axes[2], fig.axes[3]
    assert all(label.get_rotation() == 45 for label in answer_ax.get_xticklabels())
    # Changed in 0.54.0: a column with many levels was thinned to 20 labels,
    # and a bar without a name was read as its neighbor. It has a panel as
    # wide as the figure now, with every level named.
    assert len(site_ax.get_xticks()) == real["site"].nunique()
    assert site_ax.get_position().width > 2 * answer_ax.get_position().width
    plt.close(fig)


def test_more_levels_than_a_wide_panel_holds_are_thinned_with_a_note():
    figure, ax = plt.subplots()
    set_category_ticks(ax, range(300), range(300), max_labels=110)
    assert len(ax.get_xticks()) == 100
    assert "300 levels, every 3." in ax.get_xlabel()
    plt.close(figure)


def test_numbers_in_level_names_sort_by_value():
    assert ordered_categories({"code_11", "code_2", "code_1"}) == ["code_1", "code_2", "code_11"]


def test_whole_numbers_get_one_bar_per_value_and_others_share_their_bins():
    figure, (counts, measures) = plt.subplots(1, 2)
    draw_numbers(counts, {"real": pd.Series([1, 1, 2, 4]), "synthetic": pd.Series([2, 2, 2, 3])})
    real_bars, synthetic_bars = counts.containers
    assert [bar.get_height() for bar in real_bars] == [0.5, 0.25, 0.25]
    assert [bar.get_height() for bar in synthetic_bars] == [0.75, 0.25]
    assert not counts.lines  # no smooth curve between values that cannot occur

    rng = np.random.default_rng(0)
    real = pd.Series(rng.normal(size=300))
    synthetic = pd.Series(rng.normal(size=300))
    draw_numbers(measures, {"real": real, "synthetic": synthetic})
    edges = [[bar.get_x() for bar in bars] for bars in measures.containers]
    assert len(edges) == 2 and edges[0] == pytest.approx(edges[1])
    plt.close(figure)


def test_a_far_off_synthetic_value_is_noted_and_does_not_flatten_the_panel():
    rng = np.random.default_rng(0)
    real = pd.Series(rng.normal(size=300))
    synthetic = pd.Series([*rng.normal(size=299), 400.0])
    figure, ax = plt.subplots()
    draw_numbers(ax, {"real": real, "synthetic": synthetic})
    assert ax.get_xlim()[1] < 15
    assert ax.get_xlabel() == "synthetic: 1 of 300 values further out, up to 400"
    # The bars still say which share of all rows they hold.
    areas = [sum(b.get_height() * b.get_width() for b in bars) for bars in ax.containers]
    assert areas == pytest.approx([1.0, 299 / 300])
    plt.close(figure)


def test_hpo_pages_name_their_objective_and_survive_failed_importances(make_config, tmp_path):
    import optuna

    from synthdata.generation.hpo import STUDY_OBJECTIVE_ATTR
    from synthdata.plotting.generation_plots import save_hpo_plots

    cfg = make_config()
    cfg.generation.hpo.enabled = True
    cfg.generation.hpo.storage = f"sqlite:///{tmp_path / 'hpo.db'}"
    cfg.generation.synthcity.enabled = True
    cfg.generation.synthcity.names = ["flat"]
    study = optuna.create_study(
        study_name="hpo_flat", storage=cfg.generation.hpo.storage, direction="maximize"
    )
    study.set_user_attr(STUDY_OBJECTIVE_ATTR, "my_objective")
    # Every trial scores the same, for which importances cannot be computed.
    study.optimize(lambda t: 0.5 + 0 * sum(t.suggest_float(f"p{i}", 0, 1) for i in range(6)), 5)

    save_hpo_plots(cfg, tmp_path / "plots")

    pages = {p.stem: p.read_text() for p in (tmp_path / "plots" / "hpo").glob("*.html")}
    assert {"hpo_flat_history", "hpo_flat_slice"} <= set(pages)
    assert "my_objective (higher is better)" in pages["hpo_flat_history"]
    assert "my_objective" in pages["hpo_flat_slice"]


def test_a_finished_search_is_still_drawn_when_its_budget_is_now_zero(make_config, tmp_path):
    import optuna

    from synthdata.plotting.generation_plots import save_hpo_plots

    cfg = make_config()
    cfg.generation.hpo.enabled = True
    cfg.generation.hpo.storage = f"sqlite:///{tmp_path / 'hpo.db'}"
    cfg.generation.hpo.n_trials_per_model = {"ctgan": 0}
    cfg.generation.synthcity.enabled = True
    cfg.generation.synthcity.names = ["ctgan"]
    study = optuna.create_study(study_name="hpo_ctgan", storage=cfg.generation.hpo.storage)
    study.optimize(lambda t: t.suggest_float("x", 0, 1), 3)

    save_hpo_plots(cfg, tmp_path / "plots")

    assert (tmp_path / "plots" / "hpo" / "hpo_ctgan_history.html").exists()


def test_column_bar_charts_have_no_empty_band_with_many_columns():
    from synthdata.plotting.data_plots import plot_missingness
    from synthdata.plotting.imputation_plots import plot_validation_summary

    names = [f"simulated_feature_{i:03d}_with_a_long_descriptive_name" for i in range(120)]
    df = pd.DataFrame({name: [1.0, None, 2.0] for name in names})
    validation = pd.DataFrame({"column": names, "n_imputed": 3, "n_valid": 3, "all_valid": True})
    # Every column is equally missing: ties keep the schema order.
    for fig in (plot_missingness(df, names), plot_validation_summary(validation)):
        ax = fig.axes[0]
        low, high = sorted(ax.get_ylim())
        assert (low, high) == (-0.5, len(names) - 0.5)
        assert ax.get_yticklabels()[0].get_text().startswith("simulated_feature_000")
        plt.close(fig)


def test_column_differences_are_zero_for_a_copy_and_one_for_disjoint_data():
    rng = np.random.default_rng(0)
    real = pd.DataFrame({"cat": rng.integers(0, 3, 300), "num": rng.normal(size=300)})
    same = column_differences(real, real, ["cat", "num"], ["cat"])
    assert same.tolist() == [0.0, 0.0]
    shifted = pd.DataFrame({"cat": real["cat"] + 10, "num": real["num"] + 100})
    apart = column_differences(real, shifted, ["cat", "num", "gone"], ["cat"])
    assert apart.tolist() == [1.0, 1.0]  # "gone" is in neither frame: skipped
    missing = column_differences(real, real[["num"]], ["cat"], ["cat"])
    assert missing["cat"] == 1.0


def test_model_comparison_writes_both_figures_and_one_table_column_per_model(
    make_config, make_dataset
):
    from pathlib import Path

    from synthdata.plotting.generation_plots import TOP_COLUMNS, save_model_comparison

    cfg = make_config()
    dataset = make_dataset()
    real = dataset.train_df
    for name, df in (("copy", real), ("shuffled", real.sample(frac=1, random_state=0))):
        save_model_comparison(cfg, dataset, name, df, cfg.plots.output_dir)
    generation = Path(cfg.plots.output_dir) / "generation"
    for name in ("copy", "shuffled"):
        assert (generation / f"{name}.png").exists()
        assert (generation / f"{name}_top_columns.png").exists()
    table = pd.read_csv(generation / "column_differences.csv", index_col=0)
    assert list(table.columns) == ["copy", "shuffled"]
    assert len(table) == len(dataset.feature_columns) + 1 > 0
    assert (table["copy"] == 0).all()
    assert TOP_COLUMNS == 12


def test_numeric_labels_sort_by_value_even_when_stored_as_text():
    from synthdata.plotting import ordered_categories

    labels = {"1.0", "10.0", "2.0", "11.0", "Unknown"}
    assert ordered_categories(labels) == ["1.0", "2.0", "10.0", "11.0", "Unknown"]
    assert ordered_categories({1.0, 10.0, "2"}) == [1.0, "2", 10.0]
    # A configured order still wins.
    assert ordered_categories({"1", "10", "2"}, ["10", "2", "1"]) == ["10", "2", "1"]


def test_comparison_uses_observed_real_and_released_synthetic(make_config, make_dataset):
    from pathlib import Path

    from synthdata.plotting.generation_plots import released_views, save_model_comparison

    rng = np.random.default_rng(0)
    n = 200
    raw = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n), "target": rng.integers(0, 2, n)}
    )
    raw.loc[::2, "b"] = np.nan
    raw["b__missing"] = raw["b"].isna().astype(int)
    cfg = make_config()
    dataset = make_dataset(df=raw, feature_columns=["a", "b", "b__missing"])
    dataset.missing_indicator_columns = {"b__missing": "b"}
    # Imputation and generation filled b with a spike at 100.
    dataset.train_imputed_df = dataset.train_df.fillna({"b": 100.0})
    synthetic = dataset.train_imputed_df.reset_index(drop=True)

    real, released, columns = released_views(cfg, dataset, synthetic)
    assert columns == ["a", "b", "target"]
    assert (released["b"] == 100).sum() == 0  # the imputed spike is blanked again
    assert released["b"].isna().mean() == pytest.approx(real["b"].isna().mean())

    save_model_comparison(cfg, dataset, "model", synthetic, cfg.plots.output_dir)
    generation = Path(cfg.plots.output_dir) / "generation"
    assert (generation / "model_filled.png").exists()
    table = pd.read_csv(generation / "column_differences.csv", index_col=0)
    assert table.index.tolist() == ["a", "b", "target"]
    assert (table["model"] == 0).all()


def test_slice_plot_shows_screened_out_trials_in_every_panel():
    import optuna
    from optuna.visualization import plot_slice

    from synthdata.generation.hpo import OPTUNA_CONSTRAINTS_KEY
    from synthdata.plotting.generation_plots import (
        SCREENED_OUT,
        _complete_slices,
        _explain_screened,
        _wrap_slices,
    )

    space = {
        "rate": optuna.distributions.FloatDistribution(0, 1),
        "size": optuna.distributions.CategoricalDistribution([64, 128]),
        "act": optuna.distributions.CategoricalDistribution(["relu", None]),
    }
    study = optuna.create_study()
    for i in range(10):
        study.add_trial(
            optuna.trial.create_trial(
                params={"rate": i / 10, "size": 64 if i % 2 else 128, "act": "relu"},
                distributions=space,
                value=float(i),
                system_attrs={OPTUNA_CONSTRAINTS_KEY: [1.0 if i < 4 else -1.0]},
            )
        )
    figure = _wrap_slices(_explain_screened(_complete_slices(plot_slice(study), study)))
    grey = [t for t in figure.data if t.name == SCREENED_OUT]
    # One grey trace per panel with all four trials: Optuna's own plot leaves
    # them out of the panels of categorical settings.
    assert sorted(t.xaxis for t in grey) == ["x", "x2", "x3"]
    assert all(sorted(t.y) == [0, 1, 2, 3] for t in grey)
    by_axis = {t.xaxis: set(t.x) for t in grey}
    assert {"64", "128"} in by_axis.values() and {"'relu'"} in by_axis.values()
    assert [t.showlegend for t in figure.data].count(True) == 1
