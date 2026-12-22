"""Unit tests for synthdata.plotting.evaluation_plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from synthdata.plotting.evaluation_plots import (
    _base_model,
    _is_hpo,
    metric_priority,
    plot_metric_overview,
    plot_rank_tradeoff,
    plot_rank_tradeoff_3d,
    plot_top_features,
    save_metric_overview_plots,
    save_top_features_plot,
    score_summary,
    top_feature_table,
    tradeoff_triples,
    zoom_box,
)
from synthdata.utils import model_sort_key

pytestmark = pytest.mark.unit

UTILITY = ("__all__", "utility", "rank")
PRIVACY = ("__all__", "privacy", "rank")


def test_replicates_share_their_generator_and_hpo_flag():
    assert _base_model("ctgan_hpo__rep2") == "ctgan"
    assert _base_model("ctgan__rep1") == "ctgan"
    assert _is_hpo("ctgan_hpo__rep2")
    assert not _is_hpo("ctgan__rep1")


def test_more_generators_than_palette_colors_still_plot():
    models = [f"model{i}" for i in range(25)] + [f"model{i}_hpo__rep1" for i in range(25)]
    combined = pd.DataFrame(
        {UTILITY: range(len(models)), PRIVACY: range(len(models))}, index=models
    )

    figure = plot_rank_tradeoff(combined, UTILITY, PRIVACY, "Utility", "Privacy", "t")

    assert len(figure.axes[0].collections) == len(models)
    plt.close(figure)


def test_metric_overview_folds_seeds_and_marks_directions():
    from synthdata.plotting.evaluation_plots import metric_overview_table, plot_metric_overview

    index = ["ctgan", "ctgan__rep1", "baseline_train_copy", "baseline_marginals"]
    combined = pd.DataFrame(
        {
            ("custom", "utility", "tstr_macro_f1"): [0.4, 0.6, 0.9, 0.3],
            ("custom", "privacy", "distance_mia_auc"): [0.55, 0.6, 0.95, 0.5],
            ("__all__", "utility", "rank"): [0.5, 0.6, 1.0, 0.0],
        },
        index=index,
    )
    table = metric_overview_table(combined, ("custom", "utility", "tstr_macro_f1"))
    assert list(table.index) == ["ctgan", "baseline_train_copy", "baseline_marginals"]
    assert table.loc["ctgan", "mean"] == pytest.approx(0.5)
    assert table.loc["ctgan", "ci_low"] < 0.5 < table.loc["ctgan", "ci_high"]
    directions = pd.DataFrame(
        {"direction": ["higher", "lower"], "ideal": [float("nan"), 0.5]},
        index=pd.MultiIndex.from_tuples(
            [("custom", "utility", "tstr_macro_f1"), ("custom", "privacy", "distance_mia_auc")]
        ),
    )
    fig = plot_metric_overview(combined, directions, "privacy")
    try:
        (ax,) = [a for a in fig.axes if a.get_visible()]
        assert "lower is better" in ax.get_title()
        assert any(line.get_xdata()[0] == 0.5 for line in ax.get_lines())  # the ideal line
    finally:
        plt.close(fig)
    assert plot_metric_overview(combined, directions, "fairness") is None


def test_models_keep_one_order_and_metrics_go_by_importance():
    models = [
        "baseline_marginals__rep1",
        "tvae__rep1",
        "ctgan_hpo__rep2",
        "ctgan__rep1",
        "ctgan_hpo__rep1",
    ]
    assert sorted(models, key=model_sort_key) == [
        "ctgan__rep1",
        "ctgan_hpo__rep1",
        "ctgan_hpo__rep2",
        "tvae__rep1",
        "baseline_marginals__rep1",
    ]
    fidelity = ["sanity.data_mismatch.score", "detection.detection_xgb.mean", "corr_mat_diff"]
    assert sorted(fidelity, key=lambda m: metric_priority("fidelity", m)) == [
        "corr_mat_diff",
        "detection.detection_xgb.mean",
        "sanity.data_mismatch.score",
    ]
    utility = ["performance.xgb.gt", "tsts_macro_f1", "tstr_macro_auprc"]
    assert sorted(utility, key=lambda m: metric_priority("utility", m)) == [
        "tstr_macro_auprc",
        "performance.xgb.gt",
        "tsts_macro_f1",
    ]
    fairness = ["eqo_target_SEX", "equalized_odds", "equalized_odds_gap_error"]
    assert sorted(fairness, key=lambda m: metric_priority("fairness", m))[0] == (
        "equalized_odds_gap_error"
    )


def _scores(models: dict[str, tuple]) -> pd.DataFrame:
    dims = ("overall", "fidelity", "utility", "privacy", "fairness")
    keys = [("__all__", d, "rank") for d in dims]
    return pd.DataFrame.from_dict(models, orient="index").set_axis(
        pd.MultiIndex.from_tuples(keys), axis=1
    )


@pytest.fixture
def scores():
    return _scores(
        {
            "ctgan": (0.5, 0.4, 0.5, 0.6, 0.5),
            "ctgan__rep2": (0.6, 0.5, 0.6, 0.7, 0.6),
            "ctgan_hpo": (0.7, 0.6, 0.7, 0.8, 0.7),
            "ddpm": (0.3, 0.9, 0.2, 0.1, np.nan),
            "baseline_train_copy": (0.7, 1.0, 1.0, 0.0, 1.0),
        }
    )


def test_every_combination_of_three_dimensions_has_a_3d_view(scores):
    assert tradeoff_triples(scores) == [
        ("fidelity", "utility", "privacy"),
        ("fidelity", "utility", "fairness"),
        ("fidelity", "privacy", "fairness"),
        ("utility", "privacy", "fairness"),
    ]
    figure = plot_rank_tradeoff_3d(scores)
    views = figure.layout.updatemenus[0].buttons
    assert [view.label for view in views] == [
        "Fidelity · Utility · Privacy",
        "Fidelity · Utility · Fairness",
        "Fidelity · Privacy · Fairness",
        "Utility · Privacy · Fairness",
    ]
    # Each view moves every trace to its own dimensions and renames the axes.
    tuned = next(i for i, trace in enumerate(figure.data) if trace.name == "Model tuned by HPO")
    data, layout = views[3].args
    assert [data[axis][tuned] for axis in "xyz"] == [[0.7], [0.8], [0.7]]
    assert layout["scene.xaxis.title.text"].startswith("Utility")
    # A model without one of the three scores is named, not dropped in silence.
    assert "ddpm" in layout["title.text"]
    assert "ddpm" not in views[0].args[1]["title.text"]


def test_3d_view_names_one_choice_of_models_at_a_time(scores):
    figure = plot_rank_tradeoff_3d(scores)
    texts = [i for i, trace in enumerate(figure.data) if trace.mode == "text"]
    assert [figure.data[i].visible for i in texts] == [True, False, False]
    top, front, every = (set(figure.data[i].text) for i in texts)
    assert "baseline_train_copy" in top & front & every
    assert "ctgan" not in front and len(every) == 4
    buttons = figure.layout.updatemenus[1].buttons
    assert buttons[2].args[0]["visible"] == [False, False, True]
    assert buttons[-1].label == "No names" and not any(buttons[-1].args[0]["visible"])


def test_3d_view_without_fairness_scores_has_one_combination(scores):
    scores[("__all__", "fairness", "rank")] = np.nan
    assert tradeoff_triples(scores) == [("fidelity", "utility", "privacy")]
    assert len(plot_rank_tradeoff_3d(scores).layout.updatemenus[0].buttons) == 1


def test_score_summary_folds_seeds_and_leaves_baselines_off_the_front(scores):
    front = [("__all__", d, "rank") for d in ("fidelity", "utility", "privacy")]
    table = score_summary(scores, front)
    assert list(table.index) == ["ctgan", "ctgan_hpo", "ddpm", "baseline_train_copy"]
    assert table.loc["ctgan", "utility"] == pytest.approx(0.55)
    assert table.loc["ctgan", "utility_low"] < 0.5 < 0.6 < table.loc["ctgan", "utility_high"]
    assert table["kind"].tolist() == ["untuned", "tuned", "untuned", "baseline"]
    # ctgan_hpo beats ctgan on all three; ddpm has the best fidelity.
    assert table["on_front"].tolist() == [False, True, True, False]


def test_tradeoff_axes_hold_every_interval(scores):
    utility, privacy = ("__all__", "utility", "rank"), ("__all__", "privacy", "rank")
    table = score_summary(scores)
    # Two seeds: the t-interval runs past the 0 to 1 range of the anchors.
    assert table.loc["ctgan", "utility_high"] > 1.1
    figure = plot_rank_tradeoff(scores, utility, privacy, "Utility", "Privacy", "t")
    ax = figure.axes[0]
    assert ax.get_xlim()[0] < table["utility_low"].min()
    assert ax.get_xlim()[1] > table["utility_high"].max()
    assert ax.get_ylim()[1] > table["privacy_high"].max()
    plt.close(figure)


def test_only_a_crowded_plot_gets_an_enlarged_panel():
    even = pd.Series(np.linspace(0, 1, 10))
    assert zoom_box(even, even) is None
    crowded = pd.Series([0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.0])
    box = zoom_box(crowded, crowded)
    assert box is not None
    x_low, x_high, y_low, y_high = box
    assert 0 < x_low < 0.70 and 0.76 < x_high < 1
    assert (x_low, x_high) == pytest.approx((y_low, y_high))


@pytest.mark.parametrize("n_metrics", [1, 4, 7])
def test_metric_overview_order_does_not_depend_on_the_number_of_rows(n_metrics):
    combined = pd.DataFrame(
        {("custom", "utility", f"m{i}"): [0.1, 0.2, 0.3] for i in range(n_metrics)},
        index=["a_model", "b_model", "baseline_marginals"],
    )
    figure = plot_metric_overview(combined, None, "utility")
    ax = figure.axes[0]
    names = [label.get_text() for label in ax.get_yticklabels()]
    height = {name: ax.transData.transform((0, i))[1] for i, name in enumerate(names)}
    assert height["a_model"] > height["b_model"] > height["baseline_marginals"]
    plt.close(figure)


def test_score_of_real_data_is_named_a_reference():
    key = ("synthcity", "utility", "performance.xgb.gt")
    directions = pd.DataFrame(
        {"direction": ["higher"], "ideal": [np.nan]}, index=pd.MultiIndex.from_tuples([key])
    )
    figure = plot_metric_overview(pd.DataFrame({key: [0.6]}, index=["a"]), directions, "utility")
    assert figure.axes[0].get_title().endswith("reference: trained on real data")
    plt.close(figure)


def test_unranked_metrics_have_a_figure_of_their_own(make_config, tmp_path):
    ranked, unranked = ("custom", "fairness", "gap_error"), ("custom", "fairness", "raw_gap")
    combined = pd.DataFrame({ranked: [0.1, 0.2], unranked: [0.3, 0.4]}, index=["a", "b"])
    directions = pd.DataFrame(
        {"direction": ["lower", "unranked"], "ideal": [0.0, np.nan]},
        index=pd.MultiIndex.from_tuples([ranked, unranked]),
    )
    for keep, name in ((True, "gap_error"), (False, "raw_gap")):
        figure = plot_metric_overview(combined, directions, "fairness", ranked=keep)
        assert [ax.get_title().split("\n")[0] for ax in figure.axes] == [name]
        plt.close(figure)
    save_metric_overview_plots(make_config(), combined, directions, tmp_path)
    assert {p.stem for p in (tmp_path / "evaluation").iterdir()} == {
        "metrics_fairness",
        "metrics_fairness_unranked",
    }


def _importance() -> pd.DataFrame:
    """Twenty features; the generator's data puts the least important one first."""
    features = [f"f{i:02d}" for i in range(20)]
    real = np.arange(20, 0, -1) / 210
    lists = {
        "real_half_0_a": real,
        "real_half_0_b": real,
        "gen": np.roll(real, -1),
        "gen__rep2": np.roll(real, -1),
        "baseline_marginals": real[::-1],
    }
    return pd.DataFrame(
        [
            {"dataset": name, "model": model, "feature": f, "importance": value}
            for name, values in lists.items()
            for model, factor in (("consensus", 1.0), ("lr", 9.0))
            for f, value in zip(features, values * factor, strict=True)
        ]
    )


def test_top_feature_table_averages_halves_and_seeds():
    table = top_feature_table(_importance())
    assert list(table.columns) == ["real data", "gen", "baseline_marginals"]
    assert list(table.index[:2]) == ["f00", "f01"]
    # The consensus rows only: shares that sum to 1, not a panel model's drops.
    assert table.sum().tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_top_features_adds_what_a_generator_ranks_high():
    figure = plot_top_features(_importance())
    ax = figure.axes[0]
    rows = [label.get_text() for label in ax.get_yticklabels()]
    # np.roll puts the largest value on f19: first for the generator, last on
    # the real data. The baseline's own favorites (f15 to f18) add no row.
    assert rows == [f"f{i:02d}" for i in range(15)] + ["f19"]
    assert any(t.get_text() == "1" and t.get_position() == (1, 15) for t in ax.texts)
    plt.close(figure)


def test_features_without_importance_have_no_place():
    importance = _importance()
    sparse = (importance["dataset"].str.startswith("gen")) & (
        ~importance["feature"].isin(["f00", "f01"])
    )
    importance.loc[sparse, "importance"] = 0.0
    figure = plot_top_features(importance)
    # Ties at 0 would follow the real data's order and look like agreement.
    assert sorted(t.get_text() for t in figure.axes[0].texts if t.get_position()[0] == 1) == [
        "1",
        "2",
    ]
    plt.close(figure)


def test_top_features_leaves_out_datasets_kept_out_of_the_ranking(
    make_config, tmp_path, monkeypatch
):
    from synthdata.plotting import evaluation_plots

    _importance().to_csv(tmp_path / "feature_importance.csv", index=False)
    pd.DataFrame({("custom", "utility", "m"): [0.1]}, index=["baseline_marginals__rep1"]).to_csv(
        tmp_path / "unranked_datasets.csv"
    )
    seen = []
    monkeypatch.setattr(evaluation_plots, "plot_top_features", lambda t: seen.append(t))
    save_top_features_plot(make_config(), tmp_path, tmp_path / "plots")
    assert set(seen[0]["dataset"]) == {"real_half_0_a", "real_half_0_b", "gen", "gen__rep2"}


def test_top_features_is_saved_only_when_importance_was_measured(make_config, tmp_path):
    cfg = make_config()
    save_top_features_plot(cfg, tmp_path, tmp_path / "plots")
    assert not (tmp_path / "plots").exists()
    _importance().to_csv(tmp_path / "feature_importance.csv", index=False)
    save_top_features_plot(cfg, tmp_path, tmp_path / "plots")
    assert (tmp_path / "plots" / "evaluation" / "top_features.png").exists()
