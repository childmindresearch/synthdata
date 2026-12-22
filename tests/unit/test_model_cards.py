"""Model cards: layout in step with the docs template, filled from the run's tables."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from synthdata.config import Config
from synthdata.evaluation.model_cards import SECTIONS, build_model_card

pytestmark = pytest.mark.unit

TEMPLATE = Path(__file__).parents[2] / "docs" / "model-card-template.md"


def test_docs_template_has_the_cards_sections_in_order():
    headings = [line[3:] for line in TEMPLATE.read_text().splitlines() if line.startswith("## ")]
    assert headings == list(SECTIONS)


def _combined(models):
    columns = pd.MultiIndex.from_tuples(
        [("custom", "utility", "tstr_macro_auprc"), ("custom", "privacy", "distance_mia_auc")]
    )
    values = [[0.6, 0.55], [0.5, float("nan")], [0.5, 0.5], [0.8, 0.9]]
    return pd.DataFrame(values[: len(models)], index=models, columns=columns)


def test_card_reads_tuned_settings_warnings_and_missing_metrics():
    models = ["ctgan_hpo__rep1", "ctgan_hpo__rep2", "baseline_marginals", "baseline_train_copy"]
    dataset = SimpleNamespace(
        name="toy", version="1", target_column="y", train_df=pd.DataFrame({"a": range(10)})
    )
    tables = {
        "best_params": {"synthcity": {"ctgan": {"n_iter": 300}}},
        "checks": pd.DataFrame(
            {
                "check": ["dependency_rules", "columns_match"],
                "model": ["ctgan_hpo__rep2", "ctgan_hpo__rep1"],
                "status": ["warn", "pass"],
                "value": [0.2, 0.0],
                "limit": [0.05, 0.0],
                "detail": ["worst: a -> b", ""],
            }
        ),
        "tstr": pd.DataFrame(
            {
                "model": models,
                "tstr_macro_auprc": [0.6, 0.5, 0.5, 0.8],
                "tsts_macro_auprc": [0.9, 0.9, 0.6, 0.8],
            }
        ),
    }
    card = build_model_card("ctgan_hpo", Config(), dataset, _combined(models), tables)
    assert [line[3:] for line in card.splitlines() if line.startswith("## ")] == list(SECTIONS)
    assert "tuned by the hyperparameter search" in card and '"n_iter": 300' in card
    # The warning of one replicate is listed; the passing check is not.
    assert "`dependency_rules` on `ctgan_hpo__rep2`: 0.200 (limit 0.050); worst: a -> b" in card
    assert "columns_match" not in card
    assert "1 metric(s) missing" in card and "`distance_mia_auc`" in card
    # Mean over the two replicates next to both baselines, and the TSTS gap.
    assert "| 0.550 | 0.500 | 0.800 |" in card
    assert "TSTS minus TSTR macro AUPRC: 0.350" in card


def test_card_of_a_dp_model_says_which_rows_it_learned_from(mocker):
    from synthdata.generation.dp_backend import LearnedPopulation

    models = ["mst_eps1", "ctgan"]
    dataset = SimpleNamespace(
        name="toy", version="1", target_column="y", train_df=pd.DataFrame({"a": range(10)})
    )

    def trained_on(model, rows_used):
        mocker.patch(
            "synthdata.generation.dp_backend.learned_population",
            return_value=LearnedPopulation(["mst_eps1"], 1, rows_used, 6000, None, 0.126),
        )
        card = build_model_card(model, Config(), dataset, _combined(models), {})
        return next(line for line in card.splitlines() if line.startswith("- **Trained on**"))

    assert "At most 1 row(s) per patient" in trained_on("mst_eps1", 4000)
    assert "up to 12.6 percentage points" in trained_on("mst_eps1", 4000)
    # Few rows left out: the change in shares would give their number away.
    assert "per patient" in trained_on("mst_eps1", 5998)
    assert "percentage points" not in trained_on("mst_eps1", 5998)
    assert "per patient" not in trained_on("ctgan", 4000)


def test_card_of_a_dp_model_says_when_its_rows_are_unknown(mocker):
    mocker.patch(
        "synthdata.generation.dp_backend.learned_population", side_effect=KeyError("patient 17")
    )
    models = ["mst_eps1", "ctgan"]
    dataset = SimpleNamespace(
        name="toy", version="1", target_column="y", train_df=pd.DataFrame({"a": range(10)})
    )
    card, other = (build_model_card(m, Config(), dataset, _combined(models), {}) for m in models)
    assert "could not be worked out (KeyError; see the log)" in card
    assert "patient 17" not in card
    assert "could not be worked out" not in other


def test_card_says_when_the_search_found_no_passing_trial():
    models = ["ctgan_hpo__rep1", "baseline_marginals", "baseline_train_copy"]
    dataset = SimpleNamespace(name="toy", version=None, target_column="y", train_df=pd.DataFrame())
    tables = {"best_params": {"synthcity": {"ctgan": {}}}}
    card = build_model_card("ctgan_hpo", Config(), dataset, _combined(models), tables)
    assert "no search trial passed the screens" in card
    assert "The search found no trial passing the screens" in card


def test_card_of_a_dataset_made_elsewhere_says_so_and_gives_both_row_counts():
    from synthdata.evaluation import sizes

    models = ["ensemble__rep1", "baseline_marginals", "baseline_train_copy"]
    dataset = SimpleNamespace(
        name="toy", version=None, target_column="y", train_df=pd.DataFrame({"a": range(10)})
    )
    table = pd.DataFrame(
        [["ensemble__rep1", sizes.EXTERNAL, 40, 10, 10, sizes.NOTE_SUBSAMPLED + " (random rows)"]],
        columns=sizes.COLUMNS,
    )
    tables = {"dataset_sizes": table, "provenance": {"git_commit": "abc123"}}
    card = build_model_card("ensemble", Config(), dataset, _combined(models), tables)

    assert "made outside this experiment" in card
    assert "40 supplied, 10 scored (reference 10; subsampled to the reference size" in card
    assert "The pipeline cannot check this" in card
    # Nothing that describes a generator this experiment did not run.
    assert "library defaults" not in card and "abc123" not in card

    table["source"] = sizes.UNRECORDED
    card = build_model_card("ensemble", Config(), dataset, _combined(models), tables)
    assert "no verified `generation_record.json`" in card and "library defaults" not in card

    # A generated model at the reference size reads as before.
    table = pd.DataFrame(
        [["ensemble__rep1", sizes.GENERATED, 10, 10, 10, ""]], columns=sizes.COLUMNS
    )
    card = build_model_card(
        "ensemble", Config(), dataset, _combined(models), {"dataset_sizes": table}
    )
    assert "**synthetic rows per replicate**: 10." in card and "library defaults" in card


def test_cards_of_models_no_longer_ranked_are_archived_not_deleted(tmp_path):
    from synthdata.evaluation.model_cards import CARDS_DIRNAME, write_model_cards
    from synthdata.utils import SUPERSEDED_DIRNAME

    dataset = SimpleNamespace(
        name="toy", version="1", target_column="y", train_df=pd.DataFrame({"a": range(10)})
    )
    cards = tmp_path / CARDS_DIRNAME
    cards.mkdir()
    (cards / "dropped.md").write_text("card of an earlier evaluation")

    models = ["ctgan__rep1", "baseline_marginals", "baseline_train_copy"]
    paths = write_model_cards(Config(), dataset, _combined(models), tmp_path, tmp_path / "gen")

    assert [p.name for p in paths] == ["ctgan.md"]
    assert sorted(p.name for p in cards.glob("*.md")) == ["ctgan.md"]
    (archived,) = (tmp_path / SUPERSEDED_DIRNAME).glob(f"*/{CARDS_DIRNAME}/dropped.md")
    assert archived.read_text() == "card of an earlier evaluation"
    assert "not ranked" in (archived.parents[1] / "README.txt").read_text()
