"""Model cards: layout in step with the docs template, filled from the run's tables."""

import json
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


NO_GUARANTEE = "It is not a formal guarantee (no differential privacy)"


def _privacy_record(**changes):
    return {
        "epsilon": 1.0,
        "delta": 1e-9,
        "privacy_unit": "patient",
        "max_rows_per_unit": 1,
        "end_to_end_guarantee": True,
        "caveats": [],
        "notes": [],
    } | changes


def _caveats(model, records, names=None, cfg=None, sizes=None):
    names = names or [f"{model}__rep1", f"{model}__rep2"]
    dataset = SimpleNamespace(
        name="toy", version="1", target_column="y", train_df=pd.DataFrame({"a": range(10)})
    )
    tables = {"privacy_records": records, "dataset_sizes": sizes}
    card = build_model_card(model, cfg or Config(), dataset, _combined(names), tables)
    return card.split("## Caveats")[1]


def test_card_of_a_dp_model_states_the_guarantee_of_its_privacy_records():
    records = {f"mst_eps1__rep{i}": _privacy_record() for i in (1, 2)}
    caveats = _caveats("mst_eps1", records)
    assert NO_GUARANTEE not in caveats
    assert "epsilon 1, delta 1e-09, per patient" in caveats
    assert "at most 1 row(s) of each patient" in caveats
    # It covers the released file, not the scored copy.
    assert "not the scored copy in `generation/`, whose row count is the real one" in caveats
    assert "so the guarantee does not cover them" in caveats  # the card's scores
    # Two replicates at epsilon 1 spend 2 together.
    assert "releasing all 2 spends epsilon 2, delta 2e-09" in caveats
    assert "not part of the guarantee" in caveats
    # A size set in the config is not the real one.
    cfg = Config()
    cfg.generation.n_samples = 100
    assert "row count is the real one" not in _caveats("mst_eps1", records, cfg=cfg)
    # A row as the unit protects less than a patient, and says so.
    row = {n: _privacy_record(privacy_unit="row") for n in records}
    assert "per row, not per patient" in _caveats("mst_eps1", row)


def test_card_of_a_dp_model_says_when_the_guarantee_is_broken():
    reason = "The domain was read from the private rows: no end-to-end guarantee."
    broken = _privacy_record(end_to_end_guarantee=False, caveats=[reason])
    for records in (
        {"aim_eps10__rep1": broken, "aim_eps10__rep2": broken},
        {"aim_eps10__rep1": broken, "aim_eps10__rep2": _privacy_record()},
    ):
        caveats = _caveats("aim_eps10", records)
        assert "does **not** hold" in caveats
        assert "ran at epsilon 1, delta 1e-09, per patient" in caveats
        assert caveats.count(reason) == 1
        assert "have a formal guarantee" not in caveats
        assert NO_GUARANTEE not in caveats
        assert "not part of the guarantee" not in caveats


@pytest.mark.parametrize(
    "second",
    [None, {}, {"epsilon": 1.0}, _privacy_record(epsilon="?"), [], _privacy_record(caveats=None)],
    ids=["missing", "empty", "incomplete", "not a number", "not a record", "caveats missing"],
)
def test_card_of_a_dp_model_claims_nothing_without_a_readable_record(second):
    records = {"mst_eps1__rep1": _privacy_record(), "mst_eps1__rep2": second}
    caveats = _caveats("mst_eps1", records)
    assert "no guarantee can be confirmed" in caveats
    assert "`released/mst_eps1__rep2_privacy.json`" in caveats
    assert "have a formal guarantee" not in caveats
    assert "spends epsilon" not in caveats


def test_only_this_pipelines_own_dp_models_get_a_guarantee():
    records = {"mst_eps1__rep1": _privacy_record(), "mst_eps1__rep2": _privacy_record()}
    for model in ("ctgan", "pategan"):
        assert NO_GUARANTEE in _caveats(model, {})
    # A file of the same name made elsewhere: the record is not about it.
    for source in ("external", "unrecorded"):
        sizes = pd.DataFrame(
            {
                "model": list(records),
                "source": source,
                "rows_supplied": 10,
                "rows_scored": 10,
                "reference_rows": 10,
                "note": "",
            }
        )
        caveats = _caveats("mst_eps1", records, sizes=sizes)
        assert "no guarantee can be confirmed" in caveats
        assert "have a formal guarantee" not in caveats


def test_privacy_records_are_read_next_to_the_released_sets(tmp_path):
    from synthdata.evaluation.model_cards import _privacy_records

    released = tmp_path / "released"
    released.mkdir()
    (released / "mst_eps1_privacy.json").write_text('{"epsilon": 1.0}')
    (released / "aim_eps1_privacy.json").write_text("{ cut off")
    # Released but not evaluated: they spend their epsilon all the same.
    (released / "mst_eps1__rep2_privacy.json").write_text('{"epsilon": 2.0}')
    (released / "mst_eps1__rep3.csv").write_text("a")
    # Of a model without a card.
    (released / "mst_eps10_privacy.json").write_text("{}")
    names = ["mst_eps1", "aim_eps1", "aim_eps10", "ctgan"]
    assert _privacy_records(tmp_path, names) == {
        "mst_eps1": {"epsilon": 1.0},
        "mst_eps1__rep2": {"epsilon": 2.0},
        "mst_eps1__rep3": None,
        "aim_eps1": None,
        "aim_eps10": None,
    }


def test_written_cards_read_the_records_and_leave_out_old_error_text(tmp_path):
    """From the files of a run, including a checks.csv written before 0.55.2."""
    from synthdata.evaluation.model_cards import write_model_cards

    released = tmp_path / "gen" / "released"
    released.mkdir(parents=True)
    (released / "mst_eps1__rep1_privacy.json").write_text(json.dumps(_privacy_record()))
    pd.DataFrame(
        {
            "check": ["data_checks_ran", "columns_match"],
            "model": "mst_eps1__rep1",
            "status": "warn",
            "value": [float("nan"), 1],
            "limit": [float("nan"), 0],
            "detail": ["could not convert 'patient 17'", "missing ['a']"],
        }
    ).to_csv(tmp_path / "checks.csv", index=False)
    # A replicate that was not evaluated, and a config edited since the generation.
    (released / "mst_eps1__rep2_privacy.json").write_text(json.dumps(_privacy_record()))
    record = {"settings": {"n_samples": None}}
    (tmp_path / "gen" / "generation_record.json").write_text(json.dumps(record))
    cfg = Config()
    cfg.generation.n_samples = 500
    dataset = SimpleNamespace(
        name="toy", version="1", target_column="y", train_df=pd.DataFrame({"a": range(10)})
    )
    combined = _combined(["mst_eps1__rep1", "baseline_marginals", "baseline_train_copy"])
    (path,) = write_model_cards(cfg, dataset, combined, tmp_path, tmp_path / "gen")
    card = path.read_text()
    assert "have a formal guarantee, each with epsilon 1" in card
    assert "releasing all 2 spends epsilon 2" in card
    assert "whose row count is the real one" in card
    assert "patient 17" not in card
    assert "Check `data_checks_ran`" in card and "missing ['a']" in card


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
    # The guarantee states the rows per patient itself, so this must not say they are unknown.
    assert "changed the class shares could not" in card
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


def test_a_card_says_when_the_training_length_was_cut():
    from synthdata.evaluation.model_cards import _hyperparameters

    best = {"synthcity": {"ctgan": {"n_iter": 900, "lr": 0.001}}}
    how, params = _hyperparameters(best, "ctgan_hpo", {"ctgan": [25, 150, 25]})
    assert "above the 150" in how and params == best["synthcity"]["ctgan"]
    how, _ = _hyperparameters(best, "ctgan_hpo", {"ctgan": [25, 150, 25]}, 50)
    assert how.endswith("were trained for 50")
    for ranges in ({}, {"ctgan": [100, 900, 100]}):
        assert "above" not in _hyperparameters(best, "ctgan_hpo", ranges)[0]
