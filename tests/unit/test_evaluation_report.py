"""Unit tests for synthdata.evaluation.report: Markdown evaluation report
generation from a combined table + extras dict.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthdata.evaluation.report import (
    MAX_EMBED_HEIGHT_PX,
    _Links,
    build_evaluation_report,
    save_evaluation_report,
)
from synthdata.experiment import imputation_output_dir
from synthdata.sensitivity import _page_holds_error_text
from synthdata.utils import ERROR_LEFT_OUT, SEE_THE_LOG

pytestmark = pytest.mark.unit


def _combined_table():
    df = pd.DataFrame(index=["model_a", "model_b"])
    df[("syntheval", "fidelity", "ks_test")] = [0.9, 0.1]
    df[("__all__", "fidelity", "rank")] = [1.0, 0.0]
    df[("__all__", "utility", "rank")] = [1.0, 0.0]
    df[("__all__", "privacy", "rank")] = [0.5, 0.5]
    df[("__all__", "fairness", "rank")] = [0.5, 0.5]
    df[("__all__", "overall", "rank")] = [2.0, 1.0]
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def _section(text: str, title: str) -> str:
    return text.split(f"## {title}")[1].split("\n## ")[0]


class TestBuildEvaluationReport:
    def test_contains_expected_section_headers(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        combined = _combined_table()
        extras = {"selected_datasets": {"model_a": None, "model_b": None}}
        text = build_evaluation_report(cfg, dataset, combined, extras)
        for header in (
            "# Evaluation report",
            "## 1. At a glance",
            "## 2. Ranking",
            "## 3. Fidelity",
            "## 4. Utility",
            "## 5. Privacy evidence",
            "## 6. Fairness",
            "## 7. Data and preparation",
            "## 8. File index",
        ):
            assert header in text
        assert "privacy gate" not in text.lower()

    def test_fidelity_says_when_dp_models_learn_from_fewer_rows_per_patient(
        self, make_config, make_dataset, mocker
    ):
        from synthdata.generation.dp_backend import LearnedPopulation

        cfg, dataset = make_config(), make_dataset()
        # No DP models: nothing to say.
        table = _combined_table()
        plain = build_evaluation_report(cfg, dataset, table, {})
        assert "learn from a different population" not in plain

        mocker.patch(
            "synthdata.generation.dp_backend.learned_population",
            return_value=LearnedPopulation(
                models=["mst_eps1", "aim_eps1", "aim_eps10"],  # aim_eps10 was not scored
                max_rows_per_patient=1,
                rows_used=4000,
                rows_total=6000,
                class_shares=pd.Series({0: 0.7, 1: 0.3}),
                class_share_gap=0.126,
            ),
        )
        # None of them was scored: still nothing to say.
        absent = build_evaluation_report(cfg, dataset, table, {})
        assert "learn from a different population" not in absent

        table.index = ["mst_eps1__rep2", "aim_eps1"]
        text = build_evaluation_report(cfg, dataset, table, {})
        section = _section(text, "3. Fidelity")
        assert "learn from a different population" in section
        assert "`mst_eps1`, `aim_eps1` use at most 1 row(s) per patient" in section
        assert "4,000 of the 6,000 training rows" in section
        assert "up to 12.6 percentage points" in section
        assert "aim_eps10" not in section
        # The privacy section points to their guarantee, and only when there are such models.
        assert "models (`aim_eps1`, `mst_eps1`)" in _section(text, "5. Privacy evidence")
        assert "_privacy.json" not in _section(plain, "5. Privacy evidence")
        # Not to a file of such a name made elsewhere: no privacy record is about it.
        made = {"model": list(table.index), "source": ["generated", "external"]}
        size = {"rows_supplied": 5, "rows_scored": 5, "reference_rows": 5, "note": ""}
        sizes_table = pd.DataFrame(made).assign(**size)
        text = build_evaluation_report(cfg, dataset, table, {"dataset_sizes": sizes_table})
        assert "models (`mst_eps1`)" in _section(text, "5. Privacy evidence")
        # Checks saved before 0.55.1 compared with the train split: the report does not say otherwise.
        detail = "largest gap between a class's train and synthetic share"
        row = ["class_shares_match_train", "mst_eps1__rep2", "warn", 0.1, 0.02, detail]
        old = pd.DataFrame([row], columns=["check", "model", "status", "value", "limit", "detail"])
        new = old.assign(detail="its expected share among the train rows the model learns from")
        for checks, held in ((old, False), (new, True)):
            text = build_evaluation_report(cfg, dataset, table, {"checks": checks})
            section = _section(text, "3. Fidelity")
            assert ("uses the shares these models learn from" in section) is held
            assert ("those of the rows it learns from" in section) is held

    def test_the_report_says_when_the_dp_models_rows_are_unknown(
        self, make_config, make_dataset, mocker
    ):
        mocker.patch(
            "synthdata.generation.dp_backend.learned_population",
            side_effect=KeyError("patient 17"),
        )
        cfg, dataset, table = make_config(), make_dataset(), _combined_table()
        # No DP model was scored: the failure concerns nothing in this report.
        assert "could not be worked out" not in build_evaluation_report(cfg, dataset, table, {})

        table.index = ["mst_eps1__rep2", "ctgan"]
        text = build_evaluation_report(cfg, dataset, table, {})
        note = next(line for line in text.splitlines() if "could not be worked out" in line)
        assert note in _section(text, "3. Fidelity")
        assert "`mst_eps1` may have used only some" in note
        assert "KeyError" in note and "ctgan" not in note
        # The report can be shared; an error's text can quote a patient.
        assert "patient 17" not in text

        columns = ["check", "model", "status", "value", "limit", "detail"]
        rows = [
            ["class_shares_match_train", "mst_eps1__rep2", "warn", float("nan"), 0.02, "no"],
            ["class_shares_match_train", "ctgan", "warn", 0.1, 0.02, "gap"],
        ]
        checks = pd.DataFrame(rows, columns=columns)
        text = build_evaluation_report(cfg, dataset, table, {"checks": checks})
        assert "class shares of `mst_eps1__rep2` were not compared" in text

    def test_the_report_does_not_show_how_few_rows_the_dp_models_left_out(self):
        from synthdata.evaluation.report import _learned_population_lines
        from synthdata.generation.dp_backend import LearnedPopulation

        def text(rows_used):
            learned = LearnedPopulation(["mst_eps1"], 1, rows_used, 5000, None, 0.004)
            return "\n".join(_learned_population_lines(learned, ["mst_eps1"], 5))

        assert "4,995 of the 5,000 training rows" in text(4995)
        assert "0.4 percentage points" in text(4995)
        assert "4,998" not in text(4998) and "percentage points" not in text(4998)
        assert "all but fewer than 5 of the 5,000 training rows" in text(4998)

    def test_fairness_section_shows_holdout_gaps_and_the_no_signal_gate(
        self, make_config, make_dataset
    ):
        from synthdata.evaluation.fairness_gaps import FAIRNESS_GAP_METRICS

        gaps = pd.DataFrame(
            {
                "fairness_signal": [1, 0],
                "holdout_balanced_accuracy": [0.61, 0.33],
                "balanced_accuracy_ci_low": [0.58, 0.31],
                "balanced_accuracy_ci_high": [0.64, 0.35],
                "chance_balanced_accuracy": [1 / 3, 1 / 3],
                **{m: [0.04, 0.09] for m in FAIRNESS_GAP_METRICS},
            },
            index=pd.Index(["model_a", "model_b"], name="model"),
        )
        extras = {"selected_datasets": {}, "fairness_gaps": gaps}
        text = build_evaluation_report(make_config(), make_dataset(), _combined_table(), extras)
        fairness = _section(text, "6. Fairness")
        assert "### Holdout fairness gaps" in fairness
        assert "demographic_parity_gap_error" in fairness
        assert "reaches chance (0.333)" in fairness and "erased the disparities" in fairness
        assert "### Subgroup gap metrics (reported, not ranked)" in fairness
        assert "fairness_gaps_by_group.csv" in fairness

    def test_recommends_top_overall_rank_model(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        combined = _combined_table()
        extras = {"selected_datasets": {"model_a": None, "model_b": None}}
        text = build_evaluation_report(cfg, dataset, combined, extras)
        assert "Recommended model: `model_a`" in _section(text, "1. At a glance")

    def test_baseline_rows_are_never_recommended(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        combined = _combined_table()
        combined = combined.rename(index={"model_a": "baseline_train_copy"})
        extras = {"selected_datasets": {"baseline_train_copy": None, "model_b": None}}
        text = build_evaluation_report(cfg, dataset, combined, extras)
        assert "Recommended model: `model_b`" in _section(text, "1. At a glance")
        assert "fixed references" in _section(text, "2. Ranking")

    def test_replicates_report_intervals_and_ties(self, make_config, make_dataset):
        from synthdata.evaluation.combine import summarize_replicates

        cfg = make_config()
        dataset = make_dataset()
        combined = pd.DataFrame(index=["a", "a__rep1", "b", "b__rep1", "c", "c__rep1"])
        combined[("__all__", "overall", "rank")] = [2.0, 2.2, 1.9, 2.3, 0.1, 0.2]
        combined.columns = pd.MultiIndex.from_tuples(combined.columns)
        extras = {"ranking_summary": summarize_replicates(combined)}
        text = build_evaluation_report(cfg, dataset, combined, extras)
        ranked = _section(text, "2. Ranking")
        assert "95% confidence interval" in ranked
        assert "2.100 [" in ranked
        glance = _section(text, "1. At a glance")
        assert "Recommended model: `a`" in glance or "Recommended model: `b`" in glance
        assert "Tied with it within noise:" in glance
        assert "`c`" not in glance.split("Tied with it")[1]
        assert "Single seed" not in glance

    def test_hpo_that_fell_back_to_untuned_settings_is_marked(
        self, make_config, make_dataset, tmp_path
    ):
        import json

        cfg = make_config()
        cfg.generation.output_dir = str(tmp_path)
        (tmp_path / "hpo_best_params.json").write_text(
            json.dumps({"synthcity": {"model": {}, "other": {"n_iter": 5}}})
        )
        combined = _combined_table().rename(index={"model_a": "model_hpo"})
        text = build_evaluation_report(cfg, make_dataset(), combined, {"selected_datasets": {}})
        ranked = _section(text, "2. Ranking")
        assert "`model_hpo` = `model`" in ranked and "other_hpo" not in ranked

    def test_single_seed_report_says_there_is_no_uncertainty(self, make_config, make_dataset):
        text = build_evaluation_report(
            make_config(), make_dataset(), _combined_table(), {"selected_datasets": {}}
        )
        assert "Single seed" in _section(text, "1. At a glance")

    def test_fairness_highlights_include_log_disparity_error_rows(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        combined = _combined_table()
        extras = {
            "selected_datasets": {"model_a": None, "model_b": None},
            "log_disparity_reports": {
                "model_a": {
                    "summary_stats": {
                        "mean_abs_log_disparity": 0.2,
                        "median_abs_log_disparity": 0.15,
                        "share_significant_bh": 0.0,
                    }
                },
                "model_b": {"error": "patient 17", "error_type": "KeyError"},
            },
        }
        row = ["data_checks_ran", "model_a", "warn", np.nan, np.nan, "bad value 'patient 17'"]
        names = ["check", "model", "status", "value", "limit", "detail"]
        extras["checks"] = pd.DataFrame([row], columns=names)  # as stored before 0.55.2
        text = build_evaluation_report(cfg, dataset, combined, extras)
        assert "data_checks_ran" in text
        # The report can be shared; an error's text can quote a patient.
        assert "patient 17" not in text
        assert "KeyError" in _section(text, "6. Fairness")
        # The tier rule recognises this page as clean, and as it was before 0.55.2 as not.
        assert not _page_holds_error_text(text)
        assert _page_holds_error_text(text.replace(ERROR_LEFT_OUT, "bad value 'patient 17'"))
        assert _page_holds_error_text(text.replace(f"KeyError; {SEE_THE_LOG}", "patient 17"))
        fairness_section = _section(text, "6. Fairness")
        assert "model_a" in fairness_section
        assert "model_b" in fairness_section

    def test_experiment_id_included_when_provided(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        combined = _combined_table()
        extras = {"selected_datasets": {"model_a": None, "model_b": None}}

        class _FakeExperiment:
            id = "20260101T000000Z_test"

        text = build_evaluation_report(cfg, dataset, combined, extras, experiment=_FakeExperiment())
        assert "20260101T000000Z_test" in text

    def test_class_level_section_shows_tstr_and_per_class_values(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        combined = _combined_table()
        tstr = pd.DataFrame(
            {"tstr_macro_f1": [0.4, 0.6], "f1_rare": [0.0, 0.5]},
            index=pd.Index(["model_a", "trtr (real train)"], name="model"),
        )
        ovr = pd.DataFrame(
            {("auroc_diff", "0"): [0.1], ("auroc_diff", "1"): [0.3]}, index=["model_a"]
        )
        extras = {"selected_datasets": {}, "tstr_table": tstr, "ovr_per_class": ovr}
        text = build_evaluation_report(cfg, dataset, combined, extras)
        utility = _section(text, "4. Utility")
        assert "trtr (real train)" in utility
        assert "auroc_diff [1]" in utility

    def test_privacy_evidence_shows_attacks_and_flags_beaten_baselines(
        self, make_config, make_dataset
    ):
        cfg = make_config()
        combined = _combined_table()
        combined[("custom", "privacy", "anonymeter_linkability_risk")] = [0.3, 0.0]
        combined[("custom", "privacy", "distance_mia_auc")] = [0.55, 0.5]
        attacks = pd.DataFrame(
            {
                "model": ["model_a", "model_b"],
                "attack": ["linkability", "linkability"],
                "secret": [None, None],
                "risk": [0.3, 0.0],
                "ci_low": [0.1, -0.05],
                "ci_high": [0.5, 0.05],
                "reliable": [True, True],
            }
        )
        extras = {"selected_datasets": {}, "privacy_result": {"attacks": attacks}}
        text = build_evaluation_report(cfg, make_dataset(), combined, extras)
        privacy = _section(text, "5. Privacy evidence")
        assert "not guarantees" in privacy
        assert "anonymeter_linkability_risk" in privacy and "distance_mia_auc" in privacy
        glance = _section(text, "1. At a glance")
        assert "`model_a`: Anonymeter linkability succeeded" in glance
        assert "`model_b`: Anonymeter" not in glance

    def test_fairness_lists_privacy_by_protected_group(self, make_config, make_dataset):
        cfg = make_config()
        combined = _combined_table()
        combined[("custom", "privacy", "distance_mia_auc")] = [0.6, 0.5]
        combined[("custom", "fairness", "subgroup_distance_mia_auc_gap")] = [0.2, 0.02]
        combined[("custom", "fairness", "subgroup_distance_mia_auc_max")] = [0.7, 0.51]
        subgroups = pd.DataFrame(
            {
                "model": ["model_a", "model_a", "model_b", "model_b"],
                "column": ["sex"] * 4,
                "group": ["F", "M"] * 2,
                "n_train_patients": [40, 35] * 2,
                "n_test_patients": [12, 11] * 2,
                "distance_mia_auc": [0.7, 0.5, 0.51, 0.49],
                "auc_se": [0.08, 0.09, 0.09, 0.1],
            }
        )
        extras = {"selected_datasets": {}, "privacy_result": {"subgroups": subgroups}}
        text = build_evaluation_report(cfg, make_dataset(), combined, extras)
        fairness = _section(text, "6. Fairness")
        part = fairness.split("### Privacy by protected group")[1]
        assert "subgroup_distance_mia_auc_gap" in part and "not ranked" in part
        assert "sex = F" in part and "sex = M" in part
        assert "sex = F 40/12" in part
        assert "Privacy by protected group" in _section(text, "5. Privacy evidence")

    def test_privacy_by_group_says_when_it_was_not_run(self, make_config, make_dataset):
        text = build_evaluation_report(
            make_config(), make_dataset(), _combined_table(), {"selected_datasets": {}}
        )
        part = _section(text, "6. Fairness").split("### Privacy by protected group")[1]
        assert "Not computed this run" in part

    def test_reads_tables_back_and_embeds_plots_from_disk(self, make_config, make_dataset):
        cfg = make_config()
        eval_dir = Path(cfg.evaluation.output_dir)
        eval_dir.mkdir(parents=True)
        tstr = pd.DataFrame({"tstr_macro_f1": [0.4]}, index=pd.Index(["model_a"], name="model"))
        tstr.to_csv(eval_dir / "tstr_holdout.csv")
        plots = Path(cfg.plots.output_dir)
        (plots / "evaluation").mkdir(parents=True)
        (plots / "evaluation" / "utility_vs_privacy.png").write_bytes(b"png")
        (plots / "generation").mkdir()
        (plots / "generation" / "model_a.png").write_bytes(b"png")
        text = build_evaluation_report(cfg, make_dataset(), _combined_table(), {})
        assert "![utility vs privacy](../plots/evaluation/utility_vs_privacy.png)" in text
        assert "![model a](../plots/generation/model_a.png)" in _section(text, "3. Fidelity")
        assert "[tstr_holdout.csv](tstr_holdout.csv)" in _section(text, "8. File index")

    def test_wide_data_gets_a_column_summary_and_tall_figures_are_linked(
        self, make_config, make_dataset
    ):
        cfg = make_config()
        generation = Path(cfg.plots.output_dir) / "generation"
        generation.mkdir(parents=True)
        pd.DataFrame(
            # "dropped": a set of an earlier generation run, not evaluated now.
            {"model_a": [0.02, 0.4, 0.05], "model_b": [0.01, 0.03, 0.02], "dropped": [0.9] * 3},
            index=pd.Index(["age", "income", "sex"], name="column"),
        ).to_csv(generation / "column_differences.csv")
        tall_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + (1000).to_bytes(4, "big")
        tall_png += (MAX_EMBED_HEIGHT_PX + 1).to_bytes(4, "big")
        for model in ("model_a", "model_b"):
            (generation / f"{model}.png").write_bytes(tall_png)
            (generation / f"{model}_top_columns.png").write_bytes(b"png")
        utility = _section(
            build_evaluation_report(cfg, make_dataset(), _combined_table(), {}), "3. Fidelity"
        )
        assert "income (0.40)" in utility  # model_a's worst column
        assert "dropped" not in utility
        assert utility.index("**model_b**") < utility.index("**model_a**")  # closest first
        assert (
            "![model_a: columns that differ most](../plots/generation/model_a_top_columns.png)"
            in utility
        )
        # Changed in 0.54.0: the links are one list entry per seed replicate.
        assert (
            "- `model_a`: every column: [model_a.png](../plots/generation/model_a.png)" in utility
        )
        assert "![model a](" not in utility

        dataset_plots = Path(cfg.plots.output_dir).parent / "dataset" / "data"
        links = _Links(Path(cfg.evaluation.output_dir))
        dataset_plots.mkdir(parents=True)
        (dataset_plots / "column_distributions.png").write_bytes(tall_png)
        assert "large figure" in links.plots(dataset_plots)[0]

    def test_a_type_with_only_unranked_metrics_links_their_figure(self, make_config, make_dataset):
        cfg = make_config()
        plots = Path(cfg.plots.output_dir) / "evaluation"
        plots.mkdir(parents=True)
        (plots / "metrics_fidelity_unranked.png").write_bytes(b"png")
        text = _section(
            build_evaluation_report(cfg, make_dataset(), _combined_table(), {}), "3. Fidelity"
        )
        assert "Metrics reported without a rank: [metrics_fidelity_unranked.png]" in text
        assert "Metric overview plot not rendered yet" not in text

    def test_only_the_first_seed_of_a_model_is_embedded(self, make_config, make_dataset):
        cfg = make_config()
        generation = Path(cfg.plots.output_dir) / "generation"
        generation.mkdir(parents=True)
        models = ["model_a", "model_a__rep2", "model_a__rep10"]
        # The later seeds are closer to the real data, so they come first in the table.
        pd.DataFrame(
            {name: [0.3 - 0.1 * i] for i, name in enumerate(models)},
            index=pd.Index(["age"], name="column"),
        ).to_csv(generation / "column_differences.csv")
        for model in models:
            (generation / f"{model}_top_columns.png").write_bytes(b"png")
        combined = pd.concat([_combined_table().iloc[[0]]] * 3).set_axis(models)
        text = _section(build_evaluation_report(cfg, make_dataset(), combined, {}), "3. Fidelity")
        assert text.count("columns that differ most](") == 1
        assert "![model_a: columns that differ most]" in text
        for model in models[1:]:
            assert f"- `{model}`: columns that differ most: [{model}_top_columns.png]" in text


class TestSaveEvaluationReport:
    def test_writes_report_to_evaluation_output_dir(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        combined = _combined_table()
        extras = {"selected_datasets": {"model_a": None, "model_b": None}}
        path = save_evaluation_report(cfg, dataset, combined, extras)
        assert path.exists()
        assert path.name == "report.md"
        assert path.read_text().startswith("# Evaluation report")


@pytest.mark.parametrize("ci_low", [0.0, 0.2])
def test_privacy_flags_handles_no_and_some_successful_attacks(ci_low):
    from synthdata.evaluation.report import _privacy_flags

    attacks = pd.DataFrame(
        {
            "model": ["ctgan", "baseline_train_copy"],
            "attack": ["linkability", "linkability"],
            "secret": ["", ""],
            "ci_low": [ci_low, 0.5],
            "reliable": [True, True],
        }
    )
    flags = _privacy_flags(attacks)
    assert len(flags) == (1 if ci_low > 0 else 0)
    assert all("baseline_train_copy" not in flag for flag in flags)


def test_data_section_summarizes_the_readiness_findings(make_config, make_dataset):
    cfg = make_config()
    findings = pd.DataFrame(
        {
            "check": ["constant", "constant", "skewed"],
            "column": ["a", "b", "c"],
            "value": [1, 1, 3.1],
            "threshold": [1, 1, 2],
            "status": ["warn", "warn", "info"],
            "action": ["drop", "drop", "log"],
        }
    )
    text = build_evaluation_report(cfg, make_dataset(), _combined_table(), {})
    assert "_Not run" in _section(text, "7. Data and preparation")
    findings.to_csv(imputation_output_dir(cfg) / "data_readiness.csv", index=False)
    data = _section(
        build_evaluation_report(cfg, make_dataset(), _combined_table(), {}),
        "7. Data and preparation",
    )
    assert "| constant | warn | 2 | a, b |" in data
    assert "| skewed | info | 1 | c |" in data


def test_imputation_reports_are_found_after_the_experiment_nests_output_dir(
    make_config, make_dataset, tmp_path
):
    from synthdata.experiment import start_experiment

    cfg = make_config()
    readiness = imputation_output_dir(cfg) / "data_readiness.csv"
    pd.DataFrame(
        {
            "check": ["constant"],
            "column": ["a"],
            "value": [1],
            "threshold": [1],
            "status": ["warn"],
            "action": ["drop"],
        }
    ).to_csv(readiness, index=False)
    (imputation_output_dir(cfg) / "imputation_validation_report.csv").write_text("column\n")
    experiment = start_experiment(cfg)
    # As scripts/run_evaluation.py does before evaluating.
    cfg.generation.output_dir = str(experiment.generation_dir)
    data = _section(
        build_evaluation_report(cfg, make_dataset(), _combined_table(), {}, experiment=experiment),
        "7. Data and preparation",
    )
    assert "| constant | warn | 1 | a |" in data
    assert "imputation_validation_report.csv](" in data
    assert "HPO is off" in data or "imputation_drift.csv" in data


def test_replicate_rows_fold_into_a_mean_and_interval():
    from synthdata.evaluation.report import _collapse_replicates

    table = pd.DataFrame(
        {"score": [0.5, 0.6, 0.7, 0.9], "link": ["a", "b", "c", "d"]},
        index=pd.Index(["ctgan", "ctgan__rep1", "ctgan__rep2", "tvae"], name="model"),
    )
    folded = _collapse_replicates(table)
    assert list(folded.index) == ["ctgan", "tvae"]
    assert folded.loc["ctgan", "seeds"] == 3
    assert folded.loc["ctgan", "score"].startswith("0.600 [")
    assert folded.loc["ctgan", "link"] == "a"
    assert folded.loc["tvae", "score"] == "0.9" or folded.loc["tvae", "score"].startswith("0.9")
    # Numbers held as objects (SynthEval's results in memory) fold the same way
    # as after they are written and read back; text that happens to parse does not.
    as_objects = table.astype({"score": object}).assign(label=["1", "2", "3", "4"])
    refolded = _collapse_replicates(as_objects)
    assert refolded.loc["ctgan", "score"] == folded.loc["ctgan", "score"]
    assert refolded.loc["ctgan", "label"] == "1"


def test_negative_primary_scores_are_named_against_their_floor():
    from synthdata.evaluation.report import _below_floor_note

    means = pd.DataFrame(
        {
            ("fairness", "dpd_error"): [-0.29, 0.4],
            ("privacy", "distance_mia_auc"): [0.8, -0.1],
            ("utility", "tstr"): [0.5, 1.006],
        },
        index=pd.Index(["adsgan", "cdtd"], name="model"),
    )
    note = _below_floor_note(means)
    assert "`adsgan` fairness `dpd_error` -0.290 (worse than `baseline_marginals`)" in note
    assert (
        "`cdtd` privacy `distance_mia_auc` -0.100 (worse than a copy of the training rows)" in note
    )
    assert "`tstr`" not in note
    assert _below_floor_note(means.clip(lower=0)) == ""


def test_ranking_marks_every_candidate_on_or_off_the_pareto_front(make_config, make_dataset):
    combined = _combined_table()
    summary = pd.DataFrame(
        {
            "rank": [1, 2, 3],
            "n_replicates": [3, 3, 3],
            "overall_mean": [0.6, 0.4, 0.2],
            "overall_ci_low": [0.5, 0.3, 0.1],
            "overall_ci_high": [0.7, 0.5, 0.3],
            "tied_with_best": [True, False, float("nan")],
            "diff_vs_best": [0.0, 0.2, 0.4],
            "diff_ci_low": [0.0, 0.1, 0.3],
            "diff_ci_high": [0.0, 0.3, 0.5],
            "pareto_front": [True, False, False],
        },
        index=pd.Index(["model_a", "model_b", "baseline_marginals"], name="model"),
    )
    text = build_evaluation_report(
        make_config(), make_dataset(), combined, {"ranking_summary": summary}
    )
    table = _section(text, "2. Ranking").split("| Pareto |")[1].split("\n\n")[0]
    rows = {
        line.split("|")[2].strip(): line.split("|")[-2].strip()
        for line in table.splitlines()
        if line.startswith("| ") and not line.startswith("| ---")
    }
    assert rows == {"model_a": "yes", "model_b": "no", "baseline_marginals": ""}


def _bootstrap_summary(combined):
    """A ranking summary with bootstrap columns, as evaluation saves it."""
    from synthdata.evaluation.combine import summarize_replicates

    models = sorted({name.split("__")[0] for name in combined.index})
    rng = np.random.default_rng(0)
    draws = {
        dim: pd.DataFrame({m: rng.normal(1.0 - 0.3 * i, 0.01, 200) for i, m in enumerate(models)})
        for dim in ("overall", "utility", "privacy")
    }
    return summarize_replicates(combined, draws=draws)


def test_report_rebuilt_from_disk_keeps_the_bootstrap_ranking(make_config, make_dataset):
    # synthdata-plot rebuilds the report without the in-memory summary. It
    # used to recompute Student-t intervals and Welch ties from the combined
    # table, so the rewritten report disagreed with ranking_summary.csv.
    cfg = make_config()
    dataset = make_dataset()
    combined = pd.DataFrame(index=["a", "a__rep1", "b", "b__rep1", "c", "c__rep1"])
    combined[("__all__", "overall", "rank")] = [1.0, 1.02, 0.7, 0.72, 0.4, 0.42]
    combined[("__all__", "utility", "rank")] = [1.0, 1.02, 0.7, 0.72, 0.4, 0.42]
    combined[("__all__", "privacy", "rank")] = [1.0, 1.02, 0.7, 0.72, 0.4, 0.42]
    combined.columns = pd.MultiIndex.from_tuples(combined.columns)
    summary = _bootstrap_summary(combined)
    eval_dir = Path(cfg.evaluation.output_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(eval_dir / "ranking_summary.csv")
    first = build_evaluation_report(cfg, dataset, combined, {"ranking_summary": summary})
    # What run_plots passes: the generation folder's datasets, no summary.
    rebuilt = build_evaluation_report(
        cfg, dataset, combined, {"selected_datasets": {"a": None, "stray": None}}
    )
    assert _section(rebuilt, "2. Ranking") == _section(first, "2. Ranking")
    assert "bootstrap draws" in _section(rebuilt, "2. Ranking")
    assert "Welch" not in _section(rebuilt, "2. Ranking")
    assert "behind best" in _section(rebuilt, "2. Ranking")
    assert "**Models evaluated (6)**" in rebuilt
    assert "stray" not in rebuilt

    # A summary of other models, or of other scores (an evaluation stopped
    # between writing the two files), is not this table's: recompute, as before.
    stale_scores = summary.assign(overall_mean=summary["overall_mean"] + 0.05)
    for other in (summary.rename(index={"c": "other"}), stale_scores):
        other.to_csv(eval_dir / "ranking_summary.csv")
        fallback = build_evaluation_report(cfg, dataset, combined, {})
        assert "Welch" in _section(fallback, "2. Ranking")


def test_report_says_which_primary_metrics_had_no_noise_model():
    from synthdata.evaluation.report import _noise_note

    kept = pd.DataFrame(
        {
            "metric": ["tstr_macro_auprc", "anonymeter_inference_risk", "corr_mat_diff", "other"],
            "noise_model": ["holdout resample", "attack sampling", "seed replicates only", "none"],
        }
    )
    text = "\n".join(_noise_note(kept))
    assert "`tstr_macro_auprc`: holdout resample" in text
    assert "`corr_mat_diff` has no noise model of its own" in text
    assert "`other` is the same number in every bootstrap draw" in text
    assert _noise_note(kept.drop(columns="noise_model")) == []
    assert _noise_note(kept.assign(noise_model=None)) == []
    off = "\n".join(_noise_note(kept.assign(noise_model="bootstrap off")))
    assert "bootstrap is off" in off and "Read with care" not in off


def test_split_table_pools_levels_under_the_minimum_cell_count(make_config, make_dataset):
    """report.md is a shareable file: it names no level that few rows hold."""
    cfg = make_config()
    dataset = make_dataset()
    split = pd.DataFrame(
        {
            "split": ["train"] * 5 + ["holdout"] * 4,
            "column": ["target", "target", "target", "target", "(all)"]
            + ["target", "target", "target", "(all)"],
            "level": ["common", "RARE_A", "RARE_B", "RARE_C", "3 patients"]
            + ["common", "RARE_A", "other", "2 patients"],
            "n_rows": [90, 4, 3, 3, 100, 40, 2, 8, 50],
            "share": [0.9, 0.04, 0.03, 0.03, 1.0, 0.8, 0.04, 0.16, 1.0],
        }
    )
    split.to_csv(Path(dataset.data_dir) / "split_report.csv", index=False)
    data = _section(
        build_evaluation_report(cfg, dataset, _combined_table(), {}), "7. Data and preparation"
    )
    assert "RARE" not in data
    assert "| train | target | common | 90 | 0.9 |" in data
    # Three levels pooled: together they reach the minimum, so their sum is shown.
    assert "| train | target | (3 level(s) under 5 rows) | 10 | 0.1 |" in data
    # One level pooled: its count stays banded.
    assert "| holdout | target | (1 level(s) under 5 rows) | <5 |  |" in data
    assert "| holdout | target | other | 8 | 0.16 |" in data
    # The total line is not a level and is never pooled.
    assert "| train | (all) | 3 patients | 100 | 1 |" in data

    cfg.disclosure.min_cell_count = 10
    strict = _section(
        build_evaluation_report(cfg, dataset, _combined_table(), {}), "7. Data and preparation"
    )
    assert "| holdout | target | (2 level(s) under 10 rows) | 10 | 0.2 |" in strict


def test_subgroups_under_the_minimum_count_are_not_named(make_config, make_dataset):
    cfg = make_config()
    combined = _combined_table()
    combined[("custom", "fairness", "subgroup_distance_mia_auc_gap")] = [0.2, 0.02]
    subgroups = pd.DataFrame(
        {
            "model": ["model_a", "model_a", "model_b", "model_b"],
            "column": ["sex"] * 4,
            "group": ["F", "M"] * 2,
            "n_train_patients": [40, 6] * 2,
            "n_test_patients": pd.array([12, 3] * 2, dtype="Int64"),
            "distance_mia_auc": [0.7, float("nan"), 0.51, float("nan")],
            "auc_se": [0.08, float("nan"), 0.09, float("nan")],
        }
    )
    extras = {"selected_datasets": {}, "privacy_result": {"subgroups": subgroups}}
    part = _section(build_evaluation_report(cfg, make_dataset(), combined, extras), "6. Fairness")
    assert "sex = F 40/12" in part and "sex = M" not in part


def test_file_index_gives_every_file_its_tier(make_config, make_dataset):
    cfg = make_config()
    dataset = make_dataset()
    eval_dir = Path(cfg.evaluation.output_dir)
    eval_dir.mkdir(parents=True)
    (eval_dir / "tstr_holdout.csv").write_text("model\n")
    generation = Path(cfg.generation.output_dir)
    (generation / "released").mkdir(parents=True)
    (generation / "model_a.csv").write_text("a\n")
    (generation / "released" / "model_a.csv").write_text("a\n")
    (Path(dataset.data_dir) / "train.csv").write_text("a\n")
    (Path(dataset.data_dir) / "split_report.csv").write_text("split\n")
    (imputation_output_dir(cfg) / "data_readiness_levels.csv").write_text("check\n")
    index = _section(build_evaluation_report(cfg, dataset, _combined_table(), {}), "8. File index")
    assert "| File | Tier | What it holds |" in index
    for tier in ("real-rows", "synthetic-rows", "real-detail", "aggregate", "no-data"):
        assert f"| `{tier}` |" in index  # the legend
    assert "| [tstr_holdout.csv](tstr_holdout.csv) | `aggregate` |" in index
    assert re.search(r"\| \[model_a.csv\]\([^)]+\) \| `synthetic-rows` \|", index)
    assert re.search(r"\| \[released\]\([^)]+\) \| `synthetic-rows` \|", index)
    assert re.search(r"\| \[train.csv\]\([^)]+\) \| `real-rows` \|", index)
    assert re.search(r"\| \[split_report.csv\]\([^)]+\) \| `real-detail` \|", index)
    assert re.search(r"\| \[data_readiness_levels.csv\]\([^)]+\) \| `real-detail` \|", index)


def test_header_names_datasets_off_the_reference_size_and_not_generated_here():
    from synthdata.evaluation import sizes
    from synthdata.evaluation.report import _off_size_text, _origin_lines

    table = pd.DataFrame(
        [
            ["ctgan__rep1", sizes.GENERATED, 100, 100, 100, ""],
            ["ensemble__rep1", sizes.EXTERNAL, 400, 100, 100, sizes.NOTE_SUBSAMPLED],
            ["ensemble__rep2", sizes.EXTERNAL, 400, 100, 100, sizes.NOTE_SUBSAMPLED],
            ["small__rep1", sizes.EXTERNAL, 60, 60, 100, sizes.NOTE_SMALLER],
        ],
        columns=sizes.COLUMNS,
    )
    text = _off_size_text(table)
    assert "`ensemble__rep1` 400 (scored on 100)" in text
    assert "`small__rep1` 60 (scored as supplied)" in text
    assert "ctgan" not in text
    (line,) = _origin_lines(table)
    assert "`ensemble`, `small`" in line and "cannot check" in line

    table["source"] = sizes.UNRECORDED
    (line,) = _origin_lines(table)
    assert "no verified `generation_record.json`" in line and "4 CSV(s)" in line

    table["source"] = sizes.GENERATED
    assert _origin_lines(table) == []
    assert _off_size_text(table.head(1)) == "" and _off_size_text(None) == ""


def test_datasets_left_out_of_the_ranking_get_their_own_labelled_table():
    from synthdata.evaluation import sizes
    from synthdata.evaluation.report import _unranked_lines

    columns = pd.MultiIndex.from_tuples(
        [("custom", "utility", "tstr_macro_auprc"), ("__all__", "overall", "rank")]
    )
    unranked = pd.DataFrame(
        [[0.4, 0.5], [0.5, 0.7]], index=["small__rep1", "small__rep2"], columns=columns
    )
    table = pd.DataFrame(
        [
            ["small__rep1", sizes.EXTERNAL, 60, 60, 100, sizes.NOTE_SMALLER],
            ["small__rep2", sizes.EXTERNAL, 70, 70, 100, sizes.NOTE_SMALLER],
        ],
        columns=sizes.COLUMNS,
    )
    text = "\n".join(_unranked_lines(unranked, table))
    assert "### Scored but not ranked" in text and "not comparable" in text
    assert "| small | 2 | 60 to 70 | 100 | 0.600 |" in text
    assert _unranked_lines(None, table) == [] and _unranked_lines(unranked.head(0), table) == []


def test_detail_is_folded_and_headings_stay_outside(make_config, make_dataset):
    tstr = pd.DataFrame(
        {
            name: [0.5, 0.6]
            for name in ("tstr_macro_auprc", "tstr_macro_f1", "f1_rare", "tsts_kappa")
        },
        index=pd.Index(["model_a", "model_b"], name="model"),
    )
    text = build_evaluation_report(
        make_config(), make_dataset(), _combined_table(), {"tstr_table": tstr}
    )
    depth, visible = 0, []
    for line in text.splitlines():
        if line in ("<details>", "</details>"):
            depth += 1 if line == "<details>" else -1
            assert depth in (0, 1)  # balanced, never nested
            continue
        if depth:
            assert not line.startswith("#")  # a folded heading would break anchors
        else:
            visible.append(line)
    assert depth == 0
    shown = "\n".join(visible)
    # The main TSTR scores are in view; the other columns are folded, not dropped.
    assert "tstr_macro_auprc" in shown and "tsts_kappa" not in shown
    assert "tsts_kappa" in text
    assert "Recommended model: `model_a`" in shown


def test_check_warnings_are_grouped_and_their_values_kept(make_config, make_dataset):
    checks = pd.DataFrame(
        {
            "check": ["columns_match", "columns_match"],
            "model": ["model_a", "model_b"],
            "status": ["warn", "warn"],
            "value": [3.0, 4.0],
            "limit": [0.0, 0.0],
            "detail": ["", ""],
        }
    )
    # Two seeds, so no other warning: the checks alone must open "Read with care".
    combined = _combined_table()
    combined = pd.concat([combined, combined.set_axis([f"{m}__rep2" for m in combined.index])])
    from synthdata.evaluation.combine import summarize_replicates

    extras = {"checks": checks, "ranking_summary": summarize_replicates(combined)}
    text = build_evaluation_report(make_config(), make_dataset(), combined, extras)
    assert "Single seed" not in text
    assert "**Read with care**" in text
    glance = _section(text, "1. At a glance")
    assert "- Check `columns_match` warns on `model_a`, `model_b`." in glance
    assert "`columns_match` on `model_b`: 4 (limit 0)." in glance


def test_notes_on_which_datasets_to_trust_stay_in_view(make_config, make_dataset):
    """The recommended dataset can be one the pipeline cannot vouch for, so what
    says so must not sit in the collapsed run details."""
    from synthdata.evaluation import sizes

    table = pd.DataFrame(
        {
            "model": ["model_a", "model_b"],
            "source": [sizes.EXTERNAL, sizes.UNRECORDED],
            "rows_supplied": [150, 100],
            "rows_scored": [100, 100],
            "reference_rows": [100, 100],
        }
    )
    extras = {"dataset_sizes": table}
    text = build_evaluation_report(make_config(), make_dataset(), _combined_table(), extras)
    glance = _section(text, "1. At a glance")
    visible = re.sub(r"<details>.*?</details>", "", glance, flags=re.S)
    assert "Recommended model: `model_a`" in visible
    assert "**Made outside this experiment**" in visible
    assert "**No generation record**" in visible
    assert "**Supplied with another number of rows**: `model_a` 150 (scored on 100)." in visible
    assert "**Seed**" not in visible and "**Seed**" in glance  # the run details are folded
