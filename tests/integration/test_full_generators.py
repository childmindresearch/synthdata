"""Full-generator end-to-end run, for a GPU workstation (``-m slow``).

Enables every SynthCity plugin plus TabPFN and TabPFGen on the clinic fixture
with HPO on. Needs the ``tabpfn`` extra and TabPFN model access (a TabPFN
token in the repository's ``.env``). Not run in CI:

    uv run --with catboost==1.2.10 pytest tests/integration/test_full_generators.py -m slow

Fourteen generators with three search trials each on 140 train rows do not
all come out whole, and the pipeline is built to say so instead of stopping:
a class a model never makes stays short (``generation.match_class_prior``),
and a search without a passing trial gives no tuned model. The tests
therefore do not ask for 26 perfect datasets. They ask that every generator
ran, that every shortfall is recorded where the manual says it is, and that
everything that was scored has the metrics the pipeline reports today.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthdata.evaluation.catalog import METRIC_TYPES
from synthdata.evaluation.primary import PARETO_DIMS
from synthdata.generation.hpo import default_best_params_path, untuned_fallbacks

from .conftest import new_run, run_full_pipeline
from .test_pipeline_end_to_end import BOUNDED_METRICS

pytestmark = [pytest.mark.integration, pytest.mark.slow]

SYNTHCITY = ["ctgan", "tvae", "adsgan", "bayesian_network", "pategan", "rtvae", "ddpm", "arf"]
TABPFN = [
    "tabpfn_standard_raw",
    "tabpfn_custom_raw",
    "tabpfn_standard_imputed",
    "tabpfn_custom_imputed",
]
TABPFGEN = ["tabpfgen_standard", "tabpfgen_custom"]
UNTUNED = [*SYNTHCITY, *TABPFN, *TABPFGEN]
#: Models with a search; TabPFN's unsupervised generator has none.
SEARCHED = [*SYNTHCITY, *TABPFGEN]
BASELINES = ["baseline_marginals__rep1", "baseline_train_copy__rep1"]

OVERRIDES = {
    "device": "auto",
    "imputation": {"device": "auto", "refidiff": {"denoiser": "auto"}},
    "generation": {
        "synthcity": {"names": SYNTHCITY},
        "tabpfn": {
            "enabled": True,
            "variants": ["standard", "custom"],
            "data_variants": ["raw", "imputed"],
        },
        "tabpfgen": {
            "enabled": True,
            "variants": ["standard", "custom"],
            "standard_params": {},
            "custom_params": {"n_sgld_steps": 200, "sgld_noise_scale": 0.1},
        },
        "hpo": {
            "n_trials": 3,
            "epoch_ranges": {name: [10, 50, 10] for name in ("ctgan", "tvae", "adsgan", "rtvae")}
            | {"pategan": [1, 5, 1], "tabpfgen_standard": [100, 200, 100]}
            | {"tabpfgen_custom": [100, 200, 100]},
            "final_n_iter_override": 50,
        },
    },
    "evaluation": {
        "save_per_model_syntheval_plots": True,
    },
    "compute": {"workers": "auto", "max_workers": 4},
}


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    pytest.importorskip("catboost", reason="RefiDiff imputation needs catboost")
    pytest.importorskip("tabpfn", reason="needs the tabpfn extra: uv sync --extra tabpfn")
    pytest.importorskip("tabpfgen", reason="needs the tabpfn extra: uv sync --extra tabpfn")
    return run_full_pipeline(new_run(tmp_path_factory, "full", overrides=OVERRIDES))


def _datasets(models) -> list[str]:
    return sorted(f"{m}__rep1" for m in models)


def _without_passing_trial(run) -> set[str]:
    """``<model>_hpo`` names whose search had no trial that passed the screens.

    Such a tuned model is left out of the evaluation and named in the report
    (``hpo.untuned_fallbacks``).
    """
    return set(untuned_fallbacks(default_best_params_path(run.generation_dir)))


def _evaluated(run) -> list[str]:
    tuned = {f"{m}_hpo" for m in SEARCHED} - _without_passing_trial(run)
    return _datasets([*UNTUNED, *tuned])


def _checks(run) -> pd.DataFrame:
    return pd.read_csv(run.evaluation_dir / "checks.csv")


def test_every_generator_produced_valid_output(full_run):
    synthetic = full_run.synthetic()
    tuned = {f"{m}_hpo" for m in SEARCHED}
    # Every untuned model, and a tuned one for every search with a passing trial.
    assert set(_evaluated(full_run)) <= set(synthetic)
    assert set(synthetic) <= set(_datasets([*UNTUNED, *tuned]))
    n_samples = full_run.cfg.generation.n_samples
    sampling = pd.read_csv(full_run.generation_dir / "diagnostics" / "class_sampling.csv")
    assert set(sampling["model"]) == set(synthetic)
    assert (sampling["filled"] <= sampling["quota"]).all()
    assert sampling.groupby("model")["quota"].sum().eq(n_samples).all()
    filled = sampling.groupby("model")["filled"].sum()
    for name, frame in synthetic.items():
        assert not frame.isna().any().any(), name
        # Rows are never repeated to fill a class: a dataset holds what the
        # class quotas could be filled with, and the diagnostics say how much.
        assert len(frame) == filled[name], name
        counts = frame["target"].astype(str).value_counts()
        rows = sampling[sampling["model"] == name]
        for label, kept in zip(rows["class"].astype(str), rows["filled"], strict=True):
            assert counts.get(label, 0) == kept, (name, label)
    # The run must not be one where the generators failed wholesale.
    whole = [name for name, frame in synthetic.items() if len(frame) == n_samples]
    assert len(whole) >= len(synthetic) // 2, sorted(set(synthetic) - set(whole))


def test_every_shortfall_is_flagged_in_the_evaluation(full_run):
    synthetic = full_run.synthetic()
    evaluated = _evaluated(full_run)
    n_samples = full_run.cfg.generation.n_samples
    short = {name for name in evaluated if len(synthetic[name]) < n_samples}
    one_class = {name for name in evaluated if synthetic[name]["target"].nunique() < 2}
    checks = _checks(full_run)

    def warned(check):
        rows = checks[(checks["check"] == check) & (checks["status"] != "pass")]
        return set(rows["model"]) - set(BASELINES)

    assert warned("rows_match_reference") == short
    assert warned("screen_missing_classes") == one_class
    sizes = pd.read_csv(full_run.evaluation_dir / "dataset_sizes.csv", index_col="model")
    for name in evaluated:
        assert sizes.loc[name, "rows_supplied"] == len(synthetic[name]), name
        assert sizes.loc[name, "reference_rows"] == n_samples, name
        assert pd.notna(sizes.loc[name, "note"]) == (name in short), name
    # A search without a passing trial is named in the report, not passed over.
    report = full_run.report_path.read_text()
    for name in sorted(_without_passing_trial(full_run)):
        assert f"`{name}`" in report.split("No HPO trial passed the screens")[0], name


def test_every_generator_was_evaluated(full_run):
    combined = full_run.combined()
    evaluated = _evaluated(full_run)
    assert sorted(combined.index) == sorted([*evaluated, *BASELINES])
    assert not [c for c in combined.columns if combined[c].isna().all()]
    # The Pareto dimensions are always ranked; fairness only when its metrics
    # separate the two baselines beyond noise, which this small fixture need not give.
    dims = [*PARETO_DIMS, "overall"]
    assert set(PARETO_DIMS) | {"fairness"} == set(METRIC_TYPES)
    if ("__all__", "fairness", "rank") in combined.columns:
        dims.append("fairness")
    for dim in dims:
        assert np.isfinite(combined[("__all__", dim, "rank")].astype(float)).all(), dim
    summary = pd.read_csv(full_run.evaluation_dir / "ranking_summary.csv", index_col=0)
    models = {name.removesuffix("__rep1") for name in [*evaluated, *BASELINES]}
    assert set(summary.index) == models
    cards = {p.stem for p in (full_run.evaluation_dir / "model_cards").glob("*.md")}
    assert cards == {name.removesuffix("__rep1") for name in evaluated}


@pytest.mark.parametrize("column", sorted(BOUNDED_METRICS), ids=lambda c: c[2])
def test_current_metrics_are_reported_for_every_generator(full_run, column):
    # The same list the CPU tier checks on two generators (BOUNDED_METRICS):
    # one entry per metric family the pipeline reports today.
    combined = full_run.combined()
    assert column in combined.columns
    low, high = BOUNDED_METRICS[column]
    values = combined[column].astype(float)
    assert np.isfinite(values).all(), values[~np.isfinite(values)].index.tolist()
    assert ((values >= low) & (values <= high)).all(), values.to_dict()


def test_per_dataset_tables_cover_every_generator(full_run):
    folder = full_run.evaluation_dir
    scored = {*_evaluated(full_run), *BASELINES}
    tstr = pd.read_csv(folder / "tstr_holdout.csv", index_col=0)
    gaps = pd.read_csv(folder / "fairness_gaps.csv", index_col=0)
    attacks = pd.read_csv(folder / "privacy_attacks.csv")
    assert set(tstr.index) == scored
    assert set(gaps.index) == scored
    assert set(attacks["model"]) == scored
    for model, rows in attacks.groupby("model"):
        assert set(rows["attack"]) == {"singling_out", "linkability", "inference"}, model
    primary = pd.read_csv(folder / "primary_metrics.csv")
    kept = primary[primary["dropped"].isna()]
    assert set(PARETO_DIMS) <= set(kept["type"])
    assert kept.groupby("metric")["model"].nunique().eq(len(scored)).all()
    assert kept["noise_model"].notna().all()


def test_ranking_and_importance_agreement_cover_every_generator(full_run):
    folder = full_run.evaluation_dir
    synthetic = full_run.synthetic()
    scored = {*_evaluated(full_run), *BASELINES}
    # A dataset with one class cannot be split and scored on itself, and gives
    # no ranking of the panel to compare; it is listed, with empty values.
    one_class = {n for n in _evaluated(full_run) if synthetic[n]["target"].nunique() < 2}
    agreement = pd.read_csv(folder / "ranking_agreement.csv")
    models = pd.read_csv(folder / "ranking_agreement_models.csv")
    assert scored <= set(agreement["dataset"])
    assert scored | {"real_train"} <= set(models["dataset"])
    assert models["panel_model"].nunique() == 16
    assert models["error"].isna().all(), models.dropna(subset=["error"])
    usable = agreement[~agreement["dataset"].isin(one_class)]
    assert usable["kendall_tau"].abs().le(1).all()
    assert (
        usable[usable["dataset"].isin(scored)]
        .groupby("dataset")["comparison"]
        .nunique()
        .eq(2)
        .all()
    )
    assert agreement.loc[agreement["dataset"].isin(one_class), "kendall_tau"].isna().all()
    importance = pd.read_csv(folder / "feature_importance_agreement.csv")
    assert scored - one_class <= set(importance["dataset"])
    assert not one_class & set(importance["dataset"])
    assert importance["rank_biased_overlap"].between(0, 1).all()
    # The consensus, the single-model mean and the 16 panel models.
    assert importance.groupby("dataset")["scope"].nunique().eq(18).all()
    names = set(_checks(full_run)["check"])
    assert {
        "ranking_agreement_copy_at_ceiling",
        "ranking_agreement_marginals_below_ceiling",
        "feature_importance_copy_at_ceiling",
        "feature_importance_marginals_below_ceiling",
    } <= names
    # Reported, never ranked.
    columns = [str(c[-1]) for c in full_run.combined().columns]
    assert not any("kendall" in c or "ranking_agreement" in c or "overlap" in c for c in columns)
