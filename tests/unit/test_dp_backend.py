"""AIM and MST in the pipeline (synthdata.generation.dp_backend), with the mechanism mocked.

The real mechanisms run in envs/opendp (tests/integration/test_sidecar_generators.py
and tests/reference). Here the subprocess is replaced by a stand-in that draws
every column on its own from the codes it is given (or, like OpenDP, from
all of a column's values and its "missing" cell), which is enough to check
what goes in, what comes out and what the pipeline does with it.
"""

import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthdata import layout
from synthdata.config import load_config
from synthdata.data import load_dataset, remask_synthetic
from synthdata.generation import dp_backend, dp_domain, record, sidecar
from synthdata.generation.pipeline import (
    PRIVACY_RECORD_SUFFIX,
    generation_units,
    needs_imputed_data,
    run_generation,
)
from synthdata.generation.registry import restrict_to
from tests.integration.conftest import render_config


@pytest.fixture
def clinic(tmp_path):
    """The fixture dataset, loaded for real, with only the DP generators on."""
    overrides = {
        "generation": {
            "synthcity": {"enabled": False},
            "hpo": {"enabled": False},
            "dp": {"enabled": True, "mechanisms": ["mst", "aim"], "epsilons": [1.0, 0.5]},
        },
        "compute": {"workers": 1, "max_workers": 1},
    }
    cfg = load_config(render_config(tmp_path, overrides))
    cfg.generation.output_dir = str(tmp_path / "output" / "generation")
    return cfg, load_dataset(cfg)


@pytest.fixture
def fake_runner(mocker):
    """Replace the subprocess; ``calls`` holds what each call was given."""
    calls = []

    def run(env_dir, runner, train_df, spec, model, scratch_dir=None, report_name=None):
        calls.append({"train": train_df.copy(), "spec": spec, "scratch_dir": scratch_dir})
        rng = np.random.default_rng(spec["seed"])
        total = len(train_df) - 3  # stands for the model's noisy row count
        parts = []
        for which, rows in enumerate((total, spec["n_scored"])):
            part = pd.DataFrame(
                {
                    c: rng.integers(0, spec["domain"][c] + 1, rows)
                    if rng.random() < 0.5
                    else rng.choice(train_df[c].to_numpy(), rows)
                    for c in train_df.columns
                }
            )
            part[dp_backend.SET_COLUMN] = which
            parts.append(part)
        out = pd.concat(parts, ignore_index=True)
        out.attrs["report"] = {"model_total": float(total), "epsilon_row": spec["epsilon"]}
        return out

    mocker.patch.object(sidecar, "run_in_env", side_effect=run)
    return calls


def test_dp_models_are_named_by_mechanism_and_budget(clinic):
    cfg, _ = clinic
    gen = cfg.generation

    assert gen.dp.model_names() == ["mst_eps1", "mst_eps0p5", "aim_eps1", "aim_eps0p5"]
    assert generation_units(gen)[-4:] == gen.dp.model_names()
    # They fit on the split before imputation.
    assert not needs_imputed_data(gen)

    restrict_to(gen, "aim_eps0p5")
    assert (gen.dp.mechanisms, gen.dp.epsilons) == (["aim"], [0.5])
    assert generation_units(gen) == ["aim_eps0p5"]


def test_a_changed_budget_setting_makes_the_cached_set_stale(clinic):
    cfg, _ = clinic
    before = record.unit_settings(cfg, "mst_eps1")
    cfg.generation.dp.aim_params = {"max_size": 1}
    assert record.unit_settings(cfg, "mst_eps1") == before
    assert record.unit_settings(cfg, "aim_eps1")["model"]["params"] == {
        "oneway_split": 0.05625,
        "measure_split": 0.9,
        "queries": 2,
        "max_size": 1,
    }
    assert record.unit_settings(cfg, "aim_eps1") != record.unit_settings(cfg, "aim_eps0p5")
    cfg.generation.dp.max_rows_per_patient = 2
    assert record.unit_settings(cfg, "mst_eps1") != before


def test_model_frame_holds_every_original_column_once(clinic):
    cfg, dataset = clinic
    frame = dp_backend.model_frame(dataset)

    flags = set(dataset.missing_indicator_columns) | set(dataset.missing_block_columns)
    assert flags and not flags & set(frame.columns)
    assert set(frame.columns) == set(dataset.train_df.columns) - flags
    assert frame.index.equals(dataset.train_df.index)
    # Before imputation: the missing values are still there.
    assert frame.isna().any().any()


def test_bound_contributions_keeps_at_most_k_rows_of_a_patient(clinic):
    _, dataset = clinic
    frame = dp_backend.model_frame(dataset)
    ids = dataset.patient_ids.loc[frame.index]
    assert ids.value_counts().max() == 2

    one = dp_backend.bound_contributions(frame, dataset.patient_ids, 1, seed=0)
    two = dp_backend.bound_contributions(frame, dataset.patient_ids, 2, seed=0)

    assert ids.loc[one.index].value_counts().max() == 1
    assert ids.loc[one.index].nunique() == ids.nunique()
    assert len(two) == len(frame)
    # The same seed keeps the same rows; without one patient, one row fewer.
    again = dp_backend.bound_contributions(frame, dataset.patient_ids, 1, seed=0)
    assert again.index.equals(one.index)
    without = frame.loc[ids != ids.iloc[0]]
    assert len(dp_backend.bound_contributions(without, dataset.patient_ids, 1, seed=0)) == (
        len(one) - 1
    )


def test_generate_dp_hands_over_codes_and_returns_both_sets(clinic, fake_runner):
    cfg, dataset = clinic
    cfg.generation.dp.max_rows_per_patient = 1

    scored, release, report = dp_backend.generate_dp(
        cfg, dataset, "mst", 1.0, 120, seed=7, scratch_dir="scratch"
    )

    call = fake_runner[0]
    # Integer codes inside the public domain, no column names, one row per patient.
    train = call["train"]
    assert list(train.columns) == [str(i) for i in range(train.shape[1])]
    assert all(pd.api.types.is_integer_dtype(t) for t in train.dtypes)
    # A column's values are 0 .. n-1 and n stands for a missing value.
    assert (train.max() <= pd.Series(call["spec"]["domain"])).all()
    assert call["spec"]["params"] == {"oneway_split": 1 / 3, "measure_split": 0.5}
    assert len(train) == dataset.n_patients["train"]
    assert call["spec"]["rows_per_unit"] == 1 and call["spec"]["epsilon"] == 1.0
    assert call["scratch_dir"] == "scratch"

    # The scored set: train's columns, complete, flags consistent with the release rule.
    assert list(scored.columns) == list(dataset.train_df.columns)
    assert len(scored) == 120 and not scored.isna().any().any()
    for flag in dataset.missing_indicator_columns:
        assert set(scored[flag].unique()) <= {0, 1}
    # The release: original columns only, missing values kept, the model's row count.
    assert len(release) == len(train) - 3
    assert not set(dataset.missing_indicator_columns) & set(release.columns)
    assert release.isna().any().any()
    # Columns the schema declares complete stay complete, whatever the model sampled.
    assert not release[["AGE", "LAB_B"]].isna().any().any()
    assert report["release_cells_redrawn"] > 0
    assert set(release["SEX"].dropna()) <= {"F", "M"}
    assert release["BMI"].dropna().between(10, 40).all()
    assert report["end_to_end_guarantee"] and report["privacy_unit"] == "patient"
    assert report["release_rows"] == len(release)


def test_scored_flags_mark_exactly_the_cells_that_were_missing(clinic):
    _, dataset = clinic
    frame = dp_backend.model_frame(dataset).reset_index(drop=True)
    domain = dp_domain.data_domain(frame, dataset.variable_schema, n_bins=8)

    scored = dp_backend.scored_frame(frame, dataset, domain, seed=0)

    # Re-masking the scored set by its flags gives back the missing pattern.
    remasked = remask_synthetic(
        scored, dataset.missing_indicator_columns, dataset.missing_block_columns
    )
    flagged = list(dataset.missing_indicator_columns.values())
    pd.testing.assert_frame_equal(remasked[flagged].isna(), frame[flagged].isna())
    assert not scored.isna().any().any()


def test_data_domain_and_row_unit_are_recorded_as_caveats(clinic, fake_runner):
    cfg, dataset = clinic
    cfg.generation.dp.domain = "data"
    cfg.generation.dp.privacy_unit = "row"

    _, _, report = dp_backend.generate_dp(cfg, dataset, "aim", 1.0, 50, seed=7)

    assert len(fake_runner[0]["train"]) == len(dataset.train_df)
    assert report["end_to_end_guarantee"] is False
    assert "read from the private rows" in " ".join(report["caveats"])
    # A per-row unit is a weaker statement, not a broken one: a note.
    assert "per row" in " ".join(report["notes"])


@pytest.mark.parametrize(
    "setting",
    [
        {"remap_binary_one_two": True},
        {"outlier_zscore_threshold": 4.0, "outlier_columns": ["BMI"]},
    ],
)
def test_preprocessing_that_reads_across_rows_clears_the_guarantee_flag(
    clinic, fake_runner, setting
):
    cfg, dataset = clinic
    _, _, clean = dp_backend.generate_dp(cfg, dataset, "mst", 1.0, 50, seed=7)
    assert clean["end_to_end_guarantee"] is True and clean["caveats"] == []

    for key, value in setting.items():
        setattr(cfg.data, key, value)
    _, _, report = dp_backend.generate_dp(cfg, dataset, "mst", 1.0, 50, seed=7)

    assert report["end_to_end_guarantee"] is False and len(report["caveats"]) == 1


def test_a_patients_kept_rows_do_not_depend_on_other_patients():
    # The noise is scaled to "one patient changes at most k rows": taking a
    # patient out must leave every other patient's kept rows as they were.
    ids = pd.Series(np.repeat(np.arange(10), 4))
    frame = pd.DataFrame({"x": np.arange(40)})

    kept = dp_backend.bound_contributions(frame, ids, 1, seed=0)
    assert len(kept) == 10
    for gone in range(10):
        rest = frame.loc[ids != gone]
        without = dp_backend.bound_contributions(rest, ids, 1, seed=0)
        assert set(kept.index) - set(without.index) == set(kept.index[ids[kept.index] == gone])
        assert set(without.index) <= set(kept.index)
    # Not always a patient's first row, and another seed picks other rows.
    assert (kept.index % 4 != 0).any()
    assert set(dp_backend.bound_contributions(frame, ids, 1, seed=1).index) != set(kept.index)


def test_numbers_written_as_text_in_the_config_are_read_as_numbers(tmp_path):
    # YAML reads 1e-9 (no dot) as text.
    overrides = {"generation": {"dp": {"enabled": True, "delta": "1e-9", "epsilons": ["2"]}}}
    cfg = load_config(render_config(tmp_path, overrides))
    assert cfg.generation.dp.delta == 1e-9 and cfg.generation.dp.epsilons == [2.0]


def test_an_incomplete_domain_stops_the_run_before_any_fit(clinic, fake_runner, tmp_path):
    cfg, dataset = clinic
    schema = pd.read_csv(cfg.data.variable_schema_path, dtype=str, keep_default_na=False)
    schema.loc[schema["column"] == "BMI", ["min", "max"]] = ""
    partial = tmp_path / "domain.csv"
    schema.to_csv(partial, index=False)
    cfg.generation.dp.domain_path = str(partial)

    with pytest.raises(dp_domain.DomainError, match="BMI: continuous, needs min and max"):
        run_generation(cfg, dataset)
    assert fake_runner == []


def test_a_domain_file_of_its_own_is_fingerprinted_by_content(clinic, tmp_path):
    cfg, _ = clinic
    in_schema = record.unit_settings(cfg, "mst_eps1")
    own = tmp_path / "domain.csv"
    own.write_bytes(Path(cfg.data.variable_schema_path).read_bytes())
    cfg.generation.dp.domain_path = str(own)
    first = record.unit_settings(cfg, "mst_eps1")
    assert first != in_schema and "domain_path" not in first["model"]

    own.write_text(own.read_text().replace("18,79", "18,90"))
    assert record.unit_settings(cfg, "mst_eps1") != first


def test_pipeline_writes_scored_set_release_and_privacy_record(clinic, fake_runner, mocker):
    cfg, dataset = clinic
    cfg.generation.dp.mechanisms, cfg.generation.dp.epsilons = ["mst"], [1.0]
    quota = mocker.patch("synthdata.generation.pipeline.class_quota.sample_to_quota")
    fmt = mocker.patch("synthdata.generation.pipeline.numeric_format.apply_format")

    result = run_generation(cfg, dataset)

    out = Path(cfg.generation.output_dir)
    assert list(result) == ["mst_eps1__rep1"]
    scored = pd.read_csv(out / "mst_eps1__rep1.csv")
    assert len(scored) == cfg.generation.n_samples
    released_dir = layout.released_dir(out)
    release = pd.read_csv(released_dir / "mst_eps1__rep1.csv")
    privacy = json.loads((released_dir / f"mst_eps1__rep1{PRIVACY_RECORD_SUFFIX}").read_text())
    assert len(release) == privacy["release_rows"] == privacy["model_total"]
    assert privacy["epsilon"] == 1.0 and privacy["mechanism"] == "mst"
    # Nothing read from the real rows touches the output: no class quotas
    # (the real class counts), no numeric format learned from train.
    quota.assert_not_called()
    fmt.assert_not_called()
    assert not (out / "diagnostics" / "class_sampling.csv").exists()

    # A second run reads the scored set from cache and fits nothing.
    fake_runner.clear()
    run_generation(cfg, dataset)
    assert fake_runner == []


def test_the_release_has_the_labels_of_ordinal_columns(clinic, fake_runner, tmp_path):
    """Also one written with codes by an earlier version, which cannot be drawn again."""
    cfg, _ = clinic
    labels = ["none", "mild", "moderate", "severe"]
    source = pd.read_csv(cfg.data.path)
    source["SEVERITY"] = source["SEVERITY"].map(dict(enumerate(labels)))
    source.to_csv(tmp_path / "labelled.csv", index=False)
    schema = pd.read_csv(cfg.data.variable_schema_path, dtype=str, keep_default_na=False)
    schema.loc[schema["column"] == "SEVERITY", "ordinal_order"] = json.dumps(labels)
    schema.to_csv(tmp_path / "labelled_schema.csv", index=False)
    cfg.data.path = str(tmp_path / "labelled.csv")
    cfg.data.variable_schema_path = str(tmp_path / "labelled_schema.csv")
    cfg.generation.dp.mechanisms, cfg.generation.dp.epsilons = ["mst"], [1.0]
    dataset = load_dataset(cfg)
    run_generation(cfg, dataset)

    out = Path(cfg.generation.output_dir)
    released = layout.released_dir(out) / "mst_eps1__rep1.csv"
    first = released.read_bytes()
    # "none" is a label here; read as text so pandas keeps it.
    release = pd.read_csv(released, dtype=str, keep_default_na=False)
    assert set(release["SEVERITY"]) <= {*labels, ""} and len(set(release["SEVERITY"])) > 2
    assert set(pd.read_csv(out / "mst_eps1__rep1.csv")["SEVERITY"]) <= {0, 1, 2, 3}

    codes = {label: str(code) for code, label in enumerate(labels)}
    release["SEVERITY"] = release["SEVERITY"].replace(codes)
    release.to_csv(released, index=False)
    stored = record.read_record(out)
    del stored["datasets"]["mst_eps1__rep1"]["released_labels"]
    record.record_path(out).write_text(json.dumps(stored))
    fake_runner.clear()
    run_generation(cfg, dataset)
    assert released.read_bytes() == first and fake_runner == []


def test_missing_codes_of_complete_columns_are_redrawn_from_the_sample():
    domain = {
        "a": dp_domain.ColumnDomain("a", "levels", levels=["x", "y", "z"], nullable=False),
        "b": dp_domain.ColumnDomain("b", "levels", levels=["x", "y"], nullable=True),
        "c": dp_domain.ColumnDomain("c", "levels", levels=["x", "y"], nullable=False),
    }
    codes = pd.DataFrame({"a": [3, 1, 1, 3, 2], "b": [2, 0, 2, 1, 0], "c": [2, 2, 2, 2, 2]})

    out, count = dp_backend.redraw_undeclared_missing(codes, domain, seed=0)

    assert count == 2 + 5
    assert set(out["a"]) <= {1, 2} and list(out["a"][[1, 2, 4]]) == [1, 1, 2]
    # A column that may hold missing values is left as sampled.
    assert list(out["b"]) == list(codes["b"])
    assert list(out["c"]) == [0] * 5


def test_unknown_mechanism_arguments_are_refused(clinic):
    cfg, _ = clinic
    cfg.generation.dp.aim_params = {"max_model_size": 1}
    with pytest.raises(ValueError, match="aim_params"):
        cfg.generation.dp.validate()


def _several_rows_per_patient(rng, n_patients=400):
    """Patients with 1 to 4 rows whose class depends on how many rows they have."""
    counts = rng.integers(1, 5, n_patients)
    ids = pd.Series(np.repeat(np.arange(n_patients), counts))
    target = (rng.random(len(ids)) < np.repeat(counts, counts) / 5).astype(int)
    frame = pd.DataFrame({"x": rng.normal(size=len(ids)), "target": target})
    # Row labels that are not 0..n-1 and rows not grouped by patient, as after a split.
    order = rng.permutation(len(frame))
    frame, ids = frame.iloc[order], ids.iloc[order]
    return frame.set_axis(frame.index + 1000), ids.set_axis(ids.index + 1000)


@pytest.mark.parametrize("max_rows", [1, 2])
def test_learned_class_shares_are_the_average_of_the_rows_actually_kept(clinic, max_rows):
    cfg, _ = clinic
    cfg.generation.dp.max_rows_per_patient = max_rows
    frame, ids = _several_rows_per_patient(np.random.default_rng(0))
    dataset = types.SimpleNamespace(
        train_df=frame, patient_ids=ids, target_column="target", target_is_categorical=True
    )

    learned = dp_backend.learned_population(cfg, dataset)

    kept = [dp_backend.bound_contributions(frame, ids, max_rows, seed) for seed in range(200)]
    assert {len(k) for k in kept} == {learned.rows_used}
    simulated = np.mean([k["target"].mean() for k in kept])
    assert learned.class_shares[1] == pytest.approx(simulated, abs=0.003)
    assert learned.class_shares.sum() == pytest.approx(1)
    # The case is a real one: the train split's own share is well away from it.
    assert learned.class_share_gap == pytest.approx(
        abs(learned.class_shares[1] - frame["target"].mean())
    )
    assert learned.class_share_gap > 0.02
    assert learned.rows_total == len(frame)


def test_no_learned_population_when_the_dp_models_use_every_row(clinic):
    cfg, _ = clinic
    frame, ids = _several_rows_per_patient(np.random.default_rng(0))
    dataset = types.SimpleNamespace(
        train_df=frame, patient_ids=ids, target_column="target", target_is_categorical=True
    )
    dp = cfg.generation.dp

    dp.max_rows_per_patient = 4  # no patient has more
    assert dp_backend.learned_population(cfg, dataset) is None
    dp.max_rows_per_patient = 1
    assert dp_backend.learned_population(cfg, dataset) is not None
    dp.privacy_unit = "row"
    assert dp_backend.learned_population(cfg, dataset) is None
    dp.privacy_unit = "patient"
    dp.enabled = False
    assert dp_backend.learned_population(cfg, dataset) is None
    dp.enabled = True
    dataset.patient_ids = None
    assert dp_backend.learned_population(cfg, dataset) is None


def test_learned_population_follows_the_record_not_an_edited_config(clinic):
    """Evaluation can be run again after generation.dp was edited; the datasets were not."""
    cfg, loaded = clinic
    Path(cfg.generation.output_dir).mkdir(parents=True)
    dp = cfg.generation.dp
    record.check_and_record(cfg, loaded, cfg.generation.output_dir, dp.model_names())
    frame, ids = _several_rows_per_patient(np.random.default_rng(0))
    dataset = types.SimpleNamespace(
        train_df=frame, patient_ids=ids, target_column="target", target_is_categorical=True
    )
    generated = dp_backend.learned_population(cfg, dataset)
    assert generated.max_rows_per_patient == 1

    names = dp.model_names()
    dp.max_rows_per_patient, dp.enabled, dp.mechanisms = 3, False, ["mst"]

    again = dp_backend.learned_population(cfg, dataset)
    assert again.max_rows_per_patient == 1
    assert again.rows_used == generated.rows_used
    assert sorted(again.models) == sorted(names)


def test_a_failure_to_work_out_the_learned_population_is_returned_not_raised(clinic, caplog):
    """Here on an unreadable record; the stages' own reads of that file still stop on it."""
    cfg, dataset = clinic
    folder = Path(cfg.generation.output_dir)
    folder.mkdir(parents=True)
    (folder / record.RECORD_FILE).write_text("{ cut off")
    with pytest.raises(ValueError):
        dp_backend.learned_population(cfg, dataset)

    with caplog.at_level("WARNING"):
        learned, failure = dp_backend.learned_population_or_failure(cfg, dataset)

    assert learned is None
    assert failure == "JSONDecodeError"
    assert "could not work out which rows" in caplog.text


def test_dp_models_are_known_by_name(clinic):
    dp = clinic[0].generation.dp
    dp.mechanisms, dp.epsilons = ["mst", "aim"], [0.5, 1.0, 10.0, 1e-5]
    assert all(dp_backend.is_dp_model(name) for name in dp.model_names())
    for other in ("ctgan", "ctgan_hpo", "aim", "my_mst_eps1", "baseline_marginals"):
        assert not dp_backend.is_dp_model(other)
