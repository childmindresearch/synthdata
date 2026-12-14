"""Unit tests for synthdata.experiment: append-only manifest + resumability."""

import json

import numpy as np
import pytest

from synthdata.experiment import (
    _timestamp_id,
    config_hash,
    dataset_plots_dir,
    dataset_version_scope,
    load_experiment,
    start_experiment,
)

pytestmark = pytest.mark.unit


class TestTimestampId:
    def test_no_tag_is_bare_timestamp(self):
        ts_id = _timestamp_id()
        assert "_" not in ts_id
        assert ts_id.endswith("Z")

    def test_with_tag_appends_tag(self):
        ts_id = _timestamp_id("baseline")
        assert ts_id.endswith("_baseline")
        timestamp_part = ts_id.rsplit("_", 1)[0]
        assert timestamp_part.endswith("Z")


class TestStartExperiment:
    def test_creates_directories_and_manifest(self, make_config):
        cfg = make_config()
        experiment = start_experiment(cfg)

        assert experiment.generation_dir.exists()
        assert experiment.evaluation_dir.exists()
        assert experiment.plots_dir.exists()
        # One folder per experiment, a subfolder per stage.
        root = experiment.root
        assert root.name == f"exp_v_{experiment.id}" and root.parent.name == "data_v_unversioned"
        assert root.parent.parent.name == cfg.name
        assert experiment.generation_dir == root / "generation"
        assert experiment.evaluation_dir == root / "evaluation"
        assert experiment.plots_dir == root / "plots"
        assert experiment.manifest_path == root / "manifest.json"
        assert experiment.report_path == root / "report.md"
        assert experiment.released_dir == root / "released"
        # No manifest file yet -- only created on first record().
        assert not experiment.manifest_path.exists()

    def test_writes_latest_pointer(self, make_config):
        cfg = make_config()
        experiment = start_experiment(cfg)

        latest_path = experiment.root.parent / "latest.json"
        assert latest_path.exists()
        assert json.loads(latest_path.read_text())["experiment_id"] == experiment.id

    def test_writes_config_snapshot_once(self, make_config):
        cfg = make_config()
        experiment = start_experiment(cfg)
        snapshot_path = experiment.root / "config" / "config_snapshot.json"
        assert snapshot_path.exists()
        first_snapshot = snapshot_path.read_text()

        # Starting again with the same id must not clobber the snapshot.
        cfg.experiment.id = experiment.id
        start_experiment(cfg)
        assert snapshot_path.read_text() == first_snapshot

    def test_explicit_id_is_used_verbatim(self, make_config):
        cfg = make_config(experiment_id="my-fixed-id")
        experiment = start_experiment(cfg)
        assert experiment.id == "my-fixed-id"

    def test_auto_generated_id_includes_tag(self, make_config):
        cfg = make_config(tag="baseline")
        experiment = start_experiment(cfg)
        assert experiment.id.endswith("_baseline")
        assert experiment.tag == "baseline"

    def test_dataset_version_isolates_all_artifact_directories(self, make_config):
        v1 = start_experiment(make_config(experiment_id="baseline", data_version="v1"))
        v2 = start_experiment(make_config(experiment_id="baseline", data_version="v2"))

        assert v1.generation_dir != v2.generation_dir
        assert v1.evaluation_dir != v2.evaluation_dir
        assert v1.plots_dir != v2.plots_dir
        assert v1.manifest_path != v2.manifest_path
        assert "data_v_v1" in v1.generation_dir.parts
        assert "data_v_v2" in v2.generation_dir.parts
        assert "exp_v_baseline" in v1.generation_dir.parts

    def test_dataset_level_plots_are_version_scoped(self, make_config):
        v1_dir = dataset_plots_dir(make_config(data_version="v1"))
        v2_dir = dataset_plots_dir(make_config(data_version="v2"))

        assert v1_dir != v2_dir
        assert v1_dir.parts[-3:] == ("data_v_v1", "dataset", "plots")
        assert v2_dir.parts[-3:] == ("data_v_v2", "dataset", "plots")

    def test_unversioned_artifacts_have_dedicated_scope(self, make_config):
        cfg = make_config()

        assert dataset_version_scope(cfg) == "data_v_unversioned"
        assert dataset_plots_dir(cfg).parts[-3:] == ("data_v_unversioned", "dataset", "plots")

    @pytest.mark.parametrize("version", ["", ".", "..", "v1/v2"])
    def test_rejects_unsafe_dataset_version_for_artifact_path(self, make_config, version):
        with pytest.raises(ValueError, match="path-safe"):
            start_experiment(make_config(data_version=version))


class TestRecordAppendOnly:
    def test_first_record_creates_manifest_with_one_entry(self, make_config):
        cfg = make_config()
        experiment = start_experiment(cfg)
        experiment.record("generation", artifacts={"model": "ctgan"})

        manifest = json.loads(experiment.manifest_path.read_text())
        assert manifest["experiment_id"] == experiment.id
        assert len(manifest["runs"]) == 1
        assert manifest["runs"][0]["stage"] == "generation"
        assert manifest["runs"][0]["artifacts"] == {"model": "ctgan"}
        provenance = manifest["runs"][0]["provenance"]
        assert {
            "git_commit",
            "git_dirty",
            "git_diff_sha256",
            "submodules",
            "lockfile_sha256",
            "packages",
            "all_packages",
            "python",
            "platform",
            "torch",
            "gpus",
            "env",
        } <= set(provenance)
        assert "synthcity" in provenance["packages"]
        assert provenance["all_packages"]["numpy"] == np.__version__
        assert manifest["runs"][0]["config_sha256"] == config_hash(cfg)

    def test_a_stage_with_another_config_keeps_its_own_snapshot(self, make_config):
        cfg = make_config()
        experiment = start_experiment(cfg)
        root = experiment.config_dir
        assert [p.name for p in root.glob("config_snapshot*.json")] == ["config_snapshot.json"]
        load_experiment(cfg)  # same config: no new copy
        assert len(list(root.glob("config_snapshot*.json"))) == 1
        changed = make_config()
        changed.seed = cfg.seed + 1
        resumed = load_experiment(changed)
        assert resumed.config_sha256 is not None
        assert resumed.config_sha256 != experiment.config_sha256
        assert (root / f"config_snapshot_{resumed.config_sha256[:12]}.json").exists()

    def test_second_record_appends_not_replaces(self, make_config):
        cfg = make_config()
        experiment = start_experiment(cfg)
        experiment.record("generation", artifacts={"model": "ctgan"})
        experiment.record("evaluation", artifacts={"table": "combined.csv"})

        manifest = json.loads(experiment.manifest_path.read_text())
        assert len(manifest["runs"]) == 2
        assert manifest["runs"][0]["stage"] == "generation"
        assert manifest["runs"][1]["stage"] == "evaluation"

    def test_extra_kwargs_are_recorded(self, make_config):
        cfg = make_config()
        experiment = start_experiment(cfg)
        experiment.record("generation_plot_failed", model="ctgan", error_type="ValueError")

        manifest = json.loads(experiment.manifest_path.read_text())
        entry = manifest["runs"][0]
        assert entry["model"] == "ctgan"
        assert entry["error_type"] == "ValueError"

    def test_record_across_reloaded_experiment_object_still_appends(self, make_config):
        # Simulates separate CLI invocations (generate, then evaluate) each
        # building their own Experiment object for the same id.
        cfg = make_config()
        experiment1 = start_experiment(cfg)
        experiment1.record("generation", artifacts={"model": "ctgan"})

        cfg.experiment.id = experiment1.id
        experiment2 = load_experiment(cfg)
        experiment2.record("evaluation", artifacts={"table": "combined.csv"})

        manifest = json.loads(experiment1.manifest_path.read_text())
        assert [r["stage"] for r in manifest["runs"]] == ["generation", "evaluation"]


class TestLoadExperimentResumability:
    def test_resumes_via_explicit_id(self, make_config):
        cfg = make_config()
        started = start_experiment(cfg)
        started.record("generation")

        cfg.experiment.id = started.id
        loaded = load_experiment(cfg)
        assert loaded.id == started.id
        assert loaded.generation_dir == started.generation_dir

    def test_resumes_via_latest_pointer(self, make_config):
        cfg = make_config()
        started = start_experiment(cfg)

        # A fresh Config with no explicit experiment.id (mirrors a later CLI
        # invocation of `synthdata-evaluate` without --experiment-id).
        cfg.experiment.id = None
        loaded = load_experiment(cfg)
        assert loaded.id == started.id

    def test_no_experiment_and_no_pointer_raises(self, make_config):
        cfg = make_config()
        with pytest.raises(FileNotFoundError, match="No experiment found"):
            load_experiment(cfg)

    def test_latest_pointer_tracks_most_recent_start(self, make_config):
        cfg = make_config(experiment_id="exp-1")
        start_experiment(cfg)

        cfg.experiment.id = "exp-2"
        start_experiment(cfg)

        cfg.experiment.id = None
        loaded = load_experiment(cfg)
        assert loaded.id == "exp-2"

    def test_latest_pointer_is_scoped_to_dataset_version(self, make_config):
        v1_cfg = make_config(experiment_id="v1-exp", data_version="v1")
        v2_cfg = make_config(experiment_id="v2-exp", data_version="v2")
        start_experiment(v1_cfg)
        start_experiment(v2_cfg)

        v1_cfg.experiment.id = None
        v2_cfg.experiment.id = None
        assert load_experiment(v1_cfg).id == "v1-exp"
        assert load_experiment(v2_cfg).id == "v2-exp"


class TestLayouts:
    """One folder per experiment since 0.46.0; earlier experiments are used where they are."""

    def _legacy(self, cfg, experiment_id):
        from synthdata.experiment import legacy_experiment_paths

        paths = legacy_experiment_paths(cfg, experiment_id)
        paths.generation_dir.mkdir(parents=True)
        (paths.generation_dir / "ctgan__rep1.csv").write_text("a\n1\n")
        paths.manifest_path.parent.mkdir(parents=True)
        paths.manifest_path.write_text(
            json.dumps({"dataset_name": cfg.name, "dataset_version": cfg.data.version, "runs": []})
        )
        (paths.manifest_path.parent.parent / "latest.json").write_text(
            json.dumps({"experiment_id": experiment_id})
        )
        return paths

    def test_an_experiment_from_before_is_used_where_it_is(self, make_config):
        cfg = make_config(data_version="v1")
        legacy = self._legacy(cfg, "old")

        experiment = load_experiment(cfg)  # found through the earlier latest pointer

        assert experiment.id == "old" and experiment.root is None
        assert experiment.generation_dir == legacy.generation_dir
        assert experiment.evaluation_dir == legacy.evaluation_dir
        assert experiment.plots_dir == legacy.plots_dir
        assert experiment.manifest_path == legacy.manifest_path
        # Its report and shareable copies are where that layout has them.
        assert experiment.report_path == legacy.evaluation_dir / "report.md"
        assert experiment.released_dir == legacy.generation_dir / "released"
        assert (legacy.generation_dir / "ctgan__rep1.csv").exists()
        # Nothing of the new layout was created for it.
        assert not (legacy.generation_dir.parents[2] / "data_v_v1" / "exp_v_old").exists()

    def test_a_new_experiment_next_to_an_earlier_one_gets_one_folder(self, make_config):
        cfg = make_config(data_version="v1")
        self._legacy(cfg, "old")

        experiment = start_experiment(make_config(data_version="v1", experiment_id="new"))

        assert experiment.root is not None and experiment.root.name == "exp_v_new"
        assert experiment.generation_dir == experiment.root / "generation"
        # The new pointer wins over the earlier one from now on.
        assert load_experiment(make_config(data_version="v1")).id == "new"

    def test_the_output_root_is_one_key_or_the_parent_of_the_earlier_keys(
        self, make_config, tmp_path
    ):
        from synthdata.config import Config
        from synthdata.experiment import output_root

        cfg = make_config()
        assert output_root(cfg) == tmp_path / "output" / cfg.name
        one_key = Config(name="x", output_dir=str(tmp_path / "out"))
        assert output_root(one_key) == tmp_path / "out"
        # Where an experiment from before has its stage trees, by their usual names.
        assert one_key.generation.output_dir == str(tmp_path / "out" / "synthetic_data")
        assert one_key.evaluation.output_dir == str(tmp_path / "out" / "evaluation")
        assert one_key.plots.output_dir == str(tmp_path / "out" / "plots")

    def test_data_level_outputs_stay_with_the_ones_an_earlier_version_wrote(self, make_config):
        from synthdata.experiment import dataset_dirs, imputation_output_dir, legacy_dataset_dirs

        cfg = make_config(data_version="v1")
        reports, plots = dataset_dirs(cfg)
        assert reports.parts[-3:] == ("data_v_v1", "dataset", "reports")
        assert plots.parts[-3:] == ("data_v_v1", "dataset", "plots")

        other = make_config(data_version="v2")
        legacy_reports, legacy_plots = legacy_dataset_dirs(other)
        legacy_reports.mkdir(parents=True)
        (legacy_reports / "drift_report.md").write_text("drift")
        assert dataset_dirs(other) == (legacy_reports, legacy_plots)
        assert imputation_output_dir(other) == legacy_reports


def test_the_config_hash_ignores_what_is_derived_from_other_keys(make_config, tmp_path):
    from synthdata.config import pin_output_dirs

    cfg = make_config(data_version="v1")
    before = config_hash(cfg)
    pin_output_dirs(cfg)  # as load_config and every command do
    assert cfg.output_dir is not None and config_hash(cfg) == before
    # An output root of its own is a setting like any other.
    cfg.output_dir = str(tmp_path / "elsewhere")
    assert config_hash(cfg) != before
