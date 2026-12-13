"""Unit tests for synthdata.layout and synthdata.migrate (the move into one folder per experiment)."""

import hashlib
import json
from pathlib import Path

import pytest

from synthdata import layout
from synthdata.config import Config, _from_dict
from synthdata.experiment import (
    legacy_dataset_dirs,
    legacy_experiment_paths,
    load_experiment,
    new_experiment_paths,
    output_root,
    version_root,
)
from synthdata.migrate import (
    MIGRATION_MARKER,
    MIGRATION_RECORD,
    MigrationError,
    Relocator,
    legacy_experiment_ids,
    migrate_dataset_outputs,
    migrate_experiment,
    move_latest_pointer,
    plan_moves,
)

pytestmark = pytest.mark.unit

STAMP = "20261201T000000Z"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _digests(root: Path) -> dict[str, list[str]]:
    """SHA-256 -> relative paths, for every file under ``root`` (empty lock files left out)."""
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != ".lock":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            found.setdefault(digest, []).append(path.relative_to(root).as_posix())
    return found


def _legacy_experiment(cfg, experiment_id: str) -> None:
    """An experiment as synthdata before 0.46.0 left it, with an archive in two stage trees."""
    old = legacy_experiment_paths(cfg, experiment_id)
    tag = experiment_id
    _write(old.generation_dir / "ctgan__rep1.csv", f"a\n{tag}\n")
    _write(old.generation_dir / "released" / "ctgan__rep1.csv", f"a\nreleased {tag}\n")
    _write(old.generation_dir / "synthcity_workspace" / "x.bkp", f"scratch {tag}")
    _write(old.evaluation_dir / "combined_evaluation.csv", f"model\n{tag}\n")
    _write(old.evaluation_dir / "syntheval_benchmark" / "b.csv", f"bench {tag}")
    figure = "../../../plots/data_v_v1/exp_v_" + experiment_id + "/evaluation/radar.png"
    _write(
        old.evaluation_dir / "report.md",
        f"# {tag}\n[card](model_cards/ctgan.md) ![radar]({figure}) "
        "[set](../../../synthetic_data/data_v_v1/exp_v_"
        + experiment_id
        + "/released/ctgan__rep1.csv) [web](https://example.org/a) [top](#top)\n"
        "[drift](../../../imputation/data_v_v1/drift_report.md)\n",
    )
    _write(old.evaluation_dir / "model_cards" / "ctgan.md", f"{tag} [report](../report.md)\n")
    _write(old.plots_dir / "evaluation" / "radar.png", f"png {tag}")
    # What an earlier rerun replaced, archived per stage tree under the same run time.
    _write(old.evaluation_dir / "superseded" / STAMP / "report.md", f"old report {tag}")
    _write(old.evaluation_dir / "superseded" / STAMP / "README.txt", "evaluation reasons\n")
    _write(old.evaluation_dir / "superseded" / ".lock", "")
    _write(old.plots_dir / "superseded" / STAMP / "evaluation" / "radar.png", f"old png {tag}")
    _write(old.plots_dir / "superseded" / STAMP / "README.txt", "plots reasons\n")
    _write(
        old.manifest_path,
        json.dumps({"dataset_name": cfg.name, "dataset_version": "v1", "runs": []}),
    )
    _write(old.config_dir / "config_snapshot.json", "{}")
    _write(old.manifest_path.parent.parent / "latest.json", json.dumps({"experiment_id": tag}))


def _dataset_outputs(cfg) -> None:
    reports, plots = legacy_dataset_dirs(cfg)
    _write(reports / "drift_report.md", "drift")
    _write(plots / "data" / "missingness.png", "png")


def _links(page: Path) -> list[Path]:
    import re

    return [
        page.parent / target
        for target in re.findall(r"\]\(([^)#\s]+)\)", page.read_text())
        if "://" not in target
    ]


class TestLayoutHelpers:
    def test_a_stage_folder_of_an_experiment_shares_the_experiment_folder(self, tmp_path):
        root = tmp_path / "data_v_v1" / "exp_v_a"
        for stage in layout.STAGE_FOLDERS:
            assert layout.experiment_root(root / stage) == root
            assert layout.archive_root(root / stage) == root
            assert layout.cache_dir(root / stage) == root / "cache" / stage
        assert layout.released_dir(root / "generation") == root / "released"
        assert layout.report_path(root / "evaluation") == root / "report.md"

    def test_any_other_folder_keeps_everything_inside_it(self, tmp_path):
        # An experiment of the earlier layout, and a bare folder named like a stage.
        for folder in (tmp_path / "evaluation" / "data_v_v1" / "exp_v_a", tmp_path / "evaluation"):
            assert layout.experiment_root(folder) is None
            assert layout.archive_root(folder) == folder
            assert layout.cache_dir(folder) == folder
            assert layout.released_dir(folder) == folder / "released"
            assert layout.report_path(folder) == folder / "report.md"

    def test_the_data_level_folders_share_one_archive(self, tmp_path):
        dataset = tmp_path / "data_v_v1" / "dataset"
        assert layout.archive_root(dataset / "reports") == dataset
        assert layout.archive_root(dataset / "plots") == dataset
        # A plots folder of an experiment is not a data-level folder, and neither
        # is the default plots folder of a config named "dataset".
        assert layout.dataset_root(tmp_path / "exp_v_a" / "plots") is None
        assert layout.archive_root(tmp_path / "dataset" / "plots") == tmp_path / "dataset" / "plots"


class TestConfig:
    def test_a_section_header_with_nothing_under_it_means_defaults(self):
        cfg = _from_dict(Config, {"name": "x", "output_dir": "out", "plots": None})
        assert cfg.plots.output_dir == str(Path("out") / "plots")

    def test_explicit_stage_keys_are_kept_next_to_output_dir(self):
        cfg = _from_dict(
            Config, {"name": "x", "output_dir": "out", "evaluation": {"output_dir": "elsewhere"}}
        )
        assert cfg.evaluation.output_dir == "elsewhere"
        assert cfg.generation.output_dir == str(Path("out") / "synthetic_data")


class TestMigration:
    def _migrate(self, cfg, experiment_ids):
        relocator = Relocator(cfg, experiment_ids)
        migrate_dataset_outputs(cfg, relocator)
        for experiment_id in experiment_ids:
            migrate_experiment(cfg, experiment_id, relocator)
        move_latest_pointer(cfg)

    def test_two_experiments_move_without_losing_or_changing_a_file(self, make_config):
        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        _legacy_experiment(cfg, "b")
        _dataset_outputs(cfg)
        root = output_root(cfg)
        before = _digests(root)

        self._migrate(cfg, ["a", "b"])

        after = _digests(root)
        # Every earlier file is still there with its bytes; the only files whose
        # bytes are new are the rewritten report and the merged README files.
        missing = {paths[0] for digest, paths in before.items() if digest not in after}
        assert missing == set()
        for experiment_id in ("a", "b"):
            new = new_experiment_paths(cfg, experiment_id)
            assert new.root is not None
            assert (new.root / "report.md").is_file()
            assert (
                (new.root / "released" / "ctgan__rep1.csv")
                .read_text()
                .endswith(f"released {experiment_id}\n")
            )
            assert (new.root / "cache" / "generation" / "synthcity_workspace" / "x.bkp").is_file()
            assert (new.root / "cache" / "evaluation" / "syntheval_benchmark" / "b.csv").is_file()
            assert (new.root / "plots" / "evaluation" / "radar.png").is_file()
            assert new.manifest_path.is_file()
            assert (new.config_dir / "config_snapshot.json").is_file()
            assert not (new.config_dir / MIGRATION_MARKER).exists()
            # The two stage archives of one run are one archive, with the paths
            # the files would have had in the experiment folder.
            archive = new.root / "superseded" / STAMP
            assert (archive / "report.md").read_text() == f"old report {experiment_id}"
            assert (archive / "plots" / "evaluation" / "radar.png").is_file()
            readme = (archive / "README.txt").read_text()
            assert "evaluation reasons" in readme and "plots reasons" in readme
            assert (archive / "README.evaluation.txt").read_text() == "evaluation reasons\n"
            assert (archive / "README.plots.txt").read_text() == "plots reasons\n"
        # Nothing is left where the earlier layout had it.
        for name in ("synthetic_data", "evaluation", "plots", "experiments", "imputation"):
            assert not (root / name).exists(), name
        assert json.loads((version_root(cfg) / "latest.json").read_text())["experiment_id"] == "b"
        assert load_experiment(cfg).root == new_experiment_paths(cfg, "b").root

    def test_links_point_at_the_new_places_and_the_page_as_written_is_kept(self, make_config):
        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        _dataset_outputs(cfg)
        as_written = legacy_experiment_paths(cfg, "a").evaluation_dir / "report.md"
        text_as_written = as_written.read_text()

        self._migrate(cfg, ["a"])

        new = new_experiment_paths(cfg, "a")
        assert new.root is not None
        report = new.root / "report.md"
        text = report.read_text()
        assert "(evaluation/model_cards/ctgan.md)" in text
        assert "(plots/evaluation/radar.png)" in text
        assert "(released/ctgan__rep1.csv)" in text
        assert "(../dataset/reports/drift_report.md)" in text
        assert "(https://example.org/a)" in text and "(#top)" in text
        assert all(target.exists() for target in _links(report))
        card = new.evaluation_dir / "model_cards" / "ctgan.md"
        assert "(../../report.md)" in card.read_text()
        assert all(target.exists() for target in _links(card))
        kept = [
            path
            for path in (new.root / "superseded").glob("*/report.md")
            if path.read_text() == text_as_written
        ]
        assert len(kept) == 1
        record = json.loads((new.config_dir / MIGRATION_RECORD).read_text())[-1]
        assert any(name.endswith("report.md") for name in record["links_rewritten_in"])
        assert {"from", "to"} == set(record["moved"][0])

    def test_one_experiment_can_move_while_another_stays(self, make_config):
        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        _legacy_experiment(cfg, "b")  # the latest pointer names b
        _dataset_outputs(cfg)
        stays = legacy_experiment_paths(cfg, "b")
        as_written = (stays.evaluation_dir / "report.md").read_text()

        self._migrate(cfg, ["a"])

        assert legacy_experiment_ids(cfg) == ["b"]
        report = stays.evaluation_dir / "report.md"
        assert report.is_file() and stays.manifest_path.is_file()
        # The data reports moved, so b's link to them was rewritten; its links to
        # its own files, which did not move, are as they were. The page as
        # written is in b's archive.
        text = report.read_text()
        assert "(../../../data_v_v1/dataset/reports/drift_report.md)" in text
        assert "(model_cards/ctgan.md)" in text
        assert all(target.exists() for target in _links(report))
        assert as_written in [
            kept.read_text() for kept in stays.evaluation_dir.glob("superseded/*/report.md")
        ]
        record = json.loads((version_root(cfg) / "dataset" / MIGRATION_RECORD).read_text())[-1]
        assert any("exp_v_b" in name for name in record["links_rewritten_in"])
        # The pointer still names an experiment of the earlier layout, so it stays.
        assert not (version_root(cfg) / "latest.json").exists()
        assert load_experiment(cfg).id == "b" and load_experiment(cfg).root is None
        # Moving b later still ends with every link pointing at a file.
        self._migrate(cfg, ["b"])
        moved = new_experiment_paths(cfg, "b")
        assert moved.root is not None
        assert all(target.exists() for target in _links(moved.root / "report.md"))
        assert as_written in [
            kept.read_text() for kept in moved.root.glob("superseded/*/report.md")
        ]

    def test_a_dry_run_changes_nothing(self, make_config):
        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        _dataset_outputs(cfg)
        before = _digests(output_root(cfg))
        relocator = Relocator(cfg, ["a"])

        planned = migrate_dataset_outputs(cfg, relocator, dry_run=True)
        planned += migrate_experiment(cfg, "a", relocator, dry_run=True)

        assert planned and _digests(output_root(cfg)) == before

    def test_a_new_experiment_that_links_the_earlier_data_reports_is_repointed(self, make_config):
        from synthdata.experiment import start_experiment

        cfg = make_config(data_version="v1")
        _dataset_outputs(cfg)
        experiment = start_experiment(make_config(data_version="v1", experiment_id="c"))
        report = _write(
            experiment.report_path, "[drift](../../imputation/data_v_v1/drift_report.md)\n"
        )
        assert all(target.exists() for target in _links(report))

        migrate_dataset_outputs(cfg, Relocator(cfg, []))

        assert "(../dataset/reports/drift_report.md)" in report.read_text()
        assert all(target.exists() for target in _links(report))

    def test_an_interrupted_move_of_the_data_reports_stops_the_stages(self, make_config):
        from synthdata.experiment import dataset_dirs

        cfg = make_config(data_version="v1")
        _dataset_outputs(cfg)
        marker = version_root(cfg) / "dataset" / MIGRATION_MARKER
        _write(marker, json.dumps({"moved": [], "links_rewritten_in": []}))
        with pytest.raises(RuntimeError, match="half moved"):
            dataset_dirs(cfg)
        # The same command finishes it.
        migrate_dataset_outputs(cfg, Relocator(cfg, []))
        assert not marker.exists()
        assert dataset_dirs(cfg)[0].parts[-2:] == ("dataset", "reports")

    def test_a_link_with_a_space_is_rewritten(self, make_config):
        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        old = legacy_experiment_paths(cfg, "a")
        _write(old.plots_dir / "evaluation" / "col (a).png", "png")
        with open(old.evaluation_dir / "report.md", "a") as report:
            report.write("![c](../../../plots/data_v_v1/exp_v_a/evaluation/col%20%28a%29.png)\n")
        _dataset_outputs(cfg)

        self._migrate(cfg, ["a"])

        new = new_experiment_paths(cfg, "a")
        assert new.root is not None
        assert "(plots/evaluation/col%20%28a%29.png)" in (new.root / "report.md").read_text()

    def test_benchmark_studies_are_not_data_reports(self, make_config):
        from synthdata.experiment import dataset_dirs

        cfg = make_config(data_version="v1")
        reports, _ = legacy_dataset_dirs(cfg)
        study = _write(reports / "benchmark_s1" / "identity.json", "{}")
        (reports / "benchmark_s1" / "masks").mkdir()
        # A study alone does not make the data version one of the earlier layout.
        assert dataset_dirs(cfg)[0].parts[-2:] == ("dataset", "reports")
        assert migrate_dataset_outputs(cfg, Relocator(cfg, [])) == []
        # Next to real reports it stays where the benchmark command resumes it.
        _dataset_outputs(cfg)
        migrate_dataset_outputs(cfg, Relocator(cfg, []))
        assert study.is_file() and (study.parent / "masks").is_dir()
        assert (version_root(cfg) / "dataset" / "reports" / "drift_report.md").is_file()
        assert migrate_dataset_outputs(cfg, Relocator(cfg, [])) == []

    def test_an_experiment_of_another_dataset_is_refused_before_anything_moves(self, make_config):
        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        before = _digests(output_root(cfg))
        renamed = make_config(name="testds", data_version="v1")
        renamed.name = "other"

        with pytest.raises(MigrationError, match="belongs to dataset"):
            migrate_experiment(renamed, "a", Relocator(renamed, ["a"]), dry_run=True)

        assert _digests(output_root(cfg)) == before

    def test_the_earlier_records_are_found_when_output_dir_is_another_folder(
        self, make_config, tmp_path
    ):
        from synthdata.config import pin_output_dirs

        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        _dataset_outputs(cfg)
        moved_root = make_config(data_version="v1")
        moved_root.output_dir = str(tmp_path / "output" / "elsewhere")
        pin_output_dirs(moved_root)
        # A command points the stage keys at one experiment; the earlier trees stay known.
        moved_root.generation.output_dir = moved_root.plots.output_dir = "somewhere/else"

        old = legacy_experiment_paths(moved_root, "a")
        assert old.manifest_path.is_file() and old.generation_dir.is_dir()
        assert legacy_experiment_ids(moved_root) == ["a"]
        self._migrate(moved_root, ["a"])

        new = new_experiment_paths(moved_root, "a")
        assert new.root == tmp_path / "output" / "elsewhere" / "data_v_v1" / "exp_v_a"
        assert new.manifest_path.is_file() and (new.config_dir / "config_snapshot.json").is_file()
        assert all(target.exists() for target in _links(new.root / "report.md"))
        assert not (output_root(cfg) / "experiments").exists()

    def test_nothing_is_moved_over_an_existing_folder_or_file(self, make_config):
        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        new = new_experiment_paths(cfg, "a")
        assert new.root is not None
        relocator = Relocator(cfg, ["a"])
        old = legacy_experiment_paths(cfg, "a")
        _write(new.root / "report.md", "someone else's")
        before = _digests(output_root(cfg))

        with pytest.raises(MigrationError, match="already exists"):
            migrate_experiment(cfg, "a", relocator)
        with pytest.raises(MigrationError, match="already exists"):
            plan_moves(relocator, [old.evaluation_dir], [])

        assert _digests(output_root(cfg)) == before

    def test_an_interrupted_migration_is_finished_by_running_it_again(
        self, make_config, monkeypatch
    ):
        import synthdata.migrate as migrate

        cfg = make_config(data_version="v1")
        _legacy_experiment(cfg, "a")
        _dataset_outputs(cfg)
        root = output_root(cfg)
        before = _digests(root)
        relocator = Relocator(cfg, ["a"])
        with pytest.raises(MigrationError, match="data-level outputs"):
            migrate_experiment(cfg, "a", relocator)
        migrate_dataset_outputs(cfg, relocator)
        real_rewrite = migrate.rewrite_links
        calls = []

        def fail_on_second_page(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real_rewrite(*args, **kwargs)

        monkeypatch.setattr(migrate, "rewrite_links", fail_on_second_page)
        with pytest.raises(KeyboardInterrupt):
            migrate_experiment(cfg, "a", relocator)
        new = new_experiment_paths(cfg, "a")
        assert new.root is not None and (new.config_dir / MIGRATION_MARKER).is_file()
        monkeypatch.setattr(migrate, "rewrite_links", real_rewrite)
        # The command still lists it, and no stage command works on it half moved.
        assert legacy_experiment_ids(cfg) == ["a"]
        with pytest.raises(RuntimeError, match="half moved"):
            load_experiment(make_config(data_version="v1", experiment_id="a"))

        migrate_experiment(cfg, "a", relocator)

        assert not (new.config_dir / MIGRATION_MARKER).exists()
        after = _digests(root)
        assert {p[0] for d, p in before.items() if d not in after} == set()
        # The report, rewritten before the interruption, was not rewritten a second time.
        report, card = new.root / "report.md", new.evaluation_dir / "model_cards" / "ctgan.md"
        assert "(evaluation/model_cards/ctgan.md)" in report.read_text()
        assert all(target.exists() for target in (*_links(report), *_links(card)))
        record = json.loads((new.config_dir / MIGRATION_RECORD).read_text())
        assert len(record) == 1 and len(record[0]["links_rewritten_in"]) == 2
