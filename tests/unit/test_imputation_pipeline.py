"""Unit tests for synthdata.imputation.pipeline's config-aware caching."""

import dataclasses
import json
import logging

import pandas as pd
import pytest

from synthdata.data import IMPUTATION_CACHE_KEY_FILENAME as _CACHE_KEY_FILENAME
from synthdata.data import load_imputed_splits
from synthdata.evaluation.privacy_attacks import _one_row_per_patient
from synthdata.imputation.pipeline import (
    _cache_key_payload,
    _cache_key_record,
    _load_cached_key,
    run_imputation,
)

pytestmark = pytest.mark.unit

#: TabImpute runs once on train alone, then once on test with train as context.
CALLS_PER_RUN = 2


@pytest.fixture
def make_config(make_config):
    """These caching tests mock the TabImpute backend, so select it."""

    def _make(*args, **kwargs):
        cfg = make_config(*args, **kwargs)
        cfg.imputation.method = "tabimpute"
        return cfg

    return _make


def _fill_zero(frame, *args, **kwargs):
    return frame.fillna(0)


class TestCacheKeyPayload:
    def test_same_config_and_dataset_hash_identically(self, make_config, make_dataset):
        cfg = make_config()
        dataset = make_dataset()
        assert (
            _cache_key_record(cfg, dataset)["cache_key"]
            == _cache_key_record(cfg, dataset)["cache_key"]
        )

    def test_nominal_columns_change_changes_hash(self, make_config, make_dataset):
        cfg = make_config()
        dataset_a = make_dataset(nominal_columns=["smoker"])
        dataset_b = make_dataset(nominal_columns=["smoker", "group"])
        assert (
            _cache_key_record(cfg, dataset_a)["cache_key"]
            != _cache_key_record(cfg, dataset_b)["cache_key"]
        )

    def test_ordinal_columns_change_changes_hash(self, make_config, make_dataset):
        cfg = make_config()
        dataset_a = make_dataset(ordinal_columns=["smoker"])
        dataset_b = make_dataset(ordinal_columns=["smoker", "group"])
        assert (
            _cache_key_record(cfg, dataset_a)["cache_key"]
            != _cache_key_record(cfg, dataset_b)["cache_key"]
        )

    def test_moving_column_between_nominal_and_ordinal_changes_hash(
        self, make_config, make_dataset
    ):
        """Same combined categorical set, but a different nominal/ordinal split
        must still hash differently -- ordinal columns get order-preserving
        encoding (see refidiff_backend._fit_categorical_binary_encoders), so
        this is a real behavior-affecting distinction, not just a relabeling.
        """
        cfg = make_config()
        dataset_a = make_dataset(nominal_columns=["smoker"], ordinal_columns=["group"])
        dataset_b = make_dataset(nominal_columns=["group"], ordinal_columns=["smoker"])
        assert (
            _cache_key_record(cfg, dataset_a)["cache_key"]
            != _cache_key_record(cfg, dataset_b)["cache_key"]
        )

    def test_method_change_changes_hash(self, make_config, make_dataset):
        dataset = make_dataset()
        cfg_a = make_config()
        cfg_a.imputation.method = "tabimpute"
        cfg_b = make_config()
        cfg_b.imputation.method = "refidiff"
        assert (
            _cache_key_record(cfg_a, dataset)["cache_key"]
            != _cache_key_record(cfg_b, dataset)["cache_key"]
        )

    def test_source_data_change_changes_hash(self, make_config, make_dataset):
        cfg = make_config()
        dataset_a = make_dataset()
        dataset_b = make_dataset()
        dataset_b.full_df = dataset_b.full_df.copy()
        dataset_b.full_df.loc[dataset_b.full_df.index[0], "age"] = 99

        assert (
            _cache_key_record(cfg, dataset_a)["cache_key"]
            != _cache_key_record(cfg, dataset_b)["cache_key"]
        )

    def test_split_membership_change_changes_hash(self, make_config, make_dataset):
        cfg = make_config()
        dataset_a = make_dataset()
        dataset_b = make_dataset()
        dataset_b.train_df = dataset_b.test_df.copy()
        dataset_b.test_df = dataset_a.train_df.copy()

        assert (
            _cache_key_record(cfg, dataset_a)["cache_key"]
            != _cache_key_record(cfg, dataset_b)["cache_key"]
        )

    def test_refidiff_params_included_only_for_refidiff_method(self, make_config, make_dataset):
        cfg = make_config()
        cfg.imputation.method = "tabimpute"
        dataset = make_dataset()
        assert "refidiff" not in _cache_key_payload(cfg, dataset)
        cfg.imputation.method = "refidiff"
        assert "refidiff" in _cache_key_payload(cfg, dataset)

    def test_unrelated_field_does_not_change_hash(self, make_config, make_dataset):
        """validation_margin only affects the post-hoc report, not imputed values."""
        dataset = make_dataset()
        cfg_a = make_config()
        cfg_a.imputation.validation_margin = 0.2
        cfg_b = make_config()
        cfg_b.imputation.validation_margin = 0.9
        assert (
            _cache_key_record(cfg_a, dataset)["cache_key"]
            == _cache_key_record(cfg_b, dataset)["cache_key"]
        )


class TestLoadCachedKey:
    def test_missing_file_returns_none(self, tmp_path):
        assert _load_cached_key(tmp_path / "nope.json") is None

    def test_corrupt_file_returns_none_and_warns(self, tmp_path, caplog):
        path = tmp_path / _CACHE_KEY_FILENAME
        path.write_text("{not valid json")
        pipeline_logger = logging.getLogger("synthdata.imputation.pipeline")
        pipeline_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level("WARNING"):
                result = _load_cached_key(path)
        finally:
            pipeline_logger.removeHandler(caplog.handler)
        assert result is None
        assert "Failed to parse imputation cache-key file" in caplog.text

    def test_valid_file_returns_cache_key(self, tmp_path):
        path = tmp_path / _CACHE_KEY_FILENAME
        path.write_text(json.dumps({"cache_key": "abc123"}))
        assert _load_cached_key(path) == "abc123"


class TestRunImputationCaching:
    def test_persists_and_reloads_decoded_ordinal_splits(self, make_config, make_dataset, mocker):
        cfg = make_config()
        encoded = pd.DataFrame(
            {
                "activity": [0.0, 1.0, None, 0.0],
                "target": [0, 1, 0, 1],
            }
        )
        dataset = make_dataset(
            df=encoded,
            feature_columns=["activity"],
            ordinal_columns=["activity"],
        )
        dataset.variable_schema = {
            "activity": {
                "kind": "categorical",
                "ordinal_order": ["Low", "High"],
            },
            "target": {"kind": "categorical", "ordinal_order": None},
        }
        mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=lambda frame, *args, **kwargs: frame.fillna({"activity": 1.0}),
        )

        run_imputation(cfg, dataset)

        assert dataset.full_imputed_decoded_df["activity"].tolist() == [
            "Low",
            "High",
            "High",
            "Low",
        ]
        decoded_path = dataset.paths()["full_imputed_decoded"]
        assert pd.read_csv(decoded_path)["activity"].tolist() == [
            "Low",
            "High",
            "High",
            "Low",
        ]

        reloaded = make_dataset(
            df=encoded,
            feature_columns=["activity"],
            ordinal_columns=["activity"],
            name=dataset.name,
        )
        reloaded.data_dir = dataset.data_dir
        reloaded.variable_schema = dataset.variable_schema
        load_imputed_splits(reloaded)

        assert reloaded.full_imputed_decoded_df["activity"].tolist() == [
            "Low",
            "High",
            "High",
            "Low",
        ]

    def test_first_run_calls_backend_and_writes_cache_key(self, make_config, make_dataset, mocker):
        cfg = make_config()
        dataset = make_dataset()
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=_fill_zero,
        )
        run_imputation(cfg, dataset)
        assert mock_impute.call_count == CALLS_PER_RUN
        assert dataset.paths()["imputation_cache_key"].exists()

    def test_second_run_with_unchanged_config_reuses_cache(self, make_config, make_dataset, mocker):
        cfg = make_config()
        dataset = make_dataset()
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=_fill_zero,
        )
        run_imputation(cfg, dataset)
        run_imputation(cfg, dataset)
        assert mock_impute.call_count == CALLS_PER_RUN  # not called again -- cache hit

    def test_nominal_columns_change_forces_retrain(self, make_config, make_dataset, mocker):
        cfg = make_config()
        dataset = make_dataset(nominal_columns=["smoker"])
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=_fill_zero,
        )
        run_imputation(cfg, dataset)

        # Simulate rerunning after editing data.nominal_columns in the config:
        # a fresh Dataset with the resolved column list changed, same data_dir.
        dataset_b = make_dataset(nominal_columns=["smoker", "group"], name=dataset.name)
        dataset_b.data_dir = dataset.data_dir
        run_imputation(cfg, dataset_b)

        assert mock_impute.call_count == 2 * CALLS_PER_RUN  # retrained, not the stale cache

    def test_source_data_change_forces_retrain(self, make_config, make_dataset, mocker):
        cfg = make_config()
        dataset = make_dataset()
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=_fill_zero,
        )
        run_imputation(cfg, dataset)

        dataset_b = make_dataset(name=dataset.name)
        dataset_b.data_dir = dataset.data_dir
        dataset_b.full_df = dataset_b.full_df.copy()
        dataset_b.full_df.loc[dataset_b.full_df.index[0], "age"] = 99
        run_imputation(cfg, dataset_b)

        assert mock_impute.call_count == 2 * CALLS_PER_RUN

    def test_changed_split_membership_rejects_cached_imputation(
        self, make_config, make_dataset, mocker
    ):
        cfg = make_config()
        dataset = make_dataset()
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=_fill_zero,
        )
        run_imputation(cfg, dataset)

        changed = make_dataset(name=dataset.name)
        changed.data_dir = dataset.data_dir
        changed.train_df = changed.test_df.copy()
        changed.test_df = dataset.train_df.copy()
        load_imputed_splits(changed)

        assert changed.train_imputed_df is None
        assert changed.test_imputed_df is None
        assert mock_impute.call_count == CALLS_PER_RUN

    def test_cache_disabled_always_retrains(self, make_config, make_dataset, mocker):
        cfg = make_config()
        cfg.imputation.cache = False
        dataset = make_dataset()
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=_fill_zero,
        )
        run_imputation(cfg, dataset)
        run_imputation(cfg, dataset)
        assert mock_impute.call_count == 2 * CALLS_PER_RUN

    def test_corrupt_cache_key_file_forces_retrain(self, make_config, make_dataset, mocker):
        cfg = make_config()
        dataset = make_dataset()
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=_fill_zero,
        )
        run_imputation(cfg, dataset)
        dataset.paths()["imputation_cache_key"].write_text("{not valid json")
        run_imputation(cfg, dataset)
        assert mock_impute.call_count == 2 * CALLS_PER_RUN


class TestReloadedRowLabels:
    """The cached CSVs drop the row labels; a reload has to put them back."""

    def _reload(self, dataset):
        reloaded = load_imputed_splits(
            dataclasses.replace(
                dataset,
                full_imputed_df=None,
                train_imputed_df=None,
                test_imputed_df=None,
                search_imputed_df=None,
            )
        )
        assert reloaded.full_imputed_df is not None
        return reloaded

    def test_reloaded_frames_carry_the_labels_of_their_split(
        self, make_config, make_dataset, mocker
    ):
        cfg = make_config()
        dataset = make_dataset()
        mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe", side_effect=_fill_zero
        )
        fresh = run_imputation(cfg, dataset)
        # The split is shuffled, so position and label differ.
        assert dataset.test_df.index.tolist() != list(range(len(dataset.test_df)))

        reloaded = self._reload(dataset)

        for name in ("full_imputed_df", "train_imputed_df", "test_imputed_df"):
            pd.testing.assert_frame_equal(
                getattr(reloaded, name), getattr(fresh, name), check_dtype=False, obj=name
            )
        assert reloaded.train_imputed_df.index.equals(dataset.train_df.index)
        assert reloaded.test_imputed_df.index.equals(dataset.test_df.index)

    def test_patient_lookup_on_reloaded_frames_returns_each_split_s_patients(
        self, make_config, make_dataset, mocker
    ):
        cfg = make_config()
        dataset = make_dataset()
        # Two encounters per patient; the fixture's split is by row, not by patient.
        dataset.patient_ids = pd.Series(
            [f"p{label // 2}" for label in dataset.full_df.index], index=dataset.full_df.index
        )
        mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe", side_effect=_fill_zero
        )
        run_imputation(cfg, dataset)

        reloaded = self._reload(dataset)

        ids = reloaded.patient_ids
        for imputed, split in (
            (reloaded.train_imputed_df, dataset.train_df),
            (reloaded.test_imputed_df, dataset.test_df),
        ):
            assert ids.loc[imputed.index].tolist() == ids.loc[split.index].tolist()
        holdout = reloaded.test_imputed_df
        deduplicated = _one_row_per_patient(holdout, ids, seed=0)
        assert len(deduplicated) == ids.loc[dataset.test_df.index].nunique()

    def test_complete_case_frames_get_the_labels_of_the_complete_rows(
        self, make_config, make_dataset
    ):
        cfg = make_config()
        cfg.imputation.enabled = False
        dataset = make_dataset()
        fresh = run_imputation(cfg, dataset)
        assert len(fresh.full_imputed_df) < len(dataset.full_df)

        reloaded = self._reload(dataset)

        for name in ("full_imputed_df", "train_imputed_df", "test_imputed_df"):
            pd.testing.assert_frame_equal(
                getattr(reloaded, name), getattr(fresh, name), check_dtype=False, obj=name
            )
        assert set(reloaded.train_imputed_df.index) <= set(dataset.train_df.index)
        assert set(reloaded.test_imputed_df.index) <= set(dataset.test_df.index)

    def test_row_counts_that_fit_no_layout_reject_the_cache(
        self, make_config, make_dataset, mocker, caplog
    ):
        cfg = make_config()
        dataset = make_dataset()
        mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe", side_effect=_fill_zero
        )
        run_imputation(cfg, dataset)
        paths = dataset.paths()
        # One train row lost, with the recorded count edited to agree: the
        # frame no longer lines up with train_df or with its complete cases.
        pd.read_csv(paths["train_imputed"]).iloc[1:].to_csv(paths["train_imputed"], index=False)
        record = json.loads(paths["imputation_cache_key"].read_text())
        record["imputed_row_counts"]["train"] -= 1
        paths["imputation_cache_key"].write_text(json.dumps(record))

        with caplog.at_level(logging.WARNING, logger="synthdata.data"):
            reloaded = load_imputed_splits(dataclasses.replace(dataset, train_imputed_df=None))

        assert reloaded.train_imputed_df is None
        assert "cannot be matched to the current split" in caplog.text


class TestOutputLayout:
    def test_imputed_csvs_go_to_the_final_run_folder(self, make_config, make_dataset, mocker):
        cfg = make_config()
        dataset = make_dataset()
        mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe", side_effect=_fill_zero
        )
        run_imputation(cfg, dataset)
        final = dataset.data_dir / "imputation_final"
        for name in ("full_imputed.csv", "train_imputed.csv", "test_imputed.csv"):
            assert (final / name).exists(), name
            assert not (dataset.data_dir / name).exists(), name
        assert (final / _CACHE_KEY_FILENAME).exists()

    def test_cache_in_the_old_flat_layout_is_moved_and_reused(
        self, make_config, make_dataset, mocker
    ):
        cfg = make_config()
        dataset = make_dataset()
        mock_impute = mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe", side_effect=_fill_zero
        )
        run_imputation(cfg, dataset)
        final = dataset.data_dir / "imputation_final"
        for path in list(final.iterdir()):
            path.replace(dataset.data_dir / path.name)
        final.rmdir()

        reloaded = load_imputed_splits(make_dataset(name=dataset.name))
        assert reloaded.train_imputed_df is not None
        assert (final / "train_imputed.csv").exists()
        assert not (dataset.data_dir / "train_imputed.csv").exists()
        run_imputation(cfg, dataset)
        assert mock_impute.call_count == CALLS_PER_RUN  # moved cache was reused

    def test_validation_report_is_saved_and_only_summarised(
        self, make_config, make_dataset, mocker, caplog
    ):
        from synthdata.experiment import imputation_output_dir
        from synthdata.imputation import save_validation_report

        cfg = make_config()
        dataset = make_dataset()
        mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe", side_effect=_fill_zero
        )
        run_imputation(cfg, dataset)
        pipeline_logger = logging.getLogger("synthdata.imputation.pipeline")
        pipeline_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level("INFO"):
                report = save_validation_report(cfg, dataset)
        finally:
            pipeline_logger.removeHandler(caplog.handler)
        path = imputation_output_dir(cfg) / "imputation_validation_report.csv"
        assert pd.read_csv(path)["column"].tolist() == report["column"].tolist()
        assert "Full report:" in caplog.text
        assert "obs_mean" not in caplog.text  # the table itself is not logged
