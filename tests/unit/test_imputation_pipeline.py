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
    apply_rounding,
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


class TestApplyRounding:
    """Only the cells the imputer filled are rounded (every cell before this fix)."""

    def _frames(self):
        raw = pd.DataFrame(
            {"dose": [0.25, None, 1.75, None], "count": [1.0, None, 3.0, 4.0], "lab": [1.234] * 4}
        )
        filled = raw.copy()
        filled.loc[[1, 3], "dose"] = [0.6, 2.4]
        filled.loc[1, "count"] = 2.4
        return raw, filled

    def test_recorded_values_keep_their_decimals(self):
        raw, filled = self._frames()
        out = apply_rounding(filled, list(raw.columns), {}, True, imputed=raw.isna())
        assert out["dose"].tolist() == [0.25, 1.0, 1.75, 2.0]
        assert out["lab"].tolist() == [1.234] * 4  # nothing imputed, nothing rounded
        # Whole numbers throughout: an integer column, as before.
        assert out["count"].tolist() == [1, 2, 3, 4]
        assert pd.api.types.is_integer_dtype(out["count"])

    def test_integer_columns_come_from_the_caller_when_given(self):
        raw, filled = self._frames()
        # "count" is whole here but the caller's frame (train) says it is not an
        # integer column; "dose" is listed but has decimals here, so it stays.
        out = apply_rounding(
            filled, ["dose", "count"], {}, True, imputed=raw.isna(), integer_columns=["dose"]
        )
        assert pd.api.types.is_float_dtype(out["count"])
        assert out["dose"].tolist() == [0.25, 1.0, 1.75, 2.0]

    def test_train_rows_decide_integer_columns_and_decimal_fills_are_reported(
        self, make_config, make_dataset, mocker, caplog
    ):
        df = pd.DataFrame(
            {
                "count": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, None, 9.0, 3.0],
                "dose": [0.25, None, 1.75, 2.5, 0.5, None, 1.5, 3.25, 2.25, 0.75],
                "target": [0, 1] * 5,
            }
        )
        cfg, dataset = make_config(), make_dataset(df=df)
        cfg.generation.hpo.enabled = False
        # A recorded decimal in the holdout only.
        holdout_row = dataset.test_df["count"].dropna().index[0]
        for frame in (dataset.full_df, dataset.test_df):
            frame.loc[holdout_row, "count"] = 2.5
        mocker.patch(
            "synthdata.imputation.pipeline._fit_and_apply",
            side_effect=lambda cfg, dataset, fit_df, apply_to, device: (
                fit_df.fillna(1.4),
                apply_to.fillna(1.4),
            ),
        )
        with caplog.at_level(logging.WARNING, logger="synthdata.imputation.pipeline"):
            dataset = run_imputation(cfg, dataset)
        assert pd.api.types.is_integer_dtype(dataset.train_imputed_df["count"])
        assert dataset.test_imputed_df.loc[holdout_row, "count"] == 2.5
        assert "integer columns in train and decimal columns in the holdout" in caplog.text
        # "dose" is recorded with decimals and gets whole-number fills: reported by name.
        assert "recorded training values have decimals: ['dose']" in caplog.text

    def test_tabimpute_returns_recorded_cells_as_recorded(self, make_config, make_dataset, mocker):
        from synthdata.imputation.pipeline import _fit_and_apply

        df = pd.DataFrame({"dose": [0.25, None, 1.75, 2.5], "target": [0, 1, 0, 1]})
        cfg, dataset = make_config(), make_dataset(df=df)
        cfg.imputation.method = "tabimpute"
        # A backend that hands back every cell slightly off, as a model that
        # standardises and de-standardises its input can.
        mocker.patch(
            "synthdata.imputation.tabimpute_backend.impute_dataframe",
            side_effect=lambda frame, *a, **k: frame.assign(dose=frame["dose"].fillna(1.0) + 1e-7),
        )
        fit_imputed, applied = _fit_and_apply(cfg, dataset, df.iloc[:3], df.iloc[3:], "cpu")
        assert fit_imputed["dose"].tolist() == [0.25, 1.0 + 1e-7, 1.75]
        assert applied["dose"].tolist() == [2.5]

    def test_round_rules_apply_to_imputed_cells_only(self):
        raw, filled = self._frames()
        filled.loc[1, "dose"] = 0.6189
        out = apply_rounding(filled, ["dose", "lab"], {"dose": 1, "lab": 2}, False, raw.isna())
        assert out["dose"].tolist() == [0.25, 0.6, 1.75, 2.4]
        assert out["lab"].tolist() == [1.234] * 4

    def test_without_a_mask_every_cell_is_rounded(self):
        _, filled = self._frames()
        out = apply_rounding(filled, ["dose", "count"], {}, True)
        assert out["dose"].tolist() == [0, 1, 2, 2]

    def test_run_imputation_rounds_only_filled_cells(self, make_config, make_dataset, mocker):
        df = pd.DataFrame(
            {
                "dose": [0.25, None, 1.75, 2.5, 0.5, None, 1.5, 3.25, 2.25, 0.75],
                "target": [0, 1] * 5,
            }
        )
        cfg, dataset = make_config(), make_dataset(df=df)
        cfg.generation.hpo.enabled = False

        def _fill(frame):
            return frame.fillna(1.2345)

        mocker.patch(
            "synthdata.imputation.pipeline._fit_and_apply",
            side_effect=lambda cfg, dataset, fit_df, apply_to, device: (
                _fill(fit_df),
                _fill(apply_to),
            ),
        )
        cfg.imputation.round_to_int_default = False
        cfg.imputation.round_rules = {"dose": 1}
        imputed = run_imputation(cfg, dataset).full_imputed_df
        assert imputed is not None
        missing = df["dose"].isna()
        assert (imputed.loc[missing, "dose"] == 1.2).all()
        assert imputed.loc[~missing, "dose"].tolist() == df.loc[~missing, "dose"].tolist()
