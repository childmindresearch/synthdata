"""Unit tests for synthdata.config: dataclass composition, validation, YAML loading."""

from pathlib import Path

import pytest
import yaml

from synthdata.config import (
    BinaryTargetConfig,
    ComputeConfig,
    Config,
    DataConfig,
    GenerationConfig,
    HPOConfig,
    ImputationConfig,
    RefiDiffConfig,
    _from_dict,
    _validate,
    load_config,
)

pytestmark = pytest.mark.unit


class TestFromDict:
    def test_none_returns_defaults(self):
        cfg = _from_dict(Config, None)
        assert cfg == Config()

    def test_empty_dict_returns_defaults(self):
        cfg = _from_dict(Config, {})
        assert cfg == Config()

    def test_default_hpo_privacy_objective_excludes_domias(self):
        cfg = _from_dict(Config, {})

        assert cfg.generation.hpo.metric_config["privacy"] == ["identifiability_score"]

    def test_flat_fields_applied(self):
        cfg = _from_dict(Config, {"name": "mydata", "seed": 7})
        assert cfg.name == "mydata"
        assert cfg.seed == 7
        # Untouched fields keep their defaults.
        assert cfg.device == "auto"

    def test_nested_dict_builds_nested_dataclass(self):
        cfg = _from_dict(Config, {"data": {"source": "csv", "path": "x.csv"}})
        assert isinstance(cfg.data, DataConfig)
        assert cfg.data.source == "csv"
        assert cfg.data.path == "x.csv"
        # Sibling nested defaults are untouched.
        assert cfg.data.target_column == "target"

    def test_doubly_nested_dict(self):
        cfg = _from_dict(
            Config,
            {"generation": {"hpo": {"n_trials": 3}, "n_samples": 50}},
        )
        assert isinstance(cfg.generation, GenerationConfig)
        assert isinstance(cfg.generation.hpo, HPOConfig)
        assert cfg.generation.hpo.n_trials == 3
        assert cfg.generation.n_samples == 50
        # HPOConfig's other defaults are preserved.
        assert cfg.generation.hpo.pruner is None

    def test_unknown_top_level_key_raises(self):
        with pytest.raises(ValueError, match="Unknown config key"):
            _from_dict(Config, {"not_a_real_field": 1})

    def test_unknown_nested_key_raises(self):
        with pytest.raises(ValueError, match="Unknown config key"):
            _from_dict(Config, {"data": {"not_a_real_field": 1}})

    def test_refidiff_nested_dict_builds_nested_dataclass(self):
        cfg = _from_dict(
            Config,
            {"imputation": {"method": "refidiff", "refidiff": {"hidden_dim": 64}}},
        )
        assert isinstance(cfg.imputation, ImputationConfig)
        assert isinstance(cfg.imputation.refidiff, RefiDiffConfig)
        assert cfg.imputation.method == "refidiff"
        assert cfg.imputation.refidiff.hidden_dim == 64
        # Sibling RefiDiffConfig defaults are preserved.
        assert cfg.imputation.refidiff.denoiser == "auto"

    # The sim and LORIS configs were removed in 0.60.0; diabetes took their place.
    @pytest.mark.parametrize("config_name", ["config_hepatitis.yaml", "config_diabetes.yaml"])
    def test_shipped_hpo_profiles_exclude_domias(self, config_name):
        root = Path(__file__).parents[2]
        cfg = load_config(root / "configs" / config_name)

        assert cfg.generation.hpo.metric_config["privacy"] == ["identifiability_score"]

    def test_evaluation_binary_target_nested_dict_builds_nested_dataclass(self):
        cfg = _from_dict(
            Config,
            {
                "evaluation": {
                    "binary_target": {
                        "enabled": True,
                        "positive_classes": [0, 1],
                        "negative_classes": [2],
                    }
                }
            },
        )
        assert isinstance(cfg.evaluation.binary_target, BinaryTargetConfig)
        assert cfg.evaluation.binary_target.enabled is True
        assert cfg.evaluation.binary_target.positive_classes == [0, 1]
        assert cfg.evaluation.binary_target.negative_classes == [2]

    def test_removed_privacy_gate_section_raises(self):
        with pytest.raises(ValueError, match="privacy_gate was removed"):
            _from_dict(Config, {"evaluation": {"privacy_gate": {"enabled": True}}})

    def test_compute_nested_dict_builds_nested_dataclass(self):
        cfg = _from_dict(
            Config,
            {"compute": {"workers": 3}},
        )
        assert isinstance(cfg.compute, ComputeConfig)
        assert cfg.compute.workers == 3


class TestValidate:
    def _base_valid(self, **overrides) -> Config:
        cfg = Config(data=DataConfig(source="csv", path="x.csv", target_column="target"))
        for key, value in overrides.items():
            setattr(cfg, key, value)
        return cfg

    def test_valid_config_passes(self):
        _validate(self._base_valid())  # should not raise

    @pytest.mark.parametrize(
        ("path", "value"),
        [
            ("data.source", "uci"),
            ("data.source", "parquet"),
            *(("device", d) for d in ["auto", "cpu", "cuda", "mps"]),
            *(("compute.fits_per_gpu", f) for f in ["auto", None, 0, 3]),
            ("compute.workers", 3),
            ("generation.tabpfn.data_variants", ["raw", "imputed"]),
            *(("imputation.method", m) for m in ["simple", "missforest", "tabimpute", "refidiff"]),
            *(("imputation.model_columns", m) for m in ["all", "needed"]),
            *(("imputation.refidiff.denoiser", d) for d in ["auto", "mamba", "mlp"]),
            (
                "evaluation.rank_weights",
                {"fidelity": 0.5, "utility": 1.0, "privacy": 0.0, "fairness": 1.0},
            ),
        ],
    )
    def test_accepted_values_pass(self, path, value):
        cfg = self._base_valid()
        cfg.data.uci_id = 42  # for data.source: uci
        *parents, leaf = path.split(".")
        target = cfg
        for parent in parents:
            target = getattr(target, parent)
        setattr(target, leaf, value)
        _validate(cfg)  # should not raise

    def test_bad_data_source_raises(self):
        cfg = self._base_valid()
        cfg.data.source = "json"
        with pytest.raises(ValueError, match="data.source"):
            _validate(cfg)

    def test_sensitive_columns_without_protected_columns_fail_as_the_old_meaning(self):
        cfg = self._base_valid()
        cfg.data.sensitive_columns = ["Sex", "Age"]
        with pytest.raises(ValueError, match="protected_columns"):
            _validate(cfg)
        cfg.data.protected_columns = []
        _validate(cfg)  # declared: sensitive_columns now means the secrets

    def test_column_roles_may_overlap_except_quasi_identifier_and_sensitive(self):
        cfg = self._base_valid()
        cfg.data.quasi_identifier_columns = ["Age", "Sex"]
        cfg.data.sensitive_columns = ["Diagnosis"]
        cfg.data.protected_columns = ["Sex", "Diagnosis"]
        _validate(cfg)  # should not raise
        cfg.data.sensitive_columns = ["Diagnosis", "Age"]
        with pytest.raises(ValueError, match=r"\['Age'\] cannot be both"):
            _validate(cfg)

    @pytest.mark.parametrize(
        "key", ["quasi_identifier_columns", "sensitive_columns", "protected_columns"]
    )
    def test_column_roles_exclude_target_and_patient_id(self, key):
        cfg = self._base_valid()
        cfg.data.protected_columns = []
        cfg.data.patient_id_column = "pid"
        for reserved in ("target", "pid"):
            setattr(cfg.data, key, [reserved])
            with pytest.raises(ValueError, match=f"data.{key} must not contain"):
                _validate(cfg)

    def test_column_role_lists_reject_duplicates(self):
        cfg = self._base_valid()
        cfg.data.quasi_identifier_columns = ["Age", "Age"]
        with pytest.raises(ValueError, match="more than once"):
            _validate(cfg)

    def test_protected_bins_need_a_protected_column_and_increasing_edges(self):
        cfg = self._base_valid()
        cfg.data.protected_columns = ["Age"]
        cfg.data.protected_bins = {"Age": [0, 18, 65, 120]}
        _validate(cfg)  # should not raise
        cfg.data.protected_bins = {"Weight": [0, 50, 100]}
        with pytest.raises(ValueError, match="not in data.protected_columns"):
            _validate(cfg)
        for edges in ([18], [0, 65, 18], [0, "18"]):
            cfg.data.protected_bins = {"Age": edges}
            with pytest.raises(ValueError, match="increasing numbers"):
                _validate(cfg)

    def test_patient_id_column_cannot_be_the_target(self):
        cfg = self._base_valid()
        cfg.data.patient_id_column = cfg.data.target_column
        with pytest.raises(ValueError, match="patient_id_column"):
            _validate(cfg)

    def test_hpo_needs_a_tuning_split(self):
        cfg = self._base_valid()
        cfg.generation.hpo.enabled = True
        cfg.data.train_fraction, cfg.data.tuning_fraction = 0.8, 0.0
        with pytest.raises(ValueError, match="tuning_fraction"):
            _validate(cfg)
        cfg.generation.hpo.enabled = False
        _validate(cfg)  # no tuning split needed without HPO

    def test_xgboost_params_are_validated(self):
        cfg = self._base_valid()
        assert cfg.evaluation.xgboost_params is None
        cfg.evaluation.xgboost_params = {"max_depth": 5, "gamma": 0.1}
        _validate(cfg)
        cfg.evaluation.xgboost_params = {"random_state": 1}
        with pytest.raises(ValueError, match="cannot set"):
            _validate(cfg)
        cfg.evaluation.xgboost_params = {"max_dept": 5}
        with pytest.raises(ValueError, match="does not accept"):
            _validate(cfg)
        cfg.evaluation.xgboost_params = [5]
        with pytest.raises(ValueError, match="mapping"):
            _validate(cfg)

    def test_hpo_objective_and_screens_are_validated(self):
        cfg = self._base_valid()
        assert cfg.generation.hpo.objective == "auto"
        cfg.generation.hpo.objective = "accuracy"
        with pytest.raises(ValueError, match="hpo.objective"):
            _validate(cfg)
        cfg.generation.hpo.objective = "tstr_macro_auprc"
        cfg.generation.hpo.tstr_seeds = 0
        with pytest.raises(ValueError, match="tstr_seeds"):
            _validate(cfg)
        cfg.generation.hpo.tstr_seeds = 2
        cfg.generation.hpo.constraints.max_out_of_range = 1.5
        with pytest.raises(ValueError, match="max_out_of_range"):
            _validate(cfg)
        cfg.generation.hpo.constraints.max_out_of_range = None
        _validate(cfg)

    def test_split_fractions_must_sum_to_one(self):
        cfg = self._base_valid()
        cfg.data.holdout_fraction = 0.3
        with pytest.raises(ValueError, match="must be 1"):
            _validate(cfg)

    def test_split_fractions_must_be_whole_folds(self):
        cfg = self._base_valid()
        cfg.data.train_fraction, cfg.data.holdout_fraction = 0.6123, 0.1877
        with pytest.raises(ValueError, match="multiple of 1/k"):
            _validate(cfg)

    def test_stratify_bins_align_with_columns(self):
        cfg = self._base_valid()
        cfg.data.stratify_columns = ["target", "age"]
        cfg.data.stratify_bins = [None]
        with pytest.raises(ValueError, match="one entry"):
            _validate(cfg)
        cfg.data.stratify_bins = [None, [60, 30]]
        with pytest.raises(ValueError, match="increasing"):
            _validate(cfg)

    def test_removed_split_keys_point_to_their_replacement(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text("data:\n  source: csv\n  path: x.csv\n  train_size: 0.7\n")
        with pytest.raises(ValueError, match="train_fraction"):
            load_config(path)

    def test_uci_requires_uci_id(self):
        cfg = Config(data=DataConfig(source="uci", uci_id=None, target_column="target"))
        with pytest.raises(ValueError, match="data.uci_id"):
            _validate(cfg)

    def test_csv_requires_path(self):
        cfg = Config(data=DataConfig(source="csv", path=None, target_column="target"))
        with pytest.raises(ValueError, match="data.path"):
            _validate(cfg)

    def test_parquet_requires_path(self):
        cfg = Config(data=DataConfig(source="parquet", path=None, target_column="target"))
        with pytest.raises(ValueError, match="data.path"):
            _validate(cfg)

    def test_empty_target_column_raises(self):
        cfg = self._base_valid()
        cfg.data.target_column = ""
        with pytest.raises(ValueError, match="target_column"):
            _validate(cfg)

    @pytest.mark.parametrize("device", ["gpu", "tpu", ""])
    def test_bad_device_raises(self, device):
        cfg = self._base_valid()
        cfg.device = device
        with pytest.raises(ValueError, match="device"):
            _validate(cfg)

    def test_bad_ranking_strategy_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.ranking_strategy = "bogus"
        with pytest.raises(ValueError, match="ranking_strategy"):
            _validate(cfg)

    @pytest.mark.parametrize("workers", [0, -1, "many", 1.5])
    def test_invalid_compute_workers_raise(self, workers):
        cfg = self._base_valid()
        cfg.compute.workers = workers
        with pytest.raises(ValueError, match="compute.workers"):
            _validate(cfg)

    @pytest.mark.parametrize("fits", [-1, "two", 1.5, True])
    def test_invalid_fits_per_gpu_raise(self, fits):
        cfg = self._base_valid()
        cfg.compute.fits_per_gpu = fits
        with pytest.raises(ValueError, match="fits_per_gpu"):
            _validate(cfg)

    @pytest.mark.parametrize("field", ["max_workers", "cores_per_worker"])
    def test_non_positive_compute_integer_bounds_raise(self, field):
        cfg = self._base_valid()
        setattr(cfg.compute, field, 0)
        with pytest.raises(ValueError, match=field):
            _validate(cfg)

    @pytest.mark.parametrize("field", ["memory_reserve_gib", "memory_per_worker_gib"])
    def test_non_positive_compute_memory_bounds_raise(self, field):
        cfg = self._base_valid()
        setattr(cfg.compute, field, 0)
        with pytest.raises(ValueError, match=field):
            _validate(cfg)

    def test_old_syntheval_execution_section_points_to_compute(self):
        with pytest.raises(ValueError, match="top-level compute section"):
            _from_dict(Config, {"evaluation": {"syntheval_execution": {"model_workers": 3}}})

    def test_bad_tabpfn_data_variant_raises(self):
        cfg = self._base_valid()
        cfg.generation.tabpfn.data_variants = ["raw", "bogus"]
        with pytest.raises(ValueError, match="data_variants"):
            _validate(cfg)

    def test_bad_imputation_method_raises(self):
        cfg = self._base_valid()
        cfg.imputation.method = "bogus"
        with pytest.raises(ValueError, match="imputation.method"):
            _validate(cfg)

    def test_bad_imputation_model_columns_raises(self):
        cfg = self._base_valid()
        cfg.imputation.model_columns = "gaps"
        with pytest.raises(ValueError, match="imputation.model_columns"):
            _validate(cfg)

    def test_bad_refidiff_denoiser_raises(self):
        cfg = self._base_valid()
        cfg.imputation.refidiff.denoiser = "bogus"
        with pytest.raises(ValueError, match="imputation.refidiff.denoiser"):
            _validate(cfg)

    def test_bad_refidiff_categorical_decode_policy_raises(self):
        cfg = self._base_valid()
        cfg.imputation.refidiff.categorical_decode_policy = "unknown"
        with pytest.raises(ValueError, match="categorical_decode_policy"):
            _validate(cfg)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("hidden_dim", 0),
            ("epochs", 0),
            ("early_stopping_patience", 0),
            ("batch_size", 0),
            ("num_trials", 0),
            ("checkpoint_every", 0),
            ("catboost_warmup_iterations", 0),
        ],
    )
    def test_non_positive_refidiff_integer_raises(self, field, value):
        cfg = self._base_valid()
        setattr(cfg.imputation.refidiff, field, value)
        with pytest.raises(ValueError, match=field):
            _validate(cfg)

    @pytest.mark.parametrize("num_steps", [0, 1])
    def test_refidiff_requires_at_least_two_sampling_steps(self, num_steps):
        cfg = self._base_valid()
        cfg.imputation.refidiff.num_steps = num_steps
        with pytest.raises(ValueError, match="num_steps"):
            _validate(cfg)

    def test_invalid_refidiff_benchmark_mask_fraction_raises(self):
        cfg = self._base_valid()
        cfg.imputation.benchmark.mask_fraction = 1.0
        with pytest.raises(ValueError, match="benchmark.mask_fraction"):
            _validate(cfg)

    def test_invalid_refidiff_benchmark_mechanism_raises(self):
        cfg = self._base_valid()
        cfg.imputation.benchmark.mechanisms = ["unknown"]
        with pytest.raises(ValueError, match="benchmark.mechanisms"):
            _validate(cfg)

    def test_ordinal_column_not_in_ordinal_columns_raises(self):
        cfg = self._base_valid()
        cfg.data.ordinal_columns = []
        cfg.data.ordinal_column_categories = {"activity": ["Light", "Heavy"]}
        with pytest.raises(ValueError, match="ordinal_column_categories"):
            _validate(cfg)

    def test_ordinal_column_in_ordinal_columns_passes(self):
        cfg = self._base_valid()
        cfg.data.ordinal_columns = ["activity"]
        cfg.data.ordinal_column_categories = {"activity": ["Light", "Heavy"]}
        _validate(cfg)  # should not raise

    def test_nominal_and_ordinal_columns_overlap_raises(self):
        cfg = self._base_valid()
        cfg.data.nominal_columns = ["activity"]
        cfg.data.ordinal_columns = ["activity"]
        with pytest.raises(ValueError, match="nominal_columns"):
            _validate(cfg)

    def test_nominal_and_ordinal_columns_disjoint_passes(self):
        cfg = self._base_valid()
        cfg.data.nominal_columns = ["other_cat"]
        cfg.data.ordinal_columns = ["activity"]
        _validate(cfg)  # should not raise

    def test_ordinal_column_categories_not_a_list_raises(self):
        cfg = self._base_valid()
        cfg.data.ordinal_column_categories = {"activity": "Light"}
        with pytest.raises(ValueError, match="ordinal_column_categories"):
            _validate(cfg)

    def test_ordinal_column_categories_with_duplicates_raises(self):
        cfg = self._base_valid()
        cfg.data.ordinal_column_categories = {"activity": ["Light", "Light"]}
        with pytest.raises(ValueError, match="ordinal_column_categories"):
            _validate(cfg)

    def test_schema_takes_precedence_over_legacy_column_typing(self):
        cfg = self._base_valid()
        cfg.data.variable_schema_path = "schema.csv"
        cfg.data.nominal_columns = ["category"]
        _validate(cfg)

    def test_auto_nominal_typing_is_rejected(self):
        cfg = self._base_valid()
        cfg.data.nominal_columns = "auto"
        with pytest.raises(ValueError, match="no longer supported"):
            _validate(cfg)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("unit", "encounter"),
            ("anonymeter.singling_out_mode", "bivariate"),
            ("anonymeter.n_attacks", 0),
            ("anonymeter.singling_out_max_attempts", True),
            ("anonymeter.confidence_level", 1.0),
        ],
    )
    def test_invalid_privacy_attack_settings_raise(self, key, value):
        cfg = self._base_valid()
        *parents, leaf = key.split(".")
        target = cfg.evaluation.privacy_attacks
        for parent in parents:
            target = getattr(target, parent)
        setattr(target, leaf, value)
        with pytest.raises(ValueError, match=leaf):
            _validate(cfg)

    def test_binary_target_enabled_without_classes_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.class_averaging = "binary"
        cfg.evaluation.binary_target.enabled = True
        with pytest.raises(ValueError, match="binary_target"):
            _validate(cfg)

    def test_binary_target_enabled_with_only_positive_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.class_averaging = "binary"
        cfg.evaluation.binary_target.enabled = True
        cfg.evaluation.binary_target.positive_classes = [0, 1]
        with pytest.raises(ValueError, match="binary_target"):
            _validate(cfg)

    def test_binary_target_overlapping_classes_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.class_averaging = "binary"
        cfg.evaluation.binary_target.enabled = True
        cfg.evaluation.binary_target.positive_classes = [0, 1]
        cfg.evaluation.binary_target.negative_classes = [1, 2]
        with pytest.raises(ValueError, match="binary_target"):
            _validate(cfg)

    def test_binary_target_valid_config_passes(self):
        cfg = self._base_valid()
        cfg.evaluation.class_averaging = "binary"
        cfg.evaluation.binary_target.enabled = True
        cfg.evaluation.binary_target.positive_classes = [0, 1]
        cfg.evaluation.binary_target.negative_classes = [2]
        _validate(cfg)  # should not raise

    def test_class_averaging_defaults_to_ovr_macro(self):
        cfg = self._base_valid()
        assert cfg.evaluation.class_averaging == "ovr_macro"
        _validate(cfg)

    def test_unknown_class_averaging_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.class_averaging = "micro"
        with pytest.raises(ValueError, match="class_averaging"):
            _validate(cfg)

    def test_binary_averaging_without_the_collapse_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.class_averaging = "binary"
        with pytest.raises(ValueError, match="class_averaging"):
            _validate(cfg)

    def test_collapse_with_ovr_macro_averaging_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.binary_target.enabled = True
        cfg.evaluation.binary_target.positive_classes = [0, 1]
        cfg.evaluation.binary_target.negative_classes = [2]
        with pytest.raises(ValueError, match="class_averaging"):
            _validate(cfg)

    def test_zero_tstr_seeds_raise(self):
        cfg = self._base_valid()
        cfg.evaluation.tstr_seeds = 0
        with pytest.raises(ValueError, match="tstr_seeds"):
            _validate(cfg)

    @pytest.mark.parametrize("value", [0, -1, 1.5])
    def test_non_positive_replicates_raise(self, value):
        cfg = self._base_valid()
        cfg.generation.n_replicates = value
        with pytest.raises(ValueError, match="n_replicates"):
            _validate(cfg)

    @pytest.mark.parametrize("value", [0, -5, 2.5, True])
    def test_bad_n_samples_raise(self, value):
        cfg = self._base_valid()
        cfg.generation.n_samples = value
        with pytest.raises(ValueError, match="n_samples"):
            _validate(cfg)

    def test_null_n_samples_matches_the_real_rows(self):
        assert GenerationConfig().rows_for(1234) == 1234
        assert GenerationConfig(n_samples=50).rows_for(1234) == 50

    def test_unknown_baseline_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.baselines = ["train_copy", "holdout"]
        with pytest.raises(ValueError, match="evaluation.baselines"):
            _validate(cfg)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("enabled", "yes"),
            ("tabpfn", 1),
            ("ceiling_resamples", -1),
            ("ceiling_resamples", 2.5),
            ("feature_importance", "yes"),
            ("importance_repeats", 0),
            ("importance_repeats", True),
            ("importance_splits", 0),
            ("importance_splits", 1.5),
        ],
    )
    def test_bad_ranking_agreement_settings_raise(self, key, value):
        cfg = self._base_valid()
        setattr(cfg.evaluation.ranking_agreement, key, value)
        with pytest.raises(ValueError, match=f"evaluation.ranking_agreement.{key}"):
            _validate(cfg)

    def test_ranking_agreement_tabpfn_needs_the_install(self, monkeypatch):
        import importlib.util

        cfg = self._base_valid()
        cfg.evaluation.ranking_agreement.tabpfn = True
        find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *args: None if name == "tabpfn" else find_spec(name, *args),
        )
        with pytest.raises(ValueError, match="TabPFN is not installed"):
            _validate(cfg)
        # Off, or with the step off, the install is not asked for.
        cfg.evaluation.ranking_agreement.enabled = False
        _validate(cfg)

    def test_a_primary_metric_path_with_the_type_it_had_before_fidelity_raises_at_load(self):
        cfg = self._base_valid()
        for stale, now in (
            ("custom/utility/corr_mat_diff_holdout", "custom/fidelity/corr_mat_diff_holdout"),
            ("syntheval/utility/corr_mat_diff", "syntheval/fidelity/corr_mat_diff"),
            ("synthcity/utility/stats.prdc.precision", "synthcity/fidelity/stats.prdc.precision"),
        ):
            cfg.evaluation.primary_metrics = [stale]
            with pytest.raises(ValueError, match=now):
                _validate(cfg)
            cfg.evaluation.primary_metrics = [now]
            _validate(cfg)
        cfg.evaluation.primary_metrics = ["custom/usefulness/tstr_macro_auprc"]
        with pytest.raises(ValueError, match="must be one of"):
            _validate(cfg)
        # Types only the run knows are left to the ranking; short names pass.
        cfg.evaluation.primary_metrics = ["custom/utility/tstr_macro_auprc", "hit_rate"]
        _validate(cfg)

    def test_rank_weights_missing_key_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.rank_weights = {"utility": 1.0, "privacy": 1.0}
        with pytest.raises(ValueError, match="rank_weights"):
            _validate(cfg)

    def test_rank_weights_from_before_the_fidelity_type_get_the_default_and_a_warning(self):
        import logging

        cfg = self._base_valid()
        cfg.evaluation.rank_weights = {"utility": 2.0, "privacy": 1.0, "fairness": 0.5}
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        logger = logging.getLogger("synthdata.config")
        logger.addHandler(handler)
        try:
            _validate(cfg)
        finally:
            logger.removeHandler(handler)
        assert cfg.evaluation.rank_weights == {
            "fidelity": 1.0,
            "utility": 2.0,
            "privacy": 1.0,
            "fairness": 0.5,
        }
        assert any("fidelity" in r.getMessage() for r in records)
        # With the key present nothing is logged.
        records.clear()
        logger.addHandler(handler)
        try:
            _validate(cfg)
        finally:
            logger.removeHandler(handler)
        assert not records

    def test_categories_are_checked_against_the_metric_types(self):
        import logging

        cfg = self._base_valid()
        cfg.evaluation.syntheval.categories = ["fidelity", "privacy"]
        _validate(cfg)
        cfg.evaluation.syntheval.categories = ["stats"]
        with pytest.raises(ValueError, match="categories"):
            _validate(cfg)
        # "utility" alone no longer covers the distribution metrics: say so.
        cfg.evaluation.syntheval.categories = ["utility"]
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        logger = logging.getLogger("synthdata.config")
        logger.addHandler(handler)
        try:
            _validate(cfg)
        finally:
            logger.removeHandler(handler)
        assert any("without 'fidelity'" in r.getMessage() for r in records)

    def test_rank_weights_extra_key_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.rank_weights = {
            "fidelity": 1.0,
            "utility": 1.0,
            "privacy": 1.0,
            "fairness": 1.0,
            "bogus": 1.0,
        }
        with pytest.raises(ValueError, match="rank_weights"):
            _validate(cfg)

    def test_rank_weights_negative_value_raises(self):
        cfg = self._base_valid()
        cfg.evaluation.rank_weights = {"utility": 1.0, "privacy": -0.5, "fairness": 1.0}
        with pytest.raises(ValueError, match="rank_weights"):
            _validate(cfg)


class TestLoadConfig:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "does_not_exist.yaml")

    def test_valid_yaml_loaded_and_validated(self, tmp_path):
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(
            "name: mydata\ndata:\n  source: csv\n  path: raw.csv\n  target_column: outcome\n"
        )
        cfg = load_config(yaml_path)
        assert cfg.name == "mydata"
        assert cfg.data.source == "csv"
        assert cfg.data.target_column == "outcome"
        assert cfg.config_path == yaml_path.resolve()

    def test_empty_yaml_raises_because_defaults_need_uci_id(self, tmp_path):
        # Config()'s default data.source is "uci" with no uci_id -- an empty
        # YAML file is therefore invalid on its own (must specify a source).
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text("")
        with pytest.raises(ValueError, match="data.uci_id"):
            load_config(yaml_path)

    def test_invalid_config_raises_on_load(self, tmp_path):
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text("data:\n  source: not_a_real_source\n")
        with pytest.raises(ValueError, match="data.source"):
            load_config(yaml_path)

    def test_malformed_yaml_raises(self, tmp_path):
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text("data: [unclosed\n")
        with pytest.raises(yaml.YAMLError):
            load_config(yaml_path)


@pytest.mark.parametrize("limit", [0, -1, True, "12"])
def test_stage_time_limit_must_be_positive_hours(limit):
    from synthdata.config import HPOConfig, _validate_hpo

    with pytest.raises(ValueError, match="stage_time_limit_hours"):
        _validate_hpo(HPOConfig(stage_time_limit_hours=limit))
    _validate_hpo(HPOConfig(stage_time_limit_hours=46.5))


def test_enabled_generators_lists_the_families_that_will_run():
    gen = GenerationConfig()
    assert "synthcity" in gen.enabled_generators()
    gen.synthcity.names = []  # enabled but with nothing to train
    gen.tabpfn.enabled = False
    gen.tabularargn.enabled = gen.cdtd.enabled = False
    assert gen.enabled_generators() == []
    gen.cdtd.enabled = True
    assert gen.enabled_generators() == ["cdtd"]


def test_disclosure_min_cell_count_defaults_to_five_and_is_validated(tmp_path):
    import yaml

    from synthdata.config import Config, _validate, load_config

    assert Config().disclosure.min_cell_count == 5
    base = {
        "name": "d",
        "data": {"source": "csv", "path": "x.csv", "target_column": "y"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**base, "disclosure": {"min_cell_count": 10}}))
    assert load_config(path).disclosure.min_cell_count == 10
    path.write_text(yaml.safe_dump({**base, "disclosure": {"min_cells": 10}}))
    with pytest.raises(ValueError, match="Unknown config key 'min_cells'"):
        load_config(path)
    for bad in (0, -1, 2.5, True, None):
        cfg = Config()
        cfg.data.source, cfg.data.path, cfg.data.target_column = "csv", "x.csv", "y"
        cfg.disclosure.min_cell_count = bad
        with pytest.raises(ValueError, match=r"disclosure\.min_cell_count"):
            _validate(cfg)


#: The least a config needs to load.
DATA = "data: {source: csv, path: x.csv, target_column: y}\n"


def test_a_removed_synthcity_model_is_refused_with_the_reason(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(DATA + "generation:\n  synthcity:\n    names: [ctgan, bayesian_network]\n")
    with pytest.raises(ValueError, match="'bayesian_network' was removed .*take it out"):
        load_config(path)


@pytest.mark.parametrize(
    ("hpo", "message"),
    [
        # A typo would otherwise leave the model on the library's own range.
        ("epoch_ranges: {ctgn: [25, 150, 25]}", "ctgn"),
        ("epoch_ranges: {cdtd: [25, 150, 25]}", "generation.cdtd.fit_params"),
        ("epoch_ranges: {ctgan: [25, 150, 25]}\n    final_n_iter_override: 200", "limit"),
    ],
)
def test_no_setting_can_contradict_the_training_limit(tmp_path, hpo, message):
    path = tmp_path / "config.yaml"
    path.write_text(DATA + f"generation:\n  synthcity:\n    names: [ctgan]\n  hpo:\n    {hpo}\n")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_the_override_may_go_up_to_the_limit_and_is_free_without_one(tmp_path):
    path = tmp_path / "config.yaml"
    text = (
        DATA
        + "generation:\n  synthcity:\n    names: [ctgan, arf]\n  hpo:\n    final_n_iter_override: "
    )
    path.write_text(text + "150\n    epoch_ranges: {ctgan: [25, 150, 25], arf: [1, 5, 1]}\n")
    assert load_config(path).generation.hpo.final_n_iter_override == 150
    path.write_text(text + "2000\n")
    assert load_config(path).generation.hpo.final_n_iter_override == 2000
