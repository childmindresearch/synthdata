"""Static metric catalogs: which metrics exist per framework, and their
fidelity/utility/privacy/fairness type, used to resolve partial selection (by
category or by explicit metric name) and to group the combined table in
:mod:`synthdata.evaluation.combine`.

The four types (docs/verification.md, "Evaluation dimensions"):

* ``fidelity``: the synthetic data compared with real data directly, as
  distributions, with no downstream task (column distributions, associations
  between columns, distances between the joint distributions, and whether a
  classifier can tell real rows from synthetic ones);
* ``utility``: an analysis run on the synthetic data, here fitting a
  predictive model, compared with the same analysis on real data;
* ``privacy``: closeness to, or recoverability of, the training records;
* ``fairness``: whether protected groups are treated as in the real data.
"""

#: The metric types, in the order tables, plots and the report show them.
METRIC_TYPES = ("fidelity", "utility", "privacy", "fairness")

# ---------------------------------------------------------------------------
# synthcity
# ---------------------------------------------------------------------------

#: Full default metric set (mirrors the hepatitis notebook's synthcity_metric_config).
SYNTHCITY_METRIC_CONFIG = {
    "sanity": [
        "data_mismatch",
        "common_rows_proportion",
        "nearest_syn_neighbor_distance",
        "close_values_probability",
        "distant_values_probability",
    ],
    "stats": [
        "jensenshannon_dist",
        "chi_squared_test",
        "inv_kl_divergence",
        "ks_test",
        "max_mean_discrepancy",
        "wasserstein_dist",
        "prdc",
        "alpha_precision",
    ],
    "performance": [
        "linear_model",
        "mlp",
        "xgb",
        "feat_rank_distance",
        "linear_model_augmentation",
        "mlp_augmentation",
        "xgb_augmentation",
    ],
    "detection": [
        "detection_xgb",
        "detection_mlp",
        "detection_gmm",
        "detection_linear",
    ],
    "privacy": [
        "delta-presence",
        "k-anonymization",
        "k-map",
        "distinct l-diversity",
        "identifiability_score",
        "DomiasMIA_prior",
    ],
    "attack": [
        "data_leakage_mlp",
        "data_leakage_xgb",
        "data_leakage_linear",
    ],
}

#: Metrics in SYNTHCITY_METRIC_CONFIG that run only when named in the
#: ``metrics`` list of the selection, never by default or by category.
#: DomiasMIA_prior fits a Gaussian KDE to the synthetic rows in every column:
#: on wide data (LORIS, ~1090 columns) one constant or duplicated column makes
#: the covariance singular and it fails for every model, and even when it runs
#: Scott's bandwidth factor n^(-1/(d+4)) is ~1, so the "KDE" is close to one
#: Gaussian over the whole data and cannot see local overfitting. SynthEval's
#: mia, Anonymeter and the holdout DCR/NNDR cover membership inference
#: (docs/verification.md).
#:
#: The others failed the known-answer checks (KA-07, N2; see
#: SYNTHCITY_UNRANKED_SUBMETRICS) and were already reported but not ranked.
#: They are off by default since 2026-10-29 because they cost fits and KMeans
#: runs for numbers nobody should read as evidence: the augmentation scores
#: (the real half of the training set carries them), the KMeans k-anonymity
#: family (a collapsed generator scores best), detection_gmm (ignores the
#: labels) and data_leakage linear/mlp (score a copy like a fresh draw).
SYNTHCITY_OPT_IN_METRICS = frozenset(
    {
        "DomiasMIA_prior",
        "linear_model_augmentation",
        "mlp_augmentation",
        "xgb_augmentation",
        "detection_gmm",
        "delta-presence",
        "k-anonymization",
        "k-map",
        "distinct l-diversity",
        "data_leakage_linear",
        "data_leakage_mlp",
    }
)

#: synthcity's own "category" (sanity/stats/.../attack) rolled up to a type.
#: ``sanity`` and ``stats`` compare the two tables as distributions and
#: ``detection`` is the AUC of a classifier telling real rows from synthetic
#: ones: fidelity (a generator that adds noise to every record scores well on
#: detection without being any more private). ``performance`` fits predictive
#: models on the synthetic data and scores them on real rows: utility.
SYNTHCITY_CATEGORY_TO_TYPE = {
    "sanity": "fidelity",
    "stats": "fidelity",
    "performance": "utility",
    "detection": "fidelity",
    "privacy": "privacy",
    "attack": "privacy",
}

#: Result columns whose type differs from their synthcity category's. Both
#: measure copying of training rows, a privacy property: ``authenticity`` is
#: the share of synthetic rows that are not closer to a training row than
#: that row's nearest real neighbour (Alaa et al. 2022 call it generalisation
#: and keep it apart from fidelity and diversity), and
#: ``common_rows_proportion`` the share of exact copies of real rows. Filed
#: under fidelity they would reward a generator for not resembling the
#: training rows inside the type that rewards resemblance
#: (docs/verification.md, "Evaluation dimensions"). Selection by category
#: still follows the synthcity category: they are computed with ``stats`` and
#: ``sanity``.
SYNTHCITY_SUBMETRIC_TYPE = {
    "stats.alpha_precision.authenticity_OC": "privacy",
    "stats.alpha_precision.authenticity_naive": "privacy",
    "sanity.common_rows_proportion.score": "privacy",
}


def synthcity_submetric_type(metric_key: str) -> str:
    """Type of a synthcity result column (``"<category>.<metric>.<sub-metric>"``)."""
    if metric_key in SYNTHCITY_SUBMETRIC_TYPE:
        return SYNTHCITY_SUBMETRIC_TYPE[metric_key]
    category = metric_key.split(".")[0]
    if category not in SYNTHCITY_CATEGORY_TO_TYPE:
        raise ValueError(
            f"synthcity result {metric_key!r} has no metric type: add its category "
            f"{category!r} to catalog.SYNTHCITY_CATEGORY_TO_TYPE"
        )
    return SYNTHCITY_CATEGORY_TO_TYPE[category]


def synthcity_metric_uses_held_out(category: str, name: str) -> bool:
    """Whether a synthcity metric must be scored against held-out real rows.

    Performance metrics train on synthetic rows and test on real ones, so the
    real rows must be unseen by the generator; DomiasMIA contrasts the
    generator's training rows (members) with held-out rows (non-members).
    Every other metric compares synthetic rows with the real train split.
    """
    return category == "performance" or name.startswith("DomiasMIA")


#: ``stats.alpha_precision``'s "_naive" sub-metrics (delta_precision_alpha_naive,
#: delta_coverage_beta_naive, authenticity_naive) duplicate the "_OC"
#: (OneClass-embedding) sub-metrics' exact same 3 quantities computed in a
#: different (raw min-max normalized) feature space -- confirmed via
#: ``synthcity.metrics.eval_statistical.AlphaPrecision._normalize_covariates``'s
#: own docstring ("This is an internal method to replicate the old, naive
#: method for evaluating AlphaPrecision"). Left uncorrected this metric alone
#: silently contributes 6 utility columns instead of 3 genuinely distinct ones,
#: so the "_naive" duplicates are excluded from the combined table (see
#: combine.py's ``_synthcity_frames``) -- the OC variants are kept since they're
#: the currently-preferred/default computation.
SYNTHCITY_REDUNDANT_SUBMETRIC_SUFFIXES = ("_naive",)


#: synthcity result columns reported in the combined table but left out of the
#: ranking. ``feat_rank_distance.pvalue`` is the p-value of the rank
#: correlation in ``feat_rank_distance.corr``: it says how sure that score is,
#: and shares the metric's single "maximize" direction, which would reward
#: uncertain correlations.
#:
#: The others failed the known-answer checks (docs/verification.md, KA-07):
#: an exact copy of the training rows, or one row repeated, scores as well as
#: or better than an independent draw from the real distribution.
#: delta-presence, k-anonymization, k-map and distinct l-diversity are KMeans
#: cluster-size proxies, not the definitions they are named after, and a
#: collapsed generator scores best on them. ``delta_coverage_beta_OC`` is about
#: 0.5 for a perfect generator by construction and reaches 1 only for a copy.
#: PRDC coverage, Anonymeter and the holdout distance metrics measure the same
#: properties correctly and stay ranked. data_leakage (linear, mlp) and
#: DomiasMIA_prior accuracy score a copy like a fresh draw; the augmentation
#: scores barely move even for a generator collapsed onto one row. Their xgb
#: and AUC siblings separate a copy and stay ranked. ``detection_gmm`` is not a
#: real-vs-synthetic classifier: synthcity fits an unsupervised Gaussian
#: mixture (the labels are ignored) and reads one mixture component's
#: probability as "synthetic", so it scores about 0.5 whether the synthetic
#: data is a fresh draw, shifted or shuffled (re-audit N2).
#:
#: ``detection_xgb`` and ``detection_mlp`` saturate or fail on wide data. On
#: wide simulated clinical data XGBoost detection was 1.000 for every
#: generator and the marginals baseline, and still 0.998 for TabularARGN at
#: the intended depth 3: no single column
#: separates the sets (largest single-column AUC 0.59), the classifier adds up
#: hundreds of small differences. Min-max scaling then made the copy of train
#: (0.966) the best and every generator equally worst. The MLP detector scored
#: the marginals baseline 0.51, as hard to spot as a copy (0.50), so it cannot
#: see dependence between columns. Both stay in the table (docs/verification.md).
#:
#: ``stats.ks_test`` duplicates SynthEval's ks_test but also runs the KS test
#: on label-encoded nominal columns, where the statistic depends on the code
#: order (SC-11); SynthEval's version uses the total variation distance for
#: them and stays ranked.
#:
#: The sanity distance scores (nearest-neighbour distance, close and distant
#: values probability) min-max scale each model's own distance vector before
#: averaging or thresholding it, so a generator whose rows are all far from
#: the real ones scores like one whose rows are all close: only the shape of
#: the distance distribution is left (SC-17). ``common_rows_proportion`` is
#: the share of exact copies, a privacy property, ranked as utility with
#: "minimize" while the neighbour distance (also "minimize") rewards copies.
#: The holdout DCR and distance MIA measure closeness to the training rows
#: against a holdout reference.
SYNTHCITY_UNRANKED_SUBMETRICS = frozenset(
    {
        "stats.ks_test.marginal",
        "sanity.common_rows_proportion.score",
        "sanity.nearest_syn_neighbor_distance.mean",
        "sanity.close_values_probability.score",
        "sanity.distant_values_probability.score",
        "performance.feat_rank_distance.pvalue",
        "detection.detection_gmm.mean",
        "detection.detection_xgb.mean",
        "detection.detection_mlp.mean",
        "privacy.delta-presence.score",
        "privacy.k-anonymization.gt",
        "privacy.k-anonymization.syn",
        "privacy.k-map.score",
        "privacy.distinct l-diversity.gt",
        "privacy.distinct l-diversity.syn",
        "stats.alpha_precision.delta_coverage_beta_OC",
        "attack.data_leakage_linear.mean",
        "attack.data_leakage_mlp.mean",
        "privacy.DomiasMIA_prior.accuracy",
        "performance.linear_model_augmentation.aug_ood",
        "performance.mlp_augmentation.aug_ood",
        "performance.xgb_augmentation.aug_ood",
    }
)


def is_redundant_synthcity_submetric(metric_key: str) -> bool:
    """Whether a synthcity result column (e.g.
    ``"stats.alpha_precision.authenticity_naive"``) is a known-redundant
    duplicate sub-metric that should be excluded from the combined evaluation
    table -- see ``SYNTHCITY_REDUNDANT_SUBMETRIC_SUFFIXES``.
    """
    return metric_key.endswith(SYNTHCITY_REDUNDANT_SUBMETRIC_SUFFIXES)


# ---------------------------------------------------------------------------
# syntheval
# ---------------------------------------------------------------------------

#: Full evaluation preset (mirrors the hepatitis notebook's `complete_eval`).
#: Includes the two custom fairness metrics (equal_opportunity, equalized_odds)
#: added to this repo's syntheval fork; these get re-tagged to framework="custom"
#: downstream (see SYNTHEVAL_CUSTOM_FAIRNESS_KEYS below).
SYNTHEVAL_PRESET = {
    "dwm": {},
    "pca": {"preprocess": "std"},
    "cio": {"confidence": 95},
    "corr_diff": {"mixed_corr": True},
    "mi_diff": {},
    "ks_test": {"sig_lvl": 0.05, "n_perms": 1000},
    "h_dist": {},
    "p_mse": {"k_folds": 5, "max_iter": 100, "solver": "liblinear"},
    # cat_mse: compare category shares too. Most clinical columns are
    # categorical, and the fork skips them otherwise (KA-01).
    "q_mse": {"num_quants": 10, "cat_mse": True},
    "auroc_diff": {"model": "log_reg", "num_boots": 1},
    "cls_acc": {
        "cls_models": ["rf", "adaboost", "svm", "logreg"],
        # Macro: each class counts equally, so a minority class the
        # synthetic data fails on is not hidden by the majority (micro F1
        # equals accuracy for a single-label target).
        "F1_type": "macro",
        "k_folds": 5,
        "full_output": False,
    },
    "nndr": {},
    "nnaa": {"n_resample": 30},
    "dcr": {},
    "hit_rate": {"thres_percent": 0.0333},
    "eps_risk": {},
    "mia": {"num_eval_iter": 5},
    "att_discl": {"numerical_dist_thresh": 1 / 30},
    "statistical_parity": {"positive_class": 1, "folds": 5, "full_output": True},
    "equalized_odds": {"positive_class": 1, "folds": 5, "full_output": True},
    "equal_opportunity": {"positive_class": 1, "folds": 5, "full_output": True},
}

#: The 3 fairness metrics above whose "positive_class" preset param is
#: config-driven (see synthdata.evaluation.syntheval_eval.build_preset) --
#: NOT applied to the separate binary_target pass, whose collapsed target is
#: already normalized to 1=positive/0=negative by construction.
FAIRNESS_METRICS_WITH_POSITIVE_CLASS = frozenset(
    {"statistical_parity", "equalized_odds", "equal_opportunity"}
)

#: Type of each PRESET key, used only to resolve selection by category. A preset
#: key's result columns can differ in type: ``nnaa`` returns the fidelity
#: column ``nnaa`` and the privacy column ``priv_loss_nnaa``, so it runs when
#: either type is selected. The combined table types each result column with
#: :func:`syntheval_result_type`.
SYNTHEVAL_METRIC_TYPE = {
    "dwm": "fidelity",
    "pca": "fidelity",
    "cio": "fidelity",
    "corr_diff": "fidelity",
    "mi_diff": "fidelity",
    "ks_test": "fidelity",
    "h_dist": "fidelity",
    "p_mse": "fidelity",
    "q_mse": "fidelity",
    "auroc_diff": "utility",
    "cls_acc": "utility",
    "nndr": "privacy",
    "nnaa": ("fidelity", "privacy"),
    "dcr": "privacy",
    "hit_rate": "privacy",
    "eps_risk": "privacy",
    "mia": "privacy",
    "att_discl": "privacy",
    "statistical_parity": "fairness",
    "equalized_odds": "fairness",
    "equal_opportunity": "fairness",
}

#: SynthEval tags every result that is not privacy or fairness as utility
#: (``dim`` "u"). These are the ones that compare the two tables as
#: distributions, with no predictive model of the target: column
#: distributions (dwm, cio, ks, Hellinger, qMSE), associations (correlation,
#: mutual information), principal components, the MMD metrics, and the two
#: real-versus-synthetic discrimination scores (propensity pMSE and
#: nearest-neighbour adversarial accuracy).
SYNTHEVAL_FIDELITY_RESULTS = frozenset(
    {
        "avg_dwm_diff",
        "avg_cio",
        "ks_tvd_stat",
        "frac_ks_sigs",
        "avg_h_dist",
        "avg_qMSE",
        "corr_mat_diff",
        "mutual_inf_diff",
        "pca_eigval_diff",
        "pca_eigvec_ang",
        "avg_pMSE",
        "nnaa",
        "b_mmd",
        "u_mmd",
    }
)

#: SynthEval "u" results that fit predictive models on real and on synthetic
#: rows and compare them: utility.
SYNTHEVAL_UTILITY_RESULTS = frozenset({"auroc", "avg_F1_diff", "avg_F1_diff_hout"})
#: Their ``full_output`` sub-columns: per-target AUROC differences, per-model
#: F1 scores and differences, and the feature-importance overlap metric's.
_SYNTHEVAL_UTILITY_PREFIXES = ("auroc_", "fio_diff")
_SYNTHEVAL_UTILITY_SUFFIXES = ("_syn_F1", "_F1_diff", "_syn_F1_hout", "_F1_diff_hout")


def syntheval_result_type(metric: str, syntheval_type: str) -> str:
    """Type of a SynthEval result column, given the type SynthEval tagged it with.

    Privacy and fairness tags are kept. A utility tag is split into fidelity
    and utility with the tables above; a utility result in neither raises,
    so that a metric added to SynthEval cannot be typed without a decision.
    """
    if syntheval_type != "utility":
        return syntheval_type
    if metric in SYNTHEVAL_FIDELITY_RESULTS:
        return "fidelity"
    if (
        metric in SYNTHEVAL_UTILITY_RESULTS
        or metric.startswith(_SYNTHEVAL_UTILITY_PREFIXES)
        or metric.endswith(_SYNTHEVAL_UTILITY_SUFFIXES)
    ):
        return "utility"
    raise ValueError(
        f"SynthEval result {metric!r} is tagged utility and is not classified as fidelity or "
        "utility: add it to catalog.SYNTHEVAL_FIDELITY_RESULTS or SYNTHEVAL_UTILITY_RESULTS"
    )


#: Prefixes of the per-(target_var, protected_attribute) sub-columns that the
#: custom (fork-only) fairness metrics return with ``full_output: True`` -- see
#: SYNTHEVAL_CUSTOM_FAIRNESS_KEYS below. Result column TYPES are not looked up
#: here: SynthEval tags each result itself (see syntheval_eval.extract_metric_types).
_SYNTHEVAL_CUSTOM_SUBMETRIC_PREFIXES = ("eo_", "eqo_")


def is_custom_syntheval_metric(name: str) -> bool:
    """Whether a SynthEval RESULT COLUMN name belongs to one of this repo's
    fork-only fairness metrics (SYNTHEVAL_CUSTOM_FAIRNESS_KEYS), including
    their full_output=True per-(target_var, protected_attribute) sub-columns.
    """
    return name in SYNTHEVAL_CUSTOM_FAIRNESS_KEYS or name.startswith(
        _SYNTHEVAL_CUSTOM_SUBMETRIC_PREFIXES
    )


#: Custom additions to the syntheval fork (see submodules/syntheval fairness/): these
#: are computed via SynthEval's `evaluate()` call but re-tagged framework="custom"
#: in the combined evaluation table, since they are not part of upstream SynthEval.
SYNTHEVAL_CUSTOM_FAIRNESS_KEYS = {"equalized_odds", "equal_opportunity"}

#: SynthEval's subgroup gaps (statistical parity and the fork's equalized
#: odds and equal opportunity) and their per-group sub-columns. Reported but
#: not ranked: their classifier is fitted and scored inside the synthetic
#: data, so a dataset with no class signal predicts one class and scores a
#: perfect 0 (docs/verification.md). The holdout fairness gaps
#: (synthdata.evaluation.fairness_gaps) are ranked instead.
SYNTHEVAL_FAIRNESS_GAP_KEYS = {"statistical_parity", *SYNTHEVAL_CUSTOM_FAIRNESS_KEYS}
_SYNTHEVAL_FAIRNESS_GAP_PREFIXES = ("sp_", *_SYNTHEVAL_CUSTOM_SUBMETRIC_PREFIXES)


#: SynthEval result columns reported but not ranked. ``mia_recall`` is the
#: share of training rows a classifier flags as members, at a fixed
#: threshold, without its precision: an attacker that flags no one scores
#: best, so it rewarded synthetic data that looks unlike every real row (in
#: the known-answer checks a one-SD shift looked more private than a fresh
#: draw, 0.27 vs 0.50). ``mia_precision`` (only precision above chance counts,
#: fork) and the holdout distance MIA AUC stay ranked.
SYNTHEVAL_UNRANKED_METRICS = frozenset({"mia_recall"})


def is_syntheval_fairness_gap(name: str) -> bool:
    """Whether a SynthEval result column is one of the unranked subgroup gaps."""
    return name in SYNTHEVAL_FAIRNESS_GAP_KEYS or name.startswith(_SYNTHEVAL_FAIRNESS_GAP_PREFIXES)


# ---------------------------------------------------------------------------
# custom (log disparity + the syntheval-fork-only fairness metrics above)
# ---------------------------------------------------------------------------

#: log-disparity's own summary metrics, and whether lower values are "better"
#: (used to orient them for ranking: True => minimize, False => maximize).
#:
#: NOTE: ``log_disparity_median_abs`` is deliberately NOT listed here (unlike
#: ``build_log_disparity_summary_table``'s raw output, which still includes
#: it) -- it's computed from the exact same per-subgroup value array as
#: ``log_disparity_mean_abs`` (see metric_log_disparity.py's ``summary_stats``
#: construction), so counting both as independent ranked metrics would double-
#: count one underlying signal. It still shows up in the combined table's raw
#: columns (informational) via ``_log_disparity_frames``, just excluded from
#: the fairness rank sum via this dict's key set.
LOG_DISPARITY_METRICS = {
    "log_disparity_mean_abs": True,
    "log_disparity_share_significant": True,
}

#: Holdout TSTR scores (fit the fixed XGBoost on a synthetic dataset, score
#: on the test split; synthdata.evaluation.tstr), all higher-is-better.
#: Per-class F1 is reported next to them but not ranked.
TSTR_METRICS = ("tstr_macro_auprc", "tstr_kappa")
#: Reported next to them, not ranked: argmax scores whose value under
#: class-balanced weights depends on the decision threshold (S12).
TSTR_UNRANKED_METRICS = ("tstr_macro_f1", "tstr_balanced_accuracy")

#: Name of the holdout TSTR evaluator in ``evaluation.custom`` selection.
TSTR_NAME = "tstr"

#: Custom privacy evaluators (synthdata.evaluation.privacy_attacks).
PRIVACY_ATTACK_NAMES = ("anonymeter", "holdout_distance", "domias")

#: Name of the holdout fairness-gap evaluator (synthdata.evaluation.fairness_gaps).
FAIRNESS_GAPS_NAME = "fairness_gaps"

#: Name of the holdout correlation evaluator and its metric
#: (synthdata.evaluation.association).
HOLDOUT_CORRELATION_NAME = "holdout_correlation"
HOLDOUT_CORRELATION_METRIC = "corr_mat_diff_holdout"

CUSTOM_METRIC_TYPE = {
    TSTR_NAME: "utility",
    HOLDOUT_CORRELATION_NAME: "fidelity",
    FAIRNESS_GAPS_NAME: "fairness",
    **{name: "privacy" for name in PRIVACY_ATTACK_NAMES},
    **{name: "fairness" for name in LOG_DISPARITY_METRICS},
    **{name: "fairness" for name in SYNTHEVAL_CUSTOM_FAIRNESS_KEYS},
}


def known_result_type(framework: str, metric: str) -> str | None:
    """Type the combined table files ``framework``'s result column ``metric``
    under, where it can be told from the name alone; None otherwise.

    For checking a ``framework/type/metric`` path of
    ``evaluation.primary_metrics`` when the config is loaded, before any
    metric runs. SynthEval's privacy and fairness results and most custom
    columns are typed by their evaluator at run time and return None.
    """
    if framework == "synthcity":
        try:
            return synthcity_submetric_type(metric)
        except ValueError:
            return None
    if framework == "syntheval":
        try:
            return syntheval_result_type(metric, "utility")
        except ValueError:
            return None
    if framework == "custom" and metric == HOLDOUT_CORRELATION_METRIC:
        return "fidelity"
    return None


def resolve_selection(
    enabled: bool,
    categories: list | None,
    metrics: list | None,
    all_metric_names: list,
    metric_type_map: dict,
) -> list:
    """Resolve partial-selection config into a concrete list of metric names.

    Precedence: disabled -> [] ; explicit `metrics` (validated against
    `all_metric_names`) -> that list ; `categories` (any of METRIC_TYPES,
    matched via `metric_type_map`, whose values are a type or a tuple of
    types for a metric that returns columns of several) -> matching metrics ;
    neither given -> all.
    """
    if not enabled:
        return []
    if metrics:
        unknown = [m for m in metrics if m not in all_metric_names]
        if unknown:
            raise ValueError(
                f"Unknown metric name(s) {unknown}; available: {sorted(all_metric_names)}"
            )
        return list(metrics)
    if categories:
        wanted = set(categories)

        def selected(metric: str) -> bool:
            types = metric_type_map.get(metric)
            types = (types,) if isinstance(types, str) or types is None else types
            return bool(wanted.intersection(types))

        return [m for m in all_metric_names if selected(m)]
    return list(all_metric_names)
