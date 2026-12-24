# What the metrics mean

A plain-language guide to the metrics in `report.md` and `combined_evaluation.csv`. For how each metric was checked against its paper or library, and where ours differs, see [verification.md](verification.md).

## How to read any metric

- **Compare with the two baselines first.** Every run scores two fixed reference datasets next to the generators. `baseline_train_copy` is the real training rows released as is: the best fidelity, utility and fairness you can get and the worst privacy. `baseline_marginals` samples each column on its own, so it keeps every column's distribution but no relationship between columns: the fidelity and utility a generator must beat. A metric is only informative if those two land far apart.
- **Look at the direction.** Each panel of the `metrics_<type>.png` plots says whether higher, lower or closer to 0 is better, and draws a green dashed line at the ideal value where one exists. `metric_directions.csv` lists the same for every metric.
- **Look at the interval.** With several seeds (`generation.n_replicates`), each model shows a mean and a 95% interval. Two models whose intervals overlap a lot are not clearly different.
- **Scores are anchored to the baselines.** The fidelity, utility, privacy, fairness and overall scores read only the primary metrics (`evaluation.primary_metrics`, marked below), each placed between the two baselines: for fidelity, utility and fairness 0 = `baseline_marginals` and 1 = `baseline_train_copy`, for privacy the other way round. Every other metric is a diagnostic. The earlier composite, which rescaled every metric between the worst and the best model of the run, is kept as `legacy` columns for comparison.
- **Which type a metric belongs to.** Fidelity metrics compare the synthetic data with the real data directly, as distributions, without a task. Utility metrics fit a model or run an analysis on the synthetic data and compare the result with the same on real data. Privacy metrics measure how close the synthetic rows sit to the training records. Fairness metrics compare how groups are treated. Before 0.50.0 fidelity metrics were filed under utility.

## Fidelity: does the synthetic data look like the real data?

Fidelity is the resemblance itself: column distributions, relationships between columns and the joint distribution. Read it in that order. Most generators keep single columns well, so the marginal metrics sit near their ideal for every model, including `baseline_marginals`; what separates generators is the relationships between columns, which is why the ranked metric is the correlation difference.

### Relationships between columns (custom)

| Metric | What it measures | Read it as |
| --- | --- | --- |
| `corr_mat_diff_holdout` (primary) | **Are the relationships between columns kept?** One association value per pair of columns (Pearson correlation, correlation ratio, or Cramér's V for two categorical columns), computed on the synthetic data and on the real holdout; the metric is the overall size of the differences. It is SynthEval's `corr_mat_diff` (below) with the holdout as the real side, and the one fidelity metric the ranking reads. | Lower is better, but never 0: two samples of the same population differ by chance, and the `baseline_train_copy` row shows how much (it is a real sample the holdout has not seen). A generator near the copy's value keeps the associations as well as real data does; `baseline_marginals` shows the value when every relationship is lost. Scores below the copy's value are chance, not better data. |

### Distributions (SynthEval)

| Metric | What it measures | Better |
| --- | --- | --- |
| `avg_dwm_diff` | Dimension-wise means: average difference between real and synthetic column means (scaled). | Lower |
| `pca_eigval_diff`, `pca_eigvec_ang` | Whether the main directions of variation (principal components) match. | Lower |
| `avg_cio` | Confidence-interval overlap of column means. | Higher |
| `corr_mat_diff` | Difference between the train split's and the synthetic correlation matrices (mixed: numeric and categorical). A copy of train scores 0, a perfect generator does not; the ranking uses `corr_mat_diff_holdout` (above) instead. | Lower |
| `mutual_inf_diff` | Same, with mutual information instead of correlation. | Lower |
| `ks_tvd_stat`, `frac_ks_sigs` | Kolmogorov-Smirnov distance per column (TVD for categories) and the share of columns that differ significantly. | Lower |
| `avg_h_dist` | Hellinger distance between column distributions (0 = identical, 1 = no overlap). | Lower |
| `avg_pMSE` | Propensity score: how well a logistic regression tells real rows from synthetic ones. 0 = indistinguishable. | Lower |
| `avg_qMSE` | Difference between real and synthetic quantiles (and category shares). | Lower |
| `nnaa` | Nearest-neighbour adversarial accuracy: can nearest neighbours tell real rows from synthetic ones? Its privacy-loss version is under Privacy. | Near 0.5 |

### Distributions and detection (synthcity)

| Metric | What it measures | Better |
| --- | --- | --- |
| `sanity.data_mismatch` | Share of columns whose data type differs. | Lower |
| `sanity.nearest_syn_neighbor_distance` | Typical distance from a real row to its nearest synthetic row, rescaled within each model, so it cannot tell near from far. Unranked. | - |
| `sanity.close_values_probability`, `distant_values_probability` | Share of synthetic rows very close to / very far from any real row, on the same per-model rescaling. Unranked. | - |
| `stats.jensenshannon_dist`, `inv_kl_divergence`, `chi_squared_test`, `ks_test` | Column-by-column distribution similarity (Jensen-Shannon distance, inverse KL divergence, chi-squared and KS p-values). synthcity's `ks_test` is unranked: it also runs on category codes; SynthEval's `ks_test` covers the same. | Distance: lower; inverse KL and p-values: higher |
| `stats.max_mean_discrepancy` | Kernel distance between the whole real and synthetic distributions. | Lower |
| `stats.wasserstein_dist` | Sinkhorn divergence (about half the squared earth mover's distance) on min-max scaled columns. Runs in plain PyTorch, without KeOps. | Lower |
| `stats.prdc.precision`, `recall`, `density`, `coverage` | Precision: synthetic rows look like real ones. Recall and coverage: the synthetic data covers all kinds of real rows. Density: like precision, counting how many real neighbours each synthetic row has. | Higher |
| `stats.alpha_precision.*` | Alpha-precision (realistic rows) and beta-recall (diversity). The authenticity score of the same family is under Privacy. | Higher |
| `detection.detection_xgb`, `mlp`, `linear` | AUC of a classifier trained to tell real rows from synthetic ones. 0.5 = cannot tell them apart. `xgb` and `mlp` are unranked: with hundreds of columns XGBoost tells every generator apart (AUC 1.0) and MLP misses dependence between columns, so neither separates generators. | Lower (towards 0.5) |
| `detection.detection_gmm` | Not a real detector (it ignores the labels). Off by default; unranked when named. | - |

## Utility: is the synthetic data as useful as the real data?

Utility asks whether work done on the synthetic data gives the answer real data would give: a model is fitted or an analysis is run, and its result is compared with the real one.

### Prediction (custom)

| Metric | What it measures | Read it as |
| --- | --- | --- |
| `tstr_macro_auprc` (primary), `tstr_macro_f1`, `tstr_balanced_accuracy` | **Train on synthetic, test on real.** A fixed XGBoost classifier learns the target from the synthetic rows and predicts the real holdout. Macro and balanced scores weigh every class equally. Macro AUPRC asks how well each class's patients are ranked above the rest, at every threshold; macro-F1 and balanced accuracy score one decision (the most likely class), so they move when the threshold moves and are reported, not ranked. | Higher is better. The `baseline_train_copy` row is the ceiling (train on real, test on real). Chance level is the class share for AUPRC and about 1 / number of classes for macro-F1 and balanced accuracy. |
| `tstr_kappa` | Agreement between predictions and truth beyond chance (Cohen's kappa). | 0 = chance, 1 = perfect. Ranked in the legacy composite. |
| `f1_<class>` | F1 of one class. | Shows which class the synthetic data gets wrong. |
| `tsts_*` | **Train on synthetic, test on synthetic**: the same classifier fitted and scored inside the synthetic data (80/20 split; the train copy is split by patient). | Not ranked. TSTS far above TSTR means the synthetic data holds a pattern that real rows don't share; TSTS near chance means the generator lost the target. |
| `tstr_gap_*`, `tsts_gap_*`, `transfer_gap_*` | The **transfer gap**, in kappa and in macro AUPRC: how far the synthetic-trained classifier's holdout score is from the real-trained one's, how far a score validated inside the synthetic data is from that model's score on real rows, and the sum of the two. | 0 is ideal. Not ranked by default. Compare with the `baseline_train_copy` row: even real rows show a `tsts_gap` of a few hundredths ([manual](user-manual.md#utility-holdout-tstr)). |

Two diagnostics have tables of their own and no place in the ranking. **Ranking agreement** (`ranking_agreement.csv`) asks whether a panel of predictive models ranks on the synthetic data as it does on real data ([manual](user-manual.md#utility-does-model-ranking-carry-over)). **Feature-importance agreement** (`feature_importance_agreement.csv`) asks whether those models rely on the same features ([manual](user-manual.md#do-the-same-features-matter)). Read both against their ceiling, the agreement between samples of the real rows.

### Models trained on real vs synthetic (SynthEval)

| Metric | What it measures | Better |
| --- | --- | --- |
| `avg_F1_diff`, `avg_F1_diff_hout` | Classifiers (random forest, AdaBoost, SVM, logistic regression) trained on real vs on synthetic: difference in macro-F1, on cross-validation folds and on the holdout. | Lower |
| `auroc` | Difference in AUROC of a model trained on real vs on synthetic data. Run per class against the rest for 3+ classes. | Lower |

### Models trained on synthetic data (synthcity)

| Metric | What it measures | Better |
| --- | --- | --- |
| `performance.linear_model`, `mlp`, `xgb` | Train-on-synthetic, test-on-real scores of three model types. | Higher |
| `performance.feat_rank_distance.corr` | Whether a model trained on synthetic data ranks the features as important in the same order as one trained on real data. | Higher |
| `performance.*_augmentation` | Gain from adding synthetic rows to the real training rows. Off by default (it barely moves with synthetic quality); runs and stays unranked when named in `evaluation.synthcity.metrics`. | Higher |

## Privacy: could the synthetic data reveal a real patient?

Privacy numbers are evidence from specific attacks, not guarantees. Compare every model with `baseline_train_copy`, the worst case.

### Attacks and distance checks (custom)

| Metric | What it measures | Read it as |
| --- | --- | --- |
| `anonymeter_singling_out_risk` | Can an attacker write a rule (for example "born 1950, female, region 4") that matches exactly one real training patient, using only the synthetic data? | 0 = no better against training patients than against unseen ones; 1 = always succeeds. Lower is better. A lower bound: even a copy of train scores low here (see the user manual). |
| `anonymeter_linkability_risk` (primary) | Given two partial records of the same person (some columns each), can the attacker link them through the synthetic data? | 0 to 1, lower is better. Catches copies well. |
| `anonymeter_inference_full_record_risk` (primary) | Knowing everything about a person except one sensitive column, can the attacker guess that column more often for training patients than for unseen ones? Worst sensitive column. | 0 to 1, lower is better. A worst case: few real attackers know a whole record. A copy of train scores near 1. |
| `anonymeter_inference_risk` | The same, for an attacker who knows only the quasi-identifiers. | 0 to 1, lower is better. With coarse quasi-identifiers (many people share the same values) it reads near 0 even for a copy of train, so a low value alone is not evidence of safety: compare with `baseline_train_copy`. |
| `dcr_closer_to_train_share` | For each synthetic row, is its nearest training row closer than its nearest unseen (test) row? Share of rows where it is. | 0.5 is ideal: synthetic rows are as close to unseen people as to training ones. Above 0.5 means they hug the training rows. |
| `distance_mia_auc` (primary) | A membership attack that guesses "was this person in training?" from their distance to the synthetic data. | 0.5 is ideal (a coin flip). Higher means membership leaks. |
| `domias_mia_auc` | DOMIAS, a second membership attack: it guesses "was this person in training?" from whether the synthetic data is denser around them than real data from the same population is. | 0.5 is ideal (a coin flip). Higher means membership leaks. It catches the same copies as `distance_mia_auc` by a different route, so the two should agree; read a disagreement as a reason to look closer. |
| `dcr_holdout_ratio`, `nndr_holdout_ratio` | Distance from synthetic rows to their closest training row, divided by the same for test rows, at the closest 5% (DCR: distance to closest record; NNDR: nearest-neighbour distance ratio). | 1 or above is ideal. Below 1 means synthetic rows sit closer to training rows than to unseen ones. |

### How the Anonymeter attacks work

[Anonymeter](https://petsymposium.org/popets/2023/popets-2023-0055.php) plays an attacker who holds the synthetic data. Each attack is run twice: against rows the generator **trained on**, and against holdout rows it **never saw**. Anything that also works on unseen rows is general knowledge about the population, so it is subtracted:

```
risk = (success on training patients - success on unseen patients) / (1 - success on unseen patients)
```

**0** means the synthetic data helps no more against training patients than against strangers (a negative result is reported as 0). **1** means the attack always succeeds against training patients. Lower is better.

| Attack | The attacker starts with | What the attack does | It succeeds when | In the ranking |
| --- | --- | --- | --- | --- |
| **Singling out** (`anonymeter_singling_out_risk`) | Only the synthetic data | Finds rules over 3 columns that match exactly one synthetic row, such as "this age, this sex and this test result" | The rule also matches exactly one real person | No (diagnostic) |
| **Linkability** (`anonymeter_linkability_risk`) | Two separate files about the same people: their quasi-identifiers in one, all their other columns in the other | For each half of a person's record, looks up the 10 nearest synthetic rows | The two lists share a row, so the halves can be joined | Yes |
| **Inference** (`anonymeter_inference_risk`) | A person's quasi-identifiers | Finds the nearest synthetic row and copies its sensitive value | The guess is right: the same category, or a number within 5% | No (diagnostic) |
| **Inference, whole record** (`anonymeter_inference_full_record_risk`) | Everything about a person except one sensitive column | The same | The same | Yes (the worst sensitive column) |

How to read them:

- **Quasi-identifiers** (facts an attacker could plausibly know) and **sensitive columns** (the secrets) are whatever you declare in the config. Linkability needs quasi-identifiers, whole-record inference needs sensitive columns, and inference needs both; without them those attacks are skipped. The numbers in the table (3 columns, 10 rows) are defaults.
- **Why there are two inference attacks.** The first is the attacker you declared. When many people share the same quasi-identifiers, that attacker cannot tell whose row they found, so even a copy of the training rows scores near 0 and a low value is not evidence of safety. The second finds a copied row whatever the quasi-identifiers are, so it can rank models. It is a worst case: few real attackers know a whole record.
- **A low singling-out risk is weak evidence.** Even a straight copy of the training rows scores low, because the attack only targets a sample of training patients as large as the holdout.
- By default every row counts as one individual. Set `evaluation.privacy_attacks.unit: patient` to count each patient once.
- `privacy_attacks.csv` gives each attack's confidence interval, success rates, and whether the result is reliable: false means the attack did no better than guessing, which is common for a sensitive column where nearly everyone has the same value.

### SynthEval

| Metric | What it measures | Better |
| --- | --- | --- |
| `avg_nndr`, `priv_loss_nndr` | Ratio of the distances to the closest and second-closest real row. Near 1 = no single real row stands out as the source. The privacy loss compares it on training vs holdout rows. | Higher; privacy loss closer to 0 |
| `nnaa`, `priv_loss_nnaa` | Nearest-neighbour adversarial accuracy: can nearest neighbours tell real from synthetic? Privacy loss compares it on training vs holdout rows. | NNAA near 0.5 (a fidelity metric); privacy loss closer to 0 |
| `median_DCR` | Distance to closest record (median, normalised). 0 = copies. | Higher |
| `hit_rate` | Share of synthetic rows that match a real row within a small tolerance. | Lower |
| `eps_identif_risk`, `priv_loss_eps` | Epsilon-identifiability: share of real rows whose closest synthetic row is closer than their closest real row; the privacy loss compares training with holdout rows. | Lower; privacy loss closer to 0 |
| `mia_recall`, `mia_precision` | A membership-inference classifier (LightGBM) trying to tell training rows from holdout rows using the synthetic data. Only precision is ranked: recall alone is best for an attacker that flags no one. | Precision at or below 0.5 (no skill) is best |
| `att_discl_risk` | Attribute disclosure: can an attacker infer a sensitive column of a training row by matching on the others? | Lower |

### synthcity

| Metric | What it measures | Better |
| --- | --- | --- |
| `privacy.identifiability_score` | Like epsilon-identifiability above. | Lower |
| `stats.alpha_precision.authenticity_OC` | Authenticity: the share of synthetic rows that are not closer to a training row than that row's own nearest training neighbour, so not copies. Filed under privacy since 0.50.0 (it measures closeness to training records). | Higher |
| `sanity.common_rows_proportion` | Share of synthetic rows that are exact copies of real rows. Unranked (the holdout DCR measures it with a reference). | Lower |
| `privacy.k-anonymization`, `k-map`, `distinct l-diversity`, `delta-presence` | Cluster-size proxies named after the classic definitions. They score a collapsed generator as very private, so they are off by default and unranked when named in `evaluation.synthcity.metrics`. | - |
| `attack.data_leakage_xgb` | Can a classifier trained on synthetic data predict the sensitive columns of real rows? (linear and mlp versions are off by default and unranked when named). | Lower |
| `privacy.DomiasMIA_prior` | Density-based membership attack. Opt-in only: it fails on wide data. | Lower |

## Fairness: does the synthetic data treat groups like the real data does?

Protected columns are set in `data.protected_columns`, and the groups of a numeric one (such as age) in `data.protected_bins`. Each level of a categorical column is a group, also when the levels have an order (such as age brackets).

| Metric | What it measures | Read it as |
| --- | --- | --- |
| `demographic_parity_gap_error` (primary) | The holdout TSTR classifier, trained once on the synthetic and once on the real data, predicts the holdout. For each class and protected group: the group's share of predictions in that class minus everyone else's. The score is the average distance between the synthetic-trained and the real-trained gap. | 0 is ideal (the real disparity kept). A model with no class signal scores about the size of the real gap. |
| `equal_opportunity_gap_error` | The same for the true-positive rate (recall). | 0 is ideal. |
| `equalized_odds_gap_error` | The same, taking the larger of the true- and false-positive rate differences. | 0 is ideal. |
| `fairness_signal` | 1 when the synthetic-trained classifier beats chance on the holdout (bootstrap 95% interval of balanced accuracy above 1 / classes). It says which models' gaps come from a classifier that learned almost nothing. | Not ranked. |
| `statistical_parity` | A classifier trained and tested on the synthetic data: difference in the share of positive predictions between a protected group and everyone else. Exactly 0 when the synthetic data has no class signal (the classifier predicts one class), so it is not ranked. | 0 means equal rates. Not ranked. |
| `equal_opportunity` | Difference in true-positive rate (recall) between a group and everyone else, as above. | Not ranked. |
| `equalized_odds` | Mean of the differences in true-positive and false-positive rates, as above. | Not ranked. |
| `log_disparity_mean_abs` | How far each protected subgroup x outcome share drifts from its real share, in log-odds, averaged (Bhanot et al. 2021). | 0 is ideal. |
| `log_disparity_median_abs` | The same, as a median, so a few extreme subgroups don't move it. | 0 is ideal. Not ranked. |
| `log_disparity_synthetic_only_row_share` | Share of synthetic rows in subgroup x outcome combinations that no real row has. | 0 is ideal. Not ranked. |
| `log_disparity_share_significant` | Share of subgroups whose drift is significant after Benjamini-Hochberg correction. | 0 is ideal. |
| `subgroup_distance_mia_auc_gap` | Fairness of privacy: `distance_mia_auc` computed inside each protected group, then the largest difference between two groups of the same protected column. | 0 is ideal (every group equally exposed). Not ranked. |
| `subgroup_distance_mia_auc_max` | The most exposed protected group's `distance_mia_auc`. | 0.5 is ideal. Not ranked. |

The three gap metrics need a two-class target and a two-group protected column. For a target with 3 or more classes they run once per class against the rest. A protected column with more than two groups is compared one group against the rest (each group with at least 5% of the rows) and the gaps are averaged; a numeric protected column such as birth year is cut into the bins you set in `data.protected_bins`, each bin then being a group (a numeric protected column without bins stops the run when the data is loaded). The `sp_*`, `eo_*` and `eqo_*` columns hold the gap of each group.

The two subgroup privacy metrics use the same groups (two-valued columns contribute both values). They are reported but not ranked: a copy of train leaks in every group alike, so its gap is near 0, just like an independent draw's, and the worst group mostly repeats the overall `distance_mia_auc`, which is already ranked under privacy. Read them next to `distance_mia_auc`: a model with a low overall AUC but a large gap leaks mainly for one group. `privacy_subgroups.csv` has each group's AUC with its standard error and patient counts; small groups give noisy AUCs, groups under 10 patients on either side get none, and groups under `disclosure.min_cell_count` patients (5 by default) are left out of the file.
