# Nested CV comparing all algorithms

Written 2026-11-26T16:15 (git commit: aaf8520).
Protocol: `docs/NESTED_CV.md`.

## Settings

| setting | value |
|---|---|
| algorithms | xgboost, logistic, random_forest, catboost |
| baselines (scored, never selected) | phylop_only |
| data | 11563 variants, 137 genes (gene-grouped folds) |
| outer folds | 5 (each held out once as the test set) |
| inner folds | 4 (the outer-train folds, each held out once) |
| search | random search, 12 trials per algorithm per outer fold |
| seed | 42 (every outer fold scores the SAME 12 candidates) |
| selection (hyperparameters AND algorithm) | inner mean log-loss (lower is better) |
| decision threshold | fixed 0.5 for hard-label metrics here; the deployed model's threshold is tuned in `logs/final/` |
| class weighting / early stopping | none / none |

> **Threshold:** Hard-label metrics (accuracy, precision, recall, F1, confusion matrix) in the nested CV ALL use the fixed 0.5 cutoff. The deployed model's cutoff is tuned separately (run_final_tuning.py, see logs/final/), so its precision and recall will differ. Log-loss, Brier, ROC-AUC, PR-AUC and calibration do not depend on the cutoff.

> **CAVEAT: phyloP conservation is the dominant feature and is partly circular: ClinVar labellers use conservation as supporting evidence (ACMG PP3/BP4), so some of its lift is labellers agreeing with themselves. The pooled scores are also flattered by easy variant classes (nonsense variants are almost all pathogenic, synonymous almost all benign, splice-site almost all pathogenic), while most VUS are missense. Read the pooled scores as optimistic for VUS; the missense-only scores are the ones that matter for them.**

## How it works

In every outer fold each algorithm tunes itself on the outer-train genes; the algorithm whose best
hyperparameters have the **lowest inner log-loss** is *selected* for that fold. All algorithms are
then refit and scored on the outer test fold. So:

- the **SELECTED pipeline** row is the honest score of the whole procedure (choose algorithm, tune, fit);
- the per-algorithm rows are descriptive, on the same folds, and must not be used to pick the winner.

## Results (outer test folds, mean and std over 5 folds)

| who | times_selected | log_loss_mean | log_loss_std | roc_auc_mean | roc_auc_std | brier_mean | overfit_gap_roc_auc_mean |
|---|---|---|---|---|---|---|---|
| xgboost | 1 | 0.2234 | 0.0904 | 0.9646 | 0.0266 | 0.0661 | 0.0160 |
| logistic | 0 | 0.2315 | 0.0989 | 0.9608 | 0.0311 | 0.0691 | 0.0104 |
| random_forest | 0 | 0.2404 | 0.0936 | 0.9596 | 0.0301 | 0.0713 | 0.0238 |
| catboost | 4 | 0.2219 | 0.0909 | 0.9643 | 0.0273 | 0.0657 | 0.0155 |
| phylop_only (baseline) | 0 | 0.4769 | 0.0313 | 0.8430 | 0.0334 | 0.1543 | 0.0154 |
| SELECTED pipeline | 5 | 0.2220 | 0.0910 | 0.9647 | 0.0271 | 0.0658 | 0.0155 |

Times each algorithm was selected: catboost 4/5, xgboost 1/5.

## Missense variants only (the number that matters for VUS)

About 83% of the VUS are missense. The labelled data also holds many easy variants (nonsense, splice-site:
almost all pathogenic; synonymous: almost all benign), which lift the scores above. The same out-of-fold
predictions, scored only on missense variants (per outer fold, mean and std over folds). The right-hand
columns repeat the all-variant scores for comparison. Read this table, not the one above, for VUS.

| who | n_missense | prevalence | roc_auc | roc_auc_std | log_loss | log_loss_std | brier | roc_auc_all_types | log_loss_all_types |
|---|---|---|---|---|---|---|---|---|---|
| xgboost | 4656 | 0.6884 | 0.9036 | 0.0299 | 0.3732 | 0.0269 | 0.1165 | 0.9646 | 0.2234 |
| logistic | 4656 | 0.6884 | 0.8943 | 0.0383 | 0.3828 | 0.0380 | 0.1205 | 0.9608 | 0.2315 |
| random_forest | 4656 | 0.6884 | 0.8879 | 0.0358 | 0.4077 | 0.0150 | 0.1286 | 0.9596 | 0.2404 |
| catboost | 4656 | 0.6884 | 0.9006 | 0.0312 | 0.3736 | 0.0300 | 0.1170 | 0.9643 | 0.2219 |
| phylop_only (baseline) | 4656 | 0.6884 | 0.8422 | 0.0567 | 0.4894 | 0.0682 | 0.1554 | 0.8430 | 0.4769 |
| SELECTED pipeline | 4656 | 0.6884 | 0.9020 | 0.0306 | 0.3740 | 0.0297 | 0.1173 | 0.9647 | 0.2220 |

## Calibration: ECE (pooled out-of-fold predictions, lower is better)

ECE = average gap between predicted probability and the observed pathogenic rate, over 10 equal-count bins.
`variant` weights every variant equally (BRCA1/2 dominate); `gene` gives every gene equal weight.
About 0.02-0.03 is good; above about 0.05 deserves attention. Gene-weighted ECE is usually higher.

| who | ece_all_variant | ece_all_gene | ece_excl_BRCA1_2_variant | ece_excl_BRCA1_2_gene |
|---|---|---|---|---|
| xgboost | 0.0073 | 0.0251 | 0.0188 | 0.0250 |
| logistic | 0.0121 | 0.0357 | 0.0252 | 0.0366 |
| random_forest | 0.0079 | 0.0259 | 0.0203 | 0.0269 |
| catboost | 0.0064 | 0.0238 | 0.0164 | 0.0226 |
| phylop_only (baseline) | 0.0307 | 0.0446 | 0.0319 | 0.0374 |
| SELECTED pipeline | 0.0059 | 0.0204 | 0.0174 | 0.0218 |

## SELECTED pipeline: all genes vs excluding BRCA1/BRCA2

BRCA1/2 hold a large share of the variants, so pooled scores lean on them. `by_fold_*` pools the variants
inside each outer fold; `per_gene_*` scores each held-out gene separately (genes with too few variants, or
only one class for ROC-AUC, are skipped; `n_genes` = how many were scored). `log_loss_skill` = 1 minus
log-loss relative to always predicting the fold's pathogenic rate (higher is better, 0 = no skill).

| view | metric | by_fold_mean | by_fold_std | per_gene_mean | per_gene_median | n_genes |
|---|---|---|---|---|---|---|
| all genes | roc_auc | 0.9647 | 0.0271 | 0.9382 | 0.9616 | 72 |
| all genes | log_loss | 0.2220 | 0.0910 | 0.3194 | 0.2690 | 76 |
| all genes | brier | 0.0658 | 0.0313 | 0.0999 | 0.0820 | 76 |
| all genes | log_loss_skill | 0.6465 | 0.1594 |  |  | 0 |
| excl. BRCA1/BRCA2 | roc_auc | 0.9413 | 0.0236 | 0.9366 | 0.9583 | 70 |
| excl. BRCA1/BRCA2 | log_loss | 0.3055 | 0.0628 | 0.3260 | 0.2731 | 74 |
| excl. BRCA1/BRCA2 | brier | 0.0938 | 0.0211 | 0.1022 | 0.0830 | 74 |
| excl. BRCA1/BRCA2 | log_loss_skill | 0.5248 | 0.0941 |  |  | 0 |

Every gene's metrics: `per_gene.csv`. The 10 genes with the highest log-loss (worst predicted):

| gene | fold | n | n_pathogenic | prevalence | roc_auc | log_loss | brier |
|---|---|---|---|---|---|---|---|
| SGCA | 4 | 32 | 28 | 0.8750 |  | 0.9413 | 0.3355 |
| DICER1 | 4 | 87 | 32 | 0.3678 | 0.7449 | 0.8136 | 0.2795 |
| SLC26A4 | 1 | 22 | 13 | 0.5909 | 0.6239 | 0.7817 | 0.2514 |
| JAK3 | 0 | 22 | 9 | 0.4091 | 0.8632 | 0.6771 | 0.2422 |
| CAPN3 | 3 | 64 | 57 | 0.8906 | 0.7845 | 0.6234 | 0.2090 |
| PIK3CD | 2 | 36 | 12 | 0.3333 | 0.8785 | 0.6081 | 0.2036 |
| APC | 2 | 57 | 35 | 0.6140 | 0.8299 | 0.5803 | 0.1958 |
| RYR1 | 4 | 113 | 73 | 0.6460 | 0.7928 | 0.5743 | 0.1828 |
| TCF4 | 2 | 40 | 13 | 0.3250 | 0.8946 | 0.5563 | 0.1793 |
| USH2A | 2 | 32 | 19 | 0.5938 | 0.8300 | 0.5519 | 0.1756 |

## Is Platt scaling worth it?

Raw probabilities vs Platt and isotonic recalibration. The calibration maps are fitted on the other outer
folds, so they are scored on genes they never saw. Lower is better for every column.

| view | method | log_loss | log_loss_std | per_gene_log_loss | brier | ece | ece_gene_weighted |
|---|---|---|---|---|---|---|---|
| all genes | raw | 0.2220 | 0.0910 | 0.3194 | 0.0658 | 0.0059 | 0.0204 |
| all genes | platt | 0.2333 | 0.0955 | 0.3325 | 0.0691 | 0.0059 | 0.0284 |
| all genes | isotonic | 0.2410 | 0.0960 | 0.3374 | 0.0699 | 0.0081 | 0.0333 |
| excl. BRCA1/BRCA2 | raw | 0.3055 | 0.0628 | 0.3260 | 0.0938 | 0.0174 | 0.0218 |
| excl. BRCA1/BRCA2 | platt | 0.3170 | 0.0610 | 0.3392 | 0.0974 | 0.0245 | 0.0321 |
| excl. BRCA1/BRCA2 | isotonic | 0.3426 | 0.1006 | 0.3443 | 0.0985 | 0.0283 | 0.0325 |

Per-fold change in log-loss (negative = recalibration helped):

| fold | raw_log_loss | platt_minus_raw | isotonic_minus_raw |
|---|---|---|---|
| 0 | 0.1048 | 0.0054 | 0.0178 |
| 1 | 0.1460 | 0.0056 | 0.0063 |
| 2 | 0.2712 | 0.0116 | 0.0182 |
| 3 | 0.2732 | 0.0284 | 0.0432 |
| 4 | 0.3145 | 0.0058 | 0.0096 |

Calibration slope and intercept of the raw scores (ideal: slope 1, intercept 0):

| scope | slope | intercept |
|---|---|---|
| fold 0 | 1.2743 | -0.9363 |
| fold 1 | 1.3751 | -0.4739 |
| fold 2 | 0.9797 | -0.5004 |
| fold 3 | 0.9779 | 1.1312 |
| fold 4 | 0.8492 | 0.3751 |
| pooled | 1.0444 | 0.0303 |

**Verdict:** Platt lowered log-loss in 0/5 folds (mean change in log-loss +0.0114, negative = better); raw pooled slope=1.04, intercept=+0.03. -> Platt does not help on average; keep the raw scores.

## What the model adds beyond the phylop_only baseline

The baseline is scored on the same outer folds but never selected. Paired by outer fold; `gain` = selected minus baseline (log-loss/Brier: negative is better; ROC-AUC: positive is better).

| outer_fold | selected_log_loss | baseline_log_loss | log_loss_gain | selected_roc_auc | baseline_roc_auc | roc_auc_gain | selected_brier | baseline_brier | brier_gain |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.1048 | 0.5168 | -0.4120 | 0.9936 | 0.7973 | 0.1963 | 0.0265 | 0.1689 | -0.1424 |
| 1 | 0.1460 | 0.4746 | -0.3285 | 0.9884 | 0.8665 | 0.1218 | 0.0382 | 0.1520 | -0.1138 |
| 2 | 0.2712 | 0.4883 | -0.2171 | 0.9575 | 0.8600 | 0.0975 | 0.0826 | 0.1587 | -0.0761 |
| 3 | 0.2732 | 0.4300 | -0.1568 | 0.9573 | 0.8733 | 0.0839 | 0.0844 | 0.1398 | -0.0555 |
| 4 | 0.3145 | 0.4749 | -0.1605 | 0.9268 | 0.8181 | 0.1088 | 0.0973 | 0.1519 | -0.0546 |
| mean | 0.2220 | 0.4769 | -0.2550 | 0.9647 | 0.8430 | 0.1217 | 0.0658 | 0.1543 | -0.0885 |


## Selected algorithm and hyperparameters per outer fold

`gap_to_next_algorithm` is the inner log-loss lead over the second-best algorithm (small = a toss-up).

| outer_fold | estimator | inner_log_loss | gap_to_next_algorithm | params | outer_log_loss | outer_roc_auc | train_roc_auc |
|---|---|---|---|---|---|---|---|
| 0 | catboost | 0.2531 | 0.0023 | {"subsample": 0.7, "n_estimators": 300, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "depth": 6} | 0.1048 | 0.9936 | 0.9803 |
| 1 | catboost | 0.2456 | 0.0056 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.1460 | 0.9884 | 0.9741 |
| 2 | catboost | 0.2128 | 0.0019 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.2712 | 0.9575 | 0.9814 |
| 3 | xgboost | 0.2134 | 0.0016 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | 0.2732 | 0.9573 | 0.9828 |
| 4 | catboost | 0.2071 | 0.0016 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3145 | 0.9268 | 0.9825 |

## Are the winning hyperparameters consistent across folds?

Every outer fold scored the **same** candidate list, so the winners can be compared directly.
`near_best` = how many of the candidates were within 0.005 inner log-loss of the fold's best
(many = a flat surface, so different winners are mostly noise and the exact choice hardly matters).

### Which algorithm won each fold

| outer_fold | estimator | gap_to_next_algorithm |
|---|---|---|
| 0 | catboost | 0.0023 |
| 1 | catboost | 0.0056 |
| 2 | catboost | 0.0019 |
| 3 | xgboost | 0.0016 |
| 4 | catboost | 0.0016 |

### Agreement per hyperparameter (most common winning value)

| estimator | param | most_common | folds_agreeing | distinct_values |
|---|---|---|---|---|
| xgboost | subsample | 0.9 | 4/5 | 2 |
| xgboost | reg_lambda | 1.0 | 4/5 | 2 |
| xgboost | n_estimators | 300 | 5/5 | 1 |
| xgboost | min_child_weight | 5 | 4/5 | 2 |
| xgboost | max_depth | 3 | 5/5 | 1 |
| xgboost | learning_rate | 0.05 | 5/5 | 1 |
| xgboost | colsample_bytree | 0.7 | 4/5 | 2 |
| logistic | l1_ratio | 0.0 | 3/5 | 3 |
| logistic | C | 10.0 | 3/5 | 2 |
| random_forest | n_estimators | 300 | 5/5 | 1 |
| random_forest | min_samples_leaf | 10 | 5/5 | 1 |
| random_forest | max_features | 0.5 | 5/5 | 1 |
| random_forest | max_depth | 10 | 5/5 | 1 |
| catboost | subsample | 0.8 | 4/5 | 2 |
| catboost | n_estimators | 400 | 4/5 | 2 |
| catboost | learning_rate | 0.03 | 4/5 | 2 |
| catboost | l2_leaf_reg | 3.0 | 4/5 | 2 |
| catboost | depth | 4 | 4/5 | 2 |

### How flat is the search surface?

| estimator | n_candidates | near_best_within_0.005 |
|---|---|---|
| xgboost | 12 | 4,4,4,4,4 |
| logistic | 12 | 6,6,7,6,6 |
| random_forest | 12 | 2,4,3,1,5 |
| catboost | 12 | 4,1,2,4,2 |

### xgboost: winning set in each outer fold

| outer_fold | inner_log_loss | subsample | reg_lambda | n_estimators | min_child_weight | max_depth | learning_rate | colsample_bytree |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.2555 | 0.9000 | 1.0000 | 300 | 5 | 3 | 0.0500 | 0.7000 |
| 1 | 0.2512 | 0.9000 | 1.0000 | 300 | 5 | 3 | 0.0500 | 0.7000 |
| 2 | 0.2147 | 0.7000 | 5.0000 | 300 | 1 | 3 | 0.0500 | 0.9000 |
| 3 | 0.2134 | 0.9000 | 1.0000 | 300 | 5 | 3 | 0.0500 | 0.7000 |
| 4 | 0.2090 | 0.9000 | 1.0000 | 300 | 5 | 3 | 0.0500 | 0.7000 |

### xgboost: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 0 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | 1 | 1 | 2 | 1 | 1 | 1.2 |
| 1 | {"subsample": 0.9, "reg_lambda": 5.0, "n_estimators": 250, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 3 | 2 | 3 | 2 | 2 | 2.4 |
| 9 | {"subsample": 0.7, "reg_lambda": 5.0, "n_estimators": 300, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 2 | 3 | 1 | 3 | 3 | 2.4 |
| 11 | {"subsample": 0.8, "reg_lambda": 5.0, "n_estimators": 250, "min_child_weight": 5, "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.9} | 4 | 4 | 4 | 4 | 4 | 4.0 |
| 8 | {"subsample": 0.8, "reg_lambda": 5.0, "n_estimators": 200, "min_child_weight": 5, "max_depth": 5, "learning_rate": 0.03, "colsample_bytree": 0.7} | 5 | 5 | 5 | 5 | 5 | 5.0 |

### logistic: winning set in each outer fold

| outer_fold | inner_log_loss | l1_ratio | C |
|---|---|---|---|
| 0 | 0.2627 | 0.0000 | 10.0000 |
| 1 | 0.2543 | 0.0000 | 10.0000 |
| 2 | 0.2326 | 0.0000 | 1.0000 |
| 3 | 0.2196 | 1.0000 | 10.0000 |
| 4 | 0.2087 | 0.5000 | 1.0000 |

### logistic: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 9 | {"l1_ratio": 0.0, "C": 10.0} | 1 | 1 | 4 | 3 | 4 | 2.6 |
| 10 | {"l1_ratio": 0.5, "C": 10.0} | 2 | 2 | 5 | 2 | 5 | 3.2 |
| 7 | {"l1_ratio": 0.5, "C": 1.0} | 5 | 5 | 2 | 4 | 1 | 3.4 |
| 8 | {"l1_ratio": 1.0, "C": 1.0} | 4 | 4 | 3 | 5 | 3 | 3.8 |
| 11 | {"l1_ratio": 1.0, "C": 10.0} | 3 | 3 | 6 | 1 | 6 | 3.8 |

### random_forest: winning set in each outer fold

| outer_fold | inner_log_loss | n_estimators | min_samples_leaf | max_features | max_depth |
|---|---|---|---|---|---|
| 0 | 0.2744 | 300 | 10 | 0.5000 | 10 |
| 1 | 0.2695 | 300 | 10 | 0.5000 | 10 |
| 2 | 0.2351 | 300 | 10 | 0.5000 | 10 |
| 3 | 0.2275 | 300 | 10 | 0.5000 | 10 |
| 4 | 0.2332 | 300 | 10 | 0.5000 | 10 |

### random_forest: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 0 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 1 | 1 | 1 | 1 | 1 | 1.0 |
| 6 | {"n_estimators": 250, "min_samples_leaf": 5, "max_features": "sqrt", "max_depth": null} | 2 | 6 | 4 | 3 | 2 | 3.4 |
| 5 | {"n_estimators": 150, "min_samples_leaf": 10, "max_features": 0.8, "max_depth": 10} | 3 | 2 | 6 | 2 | 6 | 3.8 |
| 2 | {"n_estimators": 400, "min_samples_leaf": 1, "max_features": 0.8, "max_depth": 6} | 7 | 3 | 2 | 5 | 3 | 4.0 |
| 4 | {"n_estimators": 250, "min_samples_leaf": 5, "max_features": 0.8, "max_depth": 6} | 5 | 4 | 3 | 4 | 4 | 4.0 |

### catboost: winning set in each outer fold

| outer_fold | inner_log_loss | subsample | n_estimators | learning_rate | l2_leaf_reg | depth |
|---|---|---|---|---|---|---|
| 0 | 0.2531 | 0.7000 | 300 | 0.0500 | 1.0000 | 6 |
| 1 | 0.2456 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |
| 2 | 0.2128 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |
| 3 | 0.2150 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |
| 4 | 0.2071 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |

### catboost: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 10 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 3 | 1 | 1 | 1 | 1 | 1.4 |
| 9 | {"subsample": 0.7, "n_estimators": 300, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "depth": 6} | 1 | 2 | 2 | 3 | 2 | 2.0 |
| 8 | {"subsample": 0.7, "n_estimators": 350, "learning_rate": 0.03, "l2_leaf_reg": 1.0, "depth": 8} | 2 | 3 | 3 | 2 | 4 | 2.8 |
| 3 | {"subsample": 0.8, "n_estimators": 100, "learning_rate": 0.05, "l2_leaf_reg": 5.0, "depth": 8} | 7 | 6 | 4 | 6 | 3 | 5.2 |
| 1 | {"subsample": 0.7, "n_estimators": 100, "learning_rate": 0.05, "l2_leaf_reg": 5.0, "depth": 8} | 6 | 7 | 7 | 5 | 5 | 6.0 |

## Every algorithm in every outer fold

| outer_fold | estimator | selected | inner_log_loss | params | outer_log_loss | outer_roc_auc | train_roc_auc | overfit_gap_roc_auc |
|---|---|---|---|---|---|---|---|---|
| 0 | xgboost | False | 0.2555 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | 0.1077 | 0.9938 | 0.9745 | -0.0193 |
| 0 | logistic | False | 0.2627 | {"l1_ratio": 0.0, "C": 10.0} | 0.1068 | 0.9930 | 0.9626 | -0.0304 |
| 0 | random_forest | False | 0.2744 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.1194 | 0.9930 | 0.9778 | -0.0152 |
| 0 | catboost | True | 0.2531 | {"subsample": 0.7, "n_estimators": 300, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "depth": 6} | 0.1048 | 0.9936 | 0.9803 | -0.0134 |
| 0 | phylop_only | False |  | {} | 0.5168 | 0.7973 | 0.8616 | 0.0642 |
| 1 | xgboost | False | 0.2512 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | 0.1468 | 0.9876 | 0.9771 | -0.0104 |
| 1 | logistic | False | 0.2543 | {"l1_ratio": 0.0, "C": 10.0} | 0.1498 | 0.9887 | 0.9661 | -0.0225 |
| 1 | random_forest | False | 0.2695 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.1610 | 0.9859 | 0.9800 | -0.0060 |
| 1 | catboost | True | 0.2456 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.1460 | 0.9884 | 0.9741 | -0.0143 |
| 1 | phylop_only | False |  | {} | 0.4746 | 0.8665 | 0.8550 | -0.0116 |
| 2 | xgboost | False | 0.2147 | {"subsample": 0.7, "reg_lambda": 5.0, "n_estimators": 300, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 0.2752 | 0.9563 | 0.9840 | 0.0277 |
| 2 | logistic | False | 0.2326 | {"l1_ratio": 0.0, "C": 1.0} | 0.2684 | 0.9558 | 0.9745 | 0.0188 |
| 2 | random_forest | False | 0.2351 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.2918 | 0.9517 | 0.9860 | 0.0343 |
| 2 | catboost | True | 0.2128 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.2712 | 0.9575 | 0.9814 | 0.0240 |
| 2 | phylop_only | False |  | {} | 0.4883 | 0.8600 | 0.8634 | 0.0034 |
| 3 | xgboost | True | 0.2134 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | 0.2732 | 0.9573 | 0.9828 | 0.0255 |
| 3 | logistic | False | 0.2196 | {"l1_ratio": 1.0, "C": 10.0} | 0.2913 | 0.9495 | 0.9748 | 0.0253 |
| 3 | random_forest | False | 0.2275 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.3029 | 0.9477 | 0.9861 | 0.0384 |
| 3 | catboost | False | 0.2150 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.2728 | 0.9553 | 0.9807 | 0.0254 |
| 3 | phylop_only | False |  | {} | 0.4300 | 0.8733 | 0.8528 | -0.0205 |
| 4 | xgboost | False | 0.2090 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | 0.3142 | 0.9282 | 0.9844 | 0.0563 |
| 4 | logistic | False | 0.2087 | {"l1_ratio": 0.5, "C": 1.0} | 0.3411 | 0.9172 | 0.9781 | 0.0609 |
| 4 | random_forest | False | 0.2332 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.3270 | 0.9196 | 0.9868 | 0.0673 |
| 4 | catboost | True | 0.2071 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3145 | 0.9268 | 0.9825 | 0.0556 |
| 4 | phylop_only | False |  | {} | 0.4749 | 0.8181 | 0.8594 | 0.0414 |

## Search-range and overfit checks

Winners at the edge of the search range (the range may be too small there):

- xgboost `max_depth` = 3 (smallest value tried) won in 5/5 folds: the best value may be lower, consider extending the range.
- xgboost `min_child_weight` = 1 (smallest value tried) won in 1/5 folds: the best value may be lower, consider extending the range.
- xgboost `subsample` = 0.9 (largest value tried) won in 4/5 folds: the best value may be higher, consider extending the range.
- xgboost `subsample` = 0.7 (smallest value tried) won in 1/5 folds: the best value may be lower, consider extending the range.
- xgboost `colsample_bytree` = 0.9 (largest value tried) won in 1/5 folds: the best value may be higher, consider extending the range.
- xgboost `colsample_bytree` = 0.7 (smallest value tried) won in 4/5 folds: the best value may be lower, consider extending the range.
- xgboost `reg_lambda` = 5.0 (largest value tried) won in 1/5 folds: the best value may be higher, consider extending the range.
- logistic `C` = 10.0 (largest value tried) won in 3/5 folds: the best value may be higher, consider extending the range.
- logistic `l1_ratio` = 1.0 (largest value tried) won in 1/5 folds: the best value may be higher, consider extending the range.
- logistic `l1_ratio` = 0.0 (smallest value tried) won in 3/5 folds: the best value may be lower, consider extending the range.
- random_forest `max_depth` = 10 (largest value tried) won in 5/5 folds: the best value may be higher, consider extending the range.
- random_forest `min_samples_leaf` = 10 (largest value tried) won in 5/5 folds: the best value may be higher, consider extending the range.
- catboost `n_estimators` = 400 (largest value tried) won in 4/5 folds: the best value may be higher, consider extending the range.
- catboost `depth` = 4 (smallest value tried) won in 4/5 folds: the best value may be lower, consider extending the range.
- catboost `learning_rate` = 0.03 (smallest value tried) won in 4/5 folds: the best value may be lower, consider extending the range.
- catboost `l2_leaf_reg` = 1.0 (smallest value tried) won in 1/5 folds: the best value may be lower, consider extending the range.
- catboost `subsample` = 0.7 (smallest value tried) won in 1/5 folds: the best value may be lower, consider extending the range.

`overfit_gap_roc_auc` = in-sample ROC-AUC minus outer-test ROC-AUC. Large gaps are normal for flexible
models (random forests memorise their training rows); hyperparameters are chosen by held-out-gene
log-loss, so a setting that overfits (for example too many trees) loses in the inner search.

## Search spaces

### xgboost

```json
{
  "n_estimators": [
    100,
    150,
    200,
    250,
    300,
    350,
    400
  ],
  "max_depth": [
    3,
    4,
    5,
    6
  ],
  "learning_rate": [
    0.03,
    0.05,
    0.1
  ],
  "min_child_weight": [
    1,
    5,
    10
  ],
  "subsample": [
    0.7,
    0.8,
    0.9
  ],
  "colsample_bytree": [
    0.7,
    0.8,
    0.9
  ],
  "reg_lambda": [
    0.5,
    1.0,
    5.0
  ]
}
```

### logistic

```json
{
  "C": [
    0.01,
    0.1,
    1.0,
    10.0
  ],
  "l1_ratio": [
    0.0,
    0.5,
    1.0
  ]
}
```

### random_forest

```json
{
  "n_estimators": [
    100,
    150,
    200,
    250,
    300,
    350,
    400
  ],
  "max_depth": [
    4,
    6,
    10,
    null
  ],
  "min_samples_leaf": [
    1,
    5,
    10
  ],
  "max_features": [
    "sqrt",
    0.5,
    0.8
  ]
}
```

### catboost

```json
{
  "n_estimators": [
    100,
    150,
    200,
    250,
    300,
    350,
    400
  ],
  "depth": [
    4,
    6,
    8
  ],
  "learning_rate": [
    0.03,
    0.05,
    0.1
  ],
  "l2_leaf_reg": [
    1.0,
    3.0,
    5.0
  ],
  "subsample": [
    0.7,
    0.8,
    0.9
  ]
}
```

## Files

- `comparison.csv`: the results table above.
- `ece.csv`: the ECE table above.
- `missense.csv`: the missense-only table above.
- `brca_excluded.csv`: the all-genes vs excl. BRCA1/2 table above.
- `per_gene.csv`: metrics inside every held-out gene (SELECTED pipeline).
- `platt_check.csv`: raw vs Platt vs isotonic.
- `selected_per_outer_fold.csv`: the algorithm and hyperparameters chosen in each outer fold.
- `every_algorithm_per_outer_fold.csv`: every algorithm's inner winner and outer score per fold.
- `tuning_trials.csv`: every inner trial of every algorithm and outer fold.
- `config.json`: settings and search spaces.

The deployable model is chosen separately on all data: `logs/final/algorithm_selection/`.
