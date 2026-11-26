# Nested CV comparing all algorithms

Written 2026-11-25T23:23 (git commit: 053ff54).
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

> **CAVEAT: phyloP conservation is the dominant feature and is partly circular: ClinVar labellers use conservation as supporting evidence (ACMG PP3/BP4), so some of its lift is labellers agreeing with themselves. The pooled scores are also flattered by easy variant classes (nonsense variants are almost all pathogenic, synonymous almost all benign), while most VUS are missense. Read the pooled scores as optimistic for VUS; they are not broken down by variant class.**

## How it works

In every outer fold each algorithm tunes itself on the outer-train genes; the algorithm whose best
hyperparameters have the **lowest inner log-loss** is *selected* for that fold. All algorithms are
then refit and scored on the outer test fold. So:

- the **SELECTED pipeline** row is the honest score of the whole procedure (choose algorithm, tune, fit);
- the per-algorithm rows are descriptive, on the same folds, and must not be used to pick the winner.

## Results (outer test folds, mean and std over 5 folds)

| who | times_selected | log_loss_mean | log_loss_std | roc_auc_mean | roc_auc_std | brier_mean | overfit_gap_roc_auc_mean |
|---|---|---|---|---|---|---|---|
| xgboost | 0 | 0.4104 | 0.0193 | 0.8881 | 0.0148 | 0.1309 | 0.0385 |
| logistic | 0 | 0.4735 | 0.0307 | 0.8407 | 0.0330 | 0.1524 | 0.0386 |
| random_forest | 0 | 0.4279 | 0.0197 | 0.8795 | 0.0130 | 0.1364 | 0.0707 |
| catboost | 5 | 0.3998 | 0.0240 | 0.8936 | 0.0214 | 0.1268 | 0.0304 |
| phylop_only (baseline) | 0 | 0.4769 | 0.0313 | 0.8430 | 0.0334 | 0.1543 | 0.0154 |
| SELECTED pipeline | 5 | 0.3998 | 0.0240 | 0.8936 | 0.0214 | 0.1268 | 0.0304 |

Times each algorithm was selected: catboost 5/5.

## Calibration: ECE (pooled out-of-fold predictions, lower is better)

ECE = average gap between predicted probability and the observed pathogenic rate, over 10 equal-count bins.
`variant` weights every variant equally (BRCA1/2 dominate); `gene` gives every gene equal weight.
About 0.02-0.03 is good; above about 0.05 deserves attention. Gene-weighted ECE is usually higher.

| who | ece_all_variant | ece_all_gene | ece_excl_BRCA1_2_variant | ece_excl_BRCA1_2_gene |
|---|---|---|---|---|
| xgboost | 0.0235 | 0.0483 | 0.0234 | 0.0498 |
| logistic | 0.0253 | 0.0401 | 0.0184 | 0.0411 |
| random_forest | 0.0255 | 0.0414 | 0.0172 | 0.0441 |
| catboost | 0.0181 | 0.0437 | 0.0250 | 0.0486 |
| phylop_only (baseline) | 0.0307 | 0.0446 | 0.0319 | 0.0374 |
| SELECTED pipeline | 0.0181 | 0.0437 | 0.0250 | 0.0486 |

## SELECTED pipeline: all genes vs excluding BRCA1/BRCA2

BRCA1/2 hold a large share of the variants, so pooled scores lean on them. `by_fold_*` pools the variants
inside each outer fold; `per_gene_*` scores each held-out gene separately (genes with too few variants, or
only one class for ROC-AUC, are skipped; `n_genes` = how many were scored). `log_loss_skill` = 1 minus
log-loss relative to always predicting the fold's pathogenic rate (higher is better, 0 = no skill).

| view | metric | by_fold_mean | by_fold_std | per_gene_mean | per_gene_median | n_genes |
|---|---|---|---|---|---|---|
| all genes | roc_auc | 0.8936 | 0.0214 | 0.8635 | 0.8790 | 72 |
| all genes | log_loss | 0.3998 | 0.0240 | 0.4667 | 0.4359 | 76 |
| all genes | brier | 0.1268 | 0.0091 | 0.1509 | 0.1355 | 76 |
| all genes | log_loss_skill | 0.3722 | 0.0527 |  |  | 0 |
| excl. BRCA1/BRCA2 | roc_auc | 0.8627 | 0.0565 | 0.8619 | 0.8751 | 70 |
| excl. BRCA1/BRCA2 | log_loss | 0.4474 | 0.0893 | 0.4694 | 0.4446 | 74 |
| excl. BRCA1/BRCA2 | brier | 0.1437 | 0.0310 | 0.1519 | 0.1420 | 74 |
| excl. BRCA1/BRCA2 | log_loss_skill | 0.3071 | 0.1159 |  |  | 0 |

Every gene's metrics: `per_gene.csv`. The 10 genes with the highest log-loss (worst predicted):

| gene | fold | n | n_pathogenic | prevalence | roc_auc | log_loss | brier |
|---|---|---|---|---|---|---|---|
| DICER1 | 4 | 87 | 32 | 0.3678 | 0.6966 | 1.0353 | 0.3589 |
| JAK3 | 0 | 22 | 9 | 0.4091 | 0.5128 | 0.8564 | 0.3034 |
| TCF4 | 2 | 40 | 13 | 0.3250 | 0.8262 | 0.8147 | 0.2894 |
| SLC26A4 | 1 | 22 | 13 | 0.5909 | 0.5897 | 0.7811 | 0.2311 |
| SGCA | 4 | 32 | 28 | 0.8750 |  | 0.7781 | 0.2603 |
| SOS1 | 3 | 57 | 14 | 0.2456 | 0.8654 | 0.7675 | 0.2687 |
| GP1BA | 0 | 20 | 13 | 0.6500 | 0.8462 | 0.7583 | 0.2620 |
| DCLRE1C | 1 | 34 | 21 | 0.6176 | 0.6923 | 0.7507 | 0.2453 |
| PIK3CD | 2 | 36 | 12 | 0.3333 | 0.8056 | 0.7421 | 0.2573 |
| APC | 2 | 57 | 35 | 0.6140 | 0.7286 | 0.7256 | 0.2414 |

## Is Platt scaling worth it?

Raw probabilities vs Platt and isotonic recalibration. The calibration maps are fitted on the other outer
folds, so they are scored on genes they never saw. Lower is better for every column.

| view | method | log_loss | log_loss_std | per_gene_log_loss | brier | ece | ece_gene_weighted |
|---|---|---|---|---|---|---|---|
| all genes | raw | 0.3998 | 0.0240 | 0.4667 | 0.1268 | 0.0181 | 0.0437 |
| all genes | platt | 0.4082 | 0.0315 | 0.4747 | 0.1293 | 0.0185 | 0.0514 |
| all genes | isotonic | 0.4233 | 0.0495 | 0.4975 | 0.1302 | 0.0188 | 0.0544 |
| excl. BRCA1/BRCA2 | raw | 0.4474 | 0.0893 | 0.4694 | 0.1437 | 0.0250 | 0.0486 |
| excl. BRCA1/BRCA2 | platt | 0.4543 | 0.0840 | 0.4776 | 0.1462 | 0.0340 | 0.0533 |
| excl. BRCA1/BRCA2 | isotonic | 0.4699 | 0.0818 | 0.5010 | 0.1468 | 0.0317 | 0.0560 |

Per-fold change in log-loss (negative = recalibration helped):

| fold | raw_log_loss | platt_minus_raw | isotonic_minus_raw |
|---|---|---|---|
| 0 | 0.3829 | 0.0028 | 0.0031 |
| 1 | 0.3854 | 0.0018 | 0.0031 |
| 2 | 0.4326 | 0.0250 | 0.0594 |
| 3 | 0.3800 | 0.0083 | 0.0097 |
| 4 | 0.4183 | 0.0037 | 0.0419 |

Calibration slope and intercept of the raw scores (ideal: slope 1, intercept 0):

| scope | slope | intercept |
|---|---|---|
| fold 0 | 1.4133 | 0.2887 |
| fold 1 | 1.1732 | 0.0015 |
| fold 2 | 0.9655 | -0.5902 |
| fold 3 | 0.9829 | 0.7261 |
| fold 4 | 0.8051 | 0.2757 |
| pooled | 1.0153 | 0.0561 |

**Verdict:** Platt lowered log-loss in 0/5 folds (mean change in log-loss +0.0083, negative = better); raw pooled slope=1.02, intercept=+0.06. -> Platt does not help on average; keep the raw scores.

## What the model adds beyond the phylop_only baseline

The baseline is scored on the same outer folds but never selected. Paired by outer fold; `gain` = selected minus baseline (log-loss/Brier: negative is better; ROC-AUC: positive is better).

| outer_fold | selected_log_loss | baseline_log_loss | log_loss_gain | selected_roc_auc | baseline_roc_auc | roc_auc_gain | selected_brier | baseline_brier | brier_gain |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.3829 | 0.5168 | -0.1339 | 0.9115 | 0.7973 | 0.1142 | 0.1201 | 0.1689 | -0.0489 |
| 1 | 0.3854 | 0.4746 | -0.0892 | 0.9071 | 0.8665 | 0.0406 | 0.1217 | 0.1520 | -0.0302 |
| 2 | 0.4326 | 0.4883 | -0.0557 | 0.9002 | 0.8600 | 0.0403 | 0.1401 | 0.1587 | -0.0186 |
| 3 | 0.3800 | 0.4300 | -0.0500 | 0.8911 | 0.8733 | 0.0178 | 0.1197 | 0.1398 | -0.0201 |
| 4 | 0.4183 | 0.4749 | -0.0567 | 0.8579 | 0.8181 | 0.0399 | 0.1323 | 0.1519 | -0.0196 |
| mean | 0.3998 | 0.4769 | -0.0771 | 0.8936 | 0.8430 | 0.0505 | 0.1268 | 0.1543 | -0.0275 |


## Selected algorithm and hyperparameters per outer fold

`gap_to_next_algorithm` is the inner log-loss lead over the second-best algorithm (small = a toss-up).

| outer_fold | estimator | inner_log_loss | gap_to_next_algorithm | params | outer_log_loss | outer_roc_auc | train_roc_auc |
|---|---|---|---|---|---|---|---|
| 0 | catboost | 0.4116 | 0.0063 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3829 | 0.9115 | 0.9191 |
| 1 | catboost | 0.4163 | 0.0037 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3854 | 0.9071 | 0.9218 |
| 2 | catboost | 0.3958 | 0.0164 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.4326 | 0.9002 | 0.9266 |
| 3 | catboost | 0.4104 | 0.0133 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3800 | 0.8911 | 0.9247 |
| 4 | catboost | 0.4052 | 0.0155 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.4183 | 0.8579 | 0.9278 |

## Are the winning hyperparameters consistent across folds?

Every outer fold scored the **same** candidate list, so the winners can be compared directly.
`near_best` = how many of the candidates were within 0.005 inner log-loss of the fold's best
(many = a flat surface, so different winners are mostly noise and the exact choice hardly matters).

### Which algorithm won each fold

| outer_fold | estimator | gap_to_next_algorithm |
|---|---|---|
| 0 | catboost | 0.0063 |
| 1 | catboost | 0.0037 |
| 2 | catboost | 0.0164 |
| 3 | catboost | 0.0133 |
| 4 | catboost | 0.0155 |

### Agreement per hyperparameter (most common winning value)

| estimator | param | most_common | folds_agreeing | distinct_values |
|---|---|---|---|---|
| xgboost | subsample | 0.7 | 3/5 | 2 |
| xgboost | reg_lambda | 5.0 | 5/5 | 1 |
| xgboost | n_estimators | 300 | 3/5 | 2 |
| xgboost | min_child_weight | 1 | 3/5 | 2 |
| xgboost | max_depth | 3 | 5/5 | 1 |
| xgboost | learning_rate | 0.05 | 5/5 | 1 |
| xgboost | colsample_bytree | 0.9 | 5/5 | 1 |
| logistic | l1_ratio | 0.0 | 3/5 | 3 |
| logistic | C | 0.01 | 3/5 | 2 |
| random_forest | n_estimators | 300 | 4/5 | 2 |
| random_forest | min_samples_leaf | 10 | 4/5 | 2 |
| random_forest | max_features | 0.5 | 4/5 | 2 |
| random_forest | max_depth | 10 | 4/5 | 2 |
| catboost | subsample | 0.8 | 5/5 | 1 |
| catboost | n_estimators | 400 | 5/5 | 1 |
| catboost | learning_rate | 0.03 | 5/5 | 1 |
| catboost | l2_leaf_reg | 3.0 | 5/5 | 1 |
| catboost | depth | 4 | 5/5 | 1 |

### How flat is the search surface?

| estimator | n_candidates | near_best_within_0.005 |
|---|---|---|
| xgboost | 12 | 6,6,3,7,4 |
| logistic | 12 | 11,5,5,4,11 |
| random_forest | 12 | 3,2,1,2,1 |
| catboost | 12 | 3,3,2,2,1 |

### xgboost: winning set in each outer fold

| outer_fold | inner_log_loss | subsample | reg_lambda | n_estimators | min_child_weight | max_depth | learning_rate | colsample_bytree |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.4179 | 0.7000 | 5.0000 | 300 | 1 | 3 | 0.0500 | 0.9000 |
| 1 | 0.4199 | 0.7000 | 5.0000 | 300 | 1 | 3 | 0.0500 | 0.9000 |
| 2 | 0.4122 | 0.9000 | 5.0000 | 250 | 5 | 3 | 0.0500 | 0.9000 |
| 3 | 0.4237 | 0.7000 | 5.0000 | 300 | 1 | 3 | 0.0500 | 0.9000 |
| 4 | 0.4207 | 0.9000 | 5.0000 | 250 | 5 | 3 | 0.0500 | 0.9000 |

### xgboost: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 9 | {"subsample": 0.7, "reg_lambda": 5.0, "n_estimators": 300, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 1 | 1 | 3 | 1 | 3 | 1.8 |
| 1 | {"subsample": 0.9, "reg_lambda": 5.0, "n_estimators": 250, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 2 | 5 | 1 | 3 | 1 | 2.4 |
| 0 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | 3 | 2 | 2 | 5 | 2 | 2.8 |
| 11 | {"subsample": 0.8, "reg_lambda": 5.0, "n_estimators": 250, "min_child_weight": 5, "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.9} | 4 | 3 | 6 | 2 | 4 | 3.8 |
| 6 | {"subsample": 0.8, "reg_lambda": 0.5, "n_estimators": 100, "min_child_weight": 5, "max_depth": 5, "learning_rate": 0.05, "colsample_bytree": 0.9} | 6 | 4 | 4 | 6 | 6 | 5.2 |

### logistic: winning set in each outer fold

| outer_fold | inner_log_loss | l1_ratio | C |
|---|---|---|---|
| 0 | 0.4608 | 1.0000 | 0.1000 |
| 1 | 0.4776 | 0.0000 | 0.0100 |
| 2 | 0.4714 | 0.5000 | 0.0100 |
| 3 | 0.4792 | 0.0000 | 0.0100 |
| 4 | 0.4709 | 0.0000 | 0.1000 |

### logistic: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 0 | {"l1_ratio": 0.0, "C": 0.01} | 6 | 1 | 2 | 1 | 7 | 3.4 |
| 5 | {"l1_ratio": 1.0, "C": 0.1} | 1 | 6 | 4 | 3 | 3 | 3.4 |
| 4 | {"l1_ratio": 0.5, "C": 0.1} | 2 | 5 | 5 | 4 | 2 | 3.6 |
| 3 | {"l1_ratio": 0.0, "C": 0.1} | 3 | 4 | 6 | 6 | 1 | 4.0 |
| 1 | {"l1_ratio": 0.5, "C": 0.01} | 5 | 2 | 1 | 2 | 11 | 4.2 |

### random_forest: winning set in each outer fold

| outer_fold | inner_log_loss | n_estimators | min_samples_leaf | max_features | max_depth |
|---|---|---|---|---|---|
| 0 | 0.4323 | 250 | 5 | sqrt | None |
| 1 | 0.4422 | 300 | 10 | 0.5000 | 10 |
| 2 | 0.4271 | 300 | 10 | 0.5000 | 10 |
| 3 | 0.4374 | 300 | 10 | 0.5000 | 10 |
| 4 | 0.4405 | 300 | 10 | 0.5000 | 10 |

### random_forest: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 0 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 2 | 1 | 1 | 1 | 1 | 1.2 |
| 6 | {"n_estimators": 250, "min_samples_leaf": 5, "max_features": "sqrt", "max_depth": null} | 1 | 2 | 2 | 2 | 2 | 1.8 |
| 5 | {"n_estimators": 150, "min_samples_leaf": 10, "max_features": 0.8, "max_depth": 10} | 3 | 3 | 4 | 3 | 3 | 3.2 |
| 2 | {"n_estimators": 400, "min_samples_leaf": 1, "max_features": 0.8, "max_depth": 6} | 4 | 5 | 3 | 6 | 4 | 4.4 |
| 4 | {"n_estimators": 250, "min_samples_leaf": 5, "max_features": 0.8, "max_depth": 6} | 6 | 4 | 5 | 5 | 5 | 5.0 |

### catboost: winning set in each outer fold

| outer_fold | inner_log_loss | subsample | n_estimators | learning_rate | l2_leaf_reg | depth |
|---|---|---|---|---|---|---|
| 0 | 0.4116 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |
| 1 | 0.4163 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |
| 2 | 0.3958 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |
| 3 | 0.4104 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |
| 4 | 0.4052 | 0.8000 | 400 | 0.0300 | 3.0000 | 4 |

### catboost: the 5 candidates with the best average rank (rank 1 = best in that fold)

| trial | params | rank_fold_0 | rank_fold_1 | rank_fold_2 | rank_fold_3 | rank_fold_4 | avg_rank |
|---|---|---|---|---|---|---|---|
| 10 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 1 | 1 | 1 | 1 | 1 | 1.0 |
| 8 | {"subsample": 0.7, "n_estimators": 350, "learning_rate": 0.03, "l2_leaf_reg": 1.0, "depth": 8} | 2 | 2 | 2 | 2 | 3 | 2.2 |
| 9 | {"subsample": 0.7, "n_estimators": 300, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "depth": 6} | 3 | 3 | 3 | 3 | 2 | 2.8 |
| 0 | {"subsample": 0.7, "n_estimators": 350, "learning_rate": 0.05, "l2_leaf_reg": 5.0, "depth": 8} | 4 | 4 | 4 | 4 | 4 | 4.0 |
| 2 | {"subsample": 0.7, "n_estimators": 150, "learning_rate": 0.1, "l2_leaf_reg": 1.0, "depth": 6} | 5 | 6 | 5 | 5 | 6 | 5.4 |

## Every algorithm in every outer fold

| outer_fold | estimator | selected | inner_log_loss | params | outer_log_loss | outer_roc_auc | train_roc_auc | overfit_gap_roc_auc |
|---|---|---|---|---|---|---|---|---|
| 0 | xgboost | False | 0.4179 | {"subsample": 0.7, "reg_lambda": 5.0, "n_estimators": 300, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 0.4115 | 0.8990 | 0.9247 | 0.0258 |
| 0 | logistic | False | 0.4608 | {"l1_ratio": 1.0, "C": 0.1} | 0.5166 | 0.7948 | 0.8799 | 0.0851 |
| 0 | random_forest | False | 0.4323 | {"n_estimators": 250, "min_samples_leaf": 5, "max_features": "sqrt", "max_depth": null} | 0.4486 | 0.8789 | 0.9632 | 0.0844 |
| 0 | catboost | True | 0.4116 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3829 | 0.9115 | 0.9191 | 0.0076 |
| 0 | phylop_only | False |  | {} | 0.5168 | 0.7973 | 0.8616 | 0.0642 |
| 1 | xgboost | False | 0.4199 | {"subsample": 0.7, "reg_lambda": 5.0, "n_estimators": 300, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 0.4169 | 0.8891 | 0.9272 | 0.0382 |
| 1 | logistic | False | 0.4776 | {"l1_ratio": 0.0, "C": 0.01} | 0.4756 | 0.8548 | 0.8771 | 0.0223 |
| 1 | random_forest | False | 0.4422 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.4211 | 0.8886 | 0.9455 | 0.0568 |
| 1 | catboost | True | 0.4163 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3854 | 0.9071 | 0.9218 | 0.0147 |
| 1 | phylop_only | False |  | {} | 0.4746 | 0.8665 | 0.8550 | -0.0116 |
| 2 | xgboost | False | 0.4122 | {"subsample": 0.9, "reg_lambda": 5.0, "n_estimators": 250, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 0.4326 | 0.8985 | 0.9264 | 0.0278 |
| 2 | logistic | False | 0.4714 | {"l1_ratio": 0.5, "C": 0.01} | 0.4714 | 0.8722 | 0.8799 | 0.0076 |
| 2 | random_forest | False | 0.4271 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.4477 | 0.8891 | 0.9487 | 0.0596 |
| 2 | catboost | True | 0.3958 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.4326 | 0.9002 | 0.9266 | 0.0264 |
| 2 | phylop_only | False |  | {} | 0.4883 | 0.8600 | 0.8634 | 0.0034 |
| 3 | xgboost | False | 0.4237 | {"subsample": 0.7, "reg_lambda": 5.0, "n_estimators": 300, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 0.3795 | 0.8911 | 0.9273 | 0.0362 |
| 3 | logistic | False | 0.4792 | {"l1_ratio": 0.0, "C": 0.01} | 0.4298 | 0.8637 | 0.8744 | 0.0106 |
| 3 | random_forest | False | 0.4374 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.4039 | 0.8831 | 0.9474 | 0.0643 |
| 3 | catboost | True | 0.4104 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.3800 | 0.8911 | 0.9247 | 0.0336 |
| 3 | phylop_only | False |  | {} | 0.4300 | 0.8733 | 0.8528 | -0.0205 |
| 4 | xgboost | False | 0.4207 | {"subsample": 0.9, "reg_lambda": 5.0, "n_estimators": 250, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | 0.4117 | 0.8627 | 0.9270 | 0.0643 |
| 4 | logistic | False | 0.4709 | {"l1_ratio": 0.0, "C": 0.1} | 0.4743 | 0.8177 | 0.8850 | 0.0673 |
| 4 | random_forest | False | 0.4405 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | 0.4180 | 0.8575 | 0.9458 | 0.0882 |
| 4 | catboost | True | 0.4052 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | 0.4183 | 0.8579 | 0.9278 | 0.0699 |
| 4 | phylop_only | False |  | {} | 0.4749 | 0.8181 | 0.8594 | 0.0414 |

## Search-range and overfit checks

Winners at the edge of the search range (the range may be too small there):

- xgboost `max_depth` = 3 (smallest value tried) won in 5/5 folds: the best value may be lower, consider extending the range.
- xgboost `min_child_weight` = 1 (smallest value tried) won in 3/5 folds: the best value may be lower, consider extending the range.
- xgboost `subsample` = 0.9 (largest value tried) won in 2/5 folds: the best value may be higher, consider extending the range.
- xgboost `subsample` = 0.7 (smallest value tried) won in 3/5 folds: the best value may be lower, consider extending the range.
- xgboost `colsample_bytree` = 0.9 (largest value tried) won in 5/5 folds: the best value may be higher, consider extending the range.
- xgboost `reg_lambda` = 5.0 (largest value tried) won in 5/5 folds: the best value may be higher, consider extending the range.
- logistic `C` = 0.01 (smallest value tried) won in 3/5 folds: the best value may be lower, consider extending the range.
- logistic `l1_ratio` = 1.0 (largest value tried) won in 1/5 folds: the best value may be higher, consider extending the range.
- logistic `l1_ratio` = 0.0 (smallest value tried) won in 3/5 folds: the best value may be lower, consider extending the range.
- random_forest `max_depth` = 10 (largest value tried) won in 4/5 folds: the best value may be higher, consider extending the range.
- random_forest `min_samples_leaf` = 10 (largest value tried) won in 4/5 folds: the best value may be higher, consider extending the range.
- catboost `n_estimators` = 400 (largest value tried) won in 5/5 folds: the best value may be higher, consider extending the range.
- catboost `depth` = 4 (smallest value tried) won in 5/5 folds: the best value may be lower, consider extending the range.
- catboost `learning_rate` = 0.03 (smallest value tried) won in 5/5 folds: the best value may be lower, consider extending the range.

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
- `brca_excluded.csv`: the all-genes vs excl. BRCA1/2 table above.
- `per_gene.csv`: metrics inside every held-out gene (SELECTED pipeline).
- `platt_check.csv`: raw vs Platt vs isotonic.
- `selected_per_outer_fold.csv`: the algorithm and hyperparameters chosen in each outer fold.
- `every_algorithm_per_outer_fold.csv`: every algorithm's inner winner and outer score per fold.
- `tuning_trials.csv`: every inner trial of every algorithm and outer fold.
- `config.json`: settings and search spaces.

The deployable model is chosen separately on all data: `logs/final/algorithm_selection/`.
