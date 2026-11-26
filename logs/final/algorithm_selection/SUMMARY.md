# Which algorithm to deploy

Written 2026-11-26T16:25 (git commit: aaf8520).
Protocol: `docs/NESTED_CV.md`.

## How it was chosen

The same rule the nested CV scored, run once on **all** labelled data
(11563 variants, 137 genes, 5 gene folds):

1. Each algorithm runs a random search (12 trials, seed 42).
2. A trial is scored by gene-grouped CV: mean log-loss over the folds (lower is better).
3. The algorithm whose best trial has the lowest log-loss is selected, with that trial's hyperparameters.

## Result: **catboost**

- hyperparameters: `{"subsample": 0.7, "n_estimators": 300, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "depth": 6}`
- tune log-loss: 0.2220 (optimistic: it was picked for being lowest, do not report it)

| estimator | inner_log_loss | n_estimators | params | selected |
|---|---|---|---|---|
| xgboost | 0.2228 | 300.0000 | {"subsample": 0.7, "reg_lambda": 5.0, "n_estimators": 300, "min_child_weight": 1, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.9} | False |
| logistic | 0.2311 |  | {"l1_ratio": 0.0, "C": 10.0} | False |
| random_forest | 0.2404 | 300.0000 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | False |
| catboost | 0.2220 | 300.0000 | {"subsample": 0.7, "n_estimators": 300, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "depth": 6} | True |

## Decision threshold (tuned for the deployed model)

The winner was rerun leaving each gene fold out in turn, giving an out-of-fold probability for every
labelled variant (made by models that never saw that gene). The cutoff was tuned on those
probabilities with method `youden`: **0.521**.
Log-loss and ROC-AUC do not depend on the cutoff; it only changes the hard labels.

| rule | threshold | accuracy | precision | recall | f1 | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|
| fixed 0.5 | 0.5000 | 0.9123 | 0.9222 | 0.9178 | 0.9200 | 4719 | 492 | 522 | 5830 |
| tuned (youden) | 0.5210 | 0.9130 | 0.9266 | 0.9140 | 0.9203 | 4751 | 460 | 546 | 5806 |

The tuned row is slightly optimistic (the cutoff was fitted on the same out-of-fold predictions it is scored on).

## Confusion matrix at the deployed threshold (0.521)

All 11563 labelled variants, each predicted by a model that never saw its gene (rows = truth):

| | predicted benign | predicted pathogenic |
|---|---|---|
| benign | 4751 | 460 |
| pathogenic | 546 | 5806 |

## Feature importance of the deployed configuration

The winner's own measure (not comparable across algorithms; compare the ranking), mean and std over the
5 out-of-fold refits. Top 10; all features in `feature_importance.csv`.

| feature | mean | std |
|---|---|---|
| variant_type | 39.4006 | 1.7402 |
| phylop_100way | 15.7540 | 0.4410 |
| closest_feature_type | 8.7108 | 0.4539 |
| protein_position | 6.5674 | 1.1532 |
| grantham | 6.2270 | 0.7451 |
| relative_protein_position | 5.7080 | 0.7959 |
| blosum62 | 4.9439 | 1.4411 |
| ReferenceAlleleVCF | 3.0062 | 0.3051 |
| AlternateAlleleVCF | 2.7230 | 0.3881 |
| distance_to_closest_feature | 2.7064 | 0.4001 |

## Do not report these numbers as performance

The hyperparameters and the threshold were chosen on these same predictions, so the numbers above are slightly
optimistic. Performance is the **SELECTED pipeline** row of `logs/nested_cv/compare/SUMMARY.md`.

## Files

- `per_algorithm.csv`, `tuning_trials.csv`, `config.json`, `threshold.csv` (includes the confusion counts),
  `feature_importance.csv`.
