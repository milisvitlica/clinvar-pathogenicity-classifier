# Which algorithm to deploy

Written 2026-11-25T23:37 (git commit: 053ff54).
Protocol: `docs/NESTED_CV.md`.

## How it was chosen

The same rule the nested CV scored, run once on **all** labelled data
(11563 variants, 137 genes, 5 gene folds):

1. Each algorithm runs a random search (12 trials, seed 42).
2. A trial is scored by gene-grouped CV: mean log-loss over the folds (lower is better).
3. The algorithm whose best trial has the lowest log-loss is selected, with that trial's hyperparameters.

## Result: **catboost**

- hyperparameters: `{"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4}`
- tune log-loss: 0.3998 (optimistic: it was picked for being lowest, do not report it)

| estimator | inner_log_loss | n_estimators | params | selected |
|---|---|---|---|---|
| xgboost | 0.4105 | 300.0000 | {"subsample": 0.9, "reg_lambda": 1.0, "n_estimators": 300, "min_child_weight": 5, "max_depth": 3, "learning_rate": 0.05, "colsample_bytree": 0.7} | False |
| logistic | 0.4679 |  | {"l1_ratio": 0.0, "C": 0.1} | False |
| random_forest | 0.4272 | 300.0000 | {"n_estimators": 300, "min_samples_leaf": 10, "max_features": 0.5, "max_depth": 10} | False |
| catboost | 0.3998 | 400.0000 | {"subsample": 0.8, "n_estimators": 400, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "depth": 4} | True |

## Decision threshold (tuned for the deployed model)

The winner was rerun leaving each gene fold out in turn, giving an out-of-fold probability for every
labelled variant (made by models that never saw that gene). The cutoff was tuned on those
probabilities with method `youden`: **0.507**.
Log-loss and ROC-AUC do not depend on the cutoff; it only changes the hard labels.

| rule | threshold | accuracy | precision | recall | f1 | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|
| fixed 0.5 | 0.5000 | 0.8202 | 0.8345 | 0.8391 | 0.8368 | 4154 | 1057 | 1022 | 5330 |
| tuned (youden) | 0.5069 | 0.8215 | 0.8377 | 0.8372 | 0.8375 | 4181 | 1030 | 1034 | 5318 |

The tuned row is slightly optimistic (the cutoff was fitted on the same out-of-fold predictions it is scored on).

## Confusion matrix at the deployed threshold (0.507)

All 11563 labelled variants, each predicted by a model that never saw its gene (rows = truth):

| | predicted benign | predicted pathogenic |
|---|---|---|
| benign | 4181 | 1030 |
| pathogenic | 1034 | 5318 |

## Feature importance of the deployed configuration

The winner's own measure (not comparable across algorithms; compare the ranking), mean and std over the
5 out-of-fold refits. Top 10; all features in `feature_importance.csv`.

| feature | mean | std |
|---|---|---|
| phylop_100way | 45.2269 | 1.4499 |
| AlternateAlleleVCF | 11.6005 | 1.7090 |
| closest_feature_type | 10.2667 | 1.4287 |
| protein_position | 9.2817 | 1.3364 |
| ReferenceAlleleVCF | 8.6890 | 1.6565 |
| relative_protein_position | 6.7303 | 0.9236 |
| has_protein_position | 2.7011 | 0.9320 |
| distance_to_closest_feature | 2.4826 | 0.5779 |
| in_region | 0.8308 | 0.2319 |
| in_disulfide | 0.7769 | 0.2491 |

## Do not report these numbers as performance

The hyperparameters and the threshold were chosen on these same predictions, so the numbers above are slightly
optimistic. Performance is the **SELECTED pipeline** row of `logs/nested_cv/compare/SUMMARY.md`.

## Files

- `per_algorithm.csv`, `tuning_trials.csv`, `config.json`, `threshold.csv` (includes the confusion counts),
  `feature_importance.csv`.
