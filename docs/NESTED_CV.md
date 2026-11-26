# How algorithms and hyperparameters are chosen

Everything is decided by one rule, **lowest mean log-loss on held-out genes**, applied in two places:

| | **A. Evaluate** (`run_nested_cv.py`) | **B. Deploy** (`run_final_tuning.py`, then `train_final_model.py`) |
|---|---|---|
| Question | How good is "choose algorithm, tune, fit" on genes it has never seen? | Which algorithm and hyperparameters do we ship? |
| Data | 5 outer folds, each held out once | all labelled variants |
| Winner | one **per outer fold** (algorithm + hyperparameters) | **one** (algorithm + hyperparameters + decision threshold) |
| Output | outer test scores: **report these** | the model; its own tune score is optimistic |
| Log | `logs/nested_cv/compare/` | `logs/final/algorithm_selection/` |

The nested CV does **not** produce the final hyperparameters. It scores the procedure; B then runs that same
procedure once on all the data.

## Data and folds

- Labelled rows only (pathogenic / benign). VUS are never used for training or tuning.
- Every **gene** is assigned to exactly one of 5 folds (`assign_cv_folds`: biggest genes first, keeping fold sizes
  and pathogenic counts even). A gene is never split across folds.
- The seed only reorders genes of equal size, so the biggest genes (BRCA2, BRCA1, RUNX1, PAH, MLH1) landed in five
  different folds for every seed we tried.

## A. One nested CV for all algorithms

```
for each OUTER fold k in 0..4:                     outer test = fold k (untouched until step 4)
    pool = the other 4 folds

    for each algorithm (XGBoost, logistic, random forest, CatBoost):
        1. SAMPLE   the same 12 random hyperparameter sets in every outer fold (fixed seed)
        2. INNER CV for each set, for each of the 4 pool folds j:
                        train on the other 3 pool folds, score on fold j  -> log-loss
                    set score = MEAN log-loss over the 4 folds
        3. BEST     the set with the lowest mean inner log-loss (first wins ties)

    SELECT   the algorithm whose best set has the lowest inner log-loss   <- algorithm choice
    4. REFIT every algorithm on the whole pool with its own best set, score the outer test fold
```

Two outer scores come out of every fold, and they answer different questions:

- **SELECTED pipeline**: the outer score of whichever algorithm the inner loop picked in that fold. It evaluates
  the whole procedure *including the algorithm choice*, so it is an honest estimate. **This is the number to report.**
- **Per algorithm**: each algorithm's own outer score on the same folds. Useful to see who is better and whether
  the inner loop picked sensibly, but choosing an algorithm *by these* would use the outer folds for selection
  (the old "run four nested CVs, then pick the best" design did exactly that).

Rules that keep it honest:

- Steps 1-3 and the algorithm choice only ever see the pool. The outer test fold chooses nothing.
- The selection metric is **inner log-loss** (a proper scoring rule: it rewards calibrated probabilities).
  ROC-AUC is logged but not used to choose.
- `n_estimators` is just another searched hyperparameter. No early stopping, no validation fold.
- No class weighting, so probabilities keep the training prevalence.
- **No threshold is tuned in the loop.** Hard-label metrics (precision, recall, accuracy, F1) use a fixed cutoff
  of 0.5. Log-loss, Brier and ROC-AUC do not depend on a cutoff. The deployed model's cutoff *is* tuned (section B).
- **Every outer fold scores the same 12 candidates** (one sampler seed), so the per-fold winners are comparable and
  `winner_consistency` can show whether they agree. (Earlier versions drew different candidates per fold, which made
  winners differ for no real reason.)
- Inner training uses 3 of 5 folds (60% of the data); the deploy search below uses 4 of 5 (80%).

## B. Choosing what to deploy

```
1. all labelled variants -> the same 5 gene folds
2. for each algorithm: the same 12 random sets, each scored by 5-fold gene CV (train on 4, score 1),
   set score = MEAN log-loss; keep the lowest
3. the algorithm with the lowest log-loss wins, with its hyperparameters
4. rerun the winner leaving each gene fold out -> an out-of-fold probability for every labelled variant
5. tune the decision threshold on those out-of-fold probabilities (Youden by default; f1 or fixed 0.5 optional)
6. fit the winner on ALL labelled variants, save it with its threshold -> models/
```

Three scripts, one per stage, then inference:

```bash
python src/run_nested_cv.py       # A. nested CV, all algorithms: the scores to report
python src/run_final_tuning.py    # B, steps 1-5: final tuning CV on all data -> logs/final/algorithm_selection/
python src/train_final_model.py   # B, step 6: train exactly the logged winner on all data -> models/
python src/infer_final_model.py   # score the VUS with it (no labels, so no performance numbers)
```

`run_final_tuning.py` (`select_final_algorithm` + `save_final_selection`) only decides and logs; it trains nothing.
`train_final_model.py` searches nothing: it reads the winner (algorithm, hyperparameters, threshold) from the log's
`config.json` and fits it on every labelled variant. All four algorithms are supported.

This is a single loop: nothing is held out, so the winner's score is optimistic (it was picked for scoring best).
**Never report it as performance.** Quote the SELECTED-pipeline outer scores: they evaluate exactly this procedure.

The out-of-fold probabilities in step 4 come from models that never saw the variant's gene, so the threshold is not
fitted on training rows. The tuned row in the log is still slightly optimistic (tuned and scored on the same
predictions). Log-loss, Brier and ROC-AUC are unaffected by the threshold. **Every hard-label metric in the nested CV (accuracy, precision, recall, F1, confusion matrix) uses 0.5**,
so it describes a different operating point than the deployed model. `cv_report.operating_point_check` (optional)
estimates a tuned threshold honestly, by fitting it on other folds.

## The phyloP-only baseline

phyloP is the dominant feature, so the nested CV also scores a **phyloP-only logistic regression** on the same outer folds
(`cv_baselines.BASELINES`). It is fitted on each outer-train pool like the candidates, but it has no tuning, is evaluated
*after* the selection and can never be selected. The comparison table has a `phylop_only (baseline)` row, and
`report_nested_cv(...)["baseline_gain"]` (also in `SUMMARY.md`) gives the paired per-fold gain of the selected pipeline over it
(log-loss/Brier gain below 0 and ROC-AUC gain above 0 mean the model is better). If the gain is small, the other features add little.

## Do many trees overfit? The overfit checks

For boosted trees (XGBoost, CatBoost) more trees do fit the training genes better, and the *number of trees* is exactly
what the inner CV measures on held-out genes: a value that overfits has worse held-out log-loss and loses.
For a random forest more trees never overfit (averaging more trees only reduces variance); its flexibility comes from
depth and leaf size instead. All three tree models search `n_estimators` over 100, 150, ..., 400.
Three checks are logged so you can see it rather than trust it:

1. **Train vs test gap** (`train_roc_auc` vs `roc_auc`, `train_log_loss` vs `log_loss`, in every outer fold).
   A gap is normal. A random forest is near-perfect in-sample by construction (each training row sits in about
   two thirds of the trees that then score it), so its gap overstates its overfitting; compare test scores instead.
2. **Winners at the edge of the search range** (in `SUMMARY.md`). If the largest `n_estimators` keeps winning, the
   range is too small; if the smallest keeps winning, the model wants to be simpler.
3. **Winner consistency** (below). Very small gaps and many near-ties mean the exact value does not matter.

## Are the per-fold winning hyperparameters consistent?

`cv_report.winner_consistency(cv_result)` (a section of `logs/nested_cv/compare/SUMMARY.md`) shows:

- which algorithm won each fold and by how much,
- each algorithm's winning set in every fold, side by side, and the **agreement** per hyperparameter (`5/5` = identical),
- how many candidates were within 0.005 log-loss of the best in each fold (many = a flat surface, so differing winners are noise),
- the candidates with the best **average rank** across folds: a candidate that is top-ranked in every fold is a robust choice.

Perfect agreement is not expected with 12 random candidates and a flat surface. What matters is whether the
algorithm choice and the broad regime (shallow vs deep, few vs many trees) are stable, and whether near-ties explain the rest.

## Is nested CV sensible here?

Mostly yes, with two caveats.

- **Why it is worth it.** With 137 genes, the effective sample size is closer to the number of genes than to the
  11.5k variants. Tuning and scoring on the same folds would be optimistic; nested CV keeps the outer folds clean.
- **Gene clustering is handled at both levels.** The outer folds *and* the inner folds (the pool's gene folds) are
  gene-grouped, so no gene is ever on both sides of a split at either level.
- **Cost.** Algorithms x 5 outer x 4 inner x 12 trials is a lot of fits but entirely feasible at this data size.
- **Caveat 1: noisy outer estimate.** Five outer folds hold 19-31 genes each, and BRCA1/BRCA2 are 31% of all
  variants, so fold scores swing. Look at the per-gene and BRCA1/2-excluded reports, not only the fold mean.
- **Caveat 2: the search is small.** 12 random trials per algorithm means the winners differ between folds and the
  margin to the runner-up is often tiny. That is visible in the logs. Repeating the CV with randomised gene-to-fold
  assignments would show how much the answer depends on one arrangement of genes (not done yet).

## Caveats about the scores

- **phyloP is partly circular.** It is the dominant feature (ROC-AUC was about 0.69 without it, 0.89 with it, measured with the original 17 features), and ClinVar
  labellers use conservation as supporting evidence (ACMG PP3/BP4). It is kept, with this caveat.
- **Pooled scores are probably optimistic for VUS.** Nonsense (18%) and splice-site (6%) variants are almost all
  pathogenic and synonymous ones (19%) almost all benign, while most VUS (83%) are missense (40% of the labels). The
  log has a **missense-only** table (the same out-of-fold predictions restricted to missense variants): use it as the
  estimate for VUS.

## What each log file tells you

`logs/nested_cv/compare/SUMMARY.md` (written by `save_compare_run(cv_result)`):

- the settings and every algorithm's search space,
- the results table: SELECTED pipeline and each algorithm (log-loss, ROC-AUC, Brier, train-test gap, times selected),
- the algorithm and hyperparameters selected in each outer fold, with the lead over the next-best algorithm,
- every algorithm's inner winner and outer score in every fold,
- search-range edge, overfit and winner-consistency checks,
- `tuning_trials.csv`: every inner trial of every algorithm and fold.

`logs/final/algorithm_selection/SUMMARY.md` (written by `save_final_selection`): which algorithm and hyperparameters
were chosen for deployment, the per-algorithm table and the tuned threshold versus 0.5.
`models/final_model_meta.json` stores the chosen algorithm, hyperparameters and threshold next to the model file.

## Known limits

- **One fold arrangement.** All results use one assignment of genes to folds; big genes sit in fixed folds, so a
  fold's score depends on which big gene it holds.
- **Gene-held-out is harder than deployment.** Nearly all VUS are in genes that are also in the training data, but
  every score here is for genes the model has never seen. See the README for what that implies.
