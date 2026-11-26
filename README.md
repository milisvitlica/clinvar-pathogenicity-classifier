# ClinVar Pathogenicity Classifier

Predicts whether a genetic variant is **pathogenic** or **benign**, using expert-reviewed
ClinVar labels plus protein features from UniProt, conservation (phyloP) and amino-acid substitution scores
(BLOSUM62, Grantham).

Models are tested on **genes they have never seen**: a gene is never in both train and test.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # set PROJECT_ROOT to this folder's absolute path
python -m ipykernel install --user --name clinvar-clf --display-name "Python (clinvar-clf)"
```

## 1. Build the data

Run in order (the ingest steps need internet):

```bash
python src/ingest_clinvar.py
python src/clean_clinvar.py
python src/ingest_uniprot.py
python src/clean_uniprot.py
python src/join_clinvar_uniprot.py
python src/position_matching_clinvar_uniprot.py
python src/ingest_phylop.py
```

Result: `data/processed/clinvar_uniprot_position_matched.parquet`.

Optional: add `--vus` to the two `join_` / `position_matching_` steps to build the table of
**VUS** (variants of uncertain significance). VUS are **never used for training**, only scored at the end.
gnomAD frequencies (`ingest_gnomad.py`, ...) are for EDA only, because ClinVar labels already use them.

## 2. Evaluate models (one nested gene CV for all algorithms)

```bash
python src/run_nested_cv.py        # slow: all algorithms x 5 outer folds x 12 trials
```

It compares XGBoost, logistic regression, random forest and CatBoost in a single nested CV
(full step-by-step in [`docs/NESTED_CV.md`](docs/NESTED_CV.md)). It prints the results and writes
`logs/nested_cv/compare/`. **`SUMMARY.md` there is the one place to look**: results, ECE, all genes vs
excl. BRCA1/2, the Platt check, winner consistency and overfit checks. Per-gene metrics are in `per_gene.csv`.

- **Outer loop (5 folds):** hold out one fold of genes as the test set. These scores are the ones to report.
- **Inner loop:** on the remaining folds, each algorithm tries 12 random hyperparameter sets (including
  `n_estimators`) and keeps its best by lowest **log-loss**. The algorithm with the best inner log-loss is
  **selected** for that fold.
- The outer score of the selected algorithm ("SELECTED pipeline") is the honest estimate of
  "choose algorithm, tune, fit". The per-algorithm columns are only a comparison.
- A **phyloP-only baseline** (logistic regression on that one feature) is scored on the same folds but never selected.
  Its row, and the paired "gain" table, show what the model adds beyond conservation alone.
- Every outer fold scores the **same** 12 candidates, so the per-fold winners can be compared.
- No early stopping, no class weighting, and **no threshold tuning in the CV**: hard labels use a fixed cutoff of 0.5.
- Each outer fold has its own winner. They are for evaluation only; the model you ship is chosen in step 3.

Every run leaves a log: `logs/nested_cv/compare/SUMMARY.md`
(selected algorithm and hyperparameters per outer fold, whether those winners agree across folds, margin over
the runner-up, overfit table) and `tuning_trials.csv` (every trial).

What the notebook reports:

| Metric | Meaning |
|---|---|
| **Log-loss** (headline) | Quality of the probabilities. Lower is better. |
| ROC-AUC | How well it ranks pathogenic above benign. |
| Per-gene mean / median | Score inside each held-out gene: "a typical new gene". |
| Excluding BRCA1/BRCA2 | Same numbers without the two huge genes that dominate the data. |
| Reliability curve + ECE | Does "80%" really mean 80% pathogenic? (see glossary) |
| **Missense-only scores** | The same predictions scored on missense variants only: the VUS-like subset (see caveats). |
| phyloP-only baseline | What the model adds beyond conservation alone (paired by outer fold). |
| Train vs test gap | Overfit check: score on training genes minus score on held-out genes. |
| Winner consistency | Do the 5 per-fold winning hyperparameter sets agree? (`winner_consistency`) |

The extra reports come from `src/cv_report.py` (`report_nested_cv(cv_result)`).

> **Threshold:** every hard-label metric in the nested CV (accuracy, precision, recall, F1, confusion matrix) uses the
> fixed **0.5** cutoff. The final model's threshold is tuned separately in `run_final_tuning.py` (stage 3 only stores it),
> so its precision and recall will differ. Log-loss, Brier, ROC-AUC, PR-AUC and calibration do not depend on the cutoff.

**Is Platt scaling needed?** `calibration_check(cv_result)` compares raw scores with Platt and
isotonic recalibration, each fitted on the other folds' predictions, and prints the per-fold
change in log-loss plus the calibration slope and intercept. Add Platt only if it clearly helps in nearly every fold.


## 3. Final model and predictions

Three more scripts, run in order:

```bash
python src/run_final_tuning.py     # tune on ALL labelled data: pick algorithm, hyperparameters, threshold
python src/train_final_model.py    # train exactly that winner on all labelled data, save to models/
python src/infer_final_model.py    # score the ClinVar VUS -> data/processed/vus_inference_predictions.parquet
```

1. **`run_final_tuning.py`**: the same search as the nested CV, once, with no test fold. The algorithm with the lowest
   gene-CV log-loss wins, with its hyperparameters. The decision threshold is then tuned on the winner's out-of-fold
   predictions (Youden by default). Logs everything to `logs/final/algorithm_selection/SUMMARY.md`. Trains nothing.
2. **`train_final_model.py`**: reads that winner from the log and fits it on every labelled variant (no search) and saves
   `models/final_model.joblib` + `final_model_meta.json`. Works for all four algorithms.
3. **`infer_final_model.py`**: scores every VUS with the saved model and threshold, and writes the predictions with
   the input features. `notebooks/eda/explore_vus_predictions.ipynb` only reads that file (plus the nested-CV
   result) and explores it: share called pathogenic, probability distribution, per gene, vs phyloP, most confident calls.

The nested-CV scores are the performance estimate. The final model's own tuning score is not.

## Things to know

- **Class balance** is about 55% pathogenic overall, but between 36% and 74% per fold.
- **BRCA1 and BRCA2** are 31% of all variants, so always look at the per-gene numbers too.
- **PhyloP is a very strong feature and it is partly circular.** ROC-AUC was about 0.69 without it and 0.89 with it (measured with the original 17 features).
  ClinVar labellers use conservation as supporting evidence (ACMG PP3/BP4), so some of its lift is labellers agreeing
  with themselves. We keep it, because without it the model has almost no signal.
- **The pooled scores are probably optimistic for VUS.** The training labels contain many easy variants: nonsense
  (18%, almost all pathogenic), synonymous (19%, almost all benign) and splice-site (6%, almost all pathogenic), while
  most VUS (83%) are missense (40% of the training set). The log therefore has one extra table, **missense variants
  only**, with the same out-of-fold predictions. Use that table, not the pooled one, as the estimate for VUS.
- **Substitution scores (BLOSUM62, Grantham) exist only for missense variants** (missing otherwise). The
  `variant_type` feature (missense, synonymous, nonsense, start_lost, splice_site, other_noncoding) tells the model
  what kind of variant it is, which it could not know before.
- **Most VUS are in genes that are also in the training data** (99.7% of VUS rows; 121 of 124 VUS genes).
  Our CV hides whole genes, so it measures the harder case "a gene the model has never seen". For VUS
  in a gene we trained on, the model could also learn that gene's pathogenic rate (a gene-level prior),
  and the score would probably be better than the CV suggests. Testing that needs a different CV
  that splits variants within a gene, which is a separate project (see the glossary).
- **Many trees do not mean overfitting.** `n_estimators` is chosen by held-out-gene log-loss, so a
  value that overfits loses. A random forest never overfits from more trees. All tree models search 100 to 400 trees in steps of 50. The
  train-vs-test gap and an edge-of-range check are logged. A random forest's train gap is large by construction;
  compare test scores.
- **Nested CV is still sensible with 137 genes**, but noisy: the effective sample size is about the number
  of genes, not 11.5k variants. See `docs/NESTED_CV.md`.
- **The model calls 64% of VUS pathogenic** (20-feature model), against 55% among the labelled variants. VUS are mostly missense at
  conserved positions, where phyloP pushes the score up; see `explore_vus_predictions.ipynb`.

## Glossary

- **Log-loss:** average penalty for the probabilities. Confidently wrong answers cost a lot. Lower is better.
- **ECE (expected calibration error):** sort predictions into probability bins (say 0-10%, 10-20%, ...).
  In each bin, compare the average predicted probability with the share that was really pathogenic, and
  average those gaps weighted by bin size. ECE 0.02 means "off by 2 percentage points on average";
  0 is perfect. The reliability curve is the same comparison drawn as a plot.
- **Gene-level prior:** a gene's overall pathogenic rate (14% in RUNX1, 96% in PAH). A model that has
  seen a gene's labelled variants can use that rate as a starting guess for the gene's other variants.
  Under gene-held-out CV the model never sees the gene, so it cannot. For VUS in training genes,
  it could. Testing this needs a CV that splits variants within genes (the **variant-level split**),
  which would be optimistic as a general estimate, so we keep it as a separate decision.
- **VUS:** variant of uncertain significance. No label yet. Only scored at the end.

## Folders

```
src/
  ingest_*.py, clean_*.py, join_*.py, position_matching_*.py   build the data
  features.py        feature matrix, XGBoost fit, metrics
  variant_features.py  variant type, BLOSUM62 / Grantham scores
  cv_train_eval.py   gene folds + XGBoost search space
  cv_baselines.py    per-algorithm fit, inner tuning, outer scoring
  cv_compare.py      ONE nested CV that compares and selects among all algorithms
  cv_report.py       per-gene, BRCA1/2-excluded and calibration reports
  run_log.py         writes the hyperparameter-selection logs
  run_nested_cv.py   stage 1: nested CV comparing all algorithms
  run_final_tuning.py  stage 2: final tuning CV -> winner + threshold (logged)
  train_final_model.py stage 3: train the winner on all data
  infer_final_model.py stage 4: score the VUS with the final model
docs/
  NESTED_CV.md       how hyperparameters are chosen (evaluation vs final model)
logs/                hyperparameter-selection logs (small text files, safe to commit)
notebooks/
  eda/               data exploration
  eda/               also explore_vus_predictions (reads the VUS predictions, no training)
data/  models/       generated, not in git
```
