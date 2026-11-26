"""Write a readable record of how hyperparameters were chosen.

Two kinds of runs, two folders (small text files, safe to commit):

``logs/nested_cv/<model>/``  - written by ``save_cv_run(cv_result)`` (one algorithm)
``logs/nested_cv/compare/``  - written by ``save_compare_run(result)`` (all algorithms, ONE nested CV)
    config.json                  settings of the run (seed, folds, trials, search space, ...)
    tuning_trials.csv            EVERY inner trial of EVERY outer fold with its scores
    selected_per_outer_fold.csv  the winning hyperparameters per outer fold + outer test scores
    outer_fold_metrics.csv       full outer-fold metrics
    SUMMARY.md                   all of the above in words

``logs/final/algorithm_selection/`` - written by ``save_final_selection`` (which algorithm to ship)
    config.json, tuning_trials.csv, per_algorithm.csv, threshold.csv, SUMMARY.md
    (single-loop tune on ALL labelled data; the threshold is tuned on out-of-fold predictions)

See ``docs/NESTED_CV.md`` for the protocol itself.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from features import PHYLOP_CAVEAT, THRESHOLD_NOTE, project_root

LOG_ROOT = project_root / "logs"

# Columns of ``tuning_log`` that are scores / bookkeeping, not hyperparameters.
_NON_PARAM_COLUMNS = {
    "outer_fold",
    "trial",
    "inner_mean_log_loss",
    "inner_std_log_loss",
    "inner_mean_roc_auc",
    "params",
    "estimator",
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root, capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def _param_columns(trials: pd.DataFrame) -> list[str]:
    return [c for c in trials.columns if c not in _NON_PARAM_COLUMNS]


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=2) + "\n")


def _header(config: dict) -> dict:
    return {
        **config,
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
    }


# More trees never hurt a random forest, so a winner at its largest value is not a sign the range is too small.
_EDGE_EXEMPT = {("random_forest", "n_estimators")}


def _edge_lines(label: str, winners: list[dict], distribution: dict) -> list[str]:
    """Flag winners that sit at the edge of a numeric search range (range may be too small)."""
    lines = []
    n = len(winners)
    for name, options in distribution.items():
        if (label, name) in _EDGE_EXEMPT:
            continue
        numeric = sorted({o for o in options if isinstance(o, (int, float)) and not isinstance(o, bool)})
        if len(numeric) < 3:
            continue
        lo, hi = numeric[0], numeric[-1]
        at_hi = sum(1 for w in winners if w.get(name) == hi)
        at_lo = sum(1 for w in winners if w.get(name) == lo)
        if at_hi:
            lines.append(f"- {label} `{name}` = {hi} (largest value tried) won in {at_hi}/{n} folds: "
                         "the best value may be higher, consider extending the range.")
        if at_lo:
            lines.append(f"- {label} `{name}` = {lo} (smallest value tried) won in {at_lo}/{n} folds: "
                         "the best value may be lower, consider extending the range.")
    return lines


def save_cv_run(result: dict, *, name: str | None = None, log_dir: Path | None = None) -> Path:
    """Log a nested-CV run: settings, every inner trial, and the winner per outer fold."""
    config = result.get("config")
    if config is None:
        raise ValueError("result has no 'config'; re-run the nested CV with the current code.")
    name = name or config["estimator"]
    out = Path(log_dir) if log_dir else LOG_ROOT / "nested_cv" / name
    out.mkdir(parents=True, exist_ok=True)

    trials: pd.DataFrame = result["tuning_log"]
    params = _param_columns(trials)
    fold_metrics: pd.DataFrame = result["fold_metrics"]

    # Winner per outer fold + how close the runner-up was (inner log-loss, lower = better).
    rows = []
    for outer_fold, group in trials.groupby("outer_fold"):
        ranked = group.sort_values("inner_mean_log_loss").reset_index(drop=True)
        best = ranked.iloc[0:1]  # one-row frame keeps each column's dtype (ints stay ints)
        best_loss = float(best["inner_mean_log_loss"].iloc[0])
        gap = float(ranked.iloc[1]["inner_mean_log_loss"] - best_loss) if len(ranked) > 1 else np.nan
        outer = fold_metrics.loc[outer_fold]
        rows.append(
            {
                "outer_fold": int(outer_fold),
                "n_train": int(outer["n_train"]),
                "n_test": int(outer["n_test"]),
                "n_trials": len(ranked),
                "winning_trial": int(best["trial"].iloc[0]),
                "inner_log_loss": best_loss,
                "gap_to_runner_up": gap,
                **{p: best[p].iloc[0] for p in params},
                "outer_log_loss": float(outer["log_loss"]),
                "outer_roc_auc": float(outer["roc_auc"]),
                "train_roc_auc": float(outer.get("train_roc_auc", np.nan)),
            }
        )
    selected = pd.DataFrame(rows)
    winners = [
        {p: selected.loc[i, p] for p in params} for i in selected.index
    ]
    edges = _edge_lines(config["estimator"], winners, config["param_distributions"]) or [
        "- No winner sat at the edge of a numeric search range."
    ]
    overfit = fold_metrics.reset_index()[
        [c for c in ["fold", "train_log_loss", "log_loss", "train_roc_auc", "roc_auc", "overfit_gap_roc_auc"] if c in fold_metrics.reset_index().columns]
    ]

    _write_json(out / "config.json", _header(config))
    trials.to_csv(out / "tuning_trials.csv", index=False)
    selected.to_csv(out / "selected_per_outer_fold.csv", index=False)
    fold_metrics.reset_index().to_csv(out / "outer_fold_metrics.csv", index=False)

    n_folds = config["n_folds"]
    stability = []
    for p in params:
        counts = selected[p].astype(str).value_counts()
        stability.append(f"- `{p}`: " + ", ".join(f"{v} ({c}/{len(selected)})" for v, c in counts.items()))

    md = f"""# Nested CV run: {name}

Written {datetime.now().isoformat(timespec="minutes")} (git commit: {_git_commit() or "n/a"}).
Protocol: `docs/NESTED_CV.md`.

## Settings

| setting | value |
|---|---|
| model | {config["estimator"]} |
| data | {config["n_variants"]} variants, {config["n_genes"]} genes (gene-grouped folds) |
| outer folds | {n_folds} (each held out once as the test set) |
| inner folds | {n_folds - 1} (the outer-train folds, each held out once) |
| search | random search, {config["n_trials"]} trials per outer fold |
| seed | {config["seed"]} (every outer fold scores the SAME {config["n_trials"]} candidates) |
| hyperparameter selection | {config["selection_metric"]} |
| decision threshold | fixed {config.get("threshold", 0.5)} for every hard-label metric (not tuned in the loop) |
| class weighting / early stopping | none / none |

> **Threshold:** {THRESHOLD_NOTE}

> **{PHYLOP_CAVEAT}**

## Search space

```json
{json.dumps(_jsonable(config["param_distributions"]), indent=2)}
```

## What was chosen for each outer fold

Each outer fold has its **own** winning hyperparameters, picked using only that fold's
training genes. They are for **evaluation only**: the outer test score of fold k is the
score of "tune on the other folds, then fit on all of them with the winner".
`gap_to_runner_up` is the inner log-loss difference to the second-best trial (small = a toss-up).

{_md_table(selected)}

## How stable were the choices?

{chr(10).join(stability)}

Different winners per fold are expected and fine: the point of nested CV is to score the
*procedure* (tune, then fit), not one fixed configuration.

## Outer test scores (these are the numbers to report)

{_md_table(fold_metrics.reset_index()[["fold", "n_test", "n_test_genes", "prevalence", "log_loss", "brier", "roc_auc", "pr_auc"]])}

## Overfit and search-range checks

Train columns are in-sample scores of the refit model on its own training genes. A big train-vs-test
gap is normal for flexible models (random forests are near-perfect in-sample); what matters is the
test score, and the inner search already picks hyperparameters by *held-out-gene* log-loss, so a
setting that overfits (for example too many trees) loses there instead of winning.

{_md_table(overfit)}

Winners at the edge of the search range:

{chr(10).join(edges)}

## Files

- `tuning_trials.csv`: every inner trial for every outer fold (all scores + params).
- `selected_per_outer_fold.csv`: the table above.
- `outer_fold_metrics.csv`: all outer-fold metrics.
- `config.json`: the settings and search space.

The deployable model's hyperparameters are **not** taken from here; see `logs/final/`.
"""
    (out / "SUMMARY.md").write_text(md)
    return out


def _selected_markdown_table(df: pd.DataFrame) -> str:
    return _md_table(df)


def _consistency_markdown(consistency: dict) -> str:
    parts = ["### Which algorithm won each fold\n", _md_table(consistency["votes"].reset_index())]
    parts += ["\n### Agreement per hyperparameter (most common winning value)\n",
              _md_table(consistency["agreement"])]
    parts += ["\n### How flat is the search surface?\n", _md_table(consistency["flatness"].reset_index())]
    for est, table in consistency["winners"].items():
        parts += [f"\n### {est}: winning set in each outer fold\n", _md_table(table.reset_index())]
        rank = consistency["ranks"].get(est)
        if rank is not None:
            parts += [f"\n### {est}: the 5 candidates with the best average rank (rank 1 = best in that fold)\n",
                      _md_table(rank.reset_index(), floatfmt="{:.1f}")]
    return "\n".join(parts)


def save_compare_run(result: dict, *, log_dir: Path | None = None) -> Path:
    """Log the single nested CV that compares all algorithms."""
    config = result["config"]
    out = Path(log_dir) if log_dir else LOG_ROOT / "nested_cv" / "compare"
    out.mkdir(parents=True, exist_ok=True)

    per_alg: pd.DataFrame = result["per_algorithm"]
    trials: pd.DataFrame = result["tuning_log"]
    comparison: pd.DataFrame = result["comparison"]
    estimators = config["estimators"]
    n_folds = config["n_folds"]

    selected = per_alg[per_alg["selected"]][
        ["outer_fold", "estimator", "inner_log_loss", "gap_to_next_algorithm", "params",
         "log_loss", "roc_auc", "train_roc_auc"]
    ].rename(columns={"log_loss": "outer_log_loss", "roc_auc": "outer_roc_auc"})
    every = per_alg[
        ["outer_fold", "estimator", "selected", "inner_log_loss", "params", "log_loss", "roc_auc",
         "train_roc_auc", "overfit_gap_roc_auc"]
    ].rename(columns={"log_loss": "outer_log_loss", "roc_auc": "outer_roc_auc"})

    edge_lines = []
    for est in estimators:
        winners = [json.loads(p) for p in per_alg.loc[per_alg["estimator"] == est, "params"]]
        edge_lines += _edge_lines(est, winners, config["param_distributions"][est])
    if not edge_lines:
        edge_lines = ["- No winner sat at the edge of a numeric search range."]

    from cv_report import (
        DEFAULT_EXCLUDE,
        baseline_gain,
        calibration_check,
        missense_scores,
        per_gene_metrics,
        reliability_table,
        summarize,
        winner_consistency,
    )

    per_gene = per_gene_metrics(result["oof"])
    per_gene.to_csv(out / "per_gene.csv", index=False)
    missense = missense_scores(result)
    missense.to_csv(out / "missense.csv", index=False)
    views = summarize(result["oof"]).reset_index()
    views.to_csv(out / "brca_excluded.csv", index=False)
    calib = calibration_check(result, plot=False, verbose=False)
    calib["table"].reset_index().to_csv(out / "platt_check.csv", index=False)
    worst_genes = per_gene.dropna(subset=["log_loss"]).sort_values("log_loss", ascending=False).head(10)


    # ECE on the pooled out-of-fold predictions, per algorithm, baseline and the SELECTED pipeline.
    ece_rows = []
    sources = {**result.get("oof_by_estimator", {}), "SELECTED pipeline": result["oof"]}
    for who, oof in sources.items():
        row = {"who": f"{who} (baseline)" if who in config.get("baselines", []) else who}
        excl = oof[~oof["gene"].isin(DEFAULT_EXCLUDE)]
        for label, part in [("all", oof), ("excl_BRCA1_2", excl)]:
            for weight in ("variant", "gene"):
                row[f"ece_{label}_{weight}"] = reliability_table(part, weight=weight)[1]
        ece_rows.append(row)
    ece_table = pd.DataFrame(ece_rows)
    ece_table.to_csv(out / "ece.csv", index=False)

    gain_md = ""
    for bname, gtable in baseline_gain(result).items():
        gain_md += (
            f"## What the model adds beyond the {bname} baseline\n\n"
            "The baseline is scored on the same outer folds but never selected. Paired by outer fold; "
            "`gain` = selected minus baseline (log-loss/Brier: negative is better; ROC-AUC: positive is better).\n\n"
            f"{_md_table(gtable.reset_index())}\n\n"
        )

    consistency = winner_consistency(result, verbose=False)
    cons_md = _consistency_markdown(consistency)

    counts = selected["estimator"].value_counts()
    head = comparison[
        ["times_selected", "log_loss_mean", "log_loss_std", "roc_auc_mean", "roc_auc_std",
         "brier_mean", "overfit_gap_roc_auc_mean"]
    ].reset_index()

    _write_json(out / "config.json", _header(config))
    trials.to_csv(out / "tuning_trials.csv", index=False)
    selected.to_csv(out / "selected_per_outer_fold.csv", index=False)
    every.to_csv(out / "every_algorithm_per_outer_fold.csv", index=False)
    comparison.reset_index().to_csv(out / "comparison.csv", index=False)

    spaces = "\n".join(
        f"### {est}\n\n```json\n{json.dumps(_jsonable(config['param_distributions'][est]), indent=2)}\n```\n"
        for est in estimators
    )
    md = f"""# Nested CV comparing all algorithms

Written {datetime.now().isoformat(timespec="minutes")} (git commit: {_git_commit() or "n/a"}).
Protocol: `docs/NESTED_CV.md`.

## Settings

| setting | value |
|---|---|
| algorithms | {", ".join(estimators)} |
| baselines (scored, never selected) | {", ".join(config.get("baselines", [])) or "none"} |
| data | {config["n_variants"]} variants, {config["n_genes"]} genes (gene-grouped folds) |
| outer folds | {n_folds} (each held out once as the test set) |
| inner folds | {n_folds - 1} (the outer-train folds, each held out once) |
| search | random search, {config["n_trials"]} trials per algorithm per outer fold |
| seed | {config["seed"]} (every outer fold scores the SAME {config["n_trials"]} candidates) |
| selection (hyperparameters AND algorithm) | {config["selection_metric"]} |
| decision threshold | fixed {config["threshold"]} for hard-label metrics here; the deployed model's threshold is tuned in `logs/final/` |
| class weighting / early stopping | none / none |

> **Threshold:** {THRESHOLD_NOTE}

> **{PHYLOP_CAVEAT}**

## How it works

In every outer fold each algorithm tunes itself on the outer-train genes; the algorithm whose best
hyperparameters have the **lowest inner log-loss** is *selected* for that fold. All algorithms are
then refit and scored on the outer test fold. So:

- the **SELECTED pipeline** row is the honest score of the whole procedure (choose algorithm, tune, fit);
- the per-algorithm rows are descriptive, on the same folds, and must not be used to pick the winner.

## Results (outer test folds, mean and std over {n_folds} folds)

{_md_table(head)}

Times each algorithm was selected: {", ".join(f"{k} {v}/{n_folds}" for k, v in counts.items())}.

## Missense variants only (the number that matters for VUS)

About 83% of the VUS are missense. The labelled data also holds many easy variants (nonsense, splice-site:
almost all pathogenic; synonymous: almost all benign), which lift the scores above. The same out-of-fold
predictions, scored only on missense variants (per outer fold, mean and std over folds). The right-hand
columns repeat the all-variant scores for comparison. Read this table, not the one above, for VUS.

{_md_table(missense)}

## Calibration: ECE (pooled out-of-fold predictions, lower is better)

ECE = average gap between predicted probability and the observed pathogenic rate, over 10 equal-count bins.
`variant` weights every variant equally (BRCA1/2 dominate); `gene` gives every gene equal weight.
About 0.02-0.03 is good; above about 0.05 deserves attention. Gene-weighted ECE is usually higher.

{_md_table(ece_table)}

## SELECTED pipeline: all genes vs excluding BRCA1/BRCA2

BRCA1/2 hold a large share of the variants, so pooled scores lean on them. `by_fold_*` pools the variants
inside each outer fold; `per_gene_*` scores each held-out gene separately (genes with too few variants, or
only one class for ROC-AUC, are skipped; `n_genes` = how many were scored). `log_loss_skill` = 1 minus
log-loss relative to always predicting the fold's pathogenic rate (higher is better, 0 = no skill).

{_md_table(views)}

Every gene's metrics: `per_gene.csv`. The 10 genes with the highest log-loss (worst predicted):

{_md_table(worst_genes)}

## Is Platt scaling worth it?

Raw probabilities vs Platt and isotonic recalibration. The calibration maps are fitted on the other outer
folds, so they are scored on genes they never saw. Lower is better for every column.

{_md_table(calib["table"].reset_index())}

Per-fold change in log-loss (negative = recalibration helped):

{_md_table(calib["paired"].reset_index())}

Calibration slope and intercept of the raw scores (ideal: slope 1, intercept 0):

{_md_table(calib["slope_intercept"].reset_index())}

**Verdict:** {calib["hint"]}

{gain_md}
## Selected algorithm and hyperparameters per outer fold

`gap_to_next_algorithm` is the inner log-loss lead over the second-best algorithm (small = a toss-up).

{_md_table(selected)}

## Are the winning hyperparameters consistent across folds?

Every outer fold scored the **same** candidate list, so the winners can be compared directly.
`near_best` = how many of the candidates were within 0.005 inner log-loss of the fold's best
(many = a flat surface, so different winners are mostly noise and the exact choice hardly matters).

{cons_md}

## Every algorithm in every outer fold

{_md_table(every)}

## Search-range and overfit checks

Winners at the edge of the search range (the range may be too small there):

{chr(10).join(edge_lines)}

`overfit_gap_roc_auc` = in-sample ROC-AUC minus outer-test ROC-AUC. Large gaps are normal for flexible
models (random forests memorise their training rows); hyperparameters are chosen by held-out-gene
log-loss, so a setting that overfits (for example too many trees) loses in the inner search.

## Search spaces

{spaces}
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
"""
    (out / "SUMMARY.md").write_text(md)
    return out


def save_final_selection(selection: dict, *, log_dir: Path | None = None) -> Path:
    """Log the all-data search over every algorithm that decides which one to deploy."""
    config = selection["config"]
    out = Path(log_dir) if log_dir else LOG_ROOT / "final" / "algorithm_selection"
    out.mkdir(parents=True, exist_ok=True)

    table: pd.DataFrame = selection["per_algorithm"]
    trials: pd.DataFrame = selection["tuning_log"]
    _write_json(
        out / "config.json",
        _header({**config, "selected_estimator": selection["estimator"],
                 "selected_params": selection["params"],
                 "selected_threshold": selection["threshold"],
                 "threshold_method": selection["threshold_method"],
                 "tune_inner_mean_log_loss": selection["best_inner_log_loss"]}),
    )
    trials.to_csv(out / "tuning_trials.csv", index=False)
    table.to_csv(out / "per_algorithm.csv", index=False)
    thr_table: pd.DataFrame = selection["threshold_table"]
    thr_table.to_csv(out / "threshold.csv", index=False)
    importance: pd.DataFrame = selection["importance"]
    importance.rename_axis("feature").reset_index().to_csv(out / "feature_importance.csv", index=False)
    tuned = thr_table.iloc[-1]

    md = f"""# Which algorithm to deploy

Written {datetime.now().isoformat(timespec="minutes")} (git commit: {_git_commit() or "n/a"}).
Protocol: `docs/NESTED_CV.md`.

## How it was chosen

The same rule the nested CV scored, run once on **all** labelled data
({config["n_train"]} variants, {config["n_genes"]} genes, {config["n_folds_tune"]} gene folds):

1. Each algorithm runs a random search ({config["n_trials"]} trials, seed {config["seed"]}).
2. A trial is scored by gene-grouped CV: mean log-loss over the folds (lower is better).
3. The algorithm whose best trial has the lowest log-loss is selected, with that trial's hyperparameters.

## Result: **{selection["estimator"]}**

- hyperparameters: `{json.dumps(_jsonable(selection["params"]))}`
- tune log-loss: {selection["best_inner_log_loss"]:.4f} (optimistic: it was picked for being lowest, do not report it)

{_md_table(table)}

## Decision threshold (tuned for the deployed model)

The winner was rerun leaving each gene fold out in turn, giving an out-of-fold probability for every
labelled variant (made by models that never saw that gene). The cutoff was tuned on those
probabilities with method `{selection["threshold_method"]}`: **{selection["threshold"]:.3f}**.
Log-loss and ROC-AUC do not depend on the cutoff; it only changes the hard labels.

{_md_table(selection["threshold_table"])}

The tuned row is slightly optimistic (the cutoff was fitted on the same out-of-fold predictions it is scored on).

## Confusion matrix at the deployed threshold ({selection["threshold"]:.3f})

All {config["n_train"]} labelled variants, each predicted by a model that never saw its gene (rows = truth):

| | predicted benign | predicted pathogenic |
|---|---|---|
| benign | {int(tuned["tn"])} | {int(tuned["fp"])} |
| pathogenic | {int(tuned["fn"])} | {int(tuned["tp"])} |

## Feature importance of the deployed configuration

The winner's own measure (not comparable across algorithms; compare the ranking), mean and std over the
{config["n_folds_tune"]} out-of-fold refits. Top 10; all features in `feature_importance.csv`.

{_md_table(importance[["mean", "std"]].head(10).rename_axis("feature").reset_index())}

## Do not report these numbers as performance

The hyperparameters and the threshold were chosen on these same predictions, so the numbers above are slightly
optimistic. Performance is the **SELECTED pipeline** row of `logs/nested_cv/compare/SUMMARY.md`.

## Files

- `per_algorithm.csv`, `tuning_trials.csv`, `config.json`, `threshold.csv` (includes the confusion counts),
  `feature_importance.csv`.
"""
    (out / "SUMMARY.md").write_text(md)
    return out
