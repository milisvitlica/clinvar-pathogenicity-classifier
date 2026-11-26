"""ONE nested CV that compares all algorithm types.

For every outer fold (a block of held-out genes):

1. each algorithm (XGBoost, elastic-net logistic, random forest, CatBoost) runs its own
   inner random search on the outer-train genes and finds its best hyperparameters,
   scored by mean inner log-loss;
2. the algorithm whose best set has the **lowest inner log-loss** is *selected*
   (algorithm choice is just one more thing the inner loop decides);
3. every algorithm is refit on the outer-train genes with its own winner and scored on
   the outer test fold.

A **baseline** (phyloP-only logistic regression) is scored on the same outer folds for reference. It is
never a candidate: it is evaluated after the selection and cannot be chosen.

Two kinds of outer score come out:

* **selected pipeline**: the outer score of whichever algorithm the inner loop picked in
  each fold. This evaluates the whole procedure "choose algorithm + tune + fit", so it is
  an honest estimate that already includes the algorithm choice. **Report this.**
* **per algorithm**: each algorithm's own outer score on the same folds. Descriptive:
  it tells you who is better, but choosing an algorithm *by these* would again use the
  outer folds for selection.

The same inner rule decides the deployable model: ``select_final_algorithm`` runs the
search over all algorithms on all labelled data once. See ``docs/NESTED_CV.md``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd

from cv_baselines import (
    BASELINES,
    DEFAULT_THRESHOLD,
    ESTIMATORS,
    fit_outer,
    oof_frame,
    oof_predictions,
    summarize_importance,
    tune_inner,
)
from cv_train_eval import (
    DEFAULT_N_FOLDS,
    DEFAULT_N_TUNING_TRIALS,
    assign_cv_folds,
    run_cv_folds,
)
from features import (
    DEFAULT_SEED,
    GROUP_COLUMN,
    classification_metrics_at_threshold,
    pick_threshold,
    prepare_modeling_frame,
    resolve_position_matched_path,
)

DEFAULT_ESTIMATORS = ("xgboost", "logistic", "random_forest", "catboost")
DEFAULT_BASELINES = ("phylop_only",)  # scored next to the candidates, never selected

def prepare_folds(*, n_folds: int = DEFAULT_N_FOLDS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Labelled variants with gene-grouped fold assignment, built in memory (writes nothing)."""
    raw = pd.read_parquet(resolve_position_matched_path())
    return assign_cv_folds(prepare_modeling_frame(raw), n_folds=n_folds, seed=seed)


def compare_summary(per_algorithm: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Mean +- std over outer folds for each algorithm and for the selected pipeline."""
    metrics = ["log_loss", "brier", "roc_auc", "pr_auc", "overfit_gap_log_loss", "overfit_gap_roc_auc"]
    rows = []
    for est, part in per_algorithm.groupby("estimator", sort=False):
        row = {"who": f"{est} (baseline)" if est in BASELINES else est, "times_selected": int(part["selected"].sum())}
        for m in metrics:
            row[f"{m}_mean"] = part[m].mean()
            row[f"{m}_std"] = part[m].std()
        rows.append(row)
    row = {"who": "SELECTED pipeline", "times_selected": len(selected)}
    for m in metrics:
        row[f"{m}_mean"] = selected[m].mean()
        row[f"{m}_std"] = selected[m].std()
    rows.append(row)
    return pd.DataFrame(rows).set_index("who")


def run_nested_cv_compare(
    folded: pd.DataFrame | None = None,
    *,
    estimators: Sequence[str] = DEFAULT_ESTIMATORS,
    baselines: Sequence[str] = DEFAULT_BASELINES,
    n_folds: int = DEFAULT_N_FOLDS,
    n_trials: int = DEFAULT_N_TUNING_TRIALS,
    seed: int = DEFAULT_SEED,
    threshold: float = DEFAULT_THRESHOLD,
    param_distributions: dict[str, dict] | None = None,
    verbose: bool = True,
) -> dict:
    """Run the single nested CV described in the module docstring.

    ``baselines`` (default: phyloP-only logistic regression) are fitted on each outer-train pool and scored on
    the outer test fold like the candidates, but take no part in the selection.
    """
    unknown = [e for e in estimators if e not in ESTIMATORS]
    if unknown:
        raise ValueError(f"Unknown estimators {unknown}; expected from {list(ESTIMATORS)}")
    unknown_b = [b for b in baselines if b not in BASELINES]
    if unknown_b:
        raise ValueError(f"Unknown baselines {unknown_b}; expected from {list(BASELINES)}")
    estimators, baselines = list(estimators), list(baselines)
    distributions = {
        e: (param_distributions or {}).get(e) or ESTIMATORS[e]["param_distributions"]
        for e in estimators
    }
    if folded is None:
        folded = run_cv_folds(n_folds=n_folds, seed=seed)

    per_algorithm_rows = []
    tuning_logs = []
    oof_by_est: dict[str, list[pd.DataFrame]] = {e: [] for e in estimators + baselines}
    importances: dict[str, list[pd.Series]] = {e: [] for e in estimators}
    selected_oof = []

    for outer_fold in range(n_folds):
        outer_test_df = folded[folded["fold"] == outer_fold].reset_index(drop=True)
        pool = folded[folded["fold"] != outer_fold].reset_index(drop=True)

        fold_rows = []
        fold_oof = {}
        for est in estimators:
            fit_fn = ESTIMATORS[est]["fit"]
            best_params, best_ll, n_estimators, trials = tune_inner(
                pool, fit_fn, distributions[est], n_trials=n_trials, seed=seed + outer_fold,
                sampler_seed=seed,
            )
            trials = trials.copy()
            trials.insert(0, "estimator", est)
            trials.insert(0, "outer_fold", outer_fold)
            tuning_logs.append(trials)

            metrics, result, y_test = fit_outer(
                pool, outer_test_df, fit_fn, best_params, seed=seed, threshold=threshold
            )
            fold_rows.append(
                {
                    "outer_fold": outer_fold,
                    "estimator": est,
                    "inner_log_loss": best_ll,
                    "n_estimators": n_estimators,
                    "params": json.dumps(best_params),
                    **metrics,
                }
            )
            fold_oof[est] = oof_frame(outer_test_df, outer_fold, y_test, result["proba_test"], threshold)
            oof_by_est[est].append(fold_oof[est])
            importances[est].append(result["importance"].rename(f"fold_{outer_fold}"))

        # The inner loop's decision: lowest inner log-loss across algorithms (first wins ties).
        fold_df = pd.DataFrame(fold_rows)
        winner = fold_df.loc[fold_df["inner_log_loss"].idxmin(), "estimator"]
        fold_df["selected"] = fold_df["estimator"] == winner
        ranked = fold_df.sort_values("inner_log_loss")
        fold_df["gap_to_next_algorithm"] = np.where(
            fold_df["selected"],
            (ranked.iloc[1]["inner_log_loss"] - ranked.iloc[0]["inner_log_loss"]) if len(ranked) > 1 else np.nan,
            np.nan,
        )
        selected_oof.append(fold_oof[winner].assign(estimator=winner))

        # Baselines: scored on the same outer fold, added AFTER the selection so they cannot affect it.
        baseline_rows = []
        for name in baselines:
            metrics, result, y_test = fit_outer(
                pool, outer_test_df, BASELINES[name]["fit"], {}, seed=seed, threshold=threshold
            )
            baseline_rows.append(
                {
                    "outer_fold": outer_fold,
                    "estimator": name,
                    "inner_log_loss": np.nan,
                    "n_estimators": None,
                    "params": "{}",
                    **metrics,
                    "selected": False,
                    "gap_to_next_algorithm": np.nan,
                }
            )
            oof_by_est[name].append(oof_frame(outer_test_df, outer_fold, y_test, result["proba_test"], threshold))
        fold_df = pd.concat([fold_df, pd.DataFrame(baseline_rows)], ignore_index=True)
        per_algorithm_rows.append(fold_df)

        if verbose:
            print(f"outer fold {outer_fold}: selected = {winner}")
            for r in fold_df.itertuples():
                mark = "*" if r.selected else " "
                inner = f"inner LL {r.inner_log_loss:.3f}" if r.inner_log_loss == r.inner_log_loss else "baseline (no tuning)"
                print(
                    f"  {mark} {r.estimator:<14} {inner} | "
                    f"outer LL {r.log_loss:.3f}  ROC {r.roc_auc:.3f}  (train ROC {r.train_roc_auc:.3f})"
                )

    per_algorithm = pd.concat(per_algorithm_rows, ignore_index=True)
    selected = per_algorithm[per_algorithm["selected"]].copy()
    fold_metrics = selected.set_index("outer_fold").rename_axis("fold")
    fold_metrics = fold_metrics.rename(columns={"inner_log_loss": "best_inner_log_loss"})
    fold_metrics["n_test_genes"] = fold_metrics["n_test_genes"].astype(int)

    oof_all = {e: pd.concat(parts, ignore_index=True) for e, parts in oof_by_est.items()}
    confusion_total = fold_metrics[["tn", "fp", "fn", "tp"]].sum().astype(int)
    cls_summary = fold_metrics[["threshold", "accuracy", "precision", "recall", "f1"]].agg(
        ["mean", "std", "min", "max"]
    )

    return {
        "estimators": estimators,
        "baselines": baselines,
        "folded": folded,
        "per_algorithm": per_algorithm,
        "fold_metrics": fold_metrics,
        "oof": pd.concat(selected_oof, ignore_index=True),
        "oof_by_estimator": oof_all,
        "tuning_log": pd.concat(tuning_logs, ignore_index=True),
        "importance": {e: summarize_importance(v) for e, v in importances.items()},
        "comparison": compare_summary(per_algorithm, selected),
        "confusion_total": confusion_total,
        "classification_summary": cls_summary,
        "threshold": float(threshold),
        "config": {
            "estimator": "compare",
            "estimators": estimators,
            "baselines": baselines,
            "n_folds": int(n_folds),
            "n_trials": int(n_trials),
            "seed": int(seed),
            "threshold": float(threshold),
            "selection_metric": "inner mean log-loss (lower is better)",
            "param_distributions": distributions,
            "n_variants": int(len(folded)),
            "n_genes": int(folded[GROUP_COLUMN].nunique()),
        },
    }


def select_final_algorithm(
    folded: pd.DataFrame | None = None,
    *,
    estimators: Sequence[str] = DEFAULT_ESTIMATORS,
    n_folds: int = DEFAULT_N_FOLDS,
    n_trials: int = DEFAULT_N_TUNING_TRIALS,
    seed: int = DEFAULT_SEED,
    threshold_method: str = "youden",
    param_distributions: dict[str, dict] | None = None,
    verbose: bool = True,
) -> dict:
    """Pick the deployable algorithm, hyperparameters AND decision threshold on ALL labelled data.

    1. One search per algorithm over all gene folds (single loop, no test fold); the lowest mean
       log-loss across algorithms wins. This is exactly the procedure the nested CV scored.
    2. The winner is run once more, leaving each gene fold out in turn, to get an out-of-fold
       probability for every labelled variant.
    3. The decision threshold is tuned on those out-of-fold probabilities
       (``threshold_method``: ``youden``, ``f1`` or ``fixed`` = 0.5). The probabilities come from
       models that never saw the variant's gene, so the cutoff is not fitted on training rows.

    Returns ``estimator``, ``params``, ``threshold``, ``threshold_method``, ``best_inner_log_loss``,
    a per-algorithm table, the winner's out-of-fold predictions (``oof``), a table comparing
    0.5 with the tuned threshold (``threshold_table``) and all trials.
    Train the result with ``train_final_model.train_final_model``.
    """
    estimators = list(estimators)
    distributions = {
        e: (param_distributions or {}).get(e) or ESTIMATORS[e]["param_distributions"]
        for e in estimators
    }
    if folded is None:
        folded = prepare_folds(n_folds=n_folds, seed=seed)

    rows, logs = [], []
    for est in estimators:
        best_params, best_ll, n_est, trials = tune_inner(
            folded, ESTIMATORS[est]["fit"], distributions[est], n_trials=n_trials, seed=seed
        )
        trials = trials.copy()
        trials.insert(0, "estimator", est)
        logs.append(trials)
        rows.append(
            {
                "estimator": est,
                "inner_log_loss": best_ll,
                "n_estimators": n_est,
                "params": json.dumps(best_params),
                "_params": best_params,
            }
        )
        if verbose:
            print(f"{est:<14} tune log-loss {best_ll:.4f}  params={best_params}")

    table = pd.DataFrame(rows)
    best = table.loc[table["inner_log_loss"].idxmin()]
    table["selected"] = table["estimator"] == best["estimator"]
    winner, winner_params = best["estimator"], best["_params"]
    if verbose:
        print(f"\nSelected for deployment: {winner}")

    fold_importances: list[pd.Series] = []
    oof = oof_predictions(folded, ESTIMATORS[winner]["fit"], winner_params, seed=seed,
                          importances=fold_importances)
    threshold = 0.5 if threshold_method == "fixed" else pick_threshold(
        oof["y_true"], oof["y_proba"], method=threshold_method
    )
    rows_t = []
    for label, thr in [("fixed 0.5", 0.5), (f"tuned ({threshold_method})", threshold)]:
        m = classification_metrics_at_threshold(oof["y_true"], oof["y_proba"], thr)
        rows_t.append({"rule": label, **{k: m[k] for k in
                                         ["threshold", "accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]}})
    threshold_table = pd.DataFrame(rows_t)
    if verbose:
        print(f"Decision threshold ({threshold_method}, tuned on out-of-fold predictions): {threshold:.3f}")
        print(threshold_table.round(3).to_string(index=False))

    return {
        "estimator": winner,
        "params": winner_params,
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "best_inner_log_loss": float(best["inner_log_loss"]),
        "per_algorithm": table.drop(columns="_params"),
        "oof": oof,
        "threshold_table": threshold_table,
        "importance": summarize_importance(fold_importances),
        "tuning_log": pd.concat(logs, ignore_index=True),
        "config": {
            "estimators": estimators,
            "n_folds_tune": int(n_folds),
            "n_trials": int(n_trials),
            "seed": int(seed),
            "threshold_method": threshold_method,
            "selection_metric": "mean gene-CV log-loss (lower is better)",
            "param_distributions": distributions,
            "n_train": int(len(folded)),
            "n_genes": int(folded[GROUP_COLUMN].nunique()),
        },
    }
