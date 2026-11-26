"""Extra reporting for nested-CV results (works for every model).

Input is the dict returned by ``run_nested_cv`` / ``run_nested_cv_baseline``; only
its out-of-fold predictions (``result["oof"]``) are used, so nothing is retrained.

Three views of the same predictions:

* **By fold** - metric per outer fold, then mean +- std (pooled variants inside a fold,
  so big genes such as BRCA1/2 dominate).
* **Per gene (macro)** - metric inside each held-out gene, then mean / median over
  genes. Answers "how well does it do on a typical new gene?".
* **BRCA1/2 excluded** - the same two views with those genes dropped.

Plus a **reliability curve** (calibration) on the pooled out-of-fold probabilities.
Pooling is fine for calibration: each bin compares predicted probability with the
observed rate, so scores from different fold models are never ranked against each other.

    from cv_report import report_nested_cv, calibration_check, winner_consistency
    rep = report_nested_cv(cv_result)
    cal = calibration_check(cv_result)       # is Platt / isotonic worth adding?
    con = winner_consistency(cv_result)      # are the per-fold winning hyperparameters consistent?

``operating_point_check`` (optional) scores a threshold fitted on other folds against a fixed
0.5 on each held-out fold. It is the only honest estimate of the tuned cutoff the final model uses.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import PHYLOP_CAVEAT, classification_metrics_at_threshold, pick_threshold, probability_metrics
from variant_features import variant_type_from_names

DEFAULT_EXCLUDE = ("BRCA1", "BRCA2")
MIN_GENE_VARIANTS = 20  # genes smaller than this are skipped in per-gene metrics
MIN_GENE_PER_CLASS = 5  # per-gene ROC-AUC needs at least this many of each class


def _views(oof: pd.DataFrame, exclude: Sequence[str]) -> dict[str, pd.DataFrame]:
    label = "excl. " + "/".join(exclude)
    return {"all genes": oof, label: oof[~oof["gene"].isin(exclude)]}


def _constant_baseline_log_loss(prevalence: float) -> float:
    """Log-loss of always predicting the (oracle) fold prevalence."""
    p = float(np.clip(prevalence, 1e-15, 1 - 1e-15))
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def per_fold_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    """ROC-AUC, log-loss, Brier and prevalence per outer fold (variants pooled in a fold)."""
    rows = []
    for fold, part in oof.groupby("fold"):
        y, p = part["y_true"].to_numpy(), part["y_proba"].to_numpy()
        prevalence = float(y.mean())
        row = {"fold": int(fold), "n": len(part), "prevalence": prevalence}
        row.update(probability_metrics(y, p))
        row["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
        base = _constant_baseline_log_loss(prevalence)
        row["log_loss_skill"] = 1.0 - row["log_loss"] / base  # vs oracle constant predictor
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold")


def per_gene_metrics(
    oof: pd.DataFrame,
    *,
    min_variants: int = MIN_GENE_VARIANTS,
    min_per_class: int = MIN_GENE_PER_CLASS,
) -> pd.DataFrame:
    """Metrics inside each held-out gene. Small / single-class genes get NaN where undefined."""
    rows = []
    for gene, part in oof.groupby("gene"):
        y, p = part["y_true"].to_numpy(), part["y_proba"].to_numpy()
        n_path = int(y.sum())
        n_ben = len(y) - n_path
        row = {
            "gene": gene,
            "fold": int(part["fold"].iloc[0]),
            "n": len(part),
            "n_pathogenic": n_path,
            "prevalence": n_path / len(part),
            "roc_auc": np.nan,
            "log_loss": np.nan,
            "brier": np.nan,
        }
        if len(part) >= min_variants:
            row.update(probability_metrics(y, p))
            if min(n_path, n_ben) >= min_per_class:
                row["roc_auc"] = float(roc_auc_score(y, p))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def summarize(
    oof: pd.DataFrame,
    *,
    exclude: Sequence[str] = DEFAULT_EXCLUDE,
    min_variants: int = MIN_GENE_VARIANTS,
    min_per_class: int = MIN_GENE_PER_CLASS,
) -> pd.DataFrame:
    """One table: by-fold mean/std and per-gene mean/median, for all genes and excl. BRCA1/2."""
    metrics = ["roc_auc", "log_loss", "brier"]
    rows = []
    for view, part in _views(oof, exclude).items():
        folds = per_fold_metrics(part)
        genes = per_gene_metrics(part, min_variants=min_variants, min_per_class=min_per_class)
        for metric in metrics + ["log_loss_skill"]:
            gene_vals = genes[metric].dropna() if metric in genes else pd.Series(dtype=float)
            rows.append(
                {
                    "view": view,
                    "metric": metric,
                    "by_fold_mean": folds[metric].mean(),
                    "by_fold_std": folds[metric].std(),
                    "per_gene_mean": gene_vals.mean() if len(gene_vals) else np.nan,
                    "per_gene_median": gene_vals.median() if len(gene_vals) else np.nan,
                    "n_genes": int(len(gene_vals)) if len(gene_vals) else 0,
                }
            )
    return pd.DataFrame(rows).set_index(["view", "metric"])


def reliability_table(
    oof: pd.DataFrame,
    *,
    n_bins: int = 10,
    weight: str = "variant",
) -> tuple[pd.DataFrame, float]:
    """Reliability table on pooled out-of-fold probabilities, plus ECE.

    Quantile bins (equal counts). ``weight="gene"`` gives every gene the same total
    weight (``1 / n_variants_in_gene``) so BRCA1/2 cannot dominate the curve.
    Returns ``(table, ece)``; ECE = sum over bins of ``share * |observed - predicted|``.
    """
    if weight not in {"variant", "gene"}:
        raise ValueError("weight must be 'variant' or 'gene'")
    df = oof[["gene", "y_true", "y_proba"]].copy()
    df["w"] = 1.0 if weight == "variant" else 1.0 / df.groupby("gene")["y_true"].transform("size")
    df["bin"] = pd.qcut(df["y_proba"], q=n_bins, duplicates="drop")
    df["w_p"] = df["w"] * df["y_proba"]
    df["w_y"] = df["w"] * df["y_true"]

    agg = df.groupby("bin", observed=True).agg(
        n=("w", "size"), weight=("w", "sum"), w_p=("w_p", "sum"), w_y=("w_y", "sum")
    )
    table = pd.DataFrame(
        {
            "n": agg["n"].to_numpy(),
            "weight": agg["weight"].to_numpy(),
            "mean_predicted": (agg["w_p"] / agg["weight"]).to_numpy(),
            "observed_rate": (agg["w_y"] / agg["weight"]).to_numpy(),
        }
    )
    table["share"] = table["weight"] / table["weight"].sum()
    ece = float((table["share"] * (table["observed_rate"] - table["mean_predicted"]).abs()).sum())
    return table, ece


def plot_reliability(
    oof: pd.DataFrame,
    *,
    exclude: Sequence[str] = DEFAULT_EXCLUDE,
    n_bins: int = 10,
    title: str = "Reliability (pooled out-of-fold)",
):
    """Reliability curves: all genes, excl. BRCA1/2, gene-weighted, plus per-fold lines."""
    import matplotlib.pyplot as plt

    fig, (ax, ax_hist) = plt.subplots(
        1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [3, 2]}
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")

    for fold, part in oof.groupby("fold"):
        tbl, _ = reliability_table(part, n_bins=n_bins)
        ax.plot(
            tbl["mean_predicted"], tbl["observed_rate"],
            color="grey", alpha=0.35, lw=1, label="per fold" if fold == oof["fold"].min() else None,
        )

    views = _views(oof, exclude)
    styles = [
        ("all genes", "variant", "C0", "-"),
        ("all genes", "gene", "C0", ":"),
        (list(views)[1], "variant", "C3", "-"),
    ]
    for view, weight, color, ls in styles:
        tbl, ece = reliability_table(views[view], n_bins=n_bins, weight=weight)
        ax.plot(
            tbl["mean_predicted"], tbl["observed_rate"], marker="o", ms=4, color=color, ls=ls,
            label=f"{view}, {weight}-weighted (ECE {ece:.3f})",
        )
    ax.set_xlabel("mean predicted P(pathogenic)")
    ax.set_ylabel("observed fraction pathogenic")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")

    ax_hist.hist(oof["y_proba"], bins=20, range=(0, 1), color="C0", alpha=0.7)
    ax_hist.set_xlabel("predicted probability")
    ax_hist.set_ylabel("variants")
    ax_hist.set_title("Score distribution")
    fig.tight_layout()
    return fig


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate_oof(oof: pd.DataFrame, method: str) -> pd.DataFrame:
    """Leave-one-fold-out recalibration of the pooled out-of-fold probabilities.

    For each outer fold ``k`` the map is fitted on the out-of-fold predictions of the
    *other* folds (different genes) and applied to fold ``k``. So the calibrated score
    of a variant never saw its own gene. ``method``: ``"platt"`` (logistic on the
    logit of the score; 2 parameters) or ``"isotonic"`` (monotone step function).
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    if method not in {"platt", "isotonic"}:
        raise ValueError("method must be 'platt' or 'isotonic'")
    out = oof.copy()
    for fold in sorted(oof["fold"].unique()):
        fit, held = oof[oof["fold"] != fold], oof["fold"] == fold
        if method == "platt":
            model = LogisticRegression(penalty=None, max_iter=1000)
            model.fit(_logit(fit["y_proba"]).reshape(-1, 1), fit["y_true"])
            out.loc[held, "y_proba"] = model.predict_proba(
                _logit(oof.loc[held, "y_proba"]).reshape(-1, 1)
            )[:, 1]
        else:
            model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            model.fit(fit["y_proba"], fit["y_true"])
            out.loc[held, "y_proba"] = model.predict(oof.loc[held, "y_proba"])
    return out


def calibration_slope_intercept(oof: pd.DataFrame) -> pd.DataFrame:
    """Per outer fold (and pooled): fit ``observed ~ sigmoid(a + b * logit(score))``.

    ``b`` (slope) < 1 means over-confident, > 1 under-confident; ``a`` (intercept) shifts
    all probabilities up (> 0) or down (< 0). Perfect calibration is ``a = 0, b = 1``.
    """
    from sklearn.linear_model import LogisticRegression

    rows = []
    groups = [(f"fold {int(f)}", part) for f, part in oof.groupby("fold")] + [("pooled", oof)]
    for name, part in groups:
        model = LogisticRegression(penalty=None, max_iter=1000)
        model.fit(_logit(part["y_proba"]).reshape(-1, 1), part["y_true"])
        rows.append(
            {"scope": name, "slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}
        )
    return pd.DataFrame(rows).set_index("scope")


def calibration_check(
    result: dict,
    *,
    exclude: Sequence[str] = DEFAULT_EXCLUDE,
    min_variants: int = MIN_GENE_VARIANTS,
    n_bins: int = 10,
    plot: bool = True,
    verbose: bool = True,
) -> dict:
    """Is post-hoc calibration worth it? Compare raw vs Platt vs isotonic, honestly.

    Calibration maps are fitted leave-one-fold-out (see ``calibrate_oof``), so the
    comparison is on genes the map never saw. Reports log-loss, Brier and ECE (all
    genes and excl. BRCA1/2), per-gene log-loss, the per-fold paired log-loss change,
    and the calibration slope / intercept of the raw scores.

    Rule of thumb printed as a hint (you decide): Platt is worth adding when it lowers
    log-loss in nearly every fold by a non-trivial amount *and* the raw slope is clearly
    away from 1 or the intercept clearly away from 0.
    """
    raw = result["oof"]
    variants = {"raw": raw, "platt": calibrate_oof(raw, "platt"), "isotonic": calibrate_oof(raw, "isotonic")}

    rows = []
    for view in _views(raw, exclude):
        for name, oof in variants.items():
            part = _views(oof, exclude)[view]
            folds = per_fold_metrics(part)
            genes = per_gene_metrics(part, min_variants=min_variants)
            rows.append(
                {
                    "view": view,
                    "method": name,
                    "log_loss": folds["log_loss"].mean(),
                    "log_loss_std": folds["log_loss"].std(),
                    "per_gene_log_loss": genes["log_loss"].mean(),
                    "brier": folds["brier"].mean(),
                    "ece": reliability_table(part, n_bins=n_bins)[1],
                    "ece_gene_weighted": reliability_table(part, n_bins=n_bins, weight="gene")[1],
                }
            )
    table = pd.DataFrame(rows).set_index(["view", "method"])

    folds_raw = per_fold_metrics(raw)["log_loss"]
    paired = pd.DataFrame(
        {
            "raw_log_loss": folds_raw,
            "platt_minus_raw": per_fold_metrics(variants["platt"])["log_loss"] - folds_raw,
            "isotonic_minus_raw": per_fold_metrics(variants["isotonic"])["log_loss"] - folds_raw,
        }
    )  # negative = calibration helped
    slope = calibration_slope_intercept(raw)

    gain = -paired["platt_minus_raw"]
    n_better = int((gain > 0).sum())
    hint = (
        f"Platt lowered log-loss in {n_better}/{len(gain)} folds "
        f"(mean change in log-loss {-gain.mean():+.4f}, negative = better); "
        f"raw pooled slope={slope.loc['pooled', 'slope']:.2f}, "
        f"intercept={slope.loc['pooled', 'intercept']:+.2f}."
    )
    if n_better >= len(gain) - 1 and gain.mean() >= 0.005:
        hint += " -> Looks worth adding Platt."
    elif gain.mean() <= 0:
        hint += " -> Platt does not help on average; keep the raw scores."
    elif gain.mean() < 0.002:
        hint += " -> Gain is negligible; raw scores are fine."
    else:
        hint += " -> Marginal; decide on how much calibration matters downstream."

    out = {"table": table, "paired": paired, "slope_intercept": slope, "hint": hint}

    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for (name, oof), color in zip(variants.items(), ["C0", "C1", "C2"]):
            tbl, ece = reliability_table(oof, n_bins=n_bins)
            ax.plot(tbl["mean_predicted"], tbl["observed_rate"], marker="o", ms=4, color=color,
                    label=f"{name} (ECE {ece:.3f})")
        ax.set_xlabel("mean predicted P(pathogenic)")
        ax.set_ylabel("observed fraction pathogenic")
        ax.set_title("Raw vs recalibrated (leave-one-fold-out)")
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        out["figure"] = fig

    if verbose:
        print("Raw vs Platt vs isotonic (maps fitted on the other folds; lower is better):")
        print(table.round(4).to_string())
        print("\nPer-fold log-loss change (negative = calibration helped):")
        print(paired.round(4).to_string())
        print("\nCalibration slope / intercept of the raw scores (ideal: slope 1, intercept 0):")
        print(slope.round(3).to_string())
        print("\n" + hint)
    return out


def operating_point_check(result: dict, *, fixed: float = 0.5, verbose: bool = True) -> dict:
    """Is a tuned decision threshold worth it? Fixed cutoff vs Youden fitted on the other folds.

    The tuned threshold (Youden's J, maximising TPR - FPR) is fitted on the out-of-fold
    predictions of the *other* folds and applied to the held-out fold, so it never saw the
    genes it is scored on. Compare with a plain fixed cutoff (default 0.5). Hard-label metrics
    depend on this choice; log-loss and ROC-AUC do not.
    """
    oof = result["oof"]
    rows = []
    for fold in sorted(oof["fold"].unique()):
        others, held = oof[oof["fold"] != fold], oof[oof["fold"] == fold]
        tuned = pick_threshold(others["y_true"], others["y_proba"], method="youden")
        for rule, thr in [(f"fixed {fixed:g}", fixed), ("Youden (fitted on other folds)", tuned)]:
            m = classification_metrics_at_threshold(held["y_true"], held["y_proba"], thr)
            specificity = m["tn"] / (m["tn"] + m["fp"]) if (m["tn"] + m["fp"]) else np.nan
            rows.append(
                {
                    "fold": int(fold),
                    "rule": rule,
                    "threshold": thr,
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": (m["recall"] + specificity) / 2,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                }
            )
    by_fold = pd.DataFrame(rows)
    summary = (
        by_fold.groupby("rule")[["threshold", "accuracy", "balanced_accuracy", "precision", "recall", "f1"]]
        .agg(["mean", "std"])
    )
    if verbose:
        print("Fixed cutoff vs tuned (Youden) cutoff on held-out folds, mean/std over folds:")
        print(summary.round(3).to_string())
    return {"by_fold": by_fold, "summary": summary}


def baseline_gain(result: dict) -> dict[str, pd.DataFrame]:
    """What does the SELECTED pipeline add beyond each baseline (e.g. phyloP alone)? Paired by outer fold.

    Per baseline: for every outer fold the selected pipeline's and the baseline's log-loss, ROC-AUC and
    Brier, their difference (``gain``), and a mean row. Log-loss/Brier: negative gain = the model is better.
    ROC-AUC: positive gain = the model is better. Same folds, same genes: the differences are paired.
    """
    per = result["per_algorithm"]
    sel = per[per["selected"]].set_index("outer_fold")
    out = {}
    for name in result.get("baselines", []):
        base = per[per["estimator"] == name].set_index("outer_fold")
        table = pd.DataFrame(
            {
                "selected_log_loss": sel["log_loss"],
                "baseline_log_loss": base["log_loss"],
                "log_loss_gain": sel["log_loss"] - base["log_loss"],
                "selected_roc_auc": sel["roc_auc"],
                "baseline_roc_auc": base["roc_auc"],
                "roc_auc_gain": sel["roc_auc"] - base["roc_auc"],
                "selected_brier": sel["brier"],
                "baseline_brier": base["brier"],
                "brier_gain": sel["brier"] - base["brier"],
            }
        ).sort_index()
        table.loc["mean"] = table.mean()
        out[name] = table
    return out


def missense_scores(result: dict) -> pd.DataFrame:
    """Scores on the MISSENSE variants only (the VUS-like subset), next to the all-variant scores.

    About 83% of the VUS are missense, but in the labelled data nonsense, synonymous and splice-site
    variants are almost always pathogenic / benign, so the pooled scores are flattered by easy classes.
    This is the same out-of-fold predictions restricted to missense variants, scored per outer fold
    (mean and std over folds). One row per algorithm, baseline and the SELECTED pipeline.
    """
    folded = result["folded"]
    vtype = folded["variant_type"] if "variant_type" in folded.columns else variant_type_from_names(folded["Name"])
    missense_ids = set(folded.loc[vtype.to_numpy() == "missense", "VariationID"])
    sources = {**result.get("oof_by_estimator", {}), "SELECTED pipeline": result["oof"]}
    rows = []
    for who, oof in sources.items():
        part = oof[oof["VariationID"].isin(missense_ids)]
        mis, allv = per_fold_metrics(part), per_fold_metrics(oof)
        rows.append(
            {
                "who": f"{who} (baseline)" if who in result.get("baselines", []) else who,
                "n_missense": len(part),
                "prevalence": float(part["y_true"].mean()),
                "roc_auc": mis["roc_auc"].mean(),
                "roc_auc_std": mis["roc_auc"].std(),
                "log_loss": mis["log_loss"].mean(),
                "log_loss_std": mis["log_loss"].std(),
                "brier": mis["brier"].mean(),
                "roc_auc_all_types": allv["roc_auc"].mean(),
                "log_loss_all_types": allv["log_loss"].mean(),
            }
        )
    return pd.DataFrame(rows)


def winner_consistency(result: dict, *, tol: float = 0.005, top: int = 5, verbose: bool = True) -> dict:
    """Are the winning hyperparameters the same in every outer fold?

    Works on a ``run_nested_cv_compare`` result. Every outer fold scored the **same** candidate
    list, so winners are directly comparable. Returns:

    * ``votes``: which algorithm was selected in each fold.
    * ``winners``: per algorithm, the winning hyperparameter set of each outer fold side by side.
    * ``agreement``: per algorithm and hyperparameter, the most common winning value and in how
      many folds it won (``5/5`` = fully consistent).
    * ``flatness``: per algorithm, how many candidates were within ``tol`` inner log-loss of the
      best, per fold. Many near-ties = a flat surface, so differing winners are noise, not a problem.
    * ``ranks``: per algorithm, the ``top`` candidates by average rank over the outer folds
      (rank 1 = best in that fold). A candidate that is top-ranked in every fold is a robust choice.
    """
    per = result["per_algorithm"]
    trials = result["tuning_log"]
    estimators = list(result.get("estimators") or per["estimator"].unique())
    n_folds = per["outer_fold"].nunique()

    sel = per[per["selected"]].sort_values("outer_fold")
    votes = (
        sel[["outer_fold", "estimator", "gap_to_next_algorithm"]].set_index("outer_fold")
    )

    winners, agree_rows, rank_tables = {}, [], {}
    for est in estimators:
        part = per[per["estimator"] == est].sort_values("outer_fold")
        table = pd.DataFrame(
            [json.loads(p) for p in part["params"]], index=part["outer_fold"].values, dtype=object
        )
        table.index.name = "outer_fold"
        table.insert(0, "inner_log_loss", part["inner_log_loss"].values)
        winners[est] = table
        for col in table.columns.drop("inner_log_loss"):
            counts = table[col].astype(str).value_counts()
            agree_rows.append(
                {
                    "estimator": est,
                    "param": col,
                    "most_common": counts.index[0],
                    "folds_agreeing": f"{counts.iloc[0]}/{len(table)}",
                    "distinct_values": len(counts),
                }
            )

        # Rank of every candidate inside each fold (same candidates in every fold).
        t = trials[trials["estimator"] == est]
        wide = t.pivot(index="trial", columns="outer_fold", values="inner_mean_log_loss")
        sets = t.groupby("trial")["params"].nunique()
        if (sets == 1).all():  # old runs drew different candidates per fold: ranks are meaningless
            ranks = wide.rank(axis=0, method="min").astype(int)
            ranks.columns = [f"rank_fold_{c}" for c in ranks.columns]
            ranks["avg_rank"] = ranks.mean(axis=1)
            ranks.insert(0, "params", t.groupby("trial")["params"].first())
            rank_tables[est] = ranks.sort_values("avg_rank").head(top)

    t = trials.copy()
    best = t.groupby(["estimator", "outer_fold"])["inner_mean_log_loss"].transform("min")
    t["near_best"] = t["inner_mean_log_loss"] <= best + tol
    per_fold = t.groupby(["estimator", "outer_fold"])["near_best"].sum().unstack("outer_fold")
    flatness = pd.DataFrame(
        {
            "n_candidates": t.groupby("estimator")["trial"].nunique(),
            f"near_best_within_{tol:g}": per_fold.apply(lambda r: ",".join(str(int(v)) for v in r), axis=1),
        }
    ).reindex(estimators)

    out = {
        "votes": votes,
        "winners": winners,
        "agreement": pd.DataFrame(agree_rows),
        "flatness": flatness,
        "ranks": rank_tables,
    }
    if verbose:
        print(f"Algorithm selected in each of the {n_folds} outer folds:")
        print(votes.round(4).to_string())
        print("\nAgreement of the winning hyperparameters across folds (5/5 = identical in every fold):")
        print(out["agreement"].to_string(index=False))
        print(f"\nCandidates within {tol:g} log-loss of the fold's best (one number per fold):")
        print(flatness.to_string())
        for est in estimators:
            print(f"\n=== {est}: winning set per outer fold ===")
            print(winners[est].round(4).to_string())
            if est in rank_tables:
                print(f"--- {est}: best average rank over folds (rank 1 = best in the fold) ---")
                print(rank_tables[est].drop(columns="params").round(1).to_string())
    return out


def report_nested_cv(
    result: dict,
    *,
    exclude: Sequence[str] = DEFAULT_EXCLUDE,
    min_variants: int = MIN_GENE_VARIANTS,
    min_per_class: int = MIN_GENE_PER_CLASS,
    n_bins: int = 10,
    plot: bool = True,
    verbose: bool = True,
) -> dict:
    """Run every extra report on a nested-CV ``result``.

    Returns ``summary`` (by-fold and per-gene metrics, all genes vs excl. BRCA1/2),
    ``by_fold``, ``per_gene``, ``ece`` (table), ``missense`` (scores on missense variants only), ``baseline_gain`` (selected pipeline vs each baseline, when
    the result has baselines) and, if ``plot``, the ``figure``.
    """
    oof = result["oof"]
    summary = summarize(
        oof, exclude=exclude, min_variants=min_variants, min_per_class=min_per_class
    )
    per_gene = per_gene_metrics(oof, min_variants=min_variants, min_per_class=min_per_class)
    by_fold = per_fold_metrics(oof)

    ece_rows = []
    for view, part in _views(oof, exclude).items():
        for weight in ("variant", "gene"):
            _, ece = reliability_table(part, n_bins=n_bins, weight=weight)
            ece_rows.append({"view": view, "weighting": weight, "ece": ece})
    ece_table = pd.DataFrame(ece_rows)

    out = {"summary": summary, "by_fold": by_fold, "per_gene": per_gene, "ece": ece_table}
    if "folded" in result:
        out["missense"] = missense_scores(result)
    gains = baseline_gain(result) if "per_algorithm" in result else {}
    if gains:
        out["baseline_gain"] = gains
    if plot:
        out["figure"] = plot_reliability(oof, exclude=exclude, n_bins=n_bins)

    if verbose:
        n_eligible = int(per_gene["roc_auc"].notna().sum())
        print(
            f"Per-gene metrics use genes with >= {min_variants} variants "
            f"(ROC-AUC: and >= {min_per_class} of each class): {n_eligible} genes."
        )
        print("\nSummary (by_fold = mean/std over outer folds; per_gene = over genes):")
        print(summary.round(3).to_string())
        print("\nECE (lower = better calibrated):")
        print(ece_table.round(3).to_string(index=False))
        for name, table in gains.items():
            print(f"\nSELECTED pipeline vs {name} baseline, paired by outer fold "
                  "(log-loss/Brier gain < 0 and ROC-AUC gain > 0 mean the model is better):")
            print(table.round(3).to_string())
        if "missense" in out:
            print("\nMISSENSE variants only (the VUS-like subset), per outer fold mean; "
                  "right-hand columns = all variant types:")
            print(out["missense"].round(3).to_string(index=False))
        print("\n" + PHYLOP_CAVEAT)
    return out
