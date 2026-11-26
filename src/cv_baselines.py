"""Generic gene-grouped nested CV engine (all four algorithms share it).

Algorithms: ``xgboost``, ``logistic`` (elastic net), ``random_forest``, ``catboost``.
Each has a ``fit(train_df, test_df, params, seed=...)`` that returns a dict, plus a
search space; ``tune_inner`` / ``fit_outer`` / ``run_nested_cv_baseline`` work for any
of them. ``cv_compare.run_nested_cv_compare`` runs all of them in ONE nested CV.

Selection rule everywhere: lowest mean inner log-loss. No threshold is tuned in
the loop (hard-label metrics use a fixed ``threshold``, default 0.5), no early
stopping, no class weighting. Protocol: ``docs/NESTED_CV.md``.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler

from cv_train_eval import (
    DEFAULT_N_FOLDS,
    DEFAULT_N_TUNING_TRIALS,
    run_cv_folds,
)
from cv_train_eval import PARAM_DISTRIBUTIONS as XGB_PARAM_DISTRIBUTIONS
from features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    DEFAULT_SEED,
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    TARGET_COLUMN,
    align_categories_to_train,
    build_feature_matrix,
    classification_metrics_at_threshold,
    encode_for_sklearn,
    fit_predict,
    probability_metrics,
    project_root,
)

DEFAULT_THRESHOLD = 0.5  # fixed cutoff for hard-label metrics (not tuned in the loop)

# CatBoost otherwise dumps TensorBoard/error logs into cwd/catboost_info.
CATBOOST_TRAIN_DIR = project_root / "models" / "catboost_info"


def catboost_train_dir() -> str:
    """Directory for CatBoost training logs (not the saved .cbm)."""
    CATBOOST_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    return str(CATBOOST_TRAIN_DIR)

LOGISTIC_PARAM_DISTRIBUTIONS = {
    "C": [0.01, 0.1, 1.0, 10.0],
    "l1_ratio": [0.0, 0.5, 1.0],  # 0 = ridge, 1 = lasso
}

RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 150, 200, 250, 300, 350, 400],  # more trees never overfit a forest; only depth / leaf size do
    "max_depth": [4, 6, 10, None],
    "min_samples_leaf": [1, 5, 10],
    "max_features": ["sqrt", 0.5, 0.8],
}

CATBOOST_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 150, 200, 250, 300, 350, 400],  # searched; no early stopping
    "depth": [4, 6, 8],
    "learning_rate": [0.03, 0.05, 0.1],
    "l2_leaf_reg": [1.0, 3.0, 5.0],
    "subsample": [0.7, 0.8, 0.9],
}

PARAM_DISTRIBUTIONS = {
    "xgboost": XGB_PARAM_DISTRIBUTIONS,
    "logistic": LOGISTIC_PARAM_DISTRIBUTIONS,
    "random_forest": RF_PARAM_DISTRIBUTIONS,
    "catboost": CATBOOST_PARAM_DISTRIBUTIONS,
}

FitFn = Callable[..., dict]


def make_logistic_model(params: dict, *, seed: int = DEFAULT_SEED) -> LogisticRegression:
    return LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        max_iter=5000,
        random_state=seed,
        C=float(params["C"]),
        l1_ratio=float(params["l1_ratio"]),
    )


def make_random_forest_model(params: dict, *, seed: int = DEFAULT_SEED) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_jobs=4,
        random_state=seed,
        n_estimators=int(params["n_estimators"]),
        max_depth=params["max_depth"],
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=params["max_features"],
    )


def make_catboost_model(params: dict, *, seed: int = DEFAULT_SEED):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        thread_count=4,
        verbose=False,
        iterations=max(1, int(params["n_estimators"])),
        use_best_model=False,
        bootstrap_type="Bernoulli",
        depth=int(params["depth"]),
        learning_rate=float(params["learning_rate"]),
        l2_leaf_reg=float(params["l2_leaf_reg"]),
        subsample=float(params["subsample"]),
        train_dir=catboost_train_dir(),
        allow_writing_files=True,
    )


def fit_logistic(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: dict,
    *,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Elastic-net logistic; one-hot cats fitted on ``train_df`` only."""
    X_fit, (X_test,), y_fit, (y_test,), names = encode_for_sklearn(train_df, test_df)
    model = make_logistic_model(params, seed=seed)
    model.fit(X_fit, y_fit)
    proba_test = model.predict_proba(X_test)[:, 1]
    coef = np.abs(model.coef_.ravel())
    return {
        "proba_test": proba_test,
        "proba_train": model.predict_proba(X_fit)[:, 1],
        "test_auc": float(roc_auc_score(y_test, proba_test)),
        "importance": pd.Series(coef, index=names),
        "n_estimators": None,
        "model": model,
    }


def fit_random_forest(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: dict,
    *,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Random forest; one-hot cats fitted on ``train_df`` only."""
    X_fit, (X_test,), y_fit, (y_test,), names = encode_for_sklearn(train_df, test_df)
    model = make_random_forest_model(params, seed=seed)
    model.fit(X_fit, y_fit)
    proba_test = model.predict_proba(X_test)[:, 1]
    return {
        "proba_test": proba_test,
        "proba_train": model.predict_proba(X_fit)[:, 1],
        "test_auc": float(roc_auc_score(y_test, proba_test)),
        "importance": pd.Series(model.feature_importances_, index=names),
        "n_estimators": int(params["n_estimators"]),
        "model": model,
    }


def _catboost_matrices(
    train_df: pd.DataFrame,
    *others: pd.DataFrame,
) -> tuple[pd.DataFrame, tuple[pd.DataFrame, ...], pd.Series, tuple[pd.Series, ...], list[int]]:
    frames = [build_feature_matrix(train_df)[0]]
    ys = [(train_df[TARGET_COLUMN] == "pathogenic").astype(int)]
    for frame in others:
        X, y = build_feature_matrix(frame)
        frames.append(X)
        ys.append(y)
    aligned = align_categories_to_train(*frames)
    out_x = []
    for X in aligned:
        X = X.copy()
        for col in BOOLEAN_FEATURES:
            X[col] = X[col].astype(int)
        for col in CATEGORICAL_FEATURES:
            X[col] = X[col].astype("string")
        out_x.append(X)
    cat_idx = [out_x[0].columns.get_loc(col) for col in CATEGORICAL_FEATURES]
    return out_x[0], tuple(out_x[1:]), ys[0], tuple(ys[1:]), cat_idx


def prepare_catboost_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[int]]:
    """Single-frame CatBoost matrix: bools as int, cats as strings, plus cat indices."""
    X, y = build_feature_matrix(df)
    X = X.copy()
    for col in BOOLEAN_FEATURES:
        X[col] = X[col].astype(int)
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("string").fillna("__MISSING__")
    cat_idx = [int(X.columns.get_loc(col)) for col in CATEGORICAL_FEATURES]
    return X, y, cat_idx


def fit_catboost(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: dict,
    *,
    seed: int = DEFAULT_SEED,
) -> dict:
    """CatBoost with native categoricals; ``params["n_estimators"]`` sets the iterations."""
    params = dict(params)
    iterations = max(1, int(params["n_estimators"]))
    X_train, (X_test,), y_train, (y_test,), cat_idx = _catboost_matrices(train_df, test_df)
    model = make_catboost_model(params, seed=seed)
    model.fit(X_train, y_train, cat_features=cat_idx)
    proba_test = model.predict_proba(X_test)[:, 1]
    importance = pd.Series(model.get_feature_importance(), index=FEATURE_COLUMNS)
    return {
        "proba_test": proba_test,
        "proba_train": model.predict_proba(X_train)[:, 1],
        "test_auc": float(roc_auc_score(y_test, proba_test)),
        "importance": importance,
        "n_estimators": iterations,
        "model": model,
    }


def fit_xgboost(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: dict,
    *,
    seed: int = DEFAULT_SEED,
) -> dict:
    """XGBoost with native categoricals; ``params["n_estimators"]`` sets the trees."""
    model, proba_test, test_auc, proba_train = fit_predict(
        train_df, test_df, params=params, seed=seed
    )
    return {
        "proba_test": proba_test,
        "proba_train": proba_train,
        "test_auc": test_auc,
        "importance": pd.Series(model.feature_importances_, index=FEATURE_COLUMNS),
        "n_estimators": int(dict(params).get("n_estimators", 500)),
        "model": model,
    }


ESTIMATORS: dict[str, dict] = {
    "xgboost": {
        "fit": fit_xgboost,
        "param_distributions": XGB_PARAM_DISTRIBUTIONS,
    },
    "logistic": {
        "fit": fit_logistic,
        "param_distributions": LOGISTIC_PARAM_DISTRIBUTIONS,
    },
    "random_forest": {
        "fit": fit_random_forest,
        "param_distributions": RF_PARAM_DISTRIBUTIONS,
    },
    "catboost": {
        "fit": fit_catboost,
        "param_distributions": CATBOOST_PARAM_DISTRIBUTIONS,
    },
}


def fit_phylop_only(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: dict,
    *,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Baseline: plain logistic regression on phyloP alone (no tuning, no other feature).

    Shows how much of the score is conservation by itself; the real models must beat it to justify
    their other features. Not a candidate for selection (it is not in ``ESTIMATORS``).
    """
    def column(df: pd.DataFrame) -> np.ndarray:
        values = pd.to_numeric(df["phylop_100way"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        return values.reshape(-1, 1)

    X_fit, X_test = column(train_df), column(test_df)
    median = float(np.nanmedian(X_fit))
    X_fit, X_test = np.where(np.isnan(X_fit), median, X_fit), np.where(np.isnan(X_test), median, X_test)
    y_fit = (train_df[TARGET_COLUMN] == "pathogenic").astype(int).to_numpy()
    y_test = (test_df[TARGET_COLUMN] == "pathogenic").astype(int).to_numpy()
    model = LogisticRegression(penalty=None, max_iter=1000)
    model.fit(X_fit, y_fit)
    proba_test = model.predict_proba(X_test)[:, 1]
    return {
        "proba_test": proba_test,
        "proba_train": model.predict_proba(X_fit)[:, 1],
        "test_auc": float(roc_auc_score(y_test, proba_test)),
        "importance": pd.Series({"phylop_100way": 1.0}),
        "n_estimators": None,
        "model": model,
    }


# Reference models scored next to the candidates in the nested CV but NEVER selected.
BASELINES: dict[str, dict] = {
    "phylop_only": {"fit": fit_phylop_only, "param_distributions": {}},
}


def tune_inner(
    pool: pd.DataFrame,
    fit_fn: FitFn,
    param_distributions: dict,
    *,
    n_trials: int = DEFAULT_N_TUNING_TRIALS,
    seed: int = DEFAULT_SEED,
    sampler_seed: int | None = None,
) -> tuple[dict, float, int | None, pd.DataFrame]:
    """Inner gene-grouped CV on ``pool``: pick hyperparameters by mean inner log-loss.

    ``sampler_seed`` (default: ``seed``) fixes WHICH candidates are drawn. The nested CV passes
    the same value for every outer fold, so every fold scores the same candidate list and the
    per-fold winners can be compared (``cv_report.winner_consistency``).

    Random search over ``param_distributions`` (``n_trials`` draws). Each trial is scored
    by leaving each pool fold out in turn (train on the other pool folds, score the held-out
    one); the trial score is the **mean log-loss** over those inner folds, lowest wins (the
    first trial wins ties). Inner ROC-AUC is logged only. ``n_estimators`` is an ordinary
    searched hyperparameter where the model has one. No threshold, early stopping or class
    weighting is involved.

    Returns ``(best_params, best_inner_log_loss, best_n_estimators_or_None, trials_df)``.
    """
    inner_folds = sorted(int(f) for f in pool["fold"].unique())
    if len(inner_folds) < 2:
        raise ValueError("Need >= 2 folds in the outer-train pool for inner CV.")

    sampler = ParameterSampler(
        param_distributions, n_iter=n_trials, random_state=seed if sampler_seed is None else sampler_seed
    )
    trial_rows = []
    best_params: dict | None = None
    best_inner_logloss = np.inf

    for trial_idx, params in enumerate(sampler):
        params = dict(params)
        fold_aucs = []
        fold_loglosses = []
        for inner_test_fold in inner_folds:
            train_df = pool[pool["fold"] != inner_test_fold]
            test_df = pool[pool["fold"] == inner_test_fold]

            result = fit_fn(train_df, test_df, params, seed=seed)
            fold_aucs.append(result["test_auc"])
            y_inner = (test_df[TARGET_COLUMN] == "pathogenic").astype(int).to_numpy()
            fold_loglosses.append(
                probability_metrics(y_inner, result["proba_test"])["log_loss"]
            )

        mean_logloss = float(np.mean(fold_loglosses))
        trial_rows.append(
            {
                "trial": trial_idx,
                "inner_mean_log_loss": mean_logloss,
                "inner_std_log_loss": float(np.std(fold_loglosses)),
                "inner_mean_roc_auc": float(np.mean(fold_aucs)),
                "params": json.dumps(params),
                **params,
            }
        )
        if mean_logloss < best_inner_logloss:
            best_inner_logloss = mean_logloss
            best_params = params

    assert best_params is not None
    best_n_estimators = (
        int(best_params["n_estimators"]) if "n_estimators" in best_params else None
    )
    return best_params, best_inner_logloss, best_n_estimators, pd.DataFrame(trial_rows)


# Old name, kept so existing callers keep working.
nested_tune_baseline = tune_inner


def fit_outer(
    pool: pd.DataFrame,
    outer_test_df: pd.DataFrame,
    fit_fn: FitFn,
    params: dict,
    *,
    seed: int = DEFAULT_SEED,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[dict, dict, pd.Series]:
    """Refit on the whole ``pool`` with ``params`` and score the outer test fold.

    Returns ``(metrics, fit_result, y_test)``. ``metrics`` has the outer-test scores plus
    in-sample (train) log-loss / ROC-AUC and the train-vs-test gap, an overfit diagnostic:
    a large gap means the model memorises its training genes. The gap is expected to be
    positive (and huge for random forests, whose trees see their own rows); what matters is
    that the *test* score is good, and the inner search already picks by held-out genes.
    """
    result = fit_fn(pool, outer_test_df, params, seed=seed)
    y_test = (outer_test_df[TARGET_COLUMN] == "pathogenic").astype(int)
    y_train = (pool[TARGET_COLUMN] == "pathogenic").astype(int)
    proba = result["proba_test"]
    cls = classification_metrics_at_threshold(y_test, proba, threshold)
    prob = probability_metrics(y_test, proba)
    train_prob = probability_metrics(y_train, result["proba_train"])
    train_auc = float(roc_auc_score(y_train, result["proba_train"]))

    metrics = {
        "n_train": len(pool),
        "n_test": len(outer_test_df),
        "n_test_genes": outer_test_df[GROUP_COLUMN].nunique(),
        "threshold": float(threshold),
        "log_loss": prob["log_loss"],
        "brier": prob["brier"],
        "prevalence": float(y_test.mean()),
        "roc_auc": result["test_auc"],
        "pr_auc": float(average_precision_score(y_test, proba)),
        "train_log_loss": train_prob["log_loss"],
        "train_roc_auc": train_auc,
        "overfit_gap_log_loss": prob["log_loss"] - train_prob["log_loss"],
        "overfit_gap_roc_auc": train_auc - result["test_auc"],
        "accuracy": cls["accuracy"],
        "precision": cls["precision"],
        "recall": cls["recall"],
        "f1": cls["f1"],
        "tn": cls["tn"],
        "fp": cls["fp"],
        "fn": cls["fn"],
        "tp": cls["tp"],
    }
    return metrics, result, y_test


def oof_predictions(
    folded: pd.DataFrame,
    fit_fn: FitFn,
    params: dict,
    *,
    seed: int = DEFAULT_SEED,
    importances: list[pd.Series] | None = None,
) -> pd.DataFrame:
    """Out-of-fold predictions on ALL labelled rows for one fixed hyperparameter set.

    Leave one gene fold out at a time (train on the other folds). Every variant is scored by a
    model that never saw its gene. Used to pick the final model's decision threshold.
    If ``importances`` is a list, each fold's feature importance is appended to it.
    """
    parts = []
    for fold in sorted(int(f) for f in folded["fold"].unique()):
        train_df = folded[folded["fold"] != fold]
        test_df = folded[folded["fold"] == fold]
        result = fit_fn(train_df, test_df, params, seed=seed)
        if importances is not None:
            importances.append(result["importance"].rename(f"fold_{fold}"))
        parts.append(
            pd.DataFrame(
                {
                    "VariationID": test_df["VariationID"].values,
                    "gene": test_df[GROUP_COLUMN].values,
                    "fold": fold,
                    "y_true": (test_df[TARGET_COLUMN] == "pathogenic").astype(int).values,
                    "y_proba": result["proba_test"],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def oof_frame(
    outer_test_df: pd.DataFrame, outer_fold: int, y_test: pd.Series, proba: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Out-of-fold predictions of one outer fold (one row per variant)."""
    return pd.DataFrame(
        {
            "VariationID": outer_test_df["VariationID"].values,
            "gene": outer_test_df[GROUP_COLUMN].values,
            "fold": outer_fold,
            "y_true": y_test.values,
            "y_proba": proba,
            "threshold": threshold,
            "y_pred": (proba >= threshold).astype(int),
        }
    )


def summarize_importance(importances: list[pd.Series]) -> pd.DataFrame:
    df = pd.concat(importances, axis=1).fillna(0.0)
    df["mean"] = df.mean(axis=1)
    df["std"] = df.std(axis=1)
    return df.sort_values("mean", ascending=False)


def run_nested_cv_baseline(
    estimator: str,
    folded: pd.DataFrame | None = None,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    n_trials: int = DEFAULT_N_TUNING_TRIALS,
    seed: int = DEFAULT_SEED,
    param_distributions: dict | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    verbose: bool = True,
) -> dict:
    """Nested gene-grouped CV for ONE algorithm (``xgboost``, ``logistic``,
    ``random_forest`` or ``catboost``). To compare algorithms inside one nested CV use
    ``cv_compare.run_nested_cv_compare``.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"Unknown estimator {estimator!r}; expected one of {list(ESTIMATORS)}")
    spec = ESTIMATORS[estimator]
    distributions = param_distributions or spec["param_distributions"]
    fit_fn: FitFn = spec["fit"]

    if folded is None:
        folded = run_cv_folds(n_folds=n_folds, seed=seed)

    fold_rows = []
    oof_parts = []
    importances = []
    tuning_logs = []

    for outer_fold in range(n_folds):
        outer_test_df = folded[folded["fold"] == outer_fold].reset_index(drop=True)
        pool = folded[folded["fold"] != outer_fold].reset_index(drop=True)

        best_params, best_inner_logloss, n_estimators, trials = tune_inner(
            pool, fit_fn, distributions, n_trials=n_trials, seed=seed + outer_fold, sampler_seed=seed
        )
        trials = trials.copy()
        trials.insert(0, "outer_fold", outer_fold)
        tuning_logs.append(trials)

        metrics, result, y_test = fit_outer(
            pool, outer_test_df, fit_fn, best_params, seed=seed, threshold=threshold
        )
        row = {
            "fold": outer_fold,
            "best_inner_log_loss": best_inner_logloss,
            "n_estimators": n_estimators,
            **metrics,
            **{f"param_{key}": value for key, value in best_params.items()},
        }
        fold_rows.append(row)
        if verbose:
            trees_msg = f"  n_estimators={n_estimators}" if n_estimators is not None else ""
            print(
                f"outer {outer_fold}: LogLoss={row['log_loss']:.3f}  ROC={row['roc_auc']:.3f}  "
                f"(train ROC {row['train_roc_auc']:.3f})  P={row['precision']:.3f}  "
                f"R={row['recall']:.3f}  Acc={row['accuracy']:.3f}{trees_msg}"
            )

        oof_parts.append(oof_frame(outer_test_df, outer_fold, y_test, result["proba_test"], threshold))
        importances.append(result["importance"].rename(f"fold_{outer_fold}"))

    fold_metrics = pd.DataFrame(fold_rows).set_index("fold")
    confusion_total = fold_metrics[["tn", "fp", "fn", "tp"]].sum().astype(int)
    cls_summary = fold_metrics[
        ["threshold", "accuracy", "precision", "recall", "f1"]
    ].agg(["mean", "std", "min", "max"])

    return {
        "estimator": estimator,
        "folded": folded,
        "fold_metrics": fold_metrics,
        "oof": pd.concat(oof_parts, ignore_index=True),
        "tuning_log": pd.concat(tuning_logs, ignore_index=True),
        "importance": summarize_importance(importances),
        "confusion_total": confusion_total,
        "classification_summary": cls_summary,
        "threshold": float(threshold),
        "config": {
            "estimator": estimator,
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
