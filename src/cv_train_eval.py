"""Gene-grouped CV folds (and thin XGBoost wrappers around the generic nested CV).

Assigns each gene to a fold. The nested CV itself lives in ``cv_baselines`` (one
algorithm) and ``cv_compare`` (all algorithms in one nested CV).

Writes:
  data/processed/cv_folds.parquet   (column ``fold`` ∈ {0 .. n_folds-1})
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from features import (
    DEFAULT_SEED,
    GROUP_COLUMN,
    TARGET_COLUMN,
    _keep_columns,
    data_processed,
    gene_stats,
    prepare_modeling_frame,
    resolve_position_matched_path,
    split_summary,
)

CV_FOLDS_OUT = data_processed / "cv_folds.parquet"

DEFAULT_N_FOLDS = 5
DEFAULT_N_TUNING_TRIALS = 12

PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 150, 200, 250, 300, 350, 400],  # searched; no early stopping
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_child_weight": [1, 5, 10],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "reg_lambda": [0.5, 1.0, 5.0],
}


def assign_cv_folds(
    df: pd.DataFrame,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    gene_col: str = GROUP_COLUMN,
    label_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Assign every gene to a fold ``0 .. n_folds-1`` (gene-grouped GroupKFold style)."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    out = df.copy()
    stats = gene_stats(out, gene_col, label_col, seed)

    n_total = len(out)
    n_path_total = int((out[label_col] == "pathogenic").sum())
    target = n_total / n_folds
    path_target = n_path_total / n_folds
    counts = np.zeros(n_folds, dtype=float)
    path_counts = np.zeros(n_folds, dtype=float)
    assignment: dict[str, int] = {}

    for row in stats.itertuples(index=False):
        # Greedy: put the next gene in the fold farthest below its size / path target.
        deficits = target - counts
        path_deficits = path_target - path_counts
        fold = int(np.lexsort((-path_deficits, -deficits))[0])
        assignment[row[0]] = fold
        counts[fold] += row.n
        path_counts[fold] += row.n_pathogenic

    out["fold"] = out[gene_col].map(assignment).astype("Int64")
    if out["fold"].isna().any():
        raise RuntimeError("Some rows did not receive a fold assignment.")
    return out


def iter_cv_folds(
    df: pd.DataFrame,
    *,
    n_folds: int | None = None,
    valid_fold_offset: int = 1,
) -> Iterator[dict]:
    """Yield train / valid / test frames for each gene-grouped CV fold.

    For fold ``k``, test is fold ``k`` and valid is the deterministic neighbour
    ``(k + valid_fold_offset) % n_folds``. Set ``valid_fold_offset=0`` to skip a
    dedicated valid fold.
    """
    if "fold" not in df.columns:
        raise ValueError("DataFrame is missing a 'fold' column; call assign_cv_folds first.")

    folds = sorted(int(f) for f in df["fold"].dropna().unique())
    if n_folds is None:
        n_folds = max(folds) + 1
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if valid_fold_offset < 0 or valid_fold_offset >= n_folds:
        raise ValueError(f"valid_fold_offset must be in [0, {n_folds}), got {valid_fold_offset}")

    for test_fold in range(n_folds):
        if valid_fold_offset == 0:
            valid_fold = None
            train_mask = df["fold"] != test_fold
            valid_df = df.iloc[0:0].copy()
        else:
            # Valid is a different gene-fold than test (optional dedicated valid split).
            valid_fold = (test_fold + valid_fold_offset) % n_folds
            train_mask = ~df["fold"].isin([test_fold, valid_fold])
            valid_df = df[df["fold"] == valid_fold].reset_index(drop=True)

        yield {
            "fold": test_fold,
            "valid_fold": valid_fold,
            "train": df[train_mask].reset_index(drop=True),
            "valid": valid_df,
            "test": df[df["fold"] == test_fold].reset_index(drop=True),
        }


def run_cv_folds(
    *,
    input_path: Path | None = None,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Prepare, assign gene-grouped CV folds, write parquet, and return the frame."""
    input_path = input_path or resolve_position_matched_path()
    raw = pd.read_parquet(input_path)
    modeling = prepare_modeling_frame(raw)
    folded = assign_cv_folds(modeling, n_folds=n_folds, seed=seed)
    folded = folded[_keep_columns("fold")].copy()

    data_processed.mkdir(parents=True, exist_ok=True)
    folded.to_parquet(CV_FOLDS_OUT, index=False)
    return folded


def nested_tune(
    pool: pd.DataFrame,
    *,
    n_trials: int = DEFAULT_N_TUNING_TRIALS,
    seed: int = DEFAULT_SEED,
    param_distributions: dict | None = None,
) -> tuple[dict, float, int, pd.DataFrame]:
    """XGBoost inner CV on ``pool`` (thin wrapper around ``cv_baselines.tune_inner``).

    Returns ``(best_params, best_inner_log_loss, n_estimators, trials)``; winner = lowest
    mean inner log-loss.
    """
    from cv_baselines import ESTIMATORS, tune_inner

    best_params, best_ll, n_estimators, trials = tune_inner(
        pool,
        ESTIMATORS["xgboost"]["fit"],
        param_distributions or PARAM_DISTRIBUTIONS,
        n_trials=n_trials,
        seed=seed,
    )
    return best_params, best_ll, int(n_estimators or 500), trials


def run_nested_cv(
    folded: pd.DataFrame | None = None,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    n_trials: int = DEFAULT_N_TUNING_TRIALS,
    seed: int = DEFAULT_SEED,
    param_distributions: dict | None = None,
    threshold: float = 0.5,
    verbose: bool = True,
) -> dict:
    """Nested gene-grouped CV for XGBoost (wrapper around ``cv_baselines``)."""
    from cv_baselines import run_nested_cv_baseline

    return run_nested_cv_baseline(
        "xgboost",
        folded,
        n_folds=n_folds,
        n_trials=n_trials,
        seed=seed,
        param_distributions=param_distributions,
        threshold=threshold,
        verbose=verbose,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    folded = run_cv_folds(n_folds=args.n_folds, seed=args.seed)
    print("Read:", resolve_position_matched_path())
    print("Wrote:", CV_FOLDS_OUT)
    print(split_summary(folded, partition_col="fold").to_string(index=False))
    gene_folds = folded.groupby(GROUP_COLUMN)["fold"].nunique()
    assert (gene_folds == 1).all()
    print(f"CV gene overlap across {args.n_folds} folds: none")


if __name__ == "__main__":
    main()
