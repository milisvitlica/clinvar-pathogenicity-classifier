"""Stage 1: ONE nested gene-grouped CV that compares all algorithms (the scores to report).

    python src/run_nested_cv.py [--n-trials 12] [--estimators xgboost catboost ...]

For every outer fold each algorithm tunes itself on the other folds' genes; the algorithm with the
lowest inner log-loss is selected; every algorithm is scored on the held-out genes. The
"SELECTED pipeline" row is the honest estimate of "choose algorithm, tune, fit". A phyloP-only
logistic regression is scored on the same folds as a baseline (never selected), to show what the
model adds beyond conservation alone.

Writes ``logs/nested_cv/compare/`` (``SUMMARY.md`` with the winners, whether they agree across
folds, ECE, all genes vs excl. BRCA1/2, Platt check, overfit and range checks; per-gene metrics in
``per_gene.csv``; every trial in ``tuning_trials.csv``) and the full result to
``models/nested_cv_compare_result.pkl`` (for further digging without rerunning).
It does NOT choose the final model: that is ``run_final_tuning.py``. Protocol: ``docs/NESTED_CV.md``.
"""

from __future__ import annotations

import argparse
import pickle
import warnings
from pathlib import Path

from cv_baselines import DEFAULT_THRESHOLD
from cv_compare import DEFAULT_BASELINES, DEFAULT_ESTIMATORS, prepare_folds, run_nested_cv_compare
from cv_report import report_nested_cv, winner_consistency
from cv_train_eval import DEFAULT_N_FOLDS, DEFAULT_N_TUNING_TRIALS
from features import DEFAULT_SEED, THRESHOLD_NOTE, project_root
from run_log import save_compare_run

RESULT_PATH = project_root / "models" / "nested_cv_compare_result.pkl"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimators", nargs="+", default=list(DEFAULT_ESTIMATORS))
    parser.add_argument("--baselines", nargs="*", default=list(DEFAULT_BASELINES),
                        help="reference models scored on the same folds but never selected (default: phylop_only; give none for no baseline)")
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--n-trials", type=int, default=DEFAULT_N_TUNING_TRIALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="fixed cutoff for the hard-label metrics (default 0.5; not tuned here)")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--result-path", type=Path, default=RESULT_PATH)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    folded = prepare_folds(n_folds=args.n_folds, seed=args.seed)
    result = run_nested_cv_compare(
        folded,
        estimators=args.estimators,
        baselines=args.baselines,
        n_folds=args.n_folds,
        n_trials=args.n_trials,
        seed=args.seed,
        threshold=args.threshold,
    )

    log_path = save_compare_run(result, log_dir=args.log_dir)
    args.result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.result_path, "wb") as fh:
        pickle.dump(result, fh)

    print("\nOuter-fold results (mean +- std over folds). Report the SELECTED pipeline row:")
    print(result["comparison"][["times_selected", "log_loss_mean", "log_loss_std", "roc_auc_mean", "roc_auc_std"]].round(3))
    print()
    winner_consistency(result)
    print()
    report_nested_cv(result, plot=False)
    print(f"\nNOTE: {THRESHOLD_NOTE}")
    print(f"\nLog:    {log_path / 'SUMMARY.md'}")
    print(f"Result: {args.result_path}")


if __name__ == "__main__":
    main()
