"""Stage 2: final tuning CV on ALL labelled data: pick the algorithm, hyperparameters and threshold.

    python src/run_final_tuning.py [--n-trials 12] [--threshold-method youden]

The same search the nested CV scored, run once with no test fold:

1. every algorithm: the same random candidates, each scored by gene-grouped CV log-loss;
2. the lowest log-loss wins (algorithm AND hyperparameters);
3. the winner is rerun leaving each gene fold out, and the decision threshold is tuned on those
   out-of-fold predictions (``youden``, ``f1`` or ``fixed`` = 0.5).

Writes ``logs/final/algorithm_selection/`` (``SUMMARY.md``, ``config.json`` = the winner, every
trial). Nothing is trained here: ``python src/train_final_model.py`` fits the winner on all data.
The winner's tune score is optimistic (it was picked for scoring best): do not report it.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

from cv_compare import DEFAULT_ESTIMATORS, prepare_folds, select_final_algorithm
from cv_train_eval import DEFAULT_N_FOLDS, DEFAULT_N_TUNING_TRIALS
from features import DEFAULT_SEED
from run_log import save_final_selection


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimators", nargs="+", default=list(DEFAULT_ESTIMATORS))
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--n-trials", type=int, default=DEFAULT_N_TUNING_TRIALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threshold-method", choices=["youden", "f1", "fixed"], default="youden",
                        help="how the decision threshold is tuned on out-of-fold predictions")
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    folded = prepare_folds(n_folds=args.n_folds, seed=args.seed)
    selection = select_final_algorithm(
        folded,
        estimators=args.estimators,
        n_folds=args.n_folds,
        n_trials=args.n_trials,
        seed=args.seed,
        threshold_method=args.threshold_method,
    )
    log_path = save_final_selection(selection, log_dir=args.log_dir)
    print(f"\nSelected: {selection['estimator']}  threshold={selection['threshold']:.3f} ({args.threshold_method})")
    print(f"Log: {log_path / 'SUMMARY.md'}")
    print("Next: python src/train_final_model.py")


if __name__ == "__main__":
    main()
