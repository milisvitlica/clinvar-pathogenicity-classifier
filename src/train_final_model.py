"""Stage 3: train the ONE final winner on all labelled data, save it, and score new variants.

Reads the selection written by ``src/run_final_tuning.py``
(``logs/final/algorithm_selection/config.json``: algorithm, hyperparameters, threshold), fits
exactly that on EVERY labelled variant, and saves it. Nothing is searched or tuned here: the
threshold was tuned in stage 2 (it needs out-of-fold predictions) and is only stored with the model.

    python src/run_nested_cv.py        # stage 1: how good is the procedure? (report these scores)
    python src/run_final_tuning.py     # stage 2: pick the algorithm, hyperparameters and threshold
    python src/train_final_model.py    # stage 3: train that winner on all data  (this script)

Works for all four algorithms (xgboost, logistic, random_forest, catboost).
Artifacts (``models/``): ``final_model.joblib`` (model + preprocessing state) and
``final_model_meta.json`` (algorithm, hyperparameters, threshold, where they came from).
``predict_pathogenicity`` / ``load_final_model`` score new variants (``infer_final_model.py``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cv_baselines import (
    make_catboost_model,
    make_logistic_model,
    make_random_forest_model,
    prepare_catboost_matrix,
)
from cv_compare import prepare_folds
from cv_train_eval import DEFAULT_N_FOLDS
from features import (
    CATEGORICAL_FEATURES,
    DEFAULT_SEED,
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    ID_COLUMN,
    TARGET_COLUMN,
    align_categories_to_train,
    build_feature_matrix,
    make_sklearn_preprocessor,
    make_xgb_model,
    project_root,
    sklearn_input_frame,
)
from run_log import LOG_ROOT

MODELS_DIR = project_root / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "final_model.joblib"
DEFAULT_META_PATH = MODELS_DIR / "final_model_meta.json"
DEFAULT_SELECTION_LOG = LOG_ROOT / "final" / "algorithm_selection"


def _ensure_relative_position(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ``relative_protein_position`` when Length + protein_position are present."""
    out = df.copy()
    if "relative_protein_position" not in out.columns or out["relative_protein_position"].isna().all():
        if "Length" in out.columns and "protein_position" in out.columns:
            length = pd.to_numeric(out["Length"], errors="coerce")
            pos = pd.to_numeric(out["protein_position"], errors="coerce")
            out["relative_protein_position"] = (pos / length).where(length > 0)
    return out


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


def _levels_with_missing(levels) -> list[str]:
    out = sorted({str(v) for v in levels})
    if "__MISSING__" not in out:
        out.append("__MISSING__")
    return out


def fit_final_bundle(estimator: str, params: dict, train_df: pd.DataFrame, *, seed: int) -> dict:
    """Fit ``estimator`` with ``params`` on ``train_df`` and keep the preprocessing state.

    The bundle holds everything inference needs: the fitted model plus the category levels
    (xgboost, catboost) or the fitted imputer / scaler / one-hot encoder (logistic, random forest).
    """
    params = dict(params)
    if estimator == "xgboost":
        X, y = build_feature_matrix(train_df)
        (X,) = align_categories_to_train(X)
        model = make_xgb_model(seed=seed, **params)
        model.fit(X, y, verbose=False)
        levels = {c: [str(v) for v in X[c].cat.categories] for c in CATEGORICAL_FEATURES}
        return {"model": model, "categorical_levels": levels}

    if estimator == "catboost":
        X, y, cat_idx = prepare_catboost_matrix(train_df)
        model = make_catboost_model(params, seed=seed)
        model.fit(X, y, cat_features=cat_idx)
        levels = {c: _levels_with_missing(X[c].dropna().unique()) for c in CATEGORICAL_FEATURES}
        return {"model": model, "categorical_levels": levels}

    if estimator in ("logistic", "random_forest"):
        preprocessor = make_sklearn_preprocessor()
        X = preprocessor.fit_transform(sklearn_input_frame(train_df))
        y = (train_df[TARGET_COLUMN] == "pathogenic").astype(int).to_numpy()
        build = make_logistic_model if estimator == "logistic" else make_random_forest_model
        model = build(params, seed=seed)
        model.fit(X, y)
        return {"model": model, "preprocessor": preprocessor}

    raise ValueError(f"Unknown estimator {estimator!r}")


def _design_matrix(bundle: dict, meta: dict, df: pd.DataFrame):
    """Rebuild the model input for ``df`` exactly as in training (saved category levels)."""
    df = _ensure_relative_position(df)
    if TARGET_COLUMN not in df.columns:  # unlabeled rows; the target is never used for scoring
        df = df.assign(**{TARGET_COLUMN: "unknown"})
    estimator = meta["estimator"]

    if estimator in ("logistic", "random_forest"):
        return bundle["preprocessor"].transform(sklearn_input_frame(df))

    if estimator == "xgboost":
        X, _ = build_feature_matrix(df)
        for col, levels in bundle["categorical_levels"].items():
            values = X[col].astype("string")
            values = values.where(values.isin(levels), "__MISSING__")
            X[col] = pd.Categorical(values, categories=levels)
        return X

    if estimator == "catboost":
        X, _, _ = prepare_catboost_matrix(df)
        for col, levels in bundle["categorical_levels"].items():
            values = X[col].astype("string").fillna("__MISSING__")
            X[col] = values.where(values.isin(levels), "__MISSING__")
        return X[list(meta["feature_columns"])]

    raise ValueError(f"Unknown estimator {estimator!r}")


def train_final_model(
    selection: dict,
    folded: pd.DataFrame | None = None,
    *,
    seed: int | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    verbose: bool = True,
) -> dict:
    """Fit the exact winner of ``select_final_algorithm`` on ALL labelled variants and save it.

    ``selection`` needs ``estimator``, ``params`` and ``threshold`` (what
    ``select_final_algorithm`` returns, or what ``selection_from_log`` rebuilds from the log).
    """
    config = selection.get("config", {})
    seed = int(seed if seed is not None else config.get("seed", DEFAULT_SEED))
    if folded is None:
        folded = prepare_folds(n_folds=int(config.get("n_folds_tune", DEFAULT_N_FOLDS)), seed=seed)

    estimator = selection["estimator"]
    params = dict(selection["params"])
    bundle = fit_final_bundle(estimator, params, folded, seed=seed)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    meta = {
        "estimator": estimator,
        "params": _jsonable(params),
        "n_estimators": _jsonable(params.get("n_estimators")),
        "threshold": float(selection["threshold"]),
        "threshold_method": selection.get("threshold_method", "fixed"),
        "feature_columns": list(FEATURE_COLUMNS),
        "seed": seed,
        "n_train": int(len(folded)),
        "n_genes": int(folded[GROUP_COLUMN].nunique()),
        "tune_mean_log_loss_optimistic": _jsonable(selection.get("best_inner_log_loss")),
        "selection_log": str(selection.get("log_dir", DEFAULT_SELECTION_LOG)),
        "model_path": str(model_path),
        "label_positive": "pathogenic",
        "label_negative": "benign",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    if verbose:
        print(f"Trained {estimator} on {meta['n_train']} variants / {meta['n_genes']} genes")
        print(f"params={params}")
        print(f"threshold={meta['threshold']:.3f} ({meta['threshold_method']})")
        print(f"Saved model: {model_path}")
        print(f"Saved meta:  {meta_path}")
    return {"bundle": bundle, "meta": meta, "model_path": model_path, "meta_path": meta_path}


def selection_from_log(log_dir: Path = DEFAULT_SELECTION_LOG) -> dict:
    """Read the winner written by ``run_final_tuning.py`` (``config.json`` in the selection log)."""
    path = Path(log_dir) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python src/run_final_tuning.py` first.")
    cfg = json.loads(path.read_text())
    return {
        "estimator": cfg["selected_estimator"],
        "params": cfg["selected_params"],
        "threshold": cfg["selected_threshold"],
        "threshold_method": cfg.get("threshold_method", "fixed"),
        "best_inner_log_loss": cfg.get("tune_inner_mean_log_loss"),
        "config": cfg,
        "log_dir": str(log_dir),
    }


def load_final_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> tuple[dict, dict]:
    """Load the saved bundle and its metadata."""
    meta = json.loads(Path(meta_path).read_text())
    return joblib.load(model_path), meta


def predict_pathogenicity(
    df: pd.DataFrame,
    *,
    bundle: dict | None = None,
    meta: dict | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> pd.DataFrame:
    """Score rows with the saved final model; probabilities and hard labels at its threshold."""
    if bundle is None or meta is None:
        bundle, meta = load_final_model(model_path, meta_path)

    X = _design_matrix(bundle, meta, df)
    proba = bundle["model"].predict_proba(X)[:, 1]
    threshold = float(meta["threshold"])
    pred = (proba >= threshold).astype(int)

    out = pd.DataFrame(index=df.index)
    for col in (ID_COLUMN, GROUP_COLUMN, "Name", "ClinicalSignificance", TARGET_COLUMN):
        if col in df.columns:
            out[col] = df[col].values
    out["y_proba"] = proba
    out["threshold"] = threshold
    out["y_pred"] = pred
    out["pred_label"] = np.where(pred == 1, "pathogenic", "benign")
    return out.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection-log", type=Path, default=DEFAULT_SELECTION_LOG,
                        help="folder written by run_final_tuning.py (default: logs/final/algorithm_selection)")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH)
    args = parser.parse_args(argv)

    selection = selection_from_log(args.selection_log)  # seed and folds come from the log
    train_final_model(selection, model_path=args.model_path, meta_path=args.meta_path)


if __name__ == "__main__":
    main()
