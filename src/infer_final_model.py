"""Stage 4: score the ClinVar VUS with the final model.

    python src/infer_final_model.py [--input PATH] [--output PATH]

Loads ``models/final_model.joblib`` + ``final_model_meta.json`` (written by ``train_final_model.py``),
scores every matched VUS and writes one row per variant to
``data/processed/vus_inference_predictions.parquet``: ids, gene, the model's input features,
``y_proba`` and the hard call at the saved (tuned) threshold. Explore it in
``notebooks/modeling/final/explore_vus_predictions.ipynb``.

These variants were never training labels, so there is nothing to score against: the predictions
are the model's call, not a ClinVar reclassification. Honest performance is in the nested CV log
(``logs/nested_cv/compare/SUMMARY.md``).

Build the VUS table first (once):

    python src/clean_clinvar.py
    python src/join_clinvar_uniprot.py --vus
    python src/position_matching_clinvar_uniprot.py --vus
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from features import POSITION_MATCHED_VUS_IN, data_processed, prepare_inference_frame
from train_final_model import DEFAULT_META_PATH, DEFAULT_MODEL_PATH, load_final_model, predict_pathogenicity

DEFAULT_OUTPUT = data_processed / "vus_inference_predictions.parquet"


def score_vus(
    input_path: Path = POSITION_MATCHED_VUS_IN,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Predictions for every matched VUS, with the model's input features alongside."""
    bundle, meta = load_final_model(model_path, meta_path)
    frame = prepare_inference_frame(pd.read_parquet(input_path), labels={"vus"}).reset_index(drop=True)
    preds = predict_pathogenicity(frame, bundle=bundle, meta=meta)
    features = frame[[c for c in meta["feature_columns"] if c not in preds.columns]]
    return pd.concat([preds, features], axis=1), meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=POSITION_MATCHED_VUS_IN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH)
    args = parser.parse_args(argv)

    preds, meta = score_vus(args.input, model_path=args.model_path, meta_path=args.meta_path)

    print(f"model: {meta['estimator']}, threshold {meta['threshold']:.3f} ({meta['threshold_method']}), "
          f"trained on {meta['n_train']} variants / {meta['n_genes']} genes")
    print(f"scored {len(preds):,} VUS in {preds['gene'].nunique()} genes")
    print(preds["pred_label"].value_counts().to_string())
    print(f"y_proba: median {preds['y_proba'].median():.3f}, mean {preds['y_proba'].mean():.3f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(args.output, index=False)
    print(f"Wrote {args.output} {preds.shape}")
    print("Explore: notebooks/modeling/final/explore_vus_predictions.ipynb")


if __name__ == "__main__":
    main()
