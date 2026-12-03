"""Stage 13 script: generate global and local SHAP explanations for the final model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import TARGET_COLUMN  # noqa: E402
from src.evaluation import extract_fraud_scores  # noqa: E402
from src.explainability import (  # noqa: E402
    compute_shap_explanation,
    extract_top_local_drivers,
    save_shap_plots,
)
from src.features import OUTPUT_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS  # noqa: E402
from src.splitting import load_splits  # noqa: E402

RANDOM_SEED = 42


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    shap_dir = artifacts_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    pipeline = joblib.load(artifacts_dir / "best_model_pipeline.joblib")
    metadata = json.loads((artifacts_dir / "best_model_metadata.json").read_text(encoding="utf-8"))
    selected_threshold = float(metadata["selected_threshold"])

    _, _, test_df = load_splits(processed_dir)

    # Sample 2,000 representative Test transactions for fast global SHAP, plus ensure
    # the top fraud & a typical legit transaction are included cleanly.
    sample_df = test_df.sample(n=min(2000, len(test_df)), random_state=RANDOM_SEED).copy()
    test_probs_all = extract_fraud_scores(pipeline, test_df[RAW_FEATURE_COLUMNS])

    tp_mask = (test_df[TARGET_COLUMN].to_numpy() == 1) & (test_probs_all >= selected_threshold)
    tn_mask = (test_df[TARGET_COLUMN].to_numpy() == 0) & (test_probs_all < selected_threshold)

    top_fraud_idx = int(np.argmax(np.where(tp_mask, test_probs_all, -1.0)))
    typical_legit_idx = int(np.argmin(np.where(tn_mask, test_probs_all, 2.0)))

    for special_idx in (top_fraud_idx, typical_legit_idx):
        if special_idx not in sample_df.index:
            sample_df = pd.concat([sample_df, test_df.loc[[special_idx]]])

    sample_df = sample_df.copy()
    X_sample = sample_df[RAW_FEATURE_COLUMNS]
    sample_probs = extract_fraud_scores(pipeline, X_sample)

    fraud_row_pos = int(sample_df.index.get_loc(top_fraud_idx))
    legit_row_pos = int(sample_df.index.get_loc(typical_legit_idx))

    print(f"Computing SHAP values on {len(X_sample)} test transactions...")
    explanation, X_proc = compute_shap_explanation(pipeline, X_sample)

    mean_abs_shap = np.abs(np.asarray(explanation.values, dtype=float)).mean(axis=0)
    global_importance = sorted(
        [
            {"feature": feat, "mean_abs_shap": round(float(val), 5)}
            for feat, val in zip(OUTPUT_FEATURE_COLUMNS, mean_abs_shap)
        ],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    plot_paths = save_shap_plots(
        explanation=explanation,
        X_proc=X_proc,
        fraud_row_pos=fraud_row_pos,
        legit_row_pos=legit_row_pos,
        output_dir=shap_dir,
    )

    summary = {
        "model_name": metadata["model_name"],
        "sample_size": int(len(X_sample)),
        "causation_note": (
            "IMPORTANT: SHAP feature importance measures how strongly each feature "
            "contributed to the model's prediction via learned correlations. It is NOT "
            "proof of real-world causation."
        ),
        "global_top_15_features": global_importance[:15],
        "local_fraud_example": {
            "test_row_index": top_fraud_idx,
            "actual_class": int(test_df.loc[top_fraud_idx, TARGET_COLUMN]),
            "predicted_probability": round(float(sample_probs[fraud_row_pos]), 6),
            "base_value_log_odds": round(float(explanation[fraud_row_pos].base_values), 4),
            "top_drivers": extract_top_local_drivers(
                explanation[fraud_row_pos], OUTPUT_FEATURE_COLUMNS, top_k=8
            ),
        },
        "local_legit_example": {
            "test_row_index": typical_legit_idx,
            "actual_class": int(test_df.loc[typical_legit_idx, TARGET_COLUMN]),
            "predicted_probability": round(float(sample_probs[legit_row_pos]), 6),
            "base_value_log_odds": round(float(explanation[legit_row_pos].base_values), 4),
            "top_drivers": extract_top_local_drivers(
                explanation[legit_row_pos], OUTPUT_FEATURE_COLUMNS, top_k=8
            ),
        },
        "plots": plot_paths,
    }

    summary_path = shap_dir / "shap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STAGE 13 SHAP EXPLAINABILITY SUMMARY ===")
    print("Top 10 Global Features by Mean |SHAP|:")
    for item in global_importance[:10]:
        print(f"  {item['feature']:<16} mean|SHAP| = {item['mean_abs_shap']:.5f}")

    print(
        f"\nLocal Fraud Example (row {top_fraud_idx}, prob={summary['local_fraud_example']['predicted_probability']}):"
    )
    for d in summary["local_fraud_example"]["top_drivers"][:5]:
        print(f"  {d['feature']:<16} shap={d['shap_value']:+.4f} ({d['direction']})")

    print(
        f"\nLocal Legit Example (row {typical_legit_idx}, prob={summary['local_legit_example']['predicted_probability']}):"
    )
    for d in summary["local_legit_example"]["top_drivers"][:5]:
        print(f"  {d['feature']:<16} shap={d['shap_value']:+.4f} ({d['direction']})")

    print(f"\nNote: {summary['causation_note']}")
    print(f"Saved SHAP summary & plots to: {shap_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
