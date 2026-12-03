"""Stage 16 Pytest suite: saved model artifact loading and prediction parity tests."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluation import extract_fraud_scores
from src.features import OUTPUT_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "best_model_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "best_model_metadata.json"


def _sample_transactions() -> pd.DataFrame:
    base_legit = {"Time": 150000.0, **{f"V{i}": 0.05 for i in range(1, 29)}, "Amount": 25.0}
    suspicious = {
        "Time": 150500.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "V4": 5.5,
        "V10": -6.0,
        "V12": -6.5,
        "V14": -8.0,
        "V17": -7.5,
        "Amount": 120.0,
    }
    return pd.DataFrame([base_legit, suspicious], columns=RAW_FEATURE_COLUMNS)


def test_saved_model_and_metadata_load_cleanly() -> None:
    assert MODEL_PATH.exists(), "Run Stage 10 tune_models.py first."
    assert METADATA_PATH.exists(), "Run Stage 11 optimize_threshold.py first."

    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    assert metadata["raw_feature_columns"] == RAW_FEATURE_COLUMNS
    assert metadata["engineered_feature_columns"] == OUTPUT_FEATURE_COLUMNS
    assert 0.0 < float(metadata["selected_threshold"]) < 1.0
    assert hasattr(pipeline, "predict_proba")


def test_model_prediction_output_bounds_and_feature_order_parity() -> None:
    pipeline = joblib.load(MODEL_PATH)
    df = _sample_transactions()
    # Permute column order in input DataFrame to verify pipeline enforces canonical order
    df_shuffled_cols = df[list(reversed(RAW_FEATURE_COLUMNS))]

    probs_canonical = extract_fraud_scores(pipeline, df)
    probs_shuffled = extract_fraud_scores(pipeline, df_shuffled_cols)
    probs_single = extract_fraud_scores(pipeline, df.iloc[[1]])

    assert probs_canonical.shape == (2,)
    assert np.all((probs_canonical >= 0.0) & (probs_canonical <= 1.0))
    np.testing.assert_allclose(probs_canonical, probs_shuffled, atol=1e-12)
    np.testing.assert_allclose(probs_single[0], probs_canonical[1], atol=1e-12)
    assert probs_canonical[1] > probs_canonical[0]
