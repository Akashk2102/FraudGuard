"""Shared model training, timing, and train/validation evaluation helpers."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.metrics import evaluate_predictions


def extract_fraud_scores(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Return continuous fraud risk scores in [0, 1] (or anomaly scores for IF)."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        # Higher decision_function in sklearn classifiers = more positive class
        raw = np.asarray(estimator.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
    raise TypeError(f"Estimator {type(estimator).__name__} lacks predict_proba/decision_function.")


def benchmark_pipeline(
    model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Fit pipeline strictly on Train, then time and evaluate on Train and Val."""
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_probs = extract_fraud_scores(pipeline, X_val)
    predict_time_sec = time.perf_counter() - t1

    train_probs = extract_fraud_scores(pipeline, X_train)

    train_metrics = evaluate_predictions(y_train.to_numpy(), train_probs, threshold=threshold)
    val_metrics = evaluate_predictions(y_val.to_numpy(), val_probs, threshold=threshold)

    return {
        "model_name": model_name,
        "train_time_seconds": round(train_time_sec, 4),
        "val_predict_time_seconds": round(predict_time_sec, 4),
        "val_predict_ms_per_1k": round((predict_time_sec / len(X_val)) * 1000.0 * 1000.0, 4),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
    }
