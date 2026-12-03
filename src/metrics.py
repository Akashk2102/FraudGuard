"""Stage 7+ Evaluation Metrics for imbalanced fraud detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float,
) -> tuple[float, float]:
    """Return (max_recall, threshold) achievable while keeping FPR <= max_fpr."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid_mask = fpr <= max_fpr
    if not np.any(valid_mask):
        return 0.0, 1.0
    best_idx = int(np.argmax(tpr[valid_mask]))
    valid_tpr = tpr[valid_mask]
    valid_thresholds = thresholds[valid_mask]
    return float(valid_tpr[best_idx]), float(valid_thresholds[best_idx])


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalanced classification metrics at a given probability threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    recall_1pct, _ = compute_recall_at_fpr(y_true_arr, y_prob_arr, max_fpr=0.01)
    recall_0_1pct, _ = compute_recall_at_fpr(y_true_arr, y_prob_arr, max_fpr=0.001)

    return {
        "threshold": round(float(threshold), 6),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 4),
        "recall_at_1pct_fpr": round(recall_1pct, 4),
        "recall_at_0_1pct_fpr": round(recall_0_1pct, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
