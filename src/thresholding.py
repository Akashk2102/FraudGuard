"""Stage 11 Validation Threshold Optimization utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.metrics import compute_recall_at_fpr, evaluate_predictions


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate classification metrics across candidate thresholds on Validation."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.99, 189), 4)

    rows = []
    for thr in thresholds:
        m = evaluate_predictions(y_true, y_prob, threshold=float(thr))
        cm = m["confusion_matrix"]
        rows.append(
            {
                "threshold": float(thr),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fpr": m["fpr"],
                "fnr": m["fnr"],
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tn": cm["tn"],
            }
        )
    return pd.DataFrame(rows)


def select_optimal_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 100.0,
    fp_cost: float = 5.0,
) -> dict[str, Any]:
    """Select F1-optimal, fixed-FPR (0.1%), and cost-optimal thresholds on Validation."""
    sweep_df = sweep_thresholds(y_true, y_prob)
    sweep_df["business_cost"] = fn_cost * sweep_df["fn"] + fp_cost * sweep_df["fp"]

    # 1. F1-maximizing threshold (tie-break toward higher threshold / fewer FPs)
    max_f1 = sweep_df["f1"].max()
    f1_candidates = sweep_df.loc[sweep_df["f1"] == max_f1]
    best_f1_row = f1_candidates.sort_values("threshold", ascending=False).iloc[0]

    # 2. Recall-maximizing threshold under strict FPR <= 0.1%
    _, fpr_0_1_thr = compute_recall_at_fpr(y_true, y_prob, max_fpr=0.001)
    fpr_0_1_metrics = evaluate_predictions(y_true, y_prob, threshold=fpr_0_1_thr)

    # 3. Minimum expected business cost threshold (FN=100, FP=5)
    min_cost = sweep_df["business_cost"].min()
    cost_candidates = sweep_df.loc[sweep_df["business_cost"] == min_cost]
    best_cost_row = cost_candidates.sort_values("threshold", ascending=False).iloc[0]

    default_metrics = evaluate_predictions(y_true, y_prob, threshold=0.50)

    return {
        "sweep_df": sweep_df,
        "default_0_50": default_metrics,
        "best_f1": {
            "threshold": float(best_f1_row["threshold"]),
            "metrics": evaluate_predictions(y_true, y_prob, threshold=float(best_f1_row["threshold"])),
        },
        "max_fpr_0_1pct": {
            "threshold": round(float(fpr_0_1_thr), 6),
            "metrics": fpr_0_1_metrics,
        },
        "cost_optimal": {
            "fn_cost": fn_cost,
            "fp_cost": fp_cost,
            "threshold": float(best_cost_row["threshold"]),
            "expected_cost": float(best_cost_row["business_cost"]),
            "metrics": evaluate_predictions(y_true, y_prob, threshold=float(best_cost_row["threshold"])),
        },
    }
