"""Stage 13 Explainable AI (SHAP) utilities for global and local fraud explanations."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.features import OUTPUT_FEATURE_COLUMNS  # noqa: E402


def transform_for_explainer(pipeline: Pipeline, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the preprocessing steps of a fitted Pipeline, preserving feature names."""
    preprocessed = pipeline[:-1].transform(X_raw)
    return pd.DataFrame(preprocessed, columns=OUTPUT_FEATURE_COLUMNS, index=X_raw.index)


def compute_shap_explanation(
    pipeline: Pipeline,
    X_sample_raw: pd.DataFrame,
) -> tuple[shap.Explanation, pd.DataFrame]:
    """Compute SHAP values using TreeExplainer on the trained classifier."""
    X_proc = transform_for_explainer(pipeline, X_sample_raw)
    classifier = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(X_proc)
    return explanation, X_proc


def extract_top_local_drivers(
    explanation_row: shap.Explanation,
    feature_names: list[str],
    top_k: int = 8,
) -> list[dict[str, float | str]]:
    """Extract the top-k highest |SHAP| feature drivers for a single transaction."""
    values = np.asarray(explanation_row.values, dtype=float)
    data = np.asarray(explanation_row.data, dtype=float)
    order = np.argsort(np.abs(values))[::-1][:top_k]
    return [
        {
            "feature": feature_names[int(idx)],
            "scaled_value": round(float(data[int(idx)]), 4),
            "shap_value": round(float(values[int(idx)]), 4),
            "direction": "increases_fraud_risk" if values[int(idx)] > 0 else "decreases_fraud_risk",
        }
        for idx in order
    ]


def save_shap_plots(
    explanation: shap.Explanation,
    X_proc: pd.DataFrame,
    fraud_row_pos: int,
    legit_row_pos: int,
    output_dir: Path,
) -> dict[str, str]:
    """Save global beeswarm, global bar, and two local waterfall plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Global Beeswarm Summary Plot
    plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("FraudGuard SHAP Summary (Top 15 Features)", fontweight="bold")
    plt.tight_layout()
    beeswarm_path = output_dir / "01_shap_summary_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Global Mean |SHAP| Bar Plot
    plt.figure(figsize=(9, 6))
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("FraudGuard Global Feature Importance (Mean |SHAP|)", fontweight="bold")
    plt.tight_layout()
    bar_path = output_dir / "02_shap_global_importance_bar.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Local Fraud Waterfall Plot
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation[fraud_row_pos], max_display=12, show=False)
    plt.title("Local SHAP Explanation: High-Risk Fraudulent Transaction", fontweight="bold")
    plt.tight_layout()
    fraud_wf_path = output_dir / "03_shap_local_fraud_waterfall.png"
    plt.savefig(fraud_wf_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Local Legitimate Waterfall Plot
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation[legit_row_pos], max_display=12, show=False)
    plt.title("Local SHAP Explanation: Legitimate Transaction", fontweight="bold")
    plt.tight_layout()
    legit_wf_path = output_dir / "04_shap_local_legit_waterfall.png"
    plt.savefig(legit_wf_path, dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "beeswarm": str(beeswarm_path),
        "global_bar": str(bar_path),
        "local_fraud_waterfall": str(fraud_wf_path),
        "local_legit_waterfall": str(legit_wf_path),
    }
