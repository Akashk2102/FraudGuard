"""Stage 8 script: compare 5 model families on Validation split (Test stays locked)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.cleaning import TARGET_COLUMN  # noqa: E402
from src.evaluation import benchmark_pipeline  # noqa: E402
from src.features import RAW_FEATURE_COLUMNS  # noqa: E402
from src.models import MODEL_INTERPRETABILITY, build_candidate_models  # noqa: E402
from src.splitting import load_splits  # noqa: E402


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, _ = load_splits(processed_dir)

    X_train = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_val = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    n_fraud = int((y_train == 1).sum())
    n_legit = int((y_train == 0).sum())
    train_pos_weight = n_legit / n_fraud
    train_fraud_rate = n_fraud / len(y_train)

    models = build_candidate_models(
        train_pos_weight=train_pos_weight,
        train_fraud_rate=train_fraud_rate,
    )

    results = []
    rows = []
    for name, pipe in models.items():
        print(f"Training & evaluating {name}...")
        res = benchmark_pipeline(name, pipe, X_train, y_train, X_val, y_val, threshold=0.5)
        res["interpretability"] = MODEL_INTERPRETABILITY[name]
        results.append(res)

        tm = res["train_metrics"]
        vm = res["val_metrics"]
        rows.append(
            {
                "model": name,
                "train_pr_auc": tm["pr_auc"],
                "val_pr_auc": vm["pr_auc"],
                "gen_gap_pr_auc": round(tm["pr_auc"] - vm["pr_auc"], 4),
                "val_roc_auc": vm["roc_auc"],
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "val_f1": vm["f1"],
                "val_recall_0_1pct_fpr": vm["recall_at_0_1pct_fpr"],
                "val_recall_1pct_fpr": vm["recall_at_1pct_fpr"],
                "train_time_s": res["train_time_seconds"],
                "pred_ms_1k": res["val_predict_ms_per_1k"],
                "interpretability": res["interpretability"],
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    summary_csv = artifacts_dir / "model_comparison_stage8.csv"
    summary_json = artifacts_dir / "model_comparison_stage8.json"
    summary_df.to_csv(summary_csv, index=False)
    summary_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot Stage 8 comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ordered = summary_df.sort_values("val_pr_auc", ascending=True)
    y_pos = range(len(ordered))

    axes[0].barh(
        [p - 0.18 for p in y_pos],
        ordered["train_pr_auc"],
        height=0.35,
        color="#8ab4d8",
        label="Train PR-AUC",
    )
    axes[0].barh(
        [p + 0.18 for p in y_pos],
        ordered["val_pr_auc"],
        height=0.35,
        color="#2b7bba",
        label="Validation PR-AUC",
    )
    axes[0].set_yticks(list(y_pos))
    axes[0].set_yticklabels(ordered["model"])
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("PR-AUC")
    axes[0].set_title("Generalization: Train vs. Validation PR-AUC", fontweight="bold")
    axes[0].legend()

    axes[1].barh(ordered["model"], ordered["val_recall_0_1pct_fpr"], color="#d94e4e")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Recall at <= 0.1% False Positive Rate")
    axes[1].set_title("Validation Recall @ 0.1% FPR", fontweight="bold")
    for idx, val in enumerate(ordered["val_recall_0_1pct_fpr"]):
        axes[1].text(val + 0.015, idx, f"{val:.3f}", va="center", fontsize=9)

    fig.suptitle("FraudGuard Stage 8: Model Comparison (Validation Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    chart_path = artifacts_dir / "stage8_model_comparison.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print("\n=== STAGE 8 MODEL COMPARISON (VALIDATION SET, sorted by Val PR-AUC) ===")
    display_cols = [
        "model",
        "train_pr_auc",
        "val_pr_auc",
        "gen_gap_pr_auc",
        "val_roc_auc",
        "val_recall_0_1pct_fpr",
        "val_precision",
        "val_recall",
        "train_time_s",
        "pred_ms_1k",
    ]
    print(summary_df[display_cols].to_string(index=False))
    print(f"\nSaved CSV   : {summary_csv}")
    print(f"Saved JSON  : {summary_json}")
    print(f"Saved Chart : {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
