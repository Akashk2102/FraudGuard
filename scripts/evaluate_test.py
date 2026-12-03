"""Stage 12 script: final unbiased evaluation on locked Test split + evaluation plots."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.cleaning import TARGET_COLUMN  # noqa: E402
from src.evaluation import extract_fraud_scores  # noqa: E402
from src.features import RAW_FEATURE_COLUMNS  # noqa: E402
from src.metrics import evaluate_predictions  # noqa: E402
from src.splitting import load_splits  # noqa: E402


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    eval_dir = artifacts_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    pipeline = joblib.load(artifacts_dir / "best_model_pipeline.joblib")
    metadata = json.loads((artifacts_dir / "best_model_metadata.json").read_text(encoding="utf-8"))
    selected_threshold = float(metadata["selected_threshold"])

    # Unlock Test split ONCE for final unbiased evaluation
    _, _, test_df = load_splits(processed_dir)
    X_test = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    t0 = time.perf_counter()
    test_probs = extract_fraud_scores(pipeline, X_test)
    test_pred_time = time.perf_counter() - t0

    default_metrics = evaluate_predictions(y_test, test_probs, threshold=0.50)
    selected_metrics = evaluate_predictions(y_test, test_probs, threshold=selected_threshold)

    # 1. ROC and Precision-Recall curves
    fpr_curve, tpr_curve, _ = roc_curve(y_test, test_probs)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_probs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(
        fpr_curve,
        tpr_curve,
        color="#2b7bba",
        linewidth=2,
        label=f"ROC-AUC = {selected_metrics['roc_auc']:.4f}",
    )
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    axes[0].scatter(
        [selected_metrics["fpr"]],
        [selected_metrics["recall"]],
        color="#d94e4e",
        zorder=5,
        label=f"Operating Point (thr={selected_threshold:.3f})",
    )
    axes[0].set_title("Test Set ROC Curve", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    baseline_rate = float(y_test.mean())
    axes[1].plot(
        rec_curve,
        prec_curve,
        color="#2e8b57",
        linewidth=2,
        label=f"PR-AUC = {selected_metrics['pr_auc']:.4f}",
    )
    axes[1].axhline(baseline_rate, color="gray", linestyle="--", linewidth=1, label=f"No-Skill ({baseline_rate:.4f})")
    axes[1].scatter(
        [selected_metrics["recall"]],
        [selected_metrics["precision"]],
        color="#d94e4e",
        zorder=5,
        label=f"Operating Point (P={selected_metrics['precision']:.3f}, R={selected_metrics['recall']:.3f})",
    )
    axes[1].set_title("Test Set Precision-Recall Curve", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")

    fig.suptitle(f"FraudGuard Stage 12 Final Test Curves ({metadata['model_name']})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    curves_path = eval_dir / "test_roc_pr_curves.png"
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix Heatmap
    cm = selected_metrics["confusion_matrix"]
    matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred Legit (0)", "Pred Fraud (1)"],
        yticklabels=["Actual Legit (0)", "Actual Fraud (1)"],
        ax=ax,
    )
    ax.set_title(
        f"Test Confusion Matrix (thr={selected_threshold:.4f})\n"
        f"Precision={selected_metrics['precision']:.3f} | Recall={selected_metrics['recall']:.3f} | F1={selected_metrics['f1']:.3f}",
        fontweight="bold",
    )
    fig.tight_layout()
    cm_path = eval_dir / "test_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    report = {
        "model_name": metadata["model_name"],
        "selected_threshold": selected_threshold,
        "test_rows": int(len(X_test)),
        "test_fraud_count": int(y_test.sum()),
        "test_predict_time_seconds": round(test_pred_time, 4),
        "test_predict_ms_per_1k": round((test_pred_time / len(X_test)) * 1000.0 * 1000.0, 4),
        "test_metrics_default_0_50": default_metrics,
        "test_metrics_selected_threshold": selected_metrics,
        "plots": {
            "roc_pr_curves": str(curves_path),
            "confusion_matrix": str(cm_path),
        },
    }
    report_path = artifacts_dir / "test_evaluation_stage12.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    metadata["test_metrics_selected_threshold"] = selected_metrics
    (artifacts_dir / "best_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n=== STAGE 12 FINAL TEST SET EVALUATION ===")
    print(f"Model             : {metadata['model_name']}")
    print(f"Test Size         : {len(X_test):,} transactions ({int(y_test.sum())} frauds)")
    print(f"Predict Speed     : {test_pred_time:.4f}s ({report['test_predict_ms_per_1k']:.2f} ms / 1k rows)")
    print(f"\n[Default Threshold = 0.50]")
    print(f"  Precision={default_metrics['precision']:.4f} | Recall={default_metrics['recall']:.4f} | F1={default_metrics['f1']:.4f} | CM={default_metrics['confusion_matrix']}")
    print(f"\n[Selected Threshold = {selected_threshold:.4f} (from Validation)]")
    print(f"  Precision         : {selected_metrics['precision']:.4f}")
    print(f"  Recall            : {selected_metrics['recall']:.4f}")
    print(f"  F1-score          : {selected_metrics['f1']:.4f}")
    print(f"  PR-AUC            : {selected_metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC           : {selected_metrics['roc_auc']:.4f}")
    print(f"  FPR               : {selected_metrics['fpr']:.6f}")
    print(f"  FNR               : {selected_metrics['fnr']:.4f}")
    print(f"  Recall @ 1% FPR   : {selected_metrics['recall_at_1pct_fpr']:.4f}")
    print(f"  Recall @ 0.1% FPR : {selected_metrics['recall_at_0_1pct_fpr']:.4f}")
    print(f"  Confusion Matrix  : TN={cm['tn']:,} | FP={cm['fp']:,} | FN={cm['fn']:,} | TP={cm['tp']:,}")
    print(f"\nSaved Report : {report_path}")
    print(f"Saved Plots  : {curves_path}, {cm_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
