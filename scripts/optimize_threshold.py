"""Stage 11 script: tune decision threshold strictly on Validation (never Test)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.cleaning import TARGET_COLUMN  # noqa: E402
from src.evaluation import extract_fraud_scores  # noqa: E402
from src.features import RAW_FEATURE_COLUMNS  # noqa: E402
from src.splitting import load_splits  # noqa: E402
from src.thresholding import select_optimal_thresholds  # noqa: E402


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"

    model_path = artifacts_dir / "best_model_pipeline.joblib"
    meta_path = artifacts_dir / "best_model_metadata.json"

    pipeline = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    # Load ONLY Validation split (Test stays locked!)
    _, val_df, _ = load_splits(processed_dir)
    X_val = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN].to_numpy()

    val_probs = extract_fraud_scores(pipeline, X_val)
    selection = select_optimal_thresholds(y_val, val_probs, fn_cost=100.0, fp_cost=5.0)
    sweep_df = selection["sweep_df"]

    chosen_threshold = selection["best_f1"]["threshold"]
    chosen_metrics = selection["best_f1"]["metrics"]

    # Plot Precision, Recall, F1 vs Threshold
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", color="#2b7bba", linewidth=2)
    ax.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", color="#d94e4e", linewidth=2)
    ax.plot(sweep_df["threshold"], sweep_df["f1"], label="F1-score", color="#2e8b57", linewidth=2.2)

    ax.axvline(0.50, color="gray", linestyle="--", linewidth=1.3, label="Default (0.50)")
    ax.axvline(
        chosen_threshold,
        color="black",
        linestyle="-.",
        linewidth=1.6,
        label=f"Selected F1-Optimal ({chosen_threshold:.4f})",
    )
    ax.set_xlim(0.05, 0.99)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_title("FraudGuard Stage 11: Validation Threshold Trade-off Curve", fontweight="bold")
    ax.legend(loc="lower left")
    fig.tight_layout()
    chart_path = artifacts_dir / "stage11_threshold_optimization.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    # Save sweep CSV & update metadata
    sweep_csv = artifacts_dir / "threshold_sweep_stage11.csv"
    sweep_df.to_csv(sweep_csv, index=False)

    metadata["selected_threshold"] = chosen_threshold
    metadata["threshold_selection_rule"] = "max_validation_f1"
    metadata["val_metrics_selected_threshold"] = chosen_metrics
    metadata["threshold_options"] = {
        "default_0_50": selection["default_0_50"],
        "best_f1": selection["best_f1"],
        "max_fpr_0_1pct": selection["max_fpr_0_1pct"],
        "cost_optimal": selection["cost_optimal"],
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== STAGE 11 THRESHOLD OPTIMIZATION (VALIDATION SET) ===")
    for label, entry in [
        ("Default (0.50)", {"threshold": 0.50, "metrics": selection["default_0_50"]}),
        ("Best F1 (Selected)", selection["best_f1"]),
        ("FPR <= 0.1%", selection["max_fpr_0_1pct"]),
        ("Cost-Optimal (FN=100, FP=5)", selection["cost_optimal"]),
    ]:
        m = entry["metrics"]
        cm = m["confusion_matrix"]
        print(
            f"{label:<28} | thr={entry['threshold']:.4f} | P={m['precision']:.4f} | "
            f"R={m['recall']:.4f} | F1={m['f1']:.4f} | FPR={m['fpr']:.6f} | "
            f"FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}"
        )

    print(f"\nUpdated metadata : {meta_path}")
    print(f"Saved sweep CSV  : {sweep_csv}")
    print(f"Saved chart      : {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
