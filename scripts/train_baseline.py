"""Stage 7 script: train Logistic Regression baseline(s) and evaluate on Validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import TARGET_COLUMN
from src.evaluation import benchmark_pipeline
from src.features import RAW_FEATURE_COLUMNS, build_preprocessing_pipeline
from src.splitting import load_splits

RANDOM_SEED = 42


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Load ONLY Train and Validation (Test stays locked until Stage 12!)
    train_df = load_splits(processed_dir)[0]
    val_df = load_splits(processed_dir)[1]

    X_train = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_val = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    baselines = [
        (
            "logreg_unweighted",
            Pipeline(
                steps=[
                    ("preprocessing", build_preprocessing_pipeline()),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
                ]
            ),
        ),
        (
            "logreg_balanced",
            Pipeline(
                steps=[
                    ("preprocessing", build_preprocessing_pipeline()),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
        ),
    ]

    results = []
    for name, pipe in baselines:
        print(f"Training {name}...")
        res = benchmark_pipeline(name, pipe, X_train, y_train, X_val, y_val, threshold=0.5)
        results.append(res)

    out_path = artifacts_dir / "baseline_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== STAGE 7 BASELINE EVALUATION (VALIDATION SET, threshold=0.50) ===")
    for res in results:
        vm = res["val_metrics"]
        tm = res["train_metrics"]
        cm = vm["confusion_matrix"]
        print(f"\nModel: {res['model_name']}")
        print(
            f"  Timing        : train={res['train_time_seconds']:.3f}s | "
            f"val_predict={res['val_predict_time_seconds']:.4f}s "
            f"({res['val_predict_ms_per_1k']:.2f} ms / 1k rows)"
        )
        print(
            f"  Generalization: Train PR-AUC={tm['pr_auc']:.4f} vs Val PR-AUC={vm['pr_auc']:.4f} | "
            f"Train ROC-AUC={tm['roc_auc']:.4f} vs Val ROC-AUC={vm['roc_auc']:.4f}"
        )
        print(
            f"  Val Metrics   : Precision={vm['precision']:.4f} | Recall={vm['recall']:.4f} | "
            f"F1={vm['f1']:.4f} | FPR={vm['fpr']:.6f} | FNR={vm['fnr']:.4f}"
        )
        print(
            f"  Fixed FPR     : Recall@1%_FPR={vm['recall_at_1pct_fpr']:.4f} | "
            f"Recall@0.1%_FPR={vm['recall_at_0_1pct_fpr']:.4f}"
        )
        print(
            f"  Confusion Mat : TN={cm['tn']:,} | FP={cm['fp']:,} | FN={cm['fn']:,} | TP={cm['tp']:,}"
        )

    print(f"\nSaved baseline report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
