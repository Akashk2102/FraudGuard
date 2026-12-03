"""Stage 10 script: tune top model families on Train CV, select winner on Val."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import TARGET_COLUMN
from src.evaluation import extract_fraud_scores
from src.features import OUTPUT_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS
from src.metrics import evaluate_predictions
from src.splitting import load_splits
from src.tuning import RANDOM_SEED, build_tuning_searches, strip_classifier_prefix


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Load ONLY Train and Validation (Test remains locked!)
    train_df, val_df, _ = load_splits(processed_dir)
    X_train = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_val = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    n_fraud = int((y_train == 1).sum())
    n_legit = int((y_train == 0).sum())
    train_pos_weight = n_legit / n_fraud

    searches = build_tuning_searches(train_pos_weight=train_pos_weight)

    results = []
    rows = []
    fitted_models = {}

    for name, search in searches.items():
        print(f"Tuning {name} (3-fold CV on Train)...")
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        search_time = time.perf_counter() - t0

        best_pipe = search.best_estimator_
        fitted_models[name] = best_pipe

        t1 = time.perf_counter()
        val_probs = extract_fraud_scores(best_pipe, X_val)
        val_pred_time = time.perf_counter() - t1

        train_probs = extract_fraud_scores(best_pipe, X_train)
        train_metrics = evaluate_predictions(y_train.to_numpy(), train_probs, threshold=0.5)
        val_metrics = evaluate_predictions(y_val.to_numpy(), val_probs, threshold=0.5)

        clean_params = strip_classifier_prefix(search.best_params_)
        entry = {
            "model_name": name,
            "best_cv_pr_auc": round(float(search.best_score_), 4),
            "best_params": clean_params,
            "search_time_seconds": round(search_time, 2),
            "val_predict_time_seconds": round(val_pred_time, 4),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        results.append(entry)

        rows.append(
            {
                "model": name,
                "cv_pr_auc": entry["best_cv_pr_auc"],
                "train_pr_auc": train_metrics["pr_auc"],
                "val_pr_auc": val_metrics["pr_auc"],
                "gen_gap": round(train_metrics["pr_auc"] - val_metrics["pr_auc"], 4),
                "val_roc_auc": val_metrics["roc_auc"],
                "val_recall_0_1pct_fpr": val_metrics["recall_at_0_1pct_fpr"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "search_time_s": entry["search_time_seconds"],
            }
        )

    summary_df = pd.DataFrame(rows).sort_values(
        by=["val_pr_auc", "val_recall_0_1pct_fpr", "val_roc_auc"],
        ascending=[False, False, False],
    )
    winner_name = str(summary_df.iloc[0]["model"])
    winner_entry = next(r for r in results if r["model_name"] == winner_name)
    winner_pipeline = fitted_models[winner_name]

    # Save tuning summaries and winning pipeline
    csv_path = artifacts_dir / "tuning_results_stage10.csv"
    json_path = artifacts_dir / "tuning_results_stage10.json"
    model_path = artifacts_dir / "best_model_pipeline.joblib"
    meta_path = artifacts_dir / "best_model_metadata.json"

    summary_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    joblib.dump(winner_pipeline, model_path)

    best_metadata = {
        "model_name": winner_name,
        "random_seed": RANDOM_SEED,
        "best_params": winner_entry["best_params"],
        "best_cv_pr_auc": winner_entry["best_cv_pr_auc"],
        "val_metrics_default_threshold": winner_entry["val_metrics"],
        "selected_threshold": 0.5,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "engineered_feature_columns": OUTPUT_FEATURE_COLUMNS,
    }
    meta_path.write_text(json.dumps(best_metadata, indent=2), encoding="utf-8")

    print("\n=== STAGE 10 HYPERPARAMETER TUNING RESULTS (VALIDATION SET) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSelected Winner (by Validation PR-AUC): {winner_name}")
    print(f"Best Hyperparameters: {winner_entry['best_params']}")
    print(f"Saved Winning Pipeline : {model_path}")
    print(f"Saved Model Metadata   : {meta_path}")
    print(f"Saved Tuning CSV/JSON  : {csv_path}, {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
