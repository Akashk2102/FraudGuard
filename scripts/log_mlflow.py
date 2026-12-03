"""Stage 14 script: integrate MLflow experiment tracking and Model Registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import RAW_FEATURE_COLUMNS  # noqa: E402
from src.splitting import load_splits  # noqa: E402

EXPERIMENT_NAME = "FraudGuard_Fraud_Detection"
REGISTERED_MODEL_NAME = "FraudGuardClassifier"


def main() -> int:
    artifacts_dir = PROJECT_ROOT / "artifacts"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    mlruns_dir = PROJECT_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = mlruns_dir.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    stage8_results = json.loads((artifacts_dir / "model_comparison_stage8.json").read_text(encoding="utf-8"))
    stage10_results = json.loads((artifacts_dir / "tuning_results_stage10.json").read_text(encoding="utf-8"))
    test_eval = json.loads((artifacts_dir / "test_evaluation_stage12.json").read_text(encoding="utf-8"))
    best_meta = json.loads((artifacts_dir / "best_model_metadata.json").read_text(encoding="utf-8"))

    pipeline = joblib.load(artifacts_dir / "best_model_pipeline.joblib")
    _, val_df, _ = load_splits(processed_dir)
    input_example = val_df[RAW_FEATURE_COLUMNS].head(3)
    example_preds = pipeline.predict_proba(input_example)[:, 1]
    signature = infer_signature(input_example, example_preds)

    # 1. Log Stage 8 baseline comparison runs
    for item in stage8_results:
        run_name = f"stage8_{item['model_name']}"
        vm = item["val_metrics"]
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("stage", "stage8_comparison")
            mlflow.set_tag("model_type", item["model_name"])
            mlflow.log_param("random_seed", 42)
            mlflow.log_param("threshold", 0.50)
            mlflow.log_metrics(
                {
                    "val_pr_auc": vm["pr_auc"],
                    "val_roc_auc": vm["roc_auc"],
                    "val_precision": vm["precision"],
                    "val_recall": vm["recall"],
                    "val_f1": vm["f1"],
                    "val_recall_at_0_1pct_fpr": vm["recall_at_0_1pct_fpr"],
                    "train_time_seconds": item["train_time_seconds"],
                }
            )

    # 2. Log Stage 10 tuned candidate runs
    for item in stage10_results:
        run_name = f"stage10_{item['model_name']}"
        vm = item["val_metrics"]
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("stage", "stage10_tuned")
            mlflow.set_tag("model_type", item["model_name"])
            mlflow.log_param("random_seed", 42)
            mlflow.log_params(item["best_params"])
            mlflow.log_metrics(
                {
                    "cv_pr_auc": item["best_cv_pr_auc"],
                    "val_pr_auc": vm["pr_auc"],
                    "val_roc_auc": vm["roc_auc"],
                    "val_precision": vm["precision"],
                    "val_recall": vm["recall"],
                    "val_f1": vm["f1"],
                    "val_recall_at_0_1pct_fpr": vm["recall_at_0_1pct_fpr"],
                }
            )

    # 3. Log final production candidate run + artifacts + registered model version
    tm = test_eval["test_metrics_selected_threshold"]
    vm_sel = best_meta["val_metrics_selected_threshold"]
    with mlflow.start_run(run_name=f"final_{best_meta['model_name']}") as final_run:
        mlflow.set_tag("stage", "final_production_candidate")
        mlflow.set_tag("model_type", best_meta["model_name"])
        mlflow.set_tag("threshold_rule", best_meta["threshold_selection_rule"])

        mlflow.log_param("random_seed", best_meta["random_seed"])
        mlflow.log_param("selected_threshold", best_meta["selected_threshold"])
        mlflow.log_params(best_meta["best_params"])

        mlflow.log_metrics(
            {
                "val_pr_auc": vm_sel["pr_auc"],
                "val_roc_auc": vm_sel["roc_auc"],
                "val_f1_selected": vm_sel["f1"],
                "test_pr_auc": tm["pr_auc"],
                "test_roc_auc": tm["roc_auc"],
                "test_precision": tm["precision"],
                "test_recall": tm["recall"],
                "test_f1": tm["f1"],
                "test_fpr": tm["fpr"],
                "test_fnr": tm["fnr"],
                "test_recall_at_1pct_fpr": tm["recall_at_1pct_fpr"],
                "test_recall_at_0_1pct_fpr": tm["recall_at_0_1pct_fpr"],
            }
        )

        # Log reports & visualizations
        for artifact_file in [
            artifacts_dir / "best_model_metadata.json",
            artifacts_dir / "test_evaluation_stage12.json",
            artifacts_dir / "stage8_model_comparison.png",
            artifacts_dir / "stage9_imbalance_comparison.png",
            artifacts_dir / "stage11_threshold_optimization.png",
            artifacts_dir / "evaluation" / "test_roc_pr_curves.png",
            artifacts_dir / "evaluation" / "test_confusion_matrix.png",
            artifacts_dir / "shap" / "shap_summary.json",
            artifacts_dir / "shap" / "01_shap_summary_beeswarm.png",
            artifacts_dir / "shap" / "02_shap_global_importance_bar.png",
            artifacts_dir / "shap" / "03_shap_local_fraud_waterfall.png",
            artifacts_dir / "shap" / "04_shap_local_legit_waterfall.png",
        ]:
            if artifact_file.exists():
                mlflow.log_artifact(str(artifact_file))

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        final_run_id = final_run.info.run_id

    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs(experiment_ids=[exp.experiment_id])

    summary = {
        "tracking_uri": tracking_uri,
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": exp.experiment_id,
        "total_logged_runs": len(runs),
        "final_run_id": final_run_id,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "latest_model_version": max(int(v.version) for v in versions) if versions else None,
    }
    (artifacts_dir / "mlflow_summary_stage14.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== STAGE 14 MLFLOW TRACKING SUMMARY ===")
    print(f"Tracking URI       : {tracking_uri}")
    print(f"Experiment         : {EXPERIMENT_NAME} (ID: {exp.experiment_id})")
    print(f"Logged Runs        : {len(runs)}")
    print(f"Final Run ID       : {final_run_id}")
    print(f"Registered Model   : {REGISTERED_MODEL_NAME} (v{summary['latest_model_version']})")
    print("Tip: Launch MLflow UI with: .\\.venv\\Scripts\\mlflow.exe ui --backend-store-uri ./mlruns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
