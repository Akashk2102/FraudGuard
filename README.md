# FraudGuard – Financial Transaction Fraud Detection System

**FraudGuard** is an end-to-end machine learning and MLOps system for detecting fraudulent financial transactions using public anonymized transaction data—spanning exploratory data analysis, leak-free preprocessing, imbalanced model comparison, validation threshold optimization, SHAP explainability, MLflow experiment tracking, a FastAPI prediction backend, Pytest verification, and Docker packaging.

> **Safety & Privacy Notice**: FraudGuard uses **only** the public OpenML/ULB European Cardholder Credit Card Fraud dataset (`creditcard`, ID `1597`, v1, `Public` / `DbCL v1.0`). It never connects to real bank or payment accounts.

---

## Project Structure

```text
FraudGaurd/
├── artifacts/
│   ├── best_model_pipeline.joblib        # Saved preprocessing + tuned XGBoost Pipeline
│   ├── best_model_metadata.json          # Selected threshold, params, Val & Test metrics
│   ├── eda/                              # EDA summary JSON & 5 visualizations
│   ├── evaluation/                       # Final Test ROC/PR curves & confusion matrix
│   └── shap/                             # Global beeswarm, bar, & local waterfall plots
├── data/
│   ├── raw/                              # creditcard.arff, creditcard.csv, dataset_metadata.json
│   └── processed/                        # creditcard_cleaned.parquet, train/val/test.parquet
├── docs/
│   ├── MODEL_COMPARISON_REPORT.md        # Detailed metrics & model comparison
│   └── ARCHITECTURE_AND_API.md           # Pipeline parity, FastAPI, & Docker guide
├── mlruns/                               # MLflow local tracking store & Model Registry
├── notebooks/
│   └── 01_eda.ipynb                      # Executed interactive EDA notebook
├── scripts/
│   ├── verify_env.py                     # Stage 1: verify Python environment
│   ├── acquire_data.py                   # Stage 2: download & verify dataset checksums
│   ├── run_eda.py                        # Stage 3: compute EDA stats & charts
│   ├── clean_data.py                     # Stage 4: clean & deduplicate raw dataset
│   ├── verify_features.py                # Stage 5: verify feature engineering parity
│   ├── split_data.py                     # Stage 6: strict chronological 60/20/20 split
│   ├── train_baseline.py                 # Stage 7: Logistic Regression baseline
│   ├── compare_models.py                 # Stage 8: compare 5 model families
│   ├── compare_imbalance.py              # Stage 9: unweighted vs weighted vs SMOTE vs RUS
│   ├── tune_models.py                    # Stage 10: CV hyperparameter tuning
│   ├── optimize_threshold.py             # Stage 11: Validation threshold optimization
│   ├── evaluate_test.py                  # Stage 12: final unbiased Test evaluation
│   ├── generate_shap.py                  # Stage 13: global & local SHAP explanations
│   └── log_mlflow.py                     # Stage 14: MLflow runs & Model Registry
├── src/
│   ├── api/
│   │   ├── app.py                        # FastAPI service (/health, /predict, /predict/batch, /model-info)
│   │   └── schemas.py                    # Pydantic v2 input/output validation
│   ├── cleaning.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── features.py
│   ├── imbalance.py
│   ├── metrics.py
│   ├── models.py
│   ├── splitting.py
│   ├── thresholding.py
│   └── tuning.py
├── tests/
│   ├── test_api.py
│   ├── test_model_and_parity.py
│   └── test_preprocessing.py
├── Dockerfile
├── .dockerignore
├── .env.example
├── requirements.txt
└── requirements-api.txt
```

---

## Key Results (Observed)

- **Selected Model**: `xgboost_tuned` (selected strictly on Validation PR-AUC)
- **Validation Threshold Selected**: `0.9800` (maximizing Validation F1 = `0.8431`, Precision = `0.9556`, Recall = `0.7544`, FPR = `0.000035`)
- **Final Test Set (`56,746` transactions, `74` frauds)**:
  - **PR-AUC**: `0.7869`
  - **ROC-AUC**: `0.9763`
  - **Precision**: `0.9138` | **Recall**: `0.7162` | **F1-score**: `0.8030`
  - **False Positive Rate**: `0.000088` (`5` false alarms out of `56,672` legitimate transactions)
  - **Recall @ 1% FPR**: `0.8514` | **Recall @ 0.1% FPR**: `0.7703`

See [MODEL_COMPARISON_REPORT.md](docs/MODEL_COMPARISON_REPORT.md) for full Stage 7–13 tables and caveats.

---

## Quickstart (Windows PowerShell)

### 1. Environment Setup
```powershell
& "C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/verify_env.py
```

### 2. Run the Full ML Pipeline (Stages 2–14)
```powershell
python scripts/acquire_data.py
python scripts/run_eda.py
python scripts/clean_data.py
python scripts/verify_features.py
python scripts/split_data.py
python scripts/train_baseline.py
python scripts/compare_models.py
python scripts/compare_imbalance.py
python scripts/tune_models.py
python scripts/optimize_threshold.py
python scripts/evaluate_test.py
python scripts/generate_shap.py
python scripts/log_mlflow.py
```

### 3. Run Automated Tests (Pytest)
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 4. View MLflow Experiment Tracking UI
```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri ./mlruns
```

### 5. Run the FastAPI Prediction Service
```powershell
.\.venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/docs` in your browser, or see [ARCHITECTURE_AND_API.md](docs/ARCHITECTURE_AND_API.md) for PowerShell/Docker API testing examples.
