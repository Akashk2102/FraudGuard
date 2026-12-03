# FraudGuard – Architecture, API, & Deployment Guide

## 1. End-to-End Architecture

```text
Raw ARFF/CSV (data/raw/)
  └─► Cleaning & Deduplication (src/cleaning.py)
        └─► Chronological 60/20/20 Split (src/splitting.py)
              ├─► Train (fit pipeline + CV tuning + imbalance comparison)
              ├─► Validation (model selection + threshold optimization)
              └─► Test (single final unbiased evaluation + SHAP)
                    └─► Saved Pipeline Artifact (artifacts/best_model_pipeline.joblib)
                          ├─► MLflow Registry (FraudGuardClassifier v1)
                          └─► FastAPI Service (src/api/app.py) ──► Docker Container
```

### Training / Inference Parity Guarantee
Both training and FastAPI inference pass raw transactions (`RAW_FEATURE_COLUMNS`: `Time`, `V1`–`V28`, `Amount`) through the exact same serialized Scikit-learn `Pipeline`:
1. `TransactionFeatureEngineer`: drops raw monotonic `Time`; produces `V1..V28`, `Amount`, `log_amount`, `is_zero_amount`, `hour_sin`, `hour_cos`, `pca_l2_norm`, and `pca_max_abs` in fixed canonical order (`OUTPUT_FEATURE_COLUMNS`).
2. `SimpleImputer(strategy="median")`: applies medians learned strictly from the training split.
3. `RobustScaler()`: applies median/IQR scaling learned strictly from the training split.
4. `XGBClassifier` (`xgboost_tuned`): outputs calibrated risk score compared against `selected_threshold` (`0.9800`).

---

## 2. FastAPI Endpoints

Start locally from project root:
```powershell
.\.venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000
```
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

### `GET /health`
Returns service readiness, loaded model name, and active threshold.

### `GET /model-info`
Returns model name, hyperparameters, expected raw/engineered feature names, selected threshold, and Validation/Test evaluation metrics.

### `POST /predict`
Scores a single transaction (`Time >= 0`, `V1`–`V28`, `Amount >= 0`; all finite floats).
Returns `prediction` (`0` or `1`), `is_fraud`, `fraud_probability`, `threshold_used`, and `risk_level` (`LOW`, `MEDIUM`, `HIGH`).

### `POST /predict/batch`
Accepts `{"transactions": [...]}` (1 to 1,000 transactions) and returns `total_transactions`, `flagged_fraud_count`, and per-transaction `predictions`.

---

## 3. Environment Configuration

See `.env.example`:
- `FRAUDGUARD_MODEL_PATH` (default: `artifacts/best_model_pipeline.joblib`)
- `FRAUDGUARD_METADATA_PATH` (default: `artifacts/best_model_metadata.json`)
- `FRAUDGUARD_THRESHOLD` (optional float in `[0, 1]` overriding `selected_threshold`)

---

## 4. Docker Build, Run, & Testing Instructions

Build the production API image:
```powershell
docker build -t fraudguard-api:1.0.0 .
```

Run the container:
```powershell
docker run -d --name fraudguard -p 8000:8000 fraudguard-api:1.0.0
```

Test the running container (PowerShell):
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/model-info
```

Test `/predict` (PowerShell):
```powershell
$body = @{
    Time = 160000.0; Amount = 95.0
    V1 = 0; V2 = 0; V3 = 0; V4 = 5.0; V5 = 0; V6 = 0; V7 = 0
    V8 = 0; V9 = 0; V10 = -6.0; V11 = 0; V12 = -6.0; V13 = 0; V14 = -7.5
    V15 = 0; V16 = 0; V17 = -6.5; V18 = 0; V19 = 0; V20 = 0; V21 = 0
    V22 = 0; V23 = 0; V24 = 0; V25 = 0; V26 = 0; V27 = 0; V28 = 0
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```
