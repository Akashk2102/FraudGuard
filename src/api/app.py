"""Stage 15 FastAPI backend serving FraudGuard predictions."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    TransactionInput,
)
from src.evaluation import extract_fraud_scores
from src.features import RAW_FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "best_model_pipeline.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "artifacts" / "best_model_metadata.json"


class ModelBundle:
    """Holds the loaded preprocessing+model Pipeline and threshold metadata."""

    def __init__(self, pipeline: Any, metadata: dict[str, Any], threshold: float) -> None:
        self.pipeline = pipeline
        self.metadata = metadata
        self.threshold = threshold


def load_model_bundle() -> ModelBundle:
    """Load serialized model pipeline and metadata from configured paths."""
    model_path = Path(os.getenv("FRAUDGUARD_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    metadata_path = Path(os.getenv("FRAUDGUARD_METADATA_PATH", str(DEFAULT_METADATA_PATH)))

    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    env_threshold = os.getenv("FRAUDGUARD_THRESHOLD")
    threshold = float(env_threshold) if env_threshold is not None else float(metadata["selected_threshold"])
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Threshold must be in [0, 1], got {threshold}")

    return ModelBundle(pipeline=pipeline, metadata=metadata, threshold=threshold)


def _classify_risk_tier(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "HIGH"
    if probability >= threshold * 0.5:
        return "MEDIUM"
    return "LOW"


def _score_transactions(bundle: ModelBundle, items: list[TransactionInput]) -> list[PredictionResponse]:
    records = [item.model_dump() for item in items]
    df = pd.DataFrame(records, columns=RAW_FEATURE_COLUMNS)
    probabilities = extract_fraud_scores(bundle.pipeline, df)

    responses: list[PredictionResponse] = []
    for prob in probabilities:
        p = float(min(max(prob, 0.0), 1.0))
        pred = int(p >= bundle.threshold)
        responses.append(
            PredictionResponse(
                prediction=pred,
                is_fraud=bool(pred),
                fraud_probability=round(p, 6),
                threshold_used=round(bundle.threshold, 6),
                risk_level=_classify_risk_tier(p, bundle.threshold),
            )
        )
    return responses


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    app_instance.state.bundle = load_model_bundle()
    yield


app = FastAPI(
    title="FraudGuard API",
    description="Financial transaction fraud prediction service using a leak-free Scikit-learn + XGBoost pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_bundle() -> ModelBundle:
    bundle = getattr(app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model bundle is not loaded.")
    return bundle


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    bundle = getattr(app.state, "bundle", None)
    if bundle is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=bundle.metadata.get("model_name"),
        threshold=bundle.threshold,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
def model_info() -> ModelInfoResponse:
    bundle = _get_bundle()
    meta = bundle.metadata
    return ModelInfoResponse(
        model_name=meta["model_name"],
        selected_threshold=bundle.threshold,
        threshold_selection_rule=meta.get("threshold_selection_rule"),
        best_params=meta.get("best_params", {}),
        raw_feature_columns=meta.get("raw_feature_columns", RAW_FEATURE_COLUMNS),
        engineered_feature_columns=meta.get("engineered_feature_columns", []),
        val_metrics_selected_threshold=meta.get("val_metrics_selected_threshold"),
        test_metrics_selected_threshold=meta.get("test_metrics_selected_threshold"),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(transaction: TransactionInput) -> PredictionResponse:
    bundle = _get_bundle()
    return _score_transactions(bundle, [transaction])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictRequest) -> BatchPredictionResponse:
    bundle = _get_bundle()
    preds = _score_transactions(bundle, payload.transactions)
    flagged = sum(1 for item in preds if item.is_fraud)
    return BatchPredictionResponse(
        total_transactions=len(preds),
        flagged_fraud_count=flagged,
        predictions=preds,
    )
