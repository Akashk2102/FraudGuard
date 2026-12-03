"""Pydantic request & response schemas for the FraudGuard FastAPI backend."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionInput(BaseModel):
    """Single financial transaction payload matching RAW_FEATURE_COLUMNS."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., ge=0.0, description="Seconds elapsed since first transaction (>= 0).")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Transaction amount (>= 0).")

    @field_validator("*", mode="after")
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Feature values must be finite numbers (not NaN or Inf).")
        return float(value)


class BatchPredictRequest(BaseModel):
    """Batch prediction request containing 1 to 1,000 transactions."""

    model_config = ConfigDict(extra="forbid")
    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    """Prediction result for a single transaction."""

    prediction: int = Field(..., description="Binary class prediction: 0 = Legitimate, 1 = Fraudulent.")
    is_fraud: bool
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    risk_level: str


class BatchPredictionResponse(BaseModel):
    """Batch prediction result summary and per-transaction predictions."""

    total_transactions: int
    flagged_fraud_count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service health & model readiness response."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    threshold: float | None = None


class ModelInfoResponse(BaseModel):
    """Metadata describing the loaded FraudGuard model and evaluation metrics."""

    model_name: str
    selected_threshold: float
    threshold_selection_rule: str | None = None
    best_params: dict[str, Any]
    raw_feature_columns: list[str]
    engineered_feature_columns: list[str]
    val_metrics_selected_threshold: dict[str, Any] | None = None
    test_metrics_selected_threshold: dict[str, Any] | None = None
