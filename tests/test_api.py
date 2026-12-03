"""Stage 16 Pytest suite: FastAPI endpoint, validation, batch, and API-vs-pipeline parity tests."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.evaluation import extract_fraud_scores
from src.features import RAW_FEATURE_COLUMNS


def _tx_payload(**overrides: float) -> dict[str, float]:
    payload = {"Time": 160000.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 42.5}
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "xgboost_tuned"
    assert 0.0 < body["threshold"] < 1.0


def test_model_info_endpoint(client: TestClient) -> None:
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["raw_feature_columns"] == RAW_FEATURE_COLUMNS
    assert len(body["engineered_feature_columns"]) == 35
    assert "selected_threshold" in body


def test_single_predict_matches_pipeline_exactly(client: TestClient) -> None:
    payload = _tx_payload(V4=5.0, V12=-6.0, V14=-7.5, V17=-6.5, Amount=95.0)
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    expected_prob = float(
        extract_fraud_scores(app.state.bundle.pipeline, pd.DataFrame([payload]))[0]
    )
    assert abs(body["fraud_probability"] - round(expected_prob, 6)) <= 1e-6
    assert body["prediction"] in (0, 1)
    assert body["is_fraud"] == bool(body["prediction"])
    assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH")


def test_batch_predict_endpoint(client: TestClient) -> None:
    tx1 = _tx_payload(Amount=15.0)
    tx2 = _tx_payload(V4=5.5, V10=-6.0, V12=-6.5, V14=-8.5, V17=-7.0, Amount=150.0)
    resp = client.post("/predict/batch", json={"transactions": [tx1, tx2]})
    assert resp.status_code == 200
    body = resp.json()

    assert body["total_transactions"] == 2
    assert len(body["predictions"]) == 2
    assert body["flagged_fraud_count"] == sum(1 for p in body["predictions"] if p["is_fraud"])


@pytest.mark.parametrize(
    "bad_payload",
    [
        _tx_payload(Amount=-10.0),
        _tx_payload(Time=-1.0),
        {k: v for k, v in _tx_payload().items() if k != "V14"},
        {**_tx_payload(), "unexpected_field": 1.0},
    ],
)
def test_predict_rejects_invalid_inputs(client: TestClient, bad_payload: dict) -> None:
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_batch_predict_rejects_empty_list(client: TestClient) -> None:
    resp = client.post("/predict/batch", json={"transactions": []})
    assert resp.status_code == 422
