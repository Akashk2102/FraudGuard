"""Stage 8+ Model factory and anomaly-detection adapter for FraudGuard."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features import build_preprocessing_pipeline

RANDOM_SEED = 42


class IsolationForestScorer(BaseEstimator, ClassifierMixin):
    """Wrap unsupervised IsolationForest with a supervised-compatible predict_proba API.

    IsolationForest assigns negative `decision_function` scores to anomalies.
    We negate those scores and apply a sigmoid so higher values in [0, 1]
    indicate higher fraud/anomaly likelihood, and > 0.5 matches `predict == -1`.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: int | str = 2048,
        contamination: float = 0.002,
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any = None) -> "IsolationForestScorer":
        # Unsupervised fit: deliberately ignores y labels
        self.classes_ = np.array([0, 1], dtype=int)
        self.detector_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.detector_.fit(X)
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        return -self.detector_.decision_function(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        scores = np.clip(self.decision_function(X), -50.0, 50.0)
        prob_fraud = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - prob_fraud, prob_fraud])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


MODEL_INTERPRETABILITY = {
    "logistic_regression": "High (linear log-odds weights per feature)",
    "decision_tree": "High (explicit human-readable if/else rules)",
    "random_forest": "Medium (ensemble of trees; needs feature importance / SHAP)",
    "xgboost": "Medium (boosted tree ensemble; strong SHAP TreeExplainer support)",
    "isolation_forest": "Low-Medium (unsupervised path-length anomaly score)",
}


def build_candidate_models(
    train_pos_weight: float,
    train_fraud_rate: float,
    random_state: int = RANDOM_SEED,
) -> dict[str, Pipeline]:
    """Build Stage 8 candidate model pipelines sharing identical preprocessing."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessing", build_preprocessing_pipeline()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocessing", build_preprocessing_pipeline()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessing", build_preprocessing_pipeline()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            steps=[
                ("preprocessing", build_preprocessing_pipeline()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=train_pos_weight,
                        eval_metric="aucpr",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "isolation_forest": Pipeline(
            steps=[
                ("preprocessing", build_preprocessing_pipeline()),
                (
                    "classifier",
                    IsolationForestScorer(
                        n_estimators=200,
                        max_samples=2048,
                        contamination=train_fraud_rate,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
