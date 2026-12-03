"""Stage 5 Feature Engineering & leak-free Scikit-learn preprocessing pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_COLUMNS = ["Time"] + PCA_COLUMNS + ["Amount"]

ENGINEERED_EXTRA_COLUMNS = [
    "log_amount",
    "is_zero_amount",
    "hour_sin",
    "hour_cos",
    "pca_l2_norm",
    "pca_max_abs",
]

OUTPUT_FEATURE_COLUMNS = PCA_COLUMNS + ["Amount"] + ENGINEERED_EXTRA_COLUMNS
SECONDS_PER_DAY = 86400.0


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, row-wise domain feature engineering for financial transactions.

    Accepts a DataFrame (or 2D numpy array in RAW_FEATURE_COLUMNS order),
    drops raw monotonic `Time` (to prevent time-index leakage), retains `V1..V28`
    and `Amount`, and adds:
      - `log_amount`: log1p(Amount) to compress extreme right-skewness
      - `is_zero_amount`: 1.0 if Amount == 0 else 0.0 (card-testing indicator)
      - `hour_sin`, `hour_cos`: cyclical 24-hour encoding derived from Time % 86400
      - `pca_l2_norm`: Euclidean magnitude across V1..V28
      - `pca_max_abs`: maximum absolute PCA component across V1..V28
    """

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "TransactionFeatureEngineer":
        self.feature_names_in_ = np.asarray(RAW_FEATURE_COLUMNS, dtype=object)
        self.n_features_in_ = len(RAW_FEATURE_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        frame = self._to_ordered_dataframe(X)

        # Safe non-negative Amount copy (preserves NaN so SimpleImputer fills it)
        amount = frame["Amount"].astype("float64")
        safe_amount = amount.clip(lower=0.0)
        log_amount = np.log1p(safe_amount)
        is_zero_amount = np.where(amount.isna(), np.nan, (amount == 0.0).astype("float64"))

        # Cyclical 24-hour encoding from Time (seconds)
        time_sec = frame["Time"].astype("float64")
        hour_of_day = (time_sec % SECONDS_PER_DAY) / 3600.0
        angle = 2.0 * np.pi * (hour_of_day / 24.0)
        hour_sin = np.sin(angle)
        hour_cos = np.cos(angle)

        # Row-wise PCA anomaly magnitude features (ignoring NaNs safely if any occur)
        pca_matrix = frame[PCA_COLUMNS].to_numpy(dtype="float64")
        pca_l2_norm = np.sqrt(np.nansum(np.square(pca_matrix), axis=1))
        pca_max_abs = np.nanmax(np.abs(pca_matrix), axis=1)

        out = frame[PCA_COLUMNS + ["Amount"]].copy()
        out["log_amount"] = log_amount
        out["is_zero_amount"] = is_zero_amount
        out["hour_sin"] = hour_sin
        out["hour_cos"] = hour_cos
        out["pca_l2_norm"] = pca_l2_norm
        out["pca_max_abs"] = pca_max_abs
        return out[OUTPUT_FEATURE_COLUMNS]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(OUTPUT_FEATURE_COLUMNS, dtype=object)

    @staticmethod
    def _to_ordered_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [col for col in RAW_FEATURE_COLUMNS if col not in X.columns]
            if missing:
                raise ValueError(f"Input DataFrame is missing required features: {missing}")
            return X[RAW_FEATURE_COLUMNS].copy()

        arr = np.asarray(X, dtype="float64")
        if arr.ndim != 2 or arr.shape[1] != len(RAW_FEATURE_COLUMNS):
            raise ValueError(
                f"Expected 2D array with {len(RAW_FEATURE_COLUMNS)} columns, got {arr.shape}"
            )
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLUMNS)


def build_preprocessing_steps() -> list[tuple[str, Any]]:
    """Return ordered unfitted preprocessing steps (usable in Pipeline or ImbPipeline)."""
    return [
        ("feature_engineer", TransactionFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ]


def build_preprocessing_pipeline() -> Pipeline:
    """Create an unfitted preprocessing pipeline (fit ONLY on training data).

    Pipeline steps:
      1. TransactionFeatureEngineer: deterministic row-wise domain features
      2. SimpleImputer(strategy="median"): fills missing values using train medians
      3. RobustScaler(): scales using train median & IQR (outlier-resistant)
    """
    pipeline = Pipeline(steps=build_preprocessing_steps())
    pipeline.set_output(transform="pandas")
    return pipeline
