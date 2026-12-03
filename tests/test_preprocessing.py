"""Stage 16 Pytest suite: data cleaning, splitting, feature engineering, and parity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean_transactions
from src.data_loader import EXPECTED_COLUMNS
from src.features import (
    OUTPUT_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TransactionFeatureEngineer,
    build_preprocessing_pipeline,
)
from src.splitting import chronological_split


def _make_sample_df(n_rows: int = 30, include_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {
        "Time": np.sort(rng.integers(0, 100000, size=n_rows)).astype(float),
        **{f"V{i}": rng.normal(0.0, 1.0, size=n_rows) for i in range(1, 29)},
        "Amount": np.round(rng.uniform(0.0, 500.0, size=n_rows), 2),
    }
    if include_target:
        targets = np.zeros(n_rows, dtype=int)
        for idx in (3, 15, 25):
            if idx < n_rows:
                targets[idx] = 1
        data["Class"] = targets
    return pd.DataFrame(data)


def test_clean_transactions_removes_duplicates_and_invalid_rows() -> None:
    df = _make_sample_df(12)
    # Add an exact duplicate, a negative Amount row, and an inf value
    dup_row = df.iloc[[0]].copy()
    bad_amount = df.iloc[[1]].copy()
    bad_amount["Amount"] = -5.0
    inf_row = df.iloc[[2]].copy()
    inf_row["V1"] = np.inf

    dirty = pd.concat([df, dup_row, bad_amount, inf_row], ignore_index=True)
    cleaned, report = clean_transactions(dirty)

    assert list(cleaned.columns) == EXPECTED_COLUMNS
    assert report.exact_duplicate_rows_dropped >= 1
    assert report.rows_dropped_negative_amount == 1
    assert report.infinite_values_replaced == 1
    assert report.remaining_missing_feature_values == 1
    assert report.is_time_monotonic is True


def test_chronological_split_has_no_timestamp_overlap() -> None:
    df = _make_sample_df(40)
    # Force timestamp ties around split boundaries
    df.loc[23:25, "Time"] = df.loc[23, "Time"]
    train_df, val_df, test_df = chronological_split(df, train_frac=0.6, val_frac=0.2)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert train_df["Time"].max() < val_df["Time"].min()
    assert val_df["Time"].max() < test_df["Time"].min()


def test_feature_engineering_drops_raw_time_and_preserves_order() -> None:
    df = _make_sample_df(10, include_target=False)
    df.loc[0, "Amount"] = 0.0
    df.loc[1, "Time"] = 0.0
    df.loc[2, "Time"] = 86400.0  # Exact 24h later -> same cyclical encoding

    fe = TransactionFeatureEngineer()
    transformed = fe.fit_transform(df)

    assert list(transformed.columns) == OUTPUT_FEATURE_COLUMNS
    assert "Time" not in transformed.columns
    assert transformed.loc[0, "is_zero_amount"] == 1.0
    assert np.isclose(transformed.loc[1, "hour_sin"], transformed.loc[2, "hour_sin"], atol=1e-12)
    assert np.isclose(transformed.loc[1, "hour_cos"], transformed.loc[2, "hour_cos"], atol=1e-12)


def test_preprocessing_pipeline_single_row_vs_batch_parity_and_imputation() -> None:
    train_df = _make_sample_df(25, include_target=False)
    test_df = _make_sample_df(5, include_target=False)
    test_df.loc[0, "V3"] = np.nan  # Ensure train median imputes test NaN

    pipe = build_preprocessing_pipeline()
    pipe.fit(train_df[RAW_FEATURE_COLUMNS])

    batch_out = pipe.transform(test_df[RAW_FEATURE_COLUMNS])
    single_out = pipe.transform(test_df[RAW_FEATURE_COLUMNS].iloc[[0]])

    assert list(batch_out.columns) == OUTPUT_FEATURE_COLUMNS
    assert not batch_out.isna().any().any()
    np.testing.assert_allclose(single_out.to_numpy(), batch_out.iloc[[0]].to_numpy(), atol=1e-12)


def test_feature_engineer_rejects_missing_column() -> None:
    df = _make_sample_df(5, include_target=False).drop(columns=["Amount"])
    fe = TransactionFeatureEngineer()
    with pytest.raises(ValueError, match="missing required features"):
        fe.fit_transform(df)
