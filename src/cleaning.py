"""Stage 4 Data Cleaning module for FraudGuard.

Handles schema enforcement, infinity-to-NaN sanitization, domain bounds validation,
exact/conflicting duplicate removal, and stable chronological ordering.

Note on preventing data leakage:
Feature imputation (e.g. SimpleImputer(strategy="median")) is intentionally NOT fit
on the full dataset here; it will be fit strictly on the training split inside our
Scikit-learn Pipeline in later stages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import EXPECTED_COLUMNS

FEATURE_COLUMNS = [col for col in EXPECTED_COLUMNS if col != "Class"]
TARGET_COLUMN = "Class"


@dataclass
class CleaningReport:
    """Audit trail summarizing every cleaning action applied to raw data."""

    initial_rows: int
    rows_dropped_invalid_target_or_time: int
    rows_dropped_negative_amount: int
    infinite_values_replaced: int
    conflicting_duplicate_rows_dropped: int
    exact_duplicate_rows_dropped: int
    final_rows: int
    final_legitimate_count: int
    final_fraud_count: int
    final_fraud_rate_percent: float
    remaining_missing_feature_values: int
    is_time_monotonic: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_and_enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Verify required columns exist and return a copy in canonical column order."""
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    cleaned = df[EXPECTED_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")
    cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
    return cleaned


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply leak-free Stage 4 cleaning rules and return (cleaned_df, CleaningReport)."""
    initial_rows = int(len(df))
    cleaned = validate_and_enforce_schema(df)

    # 1. Replace +/-inf with NaN so downstream pipelines/imputers handle them cleanly
    inf_mask = np.isinf(cleaned[FEATURE_COLUMNS].to_numpy())
    infinite_values_replaced = int(inf_mask.sum())
    if infinite_values_replaced > 0:
        cleaned[FEATURE_COLUMNS] = cleaned[FEATURE_COLUMNS].replace(
            [np.inf, -np.inf], np.nan
        )

    # 2. Drop rows missing a valid binary target (0/1) or missing/negative Time
    valid_target = cleaned[TARGET_COLUMN].isin([0, 1])
    valid_time = cleaned["Time"].notna() & (cleaned["Time"] >= 0)
    valid_core_mask = valid_target & valid_time
    rows_dropped_invalid_target_or_time = int((~valid_core_mask).sum())
    cleaned = cleaned.loc[valid_core_mask].copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype("int64")

    # 3. Drop impossible negative transaction amounts (keep NaN Amounts for train-only imputation)
    invalid_amount_mask = cleaned["Amount"].notna() & (cleaned["Amount"] < 0)
    rows_dropped_negative_amount = int(invalid_amount_mask.sum())
    if rows_dropped_negative_amount > 0:
        cleaned = cleaned.loc[~invalid_amount_mask].copy()

    # 4. Detect and remove any feature-identical records with conflicting Class labels
    feature_dup_mask = cleaned.duplicated(subset=FEATURE_COLUMNS, keep=False)
    conflicting_rows_dropped = 0
    if feature_dup_mask.any():
        label_nunique = (
            cleaned.loc[feature_dup_mask]
            .groupby(FEATURE_COLUMNS, sort=False, dropna=False)[TARGET_COLUMN]
            .transform("nunique")
        )
        conflict_indices = label_nunique[label_nunique > 1].index
        conflicting_rows_dropped = int(len(conflict_indices))
        if conflicting_rows_dropped > 0:
            cleaned = cleaned.drop(index=conflict_indices)

    # 5. Remove exact duplicate rows (keeping the earliest chronological occurrence)
    cleaned = cleaned.sort_values("Time", kind="mergesort").reset_index(drop=True)
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    exact_duplicate_rows_dropped = int(before_dedup - len(cleaned))

    final_rows = int(len(cleaned))
    fraud_count = int((cleaned[TARGET_COLUMN] == 1).sum())
    legit_count = int((cleaned[TARGET_COLUMN] == 0).sum())
    fraud_rate = round((fraud_count / final_rows) * 100.0, 4) if final_rows else 0.0
    remaining_missing = int(cleaned[FEATURE_COLUMNS].isna().sum().sum())
    is_monotonic = bool(cleaned["Time"].is_monotonic_increasing)

    report = CleaningReport(
        initial_rows=initial_rows,
        rows_dropped_invalid_target_or_time=rows_dropped_invalid_target_or_time,
        rows_dropped_negative_amount=rows_dropped_negative_amount,
        infinite_values_replaced=infinite_values_replaced,
        conflicting_duplicate_rows_dropped=conflicting_rows_dropped,
        exact_duplicate_rows_dropped=exact_duplicate_rows_dropped,
        final_rows=final_rows,
        final_legitimate_count=legit_count,
        final_fraud_count=fraud_count,
        final_fraud_rate_percent=fraud_rate,
        remaining_missing_feature_values=remaining_missing,
        is_time_monotonic=is_monotonic,
    )
    return cleaned, report


def load_cleaned_dataset(
    path: Path = Path("data/processed/creditcard_cleaned.parquet"),
) -> pd.DataFrame:
    """Load the Stage 4 cleaned dataset from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. Run scripts/clean_data.py first."
        )
    df = pd.read_parquet(path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns in {path}: {list(df.columns)}")
    return df
