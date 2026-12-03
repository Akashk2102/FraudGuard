"""Stage 6 Chronological Train/Validation/Test splitting & imbalance analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.cleaning import TARGET_COLUMN


@dataclass
class SplitStats:
    """Summary statistics for a single dataset split."""

    name: str
    num_rows: int
    legitimate_count: int
    fraud_count: int
    fraud_rate_percent: float
    imbalance_ratio_legit_to_fraud: float
    time_min_seconds: float
    time_max_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    time_col: str = "Time",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame into strictly non-overlapping Train/Val/Test sets.

    Ensures max(Time_train) < min(Time_val) and max(Time_val) < min(Time_test) by
    avoiding splits in the middle of identical timestamps.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n_total = len(ordered)
    if n_total < 10:
        raise ValueError(f"Dataset too small to split ({n_total} rows).")

    raw_train_end = int(n_total * train_frac)
    raw_val_end = int(n_total * (train_frac + val_frac))

    train_end = _advance_past_time_ties(ordered[time_col], raw_train_end)
    val_end = _advance_past_time_ties(ordered[time_col], max(raw_val_end, train_end + 1))

    if val_end >= n_total:
        raise ValueError("Could not form non-empty test split without time-tie overlap.")

    train_df = ordered.iloc[:train_end].reset_index(drop=True)
    val_df = ordered.iloc[train_end:val_end].reset_index(drop=True)
    test_df = ordered.iloc[val_end:].reset_index(drop=True)

    # Assert strict chronological separation
    assert train_df[time_col].max() < val_df[time_col].min()
    assert val_df[time_col].max() < test_df[time_col].min()
    return train_df, val_df, test_df


def _advance_past_time_ties(time_series: pd.Series, index: int) -> int:
    """Move split boundary forward past any rows sharing the boundary timestamp."""
    if index <= 0 or index >= len(time_series):
        return index
    boundary_time = time_series.iloc[index - 1]
    while index < len(time_series) and time_series.iloc[index] == boundary_time:
        index += 1
    return index


def summarize_split(name: str, df: pd.DataFrame, time_col: str = "Time") -> SplitStats:
    """Compute row count, class imbalance, and time bounds for one split."""
    n_rows = int(len(df))
    fraud_count = int((df[TARGET_COLUMN] == 1).sum())
    legit_count = int((df[TARGET_COLUMN] == 0).sum())
    fraud_rate = round((fraud_count / n_rows) * 100.0, 4) if n_rows else 0.0
    ratio = round(legit_count / fraud_count, 2) if fraud_count else float("inf")
    return SplitStats(
        name=name,
        num_rows=n_rows,
        legitimate_count=legit_count,
        fraud_count=fraud_count,
        fraud_rate_percent=fraud_rate,
        imbalance_ratio_legit_to_fraud=ratio,
        time_min_seconds=float(df[time_col].min()),
        time_max_seconds=float(df[time_col].max()),
    )


def load_splits(
    processed_dir: Path = Path("data/processed"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load saved Train, Validation, and Test parquet splits."""
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    return train_df, val_df, test_df
