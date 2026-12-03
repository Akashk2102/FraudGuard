"""Stage 5 verification script: checks engineered features, scaling, and train/inference parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import load_cleaned_dataset
from src.features import (
    ENGINEERED_EXTRA_COLUMNS,
    OUTPUT_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TransactionFeatureEngineer,
    build_preprocessing_pipeline,
)


def main() -> int:
    cleaned_path = PROJECT_ROOT / "data" / "processed" / "creditcard_cleaned.parquet"
    df = load_cleaned_dataset(cleaned_path)

    # Preview using early 60% chronological slice (fit ONLY on train slice, never full data)
    split_idx = int(len(df) * 0.60)
    train_preview = df.iloc[:split_idx]
    val_preview = df.iloc[split_idx:]

    X_train = train_preview[RAW_FEATURE_COLUMNS]
    y_train = train_preview["Class"]
    X_val = val_preview[RAW_FEATURE_COLUMNS]

    # Inspect unscaled engineered features on train slice
    fe = TransactionFeatureEngineer()
    engineered_train = fe.fit_transform(X_train)

    print("=== STAGE 5 ENGINEERED FEATURE PREVIEW (TRAIN SLICE ONLY) ===")
    print(f"Input features  : {len(RAW_FEATURE_COLUMNS)} columns ({RAW_FEATURE_COLUMNS[0]} .. {RAW_FEATURE_COLUMNS[-1]})")
    print(f"Output features : {len(OUTPUT_FEATURE_COLUMNS)} columns (raw Time dropped, 6 engineered added)")
    print("\nMean of engineered features by Class (Train preview):")
    summary_by_class = (
        engineered_train[ENGINEERED_EXTRA_COLUMNS]
        .assign(Class=y_train.values)
        .groupby("Class")
        .mean()
        .round(4)
    )
    print(summary_by_class.to_string())

    # Fit full preprocessing pipeline on train slice only, then transform val slice
    pipeline = build_preprocessing_pipeline()
    X_train_proc = pipeline.fit_transform(X_train)
    X_val_proc = pipeline.transform(X_val)

    # Verify single-row inference matches batch transform identically
    single_row_proc = pipeline.transform(X_val.iloc[[0]])
    max_diff = float(np.max(np.abs(single_row_proc.to_numpy() - X_val_proc.iloc[[0]].to_numpy())))

    assert list(X_train_proc.columns) == OUTPUT_FEATURE_COLUMNS
    assert list(X_val_proc.columns) == OUTPUT_FEATURE_COLUMNS
    assert not X_train_proc.isna().any().any()
    assert not X_val_proc.isna().any().any()
    assert max_diff < 1e-12

    print("\n=== PREPROCESSING PIPELINE VERIFICATION ===")
    print(f"Train transformed shape  : {X_train_proc.shape}")
    print(f"Val transformed shape    : {X_val_proc.shape}")
    print(f"Remaining NaNs (train/val): {int(X_train_proc.isna().sum().sum())} / {int(X_val_proc.isna().sum().sum())}")
    print(f"Single-row vs batch diff : {max_diff:.2e} (exact parity verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
