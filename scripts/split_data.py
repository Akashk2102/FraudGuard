"""Stage 6 script: create chronological Train/Val/Test splits and save imbalance report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import load_cleaned_dataset
from src.splitting import chronological_split, summarize_split


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    cleaned_path = processed_dir / "creditcard_cleaned.parquet"

    print("Loading cleaned dataset...")
    df = load_cleaned_dataset(cleaned_path)

    print("Performing strict chronological 60% / 20% / 20% split...")
    train_df, val_df, test_df = chronological_split(df, train_frac=0.60, val_frac=0.20)

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    splits_stats = [
        summarize_split("train", train_df),
        summarize_split("validation", val_df),
        summarize_split("test", test_df),
    ]

    # Compute recommended positive class weight strictly from Training split
    train_stats = splits_stats[0]
    scale_pos_weight = round(
        train_stats.legitimate_count / train_stats.fraud_count, 2
    )

    report = {
        "strategy": "chronological_60_20_20_no_timestamp_overlap",
        "splits": [s.to_dict() for s in splits_stats],
        "recommended_train_scale_pos_weight": scale_pos_weight,
        "leakage_guards": [
            "max(Time_train) < min(Time_val) < min(Time_test)",
            "Preprocessing pipeline is NOT fit before splitting.",
            "SMOTE / resampling must ONLY be applied inside training folds.",
            "Test split is locked and excluded from model & threshold selection.",
        ],
    }

    report_path = processed_dir / "split_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== STAGE 6 CHRONOLOGICAL SPLIT & IMBALANCE REPORT ===")
    for s in splits_stats:
        print(
            f"{s.name.upper():<11} | rows={s.num_rows:>7,} | legit={s.legitimate_count:>7,} | "
            f"fraud={s.fraud_count:>3} ({s.fraud_rate_percent:.4f}%) | ratio={s.imbalance_ratio_legit_to_fraud:>6.2f}:1 | "
            f"Time=[{s.time_min_seconds:.0f}, {s.time_max_seconds:.0f}]s"
        )
    print(f"\nTrain-derived class weight (neg/pos): {scale_pos_weight}")
    print(f"Saved splits to : {processed_dir}")
    print(f"Split report    : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
