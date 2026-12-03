"""Stage 4 script: clean raw dataset and write audit report + cleaned parquet."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import clean_transactions
from src.data_loader import load_raw_dataset


def main() -> int:
    raw_csv = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = processed_dir / "creditcard_cleaned.parquet"
    report_path = processed_dir / "cleaning_report.json"

    print("Loading raw dataset...")
    raw_df = load_raw_dataset(raw_csv)

    print("Applying Stage 4 leak-free cleaning rules...")
    cleaned_df, report = clean_transactions(raw_df)

    cleaned_df.to_parquet(cleaned_path, index=False)
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    print("\n=== STAGE 4 DATA CLEANING REPORT ===")
    print(f"Initial Rows                  : {report.initial_rows:,}")
    print(f"Invalid Target/Time Dropped   : {report.rows_dropped_invalid_target_or_time:,}")
    print(f"Negative Amount Dropped       : {report.rows_dropped_negative_amount:,}")
    print(f"Infinite Values -> NaN        : {report.infinite_values_replaced:,}")
    print(f"Conflicting Duplicates Dropped: {report.conflicting_duplicate_rows_dropped:,}")
    print(f"Exact Duplicates Dropped      : {report.exact_duplicate_rows_dropped:,}")
    print(f"Final Cleaned Rows            : {report.final_rows:,}")
    print(f"Final Legitimate (0)          : {report.final_legitimate_count:,}")
    print(f"Final Fraudulent (1)          : {report.final_fraud_count:,} ({report.final_fraud_rate_percent}%)")
    print(f"Remaining Feature NaNs        : {report.remaining_missing_feature_values:,}")
    print(f"Time Monotonic                : {report.is_time_monotonic}")
    print(f"Saved Cleaned Data            : {cleaned_path}")
    print(f"Saved Cleaning Report         : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
