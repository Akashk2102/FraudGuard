"""Stage 3 script: run Exploratory Data Analysis and save summary + charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_raw_dataset
from src.eda import compute_eda_summary, generate_eda_plots


def main() -> int:
    csv_path = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
    eda_dir = PROJECT_ROOT / "artifacts" / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    print("Loading verified raw dataset...")
    df = load_raw_dataset(csv_path)

    print("Computing EDA summary statistics...")
    summary = compute_eda_summary(df)
    summary_path = eda_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Generating EDA visualizations...")
    plot_paths = generate_eda_plots(df, eda_dir)

    dup = summary["duplicates"]
    amt_0 = summary["amount_stats_by_class"]["legitimate"]
    amt_1 = summary["amount_stats_by_class"]["fraudulent"]

    print("\n=== STAGE 3 EDA SUMMARY ===")
    print(f"Transactions           : {summary['shape']['rows']:,} rows x {summary['shape']['columns']} cols")
    print(f"Missing Values         : {summary['missing_values_total']}")
    print(
        f"Exact Duplicates       : {dup['exact_duplicate_rows']:,} "
        f"(Legit: {dup['duplicate_legitimate_rows']:,}, Fraud: {dup['duplicate_fraud_rows']:,}, "
        f"Conflicting Labels: {dup['conflicting_label_feature_groups']})"
    )
    print(f"Time Monotonic         : {summary['time_analysis']['is_monotonic_increasing']} "
          f"(0 to {summary['time_analysis']['duration_hours']} hours)")
    print(f"Legit Amount           : median={amt_0['median']:.2f}, mean={amt_0['mean']:.2f}, max={amt_0['max']:.2f}, skew={amt_0['skewness']:.2f}")
    print(f"Fraud Amount           : median={amt_1['median']:.2f}, mean={amt_1['mean']:.2f}, max={amt_1['max']:.2f}, skew={amt_1['skewness']:.2f}")
    print("\n12-Hour Time Windows:")
    for w in summary["time_analysis"]["windows_12h"]:
        print(f"  {w['window_hours']:<15} tx={w['transactions']:>6,}  fraud={w['fraud_count']:>3}  rate={w['fraud_rate_percent']:.4f}%")
    print("\nTop 10 Correlations with Class:")
    for item in summary["top_correlations_with_class"][:10]:
        print(f"  {item['feature']:<6} r = {item['pearson_r']:+.4f}")
    print("\nSaved Plots:")
    for p in plot_paths:
        print(f"  {p}")
    print(f"Summary JSON           : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
