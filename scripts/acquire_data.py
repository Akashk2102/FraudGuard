"""Stage 2 script: download, verify, and catalog the public fraud dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    OPENML_ARFF_URL,
    download_arff_dataset,
    fetch_openml_metadata,
    parse_arff_to_dataframe,
    verify_dataset_integrity,
)


def main() -> int:
    raw_dir = PROJECT_ROOT / "data" / "raw"
    arff_path = raw_dir / "creditcard.arff"
    csv_path = raw_dir / "creditcard.csv"
    metadata_path = raw_dir / "dataset_metadata.json"

    print("1. Fetching OpenML dataset metadata (ID 1597)...")
    openml_meta = fetch_openml_metadata()

    print("2. Downloading & verifying ARFF checksum...")
    checksums = download_arff_dataset(arff_path)

    print("3. Parsing ARFF (preserving Time column) and saving CSV...")
    df = parse_arff_to_dataframe(arff_path)
    df.to_csv(csv_path, index=False)

    print("4. Running dataset integrity & schema verification...")
    integrity = verify_dataset_integrity(df)

    report = {
        "source": {
            "provider": "OpenML",
            "id": openml_meta.get("id"),
            "name": openml_meta.get("name"),
            "version": openml_meta.get("version"),
            "version_label": openml_meta.get("version_label"),
            "creator": openml_meta.get("creator"),
            "upload_date": openml_meta.get("upload_date"),
            "openml_licence": openml_meta.get("licence"),
            "original_release_note": (
                "ULB Machine Learning Group European Cardholder Credit Card Fraud Dataset "
                "(originally published under Database Contents License DbCL v1.0)."
            ),
            "download_url": OPENML_ARFF_URL,
        },
        "checksums": checksums,
        "integrity": integrity,
    }

    metadata_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== STAGE 2 DATASET VERIFICATION REPORT ===")
    print(f"Dataset        : {report['source']['name']} (OpenML ID {report['source']['id']}, v{report['source']['version']})")
    print(f"OpenML Licence : {report['source']['openml_licence']}")
    print(f"ARFF MD5       : {checksums['md5']} (verified)")
    print(f"ARFF SHA-256   : {checksums['sha256']}")
    print(f"Saved CSV      : {csv_path}")
    print(f"Shape          : {integrity['num_rows']:,} rows x {integrity['num_columns']} columns")
    print(f"Missing Values : {integrity['missing_values']}")
    print(f"Duplicate Rows : {integrity['duplicate_rows']:,}")
    print(f"Legitimate (0) : {integrity['legitimate_count']:,}")
    print(f"Fraudulent (1) : {integrity['fraud_count']:,} ({integrity['fraud_rate_percent']}%)")
    print(f"Imbalance Ratio: {integrity['imbalance_ratio_legit_to_fraud']}:1")
    print(f"Time Range (s) : {integrity['time_min_seconds']:.0f} to {integrity['time_max_seconds']:.0f}")
    print(
        f"Amount Range   : {integrity['amount_min']:.2f} to {integrity['amount_max']:.2f} "
        f"(median {integrity['amount_median']:.2f}, mean {integrity['amount_mean']:.2f})"
    )
    print(f"Metadata Saved : {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
