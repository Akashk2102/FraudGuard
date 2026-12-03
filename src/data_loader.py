"""Data acquisition, integrity verification, and raw dataset loading for FraudGuard."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

OPENML_METADATA_URL = "https://www.openml.org/api/v1/json/data/1597"
OPENML_ARFF_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
EXPECTED_ARFF_MD5 = "178bcf9bb1f31a3dfe12d0e577884add"

EXPECTED_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount", "Class"]
)


def compute_file_hash(file_path: Path, algorithm: str = "sha256") -> str:
    """Compute a cryptographic hash (md5 or sha256) for a file by streaming chunks."""
    hasher = hashlib.new(algorithm)
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def fetch_openml_metadata(url: str = OPENML_METADATA_URL) -> dict[str, Any]:
    """Fetch dataset provenance and license metadata from the OpenML REST API."""
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["data_set_description"]


def download_arff_dataset(
    destination: Path,
    url: str = OPENML_ARFF_URL,
    expected_md5: str = EXPECTED_ARFF_MD5,
    force: bool = False,
) -> dict[str, str]:
    """Download the OpenML ARFF dataset and verify its MD5 and SHA-256 checksums."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if force or not destination.exists():
        urllib.request.urlretrieve(url, destination)

    actual_md5 = compute_file_hash(destination, algorithm="md5")
    if actual_md5 != expected_md5:
        raise ValueError(
            f"Checksum mismatch for {destination}: "
            f"expected MD5 {expected_md5}, got {actual_md5}"
        )

    actual_sha256 = compute_file_hash(destination, algorithm="sha256")
    return {"md5": actual_md5, "sha256": actual_sha256}


def parse_arff_to_dataframe(arff_path: Path) -> pd.DataFrame:
    """Parse an ARFF file cleanly while preserving all attributes including Time."""
    columns: list[str] = []
    data_line_index: int | None = None

    with arff_path.open("r", encoding="utf-8") as handle:
        for idx, raw_line in enumerate(handle):
            line = raw_line.strip()
            lower = line.lower()
            if lower.startswith("@attribute "):
                parts = line.split()
                columns.append(parts[1].strip("'\""))
            elif lower == "@data":
                data_line_index = idx + 1
                break

    if data_line_index is None:
        raise ValueError(f"Could not find @data section in {arff_path}")

    if columns != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected schema in {arff_path}. "
            f"Expected {EXPECTED_COLUMNS}, got {columns}"
        )

    df = pd.read_csv(
        arff_path,
        skiprows=data_line_index,
        header=None,
        names=columns,
        quotechar="'",
    )
    df["Class"] = df["Class"].astype("int64")
    return df


def verify_dataset_integrity(df: pd.DataFrame) -> dict[str, Any]:
    """Verify schema, missing values, duplicates, class balance, and ranges."""
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError("Dataset columns do not match expected schema.")

    total_rows = int(len(df))
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    class_counts = df["Class"].value_counts().sort_index()
    legitimate_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    if legitimate_count + fraud_count != total_rows:
        raise ValueError("Unexpected labels found in Class column; expected only 0 and 1.")

    fraud_rate_pct = (fraud_count / total_rows) * 100.0 if total_rows else 0.0

    return {
        "num_rows": total_rows,
        "num_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_values": missing_total,
        "duplicate_rows": duplicate_rows,
        "legitimate_count": legitimate_count,
        "fraud_count": fraud_count,
        "fraud_rate_percent": round(fraud_rate_pct, 4),
        "imbalance_ratio_legit_to_fraud": round(legitimate_count / fraud_count, 2),
        "time_min_seconds": float(df["Time"].min()),
        "time_max_seconds": float(df["Time"].max()),
        "amount_min": float(df["Amount"].min()),
        "amount_median": float(df["Amount"].median()),
        "amount_mean": round(float(df["Amount"].mean()), 4),
        "amount_max": float(df["Amount"].max()),
    }


def load_raw_dataset(csv_path: Path = Path("data/raw/creditcard.csv")) -> pd.DataFrame:
    """Load the verified local CSV dataset from data/raw/."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Run scripts/acquire_data.py first."
        )
    df = pd.read_csv(csv_path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns in {csv_path}: {list(df.columns)}")
    return df
