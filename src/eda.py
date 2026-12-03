"""Stage 3 Exploratory Data Analysis (EDA) helpers and plotting utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

# Ensure headless rendering and writable cache directory in restricted environments
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core EDA statistics for the raw credit card dataset."""
    feature_cols = [c for c in df.columns if c != "Class"]

    missing_per_col = df.isna().sum()
    cols_with_missing = {
        col: int(cnt) for col, cnt in missing_per_col.items() if cnt > 0
    }

    dup_mask = df.duplicated(keep="first")
    dup_df = df.loc[dup_mask]
    feature_dup_mask = df.duplicated(subset=feature_cols, keep=False)
    conflicting_groups = (
        df.loc[feature_dup_mask]
        .groupby(feature_cols, sort=False)["Class"]
        .nunique()
    )
    conflicting_feature_groups = int((conflicting_groups > 1).sum())

    class_counts = df["Class"].value_counts().sort_index()
    legit_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))

    amount_stats: dict[str, dict[str, float]] = {}
    for label, name in [(0, "legitimate"), (1, "fraudulent")]:
        subset = df.loc[df["Class"] == label, "Amount"]
        amount_stats[name] = {
            "count": int(len(subset)),
            "min": float(subset.min()),
            "q25": float(subset.quantile(0.25)),
            "median": float(subset.median()),
            "mean": round(float(subset.mean()), 4),
            "q75": float(subset.quantile(0.75)),
            "q95": round(float(subset.quantile(0.95)), 4),
            "max": float(subset.max()),
            "skewness": round(float(subset.skew()), 4),
        }

    # Check chronological ordering and fraud rate by 12-hour window
    is_time_monotonic = bool(df["Time"].is_monotonic_increasing)
    hours = df["Time"] / 3600.0
    bins = [0, 12, 24, 36, 48.5]
    hour_buckets = pd.cut(hours, bins=bins, include_lowest=True)
    window_stats = []
    for interval, grp in df.groupby(hour_buckets, observed=False):
        n_total = int(len(grp))
        n_fraud = int(grp["Class"].sum())
        window_stats.append(
            {
                "window_hours": str(interval),
                "transactions": n_total,
                "fraud_count": n_fraud,
                "fraud_rate_percent": round((n_fraud / n_total) * 100.0, 4) if n_total else 0.0,
            }
        )

    correlations = df.corr(numeric_only=True)["Class"].drop("Class")
    top_abs_corr = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )

    return {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "missing_values_total": int(missing_per_col.sum()),
        "columns_with_missing": cols_with_missing,
        "duplicates": {
            "exact_duplicate_rows": int(dup_mask.sum()),
            "duplicate_legitimate_rows": int((dup_df["Class"] == 0).sum()),
            "duplicate_fraud_rows": int((dup_df["Class"] == 1).sum()),
            "conflicting_label_feature_groups": conflicting_feature_groups,
        },
        "class_distribution": {
            "legitimate_count": legit_count,
            "fraud_count": fraud_count,
            "fraud_rate_percent": round((fraud_count / len(df)) * 100.0, 4),
        },
        "amount_stats_by_class": amount_stats,
        "time_analysis": {
            "is_monotonic_increasing": is_time_monotonic,
            "duration_hours": round(float(df["Time"].max() / 3600.0), 2),
            "windows_12h": window_stats,
        },
        "top_correlations_with_class": [
            {"feature": feat, "pearson_r": round(float(val), 4)}
            for feat, val in top_abs_corr.head(12).items()
        ],
    }


def generate_eda_plots(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate and save Stage 3 EDA plots to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    # 1. Class imbalance plot (linear + log scale)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = df["Class"].value_counts().sort_index()
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    colors = ["#2b7bba", "#d94e4e"]

    for ax, log_scale, title in [
        (axes[0], False, "Class Counts (Linear Scale)"),
        (axes[1], True, "Class Counts (Log Scale)"),
    ]:
        bars = ax.bar(labels, counts.values, color=colors, width=0.55)
        if log_scale:
            ax.set_yscale("log")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Number of Transactions")
        for bar, cnt in zip(bars, counts.values):
            pct = (cnt / len(df)) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * (1.05 if not log_scale else 1.15),
                f"{cnt:,}\n({pct:.3f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    axes[0].set_ylim(0, counts.max() * 1.18)
    axes[1].set_ylim(100, counts.max() * 3.0)
    fig.suptitle("FraudGuard EDA: Severe Class Imbalance", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = output_dir / "01_class_imbalance.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Transaction Amount distribution (raw clipped vs log1p)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    legit_amt = df.loc[df["Class"] == 0, "Amount"]
    fraud_amt = df.loc[df["Class"] == 1, "Amount"]
    p99 = float(df["Amount"].quantile(0.99))

    sns.histplot(
        legit_amt.clip(upper=p99),
        bins=50,
        stat="density",
        color="#2b7bba",
        alpha=0.45,
        label="Legitimate (0)",
        ax=axes[0],
    )
    sns.histplot(
        fraud_amt.clip(upper=p99),
        bins=50,
        stat="density",
        color="#d94e4e",
        alpha=0.55,
        label="Fraudulent (1)",
        ax=axes[0],
    )
    axes[0].set_title(f"Amount Distribution (Clipped at 99th pct: {p99:.0f})", fontweight="bold")
    axes[0].set_xlabel("Amount")
    axes[0].legend()

    sns.kdeplot(np.log1p(legit_amt), color="#2b7bba", fill=True, alpha=0.3, label="Legitimate (0)", ax=axes[1])
    sns.kdeplot(np.log1p(fraud_amt), color="#d94e4e", fill=True, alpha=0.35, label="Fraudulent (1)", ax=axes[1])
    axes[1].set_title("Log-Transformed Amount: log1p(Amount)", fontweight="bold")
    axes[1].set_xlabel("log(1 + Amount)")
    axes[1].legend()

    fig.suptitle("FraudGuard EDA: Transaction Amount Skewness & Class Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p2 = output_dir / "02_amount_distribution.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Time distribution across 48 hours
    fig, ax = plt.subplots(figsize=(11, 4.5))
    hours_legit = df.loc[df["Class"] == 0, "Time"] / 3600.0
    hours_fraud = df.loc[df["Class"] == 1, "Time"] / 3600.0
    sns.kdeplot(hours_legit, color="#2b7bba", fill=True, alpha=0.25, label="Legitimate (0)", ax=ax)
    sns.kdeplot(hours_fraud, color="#d94e4e", fill=True, alpha=0.30, label="Fraudulent (1)", ax=ax)
    ax.set_title("Transaction Density Over Elapsed Time (Hours 0–48)", fontweight="bold")
    ax.set_xlabel("Elapsed Time (Hours)")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 48.5)
    ax.legend()
    fig.tight_layout()
    p3 = output_dir / "03_time_patterns.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Top correlations bar chart + correlation heatmap
    corr_with_class = df.corr(numeric_only=True)["Class"].drop("Class")
    top_features = corr_with_class.abs().sort_values(ascending=False).head(10).index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    top_signed = corr_with_class[top_features].sort_values()
    bar_colors = ["#d94e4e" if v < 0 else "#2b7bba" for v in top_signed.values]
    axes[0].barh(top_signed.index, top_signed.values, color=bar_colors)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title("Top 10 Features Correlated with Class", fontweight="bold")
    axes[0].set_xlabel("Pearson Correlation with Class")

    heat_cols = top_features[:8] + ["Amount", "Class"]
    sns.heatmap(
        df[heat_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=axes[1],
    )
    axes[1].set_title("Correlation Matrix (Top Features + Amount + Class)", fontweight="bold")

    fig.suptitle("FraudGuard EDA: Feature Correlations", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p4 = output_dir / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Distribution of top 6 predictive PCA features by Class
    top_6 = top_features[:6]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, top_6):
        legit_vals = df.loc[df["Class"] == 0, col]
        fraud_vals = df.loc[df["Class"] == 1, col]
        sns.kdeplot(legit_vals, color="#2b7bba", fill=True, alpha=0.25, label="Legitimate", ax=ax)
        sns.kdeplot(fraud_vals, color="#d94e4e", fill=True, alpha=0.30, label="Fraudulent", ax=ax)
        low, high = df[col].quantile(0.005), df[col].quantile(0.995)
        ax.set_xlim(min(low, fraud_vals.quantile(0.02)), max(high, fraud_vals.quantile(0.98)))
        ax.set_title(f"{col} (r = {corr_with_class[col]:+.3f})", fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("FraudGuard EDA: Top 6 Discriminative Feature Distributions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p5 = output_dir / "05_feature_distributions.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths
