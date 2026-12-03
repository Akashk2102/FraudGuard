"""Stage 9 script: compare unweighted, class-weighted, SMOTE, and RUS inside CV folds & Val."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.cleaning import TARGET_COLUMN  # noqa: E402
from src.evaluation import benchmark_pipeline  # noqa: E402
from src.features import RAW_FEATURE_COLUMNS  # noqa: E402
from src.imbalance import RANDOM_SEED, build_imbalance_experiments  # noqa: E402
from src.splitting import load_splits  # noqa: E402


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, _ = load_splits(processed_dir)
    X_train = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_val = val_df[RAW_FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    n_fraud = int((y_train == 1).sum())
    n_legit = int((y_train == 0).sum())
    train_pos_weight = n_legit / n_fraud

    experiments = build_imbalance_experiments(train_pos_weight=train_pos_weight)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

    results = []
    rows = []
    for name, pipe in experiments.items():
        print(f"Running 3-fold leak-free CV + Val evaluation for {name}...")
        cv_scores = cross_val_score(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )
        bench = benchmark_pipeline(name, pipe, X_train, y_train, X_val, y_val, threshold=0.5)
        bench["cv_pr_auc_mean"] = round(float(np.mean(cv_scores)), 4)
        bench["cv_pr_auc_std"] = round(float(np.std(cv_scores)), 4)
        results.append(bench)

        model_family, strategy = name.split("__", 1)
        tm = bench["train_metrics"]
        vm = bench["val_metrics"]
        rows.append(
            {
                "experiment": name,
                "model": model_family,
                "strategy": strategy,
                "cv_pr_auc_mean": bench["cv_pr_auc_mean"],
                "cv_pr_auc_std": bench["cv_pr_auc_std"],
                "train_pr_auc": tm["pr_auc"],
                "val_pr_auc": vm["pr_auc"],
                "val_roc_auc": vm["roc_auc"],
                "val_recall_0_1pct_fpr": vm["recall_at_0_1pct_fpr"],
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "train_time_s": bench["train_time_seconds"],
            }
        )

    df_summary = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    csv_path = artifacts_dir / "imbalance_comparison_stage9.csv"
    json_path = artifacts_dir / "imbalance_comparison_stage9.json"
    df_summary.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Grouped bar chart comparing strategies for LogReg vs XGBoost
    fig, ax = plt.subplots(figsize=(10, 5))
    strategies = ["unweighted", "class_weighted", "smote_0.1", "rus_0.1"]
    x = np.arange(len(strategies))
    width = 0.35

    logreg_vals = [
        float(df_summary.loc[(df_summary["model"] == "logreg") & (df_summary["strategy"] == s), "val_pr_auc"].iloc[0])
        for s in strategies
    ]
    xgb_vals = [
        float(df_summary.loc[(df_summary["model"] == "xgboost") & (df_summary["strategy"] == s), "val_pr_auc"].iloc[0])
        for s in strategies
    ]

    b1 = ax.bar(x - width / 2, logreg_vals, width, label="Logistic Regression", color="#2b7bba")
    b2 = ax.bar(x + width / 2, xgb_vals, width, label="XGBoost", color="#e07b39")

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(["Unweighted", "Class Weighted", "SMOTE (0.1)", "Under-Sample (0.1)"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Validation PR-AUC")
    ax.set_title("FraudGuard Stage 9: Imbalance Handling Strategies (Validation PR-AUC)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    chart_path = artifacts_dir / "stage9_imbalance_comparison.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print("\n=== STAGE 9 IMBALANCE HANDLING COMPARISON (sorted by Val PR-AUC) ===")
    print(df_summary.to_string(index=False))
    print(f"\nSaved CSV   : {csv_path}")
    print(f"Saved JSON  : {json_path}")
    print(f"Saved Chart : {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
