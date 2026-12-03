"""Stage 9 Imbalance Handling helpers using imblearn.pipeline.Pipeline (zero fold leakage)."""

from __future__ import annotations

from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.features import build_preprocessing_steps

RANDOM_SEED = 42


def build_imbalance_experiments(
    train_pos_weight: float,
    random_state: int = RANDOM_SEED,
) -> dict[str, ImbPipeline]:
    """Build (model x imbalance_strategy) pipelines where resampling runs ONLY in fit."""
    experiments: dict[str, ImbPipeline] = {}

    for model_key in ["logreg", "xgboost"]:
        for strategy in ["unweighted", "class_weighted", "smote_0.1", "rus_0.1"]:
            steps: list[tuple[str, Any]] = build_preprocessing_steps()

            if strategy == "smote_0.1":
                steps.append(
                    (
                        "sampler",
                        SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=random_state),
                    )
                )
            elif strategy == "rus_0.1":
                steps.append(
                    (
                        "sampler",
                        RandomUnderSampler(sampling_strategy=0.1, random_state=random_state),
                    )
                )

            if model_key == "logreg":
                cw = "balanced" if strategy == "class_weighted" else None
                clf = LogisticRegression(
                    max_iter=1000,
                    class_weight=cw,
                    random_state=random_state,
                )
            else:
                spw = train_pos_weight if strategy == "class_weighted" else 1.0
                clf = XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    min_child_weight=5,
                    scale_pos_weight=spw,
                    eval_metric="aucpr",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=random_state,
                )

            steps.append(("classifier", clf))
            experiments[f"{model_key}__{strategy}"] = ImbPipeline(steps=steps)

    return experiments
