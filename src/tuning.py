"""Stage 10 Hyperparameter Tuning for Logistic Regression, Random Forest, and XGBoost."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessing_steps

RANDOM_SEED = 42


def build_tuning_searches(
    train_pos_weight: float,
    random_state: int = RANDOM_SEED,
) -> dict[str, GridSearchCV | RandomizedSearchCV]:
    """Create reproducible CV search objects with preprocessing inside each fold."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    logreg_pipe = Pipeline(
        steps=build_preprocessing_steps()
        + [("classifier", LogisticRegression(max_iter=1000, random_state=random_state))]
    )
    logreg_search = GridSearchCV(
        estimator=logreg_pipe,
        param_grid={
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
    )

    rf_pipe = Pipeline(
        steps=build_preprocessing_steps()
        + [("classifier", RandomForestClassifier(n_jobs=-1, random_state=random_state))]
    )
    rf_search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions={
            "classifier__n_estimators": [150, 250],
            "classifier__max_depth": [8, 12, 16],
            "classifier__min_samples_leaf": [2, 5, 10],
            "classifier__max_features": ["sqrt", 0.3],
            "classifier__class_weight": ["balanced_subsample", None],
        },
        n_iter=6,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        random_state=random_state,
        refit=True,
    )

    xgb_pipe = Pipeline(
        steps=build_preprocessing_steps()
        + [
            (
                "classifier",
                XGBClassifier(
                    eval_metric="aucpr",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            )
        ]
    )
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions={
            "classifier__n_estimators": [200, 350, 500],
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
            "classifier__min_child_weight": [1, 3, 5, 10],
            "classifier__subsample": [0.75, 0.85, 1.0],
            "classifier__colsample_bytree": [0.75, 0.85, 1.0],
            "classifier__reg_lambda": [1.0, 2.0, 5.0, 10.0],
            "classifier__scale_pos_weight": [1.0, 10.0, 50.0, round(train_pos_weight, 2)],
        },
        n_iter=12,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        random_state=random_state,
        refit=True,
    )

    return {
        "logistic_regression_tuned": logreg_search,
        "random_forest_tuned": rf_search,
        "xgboost_tuned": xgb_search,
    }


def strip_classifier_prefix(params: dict[str, Any]) -> dict[str, Any]:
    """Remove Pipeline's `classifier__` prefix for clean reporting."""
    return {k.removeprefix("classifier__"): v for k, v in params.items()}
