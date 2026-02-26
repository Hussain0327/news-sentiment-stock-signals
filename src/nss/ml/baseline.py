"""Scikit-learn baseline models: Logistic Regression and Gradient-Boosted Trees."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import structlog
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from nss.config import get_yaml_config
from nss.ml.registry import save_model_run
from nss.ml.target import FEATURE_COLUMNS, load_feature_matrix
from nss.ml.walk_forward import WalkForwardSplit, generate_walk_forward_splits, split_data

logger = structlog.get_logger(__name__)

ARTIFACTS_DIR = (Path(__file__).parent.parent.parent.parent / "artifacts" / "models").resolve()


def build_logistic_pipeline(config: dict) -> Pipeline:
    """Build a logistic regression pipeline."""
    lr_config = config.get("logistic_regression", {})
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=lr_config.get("max_iter", 1000),
            class_weight="balanced",
            random_state=42,
        )),
    ])


def build_gbt_pipeline(config: dict) -> Pipeline:
    """Build a gradient-boosted tree pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            random_state=42,
        )),
    ])


def get_lr_param_grid(config: dict) -> dict:
    """Hyperparameter grid for logistic regression."""
    lr_config = config.get("logistic_regression", {})
    return {
        "clf__C": lr_config.get("C_range", [0.001, 0.01, 0.1, 1.0, 10.0]),
    }


def get_gbt_param_grid(config: dict) -> dict:
    """Hyperparameter grid for GBT."""
    gbt_config = config.get("gradient_boosting", {})
    return {
        "clf__n_estimators": gbt_config.get("n_estimators_range", [100, 200, 500]),
        "clf__max_depth": gbt_config.get("max_depth_range", [3, 5, 7]),
        "clf__learning_rate": gbt_config.get("learning_rate_range", [0.01, 0.05, 0.1]),
        "clf__subsample": [gbt_config.get("subsample", 0.8)],
    }


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute classification metrics."""
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4) if len(set(y_true)) > 1 else None,
    }


def train_baseline(
    session: Session,
    model_type: str = "logistic_regression",
) -> list[dict]:
    """Train a baseline model using walk-forward validation.

    Args:
        session: Database session.
        model_type: 'logistic_regression' or 'gradient_boosting'.

    Returns:
        List of per-fold results with metrics.
    """
    config = get_yaml_config().get("ml", {})
    X, y, meta = load_feature_matrix(session)

    if X.empty:
        logger.error("no_feature_data")
        return []

    splits = generate_walk_forward_splits(meta["trade_date"])
    if not splits:
        logger.error("no_walk_forward_splits")
        return []

    results = []
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for split in splits:
        (X_train, y_train, _meta_train,
         X_val, y_val, _meta_val,
         X_test, y_test, meta_test) = split_data(X, y, meta, split)

        if len(X_train) == 0 or len(X_val) == 0:
            continue

        # Build pipeline and param grid
        if model_type == "logistic_regression":
            pipeline = build_logistic_pipeline(config)
            param_grid = get_lr_param_grid(config)
        else:
            pipeline = build_gbt_pipeline(config)
            param_grid = get_gbt_param_grid(config)

        # Hyperparameter search on training data
        # Calculate total grid size for n_iter
        grid_size = 1
        for v in param_grid.values():
            grid_size *= len(v) if isinstance(v, list) else 1
        search = RandomizedSearchCV(
            pipeline,
            param_grid,
            n_iter=min(10, grid_size),
            scoring="roc_auc",
            cv=TimeSeriesSplit(n_splits=3),
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        # Evaluate on validation
        val_pred = best_model.predict(X_val)
        val_prob = best_model.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_model(y_val.values, val_pred, val_prob)

        # Evaluate on test
        test_metrics = {}
        if len(X_test) > 0:
            test_pred = best_model.predict(X_test)
            test_prob = best_model.predict_proba(X_test)[:, 1]
            test_metrics = evaluate_model(y_test.values, test_pred, test_prob)

        # Save model artifact
        version = f"{model_type}_fold{split.fold}"
        artifact_path = ARTIFACTS_DIR / f"{version}.joblib"
        joblib.dump(best_model, artifact_path)

        # Save to database
        all_metrics = {
            "val": val_metrics,
            "test": test_metrics,
            "best_params": search.best_params_,
        }
        save_model_run(
            session=session,
            model_type=model_type,
            version=version,
            split=split,
            hyperparameters=search.best_params_,
            metrics=all_metrics,
            artifact_path=str(artifact_path),
        )

        results.append({
            "fold": split.fold,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        })

        logger.info(
            "baseline_fold_complete",
            model=model_type,
            fold=split.fold,
            val_accuracy=val_metrics["accuracy"],
            val_auc=val_metrics.get("roc_auc"),
            test_accuracy=test_metrics.get("accuracy"),
        )

    session.commit()
    return results
