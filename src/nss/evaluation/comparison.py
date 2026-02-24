"""Model comparison and auto-promotion of best model."""

from __future__ import annotations

import pandas as pd
import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from nss.evaluation.backtester import BacktestConfig, run_backtest
from nss.ml.registry import get_best_model, promote_model
from nss.models.ml import ModelRun

logger = structlog.get_logger(__name__)


def compare_models(session: Session) -> pd.DataFrame:
    """Compare all trained models by their validation and test metrics.

    Returns a DataFrame with one row per model run.
    """
    stmt = select(ModelRun).order_by(ModelRun.created_at.desc())
    runs = session.execute(stmt).scalars().all()

    records = []
    for run in runs:
        record = {
            "id": run.id,
            "model_type": run.model_type,
            "version": run.model_version,
            "is_active": run.is_active,
            "train_period": f"{run.train_start} -> {run.train_end}",
            "created_at": run.created_at,
        }

        if run.metrics:
            for split_name in ["val", "test"]:
                split_metrics = run.metrics.get(split_name, {})
                for metric_name, value in split_metrics.items():
                    record[f"{split_name}_{metric_name}"] = value

        records.append(record)

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("val_roc_auc", ascending=False, na_position="last")

    return df


def auto_promote_best(session: Session) -> int | None:
    """Find and promote the best model based on validation AUC.

    Returns the ID of the promoted model, or None.
    """
    best = get_best_model(session)
    if best is None:
        logger.warning("no_models_to_promote")
        return None

    promote_model(session, best.id)
    logger.info(
        "auto_promoted_model",
        id=best.id,
        model_type=best.model_type,
        val_auc=best.metrics.get("val", {}).get("roc_auc") if best.metrics else None,
    )
    return best.id
