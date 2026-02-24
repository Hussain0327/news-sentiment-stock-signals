"""Model registry — track training runs and manage model promotion."""

from __future__ import annotations

from datetime import date

import structlog
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from nss.ml.walk_forward import WalkForwardSplit
from nss.models.ml import ModelRun

logger = structlog.get_logger(__name__)


def save_model_run(
    session: Session,
    model_type: str,
    version: str,
    split: WalkForwardSplit,
    hyperparameters: dict,
    metrics: dict,
    artifact_path: str,
) -> ModelRun:
    """Save a model training run to the registry."""
    run = ModelRun(
        model_type=model_type,
        model_version=version,
        train_start=split.train_start,
        train_end=split.train_end,
        val_start=split.val_start,
        val_end=split.val_end,
        test_start=split.test_start,
        test_end=split.test_end,
        hyperparameters=hyperparameters,
        metrics=metrics,
        artifact_path=artifact_path,
        is_active=False,
    )
    session.add(run)
    session.flush()
    logger.info("model_run_saved", id=run.id, model_type=model_type, version=version)
    return run


def promote_model(session: Session, model_run_id: int) -> None:
    """Promote a model to active status, deactivating others of the same type."""
    run = session.get(ModelRun, model_run_id)
    if not run:
        raise ValueError(f"Model run {model_run_id} not found")

    # Deactivate all models of the same type
    session.execute(
        update(ModelRun)
        .where(ModelRun.model_type == run.model_type, ModelRun.is_active.is_(True))
        .values(is_active=False)
    )

    # Activate the selected model
    run.is_active = True
    session.commit()
    logger.info("model_promoted", id=model_run_id, model_type=run.model_type)


def get_active_model(session: Session, model_type: str | None = None) -> ModelRun | None:
    """Get the currently active model, optionally filtered by type."""
    stmt = select(ModelRun).where(ModelRun.is_active.is_(True))
    if model_type:
        stmt = stmt.where(ModelRun.model_type == model_type)
    stmt = stmt.order_by(ModelRun.created_at.desc()).limit(1)
    return session.execute(stmt).scalar_one_or_none()


def get_best_model(session: Session) -> ModelRun | None:
    """Get the best model across all types by validation ROC-AUC."""
    stmt = select(ModelRun).order_by(ModelRun.created_at.desc())
    runs = session.execute(stmt).scalars().all()

    if not runs:
        return None

    best_run = None
    best_auc = -1.0

    for run in runs:
        if run.metrics and "val" in run.metrics:
            auc = run.metrics["val"].get("roc_auc", 0)
            if auc and auc > best_auc:
                best_auc = auc
                best_run = run

    return best_run
