"""Model ensemble — combine predictions from multiple model types."""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog
from sqlalchemy.orm import Session

from nss.ml.loader import load_model, predict_batch
from nss.ml.target import FEATURE_COLUMNS

logger = structlog.get_logger(__name__)

MODEL_TYPES = ["logistic_regression", "gradient_boosting", "lstm", "transformer"]


def ensemble_predict(
    session: Session,
    feature_df: pd.DataFrame,
    method: str = "mean",
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Generate ensemble predictions by combining all available models.

    Args:
        session: Database session.
        feature_df: DataFrame with FEATURE_COLUMNS + 'ticker' + 'trade_date'.
        method: Aggregation method — 'mean', 'weighted', or 'rank'.
        weights: Per-model-type weights for 'weighted' method.

    Returns:
        DataFrame with [ticker, predicted_direction, predicted_probability,
                        model_contributions].
    """
    all_probs: dict[str, np.ndarray] = {}

    for model_type in MODEL_TYPES:
        try:
            model, model_run = load_model(session, model_type=model_type)
            preds = predict_batch(model, feature_df, model_run, session)
            all_probs[model_type] = preds["predicted_probability"].values
            logger.info(
                "ensemble_model_loaded",
                model_type=model_type,
                mean_prob=round(float(preds["predicted_probability"].mean()), 4),
            )
        except (ValueError, FileNotFoundError):
            logger.warning("ensemble_model_missing", model_type=model_type)

    if not all_probs:
        raise ValueError("No models available for ensemble prediction")

    tickers = feature_df["ticker"].values

    if method == "rank":
        ensemble_prob = _rank_average(all_probs)
    elif method == "weighted" and weights:
        ensemble_prob = _weighted_average(all_probs, weights)
    else:
        # Simple mean of available model probabilities
        prob_matrix = np.column_stack(list(all_probs.values()))
        ensemble_prob = prob_matrix.mean(axis=1)

    results = pd.DataFrame({
        "ticker": tickers,
        "predicted_direction": (ensemble_prob >= 0.5).astype(int),
        "predicted_probability": ensemble_prob,
        "n_models": len(all_probs),
        "model_agreement": _compute_agreement(all_probs),
    })

    # Add individual model probabilities
    for model_type, probs in all_probs.items():
        results[f"prob_{model_type}"] = probs

    logger.info(
        "ensemble_prediction_complete",
        n_models=len(all_probs),
        method=method,
        mean_agreement=round(float(results["model_agreement"].mean()), 4),
    )

    return results


def _rank_average(all_probs: dict[str, np.ndarray]) -> np.ndarray:
    """Rank-based averaging — rank each model's predictions, then average ranks."""
    from scipy.stats import rankdata

    n = len(next(iter(all_probs.values())))
    rank_sum = np.zeros(n)

    for probs in all_probs.values():
        ranks = rankdata(probs) / n  # Normalize to [0, 1]
        rank_sum += ranks

    return rank_sum / len(all_probs)


def _weighted_average(
    all_probs: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Weighted average of model probabilities."""
    total_weight = 0.0
    weighted_sum = np.zeros(len(next(iter(all_probs.values()))))

    for model_type, probs in all_probs.items():
        w = weights.get(model_type, 1.0)
        weighted_sum += probs * w
        total_weight += w

    return weighted_sum / total_weight if total_weight > 0 else weighted_sum


def _compute_agreement(all_probs: dict[str, np.ndarray]) -> np.ndarray:
    """Compute fraction of models that agree on direction."""
    if len(all_probs) <= 1:
        return np.ones(len(next(iter(all_probs.values()))))

    directions = np.column_stack([
        (probs >= 0.5).astype(int) for probs in all_probs.values()
    ])
    # Agreement = max(fraction_long, fraction_short)
    frac_long = directions.mean(axis=1)
    return np.maximum(frac_long, 1 - frac_long)


def compute_ensemble_weights_from_history(
    session: Session,
) -> dict[str, float]:
    """Compute optimal ensemble weights from historical test AUC.

    Weights are proportional to each model type's mean test AUC
    across walk-forward folds.
    """
    from sqlalchemy import select
    from nss.models.ml import ModelRun

    stmt = select(ModelRun).order_by(ModelRun.created_at.desc())
    runs = session.execute(stmt).scalars().all()

    type_aucs: dict[str, list[float]] = {}
    for run in runs:
        if not run.metrics:
            continue
        auc = None
        if "test" in run.metrics:
            auc = run.metrics["test"].get("roc_auc")
        if auc is None and "val" in run.metrics:
            auc = run.metrics["val"].get("roc_auc")
        if auc is not None:
            type_aucs.setdefault(run.model_type, []).append(auc)

    if not type_aucs:
        return {mt: 1.0 for mt in MODEL_TYPES}

    # Weight proportional to mean AUC above 0.5 (random)
    weights = {}
    for model_type, aucs in type_aucs.items():
        mean_auc = np.mean(aucs)
        weights[model_type] = max(mean_auc - 0.5, 0.01)

    # Normalize
    total = sum(weights.values())
    weights = {k: round(v / total, 4) for k, v in weights.items()}

    logger.info("ensemble_weights_computed", weights=weights)
    return weights
