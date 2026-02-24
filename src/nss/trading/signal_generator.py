"""Generate trading signals from model predictions."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import structlog
import torch
from sqlalchemy import select
from sqlalchemy.orm import Session

from nss.config import get_yaml_config
from nss.ml.registry import get_active_model
from nss.ml.sequence_model import build_model
from nss.ml.target import FEATURE_COLUMNS
from nss.models.core import Sp500Constituent
from nss.models.features import FeatureRow
from nss.models.ml import ModelRun, Prediction
from nss.models.trading import Signal

logger = structlog.get_logger(__name__)


def generate_signals(
    session: Session,
    trade_date: date | None = None,
) -> list[Signal]:
    """Generate trading signals using the active model.

    Args:
        session: Database session.
        trade_date: Date to generate signals for (defaults to today).

    Returns:
        List of Signal objects persisted to database.
    """
    config = get_yaml_config().get("trading", {})
    min_confidence = config.get("min_confidence", 0.55)
    max_position_pct = config.get("max_position_pct", 0.02)
    max_exposure_pct = config.get("max_exposure_pct", 0.80)
    max_sector_pct = config.get("max_sector_pct", 0.20)

    if trade_date is None:
        trade_date = date.today()

    # Get active model
    active_model = get_active_model(session)
    if active_model is None:
        logger.error("no_active_model")
        return []

    # Load features for prediction
    predictions = _predict_with_model(session, active_model, trade_date)
    if not predictions:
        logger.warning("no_predictions_generated")
        return []

    # Load sector info for concentration limits
    sector_map = _get_sector_map(session)

    # Filter by confidence and apply risk limits
    signals = []
    sector_exposure: dict[str, float] = {}
    total_exposure = 0.0

    # Sort by confidence (highest first)
    predictions.sort(key=lambda p: abs(p["probability"] - 0.5), reverse=True)

    for pred in predictions:
        confidence = abs(pred["probability"] - 0.5) * 2  # Scale to 0-1
        if confidence < min_confidence - 0.5:
            continue

        ticker = pred["ticker"]
        direction = 1 if pred["probability"] > 0.5 else -1
        weight = max_position_pct

        # Check total exposure
        if total_exposure + weight > max_exposure_pct:
            break

        # Check sector concentration
        sector = sector_map.get(ticker, "Unknown")
        current_sector = sector_exposure.get(sector, 0.0)
        if current_sector + weight > max_sector_pct:
            continue

        # Store prediction
        prediction = Prediction(
            model_run_id=active_model.id,
            ticker=ticker,
            trade_date=trade_date,
            predicted_direction=1 if direction == 1 else 0,
            predicted_probability=pred["probability"],
        )
        session.add(prediction)

        # Create signal
        signal = Signal(
            trade_date=trade_date,
            ticker=ticker,
            direction=direction,
            confidence=pred["probability"],
            target_weight=weight * direction,
            model_run_id=active_model.id,
        )
        session.add(signal)
        signals.append(signal)

        total_exposure += weight
        sector_exposure[sector] = current_sector + weight

    session.commit()
    logger.info(
        "signals_generated",
        count=len(signals),
        total_exposure=round(total_exposure, 3),
        trade_date=str(trade_date),
    )
    return signals


def _predict_with_model(
    session: Session,
    model_run: ModelRun,
    trade_date: date,
) -> list[dict]:
    """Run predictions using the specified model."""
    # Load today's features
    stmt = select(FeatureRow).where(FeatureRow.trade_date == trade_date)
    rows = session.execute(stmt).scalars().all()

    if not rows:
        logger.warning("no_features_for_date", date=str(trade_date))
        return []

    feature_records = []
    for r in rows:
        record = {"ticker": r.ticker}
        for col in FEATURE_COLUMNS:
            record[col] = getattr(r, col, 0) or 0
        feature_records.append(record)

    df = pd.DataFrame(feature_records)
    X = df[FEATURE_COLUMNS].fillna(0)

    model_type = model_run.model_type
    artifact_path = model_run.artifact_path

    if model_type in ("logistic_regression", "gradient_boosting"):
        # sklearn model
        model = joblib.load(artifact_path)
        probs = model.predict_proba(X)[:, 1]
    elif model_type in ("lstm", "transformer"):
        # PyTorch model
        config = get_yaml_config().get("ml", {})
        net = build_model(model_type, config)
        net.load_state_dict(torch.load(artifact_path, weights_only=True))

        seq_length = config.get(model_type, {}).get("sequence_length", 20)
        # For single-day prediction, load the last seq_length days per ticker
        probs = np.full(len(df), 0.5)
        for i, row_data in df.iterrows():
            ticker = row_data["ticker"]
            hist_stmt = (
                select(FeatureRow)
                .where(
                    FeatureRow.ticker == ticker,
                    FeatureRow.trade_date <= trade_date,
                )
                .order_by(FeatureRow.trade_date.desc())
                .limit(seq_length)
            )
            hist_rows = session.execute(hist_stmt).scalars().all()
            if len(hist_rows) < seq_length:
                continue

            hist_features = []
            for hr in reversed(hist_rows):
                feat = [getattr(hr, col, 0) or 0 for col in FEATURE_COLUMNS]
                hist_features.append(feat)

            x_tensor = torch.tensor([hist_features], dtype=torch.float32)
            with torch.no_grad():
                logit = net(x_tensor)
                prob = torch.sigmoid(logit).item()
            probs[i] = prob
    else:
        logger.error("unknown_model_type", model_type=model_type)
        return []

    predictions = []
    for i, row_data in df.iterrows():
        predictions.append({
            "ticker": row_data["ticker"],
            "probability": float(probs[i]),
        })

    return predictions


def _get_sector_map(session: Session) -> dict[str, str]:
    """Load ticker -> sector mapping."""
    stmt = select(
        Sp500Constituent.ticker, Sp500Constituent.sector
    ).where(Sp500Constituent.valid_to.is_(None))
    result = session.execute(stmt).all()
    return {r[0]: r[1] or "Unknown" for r in result}
