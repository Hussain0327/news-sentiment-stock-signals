"""Generate trading signals from model predictions."""

from __future__ import annotations

from datetime import date

import pandas as pd
import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from nss.config import get_yaml_config
from nss.ml.loader import load_model, predict_batch
from nss.ml.target import FEATURE_COLUMNS
from nss.models.core import Sp500Constituent
from nss.models.features import FeatureRow
from nss.models.ml import Prediction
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
    try:
        model, active_model = load_model(session)
    except (ValueError, FileNotFoundError) as e:
        logger.error("model_load_failed", error=str(e))
        return []

    # Load features for prediction
    predictions = _predict_with_model(session, model, active_model, trade_date)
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
        if abs(pred["probability"] - 0.5) < (min_confidence - 0.5):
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
    model: object,
    model_run: object,
    trade_date: date,
) -> list[dict]:
    """Run predictions using the specified model."""
    stmt = select(FeatureRow).where(FeatureRow.trade_date == trade_date)
    rows = session.execute(stmt).scalars().all()

    if not rows:
        logger.warning("no_features_for_date", date=str(trade_date))
        return []

    feature_records = []
    for r in rows:
        record = {"ticker": r.ticker, "trade_date": r.trade_date}
        for col in FEATURE_COLUMNS:
            record[col] = getattr(r, col, 0) or 0
        feature_records.append(record)

    feature_df = pd.DataFrame(feature_records)
    preds_df = predict_batch(model, feature_df, model_run, session)

    predictions = []
    for _, row in preds_df.iterrows():
        predictions.append({
            "ticker": row["ticker"],
            "probability": float(row["predicted_probability"]),
        })

    return predictions


def _get_sector_map(session: Session) -> dict[str, str]:
    """Load ticker -> sector mapping."""
    stmt = select(
        Sp500Constituent.ticker, Sp500Constituent.sector
    ).where(Sp500Constituent.valid_to.is_(None))
    result = session.execute(stmt).all()
    return {r[0]: r[1] or "Unknown" for r in result}
