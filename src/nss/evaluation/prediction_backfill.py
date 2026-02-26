"""Backfill actual outcomes into the predictions table."""

from __future__ import annotations

from datetime import date

import structlog
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from nss.models.core import DailyPrice
from nss.models.ml import Prediction

logger = structlog.get_logger(__name__)


def backfill_prediction_outcomes(session: Session) -> int:
    """Backfill actual_direction and actual_return for predictions missing outcomes.

    Joins predictions with next-day price data to compute actual outcomes.
    Only backfills predictions where actual_direction is NULL and the
    next trading day's price data is available.

    Returns:
        Number of predictions updated.
    """
    # Find predictions missing actuals
    stmt = (
        select(Prediction)
        .where(Prediction.actual_direction.is_(None))
        .order_by(Prediction.trade_date)
    )
    pending = session.execute(stmt).scalars().all()

    if not pending:
        logger.info("no_predictions_to_backfill")
        return 0

    # Gather all unique (ticker, trade_date) pairs
    ticker_dates = {(p.ticker, p.trade_date) for p in pending}
    tickers = list({td[0] for td in ticker_dates})

    # Load price data for all relevant tickers
    price_stmt = (
        select(DailyPrice.ticker, DailyPrice.trade_date, DailyPrice.daily_return)
        .where(DailyPrice.ticker.in_(tickers))
        .order_by(DailyPrice.ticker, DailyPrice.trade_date)
    )
    price_rows = session.execute(price_stmt).all()

    # Build lookup: (ticker, trade_date) -> next_day_return
    from collections import defaultdict

    ticker_dates_sorted: dict[str, list[tuple[date, float | None]]] = defaultdict(list)
    for ticker, trade_date, daily_return in price_rows:
        ticker_dates_sorted[ticker].append((trade_date, daily_return))

    # For each ticker, build mapping: trade_date -> next_day_return
    next_day_returns: dict[tuple[str, date], float] = {}
    for ticker, dated_returns in ticker_dates_sorted.items():
        for i in range(len(dated_returns) - 1):
            current_date = dated_returns[i][0]
            next_return = dated_returns[i + 1][1]
            if next_return is not None:
                next_day_returns[(ticker, current_date)] = next_return

    updated = 0
    for pred in pending:
        key = (pred.ticker, pred.trade_date)
        if key in next_day_returns:
            actual_return = next_day_returns[key]
            pred.actual_return = actual_return
            pred.actual_direction = 1 if actual_return > 0 else 0
            updated += 1

    if updated > 0:
        session.commit()

    logger.info(
        "prediction_backfill_complete",
        total_pending=len(pending),
        updated=updated,
        missing_prices=len(pending) - updated,
    )
    return updated
