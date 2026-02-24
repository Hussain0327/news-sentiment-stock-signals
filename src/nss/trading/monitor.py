"""Risk monitoring and kill switch."""

from __future__ import annotations

from datetime import date

import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from nss.config import get_yaml_config
from nss.models.trading import DailyPortfolioSnapshot
from nss.trading.executor import get_trading_client

logger = structlog.get_logger(__name__)


def check_kill_switch(session: Session) -> bool:
    """Check if the daily loss kill switch should be triggered.

    Returns True if trading should be halted.
    """
    config = get_yaml_config().get("trading", {})
    kill_threshold = config.get("daily_loss_kill_pct", -0.03)

    # Get today's snapshot
    today = date.today()
    stmt = (
        select(DailyPortfolioSnapshot)
        .where(DailyPortfolioSnapshot.snapshot_date == today)
        .order_by(DailyPortfolioSnapshot.created_at.desc())
        .limit(1)
    )
    snapshot = session.execute(stmt).scalar_one_or_none()

    if snapshot is None or snapshot.daily_return is None:
        return False

    if snapshot.daily_return <= kill_threshold:
        logger.critical(
            "KILL_SWITCH_TRIGGERED",
            daily_return=snapshot.daily_return,
            threshold=kill_threshold,
            equity=snapshot.total_equity,
        )
        _liquidate_all_positions()
        return True

    return False


def _liquidate_all_positions() -> None:
    """Close all positions via Alpaca API."""
    try:
        client = get_trading_client()
        client.close_all_positions(cancel_orders=True)
        logger.info("all_positions_liquidated")
    except Exception:
        logger.exception("liquidation_failed")


def check_exposure_limits(session: Session) -> dict:
    """Check current exposure against configured limits."""
    config = get_yaml_config().get("trading", {})
    max_exposure = config.get("max_exposure_pct", 0.80)

    client = get_trading_client()
    account = client.get_account()
    positions = client.get_all_positions()

    equity = float(account.equity)
    total_exposure = sum(abs(float(p.market_value)) for p in positions) / equity if equity > 0 else 0

    status = {
        "equity": equity,
        "num_positions": len(positions),
        "total_exposure_pct": round(total_exposure, 4),
        "max_exposure_pct": max_exposure,
        "within_limits": total_exposure <= max_exposure,
    }

    if not status["within_limits"]:
        logger.warning("exposure_limit_exceeded", **status)

    return status
