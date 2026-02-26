"""Risk monitoring, kill switches, and drawdown circuit breakers."""

from __future__ import annotations

from datetime import date, timedelta

import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from nss.config import get_yaml_config
from nss.models.trading import DailyPortfolioSnapshot
from nss.trading.executor import get_trading_client

logger = structlog.get_logger(__name__)


def check_kill_switch(session: Session) -> bool:
    """Check all kill switch conditions. Returns True if trading should halt.

    Checks:
        1. Prior-day daily loss exceeds threshold
        2. Rolling drawdown from high-water mark exceeds threshold
        3. Intraday equity drawdown exceeds threshold (live Alpaca check)
    """
    config = get_yaml_config().get("trading", {})
    daily_threshold = config.get("daily_loss_kill_pct", -0.03)
    drawdown_threshold = config.get("max_drawdown_kill_pct", -0.10)
    intraday_threshold = config.get("intraday_loss_kill_pct", -0.05)

    # Check 1: Prior-day daily loss
    yesterday = date.today() - timedelta(days=1)
    stmt = (
        select(DailyPortfolioSnapshot)
        .where(DailyPortfolioSnapshot.snapshot_date <= yesterday)
        .order_by(DailyPortfolioSnapshot.snapshot_date.desc())
        .limit(1)
    )
    snapshot = session.execute(stmt).scalar_one_or_none()

    if snapshot is not None and snapshot.daily_return is not None:
        if snapshot.daily_return <= daily_threshold:
            logger.critical(
                "KILL_SWITCH_DAILY_LOSS",
                daily_return=snapshot.daily_return,
                threshold=daily_threshold,
                equity=snapshot.total_equity,
            )
            _liquidate_all_positions()
            return True

    # Check 2: Rolling drawdown from high-water mark
    if _check_drawdown_circuit_breaker(session, drawdown_threshold):
        return True

    # Check 3: Intraday equity check (live Alpaca)
    if _check_intraday_loss(session, intraday_threshold):
        return True

    return False


def _check_drawdown_circuit_breaker(
    session: Session, threshold: float
) -> bool:
    """Check if rolling drawdown from high-water mark exceeds threshold."""
    stmt = (
        select(DailyPortfolioSnapshot)
        .order_by(DailyPortfolioSnapshot.snapshot_date.desc())
        .limit(252)  # ~1 year lookback
    )
    snapshots = session.execute(stmt).scalars().all()

    if len(snapshots) < 2:
        return False

    equities = [s.total_equity for s in reversed(snapshots) if s.total_equity]
    if not equities:
        return False

    hwm = equities[0]
    for eq in equities:
        hwm = max(hwm, eq)

    current_equity = equities[-1]
    drawdown = (current_equity - hwm) / hwm if hwm > 0 else 0

    if drawdown <= threshold:
        logger.critical(
            "KILL_SWITCH_DRAWDOWN",
            drawdown=round(drawdown, 4),
            threshold=threshold,
            hwm=hwm,
            current_equity=current_equity,
        )
        _liquidate_all_positions()
        return True

    return False


def _check_intraday_loss(session: Session, threshold: float) -> bool:
    """Check live Alpaca account equity against prior close."""
    try:
        client = get_trading_client()
        account = client.get_account()
        current_equity = float(account.equity)
        last_equity = float(account.last_equity)

        if last_equity <= 0:
            return False

        intraday_return = (current_equity - last_equity) / last_equity

        if intraday_return <= threshold:
            logger.critical(
                "KILL_SWITCH_INTRADAY",
                intraday_return=round(intraday_return, 4),
                threshold=threshold,
                current_equity=current_equity,
                last_equity=last_equity,
            )
            _liquidate_all_positions()
            return True
    except Exception:
        logger.warning("intraday_check_failed_alpaca_unavailable")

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
