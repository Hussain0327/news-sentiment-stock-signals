"""Portfolio state tracking and daily snapshots."""

from __future__ import annotations

from datetime import date

import structlog
from sqlalchemy.orm import Session

from nss.models.trading import DailyPortfolioSnapshot
from nss.trading.executor import get_trading_client

logger = structlog.get_logger(__name__)


def take_portfolio_snapshot(
    session: Session,
    snapshot_date: date | None = None,
) -> DailyPortfolioSnapshot:
    """Capture current portfolio state from Alpaca and store snapshot."""
    if snapshot_date is None:
        snapshot_date = date.today()

    client = get_trading_client()
    account = client.get_account()
    positions = client.get_all_positions()

    equity = float(account.equity)
    cash = float(account.cash)
    positions_value = equity - cash

    positions_detail = {}
    for pos in positions:
        positions_detail[pos.symbol] = {
            "qty": int(pos.qty),
            "market_value": float(pos.market_value),
            "unrealized_pl": float(pos.unrealized_pl),
            "current_price": float(pos.current_price),
            "avg_entry_price": float(pos.avg_entry_price),
        }

    # Calculate daily PnL from previous snapshot
    from sqlalchemy import select
    prev_stmt = (
        select(DailyPortfolioSnapshot)
        .where(DailyPortfolioSnapshot.snapshot_date < snapshot_date)
        .order_by(DailyPortfolioSnapshot.snapshot_date.desc())
        .limit(1)
    )
    prev_snapshot = session.execute(prev_stmt).scalar_one_or_none()

    daily_pnl = None
    daily_return = None
    if prev_snapshot:
        daily_pnl = equity - prev_snapshot.total_equity
        if prev_snapshot.total_equity > 0:
            daily_return = daily_pnl / prev_snapshot.total_equity

    exposure_pct = abs(positions_value) / equity if equity > 0 else 0

    snapshot = DailyPortfolioSnapshot(
        snapshot_date=snapshot_date,
        total_equity=equity,
        cash=cash,
        positions_value=positions_value,
        num_positions=len(positions),
        daily_pnl=daily_pnl,
        daily_return=daily_return,
        exposure_pct=exposure_pct,
        positions_detail=positions_detail,
    )
    session.add(snapshot)
    session.commit()

    logger.info(
        "portfolio_snapshot",
        date=str(snapshot_date),
        equity=equity,
        positions=len(positions),
        daily_return=daily_return,
        exposure_pct=round(exposure_pct, 3),
    )

    return snapshot
