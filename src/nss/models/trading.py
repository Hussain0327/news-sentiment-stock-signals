"""Trading layer models — signals, orders, portfolio snapshots."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import BigInteger, Date, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from nss.models.base import Base


class Signal(Base):
    """Trading signal generated from model predictions."""

    __tablename__ = "signals"
    __table_args__ = (Index("ix_signal_date", "trade_date"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    direction: Mapped[int] = mapped_column(Integer, nullable=False)  # 1=long, -1=short
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    target_weight: Mapped[float] = mapped_column(Float, nullable=False)
    model_run_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default="now()"
    )


class PaperOrder(Base):
    """Paper trading orders submitted to Alpaca."""

    __tablename__ = "paper_orders"
    __table_args__ = (Index("ix_order_date", "trade_date"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    side: Mapped[str] = mapped_column(String(10), nullable=False)  # 'buy' or 'sell'
    qty: Mapped[int] = mapped_column(Integer, nullable=False)
    order_type: Mapped[str] = mapped_column(String(20), nullable=False, default="market")
    alpaca_order_id: Mapped[str | None] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    filled_price: Mapped[float | None] = mapped_column(Float)
    filled_qty: Mapped[int | None] = mapped_column(Integer)
    signal_id: Mapped[int | None] = mapped_column(BigInteger)
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime)
    filled_at: Mapped[datetime | None] = mapped_column(DateTime)
    error_message: Mapped[str | None] = mapped_column(Text)


class DailyPortfolioSnapshot(Base):
    """End-of-day portfolio state."""

    __tablename__ = "daily_portfolio_snapshots"
    __table_args__ = (Index("ix_snapshot_date", "snapshot_date"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    snapshot_date: Mapped[date] = mapped_column(Date, nullable=False)
    total_equity: Mapped[float] = mapped_column(Float, nullable=False)
    cash: Mapped[float] = mapped_column(Float, nullable=False)
    positions_value: Mapped[float] = mapped_column(Float, nullable=False)
    num_positions: Mapped[int] = mapped_column(Integer, nullable=False)
    daily_pnl: Mapped[float | None] = mapped_column(Float)
    daily_return: Mapped[float | None] = mapped_column(Float)
    exposure_pct: Mapped[float | None] = mapped_column(Float)
    positions_detail: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default="now()"
    )
