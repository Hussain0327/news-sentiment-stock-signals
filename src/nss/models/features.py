"""Feature row model — one row per (ticker, trading_day)."""

from __future__ import annotations

from datetime import date

from sqlalchemy import BigInteger, Date, Float, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from nss.models.base import Base


class FeatureRow(Base):
    """Pre-computed feature vector for ML training and prediction."""

    __tablename__ = "feature_rows"
    __table_args__ = (
        UniqueConstraint("ticker", "trade_date", name="uq_feature_ticker_date"),
        Index("ix_feature_ticker_date", "ticker", "trade_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)

    # Price features
    daily_return: Mapped[float | None] = mapped_column(Float)
    log_volume: Mapped[float | None] = mapped_column(Float)
    volatility_20d: Mapped[float | None] = mapped_column(Float)
    rsi_14: Mapped[float | None] = mapped_column(Float)
    macd_signal: Mapped[float | None] = mapped_column(Float)
    macd_hist: Mapped[float | None] = mapped_column(Float)
    bb_pct: Mapped[float | None] = mapped_column(Float)
    atr_14: Mapped[float | None] = mapped_column(Float)
    sma_50_ratio: Mapped[float | None] = mapped_column(Float)
    sma_200_ratio: Mapped[float | None] = mapped_column(Float)

    # Sentiment features
    sent_mean_5d: Mapped[float | None] = mapped_column(Float)
    sent_std_5d: Mapped[float | None] = mapped_column(Float)
    sent_count_5d: Mapped[int | None] = mapped_column(Integer)
    sent_max_5d: Mapped[float | None] = mapped_column(Float)
    sent_min_5d: Mapped[float | None] = mapped_column(Float)
    sent_mean_10d: Mapped[float | None] = mapped_column(Float)
    sent_mean_20d: Mapped[float | None] = mapped_column(Float)
    sent_momentum_5d: Mapped[float | None] = mapped_column(Float)

    # Cross-sectional ranks
    return_rank: Mapped[float | None] = mapped_column(Float)
    volume_rank: Mapped[float | None] = mapped_column(Float)
    sent_rank: Mapped[float | None] = mapped_column(Float)

    # Target
    next_day_return: Mapped[float | None] = mapped_column(Float)
    target_direction: Mapped[int | None] = mapped_column(Integer)  # 1=up, 0=down
