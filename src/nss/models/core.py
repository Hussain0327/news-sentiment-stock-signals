"""Core domain models — deduplicated, production tables."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    Float,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from nss.models.base import Base


class Sp500Constituent(Base):
    """S&P 500 constituent tracking with validity windows."""

    __tablename__ = "sp500_constituents"
    __table_args__ = (
        UniqueConstraint("ticker", "valid_from", name="uq_sp500_ticker_from"),
        Index("ix_sp500_active", "valid_to"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    company_name: Mapped[str] = mapped_column(String(200), nullable=False)
    sector: Mapped[str | None] = mapped_column(String(100))
    sub_industry: Mapped[str | None] = mapped_column(String(200))
    valid_from: Mapped[date] = mapped_column(Date, nullable=False)
    valid_to: Mapped[date | None] = mapped_column(Date)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default="now()"
    )


class DailyPrice(Base):
    """Deduplicated daily OHLCV from Alpaca."""

    __tablename__ = "daily_prices"
    __table_args__ = (
        UniqueConstraint("ticker", "trade_date", name="uq_price_ticker_date"),
        Index("ix_price_ticker_date", "ticker", "trade_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)
    vwap: Mapped[float | None] = mapped_column(Float)
    daily_return: Mapped[float | None] = mapped_column(Float)


class NewsSentiment(Base):
    """Unified sentiment from Alpha Vantage + Finnhub, deduped by URL."""

    __tablename__ = "news_sentiment"
    __table_args__ = (
        UniqueConstraint("url_hash", name="uq_news_url_hash"),
        Index("ix_news_ticker_date", "ticker", "trade_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    url_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str | None] = mapped_column(String(200))
    data_source: Mapped[str] = mapped_column(String(20), nullable=False)  # 'av' or 'finnhub'
    published_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    sentiment_score: Mapped[float] = mapped_column(Float, nullable=False)
    sentiment_label: Mapped[str | None] = mapped_column(String(50))
    relevance_score: Mapped[float | None] = mapped_column(Float)
