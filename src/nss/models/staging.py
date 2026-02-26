"""Staging schema models — append-only raw API data."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import BigInteger, Date, DateTime, Float, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from nss.models.base import Base


class StgPriceOhlcv(Base):
    """Raw OHLCV price data (source-agnostic)."""

    __tablename__ = "stg_price_ohlcv"
    __table_args__ = (
        Index("ix_stg_price_ticker_date", "ticker", "trade_date", unique=True),
        {"schema": "staging"},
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
    trade_count: Mapped[int | None] = mapped_column(BigInteger)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default="now()"
    )


class StgAlphaVantageSentiment(Base):
    """Raw sentiment data from Alpha Vantage NEWS_SENTIMENT endpoint."""

    __tablename__ = "stg_alpha_vantage_sentiment"
    __table_args__ = (
        Index("ix_stg_av_ticker_date", "ticker", "published_at", unique=True),
        {"schema": "staging"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str | None] = mapped_column(String(200))
    published_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    overall_sentiment_score: Mapped[float] = mapped_column(Float, nullable=False)
    overall_sentiment_label: Mapped[str] = mapped_column(String(50), nullable=False)
    ticker_sentiment_score: Mapped[float | None] = mapped_column(Float)
    ticker_relevance_score: Mapped[float | None] = mapped_column(Float)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default="now()"
    )


class StgFinnhubNews(Base):
    """Raw news data from Finnhub."""

    __tablename__ = "stg_finnhub_news"
    __table_args__ = (
        Index("ix_stg_fh_ticker_date", "ticker", "published_at", unique=True),
        {"schema": "staging"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    headline: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str | None] = mapped_column(String(200))
    summary: Mapped[str | None] = mapped_column(Text)
    published_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    category: Mapped[str | None] = mapped_column(String(100))
    image_url: Mapped[str | None] = mapped_column(Text)
    vader_compound: Mapped[float | None] = mapped_column(Float)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default="now()"
    )
