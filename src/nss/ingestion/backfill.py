"""Backfill script for historical data ingestion."""

from __future__ import annotations

import argparse
from datetime import date, timedelta

import structlog

from nss.config import get_yaml_config
from nss.db import get_session
from nss.ingestion.yfinance_prices import ingest_prices
from nss.ingestion.alpha_vantage import ingest_ticker_sentiment, ingest_topic_sentiment
from nss.ingestion.finnhub_news import ingest_finnhub_news
from nss.ingestion.sp500 import get_sp500_tickers, refresh_sp500
from nss.utils.logging import setup_logging

logger = structlog.get_logger(__name__)


def backfill_prices(tickers: list[str], days: int = 504) -> None:
    """Backfill historical prices from Yahoo Finance."""
    session = get_session()
    end = date.today()
    start = end - timedelta(days=days)
    logger.info("backfill_prices_start", tickers=len(tickers), start=str(start), end=str(end))
    try:
        rows = ingest_prices(session, tickers, start, end)
        logger.info("backfill_prices_complete", rows=rows)
    finally:
        session.close()


def backfill_finnhub(tickers: list[str], days: int = 365) -> None:
    """Backfill news from Finnhub."""
    session = get_session()
    end = date.today()
    start = end - timedelta(days=days)
    logger.info("backfill_finnhub_start", tickers=len(tickers), start=str(start), end=str(end))
    try:
        rows = ingest_finnhub_news(session, tickers, start, end)
        logger.info("backfill_finnhub_complete", rows=rows)
    finally:
        session.close()


def backfill_alpha_vantage(tickers: list[str]) -> None:
    """Run Alpha Vantage sentiment ingestion (daily budget)."""
    session = get_session()
    logger.info("backfill_av_start")
    try:
        topic_rows = ingest_topic_sentiment(session)
        ticker_rows = ingest_ticker_sentiment(session, tickers)
        logger.info("backfill_av_complete", topic_rows=topic_rows, ticker_rows=ticker_rows)
    finally:
        session.close()


def main() -> None:
    """CLI entry point for backfill."""
    setup_logging()
    parser = argparse.ArgumentParser(description="NSS Data Backfill")
    parser.add_argument(
        "--source",
        choices=["all", "prices", "finnhub", "av", "sp500"],
        default="all",
        help="Data source to backfill",
    )
    parser.add_argument("--days", type=int, default=None, help="Number of days to backfill")
    args = parser.parse_args()

    config = get_yaml_config()
    session = get_session()

    # Ensure SP500 list is populated
    if args.source in ("all", "sp500"):
        refresh_sp500(session)

    tickers = get_sp500_tickers(session)
    session.close()

    if not tickers:
        logger.error("no_tickers_available")
        return

    if args.source in ("all", "prices"):
        days = args.days or config.get("ingestion", {}).get("yfinance", {}).get("backfill_days", 504)
        backfill_prices(tickers, days)

    if args.source in ("all", "finnhub"):
        days = args.days or config.get("ingestion", {}).get("finnhub", {}).get("backfill_days", 365)
        backfill_finnhub(tickers, days)

    if args.source in ("all", "av"):
        backfill_alpha_vantage(tickers)


if __name__ == "__main__":
    main()
