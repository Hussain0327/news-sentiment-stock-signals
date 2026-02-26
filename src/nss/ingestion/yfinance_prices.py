"""Yahoo Finance price data ingestion (replaces Alpaca for OHLCV)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import structlog
import yfinance as yf
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from nss.models.core import DailyPrice
from nss.models.staging import StgPriceOhlcv

logger = structlog.get_logger(__name__)


def ingest_prices(
    session: Session,
    tickers: list[str],
    start: date,
    end: date,
) -> int:
    """Ingest daily prices from Yahoo Finance for given tickers and date range.

    Stages raw data into stg_price_ohlcv, then upserts into daily_prices
    with daily_return computed.
    """
    logger.info(
        "yfinance_download_start",
        tickers=len(tickers),
        start=str(start),
        end=str(end),
    )

    # yf.download end date is exclusive, add 1 day
    df = yf.download(
        tickers,
        start=start.isoformat(),
        end=(end + pd.Timedelta(days=1)).isoformat(),
        group_by="ticker",
        auto_adjust=True,
        threads=True,
    )

    if df.empty:
        logger.warning("yfinance_no_data")
        return 0

    # Reshape: yf.download returns MultiIndex columns (ticker, field) for multiple tickers,
    # or single-level columns for a single ticker.
    records = _reshape_yf_dataframe(df, tickers)

    if not records:
        logger.warning("yfinance_no_records_after_reshape")
        return 0

    total_rows = len(records)

    # Stage raw data (idempotent — skip duplicates)
    for rec in records:
        stmt = pg_insert(StgPriceOhlcv).values(**rec)
        stmt = stmt.on_conflict_do_nothing(
            index_elements=["ticker", "trade_date"],
        )
        session.execute(stmt)

    # Upsert into daily_prices
    upsert_rows = [
        {
            "ticker": r["ticker"],
            "trade_date": r["trade_date"],
            "open": r["open"],
            "high": r["high"],
            "low": r["low"],
            "close": r["close"],
            "volume": r["volume"],
            "vwap": None,
        }
        for r in records
    ]
    stmt = pg_insert(DailyPrice).values(upsert_rows)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_price_ticker_date",
        set_={
            "open": stmt.excluded.open,
            "high": stmt.excluded.high,
            "low": stmt.excluded.low,
            "close": stmt.excluded.close,
            "volume": stmt.excluded.volume,
            "vwap": stmt.excluded.vwap,
        },
    )
    session.execute(stmt)
    session.commit()

    logger.info("yfinance_staged_and_upserted", rows=total_rows)

    # Compute daily returns
    _compute_daily_returns(session, tickers, start, end)

    logger.info("yfinance_ingestion_complete", total_rows=total_rows)
    return total_rows


def _reshape_yf_dataframe(df: pd.DataFrame, tickers: list[str]) -> list[dict]:
    """Reshape yfinance DataFrame into a flat list of row dicts.

    yfinance always returns MultiIndex columns. With group_by='ticker',
    level 0 = ticker, level 1 = field (Open, High, ...).
    """
    records: list[dict] = []
    available_tickers = df.columns.get_level_values(0).unique().tolist()

    for ticker in tickers:
        if ticker not in available_tickers:
            continue
        ticker_df = df[ticker]
        for dt, row in ticker_df.iterrows():
            if pd.isna(row.get("Close")):
                continue
            records.append({
                "ticker": ticker,
                "trade_date": dt.date() if hasattr(dt, "date") else dt,
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": int(row["Volume"]),
                "vwap": None,
                "trade_count": None,
            })

    return records


def _compute_daily_returns(
    session: Session, tickers: list[str], start: date, end: date
) -> None:
    """Compute daily_return = (close / prev_close) - 1 for all rows."""
    session.execute(
        text("""
            UPDATE daily_prices dp
            SET daily_return = (dp.close / prev.close) - 1
            FROM (
                SELECT ticker, trade_date, close,
                       LAG(close) OVER (PARTITION BY ticker ORDER BY trade_date) AS prev_close
                FROM daily_prices
                WHERE ticker = ANY(:tickers)
                  AND trade_date >= :start - INTERVAL '5 days'
                  AND trade_date <= :end
            ) prev
            WHERE dp.ticker = prev.ticker
              AND dp.trade_date = prev.trade_date
              AND prev.prev_close IS NOT NULL
              AND dp.trade_date >= :start
              AND dp.trade_date <= :end
        """),
        {"tickers": tickers, "start": start, "end": end},
    )
    session.commit()
