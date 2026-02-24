"""Alpaca price data ingestion."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import structlog
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from nss.config import get_settings, get_yaml_config
from nss.ingestion.rate_limiter import TokenBucketLimiter, alpaca_limiter
from nss.models.core import DailyPrice
from nss.models.staging import StgAlpacaOhlcv
from nss.utils.retry import api_retry

logger = structlog.get_logger(__name__)


def get_alpaca_client() -> StockHistoricalDataClient:
    """Create Alpaca data client."""
    settings = get_settings()
    return StockHistoricalDataClient(
        api_key=settings.alpaca_api_key,
        secret_key=settings.alpaca_secret_key,
    )


@api_retry(max_attempts=3)
def fetch_bars_batch(
    client: StockHistoricalDataClient,
    tickers: list[str],
    start: date,
    end: date,
    limiter: TokenBucketLimiter,
) -> pd.DataFrame:
    """Fetch daily bars for a batch of tickers."""
    limiter.acquire()
    request = StockBarsRequest(
        symbol_or_symbols=tickers,
        timeframe=TimeFrame.Day,
        start=datetime.combine(start, datetime.min.time()),
        end=datetime.combine(end, datetime.min.time()),
    )
    bars = client.get_stock_bars(request)
    df = bars.df
    if df.empty:
        return df
    df = df.reset_index()
    df = df.rename(columns={"symbol": "ticker", "timestamp": "trade_date"})
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    return df


def ingest_prices(
    session: Session,
    tickers: list[str],
    start: date,
    end: date,
) -> int:
    """Ingest daily prices from Alpaca for given tickers and date range.

    Stages raw data, then upserts into daily_prices with daily_return computed.
    """
    config = get_yaml_config()
    batch_size = config.get("ingestion", {}).get("alpaca", {}).get("batch_size", 200)
    client = get_alpaca_client()
    limiter = alpaca_limiter()
    total_rows = 0

    # Process in batches
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        logger.info("fetching_alpaca_batch", batch_num=i // batch_size + 1, size=len(batch))

        try:
            df = fetch_bars_batch(client, batch, start, end, limiter)
        except Exception:
            logger.exception("alpaca_batch_failed", batch_start=batch[0])
            continue

        if df.empty:
            continue

        # Stage raw data
        staging_rows = []
        for _, row in df.iterrows():
            staging_rows.append(
                {
                    "ticker": row["ticker"],
                    "trade_date": row["trade_date"],
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": int(row["volume"]),
                    "vwap": float(row.get("vwap", 0)) if pd.notna(row.get("vwap")) else None,
                    "trade_count": int(row.get("trade_count", 0))
                    if pd.notna(row.get("trade_count"))
                    else None,
                }
            )
        session.execute(StgAlpacaOhlcv.__table__.insert(), staging_rows)

        # Upsert into daily_prices
        for _, row in df.iterrows():
            stmt = pg_insert(DailyPrice).values(
                ticker=row["ticker"],
                trade_date=row["trade_date"],
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=int(row["volume"]),
                vwap=float(row.get("vwap", 0)) if pd.notna(row.get("vwap")) else None,
            )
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

        total_rows += len(df)
        session.commit()
        logger.info("alpaca_batch_committed", rows=len(df))

    # Compute daily returns
    _compute_daily_returns(session, tickers, start, end)

    logger.info("alpaca_ingestion_complete", total_rows=total_rows)
    return total_rows


def _compute_daily_returns(
    session: Session, tickers: list[str], start: date, end: date
) -> None:
    """Compute daily_return = (close / prev_close) - 1 for all rows."""
    from sqlalchemy import text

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
