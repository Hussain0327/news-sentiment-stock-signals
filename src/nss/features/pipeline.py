"""Feature pipeline — orchestrates building feature_rows from raw data."""

from __future__ import annotations

from datetime import date

import pandas as pd
import structlog
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from nss.features.alignment import compute_cross_sectional_ranks, compute_target
from nss.features.sentiment import compute_sentiment_features
from nss.features.technical import compute_technical_features
from nss.models.core import DailyPrice, NewsSentiment
from nss.models.features import FeatureRow

logger = structlog.get_logger(__name__)

# Feature columns that map to FeatureRow model
FEATURE_COLS = [
    "daily_return", "log_volume", "volatility_20d", "rsi_14",
    "macd_signal", "macd_hist", "bb_pct", "atr_14",
    "sma_50_ratio", "sma_200_ratio",
    "sent_mean_5d", "sent_std_5d", "sent_count_5d", "sent_max_5d", "sent_min_5d",
    "sent_mean_10d", "sent_mean_20d", "sent_momentum_5d",
    "return_rank", "volume_rank", "sent_rank",
    "next_day_return", "target_direction",
]


def load_prices(session: Session, tickers: list[str] | None = None) -> pd.DataFrame:
    """Load daily prices from database."""
    stmt = select(
        DailyPrice.ticker,
        DailyPrice.trade_date,
        DailyPrice.open,
        DailyPrice.high,
        DailyPrice.low,
        DailyPrice.close,
        DailyPrice.volume,
        DailyPrice.daily_return,
    )
    if tickers:
        stmt = stmt.where(DailyPrice.ticker.in_(tickers))
    stmt = stmt.order_by(DailyPrice.ticker, DailyPrice.trade_date)

    result = session.execute(stmt).all()
    return pd.DataFrame(result, columns=[
        "ticker", "trade_date", "open", "high", "low", "close", "volume", "daily_return"
    ])


def load_sentiment(session: Session, tickers: list[str] | None = None) -> pd.DataFrame:
    """Load news sentiment from database."""
    stmt = select(
        NewsSentiment.ticker,
        NewsSentiment.trade_date,
        NewsSentiment.sentiment_score,
    )
    if tickers:
        stmt = stmt.where(NewsSentiment.ticker.in_(tickers))
    stmt = stmt.order_by(NewsSentiment.ticker, NewsSentiment.trade_date)

    result = session.execute(stmt).all()
    return pd.DataFrame(result, columns=["ticker", "trade_date", "sentiment_score"])


def build_features(
    session: Session,
    tickers: list[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> int:
    """Build feature rows for all tickers and store in database.

    Returns number of feature rows created/updated.
    """
    logger.info("feature_build_start")

    # Load data
    prices_df = load_prices(session, tickers)
    sentiment_df = load_sentiment(session, tickers)

    if prices_df.empty:
        logger.warning("no_price_data")
        return 0

    all_tickers = prices_df["ticker"].unique()
    all_features = []

    for ticker in all_tickers:
        ticker_prices = prices_df[prices_df["ticker"] == ticker].copy()
        ticker_sentiment = sentiment_df[sentiment_df["ticker"] == ticker].copy()

        if len(ticker_prices) < 30:
            continue

        # 1. Technical features
        tech_df = compute_technical_features(ticker_prices)

        # 2. Sentiment features
        sent_features = compute_sentiment_features(
            trade_dates=tech_df["trade_date"],
            sentiment_df=ticker_sentiment,
        )

        # 3. Merge
        merged = tech_df.merge(sent_features, on="trade_date", how="left")
        merged["ticker"] = ticker

        all_features.append(merged)

    if not all_features:
        logger.warning("no_features_computed")
        return 0

    # Combine all tickers
    features_df = pd.concat(all_features, ignore_index=True)

    # 4. Cross-sectional ranks
    features_df = compute_cross_sectional_ranks(features_df)

    # 5. Compute target
    features_df = compute_target(features_df)

    # Filter by date range if specified
    if start_date:
        features_df = features_df[features_df["trade_date"] >= start_date]
    if end_date:
        features_df = features_df[features_df["trade_date"] <= end_date]

    # 6. Upsert into feature_rows
    total = 0
    for _, row in features_df.iterrows():
        values = {"ticker": row["ticker"], "trade_date": row["trade_date"]}
        for col in FEATURE_COLS:
            val = row.get(col)
            if pd.notna(val):
                values[col] = float(val) if col != "sent_count_5d" else int(val)
            else:
                values[col] = None

        stmt = pg_insert(FeatureRow).values(**values)
        stmt = stmt.on_conflict_do_update(
            constraint="uq_feature_ticker_date",
            set_={k: v for k, v in values.items() if k not in ("ticker", "trade_date")},
        )
        session.execute(stmt)
        total += 1

        if total % 5000 == 0:
            session.commit()
            logger.info("feature_build_progress", rows=total)

    session.commit()
    logger.info("feature_build_complete", total_rows=total)
    return total
