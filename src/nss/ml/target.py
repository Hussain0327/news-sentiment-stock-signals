"""Target variable construction and feature matrix loading."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session

from nss.models.features import FeatureRow

logger = structlog.get_logger(__name__)

FEATURE_COLUMNS = [
    "daily_return", "log_volume", "volatility_20d", "rsi_14",
    "macd_signal", "macd_hist", "bb_pct", "atr_14",
    "sma_50_ratio", "sma_200_ratio",
    "sent_mean_5d", "sent_std_5d", "sent_count_5d", "sent_max_5d", "sent_min_5d",
    "sent_mean_10d", "sent_mean_20d", "sent_momentum_5d",
    "return_rank", "volume_rank", "sent_rank",
]


def load_feature_matrix(
    session: Session,
    start_date: date | None = None,
    end_date: date | None = None,
    tickers: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load feature matrix, target, and metadata from database.

    Returns:
        (X, y, meta) where:
        - X: feature matrix (n_samples, n_features)
        - y: binary direction target
        - meta: DataFrame with ticker, trade_date for each row
    """
    stmt = select(FeatureRow)
    if start_date:
        stmt = stmt.where(FeatureRow.trade_date >= start_date)
    if end_date:
        stmt = stmt.where(FeatureRow.trade_date <= end_date)
    if tickers:
        stmt = stmt.where(FeatureRow.ticker.in_(tickers))
    stmt = stmt.order_by(FeatureRow.trade_date, FeatureRow.ticker)

    rows = session.execute(stmt).scalars().all()
    if not rows:
        return pd.DataFrame(), pd.Series(dtype=float), pd.DataFrame()

    records = []
    for r in rows:
        record = {
            "ticker": r.ticker,
            "trade_date": r.trade_date,
            "target_direction": r.target_direction,
            "next_day_return": r.next_day_return,
        }
        for col in FEATURE_COLUMNS:
            record[col] = getattr(r, col)
        records.append(record)

    df = pd.DataFrame(records)

    # Drop rows with no target
    df = df.dropna(subset=["target_direction"])

    meta = df[["ticker", "trade_date", "next_day_return"]].reset_index(drop=True)
    y = df["target_direction"].astype(int).reset_index(drop=True)
    X = df[FEATURE_COLUMNS].reset_index(drop=True)

    # Fill NaN features with per-column strategies
    time_series_cols = [
        "daily_return", "log_volume", "volatility_20d", "rsi_14",
        "macd_signal", "macd_hist", "bb_pct", "atr_14",
        "sma_50_ratio", "sma_200_ratio",
    ]
    count_cols = ["sent_count_5d"]
    for col in time_series_cols:
        if col in X.columns:
            X[col] = X.groupby(meta["ticker"])[col].transform(
                lambda s: s.ffill().fillna(s.median())
            )
    for col in count_cols:
        if col in X.columns:
            X[col] = X[col].fillna(0)
    # Remaining columns (sentiment scores, ranks): fill with median
    X = X.fillna(X.median())
    # Final safety net for columns that are entirely NaN
    X = X.fillna(0)

    logger.info(
        "loaded_features",
        samples=len(X),
        features=len(FEATURE_COLUMNS),
        positive_pct=round(y.mean() * 100, 1),
    )

    return X, y, meta
