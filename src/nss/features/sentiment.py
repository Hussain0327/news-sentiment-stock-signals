"""Sentiment feature engineering from news data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nss.config import get_yaml_config


def compute_sentiment_features(
    trade_dates: pd.Series,
    sentiment_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute rolling sentiment features for a single ticker.

    Args:
        trade_dates: Series of trading dates for this ticker.
        sentiment_df: DataFrame with columns [trade_date, sentiment_score]
                      for this ticker's news, already aligned to trade dates.

    Returns:
        DataFrame indexed by trade_date with sentiment feature columns.
    """
    config = get_yaml_config().get("features", {})
    windows = config.get("sentiment_windows", [5, 10, 20])

    # Create a daily sentiment summary (mean score per day, with count)
    if sentiment_df.empty:
        result = pd.DataFrame({"trade_date": trade_dates})
        for w in windows:
            result[f"sent_mean_{w}d"] = np.nan
            result[f"sent_std_{w}d"] = np.nan
            result[f"sent_count_{w}d"] = 0
            result[f"sent_max_{w}d"] = np.nan
            result[f"sent_min_{w}d"] = np.nan
        result["sent_momentum_5d"] = np.nan
        return result

    daily_sent = (
        sentiment_df.groupby("trade_date")["sentiment_score"]
        .agg(["mean", "std", "count", "max", "min"])
        .rename(
            columns={
                "mean": "daily_sent_mean",
                "std": "daily_sent_std",
                "count": "daily_sent_count",
                "max": "daily_sent_max",
                "min": "daily_sent_min",
            }
        )
    )

    # Merge onto all trade dates
    result = pd.DataFrame({"trade_date": trade_dates}).merge(
        daily_sent, left_on="trade_date", right_index=True, how="left"
    )
    result["daily_sent_mean"] = result["daily_sent_mean"].fillna(0)
    result["daily_sent_count"] = result["daily_sent_count"].fillna(0).astype(int)

    # Rolling windows
    result = result.sort_values("trade_date").reset_index(drop=True)

    for w in windows:
        result[f"sent_mean_{w}d"] = (
            result["daily_sent_mean"].rolling(window=w, min_periods=1).mean()
        )
        if w == 5:
            result[f"sent_std_{w}d"] = (
                result["daily_sent_mean"].rolling(window=w, min_periods=1).std()
            )
            result[f"sent_count_{w}d"] = (
                result["daily_sent_count"].rolling(window=w, min_periods=1).sum().astype(int)
            )
            result[f"sent_max_{w}d"] = (
                result["daily_sent_max"].rolling(window=w, min_periods=1).max()
            )
            result[f"sent_min_{w}d"] = (
                result["daily_sent_min"].rolling(window=w, min_periods=1).min()
            )

    # Sentiment momentum: 5d mean change
    result["sent_momentum_5d"] = result["sent_mean_5d"].diff(5)

    # Keep only feature columns
    feature_cols = ["trade_date"] + [
        col
        for col in result.columns
        if col.startswith("sent_") and col != "trade_date"
    ]
    return result[feature_cols]
