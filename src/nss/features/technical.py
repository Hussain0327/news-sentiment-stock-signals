"""Technical indicator features computed from price data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import ta

from nss.config import get_yaml_config


def compute_technical_features(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators for a single ticker's price history.

    Args:
        prices_df: DataFrame with columns [trade_date, open, high, low, close, volume, daily_return]
                   sorted by trade_date ascending.

    Returns:
        DataFrame with original columns plus technical feature columns.
    """
    config = get_yaml_config().get("features", {})
    df = prices_df.copy().sort_values("trade_date").reset_index(drop=True)

    # Log volume
    df["log_volume"] = np.log1p(df["volume"])

    # Volatility (rolling std of returns)
    vol_window = config.get("volatility_window", 20)
    df["volatility_20d"] = df["daily_return"].rolling(window=vol_window, min_periods=5).std()

    # RSI
    rsi_period = config.get("rsi_period", 14)
    df["rsi_14"] = ta.momentum.RSIIndicator(close=df["close"], window=rsi_period).rsi()

    # MACD
    macd_fast = config.get("macd_fast", 12)
    macd_slow = config.get("macd_slow", 26)
    macd_signal_period = config.get("macd_signal", 9)
    macd = ta.trend.MACD(
        close=df["close"],
        window_slow=macd_slow,
        window_fast=macd_fast,
        window_sign=macd_signal_period,
    )
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    # Bollinger Bands %B
    bb_period = config.get("bb_period", 20)
    bb_std = config.get("bb_std", 2)
    bb = ta.volatility.BollingerBands(
        close=df["close"], window=bb_period, window_dev=bb_std
    )
    df["bb_pct"] = bb.bollinger_pband()

    # ATR
    atr_period = config.get("atr_period", 14)
    df["atr_14"] = ta.volatility.AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=atr_period
    ).average_true_range()

    # SMA ratios
    sma_short = config.get("sma_short", 50)
    sma_long = config.get("sma_long", 200)
    df["sma_50_ratio"] = df["close"] / df["close"].rolling(window=sma_short, min_periods=5).mean()
    df["sma_200_ratio"] = df["close"] / df["close"].rolling(window=sma_long, min_periods=20).mean()

    return df
