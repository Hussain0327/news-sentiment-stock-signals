"""Shared test fixtures."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_prices_df():
    """Generate synthetic daily price data for 2 tickers, 100 days."""
    np.random.seed(42)
    records = []
    for ticker in ["AAPL", "MSFT"]:
        base_price = 150.0 if ticker == "AAPL" else 300.0
        for i in range(100):
            trade_date = date(2025, 1, 2) + timedelta(days=i)
            ret = np.random.normal(0.001, 0.02)
            close = base_price * (1 + ret)
            records.append({
                "ticker": ticker,
                "trade_date": trade_date,
                "open": close * (1 - abs(np.random.normal(0, 0.005))),
                "high": close * (1 + abs(np.random.normal(0, 0.01))),
                "low": close * (1 - abs(np.random.normal(0, 0.01))),
                "close": close,
                "volume": int(np.random.uniform(1e6, 1e8)),
                "daily_return": ret,
            })
            base_price = close
    return pd.DataFrame(records)


@pytest.fixture
def sample_sentiment_df():
    """Generate synthetic sentiment data."""
    np.random.seed(42)
    records = []
    for ticker in ["AAPL", "MSFT"]:
        for i in range(100):
            trade_date = date(2025, 1, 2) + timedelta(days=i)
            # Some days have no news
            if np.random.random() > 0.3:
                n_articles = np.random.randint(1, 5)
                for _ in range(n_articles):
                    records.append({
                        "ticker": ticker,
                        "trade_date": trade_date,
                        "sentiment_score": np.random.uniform(-1, 1),
                    })
    return pd.DataFrame(records)


@pytest.fixture
def sample_feature_matrix():
    """Generate a synthetic feature matrix suitable for ML training."""
    np.random.seed(42)
    n_samples = 1000
    n_features = 21

    feature_names = [
        "daily_return", "log_volume", "volatility_20d", "rsi_14",
        "macd_signal", "macd_hist", "bb_pct", "atr_14",
        "sma_50_ratio", "sma_200_ratio",
        "sent_mean_5d", "sent_std_5d", "sent_count_5d", "sent_max_5d", "sent_min_5d",
        "sent_mean_10d", "sent_mean_20d", "sent_momentum_5d",
        "return_rank", "volume_rank", "sent_rank",
    ]

    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=feature_names,
    )
    X["sent_count_5d"] = np.random.randint(0, 10, n_samples)
    X["rsi_14"] = np.random.uniform(0, 100, n_samples)
    X["bb_pct"] = np.random.uniform(-0.5, 1.5, n_samples)
    X["return_rank"] = np.random.uniform(0, 1, n_samples)
    X["volume_rank"] = np.random.uniform(0, 1, n_samples)
    X["sent_rank"] = np.random.uniform(0, 1, n_samples)
    X["sma_50_ratio"] = np.random.uniform(0.9, 1.1, n_samples)
    X["sma_200_ratio"] = np.random.uniform(0.8, 1.2, n_samples)

    y = pd.Series((np.random.rand(n_samples) > 0.5).astype(int))

    tickers = np.random.choice(["AAPL", "MSFT", "GOOGL", "AMZN", "META"], n_samples)
    base_date = date(2023, 1, 3)
    dates = [base_date + timedelta(days=i // 5) for i in range(n_samples)]
    meta = pd.DataFrame({
        "ticker": tickers,
        "trade_date": dates,
        "next_day_return": np.random.randn(n_samples) * 0.02,
    })

    return X, y, meta


@pytest.fixture(autouse=True)
def patch_yaml_config():
    """Ensure tests use test config, not Docker paths."""
    test_config = {
        "ingestion": {
            "yfinance": {"backfill_days": 840},
            "finnhub": {"calls_per_minute": 50, "backfill_days": 365, "max_retries": 3},
            "alpha_vantage": {
                "daily_call_budget": 20,
                "topic_calls": 12,
                "ticker_calls": 8,
                "tickers_per_call": 10,
                "topics": ["technology", "finance"],
            },
        },
        "features": {
            "sentiment_windows": [5, 10, 20],
            "volatility_window": 20,
            "rsi_period": 14,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "bb_period": 20,
            "bb_std": 2,
            "atr_period": 14,
            "sma_short": 50,
            "sma_long": 200,
            "news_cutoff_hour": 16,
        },
        "ml": {
            "walk_forward": {
                "train_days": 504,
                "val_days": 63,
                "test_days": 21,
                "step_days": 21,
            },
            "logistic_regression": {"C_range": [0.01, 0.1, 1.0], "max_iter": 100},
            "gradient_boosting": {
                "n_estimators_range": [50],
                "max_depth_range": [3],
                "learning_rate_range": [0.1],
                "subsample": 0.8,
            },
            "lstm": {
                "hidden_size": 32,
                "num_layers": 1,
                "bidirectional": True,
                "dropout": 0.1,
                "sequence_length": 10,
            },
            "transformer": {
                "d_model": 32,
                "nhead": 4,
                "num_encoder_layers": 1,
                "dropout": 0.1,
                "sequence_length": 10,
            },
            "training": {
                "batch_size": 32,
                "max_epochs": 3,
                "patience": 2,
                "learning_rate": 0.001,
                "weight_decay": 0.01,
                "gradient_clip": 1.0,
            },
        },
        "backtesting": {
            "max_position_pct": 0.02,
            "max_exposure_pct": 0.80,
            "transaction_cost_bps": 5,
            "slippage_bps": 5,
            "initial_capital": 100000,
        },
        "trading": {
            "max_position_pct": 0.02,
            "max_exposure_pct": 0.80,
            "max_sector_pct": 0.20,
            "daily_loss_kill_pct": -0.03,
            "max_drawdown_kill_pct": -0.10,
            "intraday_loss_kill_pct": -0.05,
            "min_confidence": 0.55,
            "fill_wait_seconds": 0,
            "execution_time": "09:30",
            "timezone": "US/Eastern",
        },
    }
    with patch("nss.config.get_yaml_config", return_value=test_config):
        yield test_config
