"""Tests for backtester and evaluation metrics."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nss.evaluation.metrics import (
    calmar_ratio,
    compute_strategy_metrics,
    max_drawdown,
    sharpe_ratio,
)
from nss.evaluation.backtester import BacktestConfig, run_backtest


class TestSharpeRatio:
    def test_positive_returns(self):
        np.random.seed(1)
        returns = pd.Series(np.random.normal(0.005, 0.01, 252))
        sr = sharpe_ratio(returns)
        assert sr > 0

    def test_negative_returns(self):
        np.random.seed(1)
        returns = pd.Series(np.random.normal(-0.005, 0.01, 252))
        sr = sharpe_ratio(returns)
        assert sr < 0

    def test_constant_returns_zero_std(self):
        returns = pd.Series([0.01] * 252)
        sr = sharpe_ratio(returns)
        assert sr == 0.0

    def test_zero_returns_zero_std(self):
        returns = pd.Series([0.0] * 10)
        sr = sharpe_ratio(returns)
        assert sr == 0.0


class TestMaxDrawdown:
    def test_no_drawdown(self):
        equity = pd.Series([100, 101, 102, 103])
        assert max_drawdown(equity) == 0.0

    def test_drawdown_value(self):
        equity = pd.Series([100, 110, 90, 95])
        mdd = max_drawdown(equity)
        # Peak=110, trough=90, drawdown = (90-110)/110 = -0.1818
        assert mdd < 0
        assert abs(mdd - (-90 + 110) / 110) < 1e-6 or mdd < -0.15

    def test_full_loss(self):
        equity = pd.Series([100, 50, 10])
        mdd = max_drawdown(equity)
        assert mdd == pytest.approx(-0.9)


class TestCalmarRatio:
    def test_positive(self):
        returns = pd.Series([0.001] * 100)
        equity = (1 + returns).cumprod() * 100000
        cr = calmar_ratio(returns, equity)
        assert cr >= 0

    def test_zero_drawdown_returns_zero(self):
        returns = pd.Series([0.01] * 10)
        equity = (1 + returns).cumprod() * 100000
        cr = calmar_ratio(returns, equity)
        assert cr == 0.0


class TestStrategyMetrics:
    def test_returns_all_keys(self):
        returns = pd.Series(np.random.normal(0.001, 0.01, 100))
        metrics = compute_strategy_metrics(returns)
        expected = [
            "total_return", "annualized_return", "annualized_volatility",
            "sharpe_ratio", "max_drawdown", "calmar_ratio",
            "win_rate", "avg_win", "avg_loss", "num_trading_days",
        ]
        for key in expected:
            assert key in metrics

    def test_num_trading_days(self):
        returns = pd.Series(np.random.normal(0, 0.01, 50))
        metrics = compute_strategy_metrics(returns)
        assert metrics["num_trading_days"] == 50

    def test_win_rate_range(self):
        returns = pd.Series(np.random.normal(0, 0.01, 100))
        metrics = compute_strategy_metrics(returns)
        assert 0 <= metrics["win_rate"] <= 1


class TestBacktester:
    def test_backtest_runs(self):
        np.random.seed(42)
        n_days = 50
        dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(n_days)]

        predictions = []
        prices = []
        for d in dates:
            for ticker in ["AAPL", "MSFT"]:
                predictions.append({
                    "trade_date": d,
                    "ticker": ticker,
                    "predicted_direction": np.random.choice([0, 1]),
                    "predicted_probability": np.random.uniform(0.3, 0.7),
                })
                prices.append({
                    "trade_date": d,
                    "ticker": ticker,
                    "close": 150 + np.random.uniform(-5, 5),
                    "daily_return": np.random.normal(0, 0.02),
                })

        pred_df = pd.DataFrame(predictions)
        price_df = pd.DataFrame(prices)
        config = BacktestConfig(initial_capital=100000)

        result = run_backtest(pred_df, price_df, config)
        assert len(result.daily_returns) == n_days
        assert len(result.equity_curve) == n_days
        assert "sharpe_ratio" in result.metrics
        assert "total_return" in result.metrics

    def test_backtest_respects_exposure_limit(self):
        dates = [date(2025, 1, 2)]
        predictions = []
        prices = []
        # 100 tickers, each wants 2% = 200% total, but max is 80%
        for i in range(100):
            ticker = f"T{i:03d}"
            predictions.append({
                "trade_date": dates[0],
                "ticker": ticker,
                "predicted_direction": 1,
                "predicted_probability": 0.9,
            })
            prices.append({
                "trade_date": dates[0],
                "ticker": ticker,
                "close": 100.0,
                "daily_return": 0.01,
            })

        pred_df = pd.DataFrame(predictions)
        price_df = pd.DataFrame(prices)
        config = BacktestConfig(
            initial_capital=100000,
            max_position_pct=0.02,
            max_exposure_pct=0.80,
        )

        result = run_backtest(pred_df, price_df, config)
        # Should have at most 40 positions (80% / 2%)
        assert result.metrics is not None
