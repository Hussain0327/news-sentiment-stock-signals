"""Financial and ML evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods: int = 252) -> float:
    """Annualized Sharpe ratio."""
    if returns.std() == 0:
        return 0.0
    excess = returns - risk_free_rate / periods
    return float(np.sqrt(periods) * excess.mean() / excess.std())


def max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum drawdown as a negative fraction."""
    peak = equity_curve.expanding().max()
    drawdown = (equity_curve - peak) / peak
    return float(drawdown.min())


def calmar_ratio(returns: pd.Series, equity_curve: pd.Series, periods: int = 252) -> float:
    """Calmar ratio = annualized return / |max drawdown|."""
    ann_return = returns.mean() * periods
    mdd = abs(max_drawdown(equity_curve))
    if mdd == 0:
        return 0.0
    return float(ann_return / mdd)


def compute_strategy_metrics(
    daily_returns: pd.Series,
    initial_capital: float = 100000,
) -> dict:
    """Compute comprehensive strategy metrics from daily returns."""
    equity_curve = (1 + daily_returns).cumprod() * initial_capital
    total_return = (equity_curve.iloc[-1] / initial_capital) - 1
    ann_return = daily_returns.mean() * 252
    ann_vol = daily_returns.std() * np.sqrt(252)

    return {
        "total_return": round(float(total_return), 4),
        "annualized_return": round(float(ann_return), 4),
        "annualized_volatility": round(float(ann_vol), 4),
        "sharpe_ratio": round(sharpe_ratio(daily_returns), 4),
        "max_drawdown": round(max_drawdown(equity_curve), 4),
        "calmar_ratio": round(calmar_ratio(daily_returns, equity_curve), 4),
        "win_rate": round(float((daily_returns > 0).mean()), 4),
        "avg_win": round(float(daily_returns[daily_returns > 0].mean()), 6)
        if (daily_returns > 0).any()
        else 0.0,
        "avg_loss": round(float(daily_returns[daily_returns < 0].mean()), 6)
        if (daily_returns < 0).any()
        else 0.0,
        "num_trading_days": len(daily_returns),
    }
