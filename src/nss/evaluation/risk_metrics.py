"""Institutional-grade risk metrics: VaR, CVaR, Monte Carlo, bootstrap Sharpe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


def value_at_risk(
    returns: pd.Series,
    confidence: float = 0.95,
    method: str = "historical",
) -> float:
    """Compute Value-at-Risk at given confidence level.

    Args:
        returns: Daily return series.
        confidence: Confidence level (e.g. 0.95 for 95% VaR).
        method: 'historical' or 'parametric'.

    Returns:
        VaR as a negative number (loss).
    """
    if method == "parametric":
        from scipy.stats import norm

        mu = returns.mean()
        sigma = returns.std()
        return float(norm.ppf(1 - confidence, mu, sigma))
    else:
        return float(np.percentile(returns, (1 - confidence) * 100))


def conditional_var(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """Compute CVaR (Expected Shortfall) — mean loss beyond VaR.

    This measures the expected loss in the worst (1-confidence)% of cases.
    """
    var = value_at_risk(returns, confidence)
    tail = returns[returns <= var]
    if len(tail) == 0:
        return float(var)
    return float(tail.mean())


def omega_ratio(
    returns: pd.Series,
    threshold: float = 0.0,
) -> float:
    """Omega ratio — probability-weighted gain/loss ratio.

    Omega = integral of (1 - CDF(r)) dr for r > threshold
            / integral of CDF(r) dr for r < threshold
    """
    gains = returns[returns > threshold] - threshold
    losses = threshold - returns[returns <= threshold]

    if losses.sum() == 0:
        return float("inf") if gains.sum() > 0 else 1.0
    return float(gains.sum() / losses.sum())


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods: int = 252,
) -> float:
    """Sortino ratio — Sharpe variant using only downside deviation."""
    excess = returns - risk_free_rate / periods
    downside = returns[returns < 0]
    downside_std = downside.std() if len(downside) > 0 else returns.std()
    if downside_std == 0:
        return 0.0
    return float(np.sqrt(periods) * excess.mean() / downside_std)


def information_ratio(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    periods: int = 252,
) -> float:
    """Information ratio — excess return over benchmark / tracking error."""
    excess = strategy_returns - benchmark_returns
    tracking_error = excess.std()
    if tracking_error == 0:
        return 0.0
    return float(np.sqrt(periods) * excess.mean() / tracking_error)


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    periods: int = 252,
) -> dict:
    """Bootstrap confidence interval for the Sharpe ratio.

    Returns:
        Dict with 'sharpe', 'ci_lower', 'ci_upper', 'p_value'.
    """
    rng = np.random.RandomState(42)
    n = len(returns)
    sharpes = []

    for _ in range(n_bootstrap):
        sample = rng.choice(returns.values, size=n, replace=True)
        if np.std(sample) == 0:
            sharpes.append(0.0)
        else:
            sharpes.append(np.sqrt(periods) * np.mean(sample) / np.std(sample))

    sharpes = np.array(sharpes)
    alpha = 1 - confidence
    point_sharpe = (
        np.sqrt(periods) * returns.mean() / returns.std()
        if returns.std() > 0
        else 0.0
    )

    # p-value: probability that true Sharpe <= 0
    p_value = float(np.mean(sharpes <= 0))

    result = {
        "sharpe": round(float(point_sharpe), 4),
        "ci_lower": round(float(np.percentile(sharpes, alpha / 2 * 100)), 4),
        "ci_upper": round(float(np.percentile(sharpes, (1 - alpha / 2) * 100)), 4),
        "p_value": round(p_value, 4),
        "significant": p_value < alpha,
    }

    logger.info("bootstrap_sharpe", **result)
    return result


def monte_carlo_drawdown(
    returns: pd.Series,
    n_simulations: int = 10000,
    confidence: float = 0.95,
) -> dict:
    """Monte Carlo simulation of maximum drawdown.

    Uses block bootstrap to preserve autocorrelation structure.

    Returns:
        Dict with 'expected_max_dd', 'ci_lower', 'ci_upper', 'worst_case'.
    """
    rng = np.random.RandomState(42)
    n = len(returns)
    block_size = min(21, n // 4)  # ~1 month blocks

    max_drawdowns = []

    for _ in range(n_simulations):
        # Block bootstrap
        sim_returns = []
        while len(sim_returns) < n:
            start = rng.randint(0, n - block_size)
            sim_returns.extend(returns.values[start : start + block_size])
        sim_returns = np.array(sim_returns[:n])

        # Compute max drawdown
        equity = np.cumprod(1 + sim_returns)
        peak = np.maximum.accumulate(equity)
        drawdowns = (equity - peak) / peak
        max_drawdowns.append(float(drawdowns.min()))

    max_drawdowns = np.array(max_drawdowns)
    alpha = 1 - confidence

    result = {
        "expected_max_dd": round(float(np.mean(max_drawdowns)), 4),
        "median_max_dd": round(float(np.median(max_drawdowns)), 4),
        "ci_lower": round(float(np.percentile(max_drawdowns, alpha / 2 * 100)), 4),
        "ci_upper": round(float(np.percentile(max_drawdowns, (1 - alpha / 2) * 100)), 4),
        "worst_case_99": round(float(np.percentile(max_drawdowns, 1)), 4),
    }

    logger.info("monte_carlo_drawdown", **result)
    return result


def compute_benchmark_comparison(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    periods: int = 252,
) -> dict:
    """Full benchmark comparison between strategy and buy-and-hold.

    Args:
        strategy_returns: Daily strategy returns.
        benchmark_returns: Daily benchmark (e.g. S&P 500) returns.

    Returns:
        Dict with comparative metrics.
    """
    strat_cum = (1 + strategy_returns).cumprod()
    bench_cum = (1 + benchmark_returns).cumprod()

    strat_total = float(strat_cum.iloc[-1] - 1)
    bench_total = float(bench_cum.iloc[-1] - 1)

    strat_sharpe = (
        float(np.sqrt(periods) * strategy_returns.mean() / strategy_returns.std())
        if strategy_returns.std() > 0
        else 0.0
    )
    bench_sharpe = (
        float(np.sqrt(periods) * benchmark_returns.mean() / benchmark_returns.std())
        if benchmark_returns.std() > 0
        else 0.0
    )

    # Max drawdown
    strat_peak = strat_cum.expanding().max()
    strat_dd = ((strat_cum - strat_peak) / strat_peak).min()

    bench_peak = bench_cum.expanding().max()
    bench_dd = ((bench_cum - bench_peak) / bench_peak).min()

    return {
        "strategy_total_return": round(strat_total, 4),
        "benchmark_total_return": round(bench_total, 4),
        "excess_return": round(strat_total - bench_total, 4),
        "strategy_sharpe": round(strat_sharpe, 4),
        "benchmark_sharpe": round(bench_sharpe, 4),
        "information_ratio": round(
            information_ratio(strategy_returns, benchmark_returns, periods), 4
        ),
        "strategy_max_dd": round(float(strat_dd), 4),
        "benchmark_max_dd": round(float(bench_dd), 4),
        "strategy_volatility": round(
            float(strategy_returns.std() * np.sqrt(periods)), 4
        ),
        "benchmark_volatility": round(
            float(benchmark_returns.std() * np.sqrt(periods)), 4
        ),
        "correlation": round(
            float(strategy_returns.corr(benchmark_returns)), 4
        ),
        "beta": round(
            float(
                strategy_returns.cov(benchmark_returns)
                / benchmark_returns.var()
            )
            if benchmark_returns.var() > 0
            else 0.0,
            4,
        ),
        "alpha": round(
            float(
                (strategy_returns.mean() - benchmark_returns.mean()) * periods
            ),
            4,
        ),
    }


def compute_full_risk_report(
    daily_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    initial_capital: float = 100000,
) -> dict:
    """Compute comprehensive institutional risk report.

    Args:
        daily_returns: Strategy daily returns.
        benchmark_returns: Optional benchmark daily returns.
        initial_capital: Starting capital.

    Returns:
        Dict with all risk metrics.
    """
    report = {
        "var_95_1d": round(value_at_risk(daily_returns, 0.95), 6),
        "var_99_1d": round(value_at_risk(daily_returns, 0.99), 6),
        "cvar_95": round(conditional_var(daily_returns, 0.95), 6),
        "cvar_99": round(conditional_var(daily_returns, 0.99), 6),
        "var_95_dollar": round(
            value_at_risk(daily_returns, 0.95) * initial_capital, 2
        ),
        "omega_ratio": round(omega_ratio(daily_returns), 4),
        "sortino_ratio": round(sortino_ratio(daily_returns), 4),
        "bootstrap_sharpe": bootstrap_sharpe_ci(daily_returns),
        "monte_carlo_drawdown": monte_carlo_drawdown(daily_returns),
    }

    if benchmark_returns is not None:
        # Align dates
        common_idx = daily_returns.index.intersection(benchmark_returns.index)
        if len(common_idx) > 0:
            report["benchmark_comparison"] = compute_benchmark_comparison(
                daily_returns.loc[common_idx],
                benchmark_returns.loc[common_idx],
            )

    logger.info(
        "full_risk_report",
        var_95=report["var_95_1d"],
        cvar_95=report["cvar_95"],
        omega=report["omega_ratio"],
        sortino=report["sortino_ratio"],
    )

    return report
