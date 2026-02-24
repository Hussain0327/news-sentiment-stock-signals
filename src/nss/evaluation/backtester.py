"""Event-driven backtester with transaction costs and position limits."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import structlog

from nss.config import get_yaml_config
from nss.evaluation.metrics import compute_strategy_metrics

logger = structlog.get_logger(__name__)


@dataclass
class BacktestConfig:
    """Backtesting parameters."""

    initial_capital: float = 100000
    max_position_pct: float = 0.02
    max_exposure_pct: float = 0.80
    transaction_cost_bps: float = 5
    slippage_bps: float = 5

    @classmethod
    def from_yaml(cls) -> BacktestConfig:
        config = get_yaml_config().get("backtesting", {})
        return cls(
            initial_capital=config.get("initial_capital", 100000),
            max_position_pct=config.get("max_position_pct", 0.02),
            max_exposure_pct=config.get("max_exposure_pct", 0.80),
            transaction_cost_bps=config.get("transaction_cost_bps", 5),
            slippage_bps=config.get("slippage_bps", 5),
        )


@dataclass
class BacktestResult:
    """Results of a backtest run."""

    daily_returns: pd.Series
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: dict
    positions_history: list[dict] = field(default_factory=list)


def run_backtest(
    predictions_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a backtest on model predictions.

    Args:
        predictions_df: DataFrame with columns [trade_date, ticker, predicted_direction,
                        predicted_probability].
        prices_df: DataFrame with columns [trade_date, ticker, close, daily_return].
        config: Backtest configuration.

    Returns:
        BacktestResult with daily returns, equity curve, and metrics.
    """
    if config is None:
        config = BacktestConfig.from_yaml()

    total_cost_bps = (config.transaction_cost_bps + config.slippage_bps) / 10000
    capital = config.initial_capital
    positions: dict[str, float] = {}  # ticker -> weight
    equity_history = []
    returns_history = []
    trades = []
    dates = sorted(predictions_df["trade_date"].unique())

    for trade_date in dates:
        day_preds = predictions_df[predictions_df["trade_date"] == trade_date]
        day_prices = prices_df[prices_df["trade_date"] == trade_date]

        if day_prices.empty:
            equity_history.append(capital)
            returns_history.append(0.0)
            continue

        price_map = dict(zip(day_prices["ticker"], day_prices["daily_return"]))

        # Compute P&L from existing positions
        daily_pnl = 0.0
        for ticker, weight in positions.items():
            ret = price_map.get(ticker, 0.0)
            if ret is not None and not np.isnan(ret):
                daily_pnl += weight * ret * capital

        capital += daily_pnl
        daily_ret = daily_pnl / max(capital - daily_pnl, 1)

        # Generate new target positions
        new_positions: dict[str, float] = {}
        if not day_preds.empty:
            # Sort by confidence
            day_preds = day_preds.sort_values("predicted_probability", ascending=False)

            total_exposure = 0.0
            for _, row in day_preds.iterrows():
                ticker = row["ticker"]
                direction = 1 if row["predicted_direction"] == 1 else -1
                weight = config.max_position_pct * direction

                if abs(total_exposure + abs(weight)) > config.max_exposure_pct:
                    break

                new_positions[ticker] = weight
                total_exposure += abs(weight)

        # Apply transaction costs for position changes
        for ticker in set(list(positions.keys()) + list(new_positions.keys())):
            old_weight = positions.get(ticker, 0.0)
            new_weight = new_positions.get(ticker, 0.0)
            turnover = abs(new_weight - old_weight)
            if turnover > 0:
                cost = turnover * total_cost_bps * capital
                capital -= cost
                trades.append({
                    "trade_date": trade_date,
                    "ticker": ticker,
                    "old_weight": old_weight,
                    "new_weight": new_weight,
                    "cost": cost,
                })

        positions = new_positions
        equity_history.append(capital)
        returns_history.append(daily_ret)

    daily_returns = pd.Series(returns_history, index=dates)
    equity_curve = pd.Series(equity_history, index=dates)
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["trade_date", "ticker", "old_weight", "new_weight", "cost"]
    )

    metrics = compute_strategy_metrics(daily_returns, config.initial_capital)

    logger.info(
        "backtest_complete",
        sharpe=metrics["sharpe_ratio"],
        total_return=metrics["total_return"],
        max_drawdown=metrics["max_drawdown"],
        num_trades=len(trades),
    )

    return BacktestResult(
        daily_returns=daily_returns,
        equity_curve=equity_curve,
        trades=trades_df,
        metrics=metrics,
    )
