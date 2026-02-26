"""Market regime detection using volatility and sentiment indicators."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
import structlog

logger = structlog.get_logger(__name__)


class MarketRegime(str, Enum):
    """Market regime classification."""

    LOW_VOL_BULL = "low_vol_bull"
    LOW_VOL_BEAR = "low_vol_bear"
    HIGH_VOL_BULL = "high_vol_bull"
    HIGH_VOL_BEAR = "high_vol_bear"
    CRISIS = "crisis"


@dataclass
class RegimeState:
    """Current regime detection result."""

    regime: MarketRegime
    volatility_percentile: float
    trend_score: float
    sentiment_score: float
    confidence: float


def detect_regime(
    prices_df: pd.DataFrame,
    sentiment_df: pd.DataFrame | None = None,
    lookback: int = 60,
    vol_window: int = 20,
) -> RegimeState:
    """Detect current market regime from price and sentiment data.

    Uses realized volatility percentile and trend direction to classify
    the regime into one of five states.

    Args:
        prices_df: DataFrame with 'trade_date', 'ticker', 'daily_return'.
        sentiment_df: Optional DataFrame with 'trade_date', 'sentiment_score'.
        lookback: Days for historical context.
        vol_window: Rolling volatility window.

    Returns:
        RegimeState with regime classification and scores.
    """
    # Market-wide average return
    market_returns = (
        prices_df.groupby("trade_date")["daily_return"]
        .mean()
        .sort_index()
        .tail(lookback)
    )

    if len(market_returns) < vol_window:
        return RegimeState(
            regime=MarketRegime.LOW_VOL_BULL,
            volatility_percentile=0.5,
            trend_score=0.0,
            sentiment_score=0.0,
            confidence=0.0,
        )

    # Realized volatility
    rolling_vol = market_returns.rolling(vol_window).std() * np.sqrt(252)
    current_vol = rolling_vol.iloc[-1]
    vol_history = rolling_vol.dropna()
    vol_percentile = float(
        (vol_history < current_vol).mean()
    ) if len(vol_history) > 0 else 0.5

    # Trend: 20-day cumulative return
    cum_return_20d = float((1 + market_returns.tail(20)).prod() - 1)
    cum_return_60d = float((1 + market_returns.tail(60)).prod() - 1)
    trend_score = (cum_return_20d + cum_return_60d) / 2

    # Sentiment (if available)
    sent_score = 0.0
    if sentiment_df is not None and not sentiment_df.empty:
        recent_sent = (
            sentiment_df.groupby("trade_date")["sentiment_score"]
            .mean()
            .sort_index()
            .tail(5)
        )
        if len(recent_sent) > 0:
            sent_score = float(recent_sent.mean())

    # Classify regime
    is_high_vol = vol_percentile > 0.75
    is_crisis = vol_percentile > 0.90 and trend_score < -0.05
    is_bull = trend_score > 0

    if is_crisis:
        regime = MarketRegime.CRISIS
    elif is_high_vol:
        regime = MarketRegime.HIGH_VOL_BULL if is_bull else MarketRegime.HIGH_VOL_BEAR
    else:
        regime = MarketRegime.LOW_VOL_BULL if is_bull else MarketRegime.LOW_VOL_BEAR

    # Confidence based on how clearly regime is identified
    confidence = min(abs(vol_percentile - 0.5) * 2, 1.0)

    state = RegimeState(
        regime=regime,
        volatility_percentile=round(vol_percentile, 4),
        trend_score=round(trend_score, 4),
        sentiment_score=round(sent_score, 4),
        confidence=round(confidence, 4),
    )

    logger.info(
        "regime_detected",
        regime=state.regime.value,
        vol_pct=state.volatility_percentile,
        trend=state.trend_score,
    )
    return state


def get_regime_adjusted_params(regime: RegimeState) -> dict:
    """Return regime-dependent parameter adjustments.

    In crisis/high-vol environments, reduces position sizes and
    increases confidence thresholds.
    """
    adjustments = {
        MarketRegime.LOW_VOL_BULL: {
            "position_scale": 1.0,
            "confidence_boost": 0.0,
            "max_exposure_scale": 1.0,
        },
        MarketRegime.LOW_VOL_BEAR: {
            "position_scale": 0.8,
            "confidence_boost": 0.02,
            "max_exposure_scale": 0.9,
        },
        MarketRegime.HIGH_VOL_BULL: {
            "position_scale": 0.7,
            "confidence_boost": 0.03,
            "max_exposure_scale": 0.8,
        },
        MarketRegime.HIGH_VOL_BEAR: {
            "position_scale": 0.5,
            "confidence_boost": 0.05,
            "max_exposure_scale": 0.6,
        },
        MarketRegime.CRISIS: {
            "position_scale": 0.25,
            "confidence_boost": 0.10,
            "max_exposure_scale": 0.3,
        },
    }
    return adjustments.get(regime.regime, adjustments[MarketRegime.LOW_VOL_BULL])
