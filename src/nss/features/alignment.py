"""Cross-sectional feature alignment and ranking."""

from __future__ import annotations

import pandas as pd


def compute_cross_sectional_ranks(features_df: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-sectional percentile ranks within each trading day.

    Args:
        features_df: DataFrame with columns [ticker, trade_date, daily_return, log_volume, sent_mean_5d].

    Returns:
        DataFrame with added rank columns.
    """
    df = features_df.copy()

    # Rank within each trading day (percentile rank, 0-1)
    for col, rank_col in [
        ("daily_return", "return_rank"),
        ("log_volume", "volume_rank"),
        ("sent_mean_5d", "sent_rank"),
    ]:
        if col in df.columns:
            df[rank_col] = df.groupby("trade_date")[col].rank(pct=True)
        else:
            df[rank_col] = None

    return df


def compute_target(df: pd.DataFrame) -> pd.DataFrame:
    """Compute next-day return and binary direction target.

    IMPORTANT: Uses shift(-1) so target is the NEXT day's return.
    This must be computed per-ticker to avoid cross-ticker contamination.
    """
    result = df.copy().sort_values(["ticker", "trade_date"])

    # Per-ticker next-day return
    result["next_day_return"] = result.groupby("ticker")["daily_return"].shift(-1)
    result["target_direction"] = (result["next_day_return"] > 0).astype(int)

    # NaN target for the last row per ticker (no future data available)
    mask = result.groupby("ticker").cumcount(ascending=False) == 0
    result.loc[mask, "target_direction"] = None
    result.loc[mask, "next_day_return"] = None

    return result
