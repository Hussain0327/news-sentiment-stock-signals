"""Tests for feature engineering pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nss.features.technical import compute_technical_features
from nss.features.sentiment import compute_sentiment_features
from nss.features.alignment import compute_cross_sectional_ranks, compute_target


class TestTechnicalFeatures:
    def test_output_columns(self, sample_prices_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"].copy()
        result = compute_technical_features(ticker_prices)

        expected_cols = [
            "log_volume", "volatility_20d", "rsi_14",
            "macd_signal", "macd_hist", "bb_pct", "atr_14",
            "sma_50_ratio", "sma_200_ratio",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_output_length_matches_input(self, sample_prices_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"].copy()
        result = compute_technical_features(ticker_prices)
        assert len(result) == len(ticker_prices)

    def test_log_volume_positive(self, sample_prices_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"].copy()
        result = compute_technical_features(ticker_prices)
        assert (result["log_volume"] > 0).all()

    def test_rsi_range(self, sample_prices_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"].copy()
        result = compute_technical_features(ticker_prices)
        rsi = result["rsi_14"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_sma_ratio_near_one(self, sample_prices_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"].copy()
        result = compute_technical_features(ticker_prices)
        sma50 = result["sma_50_ratio"].dropna()
        assert (sma50 > 0.5).all() and (sma50 < 2.0).all()


class TestSentimentFeatures:
    def test_output_columns(self, sample_prices_df, sample_sentiment_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"]
        ticker_sent = sample_sentiment_df[sample_sentiment_df["ticker"] == "AAPL"]
        result = compute_sentiment_features(
            trade_dates=ticker_prices["trade_date"],
            sentiment_df=ticker_sent,
        )

        expected_cols = [
            "sent_mean_5d", "sent_std_5d", "sent_count_5d",
            "sent_max_5d", "sent_min_5d",
            "sent_mean_10d", "sent_mean_20d", "sent_momentum_5d",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_output_length_matches_dates(self, sample_prices_df, sample_sentiment_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"]
        ticker_sent = sample_sentiment_df[sample_sentiment_df["ticker"] == "AAPL"]
        result = compute_sentiment_features(
            trade_dates=ticker_prices["trade_date"],
            sentiment_df=ticker_sent,
        )
        assert len(result) == len(ticker_prices)

    def test_empty_sentiment_returns_nans(self, sample_prices_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"]
        empty_sent = pd.DataFrame(columns=["trade_date", "sentiment_score"])
        result = compute_sentiment_features(
            trade_dates=ticker_prices["trade_date"],
            sentiment_df=empty_sent,
        )
        assert len(result) == len(ticker_prices)
        assert result["sent_count_5d"].sum() == 0

    def test_sent_count_non_negative(self, sample_prices_df, sample_sentiment_df):
        ticker_prices = sample_prices_df[sample_prices_df["ticker"] == "AAPL"]
        ticker_sent = sample_sentiment_df[sample_sentiment_df["ticker"] == "AAPL"]
        result = compute_sentiment_features(
            trade_dates=ticker_prices["trade_date"],
            sentiment_df=ticker_sent,
        )
        assert (result["sent_count_5d"] >= 0).all()


class TestCrossSectionalRanks:
    def test_rank_columns_added(self, sample_prices_df):
        df = sample_prices_df[["ticker", "trade_date", "daily_return", "volume"]].copy()
        df["log_volume"] = np.log1p(df["volume"])
        df["sent_mean_5d"] = np.random.uniform(-1, 1, len(df))
        result = compute_cross_sectional_ranks(df)
        assert "return_rank" in result.columns
        assert "volume_rank" in result.columns
        assert "sent_rank" in result.columns

    def test_ranks_between_zero_and_one(self, sample_prices_df):
        df = sample_prices_df[["ticker", "trade_date", "daily_return", "volume"]].copy()
        df["log_volume"] = np.log1p(df["volume"])
        df["sent_mean_5d"] = np.random.uniform(-1, 1, len(df))
        result = compute_cross_sectional_ranks(df)
        for col in ["return_rank", "volume_rank", "sent_rank"]:
            vals = result[col].dropna()
            if len(vals) > 0:
                assert vals.min() >= 0
                assert vals.max() <= 1


class TestTarget:
    def test_target_direction_binary(self, sample_prices_df):
        df = sample_prices_df[["ticker", "trade_date", "daily_return"]].copy()
        result = compute_target(df)
        valid = result["target_direction"].dropna()
        assert set(valid.unique()).issubset({0, 1})

    def test_last_row_per_ticker_is_nan(self, sample_prices_df):
        df = sample_prices_df[["ticker", "trade_date", "daily_return"]].copy()
        result = compute_target(df)
        for ticker in result["ticker"].unique():
            ticker_data = result[result["ticker"] == ticker].sort_values("trade_date")
            assert pd.isna(ticker_data.iloc[-1]["target_direction"])
            assert pd.isna(ticker_data.iloc[-1]["next_day_return"])

    def test_next_day_return_is_shifted(self, sample_prices_df):
        df = sample_prices_df[["ticker", "trade_date", "daily_return"]].copy()
        result = compute_target(df)
        aapl = result[result["ticker"] == "AAPL"].sort_values("trade_date").reset_index(drop=True)
        # next_day_return[0] should equal daily_return[1]
        assert abs(aapl.iloc[0]["next_day_return"] - aapl.iloc[1]["daily_return"]) < 1e-10
