"""Tests for ORM models — verify table definitions and column types."""

from __future__ import annotations

import pytest

from nss.models import (
    Base,
    DailyPortfolioSnapshot,
    DailyPrice,
    FeatureRow,
    ModelRun,
    NewsSentiment,
    PaperOrder,
    Prediction,
    Signal,
    Sp500Constituent,
    StgAlphaVantageSentiment,
    StgFinnhubNews,
    StgPriceOhlcv,
)


class TestTableNames:
    def test_staging_tables(self):
        assert StgPriceOhlcv.__tablename__ == "stg_price_ohlcv"
        assert StgAlphaVantageSentiment.__tablename__ == "stg_alpha_vantage_sentiment"
        assert StgFinnhubNews.__tablename__ == "stg_finnhub_news"

    def test_core_tables(self):
        assert DailyPrice.__tablename__ == "daily_prices"
        assert NewsSentiment.__tablename__ == "news_sentiment"
        assert Sp500Constituent.__tablename__ == "sp500_constituents"

    def test_feature_table(self):
        assert FeatureRow.__tablename__ == "feature_rows"

    def test_ml_tables(self):
        assert ModelRun.__tablename__ == "model_runs"
        assert Prediction.__tablename__ == "predictions"

    def test_trading_tables(self):
        assert Signal.__tablename__ == "signals"
        assert PaperOrder.__tablename__ == "paper_orders"
        assert DailyPortfolioSnapshot.__tablename__ == "daily_portfolio_snapshots"


class TestStagingSchema:
    def test_stg_price_in_staging_schema(self):
        schema = StgPriceOhlcv.__table_args__[1]["schema"]
        assert schema == "staging"

    def test_stg_av_in_staging_schema(self):
        schema = StgAlphaVantageSentiment.__table_args__[1]["schema"]
        assert schema == "staging"

    def test_stg_finnhub_in_staging_schema(self):
        schema = StgFinnhubNews.__table_args__[1]["schema"]
        assert schema == "staging"


class TestFeatureRowColumns:
    def test_has_all_technical_columns(self):
        cols = {c.name for c in FeatureRow.__table__.columns}
        technical = {
            "daily_return", "log_volume", "volatility_20d", "rsi_14",
            "macd_signal", "macd_hist", "bb_pct", "atr_14",
            "sma_50_ratio", "sma_200_ratio",
        }
        assert technical.issubset(cols)

    def test_has_all_sentiment_columns(self):
        cols = {c.name for c in FeatureRow.__table__.columns}
        sentiment = {
            "sent_mean_5d", "sent_std_5d", "sent_count_5d",
            "sent_max_5d", "sent_min_5d",
            "sent_mean_10d", "sent_mean_20d", "sent_momentum_5d",
        }
        assert sentiment.issubset(cols)

    def test_has_target_columns(self):
        cols = {c.name for c in FeatureRow.__table__.columns}
        assert "next_day_return" in cols
        assert "target_direction" in cols

    def test_has_rank_columns(self):
        cols = {c.name for c in FeatureRow.__table__.columns}
        assert "return_rank" in cols
        assert "volume_rank" in cols
        assert "sent_rank" in cols


class TestMetadataConsistency:
    def test_all_models_registered_with_base(self):
        table_names = {t.name for t in Base.metadata.tables.values()}
        expected = {
            "stg_price_ohlcv", "stg_alpha_vantage_sentiment", "stg_finnhub_news",
            "daily_prices", "news_sentiment", "sp500_constituents",
            "feature_rows", "model_runs", "predictions",
            "signals", "paper_orders", "daily_portfolio_snapshots",
        }
        assert expected.issubset(table_names)
