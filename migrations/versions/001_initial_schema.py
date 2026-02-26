"""Initial schema — all tables from ORM models.

Revision ID: 001
Revises:
Create Date: 2026-02-25
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create staging schema
    op.execute("CREATE SCHEMA IF NOT EXISTS staging")

    # --- Staging tables ---
    op.create_table(
        "stg_price_ohlcv",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("trade_date", sa.Date, nullable=False),
        sa.Column("open", sa.Float, nullable=False),
        sa.Column("high", sa.Float, nullable=False),
        sa.Column("low", sa.Float, nullable=False),
        sa.Column("close", sa.Float, nullable=False),
        sa.Column("volume", sa.BigInteger, nullable=False),
        sa.Column("vwap", sa.Float),
        sa.Column("trade_count", sa.BigInteger),
        sa.Column("ingested_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
        schema="staging",
    )
    op.create_index(
        "ix_stg_price_ticker_date", "stg_price_ohlcv",
        ["ticker", "trade_date"], schema="staging",
    )

    op.create_table(
        "stg_alpha_vantage_sentiment",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("url", sa.Text, nullable=False),
        sa.Column("source", sa.String(200)),
        sa.Column("published_at", sa.DateTime, nullable=False),
        sa.Column("overall_sentiment_score", sa.Float, nullable=False),
        sa.Column("overall_sentiment_label", sa.String(50), nullable=False),
        sa.Column("ticker_sentiment_score", sa.Float),
        sa.Column("ticker_relevance_score", sa.Float),
        sa.Column("ingested_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
        schema="staging",
    )
    op.create_index(
        "ix_stg_av_ticker_date", "stg_alpha_vantage_sentiment",
        ["ticker", "published_at"], schema="staging",
    )

    op.create_table(
        "stg_finnhub_news",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("headline", sa.Text, nullable=False),
        sa.Column("url", sa.Text, nullable=False),
        sa.Column("source", sa.String(200)),
        sa.Column("summary", sa.Text),
        sa.Column("published_at", sa.DateTime, nullable=False),
        sa.Column("category", sa.String(100)),
        sa.Column("image_url", sa.Text),
        sa.Column("vader_compound", sa.Float),
        sa.Column("ingested_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
        schema="staging",
    )
    op.create_index(
        "ix_stg_fh_ticker_date", "stg_finnhub_news",
        ["ticker", "published_at"], schema="staging",
    )

    # --- Public (core) tables ---
    op.create_table(
        "sp500_constituents",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("company_name", sa.String(200), nullable=False),
        sa.Column("sector", sa.String(100)),
        sa.Column("sub_industry", sa.String(200)),
        sa.Column("valid_from", sa.Date, nullable=False),
        sa.Column("valid_to", sa.Date),
        sa.Column("updated_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
        sa.UniqueConstraint("ticker", "valid_from", name="uq_sp500_ticker_from"),
    )
    op.create_index("ix_sp500_active", "sp500_constituents", ["valid_to"])

    op.create_table(
        "daily_prices",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("trade_date", sa.Date, nullable=False),
        sa.Column("open", sa.Float, nullable=False),
        sa.Column("high", sa.Float, nullable=False),
        sa.Column("low", sa.Float, nullable=False),
        sa.Column("close", sa.Float, nullable=False),
        sa.Column("volume", sa.BigInteger, nullable=False),
        sa.Column("vwap", sa.Float),
        sa.Column("daily_return", sa.Float),
        sa.UniqueConstraint("ticker", "trade_date", name="uq_price_ticker_date"),
    )
    op.create_index("ix_price_ticker_date", "daily_prices", ["ticker", "trade_date"])

    op.create_table(
        "news_sentiment",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("trade_date", sa.Date, nullable=False),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("url", sa.Text, nullable=False),
        sa.Column("url_hash", sa.String(64), nullable=False),
        sa.Column("source", sa.String(200)),
        sa.Column("data_source", sa.String(20), nullable=False),
        sa.Column("published_at", sa.DateTime, nullable=False),
        sa.Column("sentiment_score", sa.Float, nullable=False),
        sa.Column("sentiment_label", sa.String(50)),
        sa.Column("relevance_score", sa.Float),
        sa.UniqueConstraint("url_hash", name="uq_news_url_hash"),
    )
    op.create_index("ix_news_ticker_date", "news_sentiment", ["ticker", "trade_date"])

    # --- Feature table ---
    op.create_table(
        "feature_rows",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("trade_date", sa.Date, nullable=False),
        # Price features
        sa.Column("daily_return", sa.Float),
        sa.Column("log_volume", sa.Float),
        sa.Column("volatility_20d", sa.Float),
        sa.Column("rsi_14", sa.Float),
        sa.Column("macd_signal", sa.Float),
        sa.Column("macd_hist", sa.Float),
        sa.Column("bb_pct", sa.Float),
        sa.Column("atr_14", sa.Float),
        sa.Column("sma_50_ratio", sa.Float),
        sa.Column("sma_200_ratio", sa.Float),
        # Sentiment features
        sa.Column("sent_mean_5d", sa.Float),
        sa.Column("sent_std_5d", sa.Float),
        sa.Column("sent_count_5d", sa.Integer),
        sa.Column("sent_max_5d", sa.Float),
        sa.Column("sent_min_5d", sa.Float),
        sa.Column("sent_mean_10d", sa.Float),
        sa.Column("sent_mean_20d", sa.Float),
        sa.Column("sent_momentum_5d", sa.Float),
        # Cross-sectional ranks
        sa.Column("return_rank", sa.Float),
        sa.Column("volume_rank", sa.Float),
        sa.Column("sent_rank", sa.Float),
        # Target
        sa.Column("next_day_return", sa.Float),
        sa.Column("target_direction", sa.Integer),
        sa.UniqueConstraint("ticker", "trade_date", name="uq_feature_ticker_date"),
    )
    op.create_index("ix_feature_ticker_date", "feature_rows", ["ticker", "trade_date"])

    # --- ML tables ---
    op.create_table(
        "model_runs",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("model_type", sa.String(50), nullable=False),
        sa.Column("model_version", sa.String(100), nullable=False),
        sa.Column("train_start", sa.Date, nullable=False),
        sa.Column("train_end", sa.Date, nullable=False),
        sa.Column("val_start", sa.Date, nullable=False),
        sa.Column("val_end", sa.Date, nullable=False),
        sa.Column("test_start", sa.Date),
        sa.Column("test_end", sa.Date),
        sa.Column("hyperparameters", postgresql.JSONB),
        sa.Column("metrics", postgresql.JSONB),
        sa.Column("artifact_path", sa.Text),
        sa.Column("is_active", sa.Boolean, default=False),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("ix_model_run_type", "model_runs", ["model_type"])

    op.create_table(
        "predictions",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("model_run_id", sa.BigInteger, nullable=False),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("trade_date", sa.Date, nullable=False),
        sa.Column("predicted_direction", sa.Integer, nullable=False),
        sa.Column("predicted_probability", sa.Float, nullable=False),
        sa.Column("actual_direction", sa.Integer),
        sa.Column("actual_return", sa.Float),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("ix_pred_ticker_date", "predictions", ["ticker", "trade_date"])
    op.create_index("ix_pred_model", "predictions", ["model_run_id"])

    # --- Trading tables ---
    op.create_table(
        "signals",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("trade_date", sa.Date, nullable=False),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("direction", sa.Integer, nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("target_weight", sa.Float, nullable=False),
        sa.Column("model_run_id", sa.BigInteger, nullable=False),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("ix_signal_date", "signals", ["trade_date"])

    op.create_table(
        "paper_orders",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("trade_date", sa.Date, nullable=False),
        sa.Column("ticker", sa.String(10), nullable=False),
        sa.Column("side", sa.String(10), nullable=False),
        sa.Column("qty", sa.Integer, nullable=False),
        sa.Column("order_type", sa.String(20), nullable=False, server_default="market"),
        sa.Column("alpaca_order_id", sa.String(100)),
        sa.Column("status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("filled_price", sa.Float),
        sa.Column("filled_qty", sa.Integer),
        sa.Column("signal_id", sa.BigInteger),
        sa.Column("submitted_at", sa.DateTime),
        sa.Column("filled_at", sa.DateTime),
        sa.Column("error_message", sa.Text),
    )
    op.create_index("ix_order_date", "paper_orders", ["trade_date"])

    op.create_table(
        "daily_portfolio_snapshots",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("snapshot_date", sa.Date, nullable=False),
        sa.Column("total_equity", sa.Float, nullable=False),
        sa.Column("cash", sa.Float, nullable=False),
        sa.Column("positions_value", sa.Float, nullable=False),
        sa.Column("num_positions", sa.Integer, nullable=False),
        sa.Column("daily_pnl", sa.Float),
        sa.Column("daily_return", sa.Float),
        sa.Column("exposure_pct", sa.Float),
        sa.Column("positions_detail", postgresql.JSONB),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.text("now()")),
    )
    op.create_index("ix_snapshot_date", "daily_portfolio_snapshots", ["snapshot_date"])


def downgrade() -> None:
    # Trading tables
    op.drop_table("daily_portfolio_snapshots")
    op.drop_table("paper_orders")
    op.drop_table("signals")

    # ML tables
    op.drop_table("predictions")
    op.drop_table("model_runs")

    # Feature table
    op.drop_table("feature_rows")

    # Core tables
    op.drop_table("news_sentiment")
    op.drop_table("daily_prices")
    op.drop_table("sp500_constituents")

    # Staging tables
    op.drop_table("stg_finnhub_news", schema="staging")
    op.drop_table("stg_alpha_vantage_sentiment", schema="staging")
    op.drop_table("stg_price_ohlcv", schema="staging")

    op.execute("DROP SCHEMA IF EXISTS staging")
