"""Tests for yfinance price ingestion."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

from nss.ingestion.yfinance_prices import _reshape_yf_dataframe


def _make_yf_dataframe(tickers: list[str], n_days: int = 5) -> pd.DataFrame:
    """Build a DataFrame mimicking yf.download(group_by='ticker') output."""
    np.random.seed(42)
    dates = pd.bdate_range(start="2025-06-01", periods=n_days)
    arrays = {}
    for ticker in tickers:
        base = 150.0
        for field in ["Open", "High", "Low", "Close", "Volume"]:
            key = (ticker, field)
            if field == "Volume":
                arrays[key] = np.random.randint(1_000_000, 50_000_000, n_days)
            elif field == "High":
                arrays[key] = base + np.random.uniform(0, 5, n_days)
            elif field == "Low":
                arrays[key] = base - np.random.uniform(0, 5, n_days)
            else:
                arrays[key] = base + np.random.uniform(-2, 2, n_days)
    cols = pd.MultiIndex.from_tuples(arrays.keys())
    return pd.DataFrame(arrays, index=dates, columns=cols)


class TestReshapeYfDataframe:
    def test_single_ticker(self):
        df = _make_yf_dataframe(["AAPL"])
        records = _reshape_yf_dataframe(df, ["AAPL"])
        assert len(records) == 5
        assert all(r["ticker"] == "AAPL" for r in records)
        assert all(isinstance(r["trade_date"], date) for r in records)
        assert all(isinstance(r["close"], float) for r in records)
        assert all(isinstance(r["volume"], int) for r in records)
        assert all(r["vwap"] is None for r in records)
        assert all(r["trade_count"] is None for r in records)

    def test_multiple_tickers(self):
        tickers = ["AAPL", "MSFT", "GOOGL"]
        df = _make_yf_dataframe(tickers)
        records = _reshape_yf_dataframe(df, tickers)
        assert len(records) == 15  # 3 tickers * 5 days
        found_tickers = {r["ticker"] for r in records}
        assert found_tickers == set(tickers)

    def test_missing_ticker_skipped(self):
        df = _make_yf_dataframe(["AAPL", "MSFT"])
        records = _reshape_yf_dataframe(df, ["AAPL", "MSFT", "NOPE"])
        found_tickers = {r["ticker"] for r in records}
        assert "NOPE" not in found_tickers
        assert len(records) == 10

    def test_nan_close_skipped(self):
        df = _make_yf_dataframe(["AAPL"])
        # Set one row's Close to NaN
        df.iloc[2, df.columns.get_loc(("AAPL", "Close"))] = np.nan
        records = _reshape_yf_dataframe(df, ["AAPL"])
        assert len(records) == 4

    def test_record_fields(self):
        df = _make_yf_dataframe(["AAPL"])
        records = _reshape_yf_dataframe(df, ["AAPL"])
        expected_keys = {
            "ticker", "trade_date", "open", "high", "low",
            "close", "volume", "vwap", "trade_count",
        }
        assert set(records[0].keys()) == expected_keys

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        # MultiIndex columns needed
        cols = pd.MultiIndex.from_tuples([("AAPL", "Close")])
        df = pd.DataFrame(columns=cols)
        records = _reshape_yf_dataframe(df, ["AAPL"])
        assert records == []


class TestIngestPricesIntegration:
    @patch("nss.ingestion.yfinance_prices.yf.download")
    def test_ingest_prices_empty_download(self, mock_download):
        mock_download.return_value = pd.DataFrame()
        from nss.ingestion.yfinance_prices import ingest_prices

        session = MagicMock()
        result = ingest_prices(session, ["AAPL"], date(2025, 1, 1), date(2025, 1, 5))
        assert result == 0
