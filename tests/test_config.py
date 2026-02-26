"""Tests for configuration loading."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from nss.config import Settings, load_yaml_config


class TestSettings:
    def test_defaults_without_env_file(self):
        with patch.dict("os.environ", {}, clear=True):
            s = Settings(_env_file=None)
            assert s.alpaca_api_key == ""
            assert s.alpaca_secret_key == ""
            assert s.alpha_vantage_api_key == ""
            assert s.finnhub_api_key == ""
            assert s.log_level == "INFO"
            assert "postgresql" in s.database_url

    def test_env_override(self):
        with patch.dict("os.environ", {"FINNHUB_API_KEY": "test123"}, clear=False):
            s = Settings(_env_file=None)
            assert s.finnhub_api_key == "test123"

    def test_alpaca_keys_optional_for_import(self):
        """Alpaca keys default to empty string — won't crash on import."""
        with patch.dict("os.environ", {}, clear=True):
            s = Settings(_env_file=None)
            assert s.alpaca_api_key == ""
            assert s.alpaca_secret_key == ""


class TestYamlConfig:
    def test_load_yaml_local_relative(self):
        config = load_yaml_config("config/settings.yaml")
        assert "ingestion" in config
        assert "yfinance" in config["ingestion"]

    def test_load_yaml_fallback_finds_config(self):
        """When given a Docker path that doesn't exist, falls back to local config."""
        config = load_yaml_config("/opt/airflow/config/settings.yaml")
        assert "ingestion" in config
        assert config["ingestion"]["yfinance"]["backfill_days"] == 504

    def test_load_yaml_missing_returns_fallback(self):
        """Non-existent path falls back to config/settings.yaml if it exists."""
        config = load_yaml_config("/nonexistent/path/to/nothing.yaml")
        # Fallback finds config/settings.yaml in the project root
        assert "ingestion" in config

    def test_yaml_structure(self):
        config = load_yaml_config("config/settings.yaml")
        assert "features" in config
        assert "ml" in config
        assert "backtesting" in config
        assert "trading" in config
        assert config["features"]["rsi_period"] == 14
        assert config["ml"]["walk_forward"]["train_days"] == 504
