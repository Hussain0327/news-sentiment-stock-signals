"""Application configuration from environment variables and YAML."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Environment-variable settings."""

    # Database
    database_url: str = Field(
        default="postgresql+psycopg2://nss:changeme@localhost:5432/nss",
        alias="NSS_DATABASE_URL",
    )

    # API keys
    alpaca_api_key: str = Field(default="", alias="ALPACA_API_KEY")
    alpaca_secret_key: str = Field(default="", alias="ALPACA_SECRET_KEY")
    alpaca_base_url: str = Field(
        default="https://paper-api.alpaca.markets", alias="ALPACA_BASE_URL"
    )

    alpha_vantage_api_key: str = Field(default="", alias="ALPHA_VANTAGE_API_KEY")
    finnhub_api_key: str = Field(default="", alias="FINNHUB_API_KEY")

    # App
    log_level: str = Field(default="INFO", alias="NSS_LOG_LEVEL")
    config_path: str = Field(
        default="config/settings.yaml", alias="NSS_CONFIG_PATH"
    )

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()


def load_yaml_config(path: str | None = None) -> dict[str, Any]:
    """Load YAML config file."""
    if path is None:
        path = get_settings().config_path
    config_path = Path(path)
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    # Fallback: try relative to project root
    project_root = Path(__file__).parent.parent.parent
    for candidate in [
        project_root / Path(path).name,                    # e.g. settings.yaml
        project_root / "config" / Path(path).name,         # e.g. config/settings.yaml
        project_root / "config" / "settings.yaml",         # hardcoded fallback
    ]:
        if candidate.exists():
            with open(candidate) as f:
                return yaml.safe_load(f)
    return {}


@lru_cache
def get_yaml_config() -> dict[str, Any]:
    """Return cached YAML config."""
    return load_yaml_config()
