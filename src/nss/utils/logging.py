"""Structured logging setup."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path

import structlog
import yaml

from nss.config import get_settings


def setup_logging() -> None:
    """Configure structured logging from YAML config."""
    settings = get_settings()

    # Try to load logging config
    log_config_path = Path(settings.config_path).parent / "logging.yaml"
    if log_config_path.exists():
        with open(log_config_path) as f:
            config = yaml.safe_load(f)
        logging.config.dictConfig(config)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
