"""S&P 500 constituent list management."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import structlog
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from nss.models.core import Sp500Constituent

logger = structlog.get_logger(__name__)

WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
FALLBACK_CSV = Path(__file__).parent.parent.parent.parent / "config" / "sp500_fallback.csv"


def scrape_sp500_from_wikipedia() -> pd.DataFrame:
    """Scrape current S&P 500 constituents from Wikipedia."""
    logger.info("scraping_sp500_wikipedia")
    tables = pd.read_html(WIKIPEDIA_URL, header=0)
    df = tables[0]
    df = df.rename(
        columns={
            "Symbol": "ticker",
            "Security": "company_name",
            "GICS Sector": "sector",
            "GICS Sub-Industry": "sub_industry",
        }
    )
    # Clean ticker symbols (e.g., BRK.B -> BRK-B for Alpaca)
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    df = df[["ticker", "company_name", "sector", "sub_industry"]]
    logger.info("scraped_sp500", count=len(df))
    return df


def load_fallback_tickers() -> pd.DataFrame:
    """Load fallback ticker list from CSV."""
    if FALLBACK_CSV.exists():
        return pd.read_csv(FALLBACK_CSV)
    logger.warning("no_fallback_csv", path=str(FALLBACK_CSV))
    return pd.DataFrame(columns=["ticker", "company_name", "sector", "sub_industry"])


def get_sp500_tickers(session: Session) -> list[str]:
    """Get current active S&P 500 tickers from database."""
    stmt = (
        select(Sp500Constituent.ticker)
        .where(Sp500Constituent.valid_to.is_(None))
        .order_by(Sp500Constituent.ticker)
    )
    result = session.execute(stmt).scalars().all()
    return list(result)


def refresh_sp500(session: Session) -> int:
    """Refresh S&P 500 constituents — add new, expire removed."""
    try:
        df = scrape_sp500_from_wikipedia()
    except Exception:
        logger.warning("wikipedia_scrape_failed_using_fallback")
        df = load_fallback_tickers()

    if df.empty:
        logger.error("no_sp500_data_available")
        return 0

    today = date.today()
    current_tickers = set(get_sp500_tickers(session))
    new_tickers = set(df["ticker"].tolist())

    # Expire removed tickers
    removed = current_tickers - new_tickers
    if removed:
        logger.info("expiring_tickers", count=len(removed), tickers=list(removed)[:10])
        for ticker in removed:
            stmt = (
                select(Sp500Constituent)
                .where(
                    Sp500Constituent.ticker == ticker,
                    Sp500Constituent.valid_to.is_(None),
                )
            )
            row = session.execute(stmt).scalar_one_or_none()
            if row:
                row.valid_to = today

    # Add new tickers
    added = new_tickers - current_tickers
    if added:
        logger.info("adding_tickers", count=len(added), tickers=list(added)[:10])
        new_rows = df[df["ticker"].isin(added)]
        for _, row in new_rows.iterrows():
            constituent = Sp500Constituent(
                ticker=row["ticker"],
                company_name=row["company_name"],
                sector=row.get("sector"),
                sub_industry=row.get("sub_industry"),
                valid_from=today,
            )
            session.add(constituent)

    session.commit()
    total = len(new_tickers)
    logger.info("sp500_refresh_complete", total=total, added=len(added), removed=len(removed))
    return total
