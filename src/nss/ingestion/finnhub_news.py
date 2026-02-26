"""Finnhub company news ingestion with VADER sentiment scoring."""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta, timezone

import finnhub
import structlog
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from nss.config import get_settings, get_yaml_config
from nss.ingestion.rate_limiter import TokenBucketLimiter, finnhub_limiter
from nss.models.core import NewsSentiment
from nss.models.staging import StgFinnhubNews
from nss.utils.date_utils import assign_news_to_trade_date
from nss.utils.retry import api_retry

logger = structlog.get_logger(__name__)

# Module-level VADER analyzer (thread-safe, stateless)
_vader = SentimentIntensityAnalyzer()


def get_finnhub_client() -> finnhub.Client:
    """Create Finnhub client."""
    settings = get_settings()
    return finnhub.Client(api_key=settings.finnhub_api_key)


def _url_hash(url: str) -> str:
    """Create SHA-256 hash of URL for deduplication."""
    return hashlib.sha256(url.encode()).hexdigest()


@api_retry(max_attempts=3)
def fetch_company_news(
    client: finnhub.Client,
    ticker: str,
    from_date: str,
    to_date: str,
    limiter: TokenBucketLimiter,
) -> list[dict]:
    """Fetch company news from Finnhub."""
    limiter.acquire()
    return client.company_news(ticker, _from=from_date, to=to_date)


def score_headline(text: str) -> float:
    """Compute VADER compound sentiment score for a headline."""
    scores = _vader.polarity_scores(text)
    return scores["compound"]


def ingest_finnhub_news(
    session: Session,
    tickers: list[str],
    from_date: date | None = None,
    to_date: date | None = None,
) -> int:
    """Ingest news from Finnhub for given tickers."""
    config = get_yaml_config()
    fh_config = config.get("ingestion", {}).get("finnhub", {})
    cutoff_hour = config.get("features", {}).get("news_cutoff_hour", 16)

    if to_date is None:
        to_date = date.today()
    if from_date is None:
        backfill_days = fh_config.get("backfill_days", 365)
        from_date = to_date - timedelta(days=backfill_days)

    client = get_finnhub_client()
    limiter = finnhub_limiter()
    total = 0
    from_str = from_date.strftime("%Y-%m-%d")
    to_str = to_date.strftime("%Y-%m-%d")

    for ticker in tickers:
        try:
            articles = fetch_company_news(client, ticker, from_str, to_str, limiter)
            if not articles:
                continue

            count = _process_finnhub_articles(session, ticker, articles, cutoff_hour)
            total += count

            if total % 1000 == 0:
                session.commit()
                logger.info("finnhub_progress", ticker=ticker, total=total)

        except Exception:
            logger.exception("finnhub_ticker_failed", ticker=ticker)

    session.commit()
    logger.info("finnhub_ingestion_complete", total=total)
    return total


def _process_finnhub_articles(
    session: Session, ticker: str, articles: list[dict], cutoff_hour: int
) -> int:
    """Process and store Finnhub articles."""
    count = 0

    for article in articles:
        try:
            # Finnhub returns datetime as unix timestamp
            ts = article.get("datetime", 0)
            if ts == 0:
                continue
            published_at = datetime.fromtimestamp(ts, tz=timezone.utc)
            headline = article.get("headline", "")
            url = article.get("url", "")
            if not headline or not url:
                continue

            source = article.get("source", "")
            summary = article.get("summary", "")
            category = article.get("category", "")
            image = article.get("image", "")

            # VADER sentiment on headline
            vader_score = score_headline(headline)

            # Stage raw data (idempotent — skip duplicates)
            stg_stmt = pg_insert(StgFinnhubNews).values(
                ticker=ticker,
                headline=headline,
                url=url,
                source=source,
                summary=summary,
                published_at=published_at,
                category=category,
                image_url=image if image else None,
                vader_compound=vader_score,
            )
            stg_stmt = stg_stmt.on_conflict_do_nothing(
                index_elements=["ticker", "published_at"],
            )
            session.execute(stg_stmt)

            # Upsert into news_sentiment
            trade_date = assign_news_to_trade_date(published_at, cutoff_hour)
            url_hash = _url_hash(f"{url}:{ticker}")

            # Determine sentiment label from VADER score
            if vader_score >= 0.05:
                label = "Bullish"
            elif vader_score <= -0.05:
                label = "Bearish"
            else:
                label = "Neutral"

            stmt = pg_insert(NewsSentiment).values(
                ticker=ticker,
                trade_date=trade_date,
                title=headline,
                url=url,
                url_hash=url_hash,
                source=source,
                data_source="finnhub",
                published_at=published_at,
                sentiment_score=vader_score,
                sentiment_label=label,
            )
            stmt = stmt.on_conflict_do_nothing(constraint="uq_news_url_hash")
            session.execute(stmt)
            count += 1

        except Exception:
            logger.exception("finnhub_article_parse_failed")

    return count
