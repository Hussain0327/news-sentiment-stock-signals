"""Alpha Vantage NEWS_SENTIMENT ingestion."""

from __future__ import annotations

import hashlib
from datetime import date, datetime

import requests
import structlog
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from nss.config import get_settings, get_yaml_config
from nss.ingestion.rate_limiter import TokenBucketLimiter, alpha_vantage_limiter
from nss.models.core import NewsSentiment
from nss.models.staging import StgAlphaVantageSentiment
from nss.utils.date_utils import assign_news_to_trade_date
from nss.utils.retry import api_retry

logger = structlog.get_logger(__name__)

AV_BASE_URL = "https://www.alphavantage.co/query"


@api_retry(max_attempts=2)
def fetch_news_sentiment(
    api_key: str,
    limiter: TokenBucketLimiter,
    tickers: str | None = None,
    topics: str | None = None,
    time_from: str | None = None,
    time_to: str | None = None,
    limit: int = 200,
) -> list[dict]:
    """Fetch news sentiment from Alpha Vantage."""
    limiter.acquire()

    params = {
        "function": "NEWS_SENTIMENT",
        "apikey": api_key,
        "limit": limit,
    }
    if tickers:
        params["tickers"] = tickers
    if topics:
        params["topics"] = topics
    if time_from:
        params["time_from"] = time_from
    if time_to:
        params["time_to"] = time_to

    resp = requests.get(AV_BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    if "feed" not in data:
        logger.warning("av_no_feed_in_response", keys=list(data.keys()))
        return []

    return data["feed"]


def _parse_av_datetime(time_str: str) -> datetime:
    """Parse AV datetime format '20240101T120000'."""
    return datetime.strptime(time_str, "%Y%m%dT%H%M%S")


def _url_hash(url: str) -> str:
    """Create SHA-256 hash of URL for deduplication."""
    return hashlib.sha256(url.encode()).hexdigest()


def ingest_topic_sentiment(session: Session) -> int:
    """Ingest sentiment by topic (broad coverage)."""
    settings = get_settings()
    config = get_yaml_config()
    av_config = config.get("ingestion", {}).get("alpha_vantage", {})
    topics = av_config.get("topics", [])
    topic_calls = av_config.get("topic_calls", 12)
    limiter = alpha_vantage_limiter()
    total = 0

    for topic in topics[:topic_calls]:
        logger.info("fetching_av_topic", topic=topic)
        try:
            articles = fetch_news_sentiment(
                api_key=settings.alpha_vantage_api_key,
                limiter=limiter,
                topics=topic,
            )
            total += _process_av_articles(session, articles)
        except Exception:
            logger.exception("av_topic_failed", topic=topic)

    session.commit()
    logger.info("av_topic_ingestion_complete", total=total)
    return total


def ingest_ticker_sentiment(session: Session, tickers: list[str]) -> int:
    """Ingest sentiment for specific tickers."""
    settings = get_settings()
    config = get_yaml_config()
    av_config = config.get("ingestion", {}).get("alpha_vantage", {})
    ticker_calls = av_config.get("ticker_calls", 8)
    tickers_per_call = av_config.get("tickers_per_call", 10)
    limiter = alpha_vantage_limiter()
    total = 0

    # Process in batches
    for i in range(0, min(len(tickers), ticker_calls * tickers_per_call), tickers_per_call):
        batch = tickers[i : i + tickers_per_call]
        ticker_str = ",".join(batch)
        logger.info("fetching_av_tickers", tickers=ticker_str)

        try:
            articles = fetch_news_sentiment(
                api_key=settings.alpha_vantage_api_key,
                limiter=limiter,
                tickers=ticker_str,
            )
            total += _process_av_articles(session, articles)
        except Exception:
            logger.exception("av_ticker_failed", tickers=ticker_str)

    session.commit()
    logger.info("av_ticker_ingestion_complete", total=total)
    return total


def _process_av_articles(session: Session, articles: list[dict]) -> int:
    """Process and store AV articles into staging and core tables."""
    config = get_yaml_config()
    cutoff_hour = config.get("features", {}).get("news_cutoff_hour", 16)
    count = 0

    for article in articles:
        try:
            published_at = _parse_av_datetime(article["time_published"])
            url = article.get("url", "")
            title = article.get("title", "")
            source = article.get("source", "")
            overall_score = float(article.get("overall_sentiment_score", 0))
            overall_label = article.get("overall_sentiment_label", "Neutral")

            # Process each ticker mentioned
            for ts in article.get("ticker_sentiment", []):
                ticker = ts.get("ticker", "").replace(".", "-")
                if not ticker or len(ticker) > 10:
                    continue

                ticker_score = float(ts.get("ticker_sentiment_score", overall_score))
                relevance = float(ts.get("relevance_score", 0))

                # Stage raw data (idempotent — skip duplicates)
                stg_stmt = pg_insert(StgAlphaVantageSentiment).values(
                    ticker=ticker,
                    title=title,
                    url=url,
                    source=source,
                    published_at=published_at,
                    overall_sentiment_score=overall_score,
                    overall_sentiment_label=overall_label,
                    ticker_sentiment_score=ticker_score,
                    ticker_relevance_score=relevance,
                )
                stg_stmt = stg_stmt.on_conflict_do_nothing(
                    index_elements=["ticker", "published_at"],
                )
                session.execute(stg_stmt)

                # Upsert into news_sentiment (dedup by URL+ticker)
                trade_date = assign_news_to_trade_date(published_at, cutoff_hour)
                url_hash = _url_hash(f"{url}:{ticker}")

                stmt = pg_insert(NewsSentiment).values(
                    ticker=ticker,
                    trade_date=trade_date,
                    title=title,
                    url=url,
                    url_hash=url_hash,
                    source=source,
                    data_source="av",
                    published_at=published_at,
                    sentiment_score=ticker_score,
                    sentiment_label=overall_label,
                    relevance_score=relevance,
                )
                stmt = stmt.on_conflict_do_nothing(constraint="uq_news_url_hash")
                session.execute(stmt)
                count += 1

        except Exception:
            logger.exception("av_article_parse_failed")

    return count
