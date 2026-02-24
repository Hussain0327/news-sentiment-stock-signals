"""DAG: Daily data ingestion — Alpaca prices + Finnhub/AV sentiment."""

from __future__ import annotations

from datetime import datetime, timedelta, date

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "nss",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def ingest_alpaca_task(**context) -> None:
    from nss.db import get_session
    from nss.ingestion.alpaca_prices import ingest_prices
    from nss.ingestion.sp500 import get_sp500_tickers
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        tickers = get_sp500_tickers(session)
        # Ingest last 3 days to catch any missed data
        end = date.today()
        start = end - timedelta(days=3)
        ingest_prices(session, tickers, start, end)
    finally:
        session.close()


def ingest_finnhub_task(**context) -> None:
    from nss.db import get_session
    from nss.ingestion.finnhub_news import ingest_finnhub_news
    from nss.ingestion.sp500 import get_sp500_tickers
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        tickers = get_sp500_tickers(session)
        end = date.today()
        start = end - timedelta(days=3)
        ingest_finnhub_news(session, tickers, start, end)
    finally:
        session.close()


def ingest_av_task(**context) -> None:
    from nss.db import get_session
    from nss.ingestion.alpha_vantage import ingest_ticker_sentiment, ingest_topic_sentiment
    from nss.ingestion.sp500 import get_sp500_tickers
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        tickers = get_sp500_tickers(session)
        ingest_topic_sentiment(session)
        ingest_ticker_sentiment(session, tickers)
    finally:
        session.close()


with DAG(
    dag_id="daily_ingestion",
    default_args=default_args,
    description="Daily data ingestion from Alpaca, Finnhub, Alpha Vantage",
    schedule="0 1 * * 1-5",  # Mon-Fri 01:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ingestion"],
) as dag:
    alpaca = PythonOperator(
        task_id="ingest_alpaca",
        python_callable=ingest_alpaca_task,
    )

    finnhub = PythonOperator(
        task_id="ingest_finnhub",
        python_callable=ingest_finnhub_task,
    )

    av = PythonOperator(
        task_id="ingest_alpha_vantage",
        python_callable=ingest_av_task,
    )

    # Alpaca first (prices needed for features), then Finnhub + AV in parallel
    alpaca >> [finnhub, av]
