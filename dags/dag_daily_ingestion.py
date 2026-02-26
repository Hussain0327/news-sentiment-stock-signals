"""DAG: Daily data ingestion — prices (yfinance) + Finnhub/AV sentiment."""

from __future__ import annotations

from datetime import datetime, timedelta, date

from airflow import DAG
from airflow.operators.python import PythonOperator

def _on_failure(context):
    import structlog
    log = structlog.get_logger("airflow.failure")
    log.critical(
        "DAG_TASK_FAILED",
        dag_id=context["dag"].dag_id,
        task_id=context["task_instance"].task_id,
        execution_date=str(context["execution_date"]),
        exception=str(context.get("exception", "")),
    )


default_args = {
    "owner": "nss",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "on_failure_callback": _on_failure,
}


def ingest_prices_task(**context) -> None:
    from nss.db import get_session
    from nss.ingestion.yfinance_prices import ingest_prices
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
    import os

    from nss.utils.logging import setup_logging

    setup_logging()

    if not os.environ.get("ALPHA_VANTAGE_API_KEY"):
        import structlog

        structlog.get_logger(__name__).warning(
            "alpha_vantage_skipped", reason="ALPHA_VANTAGE_API_KEY not set"
        )
        return

    from nss.db import get_session
    from nss.ingestion.alpha_vantage import ingest_ticker_sentiment, ingest_topic_sentiment
    from nss.ingestion.sp500 import get_sp500_tickers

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
    description="Daily data ingestion — prices, Finnhub news, Alpha Vantage sentiment",
    schedule="0 1 * * 1-5",  # Mon-Fri 01:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ingestion"],
) as dag:
    prices = PythonOperator(
        task_id="ingest_prices",
        python_callable=ingest_prices_task,
    )

    finnhub = PythonOperator(
        task_id="ingest_finnhub",
        python_callable=ingest_finnhub_task,
    )

    av = PythonOperator(
        task_id="ingest_alpha_vantage",
        python_callable=ingest_av_task,
    )

    # Prices first (needed for features), then Finnhub + AV in parallel
    prices >> [finnhub, av]
