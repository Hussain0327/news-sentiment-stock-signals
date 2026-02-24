"""DAG: Refresh S&P 500 constituent list from Wikipedia."""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "nss",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def refresh_sp500_task() -> None:
    from nss.db import get_session
    from nss.ingestion.sp500 import refresh_sp500
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        refresh_sp500(session)
    finally:
        session.close()


with DAG(
    dag_id="sp500_refresh",
    default_args=default_args,
    description="Refresh S&P 500 constituents from Wikipedia",
    schedule="0 10 * * 0",  # Sunday 10:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ingestion"],
) as dag:
    PythonOperator(
        task_id="refresh_sp500",
        python_callable=refresh_sp500_task,
    )
