"""DAG: Daily feature engineering pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.external_task import ExternalTaskSensor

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


def build_features_task(**context) -> None:
    from nss.db import get_session
    from nss.features.pipeline import build_features
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        build_features(session)
    finally:
        session.close()


with DAG(
    dag_id="feature_build",
    default_args=default_args,
    description="Build feature rows from prices and sentiment",
    schedule="0 2 * * 1-5",  # Mon-Fri 02:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["features"],
) as dag:
    wait_for_ingestion = ExternalTaskSensor(
        task_id="wait_for_ingestion",
        external_dag_id="daily_ingestion",
        external_task_id=None,  # Wait for entire DAG
        timeout=3600,
        poke_interval=60,
        mode="reschedule",
    )

    build_features = PythonOperator(
        task_id="build_features",
        python_callable=build_features_task,
    )

    wait_for_ingestion >> build_features
