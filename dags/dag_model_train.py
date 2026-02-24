"""DAG: Model training — manual trigger for full walk-forward train + eval."""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "nss",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}


def train_logistic_regression(**context) -> None:
    from nss.db import get_session
    from nss.ml.baseline import train_baseline
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        results = train_baseline(session, model_type="logistic_regression")
        context["ti"].xcom_push(key="lr_results", value=results)
    finally:
        session.close()


def train_gradient_boosting(**context) -> None:
    from nss.db import get_session
    from nss.ml.baseline import train_baseline
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        results = train_baseline(session, model_type="gradient_boosting")
        context["ti"].xcom_push(key="gbt_results", value=results)
    finally:
        session.close()


with DAG(
    dag_id="model_train",
    default_args=default_args,
    description="Full walk-forward model training (manual trigger)",
    schedule=None,  # Manual trigger
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml"],
) as dag:
    lr_task = PythonOperator(
        task_id="train_logistic_regression",
        python_callable=train_logistic_regression,
    )

    gbt_task = PythonOperator(
        task_id="train_gradient_boosting",
        python_callable=train_gradient_boosting,
    )

    # Train in parallel
    [lr_task, gbt_task]
