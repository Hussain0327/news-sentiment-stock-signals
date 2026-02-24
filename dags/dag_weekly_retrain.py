"""DAG: Weekly model retraining — train all 4 models, compare, promote best."""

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


def train_lr(**context) -> None:
    from nss.db import get_session
    from nss.ml.baseline import train_baseline
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        train_baseline(session, model_type="logistic_regression")
    finally:
        session.close()


def train_gbt(**context) -> None:
    from nss.db import get_session
    from nss.ml.baseline import train_baseline
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        train_baseline(session, model_type="gradient_boosting")
    finally:
        session.close()


def train_lstm(**context) -> None:
    from nss.db import get_session
    from nss.ml.training import train_sequence_model
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        train_sequence_model(session, model_type="lstm")
    finally:
        session.close()


def train_transformer(**context) -> None:
    from nss.db import get_session
    from nss.ml.training import train_sequence_model
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        train_sequence_model(session, model_type="transformer")
    finally:
        session.close()


def compare_and_promote(**context) -> None:
    from nss.db import get_session
    from nss.evaluation.comparison import auto_promote_best, compare_models
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        comparison = compare_models(session)
        if not comparison.empty:
            print(comparison.to_string())
        auto_promote_best(session)
    finally:
        session.close()


with DAG(
    dag_id="weekly_retrain",
    default_args=default_args,
    description="Weekly model retraining and comparison",
    schedule="0 6 * * 6",  # Saturday 06:00 UTC
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml"],
) as dag:
    lr_task = PythonOperator(task_id="train_lr", python_callable=train_lr)
    gbt_task = PythonOperator(task_id="train_gbt", python_callable=train_gbt)
    lstm_task = PythonOperator(task_id="train_lstm", python_callable=train_lstm)
    transformer_task = PythonOperator(task_id="train_transformer", python_callable=train_transformer)
    compare_task = PythonOperator(task_id="compare_and_promote", python_callable=compare_and_promote)

    # Train all 4 in parallel, then compare
    [lr_task, gbt_task, lstm_task, transformer_task] >> compare_task
