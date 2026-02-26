"""DAG: Paper trading — signal generation, execution, reconciliation, snapshot."""

from __future__ import annotations

import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator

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
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "on_failure_callback": _on_failure,
}


def check_kill_switch_task(**context) -> bool:
    """Check kill switch — returns False to short-circuit if triggered."""
    from nss.db import get_session
    from nss.trading.monitor import check_kill_switch
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        triggered = check_kill_switch(session)
        return not triggered  # ShortCircuit: True = continue, False = skip
    finally:
        session.close()


def generate_signals_task(**context) -> None:
    from nss.db import get_session
    from nss.trading.signal_generator import generate_signals
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        signals = generate_signals(session)
        signal_ids = [s.id for s in signals]
        context["ti"].xcom_push(key="signal_ids", value=signal_ids)
    finally:
        session.close()


def execute_orders_task(**context) -> None:
    from sqlalchemy import select
    from nss.db import get_session
    from nss.models.trading import Signal
    from nss.trading.executor import execute_signals
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        signal_ids = context["ti"].xcom_pull(key="signal_ids", task_ids="generate_signals")
        if not signal_ids:
            return

        signals = session.execute(
            select(Signal).where(Signal.id.in_(signal_ids))
        ).scalars().all()

        orders = execute_signals(session, signals)
        order_ids = [o.id for o in orders]
        context["ti"].xcom_push(key="order_ids", value=order_ids)
    finally:
        session.close()


def reconcile_orders_task(**context) -> None:
    from sqlalchemy import select
    from nss.db import get_session
    from nss.models.trading import PaperOrder
    from nss.trading.executor import reconcile_orders
    from nss.utils.logging import setup_logging

    setup_logging()
    # Wait for fills (configurable)
    from nss.config import get_yaml_config
    config = get_yaml_config().get("trading", {})
    fill_wait_seconds = config.get("fill_wait_seconds", 30)
    time.sleep(fill_wait_seconds)

    session = get_session()
    try:
        order_ids = context["ti"].xcom_pull(key="order_ids", task_ids="execute_orders")
        if not order_ids:
            return

        orders = session.execute(
            select(PaperOrder).where(PaperOrder.id.in_(order_ids))
        ).scalars().all()

        reconcile_orders(session, orders)
    finally:
        session.close()


def backfill_predictions_task(**context) -> None:
    """Backfill actual outcomes for yesterday's predictions."""
    from nss.db import get_session
    from nss.evaluation.prediction_backfill import backfill_prediction_outcomes
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        updated = backfill_prediction_outcomes(session)
        print(f"Backfilled {updated} prediction outcomes.")
    finally:
        session.close()


def snapshot_task(**context) -> None:
    from nss.db import get_session
    from nss.trading.portfolio import take_portfolio_snapshot
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        take_portfolio_snapshot(session)
    finally:
        session.close()


with DAG(
    dag_id="paper_trade",
    default_args=default_args,
    description="Paper trading: signal -> execute -> reconcile -> snapshot",
    schedule="30 13 * * 1-5",  # Mon-Fri 13:30 UTC (9:30 ET)
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["trading"],
) as dag:
    kill_check = ShortCircuitOperator(
        task_id="check_kill_switch",
        python_callable=check_kill_switch_task,
    )

    gen_signals = PythonOperator(
        task_id="generate_signals",
        python_callable=generate_signals_task,
    )

    exec_orders = PythonOperator(
        task_id="execute_orders",
        python_callable=execute_orders_task,
    )

    reconcile = PythonOperator(
        task_id="reconcile_orders",
        python_callable=reconcile_orders_task,
    )

    backfill_preds = PythonOperator(
        task_id="backfill_predictions",
        python_callable=backfill_predictions_task,
    )

    snapshot = PythonOperator(
        task_id="take_snapshot",
        python_callable=snapshot_task,
    )

    kill_check >> backfill_preds >> gen_signals >> exec_orders >> reconcile >> snapshot
