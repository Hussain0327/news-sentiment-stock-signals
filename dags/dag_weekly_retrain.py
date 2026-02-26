"""DAG: Weekly model retraining — train all 4 models, compare, promote best."""

from __future__ import annotations

from datetime import datetime, timedelta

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
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "on_failure_callback": _on_failure,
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


def run_backtest_task(**context) -> None:
    from nss.db import get_session
    from nss.evaluation.backtester import BacktestConfig, run_backtest
    from nss.features.pipeline import load_prices
    from nss.ml.loader import load_model, predict_batch
    from nss.ml.target import load_feature_matrix
    from nss.ml.walk_forward import generate_walk_forward_splits, split_data
    from nss.utils.logging import setup_logging

    setup_logging()
    session = get_session()
    try:
        try:
            model, model_run = load_model(session)
        except (ValueError, FileNotFoundError):
            print("No active model to backtest — skipping.")
            return

        X, y, meta = load_feature_matrix(session)
        if X.empty:
            print("No feature data for backtesting — skipping.")
            return

        # Only backtest on OUT-OF-SAMPLE test fold data
        splits = generate_walk_forward_splits(meta["trade_date"])
        if not splits:
            print("No walk-forward splits — skipping backtest.")
            return

        import pandas as pd
        oos_predictions = []
        for split in splits:
            (_, _, _, _, _, _, X_test, y_test, meta_test) = split_data(X, y, meta, split)
            if X_test.empty:
                continue
            feature_df = X_test.copy()
            feature_df["ticker"] = meta_test["ticker"].values
            feature_df["trade_date"] = meta_test["trade_date"].values
            preds = predict_batch(model, feature_df, model_run, session)
            preds["trade_date"] = meta_test["trade_date"].values
            oos_predictions.append(preds)

        if not oos_predictions:
            print("No out-of-sample predictions — skipping backtest.")
            return

        predictions_df = pd.concat(oos_predictions, ignore_index=True)

        prices_df = load_prices(session)
        if prices_df.empty:
            print("No price data for backtesting — skipping.")
            return

        config = BacktestConfig.from_yaml()
        result = run_backtest(predictions_df, prices_df, config)
        print(f"OOS Backtest: sharpe={result.metrics['sharpe_ratio']}, "
              f"return={result.metrics['total_return']}, "
              f"max_dd={result.metrics['max_drawdown']}")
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
    backtest_task = PythonOperator(task_id="run_backtest", python_callable=run_backtest_task)

    # Train all 4 in parallel, then compare, then backtest promoted model
    [lr_task, gbt_task, lstm_task, transformer_task] >> compare_task >> backtest_task
