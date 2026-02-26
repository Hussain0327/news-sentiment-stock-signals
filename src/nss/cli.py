"""Unified CLI entry point for NSS pipeline operations."""

from __future__ import annotations

import argparse
import sys

import structlog

logger = structlog.get_logger(__name__)

MODEL_TYPES = ["logistic_regression", "gradient_boosting", "lstm", "transformer"]


def cmd_train(args: argparse.Namespace) -> None:
    """Train a model using walk-forward validation."""
    from nss.db import get_session

    session = get_session()
    try:
        if args.model in ("logistic_regression", "gradient_boosting"):
            from nss.ml.baseline import train_baseline

            results = train_baseline(session, model_type=args.model)
        else:
            from nss.ml.training import train_sequence_model

            results = train_sequence_model(session, model_type=args.model)

        if not results:
            print(f"No results — check data availability.")
            sys.exit(1)

        print(f"\nTraining complete: {len(results)} fold(s)")
        for r in results:
            val = r["val_metrics"]
            print(
                f"  Fold {r['fold']}: "
                f"acc={val.get('accuracy', 'N/A')} "
                f"auc={val.get('roc_auc', 'N/A')} "
                f"f1={val.get('f1', 'N/A')}"
            )
    finally:
        session.close()


def cmd_backtest(args: argparse.Namespace) -> None:
    """Load a model and run backtesting."""
    from nss.db import get_session
    from nss.evaluation.backtester import BacktestConfig, run_backtest
    from nss.features.pipeline import load_prices
    from nss.ml.loader import load_model, predict_batch
    from nss.ml.target import load_feature_matrix

    session = get_session()
    try:
        model, model_run = load_model(
            session, model_type=args.model, run_id=args.run_id,
        )

        X, y, meta = load_feature_matrix(session)
        if X.empty:
            print("No feature data available.")
            sys.exit(1)

        # Build feature_df with ticker column for predict_batch
        feature_df = X.copy()
        feature_df["ticker"] = meta["ticker"]
        feature_df["trade_date"] = meta["trade_date"]

        predictions_df = predict_batch(model, feature_df, model_run, session)
        predictions_df["trade_date"] = meta["trade_date"].values

        prices_df = load_prices(session)
        if prices_df.empty:
            print("No price data for backtesting.")
            sys.exit(1)

        config = BacktestConfig.from_yaml()
        result = run_backtest(predictions_df, prices_df, config)

        print("\nBacktest Results:")
        for k, v in result.metrics.items():
            print(f"  {k}: {v}")
        print(f"  trades: {len(result.trades)}")
    finally:
        session.close()


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare all trained models."""
    from nss.db import get_session
    from nss.evaluation.comparison import compare_models

    session = get_session()
    try:
        df = compare_models(session)
        if df.empty:
            print("No models to compare.")
        else:
            print(df.to_string(index=False))
    finally:
        session.close()


def cmd_predict(args: argparse.Namespace) -> None:
    """Run inference with the active model on recent features."""
    from datetime import date

    from nss.db import get_session
    from nss.ml.loader import load_model, predict_batch
    from nss.ml.target import FEATURE_COLUMNS
    from nss.models.features import FeatureRow

    import pandas as pd
    from sqlalchemy import select

    session = get_session()
    try:
        model, model_run = load_model(session, model_type=args.model)
        trade_date = date.fromisoformat(args.date) if args.date else date.today()

        stmt = select(FeatureRow).where(FeatureRow.trade_date == trade_date)
        rows = session.execute(stmt).scalars().all()

        if not rows:
            print(f"No features for {trade_date}.")
            sys.exit(1)

        records = []
        for r in rows:
            record = {"ticker": r.ticker, "trade_date": r.trade_date}
            for col in FEATURE_COLUMNS:
                record[col] = getattr(r, col, 0) or 0
            records.append(record)

        feature_df = pd.DataFrame(records)
        predictions = predict_batch(model, feature_df, model_run, session)

        # Sort by confidence
        predictions["confidence"] = (predictions["predicted_probability"] - 0.5).abs() * 2
        predictions = predictions.sort_values("confidence", ascending=False)

        print(f"\nPredictions for {trade_date} ({model_run.model_type}):")
        print(f"{'Ticker':<8} {'Dir':>4} {'Prob':>6} {'Conf':>6}")
        print("-" * 28)
        for _, row in predictions.head(args.top).iterrows():
            direction = "LONG" if row["predicted_direction"] == 1 else "SHORT"
            print(
                f"{row['ticker']:<8} {direction:>4} "
                f"{row['predicted_probability']:>6.3f} "
                f"{row['confidence']:>6.3f}"
            )
    finally:
        session.close()


def cmd_features(args: argparse.Namespace) -> None:
    """Build the feature matrix."""
    from datetime import date

    from nss.db import get_session
    from nss.features.pipeline import build_features

    session = get_session()
    try:
        start = date.fromisoformat(args.start) if args.start else None
        end = date.fromisoformat(args.end) if args.end else None
        tickers = args.tickers.split(",") if args.tickers else None

        count = build_features(session, tickers=tickers, start_date=start, end_date=end)
        print(f"Built {count} feature rows.")
    finally:
        session.close()


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="nss",
        description="News Sentiment Stock Signals — ML pipeline CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # train
    p_train = subparsers.add_parser("train", help="Train a model with walk-forward validation")
    p_train.add_argument(
        "--model", required=True, choices=MODEL_TYPES,
        help="Model type to train",
    )

    # backtest
    p_bt = subparsers.add_parser("backtest", help="Run backtesting on a trained model")
    p_bt.add_argument("--model", choices=MODEL_TYPES, help="Model type (uses active model)")
    p_bt.add_argument("--run-id", type=int, help="Specific model run ID")

    # compare
    subparsers.add_parser("compare", help="Compare all trained models")

    # predict
    p_pred = subparsers.add_parser("predict", help="Run inference on recent features")
    p_pred.add_argument("--model", choices=MODEL_TYPES, help="Model type (uses active model)")
    p_pred.add_argument("--date", help="Trade date (YYYY-MM-DD, default: today)")
    p_pred.add_argument("--top", type=int, default=20, help="Number of top predictions to show")

    # features
    p_feat = subparsers.add_parser("features", help="Build feature matrix")
    p_feat.add_argument("--start", help="Start date (YYYY-MM-DD)")
    p_feat.add_argument("--end", help="End date (YYYY-MM-DD)")
    p_feat.add_argument("--tickers", help="Comma-separated ticker list")

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "train": cmd_train,
        "backtest": cmd_backtest,
        "compare": cmd_compare,
        "predict": cmd_predict,
        "features": cmd_features,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
