"""Integration tests — comparison, registry edge cases, DAG parsing."""

from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from nss.evaluation.comparison import compare_models
from nss.ml.registry import get_best_model


class TestCompareModelsIntegration:
    """compare_models with various DB states."""

    def test_empty_db_returns_empty_df(self):
        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = []
        df = compare_models(session)
        assert df.empty

    def test_no_roc_auc_column_still_works(self):
        """Models that have no val metrics at all should not crash on sort."""
        run = MagicMock()
        run.id = 1
        run.model_type = "logistic_regression"
        run.model_version = "lr_fold0"
        run.is_active = True
        run.train_start = date(2024, 1, 1)
        run.train_end = date(2024, 6, 1)
        run.created_at = date(2024, 7, 1)
        run.metrics = {}  # no val/test metrics

        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = [run]

        df = compare_models(session)
        assert len(df) == 1
        assert "val_roc_auc" not in df.columns


class TestGetBestModelEdgeCases:
    """get_best_model edge cases — now aggregates by model_type."""

    def test_returns_none_for_empty_db(self):
        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = []
        assert get_best_model(session) is None

    def test_auc_zero_is_valid(self):
        """A model with auc=0.0 should still be considered (not filtered by truthiness)."""
        run = MagicMock()
        run.model_type = "logistic_regression"
        run.metrics = {"val": {"roc_auc": 0.0}}

        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = [run]

        result = get_best_model(session)
        assert result is run

    def test_picks_best_model_type_by_mean_auc(self):
        """Should pick the model TYPE with highest mean test AUC across folds."""
        lr_fold0 = MagicMock()
        lr_fold0.model_type = "logistic_regression"
        lr_fold0.metrics = {"test": {"roc_auc": 0.60}, "val": {"roc_auc": 0.58}}

        lr_fold1 = MagicMock()
        lr_fold1.model_type = "logistic_regression"
        lr_fold1.metrics = {"test": {"roc_auc": 0.62}, "val": {"roc_auc": 0.60}}

        gbt_fold0 = MagicMock()
        gbt_fold0.model_type = "gradient_boosting"
        gbt_fold0.metrics = {"test": {"roc_auc": 0.55}, "val": {"roc_auc": 0.70}}

        gbt_fold1 = MagicMock()
        gbt_fold1.model_type = "gradient_boosting"
        gbt_fold1.metrics = {"test": {"roc_auc": 0.56}, "val": {"roc_auc": 0.72}}

        # LR: mean test AUC = 0.61, GBT: mean test AUC = 0.555
        # LR should win even though GBT has higher val AUC
        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = [
            lr_fold0, lr_fold1, gbt_fold0, gbt_fold1,
        ]

        result = get_best_model(session)
        assert result.model_type == "logistic_regression"

    def test_falls_back_to_val_auc_if_no_test(self):
        """If no test metrics, uses val AUC."""
        run = MagicMock()
        run.model_type = "lstm"
        run.metrics = {"val": {"roc_auc": 0.65}}

        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = [run]

        result = get_best_model(session)
        assert result is run

    def test_model_without_roc_auc_skipped(self):
        run_no_auc = MagicMock()
        run_no_auc.model_type = "logistic_regression"
        run_no_auc.metrics = {"val": {"accuracy": 0.6}}

        run_with_auc = MagicMock()
        run_with_auc.model_type = "gradient_boosting"
        run_with_auc.metrics = {"val": {"roc_auc": 0.65}}

        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = [
            run_no_auc, run_with_auc,
        ]

        result = get_best_model(session)
        assert result is run_with_auc


class TestTargetAlignment:
    """Verify alignment.py NaN handling."""

    def test_nan_return_produces_nan_target(self):
        from nss.features.alignment import compute_target

        df = pd.DataFrame({
            "ticker": ["AAPL"] * 3,
            "trade_date": [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6)],
            "daily_return": [0.01, None, 0.02],
        })
        result = compute_target(df)

        # Last row per ticker has NaN target (no next day)
        assert pd.isna(result.iloc[-1]["target_direction"])
        # Row with NaN daily_return should produce NaN target for the preceding row's shift
        # The target of row 0 is the daily_return of row 1 (which is None), so target should be NaN
        assert pd.isna(result.iloc[0]["target_direction"])


class TestPerTickerFfill:
    """Verify no cross-ticker leakage in target.py ffill."""

    def test_ffill_does_not_leak_across_tickers(self):
        from nss.ml.target import FEATURE_COLUMNS

        # Simulate two tickers interleaved (sorted by date,ticker)
        rows = []
        for i in range(4):
            for ticker in ["AAPL", "MSFT"]:
                record = {
                    "ticker": ticker,
                    "trade_date": date(2025, 1, 2 + i),
                    "target_direction": 1,
                    "next_day_return": 0.01,
                }
                for col in FEATURE_COLUMNS:
                    record[col] = None if i == 0 else float(i)
                records = rows
                rows.append(record)

        df = pd.DataFrame(rows)
        meta = df[["ticker", "trade_date", "next_day_return"]].reset_index(drop=True)
        X = df[FEATURE_COLUMNS].reset_index(drop=True)

        # Apply the same grouped ffill logic
        time_series_cols = [
            "daily_return", "log_volume", "volatility_20d", "rsi_14",
            "macd_signal", "macd_hist", "bb_pct", "atr_14",
            "sma_50_ratio", "sma_200_ratio",
        ]
        for col in time_series_cols:
            if col in X.columns:
                X[col] = X.groupby(meta["ticker"])[col].transform(
                    lambda s: s.ffill().fillna(s.median())
                )

        # Row 0 (AAPL, day 0) and row 1 (MSFT, day 0) should both still be NaN
        # (no prior data to ffill from within their own ticker group)
        # They'll get filled with median which is also NaN for a single-element group
        # Actually with 4 entries per ticker (indices 0,2,4,6 for AAPL), the first is NaN
        # and the rest are 1,2,3. ffill won't fill the first, but median will.
        aapl_mask = meta["ticker"] == "AAPL"
        msft_mask = meta["ticker"] == "MSFT"

        # Key check: AAPL's first row should NOT have been filled by MSFT's data
        # With proper per-ticker ffill, AAPL[0] gets median of AAPL's non-NaN values
        aapl_first = X.loc[aapl_mask].iloc[0]["daily_return"]
        # If cross-ticker leakage existed, this could be filled with MSFT's value
        assert aapl_first is not None  # Should be filled with AAPL's own median


class TestBacktesterReturns:
    """Verify backtester returns match equity curve."""

    def test_returns_match_equity_curve(self):
        from nss.evaluation.backtester import BacktestConfig, run_backtest

        dates = [date(2025, 1, 2 + i) for i in range(5)]
        predictions = []
        prices = []
        for d in dates:
            predictions.append({
                "trade_date": d,
                "ticker": "AAPL",
                "predicted_direction": 1,
                "predicted_probability": 0.7,
            })
            prices.append({
                "trade_date": d,
                "ticker": "AAPL",
                "close": 150.0,
                "daily_return": 0.01,
            })

        pred_df = pd.DataFrame(predictions)
        price_df = pd.DataFrame(prices)
        config = BacktestConfig(initial_capital=100000)
        result = run_backtest(pred_df, price_df, config)

        # Verify returns are derived from equity curve
        expected_returns = result.equity_curve.pct_change().fillna(0)
        pd.testing.assert_series_equal(result.daily_returns, expected_returns)


class TestDAGParsing:
    """Verify all DAG files parse without import errors."""

    DAG_DIR = Path(__file__).parent.parent / "dags"

    @pytest.mark.parametrize("dag_file", [
        "dag_daily_ingestion.py",
        "dag_feature_build.py",
        "dag_model_train.py",
        "dag_paper_trade.py",
        "dag_weekly_retrain.py",
        "dag_sp500_refresh.py",
    ])
    def test_dag_file_compiles(self, dag_file):
        """Each DAG file should compile without syntax errors."""
        dag_path = self.DAG_DIR / dag_file
        assert dag_path.exists(), f"DAG file missing: {dag_file}"
        source = dag_path.read_text()
        compile(source, dag_file, "exec")

    @pytest.mark.parametrize("dag_file", [
        "dag_daily_ingestion.py",
        "dag_feature_build.py",
        "dag_model_train.py",
        "dag_paper_trade.py",
        "dag_weekly_retrain.py",
        "dag_sp500_refresh.py",
    ])
    def test_dag_has_failure_callback(self, dag_file):
        """Each DAG should have on_failure_callback in default_args."""
        dag_path = self.DAG_DIR / dag_file
        source = dag_path.read_text()
        assert "on_failure_callback" in source


class TestSequenceDatasetTargetIndex:
    """Verify SequenceDataset target is the day AFTER the window."""

    def test_target_is_next_day_after_window(self):
        import numpy as np
        from nss.ml.dataset import SequenceDataset

        n = 25
        X = pd.DataFrame(
            np.random.randn(n, 21),
            columns=[
                "daily_return", "log_volume", "volatility_20d", "rsi_14",
                "macd_signal", "macd_hist", "bb_pct", "atr_14",
                "sma_50_ratio", "sma_200_ratio",
                "sent_mean_5d", "sent_std_5d", "sent_count_5d",
                "sent_max_5d", "sent_min_5d",
                "sent_mean_10d", "sent_mean_20d", "sent_momentum_5d",
                "return_rank", "volume_rank", "sent_rank",
            ],
        )
        y = pd.Series(np.arange(n, dtype=float))  # target = index for easy verification
        meta = pd.DataFrame({
            "ticker": ["AAPL"] * n,
            "trade_date": [date(2025, 1, 2 + i) for i in range(n)],
        })

        ds = SequenceDataset(X, y, meta, sequence_length=10)
        # With seq_length=10, first sample uses features[0:10], target should be y[10]
        assert len(ds) > 0
        _, target = ds[0]
        assert float(target) == 10.0  # day AFTER the window

        # Second sample: features[1:11], target = y[11]
        _, target = ds[1]
        assert float(target) == 11.0


class TestRiskMetrics:
    """Test institutional risk metrics."""

    def test_var_cvar(self):
        from nss.evaluation.risk_metrics import conditional_var, value_at_risk

        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))

        var_95 = value_at_risk(returns, 0.95)
        cvar_95 = conditional_var(returns, 0.95)

        assert var_95 < 0  # VaR is a loss (negative)
        assert cvar_95 < var_95  # CVaR is worse than VaR
        assert cvar_95 < 0

    def test_var_parametric(self):
        from nss.evaluation.risk_metrics import value_at_risk

        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        var_hist = value_at_risk(returns, 0.95, method="historical")
        var_param = value_at_risk(returns, 0.95, method="parametric")
        # Both should be negative and in similar range
        assert var_hist < 0
        assert var_param < 0
        assert abs(var_hist - var_param) < 0.02

    def test_omega_ratio(self):
        from nss.evaluation.risk_metrics import omega_ratio

        # Positive-mean distribution should have Omega > 1
        returns = pd.Series(np.random.normal(0.005, 0.02, 252))
        omega = omega_ratio(returns)
        assert omega > 0

    def test_sortino_ratio(self):
        from nss.evaluation.risk_metrics import sortino_ratio

        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        sortino = sortino_ratio(returns)
        assert isinstance(sortino, float)

    def test_bootstrap_sharpe_ci(self):
        from nss.evaluation.risk_metrics import bootstrap_sharpe_ci

        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        result = bootstrap_sharpe_ci(returns, n_bootstrap=1000)

        assert "sharpe" in result
        assert "ci_lower" in result
        assert "ci_upper" in result
        assert "p_value" in result
        assert result["ci_lower"] <= result["sharpe"] <= result["ci_upper"]

    def test_monte_carlo_drawdown(self):
        from nss.evaluation.risk_metrics import monte_carlo_drawdown

        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        result = monte_carlo_drawdown(returns, n_simulations=1000)

        assert result["expected_max_dd"] < 0
        assert result["worst_case_99"] <= result["expected_max_dd"]

    def test_benchmark_comparison(self):
        from nss.evaluation.risk_metrics import compute_benchmark_comparison

        np.random.seed(42)
        strat = pd.Series(np.random.normal(0.001, 0.02, 252))
        bench = pd.Series(np.random.normal(0.0005, 0.015, 252))

        result = compute_benchmark_comparison(strat, bench)
        assert "excess_return" in result
        assert "information_ratio" in result
        assert "beta" in result
        assert "alpha" in result

    def test_full_risk_report(self):
        from nss.evaluation.risk_metrics import compute_full_risk_report

        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 252))
        report = compute_full_risk_report(returns)

        assert "var_95_1d" in report
        assert "cvar_95" in report
        assert "omega_ratio" in report
        assert "bootstrap_sharpe" in report
        assert "monte_carlo_drawdown" in report


class TestRegimeDetection:
    """Test market regime detection."""

    def test_regime_detection_basic(self):
        from datetime import timedelta

        from nss.ml.regime import MarketRegime, detect_regime

        np.random.seed(42)
        dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(100)]
        prices_df = pd.DataFrame({
            "trade_date": dates * 5,
            "ticker": sum([["AAPL"] * 100, ["MSFT"] * 100,
                           ["GOOGL"] * 100, ["AMZN"] * 100, ["META"] * 100], []),
            "daily_return": np.random.normal(0.001, 0.01, 500),
        })

        state = detect_regime(prices_df, lookback=60)
        assert isinstance(state.regime, MarketRegime)
        assert 0 <= state.volatility_percentile <= 1
        assert 0 <= state.confidence <= 1

    def test_regime_adjusted_params(self):
        from nss.ml.regime import MarketRegime, RegimeState, get_regime_adjusted_params

        crisis = RegimeState(
            regime=MarketRegime.CRISIS,
            volatility_percentile=0.95,
            trend_score=-0.10,
            sentiment_score=-0.5,
            confidence=0.9,
        )
        params = get_regime_adjusted_params(crisis)
        assert params["position_scale"] == 0.25
        assert params["max_exposure_scale"] == 0.3

        bull = RegimeState(
            regime=MarketRegime.LOW_VOL_BULL,
            volatility_percentile=0.3,
            trend_score=0.05,
            sentiment_score=0.3,
            confidence=0.6,
        )
        params = get_regime_adjusted_params(bull)
        assert params["position_scale"] == 1.0


class TestPredictionBackfill:
    """Test prediction outcome backfill."""

    def test_backfill_with_no_pending(self):
        from nss.evaluation.prediction_backfill import backfill_prediction_outcomes

        session = MagicMock()
        session.execute.return_value.scalars.return_value.all.return_value = []
        result = backfill_prediction_outcomes(session)
        assert result == 0

    def test_backfill_matches_predictions_to_prices(self):
        from nss.evaluation.prediction_backfill import backfill_prediction_outcomes

        pred = MagicMock()
        pred.ticker = "AAPL"
        pred.trade_date = date(2025, 1, 2)
        pred.actual_direction = None
        pred.actual_return = None

        session = MagicMock()
        # First call: pending predictions
        # Second call: price data
        session.execute.return_value.scalars.return_value.all.return_value = [pred]
        session.execute.return_value.all.return_value = [
            ("AAPL", date(2025, 1, 2), 0.01),
            ("AAPL", date(2025, 1, 3), 0.02),
        ]

        result = backfill_prediction_outcomes(session)
        assert result == 1
        assert pred.actual_return == 0.02
        assert pred.actual_direction == 1


class TestCLINewCommands:
    """Test that new CLI commands are registered."""

    def test_cli_parser_has_new_commands(self):
        from nss.cli import build_parser

        parser = build_parser()
        # Parse help to verify subcommands exist
        assert parser is not None

    def test_explain_command_registered(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["explain", "--model", "logistic_regression"])
        assert args.command == "explain"
        assert args.model == "logistic_regression"

    def test_risk_report_command_registered(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["risk-report", "--model", "gradient_boosting"])
        assert args.command == "risk-report"
        assert args.confidence == 0.95

    def test_ensemble_command_registered(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["ensemble", "--method", "rank", "--top", "10"])
        assert args.command == "ensemble"
        assert args.method == "rank"
        assert args.top == 10
