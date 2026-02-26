"""Tests for nss.ml.loader — model loading and batch prediction."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from nss.ml.loader import load_model, predict_batch
from nss.ml.target import FEATURE_COLUMNS


class TestLoadModel:
    """Tests for load_model()."""

    def test_raises_when_run_id_not_found(self):
        session = MagicMock()
        session.get.return_value = None
        with pytest.raises(ValueError, match="Model run 999 not found"):
            load_model(session, run_id=999)

    @patch("nss.ml.registry.get_active_model")
    def test_raises_when_no_active_model(self, mock_get_active):
        mock_get_active.return_value = None
        session = MagicMock()
        with pytest.raises(ValueError, match="No active model found"):
            load_model(session)

    @patch("nss.ml.registry.get_active_model")
    def test_raises_when_no_active_model_with_type(self, mock_get_active):
        mock_get_active.return_value = None
        session = MagicMock()
        with pytest.raises(ValueError, match="for type 'lstm'"):
            load_model(session, model_type="lstm")

    @patch("nss.ml.registry.get_active_model")
    def test_raises_when_artifact_missing(self, mock_get_active):
        model_run = MagicMock()
        model_run.model_type = "logistic_regression"
        model_run.artifact_path = "/nonexistent/path.joblib"
        mock_get_active.return_value = model_run
        session = MagicMock()

        with pytest.raises(FileNotFoundError, match="Model artifact not found"):
            load_model(session)

    @patch("nss.ml.registry.get_active_model")
    @patch("nss.ml.loader.joblib.load")
    def test_loads_sklearn_model(self, mock_joblib, mock_get_active, tmp_path):
        artifact = tmp_path / "model.joblib"
        artifact.touch()

        model_run = MagicMock()
        model_run.model_type = "logistic_regression"
        model_run.model_version = "lr_fold0"
        model_run.artifact_path = str(artifact)
        mock_get_active.return_value = model_run

        mock_pipeline = MagicMock()
        mock_joblib.return_value = mock_pipeline

        session = MagicMock()
        model, run = load_model(session)

        assert model is mock_pipeline
        assert run is model_run
        mock_joblib.assert_called_once_with(artifact)

    @patch("nss.ml.registry.get_active_model")
    @patch("nss.ml.loader.build_model")
    @patch("nss.ml.loader.torch.load")
    @patch("nss.ml.loader.get_yaml_config")
    def test_loads_pytorch_model(self, mock_config, mock_torch_load, mock_build, mock_get_active, tmp_path):
        artifact = tmp_path / "model.pt"
        artifact.touch()

        model_run = MagicMock()
        model_run.model_type = "lstm"
        model_run.model_version = "lstm_fold0"
        model_run.artifact_path = str(artifact)
        mock_get_active.return_value = model_run

        mock_config.return_value = {"ml": {"lstm": {}}}
        mock_net = MagicMock()
        mock_build.return_value = mock_net

        session = MagicMock()
        model, run = load_model(session)

        assert model is mock_net
        assert run is model_run
        mock_net.eval.assert_called_once()

    def test_raises_for_unknown_model_type(self, tmp_path):
        artifact = tmp_path / "model.xyz"
        artifact.touch()

        model_run = MagicMock()
        model_run.model_type = "unknown_type"
        model_run.artifact_path = str(artifact)

        session = MagicMock()
        session.get.return_value = model_run

        with pytest.raises(ValueError, match="Unknown model type"):
            load_model(session, run_id=1)


class TestPredictBatch:
    """Tests for predict_batch()."""

    def _make_feature_df(self, n: int = 5) -> pd.DataFrame:
        data = {"ticker": [f"T{i}" for i in range(n)]}
        for col in FEATURE_COLUMNS:
            data[col] = np.random.randn(n)
        return pd.DataFrame(data)

    def test_sklearn_predict(self):
        model = MagicMock()
        model.predict_proba.return_value = np.array([[0.3, 0.7], [0.6, 0.4], [0.2, 0.8]])

        model_run = MagicMock()
        model_run.model_type = "logistic_regression"

        feature_df = self._make_feature_df(3)
        result = predict_batch(model, feature_df, model_run)

        assert len(result) == 3
        assert list(result.columns) == ["ticker", "predicted_direction", "predicted_probability"]
        assert result["predicted_direction"].tolist() == [1, 0, 1]
        np.testing.assert_allclose(result["predicted_probability"].values, [0.7, 0.4, 0.8])

    def test_unknown_model_type_raises(self):
        model_run = MagicMock()
        model_run.model_type = "unknown"
        feature_df = self._make_feature_df(2)

        with pytest.raises(ValueError, match="Unknown model type"):
            predict_batch(MagicMock(), feature_df, model_run)

    def test_pytorch_no_session_returns_default(self):
        model_run = MagicMock()
        model_run.model_type = "lstm"

        feature_df = self._make_feature_df(3)
        result = predict_batch(MagicMock(), feature_df, model_run, session=None)

        # Without session, PyTorch defaults to 0.5 probability
        np.testing.assert_allclose(result["predicted_probability"].values, [0.5, 0.5, 0.5])


class TestCLIParsing:
    """Tests for CLI argument parsing."""

    def test_parser_no_args_returns_none_command(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args([])
        assert args.command is None

    def test_train_command(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["train", "--model", "lstm"])
        assert args.command == "train"
        assert args.model == "lstm"

    def test_backtest_command_with_run_id(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["backtest", "--run-id", "42"])
        assert args.command == "backtest"
        assert args.run_id == 42

    def test_compare_command(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["compare"])
        assert args.command == "compare"

    def test_predict_command(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["predict", "--model", "logistic_regression", "--date", "2025-01-15", "--top", "10"])
        assert args.command == "predict"
        assert args.model == "logistic_regression"
        assert args.date == "2025-01-15"
        assert args.top == 10

    def test_features_command(self):
        from nss.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["features", "--start", "2024-01-01", "--tickers", "AAPL,MSFT"])
        assert args.command == "features"
        assert args.start == "2024-01-01"
        assert args.tickers == "AAPL,MSFT"

    def test_train_invalid_model_type(self):
        from nss.cli import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["train", "--model", "invalid_model"])

    def test_train_requires_model(self):
        from nss.cli import build_parser

        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["train"])
