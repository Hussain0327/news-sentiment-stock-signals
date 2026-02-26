"""Tests for ML models, dataset, walk-forward, and training utilities."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import torch

from nss.ml.dataset import SequenceDataset
from nss.ml.sequence_model import LSTMClassifier, TransformerClassifier, build_model
from nss.ml.target import FEATURE_COLUMNS
from nss.ml.walk_forward import WalkForwardSplit, generate_walk_forward_splits, split_data


class TestFeatureColumns:
    def test_feature_count(self):
        assert len(FEATURE_COLUMNS) == 21

    def test_feature_names(self):
        assert "daily_return" in FEATURE_COLUMNS
        assert "rsi_14" in FEATURE_COLUMNS
        assert "sent_mean_5d" in FEATURE_COLUMNS
        assert "return_rank" in FEATURE_COLUMNS


class TestSequenceDataset:
    def test_creates_sequences(self, sample_feature_matrix):
        X, y, meta = sample_feature_matrix
        ds = SequenceDataset(X, y, meta, sequence_length=10)
        assert len(ds) > 0

    def test_sequence_shape(self, sample_feature_matrix):
        X, y, meta = sample_feature_matrix
        ds = SequenceDataset(X, y, meta, sequence_length=10)
        x_seq, target = ds[0]
        assert x_seq.shape == (10, 21)
        assert target.shape == ()

    def test_target_is_binary(self, sample_feature_matrix):
        X, y, meta = sample_feature_matrix
        ds = SequenceDataset(X, y, meta, sequence_length=10)
        for i in range(min(20, len(ds))):
            _, target = ds[i]
            assert target.item() in (0.0, 1.0)

    def test_short_data_produces_fewer_sequences(self, sample_feature_matrix):
        X, y, meta = sample_feature_matrix
        ds_short = SequenceDataset(X[:30], y[:30], meta[:30], sequence_length=20)
        ds_long = SequenceDataset(X[:100], y[:100], meta[:100], sequence_length=20)
        assert len(ds_short) <= len(ds_long)


class TestLSTMClassifier:
    def test_forward_shape(self):
        model = LSTMClassifier(
            input_size=21, hidden_size=32, num_layers=1,
            dropout=0.0, bidirectional=True,
        )
        x = torch.randn(4, 10, 21)  # batch=4, seq=10, features=21
        logits = model(x)
        assert logits.shape == (4,)

    def test_output_is_finite(self):
        model = LSTMClassifier(input_size=21, hidden_size=32, num_layers=1)
        x = torch.randn(2, 10, 21)
        logits = model(x)
        assert torch.isfinite(logits).all()

    def test_training_step(self):
        model = LSTMClassifier(input_size=21, hidden_size=32, num_layers=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.BCEWithLogitsLoss()

        x = torch.randn(8, 10, 21)
        y = torch.randint(0, 2, (8,)).float()

        model.train()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        assert loss.item() > 0
        assert torch.isfinite(loss)


class TestTransformerClassifier:
    def test_forward_shape(self):
        model = TransformerClassifier(
            input_size=21, d_model=32, nhead=4,
            num_encoder_layers=1, dropout=0.0,
        )
        x = torch.randn(4, 10, 21)
        logits = model(x)
        assert logits.shape == (4,)

    def test_output_is_finite(self):
        model = TransformerClassifier(input_size=21, d_model=32, nhead=4)
        x = torch.randn(2, 10, 21)
        logits = model(x)
        assert torch.isfinite(logits).all()

    def test_training_step(self):
        model = TransformerClassifier(input_size=21, d_model=32, nhead=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.BCEWithLogitsLoss()

        x = torch.randn(8, 10, 21)
        y = torch.randint(0, 2, (8,)).float()

        model.train()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        assert loss.item() > 0
        assert torch.isfinite(loss)


class TestBuildModel:
    def test_build_lstm(self, patch_yaml_config):
        model = build_model("lstm", patch_yaml_config["ml"])
        assert isinstance(model, LSTMClassifier)

    def test_build_transformer(self, patch_yaml_config):
        model = build_model("transformer", patch_yaml_config["ml"])
        assert isinstance(model, TransformerClassifier)

    def test_build_unknown_raises(self, patch_yaml_config):
        with pytest.raises(ValueError, match="Unknown model type"):
            build_model("xgboost", patch_yaml_config["ml"])


class TestWalkForwardSplits:
    def test_generates_splits(self):
        # 700 unique dates = enough for 504 train + 63 val + 21 test
        dates = pd.Series([date(2023, 1, 1) + timedelta(days=i) for i in range(700)])
        splits = generate_walk_forward_splits(dates)
        assert len(splits) > 0

    def test_split_ordering(self):
        dates = pd.Series([date(2023, 1, 1) + timedelta(days=i) for i in range(700)])
        splits = generate_walk_forward_splits(dates)
        for s in splits:
            assert s.train_start < s.train_end
            assert s.train_end < s.val_start
            assert s.val_start < s.val_end
            assert s.val_end < s.test_start
            assert s.test_start <= s.test_end

    def test_insufficient_data_returns_empty(self):
        dates = pd.Series([date(2023, 1, 1) + timedelta(days=i) for i in range(100)])
        splits = generate_walk_forward_splits(dates)
        assert splits == []

    def test_expanding_window(self):
        dates = pd.Series([date(2023, 1, 1) + timedelta(days=i) for i in range(800)])
        splits = generate_walk_forward_splits(dates)
        if len(splits) >= 2:
            # All splits share the same train_start (expanding window)
            assert splits[0].train_start == splits[1].train_start
            # Later folds have later train_end
            assert splits[1].train_end > splits[0].train_end


class TestSplitData:
    def test_split_data_sizes(self, sample_feature_matrix):
        X, y, meta = sample_feature_matrix
        split = WalkForwardSplit(
            fold=0,
            train_start=meta["trade_date"].min(),
            train_end=meta["trade_date"].min() + timedelta(days=100),
            val_start=meta["trade_date"].min() + timedelta(days=101),
            val_end=meta["trade_date"].min() + timedelta(days=120),
            test_start=meta["trade_date"].min() + timedelta(days=121),
            test_end=meta["trade_date"].min() + timedelta(days=140),
        )
        result = split_data(X, y, meta, split)
        X_train, y_train, meta_train = result[0], result[1], result[2]
        X_val, y_val, meta_val = result[3], result[4], result[5]
        X_test, y_test, meta_test = result[6], result[7], result[8]

        assert len(X_train) == len(y_train) == len(meta_train)
        assert len(X_val) == len(y_val) == len(meta_val)
        assert len(X_test) == len(y_test) == len(meta_test)
        assert len(X_train) > 0

    def test_no_data_leak(self, sample_feature_matrix):
        X, y, meta = sample_feature_matrix
        split = WalkForwardSplit(
            fold=0,
            train_start=meta["trade_date"].min(),
            train_end=meta["trade_date"].min() + timedelta(days=100),
            val_start=meta["trade_date"].min() + timedelta(days=101),
            val_end=meta["trade_date"].min() + timedelta(days=120),
            test_start=meta["trade_date"].min() + timedelta(days=121),
            test_end=meta["trade_date"].min() + timedelta(days=140),
        )
        result = split_data(X, y, meta, split)
        meta_train, meta_val, meta_test = result[2], result[5], result[8]

        if len(meta_train) > 0 and len(meta_val) > 0:
            assert meta_train["trade_date"].max() < meta_val["trade_date"].min()
        if len(meta_val) > 0 and len(meta_test) > 0:
            assert meta_val["trade_date"].max() < meta_test["trade_date"].min()
