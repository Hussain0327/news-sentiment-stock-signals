"""PyTorch sequence models: LSTM and Lightweight Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from nss.ml.target import FEATURE_COLUMNS


class LSTMClassifier(nn.Module):
    """Bidirectional LSTM for binary direction classification.

    Architecture: 2-layer BiLSTM -> FC -> sigmoid
    ~50K parameters
    """

    def __init__(
        self,
        input_size: int = len(FEATURE_COLUMNS),
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        direction_factor = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * direction_factor, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch_size, sequence_length, input_size)

        Returns:
            logits: (batch_size,) — raw logits (use BCEWithLogitsLoss)
        """
        lstm_out, (h_n, _) = self.lstm(x)
        # Use the last time step's output
        last_output = lstm_out[:, -1, :]
        out = self.dropout(last_output)
        logits = self.fc(out).squeeze(-1)
        return logits


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    """Lightweight Transformer encoder for binary direction classification.

    Architecture: Linear projection -> Positional Encoding -> Transformer Encoder -> Pool -> FC
    ~30K parameters
    """

    def __init__(
        self,
        input_size: int = len(FEATURE_COLUMNS),
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )
        self.fc = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch_size, sequence_length, input_size)

        Returns:
            logits: (batch_size,) — raw logits
        """
        # Project input features to d_model dimensions
        x = self.input_projection(x)
        x = self.pos_encoding(x)

        # Transformer encoding
        encoded = self.transformer_encoder(x)

        # Mean pooling over sequence dimension
        pooled = encoded.mean(dim=1)
        out = self.dropout(pooled)
        logits = self.fc(out).squeeze(-1)
        return logits


def build_model(model_type: str, config: dict) -> nn.Module:
    """Factory function to build a sequence model.

    Args:
        model_type: 'lstm' or 'transformer'
        config: Model configuration from settings.yaml
    """
    if model_type == "lstm":
        model_config = config.get("lstm", {})
        return LSTMClassifier(
            hidden_size=model_config.get("hidden_size", 64),
            num_layers=model_config.get("num_layers", 2),
            dropout=model_config.get("dropout", 0.3),
            bidirectional=model_config.get("bidirectional", True),
        )
    elif model_type == "transformer":
        model_config = config.get("transformer", {})
        return TransformerClassifier(
            d_model=model_config.get("d_model", 64),
            nhead=model_config.get("nhead", 4),
            num_encoder_layers=model_config.get("num_encoder_layers", 2),
            dropout=model_config.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
