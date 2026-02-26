"""PyTorch dataset for sequence models — sliding windows of features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from nss.ml.target import FEATURE_COLUMNS


class SequenceDataset(Dataset):
    """Sliding window dataset for LSTM/Transformer models.

    Each sample is a (sequence_length, n_features) window of features
    with the target being the direction on the day after the window.
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        meta: pd.DataFrame,
        sequence_length: int = 20,
    ) -> None:
        assert len(X) == len(y) == len(meta), (
            f"Length mismatch: X={len(X)}, y={len(y)}, meta={len(meta)}"
        )
        self.sequence_length = sequence_length

        # Group by ticker and create sequences
        self.sequences: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []
        self.meta_records: list[dict] = []

        # Ensure data is sorted by ticker and date
        combined = X.copy()
        combined["_target"] = y.values
        combined["_ticker"] = meta["ticker"].values
        combined["_date"] = meta["trade_date"].values

        for ticker, group in combined.groupby("_ticker"):
            group = group.sort_values("_date").reset_index(drop=True)
            features = group[FEATURE_COLUMNS].values.astype(np.float32)
            targets = group["_target"].values.astype(np.float32)
            dates = group["_date"].values

            # Create sliding windows
            for i in range(len(group) - sequence_length):
                seq = features[i : i + sequence_length]
                target = targets[i + sequence_length - 1]  # Target for last day in window

                if np.isnan(target):
                    continue

                self.sequences.append(torch.from_numpy(seq))
                self.targets.append(torch.tensor(target, dtype=torch.float32))
                self.meta_records.append({
                    "ticker": ticker,
                    "trade_date": dates[i + sequence_length - 1],
                })

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.targets[idx]
