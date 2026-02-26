"""Bayesian hyperparameter optimization for PyTorch models using Optuna."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import structlog
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader

from nss.ml.dataset import SequenceDataset
from nss.ml.sequence_model import build_model
from nss.ml.target import FEATURE_COLUMNS

logger = structlog.get_logger(__name__)


def optuna_optimize_pytorch(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    meta_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    meta_val: pd.DataFrame,
    model_type: str = "lstm",
    n_trials: int = 30,
    max_epochs: int = 50,
    patience: int = 5,
) -> dict:
    """Run Bayesian hyperparameter search with Optuna.

    Uses time-series-valid validation (no shuffling).

    Args:
        X_train, y_train, meta_train: Training data.
        X_val, y_val, meta_val: Validation data (temporally after training).
        model_type: 'lstm' or 'transformer'.
        n_trials: Number of Optuna trials.
        max_epochs: Max training epochs per trial.
        patience: Early stopping patience.

    Returns:
        Dict with best hyperparameters and trial results.
    """
    import optuna
    from optuna.pruners import MedianPruner

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit scaler on training data
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train[FEATURE_COLUMNS]),
        columns=FEATURE_COLUMNS,
        index=X_train.index,
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val[FEATURE_COLUMNS]),
        columns=FEATURE_COLUMNS,
        index=X_val.index,
    )

    def objective(trial: optuna.Trial) -> float:
        # Sample hyperparameters
        if model_type == "lstm":
            config = {
                "ml": {
                    "lstm": {
                        "hidden_size": trial.suggest_categorical(
                            "hidden_size", [32, 64, 128]
                        ),
                        "num_layers": trial.suggest_int("num_layers", 1, 3),
                        "bidirectional": trial.suggest_categorical(
                            "bidirectional", [True, False]
                        ),
                        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
                        "sequence_length": trial.suggest_categorical(
                            "sequence_length", [10, 20, 30]
                        ),
                    }
                }
            }
            seq_length = config["ml"]["lstm"]["sequence_length"]
        else:
            config = {
                "ml": {
                    "transformer": {
                        "d_model": trial.suggest_categorical(
                            "d_model", [32, 64, 128]
                        ),
                        "nhead": trial.suggest_categorical("nhead", [2, 4, 8]),
                        "num_encoder_layers": trial.suggest_int(
                            "num_encoder_layers", 1, 3
                        ),
                        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
                        "sequence_length": trial.suggest_categorical(
                            "sequence_length", [10, 20, 30]
                        ),
                    }
                }
            }
            seq_length = config["ml"]["transformer"]["sequence_length"]
            # Ensure d_model is divisible by nhead
            d_model = config["ml"]["transformer"]["d_model"]
            nhead = config["ml"]["transformer"]["nhead"]
            if d_model % nhead != 0:
                return float("inf")

        lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

        # Create datasets
        train_ds = SequenceDataset(X_train_scaled, y_train, meta_train, seq_length)
        val_ds = SequenceDataset(X_val_scaled, y_val, meta_val, seq_length)

        if len(train_ds) == 0 or len(val_ds) == 0:
            return float("inf")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        # Build model
        n_features = len(FEATURE_COLUMNS)
        model = build_model(model_type, config).to(device)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        pos_weight = torch.tensor(
            [n_neg / max(n_pos, 1)], dtype=torch.float32
        ).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_val_auc = 0.0
        no_improve = 0

        for epoch in range(max_epochs):
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            # Validate
            model.train(False)
            all_logits, all_targets = [], []
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(device)
                    logits = model(X_batch)
                    all_logits.append(logits.cpu().numpy())
                    all_targets.append(y_batch.numpy())

            logits_arr = np.concatenate(all_logits)
            targets_arr = np.concatenate(all_targets)
            probs = 1 / (1 + np.exp(-logits_arr))

            if len(set(targets_arr.astype(int))) > 1:
                val_auc = roc_auc_score(targets_arr, probs)
            else:
                val_auc = 0.5

            # Report to Optuna for pruning
            trial.report(val_auc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        return best_val_auc

    # Run optimization
    study = optuna.create_study(
        direction="maximize",
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    result = {
        "best_params": study.best_params,
        "best_value": study.best_value,
        "n_trials": len(study.trials),
        "n_pruned": len([
            t for t in study.trials
            if t.state == optuna.trial.TrialState.PRUNED
        ]),
    }

    logger.info(
        "optuna_optimization_complete",
        model_type=model_type,
        best_auc=round(study.best_value, 4),
        best_params=study.best_params,
    )

    return result
