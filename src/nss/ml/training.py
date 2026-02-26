"""PyTorch training loop with early stopping and model checkpointing."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import structlog
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from sqlalchemy.orm import Session

from nss.config import get_yaml_config
from nss.ml.dataset import SequenceDataset
from nss.ml.registry import save_model_run
from nss.ml.sequence_model import build_model
from nss.ml.target import load_feature_matrix
from nss.ml.walk_forward import WalkForwardSplit, generate_walk_forward_splits, split_data

logger = structlog.get_logger(__name__)

ARTIFACTS_DIR = (Path(__file__).parent.parent.parent.parent / "artifacts" / "models").resolve()


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    gradient_clip: float = 1.0,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def compute_metrics(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Compute classification metrics on a dataset."""
    model.eval()
    all_logits = []
    all_targets = []
    total_loss = 0.0
    n_batches = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        total_loss += loss.item()
        n_batches += 1

        all_logits.append(logits.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

    all_logits = np.concatenate(all_logits)
    all_targets = np.concatenate(all_targets)
    all_probs = 1 / (1 + np.exp(-all_logits))  # sigmoid
    all_preds = (all_probs >= 0.5).astype(int)

    metrics = {
        "loss": round(total_loss / max(n_batches, 1), 4),
        "accuracy": round(accuracy_score(all_targets, all_preds), 4),
        "f1": round(f1_score(all_targets, all_preds, zero_division=0), 4),
    }
    if len(set(all_targets.astype(int))) > 1:
        metrics["roc_auc"] = round(roc_auc_score(all_targets, all_probs), 4)

    return metrics


def train_sequence_model(
    session: Session,
    model_type: str = "lstm",
) -> list[dict]:
    """Train a sequence model using walk-forward validation.

    Args:
        session: Database session.
        model_type: 'lstm' or 'transformer'.

    Returns:
        List of per-fold results.
    """
    config = get_yaml_config().get("ml", {})
    train_config = config.get("training", {})
    model_config = config.get(model_type, {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("training_device", device=str(device))

    X, y, meta = load_feature_matrix(session)
    if X.empty:
        logger.error("no_feature_data")
        return []

    splits = generate_walk_forward_splits(meta["trade_date"])
    if not splits:
        return []

    seq_length = model_config.get("sequence_length", 20)
    batch_size = train_config.get("batch_size", 64)
    max_epochs = train_config.get("max_epochs", 100)
    patience = train_config.get("patience", 10)
    lr = train_config.get("learning_rate", 0.001)
    weight_decay = train_config.get("weight_decay", 0.01)
    gradient_clip = train_config.get("gradient_clip", 1.0)

    results = []
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for split in splits:
        (X_train, y_train, meta_train,
         X_val, y_val, meta_val,
         X_test, y_test, meta_test) = split_data(X, y, meta, split)

        if len(X_train) < seq_length * 2 or len(X_val) < seq_length:
            continue

        # Fit scaler on training data and transform all splits
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
        )
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val), columns=X_val.columns, index=X_val.index
        )

        # Create datasets
        train_dataset = SequenceDataset(X_train_scaled, y_train, meta_train, seq_length)
        val_dataset = SequenceDataset(X_val_scaled, y_val, meta_val, seq_length)

        if len(train_dataset) == 0 or len(val_dataset) == 0:
            continue

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Build model
        model = build_model(model_type, config).to(device)
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
        # Compute pos_weight for class imbalance
        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(max_epochs):
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, device, gradient_clip
            )
            val_metrics = compute_metrics(model, val_loader, criterion, device)
            scheduler.step(val_metrics["loss"])

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info("early_stopping", epoch=epoch, best_val_loss=best_val_loss)
                break

        # Restore best model
        if best_state:
            model.load_state_dict(best_state)

        # Final metrics
        val_metrics = compute_metrics(model, val_loader, criterion, device)

        test_metrics = {}
        if len(X_test) >= seq_length:
            X_test_scaled = pd.DataFrame(
                scaler.transform(X_test), columns=X_test.columns, index=X_test.index
            )
            test_dataset = SequenceDataset(X_test_scaled, y_test, meta_test, seq_length)
            if len(test_dataset) > 0:
                test_loader = DataLoader(test_dataset, batch_size=batch_size)
                test_metrics = compute_metrics(model, test_loader, criterion, device)

        # Save model and scaler
        version = f"{model_type}_fold{split.fold}"
        artifact_path = ARTIFACTS_DIR / f"{version}.pt"
        torch.save(model.state_dict(), artifact_path)
        scaler_path = artifact_path.with_suffix(".scaler.joblib")
        joblib.dump(scaler, scaler_path)
        logger.info("scaler_saved", path=str(scaler_path))

        # Save to registry
        hyperparams = {
            "model_type": model_type,
            "sequence_length": seq_length,
            **{k: v for k, v in model_config.items()},
        }
        all_metrics = {"val": val_metrics, "test": test_metrics}
        save_model_run(
            session=session,
            model_type=model_type,
            version=version,
            split=split,
            hyperparameters=hyperparams,
            metrics=all_metrics,
            artifact_path=str(artifact_path),
        )

        results.append({
            "fold": split.fold,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        })

        logger.info(
            "sequence_fold_complete",
            model=model_type,
            fold=split.fold,
            val_accuracy=val_metrics["accuracy"],
            val_auc=val_metrics.get("roc_auc"),
        )

    session.commit()
    return results
