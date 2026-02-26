"""Model loading and batch prediction utilities."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import structlog
import torch
from sqlalchemy import select
from sqlalchemy.orm import Session

from nss.config import get_yaml_config
from nss.ml.sequence_model import build_model
from nss.ml.target import FEATURE_COLUMNS
from nss.models.features import FeatureRow
from nss.models.ml import ModelRun

logger = structlog.get_logger(__name__)


def load_model(
    session: Session,
    model_type: str | None = None,
    run_id: int | None = None,
) -> tuple[object, ModelRun]:
    """Load a trained model from the registry.

    Args:
        session: Database session.
        model_type: Model type to load (uses active model of that type).
        run_id: Specific model run ID to load.

    Returns:
        (model, model_run) tuple.

    Raises:
        ValueError: If no model is found.
    """
    from nss.ml.registry import get_active_model

    if run_id is not None:
        model_run = session.get(ModelRun, run_id)
        if model_run is None:
            raise ValueError(f"Model run {run_id} not found")
    else:
        model_run = get_active_model(session, model_type=model_type)
        if model_run is None:
            raise ValueError(
                f"No active model found" + (f" for type '{model_type}'" if model_type else "")
            )

    artifact_path = Path(model_run.artifact_path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")

    if model_run.model_type in ("logistic_regression", "gradient_boosting"):
        model = joblib.load(artifact_path)
    elif model_run.model_type in ("lstm", "transformer"):
        config = get_yaml_config().get("ml", {})
        model = build_model(model_run.model_type, config)
        model.load_state_dict(torch.load(artifact_path, map_location="cpu", weights_only=True))
        model.eval()

        # Load scaler if available
        scaler_path = artifact_path.with_suffix(".scaler.joblib")
        if scaler_path.exists():
            model._nss_scaler = joblib.load(scaler_path)
            logger.info("scaler_loaded", path=str(scaler_path))
        else:
            model._nss_scaler = None
            logger.warning("no_scaler_found", model_type=model_run.model_type)
    else:
        raise ValueError(f"Unknown model type: {model_run.model_type}")

    logger.info(
        "model_loaded",
        model_type=model_run.model_type,
        version=model_run.model_version,
        artifact=str(artifact_path),
    )
    return model, model_run


def predict_batch(
    model: object,
    feature_df: pd.DataFrame,
    model_run: ModelRun,
    session: Session | None = None,
) -> pd.DataFrame:
    """Run batch inference and return predictions with probabilities.

    Args:
        model: Loaded model (sklearn Pipeline or PyTorch nn.Module).
        feature_df: DataFrame with FEATURE_COLUMNS + 'ticker' column.
        model_run: ModelRun record (for model type info).
        session: Database session (needed for PyTorch sequence history).

    Returns:
        DataFrame with columns [ticker, predicted_direction, predicted_probability].
    """
    tickers = feature_df["ticker"].values

    if model_run.model_type in ("logistic_regression", "gradient_boosting"):
        X = feature_df[FEATURE_COLUMNS].fillna(0)
        probs = model.predict_proba(X)[:, 1]
    elif model_run.model_type in ("lstm", "transformer"):
        probs = _predict_pytorch(model, feature_df, model_run, session)
    else:
        raise ValueError(f"Unknown model type: {model_run.model_type}")

    results = pd.DataFrame({
        "ticker": tickers,
        "predicted_direction": (probs >= 0.5).astype(int),
        "predicted_probability": probs,
    })
    return results


def _predict_pytorch(
    model: torch.nn.Module,
    feature_df: pd.DataFrame,
    model_run: ModelRun,
    session: Session | None,
) -> np.ndarray:
    """Run PyTorch sequence model inference."""
    config = get_yaml_config().get("ml", {})
    seq_length = config.get(model_run.model_type, {}).get("sequence_length", 20)
    scaler = getattr(model, "_nss_scaler", None)

    probs = np.full(len(feature_df), 0.5)

    if session is None:
        logger.warning("no_session_for_pytorch_history")
        return probs

    trade_date = feature_df.get("trade_date")
    if trade_date is not None and len(trade_date) > 0:
        max_date = pd.Timestamp(trade_date.max()).date()
    else:
        from datetime import date
        max_date = date.today()

    # Batch query: fetch recent history for all tickers at once
    unique_tickers = feature_df["ticker"].unique().tolist()
    hist_stmt = (
        select(FeatureRow)
        .where(
            FeatureRow.ticker.in_(unique_tickers),
            FeatureRow.trade_date <= max_date,
        )
        .order_by(FeatureRow.ticker, FeatureRow.trade_date.desc())
    )
    all_hist_rows = session.execute(hist_stmt).scalars().all()

    # Group by ticker
    hist_by_ticker: dict[str, list] = {}
    for hr in all_hist_rows:
        hist_by_ticker.setdefault(hr.ticker, []).append(hr)

    # Set model to evaluation mode
    model.train(False)
    for idx, (i, row_data) in enumerate(feature_df.iterrows()):
        ticker = row_data["ticker"]
        hist_rows = hist_by_ticker.get(ticker, [])[:seq_length]
        if len(hist_rows) < seq_length:
            continue

        hist_features = []
        for hr in reversed(hist_rows):
            feat = [getattr(hr, col, 0) or 0 for col in FEATURE_COLUMNS]
            hist_features.append(feat)

        x_arr = np.array([hist_features], dtype=np.float32)

        # Apply scaler if available
        if scaler is not None:
            original_shape = x_arr.shape
            x_arr = scaler.transform(x_arr.reshape(-1, x_arr.shape[-1]))
            x_arr = x_arr.reshape(original_shape)

        x_tensor = torch.tensor(x_arr, dtype=torch.float32)
        with torch.no_grad():
            logit = model(x_tensor)
            prob = torch.sigmoid(logit).item()
        probs[idx] = prob

    return probs
