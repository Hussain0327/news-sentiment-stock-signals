"""Walk-forward validation with expanding window."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import structlog

from nss.config import get_yaml_config

logger = structlog.get_logger(__name__)


@dataclass
class WalkForwardSplit:
    """A single walk-forward split."""

    fold: int
    train_start: date
    train_end: date
    val_start: date
    val_end: date
    test_start: date
    test_end: date


def generate_walk_forward_splits(
    dates: pd.Series,
) -> list[WalkForwardSplit]:
    """Generate walk-forward expanding window splits.

    Uses an expanding training window with fixed validation and test windows.
    """
    config = get_yaml_config().get("ml", {}).get("walk_forward", {})
    train_days = config.get("train_days", 504)
    val_days = config.get("val_days", 63)
    test_days = config.get("test_days", 21)
    step_days = config.get("step_days", 21)

    unique_dates = sorted(dates.unique())
    total_dates = len(unique_dates)
    min_required = train_days + val_days + test_days

    if total_dates < min_required:
        logger.warning(
            "insufficient_dates_for_walk_forward",
            available=total_dates,
            required=min_required,
        )
        return []

    splits = []
    fold = 0
    train_end_idx = train_days - 1

    while train_end_idx + val_days + test_days <= total_dates:
        val_start_idx = train_end_idx + 1
        val_end_idx = val_start_idx + val_days - 1
        test_start_idx = val_end_idx + 1
        test_end_idx = test_start_idx + test_days - 1

        if test_end_idx >= total_dates:
            break

        split = WalkForwardSplit(
            fold=fold,
            train_start=unique_dates[0],  # Expanding window
            train_end=unique_dates[train_end_idx],
            val_start=unique_dates[val_start_idx],
            val_end=unique_dates[val_end_idx],
            test_start=unique_dates[test_start_idx],
            test_end=unique_dates[test_end_idx],
        )
        splits.append(split)
        logger.info(
            "walk_forward_split",
            fold=fold,
            train=f"{split.train_start} -> {split.train_end}",
            val=f"{split.val_start} -> {split.val_end}",
            test=f"{split.test_start} -> {split.test_end}",
        )

        fold += 1
        train_end_idx += step_days

    logger.info("walk_forward_splits_generated", total_folds=len(splits))
    return splits


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    split: WalkForwardSplit,
) -> tuple[
    pd.DataFrame, pd.Series, pd.DataFrame,
    pd.DataFrame, pd.Series, pd.DataFrame,
    pd.DataFrame, pd.Series, pd.DataFrame,
]:
    """Split data according to a walk-forward split.

    Returns:
        (X_train, y_train, meta_train,
         X_val, y_val, meta_val,
         X_test, y_test, meta_test)
    """
    dates = meta["trade_date"]

    train_mask = (dates >= split.train_start) & (dates <= split.train_end)
    val_mask = (dates >= split.val_start) & (dates <= split.val_end)
    test_mask = (dates >= split.test_start) & (dates <= split.test_end)

    return (
        X[train_mask].reset_index(drop=True),
        y[train_mask].reset_index(drop=True),
        meta[train_mask].reset_index(drop=True),
        X[val_mask].reset_index(drop=True),
        y[val_mask].reset_index(drop=True),
        meta[val_mask].reset_index(drop=True),
        X[test_mask].reset_index(drop=True),
        y[test_mask].reset_index(drop=True),
        meta[test_mask].reset_index(drop=True),
    )
