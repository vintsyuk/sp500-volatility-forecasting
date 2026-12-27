"""Assemble and load the model-ready table (features + targets + split label).

Later phases should load data ONLY through ``load_dataset()`` / ``load_market()``
so every model sees exactly the same rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import FEATURE_DESCRIPTIONS, build_features
from .targets import build_targets

FEATURE_COLUMNS = list(FEATURE_DESCRIPTIONS)


def target_column(h: int = config.PRIMARY_HORIZON, proxy: str = "rv") -> str:
    """Name of a target column, e.g. target_column(5) -> 'target_rv_5d'."""
    return f"target_{proxy}_{h}d"


def assign_split(index: pd.DatetimeIndex) -> np.ndarray:
    train_end = pd.Timestamp(config.TRAIN_END)
    val_end = pd.Timestamp(config.VALIDATION_END)
    return np.where(index <= train_end, "train", np.where(index <= val_end, "validation", "test"))


def build_dataset(market: pd.DataFrame) -> pd.DataFrame:
    """Features (known at t) + forward targets (t+1..t+h) + split label.

    Warm-up rows without a complete feature set are dropped. Rows at the end
    without a target are kept: they are the live forecast origins.

    Note: the split label alone does not prevent leakage across the boundary,
    because a 5-day target near the end of 'train' overlaps 'validation'.
    The backtest engine (Phase 2) purges h-1 rows at every boundary.
    """
    features = build_features(market)
    targets = build_targets(market)
    df = features.join(targets)
    df = df.dropna(subset=FEATURE_COLUMNS)
    df.insert(0, "split", assign_split(df.index))
    return df


def load_market() -> pd.DataFrame:
    return pd.read_csv(config.MARKET_DATA_CSV, index_col="Date", parse_dates=True)


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(config.FEATURES_TARGETS_CSV, index_col="Date", parse_dates=True)
