"""Walk-forward (expanding window) backtest engine with purging.

At each forecast origin t (the close of day t) a model may only be trained
on rows whose target is already fully observed at t. The target of row s is
RV over s+1..s+h, which is known at the close of s+h. So the training set is

    rows s with s + h <= t        (the last h-1 rows before t are PURGED)

Without the purge, the 4 rows just before t would carry labels that contain
returns from after t: a classic, easy-to-miss leak with overlapping targets.

Models are re-estimated every ``refit_every`` origins. Between refits the
latest fitted model is applied to each new origin's up-to-date features.
"""
from __future__ import annotations

from typing import Callable, Protocol

import numpy as np
import pandas as pd

from . import config


class Forecaster(Protocol):
    def fit(self, train: pd.DataFrame) -> "Forecaster": ...
    def predict(self, rows: pd.DataFrame) -> np.ndarray: ...


def training_rows(df: pd.DataFrame, origin_pos: int, horizon: int) -> pd.DataFrame:
    """Rows whose h-day target is fully observed at the close of the origin."""
    return df.iloc[: origin_pos - horizon + 1]


def walk_forward(
    make_model: Callable[[], Forecaster],
    df: pd.DataFrame,
    target_col: str,
    start: str,
    refit_every: int = config.REFIT_EVERY,
    horizon: int = config.PRIMARY_HORIZON,
    min_train: int = 500,
    on_fit: Callable[[pd.Timestamp, Forecaster], None] | None = None,
) -> pd.Series:
    """Out-of-sample forecasts for every origin from ``start`` to the end of df."""
    origins = df.index[df.index >= pd.Timestamp(start)]
    forecasts = pd.Series(np.nan, index=origins, dtype=float)

    for b in range(0, len(origins), refit_every):
        block = origins[b : b + refit_every]
        origin_pos = df.index.get_loc(block[0])
        train = training_rows(df, origin_pos, horizon).dropna(subset=[target_col])
        if len(train) < min_train:
            raise ValueError(f"Only {len(train)} training rows at {block[0].date()}.")
        model = make_model().fit(train)
        if on_fit is not None:
            on_fit(block[0], model)
        forecasts.loc[block] = model.predict(df.loc[block])
    return forecasts
