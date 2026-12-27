"""Hybrid econometric + ML forecasts.

Stacking hybrid (main hybrid)
    XGBoost gets every regular feature PLUS ln(GARCH forecast) as an input.
    The GARCH-family member is chosen on the validation period, and its
    forecasts used for training are themselves out-of-sample (produced by the
    walk-forward GARCH run). A GARCH fitted once on the whole sample and then
    used as a feature would leak future information into every training row.

Equal-weight combination (control)
    0.5 * GARCH + 0.5 * XGBoost. No weights are estimated, so nothing can be
    overfitted. Simple averages are famously hard to beat (the "forecast
    combination puzzle"), which makes this a fair test of whether stacking
    adds anything beyond averaging.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GARCH_FEATURE = "log_garch_fc"


def add_garch_feature(df: pd.DataFrame, garch_forecast: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out[GARCH_FEATURE] = np.log(garch_forecast.reindex(df.index))
    return out


def equal_weight_combination(a: pd.Series, b: pd.Series) -> pd.Series:
    return 0.5 * a + 0.5 * b
