"""Forward-looking forecast targets.

A row dated t holds information up to the close of day t. Its target is the
realized variance of the NEXT h days:

    RV_{t,h} = sum_{i=1..h} r_{t+i}^2        (%^2, summed over h days)

This is the fix for the old project, whose target at t+1 was a backward
5-day window that already contained 4 known returns.

The last h rows have no target (their future has not happened yet). They are
kept in the dataset because they are the live forecast origins.
"""
from __future__ import annotations

import pandas as pd

from . import config
from .proxies import daily_variance_proxies


def forward_sum(x: pd.Series, h: int) -> pd.Series:
    """sum_{i=1..h} x_{t+i}. NaN when any of the h future values is missing."""
    total = x.shift(-1)
    for i in range(2, h + 1):
        total = total + x.shift(-i)
    return total


def build_targets(market: pd.DataFrame, horizons=config.HORIZONS) -> pd.DataFrame:
    proxies = daily_variance_proxies(market)
    out = pd.DataFrame(index=market.index)
    for h in horizons:
        # Primary target: close-to-close squared returns.
        out[f"target_rv_{h}d"] = forward_sum(proxies["sq_ret"], h)
        # Robustness target: range-based (less noisy, needs a good Open price).
        out[f"target_gkon_{h}d"] = forward_sum(proxies["gk_overnight"], h)
    return out


def variance_to_annual_vol(variance: pd.Series, h: int) -> pd.Series:
    """Convert an h-day variance in %^2 into annualised volatility in %."""
    return (config.TRADING_DAYS / h * variance) ** 0.5
