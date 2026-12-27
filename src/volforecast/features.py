"""Predictor features. Every feature in row t uses data up to the close of t only.

tests/test_no_leakage.py enforces this: features computed on a truncated
history must equal features computed on the full history.

Feature groups
--------------
* HAR components: average squared return over 1, 5 and 22 days (Corsi 2009).
* Leverage: squared returns on down days only (negative semi-variance).
* Range-based variance: Parkinson (High/Low only), a less noisy daily proxy.
* VIX: market-implied 30-day volatility, the main exogenous information.

Why Parkinson and not Garman-Klass: Phase 1's data-quality table showed that
in 2000-2005 about 95% of ^GSPC Open prices on Yahoo simply equal the
previous Close (and 2012-2013 are partly affected). Garman-Klass needs a real
Open, so it would be biased in the training years. Parkinson uses only High
and Low, which are reliable over the whole sample. Garman-Klass + overnight
is kept only as a robustness TARGET in the clean 2019+ test period.

Volume is deliberately left out: Yahoo's index volume for ^GSPC is
unreliable (the old project hit a zero-volume day that produced inf).

Timing note: VIX settles at 4:15 pm ET, 15 minutes after the S&P 500 cash
close. Using the same-day VIX close is standard practice but is mentioned
in the README limitations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .proxies import daily_variance_proxies

LOG_FLOOR = 1e-4  # %^2; keeps log() finite on days with r_t = 0

FEATURE_DESCRIPTIONS = {
    "ret_pct": "Daily log return r_t in %",
    "abs_ret": "|r_t| in %",
    "rv_d": "HAR daily: r_t^2 (%^2)",
    "rv_w": "HAR weekly: mean of r^2 over t-4..t",
    "rv_m": "HAR monthly: mean of r^2 over t-21..t",
    "rv_neg_d": "Negative semi-variance: r_t^2 if r_t < 0 else 0",
    "rv_neg_w": "Mean negative semi-variance over t-4..t",
    "park_d": "Parkinson high-low variance on day t",
    "park_w": "Mean Parkinson variance over t-4..t",
    "park_m": "Mean Parkinson variance over t-21..t",
    "log_rv_d": "ln(rv_d + 1e-4)",
    "log_rv_w": "ln(rv_w + 1e-4)",
    "log_rv_m": "ln(rv_m + 1e-4)",
    "log_park_w": "ln(park_w + 1e-4)",
    "log_park_m": "ln(park_m + 1e-4)",
    "vix": "VIX close on day t (annualised implied vol, %)",
    "log_vix": "ln(VIX_t)",
    "vix_chg_1d": "ln(VIX_t / VIX_{t-1})",
    "vix_daily_var": "VIX_t^2 / 252: implied daily variance (%^2)",
    "vrp_proxy": "vix_daily_var - rv_m: variance risk premium proxy",
}


def build_features(market: pd.DataFrame) -> pd.DataFrame:
    proxies = daily_variance_proxies(market)
    r = market["ret_pct"]
    sq = proxies["sq_ret"]
    park = proxies["parkinson"]

    f = pd.DataFrame(index=market.index)
    f["ret_pct"] = r
    f["abs_ret"] = r.abs()

    f["rv_d"] = sq
    f["rv_w"] = sq.rolling(5).mean()
    f["rv_m"] = sq.rolling(22).mean()

    negative = sq.where(r < 0, 0.0)
    f["rv_neg_d"] = negative
    f["rv_neg_w"] = negative.rolling(5).mean()

    f["park_d"] = park
    f["park_w"] = park.rolling(5).mean()
    f["park_m"] = park.rolling(22).mean()

    for col in ("rv_d", "rv_w", "rv_m", "park_w", "park_m"):
        f[f"log_{col}"] = np.log(f[col] + LOG_FLOOR)

    vix = market["vix_close"]
    f["vix"] = vix
    f["log_vix"] = np.log(vix)
    f["vix_chg_1d"] = np.log(vix).diff()
    f["vix_daily_var"] = vix**2 / config.TRADING_DAYS
    f["vrp_proxy"] = f["vix_daily_var"] - f["rv_m"]

    return f[list(FEATURE_DESCRIPTIONS)]


def feature_dictionary() -> pd.DataFrame:
    return pd.DataFrame(
        {"feature": list(FEATURE_DESCRIPTIONS), "description": list(FEATURE_DESCRIPTIONS.values())}
    )
