"""Shared test fixtures: synthetic market data, so tests never need the network."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volforecast.data import clean_market_data  # noqa: E402


@pytest.fixture
def synthetic_raw():
    rng = np.random.default_rng(0)
    n = 300
    idx = pd.bdate_range("2010-01-01", periods=n, name="Date")
    returns = rng.standard_t(5, n) * 0.01
    close = 100 * np.exp(np.cumsum(returns))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    gspc = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1e9}, index=idx
    )
    vix_close = np.clip(20 + np.cumsum(rng.normal(0, 0.5, n)), 9, 80)
    vix = pd.DataFrame(
        {"Open": vix_close, "High": vix_close, "Low": vix_close, "Close": vix_close, "Volume": 0.0},
        index=idx,
    )
    return gspc, vix


@pytest.fixture
def market(synthetic_raw):
    cleaned, _ = clean_market_data(*synthetic_raw)
    return cleaned
