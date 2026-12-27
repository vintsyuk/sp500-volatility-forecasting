"""Targets must look strictly forward: row t uses returns t+1..t+h only."""
import numpy as np
import pandas as pd
import pytest

from volforecast import config
from volforecast.targets import build_targets, forward_sum


def test_forward_sum_matches_manual_calculation():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = forward_sum(x, 2)
    expected = pd.Series([5.0, 7.0, 9.0, 11.0, np.nan, np.nan])
    pd.testing.assert_series_equal(result, expected)


def test_rv5_equals_sum_of_next_five_squared_returns(market):
    targets = build_targets(market)
    t = 100
    manual = (market["ret_pct"].iloc[t + 1 : t + 6] ** 2).sum()
    assert targets["target_rv_5d"].iloc[t] == pytest.approx(manual)


@pytest.mark.parametrize("h", config.HORIZONS)
def test_last_h_rows_have_no_target(market, h):
    target = build_targets(market)[f"target_rv_{h}d"]
    assert target.iloc[-h:].isna().all()
    assert target.iloc[-h - 1 :].notna().iloc[0]


def test_target_ignores_today_and_the_past(market):
    """Changing data at or before t must not change the target at t."""
    t = market.index[150]
    base = build_targets(market).loc[t]

    changed = market.copy()
    past = changed.index <= t
    for col in ("ret_pct", "overnight_ret_pct", "intraday_ret_pct"):
        changed.loc[past, col] *= 7.0
    changed.loc[past, "High"] *= 1.05

    pd.testing.assert_series_equal(build_targets(changed).loc[t], base)


def test_target_reacts_to_the_future(market):
    """Sanity check of the test above: changing r_{t+1} must change the target."""
    t_pos = 150
    changed = market.copy()
    changed.iloc[t_pos + 1, changed.columns.get_loc("ret_pct")] += 5.0
    before = build_targets(market)["target_rv_5d"].iloc[t_pos]
    after = build_targets(changed)["target_rv_5d"].iloc[t_pos]
    assert after != pytest.approx(before)
