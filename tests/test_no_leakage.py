"""Features must only use information available at the close of day t.

Truncation test: if a feature at row t used any future data, computing it on
history[:t] would give a different value than computing it on the full
history. So the two must match exactly for every row both contain.
"""
import numpy as np
import pandas as pd
import pytest

from volforecast import config
from volforecast.data import clean_market_data
from volforecast.dataset import FEATURE_COLUMNS, build_dataset
from volforecast.eda import pre_test_sample
from volforecast.features import build_features, feature_dictionary


@pytest.mark.parametrize("cut", [30, 120, 250])
def test_features_unchanged_by_future_data(market, cut):
    full = build_features(market)
    truncated = build_features(market.iloc[:cut])
    pd.testing.assert_frame_equal(truncated, full.iloc[:cut])


def test_feature_dictionary_covers_every_feature(market):
    documented = set(feature_dictionary()["feature"])
    assert documented == set(build_features(market).columns)


def test_dataset_has_no_feature_gaps_and_keeps_live_rows(market):
    ds = build_dataset(market)
    assert ds[FEATURE_COLUMNS].notna().all().all()
    assert np.isfinite(ds[FEATURE_COLUMNS].to_numpy()).all()
    # The last rows have features but no target yet: live forecast origins.
    assert ds["target_rv_5d"].iloc[-5:].isna().all()


def test_eda_sample_never_sees_the_test_period():
    idx = pd.bdate_range("2018-11-01", "2019-02-28")
    market = pd.DataFrame({"ret_pct": 1.0}, index=idx)
    dataset = pd.DataFrame({"target_rv_5d": 5.0, "target_gkon_1d": 1.0}, index=idx)

    market_eda, dataset_eda = pre_test_sample(market, dataset)

    assert market_eda.index.max() <= pd.Timestamp(config.VALIDATION_END)
    assert dataset_eda.index.max() <= pd.Timestamp(config.VALIDATION_END)
    # Targets whose window would reach into 2019 are blanked.
    assert dataset_eda["target_rv_5d"].iloc[-5:].isna().all()
    assert dataset_eda["target_rv_5d"].iloc[:-5].notna().all()
    assert dataset_eda["target_gkon_1d"].isna().sum() == 1


def test_returns_use_previous_close(synthetic_raw):
    gspc, vix = synthetic_raw
    market, _ = clean_market_data(gspc, vix)
    expected = 100 * np.log(gspc["Close"].iloc[5] / gspc["Close"].iloc[4])
    assert market.loc[gspc.index[5], "ret_pct"] == pytest.approx(expected)
