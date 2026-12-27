"""The walk-forward engine and the models must never see the future."""
import numpy as np
import pandas as pd
import pytest

from volforecast.backtest import training_rows, walk_forward
from volforecast.dataset import build_dataset
from volforecast.models.baselines import ewma_forecast
from volforecast.models.garch import garch_walk_forward
from volforecast.models.ml import purged_folds


class SpyModel:
    """Records the training rows it receives and checks them against the origin."""

    seen: list = []

    def fit(self, train):
        SpyModel.seen.append(train.index.max())
        return self

    def predict(self, rows):
        return np.ones(len(rows))


def test_training_rows_are_purged():
    idx = pd.bdate_range("2020-01-01", periods=30)
    df = pd.DataFrame({"x": range(30)}, index=idx)
    train = training_rows(df, origin_pos=20, horizon=5)
    # Row 15's target uses rows 16..20, all known at the close of row 20.
    assert train.index[-1] == idx[15]


def test_walk_forward_never_trains_on_unobserved_targets(market):
    ds = build_dataset(market)
    SpyModel.seen = []
    start = ds.index[200]
    walk_forward(SpyModel, ds, "target_rv_5d", start=start, refit_every=10, horizon=5, min_train=50)
    origins = ds.index[ds.index >= start][::10]
    for origin, last_train in zip(origins, SpyModel.seen):
        assert ds.index.get_loc(last_train) <= ds.index.get_loc(origin) - 5


def test_last_validation_targets_are_purged():
    """Validation rows whose 5-day target reaches into the test period are excluded."""
    from volforecast import config
    from volforecast.forecasting import period_labels

    idx = pd.bdate_range("2018-12-01", "2019-01-31")
    labels = pd.Series(period_labels(idx, horizon=5), index=idx)
    assert (labels.loc[: "2018-12-31"].iloc[-5:] == "purged").all()
    assert labels.loc[: "2018-12-31"].iloc[-6] == "validation"
    assert (labels.loc[config.TEST_START :] == "test").all()


def test_purged_folds_leave_a_gap():
    for train_end, val_start, _ in purged_folds(1000, 4, horizon=5):
        assert val_start - train_end == 4  # rows val_start-4 .. val_start-1 dropped


def test_ewma_is_causal(market):
    full = ewma_forecast(market)
    part = ewma_forecast(market.iloc[:150])
    pd.testing.assert_series_equal(part, full.iloc[:150])


def test_egarch_simulation_is_reproducible():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2010-01-01", periods=700)
    r = pd.Series(rng.standard_t(6, 700), index=idx)
    a, _ = garch_walk_forward(r, "EGARCH", start=idx[650], refit_every=25, simulations=100)
    b, _ = garch_walk_forward(r, "EGARCH", start=idx[650], refit_every=25, simulations=100)
    pd.testing.assert_series_equal(a, b)


def test_garch_forecast_unchanged_by_future_returns():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2010-01-01", periods=900)
    r = pd.Series(rng.standard_t(6, 900), index=idx)
    start = idx[800]
    full, _ = garch_walk_forward(r, "GARCH", start=start, refit_every=50)
    shocked = r.copy()
    shocked.iloc[850:] *= 5  # change the future of origins before 850
    part, _ = garch_walk_forward(shocked, "GARCH", start=start, refit_every=50)
    pd.testing.assert_series_equal(part.iloc[:50], full.iloc[:50])
    assert not np.allclose(part.iloc[50:], full.iloc[50:])
