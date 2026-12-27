"""Loss functions, forecast tests and VaR backtests on known inputs."""
import numpy as np
import pandas as pd
import pytest

from volforecast.evaluation import diebold_mariano, mincer_zarnowitz, qlike
from volforecast.risk import (basel_zone, christoffersen_independence, dq_test, fhs_var_es, fz0_loss,
                              kupiec_pof, quantile_loss)


def test_qlike_is_zero_for_perfect_forecast_and_asymmetric():
    assert qlike(2.0, 2.0) == pytest.approx(0.0)
    # Under-predicting by 2x costs more than over-predicting by 2x.
    assert qlike(2.0, 1.0) > qlike(2.0, 4.0) > 0


def test_diebold_mariano_sign_and_symmetry():
    rng = np.random.default_rng(0)
    a = rng.random(500)
    b = a + 0.1 + rng.normal(0, 0.05, 500)  # b is clearly worse
    stat, p = diebold_mariano(a, b)
    assert stat < 0 and p < 0.01
    assert diebold_mariano(b, a)[0] == pytest.approx(-stat)


def test_mincer_zarnowitz_recovers_unbiased_forecast():
    rng = np.random.default_rng(1)
    f = rng.uniform(1, 5, 2000)
    y = f + rng.normal(0, 0.5, 2000)
    out = mincer_zarnowitz(y, f)
    assert out["mz_b"] == pytest.approx(1.0, abs=0.05)
    assert out["mz_pvalue_a0_b1"] > 0.01


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    good = np.zeros(1000, dtype=int); good[::100] = 1   # exactly 1%
    bad = np.zeros(1000, dtype=int); bad[::20] = 1      # 5%
    assert kupiec_pof(good, 0.01)[1] > 0.9
    assert kupiec_pof(bad, 0.01)[1] < 1e-6
    assert kupiec_pof(np.zeros(1000, dtype=int), 0.01)[1] < 0.05  # zero hits is suspicious too


def test_christoffersen_detects_clustering():
    clustered = np.zeros(1000, dtype=int); clustered[500:510] = 1
    spread = np.zeros(1000, dtype=int); spread[::100] = 1
    assert christoffersen_independence(clustered)[1] < 0.01
    assert christoffersen_independence(spread)[1] > 0.05


def test_quantile_loss_known_values_and_minimum():
    # No exception: alpha * distance. Exception: (1 - alpha) * excess loss.
    assert quantile_loss(np.array([0.0, -3.0]), np.array([2.0, 2.0]), 0.01) == pytest.approx([0.02, 0.99])
    r = np.random.default_rng(3).standard_normal(200_000)
    loss = {v: quantile_loss(r, v, 0.01).mean() for v in (1.8, 2.326, 2.9)}
    assert min(loss, key=loss.get) == 2.326


def test_fz0_loss_is_lowest_at_true_var_and_es():
    r = np.random.default_rng(4).standard_normal(200_000)
    true = fz0_loss(r, 1.96, 2.338, 0.025).mean()
    for var, es in ((1.5, 2.338), (2.5, 2.6), (1.96, 2.0), (1.96, 2.8)):
        assert true < fz0_loss(r, var, es, 0.025).mean()


def test_dq_detects_clustering():
    var = 1 + np.random.default_rng(5).random(2000)
    clustered = np.zeros(2000, dtype=int); clustered[500:520] = 1
    spread = np.zeros(2000, dtype=int); spread[50::100] = 1
    assert dq_test(clustered, var, 0.01) < 0.01
    assert dq_test(spread, var, 0.01) > 0.05


def test_basel_zones():
    assert [basel_zone(x) for x in (0, 4, 5, 9, 10)] == ["green", "green", "yellow", "yellow", "red"]


def test_fhs_uses_only_past_surprises():
    idx = pd.bdate_range("2015-01-01", periods=800)
    rng = np.random.default_rng(2)
    sigma = pd.Series(1.0, index=idx)
    ret = pd.Series(rng.standard_normal(800), index=idx)
    eval_idx = idx[600:]
    base = fhs_var_es(sigma, ret, eval_idx)
    changed = ret.copy()
    changed.iloc[700:] = -50.0  # extreme future returns
    after = fhs_var_es(sigma, changed, eval_idx)
    # Origins up to 699 only know z up to origin 698, which uses r at 699.
    pd.testing.assert_frame_equal(after.iloc[:100], base.iloc[:100])
    assert base["var99"].iloc[50] == pytest.approx(2.33, abs=0.35)
