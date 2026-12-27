"""Phase 5: forecast evaluation.

Loss functions (Patton 2011)
    The target is a NOISY proxy of latent variance. Only some losses rank
    models the same way against the proxy as against the true variance.
    MSE on variance and QLIKE are robust; MAE/RMSE on volatility are not.

    QLIKE(y, f) = y/f - ln(y/f) - 1   (>= 0, = 0 when f = y)
    It depends only on the ratio y/f and punishes UNDER-prediction of risk
    much more than over-prediction, which matches risk management.

Tests
    Mincer-Zarnowitz   y = a + b f + e; unbiased forecast -> a = 0, b = 1.
    Diebold-Mariano    is the mean loss difference between two models zero?
                       5-day targets overlap, so loss differences are
                       autocorrelated: Newey-West variance with h-1 = 4 lags
                       and the Harvey-Leybourne-Newbold small-sample correction.
    Model Confidence Set (Hansen, Lunde & Nason 2011): the set of models that
                       cannot be statistically distinguished from the best,
                       controlling for multiple comparisons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import config


def qlike(y, f):
    ratio = np.asarray(y, dtype=float) / np.asarray(f, dtype=float)
    return ratio - np.log(ratio) - 1.0


def squared_error(y, f):
    return (np.asarray(y, dtype=float) - np.asarray(f, dtype=float)) ** 2


def annual_vol(variance, horizon: int = config.PRIMARY_HORIZON):
    return np.sqrt(config.TRADING_DAYS / horizon * np.asarray(variance, dtype=float))


def mincer_zarnowitz(y, f, lags: int = config.DM_LAGS) -> dict:
    res = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(f, float))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    joint = res.f_test("const = 0, x1 = 1")
    return {"mz_a": res.params[0], "mz_b": res.params[1], "mz_r2": res.rsquared,
            "mz_pvalue_a0_b1": float(joint.pvalue)}


def diebold_mariano(loss_a, loss_b, lags: int = config.DM_LAGS) -> tuple[float, float]:
    """DM statistic for mean(loss_a - loss_b). Negative = model A is better."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / T
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / T
    if lrv <= 0:
        return np.nan, np.nan
    h = lags + 1
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = d.mean() / np.sqrt(lrv / T) * hln
    pvalue = 2 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(pvalue)


def model_confidence_set(losses: pd.DataFrame) -> pd.Series:
    """MCS p-values per model (model is in the set if p-value > MCS_SIZE)."""
    from arch.bootstrap import MCS

    mcs = MCS(losses, size=config.MCS_SIZE, reps=config.MCS_REPS, block_size=config.MCS_BLOCK,
              method="R", bootstrap="stationary", seed=config.SEED)
    mcs.compute()
    return mcs.pvalues.iloc[:, 0].reindex(losses.columns)


def evaluate_period(fc: pd.DataFrame, models: list[str], period: str,
                    target_col: str = "target", benchmark: str = "HAR",
                    with_mcs: bool = True) -> pd.DataFrame:
    data = fc[fc["period"] == period].dropna(subset=[target_col] + models)
    y = data[target_col]
    losses = pd.DataFrame({m: qlike(y, data[m]) for m in models}, index=data.index)
    mcs_p = model_confidence_set(losses) if with_mcs else pd.Series(np.nan, index=models)
    bench_qlike = losses[benchmark].mean()

    rows = []
    for m in models:
        dm_stat, dm_p = (np.nan, np.nan) if m == benchmark else diebold_mariano(losses[m], losses[benchmark])
        row = {
            "model": m,
            "n": len(data),
            "qlike": losses[m].mean(),
            "qlike_skill_vs_har_pct": 100 * (1 - losses[m].mean() / bench_qlike),
            "mse_variance": squared_error(y, data[m]).mean(),
            "mae_annual_vol_pp": np.mean(np.abs(annual_vol(y) - annual_vol(data[m]))),
            "dm_stat_vs_har": dm_stat,
            "dm_pvalue_vs_har": dm_p,
            "mean_forecast_over_mean_target": data[m].mean() / y.mean(),
        }
        row.update(mincer_zarnowitz(y, data[m]))
        row["mcs_pvalue"] = mcs_p[m]
        row["in_mcs_90"] = bool(mcs_p[m] > config.MCS_SIZE) if with_mcs else None
        rows.append(row)
    return pd.DataFrame(rows).sort_values("qlike").reset_index(drop=True)


def vix_regime(vix: pd.Series) -> pd.Series:
    low, high = config.VIX_REGIMES
    labels = np.where(vix < low, f"calm (VIX<{low:g})",
                      np.where(vix < high, f"normal ({low:g}-{high:g})", f"stressed (VIX>={high:g})"))
    return pd.Series(labels, index=vix.index)


def qlike_by_group(fc: pd.DataFrame, models: list[str], period: str, groups: pd.Series) -> pd.DataFrame:
    data = fc[fc["period"] == period].dropna(subset=["target"] + models)
    losses = pd.DataFrame({m: qlike(data["target"], data[m]) for m in models}, index=data.index)
    g = groups.reindex(data.index)
    table = losses.groupby(g).mean()
    table.insert(0, "n", losses.groupby(g).size())
    return table


def dm_matrix(fc: pd.DataFrame, models: list[str], period: str) -> pd.DataFrame:
    """Cell (row, col) = DM statistic of row vs col. Negative: row is better."""
    data = fc[fc["period"] == period].dropna(subset=["target"] + models)
    losses = {m: qlike(data["target"], data[m]) for m in models}
    out = pd.DataFrame(np.nan, index=models, columns=models)
    for a in models:
        for b in models:
            if a != b:
                out.loc[a, b] = diebold_mariano(losses[a], losses[b])[0]
    return out
