"""Phase 6: from volatility forecasts to risk numbers, and their backtests.

1-day VaR and ES by Filtered Historical Simulation (FHS)
    sigma_t   = sqrt(F_t / 5): the daily volatility implied by the model's
                5-day forecast (assumes a flat variance path over the week;
                for GARCH-type persistence near 0.99 this is a small error).
    z_s       = r_{s+1} / sigma_s: standardized out-of-sample surprises.
    At origin t only z_s with s <= t-1 are known (r_{s+1} must have happened).
    VaR_t(a)  = -sigma_t * quantile_a(past z)
    ES_t(a)   = -sigma_t * mean(past z | z <= quantile_a)
    Using each model's own empirical z distribution means no normal or t
    assumption: fat tails and skew come from the data. The z history starts
    in 2015 for every model, so all models get the same burn-in.

Backtests
    Kupiec POF        is the exception rate equal to 1%?
    Christoffersen    are exceptions independent (no clustering)?
    Basel traffic light on the last 250 days: green <= 4, yellow 5-9, red >= 10.
    ES: Acerbi-Szekely Z2 (0 if ES is right, > 0 if ES underestimates losses)
        and the ratio of realized to predicted tail loss.
    Engle-Manganelli DQ   are exceptions unpredictable from the last 4
        exceptions and from today's VaR? Stricter than Christoffersen.

Comparing models
    The tests above ask "is this VaR acceptable?", not "which VaR is better?".
    FHS rescales every model with its own past surprises, so even a poor
    volatility model gets about the right number of exceptions. Models are
    therefore ranked with proper scoring rules, which also reward a VaR that is
    low on calm days and high on dangerous ones:
    quantile loss     for VaR 99%
    FZ0 loss          for VaR and ES 97.5% jointly (Patton, Ziegel & Chen 2019)
    with the same DM test and Model Confidence Set as the volatility forecasts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from . import config
from .evaluation import diebold_mariano, model_confidence_set


def fhs_var_es(sigma: pd.Series, next_ret: pd.Series, eval_index: pd.DatetimeIndex,
               var_alpha: float = config.VAR_ALPHA, es_alpha: float = config.ES_ALPHA,
               min_history: int = 500) -> pd.DataFrame:
    z = (next_ret / sigma).to_numpy()
    positions = sigma.index.get_indexer(eval_index)
    rows = []
    for pos in positions:
        past = z[:pos]                      # origins s <= t-1
        past = past[~np.isnan(past)]
        if len(past) < min_history:
            rows.append((np.nan,) * 3)
            continue
        q_var = np.quantile(past, var_alpha)
        q_es = np.quantile(past, es_alpha)
        tail_mean = past[past <= q_es].mean()
        s = sigma.iloc[pos]
        rows.append((-s * q_var, -s * q_es, -s * tail_mean))
    return pd.DataFrame(rows, index=eval_index, columns=["var99", "var975", "es975"])


def kupiec_pof(hits: np.ndarray, alpha: float) -> tuple[float, float]:
    T, x = len(hits), int(hits.sum())
    p_hat = x / T
    ll_null = xlogy(T - x, 1 - alpha) + xlogy(x, alpha)
    ll_alt = xlogy(T - x, 1 - p_hat) + xlogy(x, p_hat)
    lr = -2 * (ll_null - ll_alt)
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    prev, curr = hits[:-1], hits[1:]
    n00 = np.sum((prev == 0) & (curr == 0)); n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0)); n11 = np.sum((prev == 1) & (curr == 1))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_alt = xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    lr = -2 * (ll_null - ll_alt)
    return float(lr), float(stats.chi2.sf(lr, 1))


def dq_test(hits: np.ndarray, var: np.ndarray, alpha: float, lags: int = 4) -> float:
    """p-value of the Engle-Manganelli (2004) dynamic quantile test."""
    h = np.asarray(hits, dtype=float) - alpha
    X = np.column_stack([np.ones(len(h) - lags)]
                        + [h[lags - k:-k] for k in range(1, lags + 1)]
                        + [np.asarray(var)[lags:]])
    beta = np.linalg.lstsq(X, h[lags:], rcond=None)[0]
    stat = beta @ X.T @ X @ beta / (alpha * (1 - alpha))
    return float(stats.chi2.sf(stat, X.shape[1]))


def quantile_loss(ret, var, alpha: float):
    """Loss of a VaR forecast (positive number). Lower is better."""
    gap = ret + var                              # < 0 on an exception day
    return np.where(gap < 0, alpha - 1, alpha) * gap


def fz0_loss(ret, var, es, alpha: float):
    """Joint loss of VaR and ES (positive numbers). Lower is better."""
    shortfall = np.maximum(-var - ret, 0)
    return shortfall / (alpha * es) + var / es + np.log(es) - 1


def compare_risk(forecasts: pd.DataFrame, models: list[str], benchmark: str = "HAR") -> pd.DataFrame:
    """Rank models by VaR 99% quantile loss and joint VaR/ES 97.5% loss."""
    df = forecasts.dropna()
    r = df["ret_next_day"]
    var_loss = pd.DataFrame({m: quantile_loss(r, df[f"{m}__var99"], config.VAR_ALPHA) for m in models}, index=df.index)
    es_loss = pd.DataFrame({m: fz0_loss(r, df[f"{m}__var975"], df[f"{m}__es975"], config.ES_ALPHA) for m in models})
    out = pd.DataFrame(index=pd.Index(models, name="model"))
    for name, loss in (("var99_loss", var_loss), ("es975_fz_loss", es_loss)):
        out[name] = loss.mean()
        out[f"{name}_dm_pvalue_vs_har"] = [
            np.nan if m == benchmark else diebold_mariano(loss[m], loss[benchmark])[1] for m in models]
        out[f"{name}_mcs_pvalue"] = model_confidence_set(loss)
    out["var99_loss_vs_har_pct"] = 100 * (out["var99_loss"] / out.loc[benchmark, "var99_loss"] - 1)
    out["var99_in_mcs_90"] = out["var99_loss_mcs_pvalue"] > 0.10
    return out.reset_index()


def basel_zone(exceptions_250: int) -> str:
    if exceptions_250 <= 4:
        return "green"
    return "yellow" if exceptions_250 <= 9 else "red"


def backtest(risk: pd.DataFrame, next_ret: pd.Series) -> dict:
    df = risk.join(next_ret.rename("r")).dropna()
    loss = -df["r"]
    hits99 = (loss > df["var99"]).to_numpy().astype(int)
    hits975 = (loss > df["var975"]).to_numpy().astype(int)
    kup_lr, kup_p = kupiec_pof(hits99, config.VAR_ALPHA)
    ind_lr, ind_p = christoffersen_independence(hits99)
    cc_p = float(stats.chi2.sf(kup_lr + ind_lr, 2))
    last = hits99[-250:].sum()
    tail = hits975.astype(bool)
    z2 = float(np.sum(loss[tail] / df["es975"][tail]) / (len(df) * config.ES_ALPHA) - 1)
    return {
        "n_days": len(df),
        "var99_exceptions": int(hits99.sum()),
        "var99_exception_rate_pct": 100 * hits99.mean(),
        "kupiec_pvalue": kup_p,
        "christoffersen_ind_pvalue": ind_p,
        "conditional_coverage_pvalue": cc_p,
        "dq_pvalue": dq_test(hits99, df["var99"].to_numpy(), config.VAR_ALPHA),
        "exceptions_last_250d": int(last),
        "basel_zone_last_250d": basel_zone(int(last)),
        "var975_exceptions": int(hits975.sum()),
        "es975_z2": z2,
        "es975_realized_over_predicted": float(loss[tail].mean() / df["es975"][tail].mean()) if tail.any() else np.nan,
        "mean_var99_pct": df["var99"].mean(),
    }


def run_risk(fc: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (VaR/ES forecasts, backtest table, exceptions per year)."""
    hist = fc[fc.index >= pd.Timestamp(config.VALIDATION_START)]
    test_index = hist.index[hist["period"] == "test"]
    next_ret = hist["ret_next_day"]
    frames, rows, yearly = [], [], {}
    for m in models:
        sigma = np.sqrt(hist[m] / config.PRIMARY_HORIZON)
        risk = fhs_var_es(sigma, next_ret, test_index)
        frames.append(risk.add_prefix(f"{m}__"))
        # What the exception count would be without the FHS rescaling.
        raw_var = -stats.norm.ppf(config.VAR_ALPHA) * sigma.loc[test_index]
        raw_hits = (-next_ret.loc[test_index] > raw_var)[risk["var99"].notna()]
        rows.append({"model": m, **backtest(risk, next_ret.loc[test_index]),
                     "var99_exceptions_normal_quantile": int(raw_hits.sum())})
        hits = (-next_ret.loc[test_index] > risk["var99"]).astype(int)
        hits = hits[risk["var99"].notna() & next_ret.loc[test_index].notna()]
        yearly[m] = hits.groupby(hits.index.year).sum()
    forecasts = pd.concat(frames, axis=1)
    forecasts.insert(0, "ret_next_day", next_ret.loc[test_index])
    table = pd.DataFrame(rows).merge(compare_risk(forecasts, models), on="model")
    table = table.sort_values("var99_loss").reset_index(drop=True)
    yearly_table = pd.DataFrame(yearly)
    yearly_table.index.name = "year"
    return forecasts, table, yearly_table
