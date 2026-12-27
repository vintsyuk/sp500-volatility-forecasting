"""Exploratory analysis: the stylized facts that justify the model choices.

1. Volatility clustering: r is barely autocorrelated, r^2 and |r| strongly
   are. This is what GARCH and HAR exploit.
2. Fat tails: excess kurtosis >> 0, so Student-t errors, not normal.
3. Leverage effect: big down days raise future variance more than big up
   days. This motivates EGARCH / GJR and the negative semi-variance feature.
4. Proxy noise: daily r^2 is extremely noisy, which is why the target is a
   5-day sum and why range-based proxies are a robustness check.

``run_all`` uses data up to VALIDATION_END only, so the test period cannot
influence the model design.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .proxies import daily_variance_proxies
from .targets import variance_to_annual_vol


def acf(x, nlags: int) -> np.ndarray:
    """Sample autocorrelations for lags 1..nlags."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    x = x - x.mean()
    denom = np.dot(x, x)
    return np.array([np.dot(x[k:], x[:-k]) / denom for k in range(1, nlags + 1)])


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def return_summary(market: pd.DataFrame) -> pd.DataFrame:
    r = market["ret_pct"].dropna()
    jb = stats.jarque_bera(r)
    rows = {
        "n_obs": len(r),
        "first_date": str(r.index.min().date()),
        "last_date": str(r.index.max().date()),
        "mean_pct": r.mean(),
        "std_pct": r.std(),
        "annualised_vol_pct": r.std() * np.sqrt(config.TRADING_DAYS),
        "skewness": stats.skew(r),
        "excess_kurtosis": stats.kurtosis(r),
        "jarque_bera_stat": jb.statistic,
        "jarque_bera_pvalue": jb.pvalue,
        "min_pct": r.min(),
        "min_date": str(r.idxmin().date()),
        "max_pct": r.max(),
        "max_date": str(r.idxmax().date()),
    }
    return pd.DataFrame({"statistic": list(rows), "value": list(rows.values())})


def stylized_facts(market: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    r = market["ret_pct"]
    acf_r, acf_abs, acf_sq = acf(r, 22), acf(r.abs(), 22), acf(r**2, 22)

    target = np.log(dataset["target_rv_5d"])
    ok = target.notna()
    lev_corr = np.corrcoef(dataset.loc[ok, "ret_pct"], target[ok])[0, 1]
    pers_corr = np.corrcoef(dataset.loc[ok, "log_rv_w"], target[ok])[0, 1]
    vix_corr = np.corrcoef(dataset.loc[ok, "log_vix"], target[ok])[0, 1]

    # A noisier proxy looks less persistent: compare day-to-day autocorrelation
    # on 2008+ data, where the Open price (needed by Garman-Klass) is reliable.
    proxies = daily_variance_proxies(market).loc["2008":]
    sq_ac1 = proxies["sq_ret"].autocorr(1)
    park_ac1 = proxies["parkinson"].autocorr(1)
    gk_ac1 = proxies["gk_overnight"].autocorr(1)

    rows = [
        ("acf_ret_lag1", acf_r[0], "Returns: almost no linear memory"),
        ("acf_abs_ret_lag1", acf_abs[0], "|r|: strong memory = volatility clustering"),
        ("acf_sq_ret_lag1", acf_sq[0], "r^2: memory at lag 1"),
        ("acf_sq_ret_lag22", acf_sq[21], "r^2: memory still present after a month"),
        ("corr_ret_t_vs_log_fwd_rv5", lev_corr, "Leverage: negative = down days raise future variance"),
        ("corr_log_rv_w_vs_log_fwd_rv5", pers_corr, "Past week variance predicts next week variance"),
        ("corr_log_vix_vs_log_fwd_rv5", vix_corr, "Implied vol predicts realized variance"),
        ("autocorr1_sq_ret_2008on", sq_ac1, "Day-to-day persistence of the r^2 proxy"),
        ("autocorr1_parkinson_2008on", park_ac1, "Same for Parkinson (higher = less noise)"),
        ("autocorr1_gk_overnight_2008on", gk_ac1, "Same for Garman-Klass + overnight"),
    ]
    return pd.DataFrame(rows, columns=["fact", "value", "interpretation"])


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _save(fig, name: str) -> str:
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def plot_overview(market, dataset) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(market.index, market["Close"], lw=0.8)
    axes[0].set_yscale("log")
    axes[0].set_title("S&P 500 close (log scale)")

    axes[1].plot(market.index, market["ret_pct"], lw=0.5)
    axes[1].set_title("Daily log returns (%): calm and turbulent periods cluster")

    realized = variance_to_annual_vol(dataset["rv_m"], 1)
    axes[2].plot(realized.index, realized, lw=0.8, label="Realized vol, 22-day (annualised %)")
    axes[2].plot(dataset.index, dataset["vix"], lw=0.8, alpha=0.7, label="VIX (implied, %)")
    axes[2].set_title("Realized vs implied volatility")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    return _save(fig, "fig01_price_returns_volatility.png")


def plot_acf(market) -> str:
    r = market["ret_pct"]
    lags = np.arange(1, 51)
    band = 1.96 / np.sqrt(r.notna().sum())
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(lags, acf(r, 50), "o-", ms=3, label="r")
    ax.plot(lags, acf(r.abs(), 50), "o-", ms=3, label="|r|")
    ax.plot(lags, acf(r**2, 50), "o-", ms=3, label="r²")
    ax.axhspan(-band, band, color="grey", alpha=0.2, label="95% band (white noise)")
    ax.set_xlabel("Lag (trading days)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Volatility clustering: returns have no memory, their size does")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "fig02_acf_returns_vs_squared.png")


def plot_distribution(market) -> str:
    r = market["ret_pct"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(r, bins=150, density=True, alpha=0.7, label="Empirical")
    grid = np.linspace(r.min(), r.max(), 400)
    axes[0].plot(grid, stats.norm.pdf(grid, r.mean(), r.std()), lw=1.5, label="Normal, same mean/std")
    axes[0].set_xlim(-6, 6)
    axes[0].set_title("Return distribution: higher peak, fatter tails than normal")
    axes[0].legend()
    stats.probplot(r, dist="norm", plot=axes[1])
    axes[1].set_title("Normal QQ-plot: tails bend away from the line")
    for ax in axes:
        ax.grid(alpha=0.3)
    return _save(fig, "fig03_return_distribution.png")


def plot_leverage(dataset) -> str:
    df = dataset[["ret_pct", "target_rv_5d"]].dropna()
    deciles = pd.qcut(df["ret_pct"], 10)
    mean_vol = df.groupby(deciles, observed=True)["target_rv_5d"].mean()
    mean_vol = variance_to_annual_vol(mean_vol, 5)
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = [f"{iv.left:.1f}..{iv.right:.1f}" for iv in mean_vol.index]
    ax.bar(labels, mean_vol.values)
    ax.set_xlabel("Today's return decile (%)")
    ax.set_ylabel("Next-5-day realized vol (annualised %)")
    ax.set_title("Leverage effect: big down days are followed by more volatility than big up days")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, "fig04_leverage_effect.png")


def plot_proxy_noise(market, dataset) -> str:
    recent = dataset.iloc[-500:]
    proxies = daily_variance_proxies(market).loc[recent.index]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(recent.index, variance_to_annual_vol(recent["rv_d"], 1), lw=0.6, alpha=0.6, label="from r² (1 day)")
    ax.plot(recent.index, variance_to_annual_vol(proxies["gk_overnight"], 1), lw=0.6, alpha=0.8, label="from Garman-Klass + overnight (1 day)")
    ax.plot(recent.index, variance_to_annual_vol(recent["rv_w"], 1), lw=1.5, label="from r², 5-day average")
    ax.set_ylabel("Annualised vol (%)")
    ax.set_title("Proxy noise: one day of r² jumps around; averaging and ranges smooth it")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "fig05_proxy_noise.png")


def plot_target_distribution(dataset) -> str:
    y = dataset["target_rv_5d"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(y, bins=150)
    axes[0].set_title("Target RV(5d): extreme right skew")
    axes[0].set_xlabel("%² over 5 days")
    axes[1].hist(np.log(y), bins=100)
    axes[1].set_title("log RV(5d): close to symmetric, better for ML training")
    axes[1].set_xlabel("ln(%² over 5 days)")
    for ax in axes:
        ax.grid(alpha=0.3)
    return _save(fig, "fig06_target_distribution.png")


def pre_test_sample(market: pd.DataFrame, dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only what may influence model design: data up to VALIDATION_END.

    Targets whose window reaches past that date are blanked, because they
    contain returns from the test period.
    """
    end = pd.Timestamp(config.VALIDATION_END)
    market = market.loc[:end]
    dataset = dataset.loc[:end].copy()
    for col in [c for c in dataset.columns if c.startswith("target_")]:
        h = int(col.rsplit("_", 1)[1].rstrip("d"))
        dataset.loc[dataset.index[-h:], col] = np.nan
    return market, dataset


def run_all(market: pd.DataFrame, dataset: pd.DataFrame) -> list[str]:
    market, dataset = pre_test_sample(market, dataset)
    return_summary(market).to_csv(config.RETURN_STATS_CSV, index=False)
    stylized_facts(market, dataset).to_csv(config.STYLIZED_FACTS_CSV, index=False)
    return [
        plot_overview(market, dataset),
        plot_acf(market),
        plot_distribution(market),
        plot_leverage(dataset),
        plot_proxy_noise(market, dataset),
        plot_target_distribution(dataset),
    ]
