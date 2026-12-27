"""Phase 7: result figures and an auto-generated reports/RESULTS.md.

Every number in RESULTS.md is read from the CSV outputs, so the report can
never drift from the actual results.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .evaluation import annual_vol, qlike

KEY_MODELS_COLORS = {"HAR": "#1f77b4", "XGBoost": "#2ca02c", "Hybrid": "#d62728"}


def _save(fig, name: str) -> str:
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=130)
    plt.close(fig)
    return name


def plot_test_forecasts(fc: pd.DataFrame, garch: str) -> str:
    test = fc[fc["period"] == "test"]
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(test.index, annual_vol(test["target"]), color="black", lw=0.6, alpha=0.5,
            label="Realized (next 5 days)")
    for m, color in {**KEY_MODELS_COLORS, garch: "#ff7f0e"}.items():
        ax.plot(test.index, annual_vol(test[m]), lw=1.0, label=m, color=color)
    ax.set_yscale("log")
    ax.set_ylabel("Annualised volatility (%), log scale")
    ax.set_title("Test period 2019+: forecasts vs realized 5-day volatility")
    ax.legend(ncol=5)
    ax.grid(alpha=0.3, which="both")
    return _save(fig, "fig07_test_forecasts.png")


def plot_regimes(regime: pd.DataFrame, models: list[str]) -> str:
    rel = regime[models].div(regime["HAR"], axis=0)
    fig, ax = plt.subplots(figsize=(13, 5))
    width = 0.8 / len(models)
    x = np.arange(len(rel))
    for i, m in enumerate(models):
        ax.bar(x + i * width, rel[m], width, label=m)
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xticks(x + 0.4 - width / 2)
    ax.set_xticklabels([f"{idx}\n(n={n})" for idx, n in zip(rel.index, regime["n"])])
    ax.set_ylabel("QLIKE relative to HAR (<1 = better)")
    ax.set_title("Test period: who wins depends on the market regime")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, "fig08_qlike_by_regime.png")


def plot_cumulative_gain(fc: pd.DataFrame, models: list[str]) -> str:
    test = fc[fc["period"] == "test"].dropna(subset=["target"] + models)
    base = qlike(test["target"], test["HAR"])
    fig, ax = plt.subplots(figsize=(14, 5))
    for m in models:
        if m != "HAR":
            ax.plot(test.index, np.cumsum(base - qlike(test["target"], test[m])), lw=1, label=m)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("Cumulative QLIKE(HAR) - QLIKE(model)")
    ax.set_title("Cumulative loss advantage over HAR in the test period (rising = beating HAR)")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, "fig09_cumulative_qlike_gain_vs_har.png")


def plot_garch_parameters(params: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for name, g in params.groupby("model"):
        axes[0].plot(pd.to_datetime(g["refit_date"]), g["persistence"], label=name)
        axes[1].plot(pd.to_datetime(g["refit_date"]), g["nu"], label=name)
    axes[0].set_title("Persistence at each monthly refit")
    axes[1].set_title("Student-t degrees of freedom (lower = fatter tails)")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    return _save(fig, "fig10_garch_parameters.png")


def plot_feature_importance(importance: pd.DataFrame) -> str:
    top = importance.sort_values(importance.columns[-1], ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(top))
    width = 0.8 / len(top.columns)
    for i, col in enumerate(top.columns):
        ax.barh(y + i * width, top[col], width, label=col)
    ax.set_yticks(y + 0.4 - width / 2)
    ax.set_yticklabels(top.index)
    ax.set_xlabel("Share of total gain (last refit)")
    ax.set_title("What the boosted models rely on")
    ax.legend()
    ax.grid(alpha=0.3, axis="x")
    return _save(fig, "fig11_feature_importance.png")


def plot_var(var_fc: pd.DataFrame, model: str) -> str:
    r = var_fc["ret_next_day"]
    var = var_fc[f"{model}__var99"]
    hit = -r > var
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(r.index, r, lw=0.5, color="grey", label="Next-day return (%)")
    ax.plot(var.index, -var, lw=1, color="#d62728", label=f"-VaR 99% ({model})")
    ax.scatter(r.index[hit], r[hit], color="black", s=14, zorder=3, label=f"Exceptions ({int(hit.sum())})")
    ax.set_title(f"1-day 99% VaR backtest, test period: {model}")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "fig12_var_backtest.png")


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------
def _fmt(v, digits: int) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        return f"{v:.{digits}g}" if abs(v) < 1e-3 and v != 0 else f"{v:.{digits}f}"
    return str(v)


def md_table(df: pd.DataFrame, digits: int = 3, index: bool = False) -> str:
    if index:
        df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v, digits) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_results_md(figures: list[str]) -> None:
    choices = json.loads(config.MODEL_CHOICES_JSON.read_text(encoding="utf-8"))
    selection = pd.read_csv(config.GARCH_SELECTION_CSV)
    val = pd.read_csv(config.METRICS_VALIDATION_CSV)
    test = pd.read_csv(config.METRICS_TEST_CSV)
    robust = pd.read_csv(config.METRICS_TEST_RANGE_PROXY_CSV)
    regime = pd.read_csv(config.REGIME_TEST_CSV)
    yearly = pd.read_csv(config.YEARLY_TEST_CSV)
    var = pd.read_csv(config.VAR_BACKTEST_CSV)

    main_cols = ["model", "qlike", "qlike_skill_vs_har_pct", "dm_stat_vs_har", "dm_pvalue_vs_har",
                 "mcs_pvalue", "in_mcs_90", "mse_variance", "mae_annual_vol_pp"]
    mz_cols = ["model", "mz_a", "mz_b", "mz_r2", "mz_pvalue_a0_b1", "mean_forecast_over_mean_target"]
    var_cols = ["model", "var99_exceptions", "var99_exception_rate_pct", "kupiec_pvalue",
                "christoffersen_ind_pvalue", "dq_pvalue", "exceptions_last_250d",
                "basel_zone_last_250d", "es975_z2", "es975_realized_over_predicted"]
    score_cols = ["model", "var99_loss", "var99_loss_vs_har_pct", "var99_loss_dm_pvalue_vs_har",
                  "var99_loss_mcs_pvalue", "var99_in_mcs_90", "es975_fz_loss", "es975_fz_loss_mcs_pvalue",
                  "var99_exceptions_normal_quantile"]

    best = test.iloc[0]
    in_mcs = ", ".join(test.loc[test["in_mcs_90"], "model"])
    lines = [
        "# Results",
        "",
        "_Auto-generated by `run_pipeline.py` from the CSV files in `reports/tables/`._",
        "",
        "Target: forward 5-day realized variance (sum of the next 5 squared daily log returns, %²).",
        f"Test period: {config.TEST_START} to the last date with an observed target "
        f"({int(test['n'].iloc[0])} forecast origins). Lower QLIKE is better.",
        "",
        "## Headline",
        "",
        f"- Lowest test QLIKE: **{best['model']}** ({best['qlike']:.4f}, "
        f"{best['qlike_skill_vs_har_pct']:+.1f}% vs HAR).",
        f"- 90% Model Confidence Set (test): **{in_mcs}**.",
        "",
        "## Decisions fixed before the test period",
        "",
        f"- GARCH-family member: **{choices['selected_garch_family']}** ({choices['selection_metric']}).",
        f"- XGBoost: `{choices['xgboost']['params']}`, smearing factor {choices['xgboost']['smearing_factor']:.3f}.",
        f"- Hybrid: `{choices['hybrid']['params']}`, smearing factor {choices['hybrid']['smearing_factor']:.3f}.",
        f"- Combo: {choices['combo']}.",
        "",
        md_table(selection, 4),
        "",
        "## Validation 2015-2018",
        "",
        md_table(val[main_cols]),
        "",
        "## Test 2019+",
        "",
        md_table(test[main_cols]),
        "",
        "DM statistic < 0 means the model has lower QLIKE than HAR (HAC variance, 4 lags, HLN correction).",
        "",
        "### Mincer-Zarnowitz (test)",
        "",
        md_table(test[mz_cols]),
        "",
        "### Robustness: ranking against the range-based proxy (Garman-Klass + overnight)",
        "",
        md_table(robust[["model", "qlike", "qlike_skill_vs_har_pct", "mcs_pvalue", "in_mcs_90"]]),
        "",
        "### QLIKE by VIX regime at the forecast origin (test)",
        "",
        md_table(regime, 3),
        "",
        "### QLIKE by year (test)",
        "",
        md_table(yearly, 3),
        "",
        "## Risk application: 1-day 99% VaR and 97.5% ES (test)",
        "",
        md_table(var[var_cols]),
        "",
        "Kupiec / Christoffersen / DQ p-values < 0.05 reject correct coverage / independence / no predictability. "
        "ES Z2 ≈ 0 when ES is right, > 0 when tail losses are underestimated.",
        "",
        "### Which VaR is better? (quantile loss, lower is better)",
        "",
        "Pass/fail backtests check one model at a time and cannot rank models. These losses can.",
        "",
        md_table(var[score_cols], 4),
        "",
        "`var99_exceptions_normal_quantile`: exceptions if each volatility forecast were used directly with a "
        "normal quantile, without the FHS rescaling.",
        "",
        "## Figures",
        "",
        *[f"![{name}](figures/{name})" for name in figures],
        "",
    ]
    config.RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")
