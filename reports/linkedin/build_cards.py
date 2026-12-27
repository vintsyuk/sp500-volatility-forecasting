"""Build the 6 LinkedIn info-cards (1080 x 1350 px) as one PDF plus PNG files.

Every result shown on the cards is read from the pipeline outputs, so run
``python run_pipeline.py`` first. Rendering needs Chrome or Edge.
"""
from __future__ import annotations

import base64
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from volforecast import config, dataset  # noqa: E402
from volforecast.eda import acf  # noqa: E402
from volforecast.evaluation import annual_vol, diebold_mariano, qlike  # noqa: E402
from volforecast.forecasting import MODEL_ORDER, load_forecasts  # noqa: E402

DARK, LIGHT, CARD = "#363732", "#DCE1E9", "#F6F8FA"
ACCENT = "#C26300"       # on light surfaces
ACCENT_DARK = "#F2A93B"  # same accent, lighter step for the dark header
MID, SOFT = "#8A9099", "#B9C0CA"
W, H, N = 1080, 1350, 6

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 17, "text.color": DARK,
    "axes.labelcolor": DARK, "axes.edgecolor": SOFT, "xtick.color": DARK, "ytick.color": DARK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#D5DAE1", "grid.linewidth": 1,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 10,
})


def svg(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", transparent=True)
    plt.close(fig)
    return f'<img class="chart" src="data:image/svg+xml;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def new_fig(w_px: int, h_px: int, *args, **kwargs):
    return plt.subplots(*args, figsize=(w_px / 100, h_px / 100), layout="constrained", **kwargs)


def pct(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(lambda v, _: f"{v:g}%".replace("-", "\u2212"))


# --------------------------------------------------------------------------
# Data and headline numbers
# --------------------------------------------------------------------------
fc = load_forecasts()
test = fc[fc["period"] == "test"].dropna(subset=["target"] + MODEL_ORDER)
metrics = pd.read_csv(config.METRICS_TEST_CSV).set_index("model")
var_fc = pd.read_csv(config.VAR_FORECASTS_CSV, index_col="Date", parse_dates=True)
var_bt = pd.read_csv(config.VAR_BACKTEST_CSV).set_index("model")

q = metrics["qlike"]
skill = metrics.loc["XGBoost", "qlike_skill_vs_har_pct"]
vix_share = 100 * (q["HAR"] - q["HAR-X"]) / (q["HAR"] - q["XGBoost"])


def dm_p(target: str) -> float:
    d = fc[fc["period"] == "test"].dropna(subset=[target] + MODEL_ORDER)
    return diebold_mariano(qlike(d[target], d["XGBoost"]), qlike(d[target], d["HAR-X"]))[1]


p_main, p_range = dm_p("target"), dm_p("target_gkon")
n_days, breaches = int(var_bt.loc["XGBoost", "n_days"]), int(var_bt.loc["XGBoost", "var99_exceptions"])
n_pass = int(((var_bt["kupiec_pvalue"] > 0.05) & (var_bt["christoffersen_ind_pvalue"] > 0.05)
              & (var_bt["basel_zone_last_250d"] == "green")).sum())

# The wording on the cards depends on these facts. Stop if new data changes them.
assert q.idxmin() == "XGBoost" and p_main > 0.05 and p_range < 0.05
assert set(metrics.index[metrics["in_mcs_90"]]) == {"XGBoost", "Combo", "HAR-X", "Hybrid"}
assert n_pass == len(var_bt)
vs_har = var_bt["var99_loss_vs_har_pct"]
VIX_MODELS = ["XGBoost", "Combo", "HAR-X", "Hybrid"]
assert set(var_bt.index[var_bt["var99_in_mcs_90"]]) == set(VIX_MODELS)
assert (var_bt.loc[VIX_MODELS, "var99_loss_dm_pvalue_vs_har"] < 0.02).all() and q["XGBoost"] < q[["Combo", "Hybrid"]].min()
assert vs_har[VIX_MODELS].round().between(-8, -7).all() and vs_har[["GARCH", "GJR-GARCH", "EGARCH"]].round().between(-1, 0).all()


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def chart_forecast() -> str:
    fig, ax = new_fig(960, 465)
    ax.plot(test.index, annual_vol(test["target"]), color=MID, lw=1.1)
    ax.plot(test.index, annual_vol(test["XGBoost"]), color=ACCENT, lw=2.2)
    ax.set_ylim(0)
    pct(ax)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.margins(x=0.01)
    return svg(fig)


def chart_storms() -> str:
    ds = dataset.load_dataset()
    vol = np.sqrt(config.TRADING_DAYS * ds["rv_w"])
    fig, ax = new_fig(960, 320)
    ax.fill_between(vol.index, vol, color=MID, lw=0.8)
    ax.plot(ds.index, ds["vix"], color=ACCENT, lw=1.3)
    top = vol.max()
    ax.set_ylim(0, top * 1.2)
    for label, start, end in [("2008\nfinancial crisis", "2008-06", "2009-06"), ("2020\nCOVID", "2020-02", "2020-06"),
                              ("2022\nrate hikes", "2022-01", "2022-12"), ("2025\ntariffs", "2025-03", "2025-06")]:
        peak = max(vol.loc[start:end].max(), ds["vix"].loc[start:end].max())
        when = vol.loc[start:end].idxmax()
        dx = {"2020\nCOVID": -420}.get(label, 0)
        ax.text(when + pd.Timedelta(days=dx), peak + 3, label, ha="right" if dx else "center", va="bottom" if not dx else "top",
                fontsize=16, fontweight="semibold", linespacing=1.05,
                bbox=dict(facecolor=CARD, edgecolor="none", pad=1))
    pct(ax)
    ax.margins(x=0.01)
    return svg(fig)


def chart_memory() -> str:
    """Correlation between today's move and the move 1, 5, 10 and 20 days later."""
    r = dataset.load_market()["ret_pct"].loc[: config.VALIDATION_END]
    lags = [1, 5, 10, 20]
    fig, axes = new_fig(960, 222, 1, 2, sharey=True)
    for ax, x, color in [(axes[0], r, MID), (axes[1], r.abs(), ACCENT)]:
        values = acf(x, 20)[[k - 1 for k in lags]]
        ax.bar(range(4), values, color=color, width=0.6)
        ax.axhline(0, color=DARK, lw=1)
        for i, v in enumerate(values):
            ax.text(i, max(v, 0) + 0.015, f"{v:.2f}".replace("-", "\u2212"), ha="center", fontsize=18, fontweight="semibold")
        ax.set_xticks(range(4), ["1 day\nlater", "5 days\nlater", "10 days\nlater", "20 days\nlater"])
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_ylim(-0.09, 0.43)
    return svg(fig)


def chart_ranking() -> str:
    order = q.sort_values(ascending=False)
    tied = metrics["in_mcs_90"]
    colors = [ACCENT if m == "XGBoost" else DARK if tied[m] else SOFT for m in order.index]
    names = {"RW": "Random walk", "HAR-X": "HAR + VIX", "Combo": "GARCH/XGB average", "Hybrid": "GARCH\u2192XGB hybrid"}
    fig, ax = new_fig(960, 405)
    ax.barh([names.get(m, m) for m in order.index], order, color=colors, height=0.68)
    for i, (m, v) in enumerate(order.items()):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=17, fontweight="semibold" if tied[m] else "normal")
    ax.grid(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.margins(y=0.01)
    ax.set_xlim(0, order.max() * 1.09)
    return svg(fig)


def chart_var() -> str:
    d = var_fc[["ret_next_day", "XGBoost__var99"]].dropna()
    ret, line = d["ret_next_day"], -d["XGBoost__var99"]
    hit = ret < line
    assert int(hit.sum()) == breaches
    fig, ax = new_fig(960, 235)
    ax.vlines(d.index, 0, ret, color=MID, lw=0.7)
    ax.plot(d.index, line, color=DARK, lw=1.7)
    ax.scatter(d.index[hit], ret[hit], s=75, color=ACCENT, edgecolor=CARD, linewidth=1.5, zorder=4)
    pct(ax)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.margins(x=0.01)
    return svg(fig)


# --------------------------------------------------------------------------
# HTML building blocks
# --------------------------------------------------------------------------
def words(*items) -> str:
    rows = "".join(f"<p><b>{t}</b> {d}</p>" for t, d in items)
    return f'<div class="words"><div class="wt">In plain words</div>{rows}</div>'


def tiles(*items) -> str:
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="num">{n}</div><div class="lab">{t}</div></div>' for n, t in items) + "</div>"


def key(*items) -> str:
    return '<div class="key">' + "".join(
        f'<span><i class="{kind}" style="background:{c}"></i>{t}</span>' for kind, c, t in items) + "</div>"


def card(title: str, body: str, legend: str = "") -> str:
    return f'<div class="card"><div class="ct">{title}</div>{legend}{body}</div>'


def slide(n: int, title: str, sub: str, body: str) -> str:
    return f"""<section><header><div class="tag">S&amp;P 500 volatility forecasting</div><h1>{title}</h1>
<p class="sub">{sub}</p></header><main>{body}</main>
<footer><span>Max Vintsiuk</span><span>{n} / {N}</span></footer></section>"""


def walk_forward_drawing() -> str:
    rows = ""
    for i in range(4):
        w = 430 + i * 105
        y = 8 + i * 46
        rows += (f'<rect x="{w + 3}" y="{y + 1}" width="20" height="30" rx="3" fill="none" stroke="{MID}" stroke-width="2" stroke-dasharray="5 4"/>'
                 f'<rect x="0" y="{y}" width="{w}" height="32" rx="4" fill="{DARK}"/>'
                 f'<rect x="{w + 26}" y="{y}" width="105" height="32" rx="4" fill="{ACCENT}"/>')
    return f'<svg class="chart" viewBox="0 0 960 190">{rows}</svg>'


timeline = f"""<div class="tl">
<div style="flex:15;background:#6B717A"><b>Train</b><span>2000\u20132014</span></div>
<div style="flex:5.6;background:{DARK}"><b>Validate</b><span>2015\u20132018</span></div>
<div style="flex:8;background:{ACCENT}"><b>Test</b><span>2019\u20132026</span></div></div>
<div class="tl2"><div style="flex:15">Learn patterns and tune the settings</div>
<div style="flex:5.6">Pick the best GARCH</div><div style="flex:8">Score the forecasts</div></div>"""

groups = """<div class="groups">
<div><b>Simple rules</b>Random walk, EWMA</div>
<div><b>Regression</b>HAR, HAR + VIX</div>
<div><b>Classic finance</b>GARCH, GJR-GARCH, EGARCH</div>
<div><b>Machine learning</b>XGBoost, GARCH average, GARCH hybrid</div></div>"""

steps = f"""<div class="steps">
<div class="st"><div class="num">{q['HAR']:.3f}</div>HAR</div>
<div class="ar">add VIX<br><b>\u2212{100 * (1 - q['HAR-X'] / q['HAR']):.0f}%</b></div>
<div class="st"><div class="num">{q['HAR-X']:.3f}</div>HAR + VIX</div>
<div class="ar">use XGBoost<br><b>\u2212{100 * (1 - q['XGBoost'] / q['HAR-X']):.0f}%</b></div>
<div class="st"><div class="num acc">{q['XGBoost']:.3f}</div>XGBoost</div></div>"""

slides = [
    slide(1, "Predicting Stock Market Volatility: Machine Learning vs Classic Finance",
          "10 models forecast the S&amp;P 500\u2019s volatility over the next 5 trading days.",
          tiles((f"{skill:.0f}%", "lower error than HAR, mostly from adding VIX"),
                (f"{len(MODEL_ORDER)}", "models, from simple rules to XGBoost"),
                (f"{len(test):,}", "forecasts scored,<br>2019\u20132026"))
          + card("Volatility over the next 5 trading days (annualised)", chart_forecast(),
                 key(("ln", ACCENT, "XGBoost forecast"), ("ln", MID, "What actually happened")))
          + words(("Volatility:", "how strongly prices swing, up or down."),
                  ("VIX:", "the volatility that the options market expects."),
                  ("Why 5 days, not 1?", "A single day is mostly noise. A full trading week gives a clearer signal "
                   "and is more useful to investors who don\u2019t trade daily."))),
    slide(2, "Volatility comes in storms",
          "Calm days follow calm days, and wild days follow wild days. That is why it can be forecast.",
          card("S&P 500 volatility since 2000 (annualised)", chart_storms(),
               key(("bx", MID, "5-day volatility"), ("ln", ACCENT, "VIX (market\u2019s expectation)")))
          + card('<span class="hl">Correlation</span> between today\u2019s move and later days',
                 '<div class="two"><div><b>Up or down?</b>Almost no correlation: hard to predict</div>'
                 '<div><b>Big or small?</b>Persistent link: partly predictable</div></div>' + chart_memory()
                 + '<p class="note">S&amp;P 500 daily returns, 2000\u20132018 (before the test period).</p>')
          + words(("Correlation:", "how closely two things move together. 0 = no link, 1 = perfect link."),
                  ("VIX:", "the swings the options market expects over the next 30 days."))),
    slide(3, "A test designed to prevent cheating",
          "A model that has seen the future always looks brilliant. So every forecast uses only the past.",
          card("Three periods, three jobs", timeline)
          + card("Walk-forward: retrain monthly, then forecast", walk_forward_drawing(),
                 key(("bx", DARK, "Learn from the past"), ("bx", ACCENT, "Forecast the next month"),
                     ("bx gap", CARD, "Gap that blocks leaks")))
          + card("The 10 models", groups)
          + words(("GARCH:", "volatility depends on recent shocks and recent volatility."),
                  ("HAR:", "uses volatility over the last day, week and month."),
                  ("XGBoost:", "many small decision trees. Inputs: past volatility, daily price range, VIX."))),
    slide(4, "XGBoost ranked first, but a simple model with VIX came close",
          f"Adding the VIX to a simple model delivered {vix_share:.0f}% of XGBoost\u2019s gain.",
          card("Forecast error, 2019\u20132026 (QLIKE, lower is better)", chart_ranking(),
               key(("bx", ACCENT, "Lowest error"), ("bx", DARK, "Statistically tied with it"), ("bx", SOFT, "Behind")))
          + card("Where the gain comes from", steps
                 + f'<p class="note"><b>Main test: a tie</b> between XGBoost and HAR + VIX (p = {p_main:.2f}). XGBoost leads '
                   'only on a second volatility measure, based on price ranges (p &lt; 0.001).</p>')
          + words(("QLIKE:", "a forecast error score. Underestimating risk costs more."),
                  ("Statistically tied:", "the gap is too small to rule out luck."))),
    slide(5, "From forecast to risk",
          "What daily loss should be exceeded only 1 day in 100? That limit is called VaR 99%.",
          tiles((f"{breaches}", f"XGBoost breaches<br>in {n_days:,} days"), (f"{0.01 * n_days:.0f}", "breaches expected<br>at 99%"),
                (f"{n_pass} / {len(var_bt)}", "models pass Kupiec, Christoffersen, Basel"))
          + card("XGBoost\u2019s 99% VaR limit vs daily S&P 500 returns", chart_var(),
                 key(("bx", MID, "Daily return"), ("ln", DARK, "VaR limit"), ("dt", ACCENT, "Breach")))
          + card("All pass, so which VaR is best? Error compared with HAR:",
                 '<div class="vs"><div class="best"><b>\u22127 to \u22128%</b>4 models using VIX,<br>incl. XGBoost</div>'
                 '<div><b>\u22121 to 0%</b>GARCH<br>family</div>'
                 f'<div><b>+{vs_har["EWMA"]:.0f}%</b>EWMA</div><div><b>+{vs_har["RW"]:.0f}%</b>Random<br>walk</div></div>'
                 '<p class="note">With only 20 expected breaches, pass/fail tests can\u2019t rank models. '
                 'The 4 VIX models beat HAR (p &lt; 0.02) and tie with each other.</p>')
          + words(("Breach:", "a day when the loss was bigger than the VaR limit."),
                  ("How it\u2019s set:", "one-day forecast \u00d7 cutoff for the worst 1% of past surprises."),
                  ("VaR error:", "quantile loss. Penalises limits that are too loose or too tight."))),
    slide(6, "The right data mattered more than a complex model",
          "What 10 models and 8 years of testing showed.",
          card("Key takeaways",
               f'<div class="kt"><b>\u2212{100 * (1 - q["HAR-X"] / q["HAR"]):.0f}%</b><span>error from adding one input, the VIX, to a simple model</span></div>'
               f'<div class="kt"><b>\u2212{100 * (1 - q["XGBoost"] / q["HAR-X"]):.0f}%</b><span>more from switching to XGBoost, a tie on the main test</span></div>'
               '<div class="kt"><b>0</b><span>gain from mixing GARCH into XGBoost</span></div>')
          + '<div class="pair s6"><div class="take"><div class="wt">Challenges</div><ul>'
            "<li>True volatility can\u2019t be observed, only estimated</li>"
            "<li>Shocks like COVID come without warning</li>"
            "<li>Future data can easily leak into a test</li></ul></div>"
            '<div class="take"><div class="wt">Next improvements</div><ul>'
            "<li>Intraday data for a more precise target</li>"
            "<li>More markets and economic events</li>"
            "<li>Correct the hybrid, which forecasts too high</li></ul></div></div>"
          + card("Data and tools",
                 '<p class="dt2"><b>Data:</b> daily S&amp;P 500 and VIX from Yahoo Finance, 2000\u20132026</p>'
                 '<p class="dt2"><b>Tools:</b> Python, pandas, XGBoost, arch, statsmodels</p>')
          + '<p class="fine">Limits: daily data, one market, one test period. Educational project, not investment advice.</p>'),
]
assert p_range < 0.001

CSS = f"""
@page {{ size: {W}px {H}px; margin: 0 }}
* {{ box-sizing: border-box; margin: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ font-family: 'Segoe UI', sans-serif; color: {DARK}; width: {W}px }}
section {{ width: {W}px; height: {H}px; background: {LIGHT}; display: flex; flex-direction: column;
          overflow: hidden; break-after: page }}
section:last-child {{ break-after: auto }}
header {{ background: {DARK}; color: #fff; padding: 36px 48px 32px; border-bottom: 8px solid {ACCENT_DARK} }}
.tag {{ color: {ACCENT_DARK}; font-size: 24px; font-weight: 600 }}
h1 {{ font-size: 52px; line-height: 1.1; font-weight: 700; margin-top: 8px; text-wrap: balance }}
.sub {{ font-size: 27px; line-height: 1.3; color: {LIGHT}; margin-top: 12px; text-wrap: balance }}
main {{ flex: 1; min-height: 0; padding: 22px 36px; display: flex; flex-direction: column; justify-content: space-between; gap: 14px }}
footer {{ background: {DARK}; color: {LIGHT}; font-size: 22px; padding: 11px 48px; display: flex; justify-content: space-between }}
.card, .words, .tile, .take {{ background: {CARD}; border-radius: 12px }}
.card {{ padding: 16px 24px }}
.ct {{ font-size: 28px; font-weight: 700 }}
.chart {{ display: block; width: 100%; margin-top: 8px }}
.key {{ display: flex; gap: 32px; font-size: 23px; margin-top: 4px }}
.key span {{ display: flex; align-items: center; gap: 10px }}
.key i {{ display: inline-block; width: 22px; height: 22px; border-radius: 4px }}
.key i.ln {{ height: 5px; width: 32px }} .key i.dt {{ width: 16px; height: 16px; border-radius: 50% }}
.key i.gap {{ border: 2px dashed {MID} }}
.hl {{ background: {ACCENT}; color: #fff; padding: 0 12px 3px; border-radius: 6px }}
.two {{ display: flex; margin-top: 10px; font-size: 23px; line-height: 1.3; text-align: center }}
.two div {{ flex: 1 }} .two b {{ display: block; font-size: 27px }}
.note {{ font-size: 23px; line-height: 1.35; margin-top: 8px }}
.tiles {{ display: flex; gap: 14px }}
.tile {{ flex: 1; padding: 14px 22px 16px }}
.num {{ font-size: 56px; font-weight: 700; line-height: 1.1 }} .acc {{ color: {ACCENT} }}
.lab {{ font-size: 23px; line-height: 1.25 }}
.words {{ padding: 14px 24px; background: {DARK}; color: #fff }}
.words p {{ font-size: 25px; line-height: 1.4 }} .words p b {{ color: {ACCENT_DARK}; font-weight: 600 }}
.wt {{ font-size: 23px; font-weight: 700; margin-bottom: 2px }}
.take {{ padding: 14px 24px }} .take .wt {{ font-size: 28px }}
.pair {{ display: flex; gap: 14px }} .pair .take {{ flex: 1 }}
.take ul {{ padding-left: 26px; font-size: 25px; line-height: 1.3 }} .take li {{ margin-top: 4px }}
.vs {{ display: flex; gap: 12px; margin-top: 8px; font-size: 22px; line-height: 1.2; text-align: center }}
.vs div {{ flex: 1 }} .vs .best {{ flex: 1.6 }} .vs b {{ display: block; font-size: 34px }} .vs .best b {{ color: {ACCENT} }}
.kt {{ display: flex; align-items: center; gap: 26px; margin-top: 22px; font-size: 30px; line-height: 1.25 }}
.kt b {{ font-size: 68px; line-height: 1.1; color: {ACCENT}; width: 176px; flex: none; text-align: right }}
.s6 .take {{ padding: 20px 24px }} .s6 .take li {{ font-size: 27px; margin-top: 10px }}
.dt2 {{ font-size: 28px; line-height: 1.35; margin-top: 8px }}
.fine {{ font-size: 21px; text-align: center }}
.tl, .tl2 {{ display: flex; gap: 4px; margin-top: 12px }}
.tl div {{ color: #fff; border-radius: 6px; padding: 12px 16px; font-size: 24px }}
.tl b {{ display: block; font-size: 28px }}
.tl2 {{ margin-top: 6px }} .tl2 div {{ font-size: 23px; line-height: 1.25; padding: 0 16px }}
.tl div, .tl2 div {{ flex-basis: 0 !important; min-width: 0 }}
.groups {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px 28px; margin-top: 8px; font-size: 24px; line-height: 1.3 }}
.groups b {{ display: block }}
.steps {{ display: flex; align-items: center; justify-content: space-between; text-align: center; font-size: 25px; margin-top: 4px }}
.ar {{ font-size: 23px; line-height: 1.3; border-bottom: 3px solid {MID}; padding: 0 14px 6px; position: relative }}
.ar b {{ font-size: 30px }}
.ar::after {{ content: ''; position: absolute; right: -4px; bottom: -10px; border-left: 14px solid {MID};
             border-top: 8px solid transparent; border-bottom: 8px solid transparent }}
"""


def browser() -> str:
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if Path(p).exists():
            return p
    raise RuntimeError("Chrome or Edge is needed to render the cards.")


def main() -> None:
    html = f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>S&amp;P 500 Volatility Forecasting</title><style>{CSS}</style><body>{"".join(slides)}</body></html>'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "cards.html"
        page.write_text(html, encoding="utf-8")
        base = [browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}/profile"]
        pdf, shot = HERE / "sp500_volatility_cards.pdf", Path(tmp) / "all.png"
        subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=120)
        subprocess.run(base + [f"--window-size={W},{H * N}", f"--screenshot={shot}", page.as_uri()], check=True, capture_output=True, timeout=120)
        with Image.open(shot) as im:
            for i in range(N):
                im.crop((0, i * H, W, (i + 1) * H)).save(HERE / f"card_{i + 1}.png")
    print(f"skill {skill:.1f}% | VIX share {vix_share:.1f}% | p main {p_main:.3f}, range {p_range:.1e} | "
          f"VaR {breaches}/{n_days}, passed {n_pass}")


if __name__ == "__main__":
    main()
