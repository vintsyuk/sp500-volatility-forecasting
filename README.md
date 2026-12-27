# S&P 500 Volatility Forecasting: GARCH vs HAR vs XGBoost

**Question:** does machine learning add value over strong econometric baselines when
forecasting S&P 500 volatility, and when?

**Short answer:** XGBoost has the lowest out-of-sample loss (QLIKE 22% below HAR,
2019–2026). But a 5-parameter linear **HAR model with the VIX** gets almost the same
result, and the two cannot be statistically separated on the main target. Most of
the gain comes from **using implied volatility (VIX)**, not from nonlinearity.
GARCH-family models never beat the VIX-based models, and stacking GARCH into
XGBoost (the "hybrid") adds nothing.

![Test-period forecasts](reports/figures/fig07_test_forecasts.png)

## Results (test period 2019-01 to 2026-12, 1,993 forecast origins)

| Model | QLIKE ↓ | vs HAR | DM p-value vs HAR | In 90% MCS | VaR 99% exceptions (exp. ≈ 20) |
|---|---|---|---|---|---|
| **XGBoost** | **0.361** | **+22.1%** | <0.001 | ✅ | 20 |
| Combo (½ GJR-GARCH + ½ XGBoost) | 0.368 | +20.7% | <0.001 | ✅ | 21 |
| **HAR-X** (log-HAR + VIX) | 0.373 | +19.5% | <0.001 | ✅ | 17 |
| Hybrid (XGBoost + GARCH feature) | 0.374 | +19.3% | <0.001 | ✅ | 22 |
| GJR-GARCH | 0.439 | +5.4% | 0.35 | – | 22 |
| GARCH(1,1) | 0.446 | +3.8% | 0.04 | – | 20 |
| EGARCH | 0.458 | +1.3% | 0.86 | – | 23 |
| HAR (log) | 0.464 | 0 | – | – | 19 |
| EWMA (RiskMetrics) | 0.508 | −9.6% | 0.004 | – | 16 |
| Random walk | 0.923 | −99% | <0.001 | – | 20 |

Full tables, regime and yearly breakdowns: [reports/RESULTS.md](reports/RESULTS.md).

### Key findings

1. **The VIX does the heavy lifting.** HAR-X adds one variable (ln VIX) to a 4-parameter
   linear model and closes ~90% of the gap to XGBoost. VIX features take ~43% of
   XGBoost's split gain. XGBoost vs HAR-X: DM p = 0.27 on the main target.
   In validation (2015–2018) HAR-X was actually the best model.
2. **There is *some* evidence ML adds value beyond VIX, but it depends on the proxy.**
   Scored against a less noisy range-based variance proxy (Garman–Klass +
   overnight), XGBoost beats HAR-X clearly (DM p < 0.001), and HAR-X drops out of the
   Model Confidence Set. Noisy targets hide real differences, which is why this check exists.
3. **The hybrid does not help.** Feeding an out-of-sample GJR-GARCH forecast into XGBoost
   does not beat XGBoost alone (p = 0.35). Its forecasts are too high on average
   (forecast/realized = 1.20, Mincer–Zarnowitz rejects), which traces back to a
   crisis-dominated bias-correction factor. A plain 50/50 average does as well,
   without any extra fitting.
4. **Asymmetric GARCH models over-react after crashes.** In high-VIX regimes and in 2020,
   GJR-GARCH and EGARCH did worse than plain GARCH and even than HAR. Fig. 9 shows the
   sharp drop in mid-2020: the leverage term keeps forecasts high after the selloff,
   while realized volatility falls quickly.
5. **Every model passes the standard VaR backtests, so VaR is also scored.** With filtered
   historical simulation, even the random walk passes Kupiec, Christoffersen and the Basel green
   zone: each model's own past surprises correct its scale errors. (Used directly with a normal
   quantile, the random walk would have 81 exceptions instead of 20.) Quantile loss, which can rank
   models, separates them: the four models that use the VIX have 7–8% lower loss than HAR (DM p < 0.02)
   and are the only ones in the 90% MCS. The joint VaR/ES loss gives the same four. They cannot be
   separated from each other.

## Method

**Target.** Forward 5-day realized variance `RV(t,5) = r²(t+1) + … + r²(t+5)` (daily log
returns in %). It is forecast at the close of day t with information up to t only.
A single day's r² has noise of about 141% of its signal; summing 5 days reduces it.

**Models.** All models forecast the same quantity, E_t[RV(t,5)]:

| Family | Models | Notes |
|---|---|---|
| Naive | Random walk, EWMA (λ = 0.94) | No estimation |
| HAR | log-HAR, log-HAR-X (+ ln VIX) | OLS on daily / weekly / monthly past variance, Duan smearing |
| GARCH | GARCH(1,1), GJR-GARCH, EGARCH, all with Student-t errors | Σ of 5 variance forecasts + μ²; EGARCH simulated (no closed form) |
| ML | XGBoost on ln RV | 20 features: HAR terms, down-day variance, Parkinson range, VIX |
| Hybrid | XGBoost + ln(out-of-sample GJR-GARCH forecast) | GARCH member chosen on validation |
| Combination | 0.5 · GJR-GARCH + 0.5 · XGBoost | Fixed weights |

**Leakage controls**, each with a test in `tests/`:
- Every feature at t uses data ≤ t. A truncation test recomputes features on a shortened history and requires identical values.
- Walk-forward with **purging**: at origin t, models train only on rows whose 5-day label ended by t.
- XGBoost is tuned by **purged** time-series CV inside 2000–2014 only. The bias-correction factor comes from out-of-sample CV predictions.
- The GARCH forecasts fed to the hybrid are themselves out-of-sample.
- Every choice (GARCH member, hyperparameters, weights) is frozen before the test period: [model_choices.json](reports/tables/model_choices.json).

**Evaluation.**
- QLIKE and MSE on variance: losses that are robust to proxy noise (Patton 2011).
- Diebold–Mariano tests with HAC variance (4 lags) and the HLN small-sample correction.
- The Model Confidence Set (Hansen, Lunde & Nason 2011).
- Mincer–Zarnowitz regressions, VIX-regime and yearly breakdowns, and a robustness check on a range-based proxy.

**Risk application.** 1-day 99% VaR and 97.5% ES via filtered historical simulation, with Kupiec, Christoffersen, Engle–Manganelli DQ, Basel traffic-light and Acerbi–Szekely Z2 backtests. Models are compared with quantile loss (VaR) and the FZ0 loss (VaR and ES jointly), using the same DM test and MCS.

**Every change made after seeing results** is documented, with the before and after numbers, in [reports/DECISION_LOG.md](reports/DECISION_LOG.md).

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py               # all stages, ~2 minutes
python run_pipeline.py --stage evaluate --stage report   # rerun single stages
python run_pipeline.py --refresh     # download fresh data from Yahoo Finance
pytest -q                            # 31 tests, offline, synthetic data
```

## Notebooks: the guided tour

The code in `src/` does the work; the notebooks explain it with text, charts and
tables. They import the same functions as the pipeline, so they can't disagree
with it. Run `python run_pipeline.py` once first, then open them in order.

| Notebook | Question it answers | Data it may see |
|---|---|---|
| [01_data](notebooks/01_data.ipynb) | What exactly goes in, and is the target leak-free? | everything (no modelling) |
| [02_eda](notebooks/02_eda.ipynb) | Which properties of returns decide the model design? | **up to 2018 only** |
| [03_models_validation](notebooks/03_models_validation.ipynb) | How does each model work, and which choices are made? | **up to 2018 only** |
| [04_test_results_risk](notebooks/04_test_results_risk.ipynb) | Which model wins on unseen data, and is the difference significant? | test period 2019+ |

The order matters for honest results. EDA and model selection never look at the
test years, which are left out by code (with assertions), not by good intentions.
Every modelling choice is frozen in `reports/tables/model_choices.json` before notebook 04 opens the test period.

The first run downloads data and stores a snapshot with SHA-256 hashes in
`data/raw/download_metadata.json`. Later runs reuse it, and results are
byte-identical across reruns (fixed seeds, including the EGARCH simulations).
Raw data is not committed. After `--refresh`, numbers will update with new data.

| Stage | Phase | Main output |
|---|---|---|
| `data` | 1: snapshot, cleaning, features, targets, EDA (up to 2018 only) | `data/processed/features_targets.csv`, figures 1–6 |
| `forecast` | 2–4: walk-forward forecasts for all models | `data/forecasts/oos_forecasts.csv` |
| `evaluate` | 5: metrics, DM, MCS, regimes, robustness | `reports/tables/metrics_*.csv` |
| `risk` | 6: VaR / ES and backtests | `reports/tables/var_es_backtest_test.csv` |
| `report` | 7: result figures and `RESULTS.md` | figures 7–12, `reports/RESULTS.md` |

## Project structure

```
full_project/
├── run_pipeline.py            single entry point (all stages)
├── notebooks/                 01 data → 02 EDA → 03 models & validation → 04 test & risk
├── src/volforecast/
│   ├── config.py              every date, setting and file path
│   ├── data.py                download, snapshot, cleaning, data quality
│   ├── proxies.py             daily variance proxies (r², Parkinson, Garman-Klass)
│   ├── targets.py             forward realized-variance targets
│   ├── features.py            features known at the close of t
│   ├── dataset.py             model-ready table and loaders
│   ├── backtest.py            purged expanding-window walk-forward engine
│   ├── models/
│   │   ├── baselines.py       random walk, EWMA, log-HAR, log-HAR-X
│   │   ├── garch.py           GARCH, GJR-GARCH, EGARCH (Student-t)
│   │   ├── ml.py              XGBoost on log RV, purged CV tuning, smearing
│   │   └── hybrid.py          GARCH-feature stacking and equal-weight combination
│   ├── forecasting.py         runs all models in the right order (Phases 2–4)
│   ├── evaluation.py          QLIKE, Mincer–Zarnowitz, Diebold–Mariano, MCS
│   ├── risk.py                FHS VaR / ES, Kupiec, Christoffersen, Basel, Z2
│   ├── eda.py                 stylized facts
│   ├── report.py              result figures and RESULTS.md
│   └── pipeline.py            stage definitions
├── tests/                     leakage, target, engine, metric and backtest tests
├── data/                      raw snapshot, processed data, forecasts (git-ignored CSVs)
└── reports/
    ├── RESULTS.md             all result tables (auto-generated)
    ├── DECISION_LOG.md        every decision and post-hoc change
    ├── figures/               12 figures
    └── tables/                every table as CSV
```

## Limitations

- **Data source.** Yahoo Finance is not an exchange-certified feed. `^GSPC` Open prices
  in 2000–2007 (and partly 2011–2013) are mostly not real opens
  (see `open_price_quality_by_year.csv`), so range features use High/Low only.
- **Proxy.** Daily data only. Intraday realized variance (5-minute returns) would be a far
  less noisy target, but it is not freely available.
- **Timing.** VIX settles at 4:15 pm ET, 15 minutes after the S&P 500 cash close, so the
  model assumes a forecast made at 4:15 pm.
- **One test path.** 2019–2026 is one sample path with three stress episodes.
  Results may differ in other regimes or markets.
- **VaR horizon.** The daily VaR uses σ = √(5-day forecast / 5), which assumes a flat
  variance path within the week.
- **Hybrid calibration.** The hybrid's bias correction is unstable (see the decision log).
  It was deliberately not re-tuned after seeing the test results.

## References

- Corsi (2009). A simple approximate long-memory model of realized volatility. *J. Financial Econometrics*.
- Patton (2011). Volatility forecast comparison using imperfect volatility proxies. *J. Econometrics*.
- Hansen, Lunde & Nason (2011). The Model Confidence Set. *Econometrica*.
- Diebold & Mariano (1995); Harvey, Leybourne & Newbold (1997). Tests of equal forecast accuracy.
- Glosten, Jagannathan & Runkle (1993); Nelson (1991). GJR-GARCH and EGARCH.
- Duan (1983). Smearing estimate: a nonparametric retransformation method. *JASA*.
- Kupiec (1995); Christoffersen (1998); Acerbi & Szekely (2014). VaR and ES backtesting.

## License

Code: [MIT](LICENSE). Market data comes from Yahoo Finance and is not included in this repository.

**Summary slides:** [PDF](reports/linkedin/sp500_volatility_cards.pdf)
