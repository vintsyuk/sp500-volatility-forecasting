"""The full pipeline as five stages. Each stage reads the previous stage's
CSV outputs (paths in config.py), so any stage can be rerun on its own."""
from __future__ import annotations

import time

import pandas as pd

from . import config, data, dataset, eda, evaluation, report, risk
from .features import feature_dictionary
from .forecasting import MODEL_ORDER, load_forecasts, load_model_choices, run_forecasts


def stage_data(refresh: bool = False) -> None:
    """Phase 1: snapshot, cleaning, features, targets, EDA."""
    gspc, vix, source = data.load_raw_data(refresh=refresh)
    print(f"  source: {source} | S&P 500 rows: {len(gspc)} | VIX rows: {len(vix)}")
    market, quality = data.clean_market_data(gspc, vix)
    market.to_csv(config.MARKET_DATA_CSV, index_label="Date")
    data.open_quality_by_year(market).to_csv(config.OPEN_QUALITY_CSV)
    for key, value in quality.items():
        print(f"  {key}: {value}")
    ds = dataset.build_dataset(market)
    ds.to_csv(config.FEATURES_TARGETS_CSV, index_label="Date")
    feature_dictionary().to_csv(config.FEATURE_DICTIONARY_CSV, index=False)
    print(f"  dataset: {len(ds)} rows, {len(dataset.FEATURE_COLUMNS)} features, "
          f"splits {ds['split'].value_counts().to_dict()}")
    eda.run_all(market, ds)


def stage_forecast() -> None:
    """Phases 2-4: walk-forward forecasts for every model."""
    fc = run_forecasts(dataset.load_dataset(), log=lambda msg: print(msg, flush=True))
    fc.to_csv(config.FORECASTS_CSV, index_label="Date")


def stage_evaluate() -> None:
    """Phase 5: metrics, tests, MCS, regimes, robustness."""
    fc = load_forecasts()
    models = MODEL_ORDER
    evaluation.evaluate_period(fc, models, "validation").to_csv(config.METRICS_VALIDATION_CSV, index=False)
    test = evaluation.evaluate_period(fc, models, "test")
    test.to_csv(config.METRICS_TEST_CSV, index=False)
    evaluation.evaluate_period(fc, models, "test", target_col="target_gkon").to_csv(
        config.METRICS_TEST_RANGE_PROXY_CSV, index=False)
    evaluation.qlike_by_group(fc, models, "test", evaluation.vix_regime(fc["vix"])).to_csv(
        config.REGIME_TEST_CSV, index_label="regime")
    years = pd.Series(fc.index.year, index=fc.index)
    evaluation.qlike_by_group(fc, models, "test", years).to_csv(config.YEARLY_TEST_CSV, index_label="year")
    evaluation.dm_matrix(fc, models, "test").to_csv(config.DM_MATRIX_TEST_CSV)
    print(test[["model", "qlike", "qlike_skill_vs_har_pct", "dm_pvalue_vs_har", "in_mcs_90"]]
          .to_string(index=False))


def stage_risk() -> None:
    """Phase 6: VaR / ES forecasts and backtests."""
    var_fc, table, yearly = risk.run_risk(load_forecasts(), MODEL_ORDER)
    var_fc.to_csv(config.VAR_FORECASTS_CSV, index_label="Date")
    table.to_csv(config.VAR_BACKTEST_CSV, index=False)
    yearly.to_csv(config.VAR_YEARLY_CSV)
    print(table[["model", "var99_exceptions", "kupiec_pvalue", "christoffersen_ind_pvalue",
                 "basel_zone_last_250d"]].to_string(index=False))


def stage_report() -> None:
    """Phase 7: figures and RESULTS.md."""
    fc = load_forecasts()
    garch = load_model_choices()["selected_garch_family"]
    regime = pd.read_csv(config.REGIME_TEST_CSV, index_col="regime")
    order = [r for r in regime.index if r.startswith("calm")] + \
            [r for r in regime.index if r.startswith("normal")] + \
            [r for r in regime.index if r.startswith("stressed")]
    var_table = pd.read_csv(config.VAR_BACKTEST_CSV)
    var_model = pd.read_csv(config.METRICS_TEST_CSV).iloc[0]["model"]  # best test QLIKE
    plotted = [m for m in MODEL_ORDER if m != "RW"]  # RW's huge losses squash the scale
    figures = [
        report.plot_test_forecasts(fc, garch),
        report.plot_regimes(regime.loc[order], plotted),
        report.plot_cumulative_gain(fc, plotted),
        report.plot_garch_parameters(pd.read_csv(config.GARCH_PARAMS_CSV)),
        report.plot_feature_importance(pd.read_csv(config.FEATURE_IMPORTANCE_CSV, index_col="feature")),
        report.plot_var(pd.read_csv(config.VAR_FORECASTS_CSV, index_col="Date", parse_dates=True), var_model),
    ]
    report.write_results_md(figures)
    print(f"  wrote {config.RESULTS_MD.relative_to(config.PROJECT_ROOT)}")


STAGES = {
    "data": stage_data,
    "forecast": stage_forecast,
    "evaluate": stage_evaluate,
    "risk": stage_risk,
    "report": stage_report,
}


def run(stages: list[str], refresh: bool = False) -> None:
    config.ensure_dirs()
    for name in stages:
        start = time.time()
        print(f"[{name}] {STAGES[name].__doc__.splitlines()[0]}", flush=True)
        if name == "data":
            stage_data(refresh=refresh)
        else:
            STAGES[name]()
        print(f"[{name}] done in {time.time() - start:.0f}s", flush=True)
