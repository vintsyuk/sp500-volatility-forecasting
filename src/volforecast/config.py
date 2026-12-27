"""Central configuration for the whole project.

Every date, horizon and file path lives here. Later phases import the CSV
paths from this module, so a file name is defined in exactly one place.

Units used throughout the project
---------------------------------
* Returns are daily log returns in PERCENT:  r_t = 100 * ln(P_t / P_{t-1}).
* Variances are therefore in %^2 (per day, or summed over h days).
* To turn an h-day variance into an annualised volatility in %:
      vol_annual = sqrt(252 / h * variance)
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Data source
# --------------------------------------------------------------------------
TICKER = "^GSPC"          # S&P 500 index (Yahoo Finance)
VIX_TICKER = "^VIX"       # CBOE Volatility Index (30-day implied volatility)
START_DATE = "2000-01-01"
END_DATE: str | None = None   # None = up to the latest completed session

# --------------------------------------------------------------------------
# Research design (decided in the methodology review)
# --------------------------------------------------------------------------
PRIMARY_HORIZON = 5            # forecast target: forward 5-day realized variance
HORIZONS = (1, 5, 22)          # 1 = noisy reference, 22 = monthly (VIX horizon)
TRADING_DAYS = 252

TRAIN_END = "2014-12-31"       # initial training window: 2000-2014
VALIDATION_START = "2015-01-01"
VALIDATION_END = "2018-12-31"  # validation: 2015-2018 (model choice)
TEST_START = "2019-01-01"      # test: 2019 onwards, used once at the very end

# --------------------------------------------------------------------------
# Walk-forward backtest
# --------------------------------------------------------------------------
OOS_START = "2003-01-01"   # first forecast origin for baselines and GARCH models
                           # (3 years of burn-in; these out-of-sample GARCH
                           # forecasts are also the training input of the hybrid)
REFIT_EVERY = 21           # re-estimate every model once a month (21 sessions);
                           # between refits, forecasts still use the newest data
SEED = 42
EWMA_LAMBDA = 0.94         # RiskMetrics daily decay
EGARCH_SIMULATIONS = 1000  # EGARCH has no closed-form multi-step forecast

# --------------------------------------------------------------------------
# Evaluation and risk
# --------------------------------------------------------------------------
DM_LAGS = PRIMARY_HORIZON - 1  # overlapping 5-day targets -> MA(4) loss errors
MCS_SIZE = 0.10                # 90% Model Confidence Set
MCS_REPS = 2000
MCS_BLOCK = 22                 # mean block length of the stationary bootstrap
VIX_REGIMES = (15.0, 25.0)     # calm < 15 <= normal < 25 <= stressed
VAR_ALPHA = 0.01               # 99% VaR (Basel backtesting level)
ES_ALPHA = 0.025               # 97.5% ES (Basel FRTB level)

# --------------------------------------------------------------------------
# Folders
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# --------------------------------------------------------------------------
# Phase 1 output files (= inputs of later phases)
# --------------------------------------------------------------------------
# Raw snapshots, exactly as downloaded (never edited by hand)
RAW_GSPC_CSV = RAW_DIR / "gspc_daily_raw.csv"
RAW_VIX_CSV = RAW_DIR / "vix_daily_raw.csv"
RAW_METADATA_JSON = RAW_DIR / "download_metadata.json"

# Cleaned market data: OHLC + VIX + returns + quality flags
MARKET_DATA_CSV = PROCESSED_DIR / "market_data_clean.csv"

# Model-ready table: features (known at close of t) + forward targets + split
FEATURES_TARGETS_CSV = PROCESSED_DIR / "features_targets.csv"

# Report tables
OPEN_QUALITY_CSV = TABLES_DIR / "open_price_quality_by_year.csv"
FEATURE_DICTIONARY_CSV = TABLES_DIR / "feature_dictionary.csv"
RETURN_STATS_CSV = TABLES_DIR / "return_summary_stats.csv"
STYLIZED_FACTS_CSV = TABLES_DIR / "stylized_facts.csv"

# --------------------------------------------------------------------------
# Phase 2-4 outputs: out-of-sample forecasts and model-building records
# --------------------------------------------------------------------------
FORECAST_DIR = DATA_DIR / "forecasts"
FORECASTS_CSV = FORECAST_DIR / "oos_forecasts.csv"   # one column per model
GARCH_PARAMS_CSV = TABLES_DIR / "garch_parameters_by_refit.csv"
GARCH_SELECTION_CSV = TABLES_DIR / "garch_family_selection_validation.csv"
XGB_TUNING_CSV = TABLES_DIR / "xgboost_tuning_cv.csv"
HYBRID_TUNING_CSV = TABLES_DIR / "hybrid_tuning_cv.csv"
FEATURE_IMPORTANCE_CSV = TABLES_DIR / "xgboost_feature_importance.csv"
MODEL_CHOICES_JSON = TABLES_DIR / "model_choices.json"  # frozen pre-test decisions

# --------------------------------------------------------------------------
# Phase 5-6 outputs: evaluation and risk
# --------------------------------------------------------------------------
METRICS_VALIDATION_CSV = TABLES_DIR / "metrics_validation.csv"
METRICS_TEST_CSV = TABLES_DIR / "metrics_test.csv"
METRICS_TEST_RANGE_PROXY_CSV = TABLES_DIR / "metrics_test_range_proxy.csv"
REGIME_TEST_CSV = TABLES_DIR / "qlike_by_vix_regime_test.csv"
YEARLY_TEST_CSV = TABLES_DIR / "qlike_by_year_test.csv"
DM_MATRIX_TEST_CSV = TABLES_DIR / "diebold_mariano_matrix_test.csv"
VAR_FORECASTS_CSV = FORECAST_DIR / "var_es_forecasts_test.csv"
VAR_BACKTEST_CSV = TABLES_DIR / "var_es_backtest_test.csv"
VAR_YEARLY_CSV = TABLES_DIR / "var_exceptions_by_year_test.csv"
RESULTS_MD = REPORTS_DIR / "RESULTS.md"


def ensure_dirs() -> None:
    """Create every output folder if it does not exist yet."""
    for folder in (RAW_DIR, PROCESSED_DIR, FORECAST_DIR, FIGURES_DIR, TABLES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
