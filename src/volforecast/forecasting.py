"""Phases 2-4: produce out-of-sample forecasts for every model.

Order matters, because every decision must be made before the test period:

1. Baselines (RW, EWMA, HAR, HAR-X) and GARCH family, walk-forward from 2003.
2. Choose ONE GARCH-family member by validation QLIKE (2015-2018).
3. Tune XGBoost by purged CV on 2000-2014 only; freeze; walk-forward from 2015.
4. Hybrid: XGBoost + out-of-sample ln(GARCH forecast) feature, tuned on
   2003-2014 only; walk-forward from 2015.
5. Equal-weight combination of the chosen GARCH and XGBoost.

All decisions are saved to model_choices.json, so the test-period results
can be checked against what was fixed beforehand.
"""
from __future__ import annotations

import json
from typing import Callable

import numpy as np
import pandas as pd

from . import config
from .backtest import walk_forward
from .dataset import FEATURE_COLUMNS, target_column
from .evaluation import qlike
from .models.baselines import HAR, HAR_COLUMNS, HARX_COLUMNS, ewma_forecast, random_walk_forecast
from .models.garch import SPECS, garch_walk_forward
from .models.hybrid import GARCH_FEATURE, add_garch_feature, equal_weight_combination
from .models.ml import XGBVol, tune_xgb

MODEL_ORDER = ["RW", "EWMA", "HAR", "HAR-X", "GARCH", "GJR-GARCH", "EGARCH", "XGBoost", "Hybrid", "Combo"]


def period_labels(index: pd.DatetimeIndex, horizon: int = config.PRIMARY_HORIZON) -> np.ndarray:
    """burn-in / validation / purged / test.

    The last h validation origins are labelled 'purged': their 5-day targets
    contain returns from the first days of the test period, so they must not
    be used to score or choose models.
    """
    labels = np.where(
        index < pd.Timestamp(config.VALIDATION_START), "burn-in",
        np.where(index < pd.Timestamp(config.TEST_START), "validation", "test"),
    ).astype(object)
    validation_pos = np.flatnonzero(labels == "validation")
    labels[validation_pos[-horizon:]] = "purged"
    return labels


def _tuning_rows(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Training-period rows whose targets end before the validation period."""
    return df.loc[: config.TRAIN_END].iloc[:-horizon]


def run_forecasts(df: pd.DataFrame, log: Callable[[str], None] = print) -> pd.DataFrame:
    h = config.PRIMARY_HORIZON
    target = target_column(h)
    out = pd.DataFrame(index=df.index[df.index >= pd.Timestamp(config.OOS_START)])
    out.index.name = "Date"
    out["period"] = period_labels(out.index)
    out["target"] = df[target]
    out["target_gkon"] = df[target_column(h, "gkon")]
    out["vix"] = df["vix"]
    out["ret_next_day"] = df["ret_pct"].shift(-1)  # used only by the VaR backtest

    # ---- Phase 2: baselines ------------------------------------------------
    log("  baselines: RW, EWMA, HAR, HAR-X")
    out["RW"] = random_walk_forecast(df)
    out["EWMA"] = ewma_forecast(df)
    out["HAR"] = walk_forward(lambda: HAR(HAR_COLUMNS, target), df, target, config.OOS_START)
    out["HAR-X"] = walk_forward(lambda: HAR(HARX_COLUMNS, target), df, target, config.OOS_START)

    # ---- Phase 3: GARCH family --------------------------------------------
    params = []
    for name in SPECS:
        log(f"  {name} (monthly refits since {config.OOS_START})")
        forecast, record = garch_walk_forward(df["ret_pct"], name)
        out[name] = forecast
        params.append(record)
    pd.concat(params, ignore_index=True).to_csv(config.GARCH_PARAMS_CSV, index=False)

    validation = out[out["period"] == "validation"].dropna(subset=["target"])
    selection = pd.DataFrame({
        "model": list(SPECS),
        "validation_qlike": [qlike(validation["target"], validation[m]).mean() for m in SPECS],
    })
    best_garch = selection.loc[selection["validation_qlike"].idxmin(), "model"]
    selection["selected"] = selection["model"] == best_garch
    selection.to_csv(config.GARCH_SELECTION_CSV, index=False)
    log(f"  selected on validation: {best_garch}")

    # ---- Phase 4a: XGBoost -------------------------------------------------
    log("  XGBoost: tuning with purged CV on 2000-2014")
    xgb_params, xgb_smear, xgb_table = tune_xgb(_tuning_rows(df, h), FEATURE_COLUMNS, target)
    xgb_table.to_csv(config.XGB_TUNING_CSV, index=False)
    log(f"  XGBoost params {xgb_params}, smearing {xgb_smear:.3f}; walk-forward from 2015")
    final_models = {}
    out["XGBoost"] = walk_forward(
        lambda: XGBVol(FEATURE_COLUMNS, target, xgb_params, xgb_smear),
        df, target, config.VALIDATION_START,
        on_fit=lambda date, model: final_models.update(XGBoost=model),
    )

    # ---- Phase 4b: hybrid --------------------------------------------------
    df_h = add_garch_feature(df, out[best_garch]).dropna(subset=[GARCH_FEATURE])
    hybrid_cols = FEATURE_COLUMNS + [GARCH_FEATURE]
    log(f"  Hybrid: tuning with purged CV on {config.OOS_START[:4]}-2014")
    hyb_params, hyb_smear, hyb_table = tune_xgb(_tuning_rows(df_h, h), hybrid_cols, target)
    hyb_table.to_csv(config.HYBRID_TUNING_CSV, index=False)
    log(f"  Hybrid params {hyb_params}, smearing {hyb_smear:.3f}; walk-forward from 2015")
    out["Hybrid"] = walk_forward(
        lambda: XGBVol(hybrid_cols, target, hyb_params, hyb_smear),
        df_h, target, config.VALIDATION_START,
        on_fit=lambda date, model: final_models.update(Hybrid=model),
    )

    out["Combo"] = equal_weight_combination(out[best_garch], out["XGBoost"])

    importance = pd.DataFrame({name: m.feature_importance() for name, m in final_models.items()})
    importance = importance / importance.sum()  # share of total gain
    importance.index.name = "feature"
    importance.to_csv(config.FEATURE_IMPORTANCE_CSV)

    choices = {
        "decided_before_test_period": True,
        "selected_garch_family": best_garch,
        "selection_metric": "mean QLIKE on validation 2015-2018",
        "xgboost": {"params": xgb_params, "smearing_factor": xgb_smear,
                    "tuned_on": "2000-2014, purged expanding CV, 4 folds"},
        "hybrid": {"params": hyb_params, "smearing_factor": hyb_smear,
                   "garch_feature_from": best_garch,
                   "tuned_on": f"{config.OOS_START[:4]}-2014, purged expanding CV, 4 folds"},
        "combo": f"0.5 * {best_garch} + 0.5 * XGBoost (fixed weights)",
        "refit_every_sessions": config.REFIT_EVERY,
        "last_refit_feature_importance": "xgboost_feature_importance.csv",
    }
    config.MODEL_CHOICES_JSON.write_text(json.dumps(choices, indent=2), encoding="utf-8")

    cols = ["period", "target", "target_gkon", "vix", "ret_next_day"] + MODEL_ORDER
    return out[cols]


def load_forecasts() -> pd.DataFrame:
    return pd.read_csv(config.FORECASTS_CSV, index_col="Date", parse_dates=True)


def load_model_choices() -> dict:
    return json.loads(config.MODEL_CHOICES_JSON.read_text(encoding="utf-8"))
