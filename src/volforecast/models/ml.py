"""XGBoost on log realized variance, tuned with purged time-series CV.

Why log: RV is extremely right-skewed. Squared error on raw RV would be
dominated by a handful of crisis weeks; on log RV the loss is close to
symmetric and behaves much like QLIKE (both care about RATIOS, not levels).

The log-retransformation trap: exp(E[log RV]) is the conditional MEDIAN, not
the mean, so exp(prediction) systematically under-forecasts. Duan's (1983)
smearing estimator fixes this:

    E[RV | x] = exp(f(x)) * mean( RV_i / exp(f(x_i)) )

The smearing factor is computed from OUT-OF-SAMPLE cross-validation
predictions (in-sample residuals of boosted trees are too small).

Tuning protocol: a small grid, scored by out-of-sample log-MSE in purged,
expanding-window CV folds inside the training period (2000-2014) only.
Hyperparameters and the smearing factor are then frozen.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .. import config

FIXED_PARAMS = dict(
    objective="reg:squarederror",
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=-1,
    random_state=config.SEED,
)

# Deliberately small: shallow trees and large leaves, because daily volatility
# data has a low signal-to-noise ratio and overfitting is the main risk.
PARAM_GRID = {
    "max_depth": [2, 3, 4],
    "min_child_weight": [20, 100],
    "n_estimators": [300, 800],
}


def _log_target(y: pd.Series) -> np.ndarray:
    return np.log(np.maximum(y.to_numpy(dtype=float), 1e-6))


class XGBVol:
    """Forecaster interface for the backtest engine."""

    def __init__(self, feature_cols, target_col, params: dict, smear: float = 1.0):
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.params = params
        self.smear = smear
        self.model: XGBRegressor | None = None

    def fit(self, train: pd.DataFrame) -> "XGBVol":
        self.model = XGBRegressor(**FIXED_PARAMS, **self.params)
        self.model.fit(train[self.feature_cols], _log_target(train[self.target_col]))
        return self

    def predict_log(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict(rows[self.feature_cols])

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(rows)) * self.smear

    def feature_importance(self) -> pd.Series:
        gain = self.model.get_booster().get_score(importance_type="gain")
        return pd.Series(gain).reindex(self.feature_cols).fillna(0.0)


def purged_folds(n: int, n_folds: int, horizon: int, min_train_frac: float = 0.4):
    """Expanding-window folds: (train_end_exclusive, val_start, val_end_exclusive).

    The h-1 rows before each validation block are dropped from training,
    because their targets overlap the validation period.
    """
    first_val = int(n * min_train_frac)
    edges = np.linspace(first_val, n, n_folds + 1).astype(int)
    return [(edges[i] - horizon + 1, edges[i], edges[i + 1]) for i in range(n_folds)]


def tune_xgb(
    train_df: pd.DataFrame,
    feature_cols,
    target_col: str,
    n_folds: int = 4,
    horizon: int = config.PRIMARY_HORIZON,
) -> tuple[dict, float, pd.DataFrame]:
    """Return (best params, smearing factor, CV results table)."""
    df = train_df.dropna(subset=[target_col])
    folds = purged_folds(len(df), n_folds, horizon)
    y_log = _log_target(df[target_col])

    keys = list(PARAM_GRID)
    rows, oos_preds = [], {}
    for values in itertools.product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        scores, preds = [], []
        for train_end, val_start, val_end in folds:
            model = XGBRegressor(**FIXED_PARAMS, **params)
            model.fit(df[feature_cols].iloc[:train_end], y_log[:train_end])
            p = model.predict(df[feature_cols].iloc[val_start:val_end])
            scores.append(np.mean((y_log[val_start:val_end] - p) ** 2))
            preds.append(p)
        rows.append({**params, "cv_log_mse": float(np.mean(scores)),
                     **{f"fold{i + 1}_log_mse": s for i, s in enumerate(scores)}})
        oos_preds[values] = np.concatenate(preds)

    table = pd.DataFrame(rows).sort_values("cv_log_mse").reset_index(drop=True)
    best = {k: (int(table.loc[0, k])) for k in keys}

    # Smearing factor from the best model's out-of-sample CV predictions.
    val_index = np.concatenate([np.arange(s, e) for _, s, e in folds])
    pred = oos_preds[tuple(best[k] for k in keys)]
    y = df[target_col].to_numpy()[val_index]
    smear = float(np.mean(y / np.exp(pred)))
    return best, smear, table
