"""Baselines every other model has to beat.

All forecasts are E_t[RV_{t,5}] in %^2 (the sum of the next 5 squared returns).

* Random walk  "next week looks like last week": 5 * mean(r^2 over t-4..t).
* EWMA         RiskMetrics: s2_{t+1} = lam * s2_t + (1 - lam) * r_t^2, lam = 0.94.
               A GARCH(1,1) with omega = 0 and alpha + beta = 1: no mean
               reversion, so the forecast is flat: 5 * s2_{t+1}.
* HAR          Corsi (2009), estimated in logs (log-HAR):
                   ln RV_{t,5} = b0 + b_d ln rv_d + b_w ln rv_w + b_m ln rv_m + e
               then E[RV] = exp(fit) * mean(exp(residuals))  (Duan smearing).
* HAR-X        log-HAR plus ln(VIX).

Why logs (see reports/DECISION_LOG.md): the first run used the textbook
levels HAR. With VIX added, the levels model predicted NEGATIVE variances on
120 calm days of the 2017 validation period (low VIX x negative intercept),
which made its validation QLIKE explode. The log specification cannot
produce negative variance, matches the log target of the ML models, and is
widely used in the realized-volatility literature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

HAR_COLUMNS = ["log_rv_d", "log_rv_w", "log_rv_m"]
HARX_COLUMNS = HAR_COLUMNS + ["log_vix"]


def random_walk_forecast(df: pd.DataFrame, horizon: int = config.PRIMARY_HORIZON) -> pd.Series:
    return horizon * df["rv_w"]


def ewma_forecast(
    df: pd.DataFrame, lam: float = config.EWMA_LAMBDA, horizon: int = config.PRIMARY_HORIZON
) -> pd.Series:
    """Causal EWMA recursion over the full history; value at t uses r up to t."""
    r2 = (df["ret_pct"] ** 2).to_numpy()
    s2 = np.empty_like(r2)
    prev = r2[:22].mean()  # initial variance: first month
    for i, x in enumerate(r2):
        prev = lam * prev + (1 - lam) * x  # = sigma^2_{t+1 | t}
        s2[i] = prev
    return pd.Series(horizon * s2, index=df.index)


class HAR:
    """log-HAR(-X): OLS of ln(target) on [1, columns], smearing retransform."""

    def __init__(self, columns: list[str], target_col: str):
        self.columns = columns
        self.target_col = target_col
        self.coef_: np.ndarray | None = None
        self.smear_: float = 1.0

    def _design(self, rows: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.ones(len(rows)), rows[self.columns].to_numpy()])

    def fit(self, train: pd.DataFrame) -> "HAR":
        X = self._design(train)
        y = np.log(np.maximum(train[self.target_col].to_numpy(), 1e-6))
        self.coef_, *_ = np.linalg.lstsq(X, y, rcond=None)
        # In-sample residuals are fine here: 4-5 parameters on thousands of rows.
        self.smear_ = float(np.mean(np.exp(y - X @ self.coef_)))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.exp(self._design(rows) @ self.coef_) * self.smear_
