"""GARCH-family models with Student-t errors, forecast walk-forward.

Return model:   r_t = mu + e_t,   e_t = sigma_t * z_t,   z_t ~ standardized t(nu)

GARCH(1,1):     s2_t = omega + alpha e2_{t-1} + beta s2_{t-1}
GJR-GARCH:      s2_t = omega + (alpha + gamma 1[e_{t-1} < 0]) e2_{t-1} + beta s2_{t-1}
EGARCH(1,1,1):  ln s2_t = omega + alpha(|z_{t-1}| - E|z|) + gamma z_{t-1} + beta ln s2_{t-1}

Forecast of the 5-day target:
    E_t[RV_{t,5}] = sum_{k=1..5} E_t[r2_{t+k}] = sum_k (s2_{t+k|t} + mu^2)

GARCH and GJR have closed-form multi-step variance forecasts. EGARCH does not
(it is linear in ln s2, and E[exp(x)] != exp(E[x])), so it is simulated.

Estimation scheme (same monthly schedule as all other models):
* at each refit origin, parameters are estimated on all returns up to it;
* for the following origins the parameters are FIXED and the variance
  recursion is filtered forward with the newly observed returns. Each
  forecast therefore uses only returns up to its own origin.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch.univariate import EGARCH, GARCH, ConstantMean, StudentsT

from .. import config

SPECS = {
    "GARCH": lambda: GARCH(p=1, o=0, q=1),
    "GJR-GARCH": lambda: GARCH(p=1, o=1, q=1),
    "EGARCH": lambda: EGARCH(p=1, o=1, q=1),
}


def _make(returns: pd.Series, name: str, seed: int = config.SEED):
    # The seed lives on the distribution object: in arch 8 this is what makes
    # EGARCH simulation forecasts reproducible run to run.
    return ConstantMean(returns, volatility=SPECS[name](),
                        distribution=StudentsT(seed=np.random.default_rng(seed)), rescale=False)


def fit_garch(returns: pd.Series, name: str):
    """Estimate one GARCH-family model by maximum likelihood."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _make(returns, name).fit(disp="off", show_warning=False)


def persistence(name: str, params: pd.Series) -> float:
    """How slowly a variance shock dies out (half-life = ln 0.5 / ln persistence)."""
    if name == "GARCH":
        return params["alpha[1]"] + params["beta[1]"]
    if name == "GJR-GARCH":  # with symmetric z, a negative shock happens half the time
        return params["alpha[1]"] + 0.5 * params["gamma[1]"] + params["beta[1]"]
    return params["beta[1]"]  # EGARCH: persistence of ln s2


def garch_walk_forward(
    returns: pd.Series,
    name: str,
    start: str = config.OOS_START,
    refit_every: int = config.REFIT_EVERY,
    horizon: int = config.PRIMARY_HORIZON,
    simulations: int = config.EGARCH_SIMULATIONS,
    seed: int = config.SEED,
) -> tuple[pd.Series, pd.DataFrame]:
    """Return (forecasts of E_t[RV_{t,h}], parameter record per refit)."""
    origins = returns.index[returns.index >= pd.Timestamp(start)]
    forecasts = pd.Series(np.nan, index=origins, dtype=float)
    records = []
    params = None

    for b in range(0, len(origins), refit_every):
        block = origins[b : b + refit_every]

        res = fit_garch(returns.loc[: block[0]], name)
        converged = res.convergence_flag == 0
        if converged or params is None:
            params = res.params  # otherwise keep the last good estimate

        record = {"refit_date": block[0], "model": name, "converged": converged,
                  "n_obs": int(res.nobs), "loglik": float(res.loglikelihood)}
        record.update({k: float(v) for k, v in params.items()})
        record["persistence"] = float(persistence(name, params))
        records.append(record)

        fixed = _make(returns.loc[: block[-1]], name, seed=seed + b).fix(params.to_numpy())
        if name == "EGARCH":
            fc = fixed.forecast(horizon=horizon, start=block[0], method="simulation",
                                simulations=simulations, reindex=False)
        else:
            fc = fixed.forecast(horizon=horizon, start=block[0], method="analytic", reindex=False)

        expected_sq = fc.variance.loc[block] + fc.mean.loc[block] ** 2
        forecasts.loc[block] = expected_sq.sum(axis=1).to_numpy()

    return forecasts, pd.DataFrame(records)
