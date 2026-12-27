"""Daily variance proxies: noisy, observable measurements of latent variance.

All values are in %^2 per day (returns are in percent).

* sq_ret        r_t^2. Unbiased but very noisy: if r = sigma * z with normal z,
                Var(r^2) = 2 sigma^4, i.e. the noise is ~141% of the signal.
* parkinson     (ln H/L)^2 / (4 ln 2). Uses the intraday range, about 5x more
                efficient than r^2, but ignores the overnight gap.
* garman_klass  0.5 (ln H/L)^2 - (2 ln 2 - 1)(ln C/O)^2. Adds open/close info.
* gk_overnight  (ln O_t/C_{t-1})^2 + garman_klass. Garman-Klass plus the
                overnight jump, so it covers the full close-to-close day.

Range-based proxies depend on a reliable Open price; see the
open_price_quality_by_year table before trusting them for early years.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2.0)


def daily_variance_proxies(market: pd.DataFrame) -> pd.DataFrame:
    hl = 100 * np.log(market["High"] / market["Low"])
    co = market["intraday_ret_pct"]
    overnight = market["overnight_ret_pct"]

    out = pd.DataFrame(index=market.index)
    out["sq_ret"] = market["ret_pct"] ** 2
    out["parkinson"] = hl**2 / (4 * LN2)
    out["garman_klass"] = 0.5 * hl**2 - (2 * LN2 - 1) * co**2
    out["gk_overnight"] = overnight**2 + out["garman_klass"]
    return out
