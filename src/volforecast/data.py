"""Download, snapshot and clean daily S&P 500 and VIX data.

Reproducibility rule: the first run downloads from Yahoo Finance and saves a
raw snapshot (CSV + metadata with a SHA-256 hash). Every later run reads the
snapshot, so results do not silently change when Yahoo updates its data.
Use ``run_pipeline.py --refresh`` to download again on purpose.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------
# Download and snapshot
# --------------------------------------------------------------------------
def _tidy_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "Date"
    df = df.sort_index()
    return df[~df.index.duplicated(keep="last")]


def drop_incomplete_session(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Drop today's row if the US session has not finished yet.

    Yahoo returns a live, still-changing bar during market hours. Saving it
    would put a fake "close" into the snapshot.
    """
    now_ny = pd.Timestamp.now(tz="America/New_York")
    last = df.index[-1]
    if last.date() == now_ny.date() and now_ny.hour < 17:
        return df.iloc[:-1], True
    return df, False


def download_daily(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV bars, adjusted for corporate actions."""
    import yfinance as yf  # imported here so tests run without network access

    if end is None:
        # Yahoo's end date is exclusive, so ask for tomorrow.
        end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}.")

    # Recent yfinance versions return (Price, Ticker) MultiIndex columns.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    missing = [c for c in PRICE_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"{ticker}: missing columns {missing}")

    df = _tidy_index(df)[PRICE_COLUMNS].astype(float)
    df, _ = drop_incomplete_session(df)
    return df


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_price_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return _tidy_index(df)


def load_raw_data(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (gspc, vix, source). Reads the snapshot unless refresh=True."""
    snapshot_exists = config.RAW_GSPC_CSV.exists() and config.RAW_VIX_CSV.exists()
    if snapshot_exists and not refresh:
        return read_price_csv(config.RAW_GSPC_CSV), read_price_csv(config.RAW_VIX_CSV), "snapshot"

    gspc = download_daily(config.TICKER, config.START_DATE, config.END_DATE)
    vix = download_daily(config.VIX_TICKER, config.START_DATE, config.END_DATE)

    gspc.to_csv(config.RAW_GSPC_CSV, index_label="Date")
    vix.to_csv(config.RAW_VIX_CSV, index_label="Date")

    metadata = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Yahoo Finance via yfinance (auto_adjust=True)",
        "files": {
            config.RAW_GSPC_CSV.name: {
                "ticker": config.TICKER,
                "rows": len(gspc),
                "first_date": str(gspc.index.min().date()),
                "last_date": str(gspc.index.max().date()),
                "sha256": _sha256(config.RAW_GSPC_CSV),
            },
            config.RAW_VIX_CSV.name: {
                "ticker": config.VIX_TICKER,
                "rows": len(vix),
                "first_date": str(vix.index.min().date()),
                "last_date": str(vix.index.max().date()),
                "sha256": _sha256(config.RAW_VIX_CSV),
            },
        },
    }
    config.RAW_METADATA_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return gspc, vix, "download"


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean_market_data(gspc: pd.DataFrame, vix: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean S&P 500 bars, attach the VIX close and compute returns.

    Returns the cleaned frame and a dictionary of data-quality counts.
    No prices are forward-filled: a missing S&P 500 bar is dropped.
    """
    ohlc = ["Open", "High", "Low", "Close"]
    df = gspc.copy()
    rows_raw = len(df)

    df = df.dropna(subset=ohlc)
    df = df[(df[ohlc] > 0).all(axis=1)]

    # OHLC consistency: High must be the top of the bar, Low the bottom.
    # Inconsistent bars would break range-based variance estimators, so we
    # repair them (and count how many) instead of silently trusting them.
    bar_top = df[["Open", "Close"]].max(axis=1)
    bar_bottom = df[["Open", "Close"]].min(axis=1)
    inconsistent = (df["High"] < bar_top) | (df["Low"] > bar_bottom)
    df["High"] = np.maximum(df["High"], bar_top)
    df["Low"] = np.minimum(df["Low"], bar_bottom)
    df["ohlc_repaired"] = inconsistent

    # VIX: aligned on S&P 500 trading days. Fill at most one missing day,
    # using only the previous value (never a future one).
    df = df.join(vix["Close"].rename("vix_close"), how="left")
    vix_missing_before = int(df["vix_close"].isna().sum())
    df["vix_close"] = df["vix_close"].ffill(limit=1)
    vix_missing_after = int(df["vix_close"].isna().sum())

    prev_close = df["Close"].shift(1)
    df["ret_pct"] = 100 * np.log(df["Close"] / prev_close)
    df["overnight_ret_pct"] = 100 * np.log(df["Open"] / prev_close)
    df["intraday_ret_pct"] = 100 * np.log(df["Close"] / df["Open"])
    # If Open equals yesterday's Close, the "open" was not a real traded
    # price. Range estimators are then less reliable for that day.
    df["open_equals_prev_close"] = (df["Open"] - prev_close).abs() <= 1e-6 * prev_close

    df = df.iloc[1:]  # first row has no previous close, so no return

    quality = {
        "rows_raw": rows_raw,
        "rows_clean": len(df),
        "first_date": str(df.index.min().date()),
        "last_date": str(df.index.max().date()),
        "ohlc_bars_repaired": int(df["ohlc_repaired"].sum()),
        "vix_missing_before_fill": vix_missing_before,
        "vix_missing_after_fill": vix_missing_after,
        "share_open_equals_prev_close": float(df["open_equals_prev_close"].mean()),
    }
    return df, quality


def open_quality_by_year(market: pd.DataFrame) -> pd.DataFrame:
    """Per-year data-quality table, used to decide if range proxies are usable."""
    grouped = market.groupby(market.index.year)
    table = pd.DataFrame({
        "sessions": grouped.size(),
        "share_open_equals_prev_close": grouped["open_equals_prev_close"].mean(),
        "ohlc_bars_repaired": grouped["ohlc_repaired"].sum(),
        "share_zero_range": grouped.apply(lambda g: (g["High"] == g["Low"]).mean()),
        "vix_missing": grouped["vix_close"].apply(lambda s: s.isna().sum()),
    })
    table.index.name = "year"
    return table
