"""Download S&P 500 daily data, compute returns, split by period and build windows."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "sp500.csv"

TICKER = "^GSPC"
HORIZON = 30  # trading days per window = option maturity = n_steps of the simulator (WRAP's benchmark)
START = "1999-01-01"
END = "2026-01-01"

PERIODS = {
    "train": [("2000-01-01", "2007-12-31"), ("2010-01-01", "2016-12-31")],
    "val": [("2017-01-01", "2019-12-31")],
    "test_2008": [("2008-01-01", "2009-12-31")],
    "test_2020": [("2020-01-01", "2020-12-31")],
    "test_recent": [("2021-01-01", "2025-12-31")],
}


def download_prices(force=False):
    """Download daily closes once and cache them in data/sp500.csv."""
    if CSV_PATH.exists() and not force:
        return pd.read_csv(CSV_PATH, index_col=0, parse_dates=True)["close"]

    import yfinance as yf

    df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
    close = df["Close"].squeeze().dropna()
    close.name = "close"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    close.to_frame().to_csv(CSV_PATH)
    return close


def daily_returns(close):
    """Simple daily returns r_t = S_t / S_{t-1} - 1."""
    r = close.pct_change().dropna()
    r.name = "ret"
    return r


def period_returns(returns, period):
    """Returns of a period, as a list of contiguous segments."""
    return [returns.loc[start:end] for start, end in PERIODS[period]]


def make_windows(returns, period, T=HORIZON, stride=1):
    """Rolling windows of T consecutive returns, never crossing a segment boundary.

    Returns an array of shape (n_windows, T) and the start date of each window.
    """
    windows, starts = [], []
    for seg in period_returns(returns, period):
        values = seg.to_numpy()
        for i in range(0, len(values) - T + 1, stride):
            windows.append(values[i:i + T])
            starts.append(seg.index[i])
    return np.array(windows), pd.DatetimeIndex(starts)


if __name__ == "__main__":
    close = download_prices()
    returns = daily_returns(close)
    print(f"{len(returns)} daily returns from {returns.index[0].date()} to {returns.index[-1].date()}")
    print(f"worst day: {returns.min():.2%} on {returns.idxmin().date()}")
    print(f"best day:  {returns.max():.2%} on {returns.idxmax().date()}")
    for period in PERIODS:
        W, _ = make_windows(returns, period)
        print(f"{period:12s} {W.shape[0]:5d} windows of {W.shape[1]} days")