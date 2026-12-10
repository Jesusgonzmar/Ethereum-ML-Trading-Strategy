"""Price data: versioned Yahoo Finance snapshots, with an optional refresh."""
from __future__ import annotations

import pandas as pd

from . import config as C


def _snapshot(name: str):
    return C.DATA_DIR / f"{name}.csv"


def load_prices(name: str, ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Return OHLCV prices indexed by date.

    By default the CSV snapshot in ``data/`` is used, so results are reproducible
    offline and unaffected by later Yahoo Finance revisions. With ``refresh=True``
    the series is downloaded again with ``yfinance`` and the snapshot overwritten.
    """
    path = _snapshot(name)
    if refresh or not path.exists():
        import yfinance as yf  # optional dependency, only needed to refresh

        df = yf.download(ticker, start=C.DOWNLOAD_START, end=C.DOWNLOAD_END, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        df = df[["Close", "High", "Low", "Open", "Volume"]]
        C.DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(path)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "Date"
    return df[["Close", "High", "Low", "Open", "Volume"]].sort_index()
