"""Returns, technical indicators, trading signals and the supervised dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
import ta

from . import config as C


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Arithmetic and logarithmic daily returns."""
    df = df.copy()
    prev = df["Close"].shift(1)
    df["Returns"] = (df["Close"] - prev) / prev
    df["Log Returns"] = np.log(df["Close"] / prev)
    return df


def annualised_stats(log_returns: pd.Series, periods: int = C.TRADING_DAYS, ddof: int = 0) -> tuple[float, float]:
    """Annualised mean log return and volatility.

    ``ddof=0`` (population standard deviation) reproduces the ``np.std`` used in the
    original notebook for the descriptive statistics.
    """
    r = log_returns.dropna()
    return float(r.mean() * periods), float(r.std(ddof=ddof) * np.sqrt(periods))


def ema_crossover_signals(close: pd.Series, short: int = 5, long: int = 20) -> pd.Series:
    """+1 when the short EMA crosses above the long EMA, -1 when it crosses below."""
    s = ta.trend.ema_indicator(close, window=short)
    l_ = ta.trend.ema_indicator(close, window=long)
    cross_up = (s.shift(1) < l_.shift(1)) & (s >= l_)
    cross_dn = (s.shift(1) > l_.shift(1)) & (s <= l_)
    sig = pd.Series(0, index=close.index)
    sig[cross_up] = 1
    sig[cross_dn & ~cross_up] = -1
    sig.iloc[0] = 0
    return sig


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Technical indicators used as model inputs.

    EMAs are expressed relative to the close (EMA / Close). RSI, ATR and Williams %R
    use the default 14-day window of the ``ta`` library. All are causal: the value at
    day t uses only information up to day t.
    """
    df = df.copy()
    for w in C.EMA_WINDOWS:
        df[f"EMA{w}"] = ta.trend.ema_indicator(df["Close"], window=w, fillna=True) / df["Close"]
    df["RSI"] = ta.momentum.rsi(df["Close"], fillna=True)
    df["ATR"] = ta.volatility.average_true_range(df["High"], df["Low"], df["Close"], fillna=True)
    df["WR"] = ta.momentum.williams_r(df["High"], df["Low"], df["Close"], fillna=True)
    return df


def next_day_direction(close: pd.Series) -> pd.Series:
    """Target: +1 if tomorrow's close is higher than today's, otherwise -1."""
    return pd.Series(np.where(close.shift(-1) > close, 1, -1), index=close.index, name="Target")


def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """Supervised dataset: indicators at day t and the direction of day t+1."""
    target = next_day_direction(prices["Close"])
    feat = add_indicators(prices.loc[C.INDICATOR_START:])
    feat["Target"] = target.loc[feat.index]
    return feat.loc[C.SAMPLE_START:C.SAMPLE_END].copy()


def chronological_split(df: pd.DataFrame, test_fraction: float = C.TEST_FRACTION):
    """First (1 - test_fraction) of the rows for training, the remainder for testing."""
    n_test = int(np.ceil(test_fraction * len(df)))
    return df.iloc[:-n_test], df.iloc[-n_test:]
