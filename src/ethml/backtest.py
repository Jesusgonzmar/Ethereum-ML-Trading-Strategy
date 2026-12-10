"""Take-profit / stop-loss backtest and performance metrics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C


@dataclass
class Trade:
    entry: int
    exit: int
    side: int
    outcome: str  # "TP" or "SL"


def run_backtest(close, signal, tp: float = C.TAKE_PROFIT, sl: float = C.STOP_LOSS,
                 fill: str = "level", cost_per_side: float = 0.0):
    """Simulate the strategy and return ``(equity, trades)``.

    Rules (identical to the original notebook when ``fill="level"`` and no cost):

    * one position at a time; a position is opened at the close of day ``i`` in the
      direction of ``signal[i]`` (+1 long, -1 short) when the strategy is flat;
    * exits are checked at each subsequent close: take-profit when the position gains
      at least ``tp``, stop-loss when it loses at least ``sl``;
    * no new position is opened on the day of an exit;
    * capital stays flat while no position is open and an open position at the end of
      the sample is ignored (no mark-to-market).

    ``fill="level"`` credits exactly +tp / -sl on exit (as in the original analysis);
    ``fill="close"`` credits the realised return at the exit close, which includes
    overshoots beyond the TP / SL levels. ``cost_per_side`` is a proportional
    transaction cost charged on entry and exit (a supplementary sensitivity only).
    """
    close = np.asarray(close, dtype=float)
    signal = np.asarray(signal)
    n = len(close)
    equity = np.empty(n)
    equity[0] = 100.0
    pos, price, entry = 0, 0.0, 0
    trades: list[Trade] = []
    for i in range(1, n):
        equity[i] = equity[i - 1]
        if pos != 0:
            gain = pos * (close[i] / price - 1.0)
            if gain >= tp or gain <= -sl:
                hit_tp = gain >= tp
                realised = (tp if hit_tp else -sl) if fill == "level" else gain
                equity[i] *= (1.0 + realised) * (1.0 - cost_per_side) ** 2
                trades.append(Trade(entry, i, pos, "TP" if hit_tp else "SL"))
                pos = 0
        elif signal[i] != 0:
            pos, price, entry = int(signal[i]), close[i], i
    return equity, trades


def sharpe_ratio(equity, rf: float = C.RISK_FREE, periods: int = C.TRADING_DAYS) -> dict:
    """Annualised mean log return, volatility and Sharpe ratio of an equity curve."""
    r = np.diff(np.log(np.asarray(equity, dtype=float)))
    mean, vol = r.mean() * periods, r.std(ddof=1) * np.sqrt(periods)
    return {"return": float(mean), "volatility": float(vol), "sharpe": float((mean - rf) / vol)}


def max_drawdown(equity) -> float:
    e = np.asarray(equity, dtype=float)
    return float((e / np.maximum.accumulate(e) - 1.0).min())


def buy_and_hold(close) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    return 100.0 * c / c[0]
