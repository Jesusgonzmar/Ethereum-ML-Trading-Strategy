import numpy as np

from ethml import config as C
from ethml.features import (
    add_indicators,
    add_returns,
    annualised_stats,
    build_dataset,
    chronological_split,
    ema_crossover_signals,
    next_day_direction,
)


def test_target_is_next_day_direction(prices):
    t = next_day_direction(prices["Close"])
    c = prices["Close"].to_numpy()
    assert (t.to_numpy()[:-1] == np.where(c[1:] > c[:-1], 1, -1)).all()


def test_indicators_are_causal(prices):
    """Changing future prices must not change past indicator values (no look-ahead)."""
    base = add_indicators(prices)
    altered = prices.copy()
    altered.iloc[-20:, :4] *= 3.0
    after = add_indicators(altered)
    cols = C.FEATURES
    assert np.allclose(base[cols].iloc[:-20], after[cols].iloc[:-20])


def test_dataset_shape_and_split(prices):
    ds = build_dataset(prices)
    assert ds.index[0] == np.datetime64(C.SAMPLE_START) and ds.index[-1] == np.datetime64(C.SAMPLE_END)
    assert len(ds) == 641
    assert set(ds["Target"].unique()) <= {-1, 1}
    train, test = chronological_split(ds)
    assert len(train) == 576 and len(test) == 65
    assert train.index.max() < test.index.min()  # chronological, no shuffling


def test_returns_and_stats(prices):
    df = add_returns(prices)
    assert np.isclose(df["Log Returns"].iloc[1], np.log(prices.Close.iloc[1] / prices.Close.iloc[0]))
    m, v = annualised_stats(df["Log Returns"])
    assert np.isclose(m, df["Log Returns"].mean() * 252)
    assert v > 0


def test_ema_crossover_has_alternating_signs(prices):
    sig = ema_crossover_signals(prices["Close"])
    nz = sig[sig != 0].to_numpy()
    assert len(nz) > 2 and (nz[1:] != nz[:-1]).all()
