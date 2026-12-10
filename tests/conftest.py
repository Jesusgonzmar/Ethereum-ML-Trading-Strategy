import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def prices():
    """Synthetic daily OHLCV random walk covering the configured sample."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2019-09-01", "2021-08-31", freq="D")
    close = 200 * np.exp(np.cumsum(rng.normal(0.002, 0.04, len(idx))))
    high = close * (1 + rng.uniform(0, 0.03, len(idx)))
    low = close * (1 - rng.uniform(0, 0.03, len(idx)))
    return pd.DataFrame({"Close": close, "High": high, "Low": low, "Open": close, "Volume": 1e9}, index=idx)
