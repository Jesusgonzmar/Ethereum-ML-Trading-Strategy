"""Central configuration: every parameter of the analysis lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "report" / "figures"
TAB_DIR = ROOT / "report" / "tables"

# --- data -------------------------------------------------------------------
ETH_TICKER = "ETH-USD"
SP_TICKER = "^GSPC"
DOWNLOAD_START = "2019-09-01"
DOWNLOAD_END = "2021-09-01"  # exclusive in Yahoo Finance, last price is 31 Aug 2021

# --- modelling sample (see "Replication note" in the README and the report) ---
# Technical indicators are computed on prices from INDICATOR_START; the first
# 29 observations are discarded as warm-up, so the modelling sample starts on
# SAMPLE_START. The sample ends on SAMPLE_END; the target of the last row uses
# the close of the following day, which is available in the data.
INDICATOR_START = "2019-10-29"
SAMPLE_START = "2019-11-27"
SAMPLE_END = "2021-08-28"
TEST_FRACTION = 0.10  # chronological hold-out (last 10% of the sample)

EMA_WINDOWS = (5, 20, 50, 100)
FEATURES = ["EMA5", "EMA20", "EMA50", "EMA100", "RSI", "ATR", "WR"]

# --- strategy ---------------------------------------------------------------
TAKE_PROFIT = 0.03
STOP_LOSS = 0.01
RISK_FREE = 0.01
TRADING_DAYS = 252  # annualisation factor used throughout, as in the original notebook

# --- reproducibility --------------------------------------------------------
# The original notebook did not fix any random seed. These two seeds reproduce
# the confusion matrices and the Sharpe ratio printed in that notebook exactly
# (many other seeds give the same MLP matrix; see the robustness analysis).
RF_SEED = 2780
MLP_SEED = 35
ROBUSTNESS_SEEDS = 200
RANDOM_SIGNAL_DRAWS = 2000
