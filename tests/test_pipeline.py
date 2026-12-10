import numpy as np

from ethml import config as C
from ethml.backtest import run_backtest, sharpe_ratio
from ethml.data import load_prices
from ethml.features import add_returns, build_dataset, chronological_split
from ethml.models import evaluate, majority_accuracy, make_mlp, make_rf


def test_snapshots_load_and_have_expected_shape():
    eth = load_prices("eth_usd", C.ETH_TICKER)
    sp = load_prices("gspc", C.SP_TICKER)
    assert len(eth) == 731 and eth.index[0] == np.datetime64("2019-09-01") and eth.index[-1] == np.datetime64("2021-08-31")
    assert len(sp) == 504 and not eth.isna().any().any()


def test_reported_results_are_reproducible():
    """With the pinned seeds the pipeline reproduces the figures of the original notebook."""
    eth = add_returns(load_prices("eth_usd", C.ETH_TICKER))
    train, test = chronological_split(build_dataset(eth))
    rf = make_rf(C.RF_SEED).fit(train[C.FEATURES], train.Target)
    res = evaluate(rf, test[C.FEATURES], test.Target)
    assert res["confusion"].tolist() == [[8, 17], [7, 33]]
    s = sharpe_ratio(run_backtest(test.Close, res["pred"])[0])
    assert round(s["sharpe"], 3) == 5.426 and round(s["return"], 3) == 1.194
    mlp = make_mlp(C.MLP_SEED).fit(train[C.FEATURES], train.Target)
    assert evaluate(mlp, test[C.FEATURES], test.Target)["confusion"].tolist() == [[0, 25], [2, 38]]
    assert round(majority_accuracy(test.Target), 3) == 0.615
