import numpy as np
import pytest

from ethml.backtest import buy_and_hold, max_drawdown, run_backtest, sharpe_ratio


def test_flat_equity_without_signals():
    eq, trades = run_backtest([100, 101, 102, 103], [0, 0, 0, 0])
    assert list(eq) == [100] * 4 and trades == []


def test_long_take_profit():
    # enter at 100 (day 1), close 104 on day 2 -> +3% credited at the TP level
    eq, trades = run_backtest([99, 100, 104, 104], [0, 1, 0, 0])
    assert eq[2] == pytest.approx(103.0) and trades[0].outcome == "TP" and trades[0].side == 1


def test_long_stop_loss_is_capped_at_the_level():
    eq, trades = run_backtest([99, 100, 90, 90], [0, 1, 0, 0])
    assert eq[2] == pytest.approx(99.0) and trades[0].outcome == "SL"  # -1%, not -10%


def test_short_take_profit_and_stop_loss():
    eq, _ = run_backtest([99, 100, 96, 96], [0, -1, 0, 0])
    assert eq[2] == pytest.approx(103.0)
    eq, _ = run_backtest([99, 100, 102, 102], [0, -1, 0, 0])
    assert eq[2] == pytest.approx(99.0)


def test_realised_fill_uses_close():
    eq, _ = run_backtest([99, 100, 90, 90], [0, 1, 0, 0], fill="close")
    assert eq[2] == pytest.approx(90.0)


def test_costs_reduce_equity():
    a, _ = run_backtest([99, 100, 104], [0, 1, 0])
    b, _ = run_backtest([99, 100, 104], [0, 1, 0], cost_per_side=0.001)
    assert b[-1] < a[-1]


def test_no_new_position_on_exit_day_and_no_trade_on_day_zero():
    close = [100, 100, 104, 104, 104]
    sig = [1, 0, 1, 1, 1]  # day-0 signal is never used
    _, trades = run_backtest(close, sig)
    assert trades == []  # entered on day 2 at 104, never reaches TP/SL afterwards


def test_open_position_is_ignored():
    eq, trades = run_backtest([100, 100, 101, 102], [0, 1, 0, 0])
    assert trades == [] and eq[-1] == 100


def test_sharpe_matches_manual_computation():
    eq = np.array([100, 101, 100.5, 102.0])
    r = np.diff(np.log(eq))
    expected = (r.mean() * 252 - 0.01) / (r.std(ddof=1) * np.sqrt(252))
    assert sharpe_ratio(eq)["sharpe"] == pytest.approx(expected)


def test_drawdown_and_buy_and_hold():
    assert max_drawdown([100, 120, 90, 100]) == pytest.approx(-0.25)
    assert list(buy_and_hold([50, 100])) == [100, 200]
