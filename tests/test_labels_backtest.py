from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from adaptive_stat_arb.backtest import PortfolioRules, simulate
from adaptive_stat_arb.discovery import Pair
from adaptive_stat_arb.labels import TradingRules, label_event, unit_shares


def example(spreads):
    # Known price-level hedge, one unit A minus one unit B, $200 starting gross.
    frame = pd.DataFrame({"A": np.array(spreads) + 100., "B": 100.},
                         index=pd.bdate_range("2024-01-01", periods=len(spreads)))
    pair = Pair("A", "B", 1., 0., 0., 1., 5., .85, 1., .01, .01, .2, 10,
                "2023-12-29", "level")
    return frame, pair


def signal(frame, pair):
    return pd.DataFrame([{**asdict(pair), "event_id": "1", "pair_id": pair.pair_id,
                          "signal_time": frame.index[0], "feature_time": frame.index[0],
                          "prediction_time": frame.index[0], "direction": 1,
                          "entry_z": -2.5, "accept": True}])


@pytest.mark.parametrize("spreads,expected", [([-2.5, -2, 0, .1, .2], "target"),
                                              ([-2.5, -3, -4.5, -4, -3], "stop"),
                                              ([-2.5, -2, -2, -2, -2], "timeout")])
def test_barrier_and_execution(spreads, expected):
    frame, pair = example(spreads)
    label = label_event(frame, pair, 0, TradingRules(horizon=2))
    assert label["outcome"] == expected
    assert label["entry_time"] == frame.index[1]
    assert label["exit_time"] == frame.index[3]
    assert label["risk"] == (expected != "target")


def test_favorable_overshoot_not_stop():
    frame, pair = example([-2.5, -2, 5, 5, 5])
    assert label_event(frame, pair, 0, TradingRules())["outcome"] == "target"


def test_censoring_and_missing():
    frame, pair = example([-2.5, -2, -2])
    label = label_event(frame, pair, 0, TradingRules(horizon=10))
    assert label["censored"] and np.isnan(label["success"])
    frame.iloc[1, 0] = np.nan
    assert label_event(frame, pair, 0, TradingRules())["outcome"] == "unavailable_entry"


def test_costs_can_make_target_unsuccessful():
    frame, pair = example([-2.5, -.001, 0, 0, 0])
    label = label_event(frame, pair, 0, TradingRules())
    assert label["outcome"] == "target" and label["success"] == 0


@pytest.mark.parametrize("direction", [-1, 1])
def test_long_short_share_pnl(direction):
    frame, pair = example([-2.5, -2, 0, .1, .2])
    q = unit_shares(pair, direction, frame.iloc[1].to_numpy())
    assert abs(q) @ frame.iloc[1].to_numpy() == pytest.approx(1.)
    assert np.sign(q @ (frame.iloc[3] - frame.iloc[1])) == direction


def test_labels_match_portfolio_and_cost_reconciliation():
    frame, pair = example([-2.5, -2, 0, .1, .2, .3])
    rules = TradingRules()
    allocation = PortfolioRules(initial_capital=1000, pair_fraction=.1)
    label = label_event(frame, pair, 0, rules)
    result = simulate(frame, signal(frame, pair), frame.index[0], frame.index[-1], rules, allocation)
    trade = result["trades"].iloc[0]
    assert trade.net_pnl / 100 == pytest.approx(label["net_payoff"])
    assert trade.entry_time > trade.signal_time
    assert trade.exit_time == label["exit_time"]
    assert result["daily"].equity.iloc[-1] - 1000 == pytest.approx(trade.net_pnl)
    assert result["daily"].turnover.sum() > .19


def test_costs_reduce_returns_and_future_labels_ignored():
    frame, pair = example([-2.5, -2, 0, .1, .2, .3])
    events = signal(frame, pair)
    params = (frame.index[0], frame.index[-1])
    zero = TradingRules(commission_bps=0, slippage_bps=0, borrow_rate=0)
    base = simulate(frame, events, *params, zero, PortfolioRules())
    cost = simulate(frame, events, *params, TradingRules(), PortfolioRules())
    assert cost["daily"].equity.iloc[-1] < base["daily"].equity.iloc[-1]
    events["success"] = 1
    events["exit_time"] = frame.index[1]
    pd.testing.assert_frame_equal(base["daily"], simulate(frame, events, *params, zero, PortfolioRules())["daily"])


def test_overlapping_pair_rejected():
    frame, pair = example([-2.5, -2.5, -2.5, -1, 0, 0, 0])
    events = signal(frame, pair)
    extra = events.copy().assign(event_id="2", signal_time=frame.index[1])
    result = simulate(frame, pd.concat([events, extra]), frame.index[0], frame.index[-1],
                      TradingRules(), PortfolioRules())
    assert len(result["trades"]) == 1
    assert "pair_already_open" in result["decisions"].reason.values


def test_netting_opposite_orders():
    frame, pair = example([-2.5, -2, -1, 0, 0, 0])
    events = signal(frame, pair)
    inverse = events.copy().assign(event_id="2", pair_id="opposite", direction=-1)
    result = simulate(frame, pd.concat([events, inverse]), frame.index[0], frame.index[-1],
                      TradingRules(horizon=2), PortfolioRules())
    assert result["daily"].transaction_cost.iloc[1] == 0
    assert result["daily"].gross_exposure.iloc[1] == 0


def test_portfolio_prefix_invariance():
    frame, pair = example([-2.5, -2, -1.5, -1, -.5, 0, 0, 0])
    baseline = simulate(frame, signal(frame, pair), frame.index[0], frame.index[-1],
                        TradingRules(), PortfolioRules())
    changed = frame.copy()
    changed.iloc[5:, 0] *= 1.1
    future = simulate(changed, signal(frame, pair), frame.index[0], frame.index[-1],
                      TradingRules(), PortfolioRules())
    pd.testing.assert_frame_equal(baseline["daily"].iloc[:5], future["daily"].iloc[:5])


def test_unmarkable_position_fails():
    frame, pair = example([-2.5, -2, -1, 0, 0])
    frame.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="Unmarkable"):
        simulate(frame, signal(frame, pair), frame.index[0], frame.index[-1], TradingRules(), PortfolioRules())
