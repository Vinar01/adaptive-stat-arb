from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from adaptive_stat_arb.data import MarketData, validate_panel
from adaptive_stat_arb.discovery import candidate_pairs, cluster_assets, discover, fit_pair, ou_diagnostics
from adaptive_stat_arb.features import CUSUM, causal_features


def test_ols_known_hedge(prices, pair):
    assert abs(pair.beta - 1) < .1
    assert pair.coint_p < .05
    assert 1 < pair.half_life < 30
    np.testing.assert_allclose(pair.spread(prices), np.log(prices.A) - pair.beta * np.log(prices.B))


def test_candidate_generation(prices):
    assert len(candidate_pairs(prices, "exhaustive", {}, {})[0]) == 6
    assert candidate_pairs(prices, "sector", {"A": "x", "B": "x"}, {})[0] == [("A", "B")]
    for method in ["distance", "correlation"]:
        assert len(candidate_pairs(prices, method, {}, {"preselect_pairs": 2})[0]) == 2


@pytest.mark.parametrize("mode", ["author_code", "standardized_returns"])
def test_clustering_reproducible(prices, mode):
    cfg = {"n_components": 2, "min_samples": 2, "max_eps": 10., "pca_representation": mode}
    a, diag = cluster_assets(prices.iloc[:504], cfg)
    b, _ = cluster_assets(prices.iloc[:504], cfg)
    pd.testing.assert_series_equal(a, b)
    pairs, _ = candidate_pairs(prices.iloc[:504], "optics", {}, cfg)
    assert all(a[x] == a[y] and a[x] >= 0 for x, y in pairs)
    assert np.shape(diag["embedding"]) == (4, 2)


@pytest.mark.parametrize("method", ["exhaustive", "sector", "optics", "distance", "correlation"])
def test_future_cannot_change_formation(prices, method):
    stamp = prices.index[503]
    future = prices.copy()
    future.iloc[504:, :] *= np.arange(346)[:, None] + 2
    cfg = {"formation_bars": 504, "n_components": 2, "min_samples": 2}
    a, at, _ = discover(prices, stamp, method, {}, cfg)
    b, bt, _ = discover(future, stamp, method, {}, cfg)
    assert a == b
    pd.testing.assert_frame_equal(at, bt)


def test_future_cannot_change_features(prices, pair):
    start = prices.index[504]
    a = causal_features(prices, pair, start)
    changed = prices.copy()
    changed.iloc[700:, :] *= 100
    b = causal_features(changed, pair, start)
    pd.testing.assert_frame_equal(a.iloc[:700], b.iloc[:700])


def test_cusum_shift_and_no_false_alarm_on_zero():
    detector = CUSUM()
    assert all(not detector.update(0)[1] for _ in range(100))
    alerts = [detector.update(3)[1] for _ in range(8)]
    assert any(alerts[:4])
    assert detector.positive == 0  # second reset after eight shifted observations


@pytest.mark.parametrize("problem", ["unsorted", "duplicates", "zero", "infinite"])
def test_price_validation(prices, problem):
    bad = prices.copy()
    if problem == "unsorted":
        bad = bad.iloc[::-1]
    elif problem == "duplicates":
        bad.index = pd.DatetimeIndex([bad.index[0]] * len(bad))
    else:
        bad.iloc[5, 0] = 0 if problem == "zero" else np.inf
    with pytest.raises(ValueError):
        validate_panel(bad)


def test_missing_prices_are_not_filled(prices):
    prices.iloc[400, 0] = np.nan
    _, table, diag = discover(prices, prices.index[503], "exhaustive", {}, {})
    assert "A" not in diag["assets"]
    with pytest.raises(ValueError):
        fit_pair(prices.iloc[:504], "A", "B")


def test_point_in_time_universe(prices):
    vol = prices * 0 + 100000
    market = MarketData(prices, vol, prices, {}, {})
    before = market.eligible(prices.index[503], 504, 1e6)
    prices.iloc[600:, 0] = np.nan
    assert market.eligible(prices.index[503], 504, 1e6) == before
    assert "A" not in market.eligible(prices.index[700], 504, 1e6)


def test_ou_exact_mapping():
    x = .9 ** np.arange(100) + 1
    stats = ou_diagnostics(x)
    assert stats["half_life"] == pytest.approx(np.log(2) / -np.log(.9))
