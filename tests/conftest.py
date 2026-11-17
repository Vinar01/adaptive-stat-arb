import numpy as np
import pandas as pd
import pytest

from adaptive_stat_arb.discovery import fit_pair


@pytest.fixture
def prices():
    rng = np.random.default_rng(7)
    n = 850
    common = np.cumsum(rng.normal(0, .012, n)) + 4
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = .85 * spread[i - 1] + rng.normal(0, .008)
    return pd.DataFrame({"A": np.exp(common + spread), "B": np.exp(common),
                         "C": np.exp(common * .8 + rng.normal(0, .015, n)),
                         "D": np.exp(4 + np.cumsum(rng.normal(0, .02, n)))},
                        index=pd.bdate_range("2019-01-01", periods=n))


@pytest.fixture
def pair(prices):
    return fit_pair(prices.iloc[:504], "A", "B")
