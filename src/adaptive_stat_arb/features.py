"""Decision-time features and sequential shift warnings; no labels enter this module."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .discovery import Pair, ou_diagnostics

FEATURES = ["abs_z", "signed_trend", "variance_ratio", "half_life", "half_life_change",
            "beta_instability", "correlation", "correlation_change", "spread_autocorr",
            "market_volatility", "mean_shift", "cusum", "pair_age"]


@dataclass
class CUSUM:
    allowance: float = .5
    threshold: float = 8.0
    positive: float = 0.0
    negative: float = 0.0

    def update(self, standardized_error: float) -> tuple[float, bool]:
        if not np.isfinite(standardized_error):
            raise ValueError("CUSUM cannot silently ignore missing errors")
        self.positive = max(0.0, self.positive + standardized_error - self.allowance)
        self.negative = max(0.0, self.negative - standardized_error - self.allowance)
        score = max(self.positive, self.negative)
        alert = score >= self.threshold
        if alert:
            self.positive = self.negative = 0.0
        return score, alert


def causal_features(prices: pd.DataFrame, pair: Pair, start: pd.Timestamp,
                    window: int = 60, threshold: float = 8.0) -> pd.DataFrame:
    """Each row uses observations at or before that close. CUSUM begins after formation."""
    s = pair.spread(prices)
    z = (s - pair.mean) / pair.std
    frame = pd.DataFrame(index=prices.index)
    frame["z"] = z
    frame["abs_z"] = abs(z)
    frame["signed_trend"] = z.diff(5) * np.sign(z)
    frame["variance_ratio"] = s.rolling(20).std() / pair.std
    r = prices[[pair.a, pair.b]].pct_change(fill_method=None)
    frame["correlation"] = r[pair.a].rolling(window).corr(r[pair.b])
    frame["correlation_change"] = frame.correlation - frame.correlation.shift(20)
    frame["spread_autocorr"] = s.rolling(window).corr(s.shift(1))
    frame["market_volatility"] = r.mean(axis=1).rolling(20).std()
    frame["mean_shift"] = (s.rolling(20).mean() - pair.mean) / pair.std
    value = np.log(prices[[pair.a, pair.b]]) if pair.formulation == "log" else prices[[pair.a, pair.b]]
    rolling_beta = value[pair.a].rolling(window).cov(value[pair.b]) / value[pair.b].rolling(window).var()
    frame["beta_instability"] = abs(rolling_beta - pair.beta) / max(abs(pair.beta), 1e-8)
    # Regression AR slope from historical windows; exact OU mapping and finite cap for ML.
    rho = s.rolling(window).cov(s.shift(1)) / s.shift(1).rolling(window).var()
    safe = rho.where((rho > 0) & (rho < 1))
    frame["half_life"] = (-np.log(2) / np.log(safe)).fillna(2520).clip(upper=2520)
    frame["half_life_change"] = (frame.half_life / pair.half_life).clip(upper=100)
    frame["cusum"] = 0.0
    frame["break_alert"] = False
    frame["pair_age"] = 0
    detector = CUSUM(threshold=threshold)
    last_alert = -100000
    first = int(prices.index.searchsorted(start))
    for i in range(first, len(prices)):
        if i == 0 or not np.isfinite(s.iloc[i - 1:i + 1]).all():
            frame.loc[prices.index[i], "cusum"] = np.nan
            continue
        error = (s.iloc[i] - pair.mean - pair.rho * (s.iloc[i - 1] - pair.mean)) / max(pair.innovation_std, 1e-8)
        score, alert = detector.update(float(error))
        if alert:
            last_alert = i
        frame.loc[prices.index[i], ["cusum", "break_alert", "pair_age"]] = [score, i - last_alert < 20, i - first]
    return frame
