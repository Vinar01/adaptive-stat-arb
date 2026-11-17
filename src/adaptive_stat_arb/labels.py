"""Event labels, with next-session fills and explicit right censoring."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .discovery import Pair
from .features import FEATURES, causal_features


@dataclass(frozen=True)
class TradingRules:
    entry_z: float = 2.0
    exit_z: float = 0.0
    stop_z: float = 4.0
    horizon: int = 20
    commission_bps: float = 1.0
    slippage_bps: float = 4.0
    borrow_rate: float = .02
    financing_rate: float = .0

    @property
    def one_way_cost(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 10000


def exit_reason(z: float, direction: int, age: int, rules: TradingRules) -> str | None:
    # Adverse barrier is directional. A large favorable overshoot is a target, not a stop.
    if direction * z <= -rules.stop_z:
        return "stop"
    if direction * z >= -rules.exit_z:
        return "target"
    if age >= rules.horizon - 1:
        return "timeout"
    return None


def unit_shares(pair: Pair, direction: int, prices: np.ndarray) -> np.ndarray:
    """Shares per unit of entry gross capital; log beta is a dollar hedge ratio."""
    if pair.formulation == "log":
        return direction * np.array([1., -pair.beta]) / (1 + abs(pair.beta)) / prices
    units = direction * np.array([1., -pair.beta])
    return units / np.sum(abs(units) * prices)


def label_event(prices: pd.DataFrame, pair: Pair, signal_index: int,
                rules: TradingRules) -> dict:
    e = signal_index + 1
    z = (pair.spread(prices).to_numpy() - pair.mean) / pair.std
    direction = -1 if z[signal_index] > 0 else 1
    base = {"signal_time": prices.index[signal_index], "entry_time": pd.NaT,
            "exit_time": pd.NaT, "label_end": prices.index[-1], "outcome": "censored",
            "success": np.nan, "risk": np.nan, "net_payoff": np.nan, "gross_payoff": np.nan,
            "direction": direction, "entry_z": float(z[signal_index]), "censored": True}
    if e >= len(prices):
        return base
    path = prices[[pair.a, pair.b]].to_numpy()
    if not np.isfinite(path[e]).all():
        base["outcome"] = "unavailable_entry"
        return base
    base["entry_time"] = prices.index[e]
    q = unit_shares(pair, direction, path[e])
    carry = 0.0
    for t in range(e, min(e + rules.horizon, len(prices) - 1)):
        if not np.isfinite(path[t:t + 2]).all():
            base["outcome"] = "unavailable_path"
            base["label_end"] = prices.index[t + 1]
            return base
        reason = exit_reason(float(z[t]), direction, t - e, rules)
        # Financing convention: ACT/365 on previous close marked long/short gross.
        days = (prices.index[t + 1] - prices.index[t]).total_seconds() / 86400
        exposure = q * path[t]
        carry += (rules.borrow_rate * -np.minimum(exposure, 0).sum()
                  + rules.financing_rate * np.maximum(exposure, 0).sum()) * days / 365
        if reason:
            x = t + 1
            gross = float(q @ (path[x] - path[e]))
            cost = rules.one_way_cost * (1 + float(abs(q) @ path[x])) + carry
            net = gross - cost
            return {**base, "exit_time": prices.index[x], "label_end": prices.index[x],
                    "outcome": reason, "success": int(reason == "target" and net > 0),
                    "risk": int(reason in {"stop", "timeout"}), "censored": False,
                    "gross_payoff": gross, "net_payoff": net, "cost": cost,
                    "holding_bars": x - e, "entry_a": path[e, 0], "entry_b": path[e, 1]}
    return base


def make_events(prices: pd.DataFrame, pairs: list[Pair], start: pd.Timestamp,
                end: pd.Timestamp, rules: TradingRules, fold: str) -> pd.DataFrame:
    rows = []
    for pair in pairs:
        features = causal_features(prices, pair, start)
        z = features.z
        crossing = (z.abs() >= rules.entry_z) & (z.abs() < rules.stop_z) & (
            (z.shift().abs() < rules.entry_z) | (np.sign(z) != np.sign(z.shift())))
        for stamp in prices.index[crossing & (prices.index >= start) & (prices.index <= end)]:
            f = features.loc[stamp]
            if not np.isfinite(f[FEATURES].astype(float)).all():
                raise ValueError(f"Unavailable causal features for {pair.pair_id} at {stamp}")
            label = label_event(prices, pair, prices.index.get_loc(stamp), rules)
            rows.append({**asdict(pair), **f[FEATURES].to_dict(), **label,
                         "formation_half_life": pair.half_life,
                         "break_alert": bool(f.break_alert), "pair_id": pair.pair_id,
                         "event_id": f"{fold}:{pair.pair_id}:{stamp.date()}", "fold": fold,
                         "feature_time": stamp, "prediction_time": stamp,
                         "order_time": stamp})
    return pd.DataFrame(rows)


def pair_from_event(event: dict) -> Pair:
    values = {key: event[key] for key in Pair.__dataclass_fields__}
    values["half_life"] = event.get("formation_half_life", event["half_life"])
    return Pair(**values)
