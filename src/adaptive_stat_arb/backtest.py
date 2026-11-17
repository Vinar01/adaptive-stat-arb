"""Daily multi-pair accounting with delayed fills and netted asset-level costs.

Signals, fills and marks use total-return units. This is an adjusted-price research
proxy, not an exchange-level execution simulator. Exit decisions are recomputed
sequentially; future event labels are never consulted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .labels import TradingRules, exit_reason, pair_from_event, unit_shares


@dataclass(frozen=True)
class PortfolioRules:
    initial_capital: float = 1_000_000.0
    pair_fraction: float = .10
    max_gross: float = 1.0
    max_asset: float = .25
    max_net: float = .30
    max_pairs: int = 10
    max_adv_fraction: float = .01
    sizing: str = "equal"


def simulate(prices: pd.DataFrame, signals: pd.DataFrame, start: pd.Timestamp,
             end: pd.Timestamp, trading: TradingRules, portfolio: PortfolioRules,
             dollar_volume: pd.DataFrame | None = None,
             categories: dict[str, str] | None = None) -> dict[str, pd.DataFrame]:
    dates = prices.loc[start:end].index
    if len(dates) < 2:
        raise ValueError("Need at least two sessions")
    if signals.event_id.duplicated().any():
        raise ValueError("Duplicate events")
    asset_index = {asset: i for i, asset in enumerate(prices.columns)}
    prices_array = prices.to_numpy(float)
    signals_by_day = {t: x.to_dict("records") for t, x in signals.groupby("signal_time")}
    active: dict[str, dict] = {}
    pending_entries: list[dict] = []
    pending_exits: dict[str, str] = {}
    ledger, records, position_rows, decisions = [], [], [], []
    equity = portfolio.initial_capital
    cumulative_gross = cumulative_cost = 0.0
    last_values = None
    previous_date = None
    for stamp in dates:
        global_i = prices.index.get_loc(stamp)
        values = prices_array[global_i]
        before = np.zeros(len(values))
        gross_pnl = 0.0
        raw_carry = {}
        for key, position in active.items():
            q = position["q"]
            used = q != 0
            if not np.isfinite(values[used]).all():
                raise ValueError(f"Unmarkable open position at {stamp}: {key}; no fabricated fill")
            before += q
            pnl = float(q[used] @ (values[used] - last_values[used]))
            position["gross_pnl"] += pnl
            gross_pnl += pnl
            prior_exposure = q[used] * last_values[used]
            raw_carry[key] = (trading.borrow_rate * -np.minimum(prior_exposure, 0).sum()
                              + trading.financing_rate * np.maximum(prior_exposure, 0).sum())
        days = (stamp - previous_date).total_seconds() / 86400 if previous_date is not None else 0
        if last_values is not None:
            prior = np.where(before != 0, before * last_values, 0)
            carry = float((trading.borrow_rate * -np.minimum(prior, 0).sum()
                           + trading.financing_rate * np.maximum(prior, 0).sum()) * days / 365)
        else:
            carry = 0.0
        denominator = sum(raw_carry.values())
        for key, amount in raw_carry.items():
            active[key]["carry_cost"] += carry * amount / denominator if denominator > 0 else 0
        equity_before_orders = equity + gross_pnl - carry
        if equity_before_orders <= 0:
            raise ValueError("Portfolio insolvency")
        changed: list[tuple[dict, np.ndarray, str]] = []
        closing = []
        if stamp == dates[-1]:
            pending_exits.update({key: "terminal_liquidation" for key in active})
        for key, reason in pending_exits.items():
            if key not in active:
                continue
            position = active.pop(key)
            position["exit_time"] = stamp
            position["exit_reason"] = reason
            position["exit_a"] = values[asset_index[position["a"]]]
            position["exit_b"] = values[asset_index[position["b"]]]
            changed.append((position, -position["q"], "exit"))
            closing.append(position)
        pending_exits = {}
        current_q = sum((p["q"] for p in active.values()), start=np.zeros(len(values)))
        # Deterministic tie-breaking uses signal-time p-value, never realized label/P&L.
        for event in sorted(pending_entries, key=lambda e: (e["coint_p"], e["event_id"])):
            key = event["pair_id"]
            reason = None
            if stamp == dates[-1]:
                reason = "terminal_session"
            elif key in active:
                reason = "pair_already_open"
            elif len(active) >= portfolio.max_pairs:
                reason = "max_pairs"
            pair = pair_from_event(event)
            indices = [asset_index[pair.a], asset_index[pair.b]]
            fills = values[indices]
            if not np.isfinite(fills).all() or (fills <= 0).any():
                reason = "unavailable_execution_price"
            scale = float(event.get("size_multiplier", 1.0))
            if portfolio.sizing == "volatility":
                # Innovation volatility per unit of gross, formation-only; capped risk budget.
                vol = pair.innovation_std / (1 + abs(pair.beta))
                scale *= min(1., .005 / max(vol, 1e-8))
            gross = equity_before_orders * portfolio.pair_fraction * scale
            q = np.zeros(len(values))
            if reason is None:
                q[indices] = unit_shares(pair, int(event["direction"]), fills) * gross
                if dollar_volume is not None:
                    # Only prior sessions' volume informs capacity.
                    adv = dollar_volume.iloc[:global_i].tail(60).mean().reindex(prices.columns).to_numpy()
                    if (abs(q[indices]) * fills > portfolio.max_adv_fraction * adv[indices]).any() \
                            or not np.isfinite(adv[indices]).all():
                        reason = "liquidity_cap"
                projected = np.where(current_q + q != 0, (current_q + q) * values, 0)
                if abs(projected).sum() > portfolio.max_gross * equity_before_orders:
                    reason = "gross_cap"
                elif max(abs(projected)) > portfolio.max_asset * equity_before_orders:
                    reason = "asset_cap"
                elif abs(projected.sum()) > portfolio.max_net * equity_before_orders:
                    reason = "net_cap"
            decisions.append({"event_id": event["event_id"], "signal_time": event["signal_time"],
                              "execution_time": stamp, "filled": reason is None,
                              "reason": reason or "filled"})
            if reason is not None:
                continue
            position = {**event, "q": q, "pair": pair, "entry_time": stamp,
                        "entry_index": global_i, "entry_a": fills[0], "entry_b": fills[1],
                        "gross_notional": gross, "gross_pnl": 0.0,
                        "transaction_cost": 0.0, "carry_cost": 0.0}
            active[key] = position
            current_q += q
            changed.append((position, q, "entry"))
        pending_entries = []
        delta = sum((x[1] for x in changed), start=np.zeros(len(values)))
        turnover_dollars = float(np.where(delta != 0, abs(delta) * values, 0).sum())
        transaction_cost = trading.one_way_cost * turnover_dollars
        # Attribute netted costs by each order's absolute asset notional, asset by asset.
        for j in np.flatnonzero(delta):
            total = sum(abs(change[j]) for _, change, _ in changed)
            asset_cost = abs(delta[j]) * values[j] * trading.one_way_cost
            for position, change, _ in changed:
                position["transaction_cost"] += asset_cost * abs(change[j]) / total
        for position in closing:
            entry = {key: value for key, value in position.items() if key not in {"q", "pair"}}
            entry["net_pnl"] = position["gross_pnl"] - position["transaction_cost"] - position["carry_cost"]
            entry["holding_bars"] = global_i - position["entry_index"]
            ledger.append(entry)
        total_cost = transaction_cost + carry
        new_equity = equity + gross_pnl - total_cost
        exposure = np.where(current_q != 0, current_q * values, 0)
        cumulative_gross += gross_pnl
        cumulative_cost += total_cost
        records.append({"date": stamp, "equity": new_equity, "net_return": new_equity / equity - 1,
                        "gross_return": gross_pnl / equity, "gross_pnl": gross_pnl,
                        "transaction_cost": transaction_cost, "carry_cost": carry,
                        "turnover": turnover_dollars / equity,
                        "gross_exposure": float(abs(exposure).sum() / new_equity),
                        "net_exposure": float(exposure.sum() / new_equity),
                        "max_asset_exposure": float(max(abs(exposure)) / new_equity),
                        "cash": float(new_equity - exposure.sum()), "open_pairs": len(active),
                        "gross_equity": portfolio.initial_capital + cumulative_gross})
        for asset, j in asset_index.items():
            if current_q[j] != 0:
                position_rows.append({"date": stamp, "asset": asset, "units": current_q[j],
                                      "notional": exposure[j], "equity_weight": exposure[j] / new_equity,
                                      "category": (categories or {}).get(asset, "unknown")})
        # Close-only information becomes next-session orders. No look at event labels.
        for key, position in active.items():
            pair = position["pair"]
            pa, pb = values[[asset_index[pair.a], asset_index[pair.b]]]
            spread = np.log(pa) - pair.beta * np.log(pb) if pair.formulation == "log" else pa - pair.beta * pb
            reason = exit_reason((spread - pair.mean) / pair.std, int(position["direction"]),
                                 global_i - position["entry_index"], trading)
            if reason:
                pending_exits[key] = reason
        # Mark-to-market drift can breach caps; schedule conservative full liquidation next close.
        if (abs(exposure).sum() > portfolio.max_gross * new_equity * 1.05
                or max(abs(exposure)) > portfolio.max_asset * new_equity * 1.05):
            pending_exits.update({key: "risk_reduction" for key in active})
        for event in signals_by_day.get(stamp, []):
            if stamp == dates[-1]:
                decisions.append({"event_id": event["event_id"], "signal_time": stamp,
                                  "execution_time": pd.NaT, "filled": False,
                                  "reason": "no_future_execution_session"})
            elif event.get("accept", True):
                pending_entries.append(event)
            else:
                decisions.append({"event_id": event["event_id"], "signal_time": stamp,
                                  "execution_time": pd.NaT, "filled": False, "reason": "model_veto"})
        equity = new_equity
        last_values = values
        previous_date = stamp
    daily = pd.DataFrame(records).set_index("date")
    if not np.isclose(equity, portfolio.initial_capital + cumulative_gross - cumulative_cost):
        raise AssertionError("Capital accounting does not reconcile")
    trades = pd.DataFrame(ledger)
    if len(trades) and not np.isclose(trades.net_pnl.sum(), equity - portfolio.initial_capital):
        raise AssertionError("Trade-level and portfolio P&L do not reconcile")
    return {"daily": daily, "trades": trades, "asset_positions": pd.DataFrame(position_rows),
            "decisions": pd.DataFrame(decisions)}
