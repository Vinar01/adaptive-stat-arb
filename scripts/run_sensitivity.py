"""Development-only formation and holding-window sensitivity, no final-period tuning."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from adaptive_stat_arb.audit import write_json
from adaptive_stat_arb.backtest import PortfolioRules, simulate
from adaptive_stat_arb.data import load_market
from adaptive_stat_arb.discovery import discover
from adaptive_stat_arb.evaluation import trading_metrics
from adaptive_stat_arb.experiments import load_config
from adaptive_stat_arb.labels import TradingRules, make_events

cfg = load_config("configs/full_strategy_v3.yaml")
data = load_market("data/processed/yahoo_20261118.parquet")
out = Path("reports/development_sensitivity")
out.mkdir(parents=True, exist_ok=True)
rows = []
for year in (2020, 2021, 2022):
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
    asof = data.close.index[data.close.index < start][-1]
    for formation in (252, 504, 756):
        discovered = {**cfg["discovery"], "formation_bars": formation}
        eligible = [s for s in data.eligible(asof, formation, cfg["min_dollar_volume"])
                    if s not in cfg["exclude_assets"]]
        for method in ("exhaustive", "optics"):
            pairs, _, diagnostics = discover(data.close, asof, method, data.categories, discovered, eligible)
            for horizon in (10, 20, 40):
                rules = replace(TradingRules(**cfg["trading"]), horizon=horizon)
                row = {"year": year, "formation_bars": formation, "method": method,
                       "holding_horizon": horizon, "candidate_pairs": diagnostics["candidate_pairs"],
                       "eligible_pairs": len(pairs), "status": "not_executed"}
                try:
                    events = make_events(data.close.loc[:end + pd.Timedelta(days=horizon * 2 + 5)],
                                         pairs[:cfg["max_selected_pairs"]], start, end, rules, method)
                    if not len(events):
                        row["status"] = "no_events"
                    else:
                        events["accept"] = True
                        result = simulate(data.close, events, start, end, rules,
                                          PortfolioRules(**cfg["portfolio"]),
                                          data.raw_close * data.volume, data.categories)
                        row.update(trading_metrics(result["daily"], result["trades"]))
                        row["status"] = "executed"
                except ValueError as error:
                    row["status"] = f"failed: {error}"
                rows.append(row)
                print(year, formation, method, horizon, row["status"], flush=True)
pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
write_json(out / "manifest.json", {"period": "2020-2022 development only",
           "dataset": "data/processed/yahoo_20261118.parquet",
           "all_configurations": rows, "purpose": "sensitivity, not final model selection"})
