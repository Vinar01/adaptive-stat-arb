"""Attempt a causal daily methodology reproduction using the actual author archive."""
import json
from pathlib import Path

import pandas as pd

from adaptive_stat_arb.audit import manifest, write_json
from adaptive_stat_arb.backtest import PortfolioRules, simulate
from adaptive_stat_arb.discovery import discover
from adaptive_stat_arb.evaluation import trading_metrics
from adaptive_stat_arb.experiments import load_config
from adaptive_stat_arb.labels import TradingRules, make_events

cfg = load_config("configs/reproduction.yaml")
out = Path("reports/reproduction")
out.mkdir(parents=True, exist_ok=True)
prices = pd.read_parquet(cfg["dataset"]).loc[cfg["formation_start"]:cfg["test_end"]]
categories = json.loads(Path("data/metadata/author_categories.json").read_text())["categories"]
rules = TradingRules(**cfg["trading"])
rows, diagnostics, failures = [], [], []
for method in cfg["methods"]:
    pairs, tests, diagnostic = discover(prices, pd.Timestamp(cfg["formation_end"]), method,
                                       categories, cfg["discovery"])
    tests.to_csv(out / f"pair_tests_{method}.csv", index=False)
    diagnostics.append(diagnostic)
    try:
        events = make_events(prices, pairs[:20], pd.Timestamp(cfg["test_start"]),
                             pd.Timestamp(cfg["test_end"]), rules, method)
        if not len(events):
            rows.append({"method": method, "status": "no_entry_events", "selected_pairs": len(pairs)})
            continue
        events["accept"] = True
        events.to_parquet(out / f"events_{method}.parquet", index=False)
        result = simulate(prices, events, pd.Timestamp(cfg["test_start"]), pd.Timestamp(cfg["test_end"]),
                          rules, PortfolioRules())
        for kind in ["daily", "trades", "decisions"]:
            result[kind].to_csv(out / f"{kind}_{method}.csv", index=(kind == "daily"))
        rows.append({"method": method, "status": "executed", "selected_pairs": len(pairs),
                     **trading_metrics(result["daily"], result["trades"])})
    except ValueError as error:
        failures.append({"method": method, "error": str(error)})
        rows.append({"method": method, "status": "blocked_missing_data", "selected_pairs": len(pairs)})
pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
write_json(out / "discovery.json", diagnostics)
write_json(out / "failures.json", failures)
write_json(out / "manifest.json", {**manifest(cfg, Path(cfg["dataset"])),
           "classification": "Daily methodological reproduction on original-author price data; not numerical replication",
           "limitations": ["Vendor adjustment status unverified", "No raw execution quotes or verified volume",
                           "Survivor-selected universe", "Causal implementation differs from author code"]})
print(pd.DataFrame(rows).to_string(index=False))
