"""Prespecified exploratory robustness on saved final predictions and dates."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from adaptive_stat_arb.audit import sha256, write_json
from adaptive_stat_arb.backtest import PortfolioRules, simulate
from adaptive_stat_arb.data import load_market
from adaptive_stat_arb.evaluation import prediction_metrics, trading_metrics
from adaptive_stat_arb.experiments import load_config
from adaptive_stat_arb.labels import TradingRules
from adaptive_stat_arb.models import decisions


def main() -> None:
    config = load_config("configs/full_strategy_v3.yaml")
    run = Path("reports/runs/final_v3")
    prepared = Path("artifacts/prepared_v3")
    market = load_market(config["dataset"])
    predictions = pd.read_parquet(run / "predictions.parquet")
    p = predictions[(predictions.model == "logistic") & (predictions.seed == 17)
                    & (predictions.method == "exhaustive")].copy()
    if p.empty:
        raise ValueError("No final exhaustive predictions")
    start, end = pd.Timestamp(config["evaluation"]["final_start"]), pd.Timestamp(config["evaluation"]["final_end"])
    rules = TradingRules(**config["trading"])
    portfolio = PortfolioRules(**config["portfolio"])
    adv = market.raw_close * market.volume
    rows = []
    for scenario in config["cost_scenarios"]:
        cost = replace(rules, commission_bps=scenario["commission_bps"],
                       slippage_bps=scenario["slippage_bps"], borrow_rate=scenario["borrow_rate"])
        for policy in ["threshold", "probability", "risk", "combined"]:
            signals = decisions(p, policy, p.probability_cutoff.iloc[0], p.risk_cutoff.iloc[0])
            result = simulate(market.close, signals, start, end, cost, portfolio, adv, market.categories)
            rows.append({"cost_scenario": scenario["name"], "policy": policy,
                         "note": "Frozen base-cost model, counterfactual execution cost; no retraining",
                         **trading_metrics(result["daily"], result["trades"])})
    pd.DataFrame(rows).to_csv(run / "cost_sensitivity.csv", index=False)
    allocations = []
    for sizing in ["equal", "volatility"]:
        for policy in ["threshold", "combined", "probability_sizing"]:
            signals = decisions(p, policy, p.probability_cutoff.iloc[0], p.risk_cutoff.iloc[0])
            result = simulate(market.close, signals, start, end, rules,
                              replace(portfolio, sizing=sizing), adv, market.categories)
            allocations.append({"sizing": sizing, "policy": policy,
                                **trading_metrics(result["daily"], result["trades"])})
    pd.DataFrame(allocations).to_csv(run / "allocation_ablations.csv", index=False)
    # Regime thresholds come from the 2025 calibration period, never 2026 volatility.
    market_vol = market.close.SPY.pct_change(fill_method=None).rolling(20).std()
    calibration_vol = market_vol.loc["2025-01-01":"2025-12-31"].dropna()
    boundaries = np.quantile(calibration_vol, [.33, .67])
    regimes = []
    for policy in ["threshold", "probability", "risk", "combined"]:
        file = run / f"daily_final_exhaustive_logistic_17_{policy}.csv"
        daily = pd.read_csv(file, parse_dates=["date"]).set_index("date")
        state = pd.cut(market_vol.reindex(daily.index), [-np.inf, *boundaries, np.inf],
                       labels=["low", "middle", "high"])
        for regime in ["low", "middle", "high"]:
            subset = daily.loc[state == regime]
            regimes.append({"policy": policy, "regime": regime, "sessions": len(subset),
                            "sum_daily_return": subset.net_return.sum(),
                            "mean_daily_return": subset.net_return.mean(),
                            "note": "Conditional daily contributions; not a standalone regime strategy"})
    pd.DataFrame(regimes).to_csv(run / "regime_analysis.csv", index=False)
    groups = []
    for field in ["pair_seen_in_training", "category_a", "category_b"]:
        for value, subset in p[~p.censored].groupby(field, dropna=False):
            if len(subset) < 5:
                groups.append({"field": field, "group": str(value), "n": len(subset),
                               "status": "too_few_events"})
            else:
                groups.append({"field": field, "group": str(value), "n": len(subset),
                               "status": "scored", **prediction_metrics(subset.success, subset.probability)})
    pd.DataFrame(groups).to_csv(run / "generalization.csv", index=False)
    tests = pd.read_csv(prepared / "pair_tests.csv")
    fdr = []
    for (year, method), table in tests.groupby(["year", "method"]):
        for correction in ["nominal", "fdr_bh", "fdr_by"]:
            adjusted = (table.coint_p.to_numpy() if correction == "nominal" else
                        multipletests(table.coint_p, method=correction)[1])
            fdr.append({"year": year, "method": method, "correction": correction,
                        "hypotheses": len(table),
                        "all_filters_passed": int((table.selected & (adjusted <= config["discovery"]["coint_alpha"])).sum()),
                        "note": "Screen-count ablation only; no adjusted portfolio simulation"})
    pd.DataFrame(fdr).to_csv(run / "multiple_testing.csv", index=False)
    write_json(run / "robustness_manifest.json", {"source_run": str(run),
        "prediction_sha256": sha256(run / "predictions.parquet"),
        "config": config, "calibration_volatility_cutoffs": boundaries.tolist(),
        "status": "executed"})


if __name__ == "__main__":
    main()
