"""Experiment orchestration. Every stage produces explicit, inspectable artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml

from .audit import manifest, sha256, write_json
from .backtest import PortfolioRules, simulate
from .data import load_market
from .discovery import discover, fit_pair
from .evaluation import (
    calibration_buckets,
    paired_block_bootstrap,
    prediction_metrics,
    trading_metrics,
)
from .features import FEATURES
from .labels import TradingRules, make_events
from .models import classifier, decisions, historical_split, payoff_model


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def prepare(config: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    market = load_market(config["dataset"])
    rules = TradingRules(**config["trading"])
    events, diagnostics, test_rows, stability = [], [], [], []
    start_time = perf_counter()
    for year in range(config["formation_start_year"], config["formation_end_year"] + 1):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
        asof = market.close.index[market.close.index < start][-1]
        eligible = [x for x in market.eligible(asof, config["discovery"]["formation_bars"],
                                               config["min_dollar_volume"])
                    if x not in config.get("exclude_assets", [])]
        history = market.close.loc[:end + pd.Timedelta(days=rules.horizon * 2 + 5)]
        for method in config["methods"]:
            selected, table, diag = discover(market.close, asof, method, market.categories,
                                             config["discovery"], eligible)
            selected = selected[:config["max_selected_pairs"]]
            diag.update({"year": year, "traded_pair_universe": len(selected)})
            diagnostics.append(diag)
            if len(table):
                table["year"], table["method"] = year, method
                test_rows.append(table)
            sample = make_events(history, selected, start, end, rules, f"{method}:{year}")
            if len(sample):
                sample["method"] = method
                sample["category_a"] = sample.a.map(market.categories)
                sample["category_b"] = sample.b.map(market.categories)
                events.append(sample)
            # Ex post diagnostic ONLY. Not used in selection, features, labels or decisions.
            for pair in selected:
                future = market.close.loc[start:end, [pair.a, pair.b]]
                try:
                    later = fit_pair(future, pair.a, pair.b, pair.formulation)
                    stability.append({"year": year, "method": method, "pair_id": pair.pair_id,
                                      "formation_half_life": pair.half_life,
                                      "future_half_life": later.half_life,
                                      "future_coint_p": later.coint_p})
                except ValueError as error:
                    stability.append({"year": year, "method": method, "pair_id": pair.pair_id,
                                      "diagnostic_error": str(error)})
        print(f"Formation {year}: {len(eligible)} eligible assets; events accumulated {sum(len(x) for x in events)}", flush=True)
    if not events:
        raise ValueError("No entry events under prespecified rules")
    event_frame = pd.concat(events, ignore_index=True).sort_values(["signal_time", "event_id"])
    event_frame.to_parquet(output / "events.parquet", index=False)
    pd.concat(test_rows, ignore_index=True).to_csv(output / "pair_tests.csv", index=False)
    pd.DataFrame(stability).to_csv(output / "pair_stability.csv", index=False)
    write_json(output / "discovery.json", diagnostics)
    write_json(output / "manifest.json", {**manifest(config, Path(config["dataset"])),
               "phase": "prepare", "events": len(event_frame), "runtime_seconds": perf_counter() - start_time,
               "censored": int(event_frame.censored.sum()),
               "event_sha256": sha256(output / "events.parquet")})


def train_predict(pool: pd.DataFrame, target: pd.DataFrame, split: dict, config: dict,
                  output: Path, model_name: str, seed: int) -> tuple[pd.DataFrame, dict]:
    train, calibration = historical_split(pool, *(pd.Timestamp(split[k]) for k in
        ["train_end", "calibration_start", "calibration_end", "test_start"]), config["embargo_days"])
    model = classifier(train, calibration, model_name, seed=seed)
    risk = classifier(train, calibration, "logistic", target="risk", seed=seed)
    reg = payoff_model(train, seed)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"convergence": model, "risk": risk, "payoff": reg}, output / f"{model_name}_{seed}.joblib")
    pred = target.copy()
    pred["probability"] = model.predict(target)
    pred["risk_probability"] = risk.predict(target)
    if config.get("decision_calibration", {}).get("method") == "historical_quantile":
        q = config["decision_calibration"]
        probability_cutoff = float(np.quantile(model.predict(calibration), q["probability_quantile"]))
        risk_cutoff = float(np.quantile(risk.predict(calibration), q["risk_quantile"]))
    else:
        probability_cutoff, risk_cutoff = config["p_min"], config["risk_max"]
    pred["probability_cutoff"] = probability_cutoff
    pred["risk_cutoff"] = risk_cutoff
    pred["payoff_prediction"] = reg.predict(target[FEATURES])
    success_mean = train.loc[train.success == 1, "net_payoff"].mean()
    failure_mean = train.loc[train.success == 0, "net_payoff"].mean()
    pred["expected_net"] = pred.probability * success_mean + (1 - pred.probability) * failure_mean
    # Costs already included in conditional means. Never subtract again here.
    audit = {"train_n": len(train), "calibration_n": len(calibration),
             "train_label_end_max": str(train.label_end.max()),
             "calibration_label_end_max": str(calibration.label_end.max()),
             "test_start": split["test_start"], "success_net_mean": success_mean,
             "failure_net_mean": failure_mean, "train_pairs": train.pair_id.nunique(),
             "model": model_name, "seed": seed}
    audit.update({"probability_cutoff": probability_cutoff, "risk_cutoff": risk_cutoff})
    pred["pair_seen_in_training"] = pred.pair_id.isin(set(train.pair_id))
    return pred, audit


def evaluate(config: dict, prepared: Path, output: Path, phase: str) -> None:
    if output.exists():
        raise FileExistsError(f"Use a new run ID; refusing to overwrite {output}")
    output.mkdir(parents=True)
    market = load_market(config["dataset"])
    events = pd.read_parquet(prepared / "events.parquet")
    prepare_manifest = json.loads((prepared / "manifest.json").read_text())
    if prepare_manifest["dataset_sha256"] != sha256(config["dataset"]):
        raise ValueError("Prepared events refer to another dataset")
    if prepare_manifest["config"] != config:
        raise ValueError("Prepared event configuration differs; prepare a new event pool")
    pool = events[events.method == "exhaustive"]
    rules = TradingRules(**config["trading"])
    portfolio = PortfolioRules(**config["portfolio"])
    market_returns = market.close.SPY.pct_change(fill_method=None)
    dollar_volume = market.raw_close * market.volume
    write_json(output / "manifest.json", {**manifest(config, Path(config["dataset"])), "phase": phase,
                "preregistration_sha256": sha256(config.get("preregistration", "docs/experiment_preregistration.md")),
                "prepared_event_sha256": sha256(prepared / "events.parquet"), "status": "running"})
    if phase == "development":
        splits = [{"label": str(year), "train_end": f"{year-1}-01-01",
                   "calibration_start": f"{year-1}-01-01", "calibration_end": f"{year}-01-01",
                   "test_start": f"{year}-01-01", "test_end": f"{year}-12-31"}
                  for year in config["evaluation"]["development_years"]]
    else:
        ev = config["evaluation"]
        splits = [{"label": "final", "train_end": ev["train_end"],
                   "calibration_start": ev["calibration_start"], "calibration_end": ev["calibration_end"],
                   "test_start": ev["final_start"], "test_end": ev["final_end"]}]
    metrics, pred_metrics, rejects, audits, predictions, uncertainty, failures = [], [], [], [], [], [], []
    for split in splits:
        start, end = pd.Timestamp(split["test_start"]), pd.Timestamp(split["test_end"])
        target = events[(events.signal_time >= start) & (events.signal_time <= end)].copy()
        # Outcomes after the evaluation endpoint are censored for reporting, not for decision-making.
        target.loc[target.label_end > end, ["success", "risk", "net_payoff", "gross_payoff"]] = np.nan
        target.loc[target.label_end > end, "censored"] = True
        for model_name in config["models"]:
            seeds = config["seeds"] if phase == "final" and model_name == "xgboost" else [config["seed"]]
            for seed in seeds:
                pred, audit = train_predict(pool, target, split, config,
                                            output / "models" / split["label"], model_name, seed)
                audit["split"] = split["label"]
                audits.append(audit)
                pred["model"], pred["seed"], pred["evaluation_split"] = model_name, seed, split["label"]
                predictions.append(pred)
                for method in config["methods"]:
                    subset = pred[pred.method == method].copy()
                    if not len(subset):
                        failures.append({"split": split["label"], "method": method, "model": model_name,
                                         "status": "no_entry_events"})
                        continue
                    mature = subset.loc[~subset.censored]
                    for outcome, prob in [("success", "probability"), ("risk", "risk_probability")]:
                        if len(mature):
                            pred_metrics.append({"split": split["label"], "method": method,
                                "model": model_name, "seed": seed, "target": outcome,
                                **prediction_metrics(mature[outcome], mature[prob])})
                    prefix = f"{split['label']}_{method}_{model_name}_{seed}"
                    calibration_buckets(subset).to_csv(output / f"buckets_{prefix}.csv", index=False)
                    # Avoid duplicating model-independent baseline simulations.
                    policies = config["policies"] if model_name == "logistic" else ["combined", "probability"]
                    if seed != config["seed"]:
                        policies = ["combined"]
                    reference = None
                    reference_path = output / f"daily_{split['label']}_{method}_logistic_{config['seed']}_threshold.csv"
                    for policy in policies:
                        signals = decisions(subset, policy,
                            float(subset.probability_cutoff.iloc[0]), float(subset.risk_cutoff.iloc[0]))
                        try:
                            result = simulate(market.close, signals, start, end, rules, portfolio,
                                              dollar_volume, market.categories)
                        except ValueError as error:
                            failures.append({"split": split["label"], "method": method,
                                             "model": model_name, "policy": policy, "error": str(error)})
                            continue
                        name = f"{prefix}_{policy}"
                        for kind, frame in result.items():
                            if kind == "asset_positions":
                                frame.to_parquet(output / f"positions_{name}.parquet", index=False)
                            else:
                                frame.to_csv(output / f"{kind}_{name}.csv", index=(kind == "daily"))
                        metric = {"split": split["label"], "method": method, "model": model_name,
                                  "seed": seed, "policy": policy, "name": name,
                                  **trading_metrics(result["daily"], result["trades"], market_returns)}
                        metrics.append(metric)
                        known = signals[~signals.censored]
                        yes, no = known.loc[known.accept], known.loc[~known.accept]
                        rejects.append({"name": name, "candidate_events": len(signals),
                            "censored": int(signals.censored.sum()), "accepted": int(signals.accept.sum()),
                            "rejected": int((~signals.accept).sum()), "accepted_mean_net": yes.net_payoff.mean(),
                            "rejected_mean_net": no.net_payoff.mean(),
                            "rejected_winners": int((no.net_payoff > 0).sum()),
                            "rejected_losers": int((no.net_payoff <= 0).sum()),
                            "foregone_positive_unit_payoff": no.net_payoff.clip(lower=0).sum(),
                            "avoided_negative_unit_payoff": -no.net_payoff.clip(upper=0).sum(),
                            "note": "Standalone counterfactual event payoffs; overlapping, not additive portfolio returns"})
                        if policy == "threshold":
                            reference = result["daily"]
                        elif reference is None and reference_path.exists():
                            reference = pd.read_csv(reference_path, index_col="date", parse_dates=True)
                        if reference is not None and policy in {"combined", "probability_sizing", "cusum"}:
                            uncertainty.append({"name": name, **paired_block_bootstrap(
                                result["daily"].net_return.to_numpy(), reference.net_return.to_numpy(),
                                seed=seed, **config["bootstrap"])})
                    print(f"{split['label']} {method} {model_name} seed={seed}: {len(subset)} candidate events", flush=True)
    pd.DataFrame(metrics).to_csv(output / "strategy_metrics.csv", index=False)
    pd.DataFrame(pred_metrics).to_csv(output / "prediction_metrics.csv", index=False)
    pd.DataFrame(rejects).to_csv(output / "rejection_analysis.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(output / "predictions.parquet", index=False)
    write_json(output / "training_audit.json", audits)
    write_json(output / "uncertainty.json", uncertainty)
    write_json(output / "failures.json", failures)
    m = json.loads((output / "manifest.json").read_text())
    m.update({"status": "complete_with_failures" if failures else "complete",
              "strategy_runs": len(metrics), "failures": len(failures)})
    write_json(output / "manifest.json", m)
