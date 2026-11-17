"""Render empirical research figures exclusively from saved experiment artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adaptive_stat_arb.audit import sha256, write_json
from adaptive_stat_arb.data import load_market

OUT = Path("reports/figures")
RUN = Path("reports/runs/final_v3")
PREPARED = Path("artifacts/prepared_v3")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .2})


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close()


diagnostics = json.loads((PREPARED / "discovery.json").read_text())
d26 = {d["method"]: d for d in diagnostics if d["year"] == 2026}
opt = d26["optics"]
labels = np.array(opt["labels"])
embedding = np.array(opt["embedding"])

fig, ax = plt.subplots(figsize=(6, 3.6))
variance = np.array(opt["explained_variance_ratio"])
ax.bar(np.arange(1, len(variance) + 1), variance * 100, color="#2878a6")
ax.set(xlabel="Principal component (2025 formation)", ylabel="Explained return variance (%)",
       title="PCA on standardized historical ETF returns")
save("pca_explained_variance")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for label in np.unique(labels):
    mask = labels == label
    ax.scatter(embedding[mask, 0], embedding[mask, 1], s=55,
               label="noise" if label == -1 else f"cluster {label}", alpha=.8)
for i, asset in enumerate(opt["assets"]):
    separation = np.linalg.norm(embedding[:, :2] - embedding[i, :2], axis=1)
    separation[i] = np.inf
    if separation.min() > .12:
        ax.annotate(asset, embedding[i, :2], xytext=(3, 3), textcoords="offset points", fontsize=7)
ax.set(xlabel="Standardized loading 1", ylabel="Standardized loading 2",
       title="2025 PCA loadings; some clusters separate only in PCs 3–5")
ax.legend(ncol=3, fontsize=7)
save("optics_clusters")

fig, ax = plt.subplots(figsize=(7, 3.5))
reach = np.array([np.nan if x is None else x for x in opt["reachability"]])
ordered = reach[np.array(opt["ordering"], dtype=int)]
ax.bar(np.arange(len(ordered)), ordered, color="#6f9eb4")
ax.set(xlabel="OPTICS order", ylabel="Reachability distance",
       title="Density ordering; missing bars are undefined reachability")
save("optics_reachability")

methods = ["exhaustive", "sector", "optics", "distance", "correlation"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
xs = np.arange(len(methods))
axes[0].bar(xs - .2, [d26[m]["candidate_pairs"] for m in methods], .4, label="tested")
axes[0].bar(xs + .2, [d26[m]["eligible_pairs"] for m in methods], .4, label="nominally eligible")
axes[0].set(ylabel="Pairs", title="2025 formation screens")
axes[0].legend(fontsize=8)
axes[1].bar(xs, [d26[m]["runtime_seconds"] for m in methods], color="#2878a6")
axes[1].set(ylabel="Seconds", title="Observed screening runtime")
for ax in axes:
    ax.set_xticks(xs, methods, rotation=35, ha="right")
save("candidate_comparison")

tests = pd.read_csv(PREPARED / "pair_tests.csv")
example = tests[(tests.year == 2026) & (tests.method == "exhaustive") & tests.selected].iloc[0]
market = load_market("data/processed/yahoo_20261118_final2026.parquet")
prices = market.close.loc["2024-01-01":"2026-10-30", [example.a, example.b]]
spread = np.log(prices[example.a]) - example.beta * np.log(prices[example.b])
z = (spread - example["mean"]) / example["std"]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(z.index, z, lw=.8)
ax.axvline(pd.Timestamp("2026-01-01"), color="#d95f02", ls="--", label="2026 test start")
for boundary in [-4, -2, -1, 1, 2, 4]:
    ax.axhline(boundary, color="#999999", ls=":" if abs(boundary) != 2 else "--", lw=.6)
ax.set(ylabel="Formation-standardized log spread", title=f"Example {example.a}/{example.b}; fixed 2025 hedge and normalization")
ax.legend(fontsize=8)
save("example_spread")

stability = pd.read_csv(PREPARED / "pair_stability.csv")
s = stability[(stability.year == 2026) & (stability.method == "exhaustive")].dropna()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
axes[0].scatter(s.formation_half_life, s.future_half_life, s=22, alpha=.7)
axes[0].set(xlabel="Formation half-life (sessions)", ylabel="Ex-post 2026 half-life",
            title="Pair stability, descriptive only")
axes[1].hist(s.future_coint_p, bins=np.linspace(0, 1, 11), color="#2878a6")
axes[1].axvline(.05, color="#d95f02", ls="--")
axes[1].set(xlabel="Ex-post 2026 cointegration p-value", ylabel="Pairs",
            title="Out-of-sample stationarity diagnostic")
save("pair_stability")

metrics = pd.read_csv(RUN / "prediction_metrics.csv")
pm = metrics[(metrics.method == "exhaustive") & (metrics.target == "success") &
             (metrics.seed == 17)]
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(pm.model, pm.roc_auc, color="#2878a6")
ax.axhline(.5, color="#d95f02", ls="--", label="chance AUC")
ax.set(ylabel="ROC-AUC on 50 mature events", title="Convergence discrimination, 2026")
ax.tick_params(axis="x", rotation=25)
ax.legend(fontsize=8)
save("model_discrimination")

pred = pd.read_parquet(RUN / "predictions.parquet")
p = pred[(pred.method == "exhaustive") & (pred.model == "logistic") & (pred.seed == 17) &
         ~pred.censored]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
axes[0].bar(["mean predicted", "observed"], [p.probability.mean(), p.success.mean()],
            color=["#2878a6", "#d95f02"])
axes[0].set(ylabel="Convergence frequency", title="2026 calibration drift")
axes[1].hist(p.probability, bins=12, color="#2878a6")
axes[1].set(xlabel="Predicted success probability", ylabel="Events",
            title="Narrow score distribution")
save("probability_calibration")

fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
axes[0].hist(p.risk_probability, bins=12, color="#c35a40")
axes[0].axvline(p.risk_cutoff.iloc[0], color="black", ls="--", label="2025 cutoff")
axes[0].set(xlabel="Predicted stop/timeout risk", ylabel="Events", title="Risk veto")
axes[0].legend(fontsize=8)
axes[1].bar(["mean predicted", "observed"], [p.risk_probability.mean(), p.risk.mean()],
            color=["#2878a6", "#d95f02"])
axes[1].set(ylabel="Stop/timeout frequency", title="Risk calibration drift")
save("breakdown_risk")

reject = pd.read_csv(RUN / "rejection_analysis.csv")
reject = reject[reject.name.isin([f"final_exhaustive_logistic_17_{x}" for x in
                                ["probability", "risk", "combined", "cusum"]])].copy()
reject["policy"] = reject.name.str.rsplit("_", n=1).str[-1]
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(reject.policy, reject.rejected_losers, label="negative net events", color="#c35a40")
ax.bar(reject.policy, reject.rejected_winners, bottom=reject.rejected_losers,
       label="positive net events", color="#2878a6")
ax.set(ylabel="Rejected mature candidate events", title="Loss avoided versus opportunity foregone")
ax.legend(fontsize=8)
save("rejection_analysis")

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for policy, color in [("threshold", "#444444"), ("probability", "#2878a6"),
                      ("risk", "#d95f02"), ("combined", "#7a5195")]:
    daily = pd.read_csv(RUN / f"daily_final_exhaustive_logistic_17_{policy}.csv", parse_dates=["date"])
    eq = daily.equity / daily.equity.iloc[0]
    axes[0].plot(daily.date, eq, label=policy, color=color, lw=1.4)
    axes[1].plot(daily.date, eq / eq.cummax() - 1, label=policy, color=color, lw=1.2)
axes[0].set(ylabel="Net wealth / initial capital", title="Frozen 2026 portfolio policies")
axes[1].set(xlabel="2026 session", ylabel="Drawdown")
axes[0].legend(ncol=4, fontsize=8)
save("equity_drawdown")

strategy = pd.read_csv(RUN / "strategy_metrics.csv")
selected = strategy[(strategy.model == "logistic") & (strategy.seed == 17) &
                    (strategy.policy.isin(["threshold", "probability", "risk"]))]
fig, ax = plt.subplots(figsize=(8, 3.7))
pivot = selected.pivot(index="method", columns="policy", values="net_sharpe").reindex(methods)
pivot.plot.bar(ax=ax, width=.75)
ax.set(ylabel="Annualized net Sharpe (209 sessions)", xlabel="Discovery method",
       title="Secondary method and veto comparison")
ax.tick_params(axis="x", rotation=25)
save("net_sharpe_comparison")

costs = pd.read_csv(RUN / "cost_sensitivity.csv")
fig, ax = plt.subplots(figsize=(7, 3.5))
for policy in ["threshold", "probability", "risk"]:
    x = costs[costs.policy == policy]
    ax.plot(x.cost_scenario, x.total_return * 100, marker="o", label=policy)
ax.set(ylabel="2026 net return (%)", xlabel="Execution and borrow cost scenario",
       title="Counterfactual cost stress; frozen signals")
ax.legend(fontsize=8)
save("cost_sensitivity")

regime = pd.read_csv(RUN / "regime_analysis.csv")
fig, ax = plt.subplots(figsize=(7, 3.5))
regime.pivot(index="regime", columns="policy", values="sum_daily_return").loc[
    ["low", "middle", "high"]].plot.bar(ax=ax, width=.75)
ax.set(ylabel="Sum of conditional daily net returns", xlabel="2025-calibrated 20-day SPY volatility bin",
       title="Regime contributions; descriptive, not standalone strategies")
ax.tick_params(axis="x", rotation=0)
save("regime_contributions")

figures = sorted(OUT.glob("*.png"))
write_json(OUT / "manifest.json", {
    "source_run": str(RUN),
    "source_run_manifest_sha256": sha256(RUN / "manifest.json"),
    "prepared_event_sha256": sha256(PREPARED / "events.parquet"),
    "dataset_sha256": sha256("data/processed/yahoo_20261118_final2026.parquet"),
    "figures": {path.name: sha256(path) for path in figures},
    "note": "Every plot reads empirical saved inputs; no synthetic result series",
})
print(f"Wrote {len(figures)} empirical figures to {OUT}")
