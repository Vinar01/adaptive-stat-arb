# Executed experiments and results ledger

The [research report](research_report.md) interprets these outputs. All returns below are hypothetical adjusted-unit portfolio returns after the configured transaction and borrow costs. The final source is `data/processed/yahoo_20261118_final2026.parquet`, SHA256 `b538855e29d26e411dac0c113aeec554e5c6af798973e8dfa83c750b8a015201`; configuration is [`full_strategy_v3.yaml`](../configs/full_strategy_v3.yaml). The primary 2026 test was frozen in [`experiment_preregistration_v3.md`](experiment_preregistration_v3.md). Run manifests provide code digest, dependencies and timestamps. Detailed 2026 predictions, daily ledgers, trades and asset positions are saved locally under `reports/runs/final_v3/` but large/model or raw-data-derived files are excluded from the public Git tree; summary tables and the generation commands remain public.

| Experiment | Data and dates | Baseline / comparator | Observed result | Interpretation and saved output |
|---|---|---|---|---|
| Author methodology, daily aggregation | Author archive, 2015, 252 sessions | Exhaustive/category/PCA–OPTICS | 44/15/9 selected pairs; 34/30/29 trades; net Sharpes .561/−.241/1.046 | Methodological reproduction on daily prices, not original five-minute numerical replication; `reports/reproduction/results.csv` |
| Forecasting, one pair | GLD/IAU, train 2017–18, validate 2019, test 2020 | Persistence MAE .775 | ARMA(1,1) MAE .596; LSTM 2.449; encoder-decoder 2.667 | Spread forecast only; no trading-performance claim; `reports/forecasting_development/metrics.csv` |
| V1 development | Yahoo initial snapshot, 2020–22 | Z=0 full reversion target | Very rare successful event; fixed cutoffs often produced zero trades | Motivated documented V2 target/cutoff revision; `reports/runs/development_v1/` |
| V2 development | Yahoo initial snapshot, 2020–22 | Exhaustive threshold | Threshold net Sharpes −1.568, +.102, −1.881 by year | Combined rule traded 5/0/0 times with −1.319/undefined/undefined Sharpe; `reports/runs/development_v2/strategy_metrics.csv` |
| Sensitivity, development only | Same initial panel, 2020–22 | 252/504/756 formation; 10/20/40 holding; exhaustive/OPTICS | 48 executed, 6 no-event configurations; exhaustive median net Sharpe negative at all three horizons | Exploratory, dependent sweep; `reports/development_sensitivity/results.csv` |
| **Primary final test** | New final snapshot, 2026-01-02–2026-10-30, 209 sessions | Exhaustive fixed-threshold 24 trades, −6.7146%, Sharpe −2.4393 | Combined veto **zero trades**, 0% return, Sharpe undefined | Failed to demonstrate selective risk-adjusted improvement; `reports/runs/final_v3/strategy_metrics.csv` |
| Probability-only | Same 2026 test | Exhaustive threshold | 15 trades, −4.4186%, Sharpe −2.0782 | Reduced loss, remained negative; secondary |
| Risk-only | Same 2026 test | Exhaustive threshold | One trade, +.0565%, Sharpe +.8029 | Not enough trades to infer skill; secondary |
| CUSUM-only | Same 2026 test | Exhaustive threshold | 20 trades, −5.5235%, Sharpe −2.0360 | Sharpe-difference interval spans zero; secondary |
| Negative controls | Same 2026 test | Constant prevalence and shuffled-label XGBoost | Shuffled XGBoost AUC .413; probability-veto 11 trades, −3.7435% | Complex model does not clear a meaningful control |
| Cost stress | Same 2026 signals | Low/base/stressed/source-inspired | Exhaustive threshold −6.49/−6.71/−7.32/−7.58% | No cost scenario rescued benchmark; `cost_sensitivity.csv` |
| Multiple-testing screen | 2025 formation for 2026 | Nominal EG p≤.05 | Exhaustive 33/325 pass nominally; 0 after BH/BY | Screening result only; no corrected-portfolio rerun; `multiple_testing.csv` |

The 2024–25 prepared-event aggregate labels were inspected during V2 work. These years are **not** called untouched final data. V3's 2026 final period was frozen and committed before its download. This history is documented in the V3 protocol rather than hidden.

Prediction sample: 51 exhaustive candidate signals, 50 mature outcomes, one censored by endpoint. Mature successful target hits 5/50; stop/timeout 45/50. Logistic success ROC-AUC .600, PR-AUC .160, Brier .1493 versus constant Brier .1489. Its score range .3428–.3443 and observed hit rate .10 reveal calibration drift. Seed-17 XGBoost AUC .231, PR-AUC .077, Brier .1843; seeds 41/73 AUC .173/.191. The logistic risk model AUC .400, Brier .1867. These are event-level diagnostics on overlapping, dependent pair opportunities, so independent-binomial precision would be misleading.

At the exhaustive 2026 formation endpoint, 325 candidates were screened in .356 seconds and 33 passed nominal filters; category 43/2 in .046 seconds, OPTICS 31/2 in .045 seconds, distance 100/16 in .126 seconds, correlation 100/16 in .113 seconds. The exploratory correlation-discovery probability-veto portfolio had 26 trades, +2.596% and Sharpe +1.085; this was one of several secondary method/policy combinations. Neither this outcome nor the small-universe screening time is a validated claim of alpha or scalable acceleration.

The full 2026 `rejection_analysis.csv` records accepted and rejected event counts and counterfactual standalone payoffs; it is not a sum of portfolio returns. For the primary combined rule, all 51 candidates were rejected, including eight positive and 42 nonpositive mature standalone outcomes. The one censored event has no scored payoff. Separately, `training_audit.json` verifies that the 1,006 training labels matured before 2025 and 178 calibration labels before the 2026 test. `failures.json` is empty for the final evaluation; earlier failed/no-event configurations are retained in their own run outputs.

Reproduce the final output with authorized historical data and a new run directory:

```bash
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_experiment.py prepare --config configs/full_strategy_v3.yaml --output artifacts/prepared_v3
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_experiment.py final --config configs/full_strategy_v3.yaml \
  --prepared artifacts/prepared_v3 --output reports/runs/final_v3
python scripts/run_robustness.py
python scripts/build_figures.py
```

The evaluator refuses to overwrite an existing run directory. To repeat the procedure without destroying this evidence, change all run/output references consistently to a new unique identifier. Provider revisions may alter the result; compare source checksums before attempting to call it an exact reproduction.
