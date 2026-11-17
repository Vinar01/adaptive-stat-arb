# Resume evidence and defensible project descriptions

This project is a research artifact, not a demonstrated profitable strategy. Its frozen 2026 primary test did **not** establish a selective-alpha improvement: the combined rule placed zero trades. Avoid suggesting it achieved the publisher's reported results, used unavailable CoIntegral C++ code, or proved live market neutrality. Source commit for the executed code: `637f02a7`; 2026 input SHA256 `b538855e29d26e411dac0c113aeec554e5c6af798973e8dfa83c750b8a015201`. The exact run configuration and source digest are in `reports/runs/final_v3/manifest.json`.

## Project descriptions

**50 words.** Built a reproducible statistical arbitrage research pipeline combining PCA–OPTICS pair discovery, cointegration screening, causal convergence labels, calibrated logistic and XGBoost models, and multi-pair portfolio accounting. A frozen 2026 test found the combined risk veto abstained entirely; documented calibration drift, multiple-testing failure, transaction costs, and negative baselines rather than claiming alpha.

**100 words.** Designed and executed an adaptive statistical arbitrage study inspired by Sarmento and Horta. Implemented historical ETF data ingestion, annual formation-only exhaustive and PCA–OPTICS pair discovery, Engle–Granger screening, causal spread features, event-based convergence and stop/timeout labels, calibrated logistic and XGBoost models, a CUSUM veto, and asset-level multi-pair execution accounting. Tested 2020–22 development windows and a protocol-frozen 209-session 2026 holdout with borrow and transaction costs. The main combined model made no trades; the threshold benchmark lost 6.71% net. Diagnosed severe probability-calibration drift and zero BH-adjusted pair selections. Preserved failed experiments, manifests, figures, tests, and explicit data limitations. All results remain explicitly exploratory.

**200 words.** Developed a Python-first quantitative research project to test whether models can identify profitable pair convergence and avoid deteriorating relationships. Studied Sarmento and Horta's accessible thesis, public code, and publication descriptions; documented source discrepancies and performed a daily-data methodological reproduction without claiming their published five-minute results. Built versioned ETF ingestion with raw response hashes, missingness audits, historical liquidity eligibility, and immutable local inputs. Implemented exhaustive, category, distance, correlation, and PCA–OPTICS candidate formation, common Engle–Granger and mean-reversion screens, historical hedge estimation, and causal z-score signals. Created separately tested event labels for net-profitable target hits and finite-horizon stop/timeout risk. Compared constant, logistic, weighted logistic, XGBoost, shuffled-label, payoff-regression, CUSUM, ARMA, LSTM, and encoder-decoder baselines where appropriate. The multi-pair backtester uses next-observed-close fills, asset-level net turnover, borrow charges, exposure and liquidity caps, and explicit censoring. Ran chronological development tests, then froze a new 2026 protocol before downloading its data. The threshold portfolio made 24 trades and lost 6.71% net; the prespecified combined veto made zero trades and could not demonstrate selection skill. Logistic predictions materially overstated realized convergence, and BH correction removed every nominal 2026 formation pair. Clearly separated methodology reproduction from independent decision-layer research and disclosed survivor selection, adjusted-price execution, and limited sample size.

## Distinct contributions

| Area | Defensible description |
|---|---|
| Book-method reproduction | Inspected accessible source, thesis and descriptions; implemented three selection baselines and daily fixed-threshold trading on author-linked prices. Numerical published results were **not** replicated. |
| Engineering | Versioned raw and processed data, configuration/checksum manifests, chronological event pipeline, multi-pair asset-netted ledger, 52 automated tests, deterministic scripts and empirical figures. All code in this repo is Python. |
| Independent ML question | Tested whether calibrated probability and positive expected net payoff could veto poor convergence events. No successful final selective-alpha claim resulted. |
| Deterioration extension | Implemented a causal CUSUM new-entry veto and a logistic finite-horizon stop/timeout-risk model. This is not proof of permanent structural-break forecasting. |
| Empirical result | Primary combined rule abstained; threshold lost 6.71%; probability-only lost 4.42%; severe calibration drift and pair-screen multiplicity were diagnosed. |

## Validated quantitative claims

| Claim | Comparator/difference | Period and dataset | Cost / uncertainty | Reproduce and inspect |
|---|---|---|---|---|
| 24 baseline trades, −6.7146% net return, −2.4393 net Sharpe | Fixed threshold benchmark | 2026-01-02–2026-10-30, 209 sessions, final Yahoo ETF snapshot | 1bp commission + 4bp slippage per side, 2% annual borrow; descriptive one year | `scripts/run_experiment.py final`; `reports/runs/final_v3/strategy_metrics.csv`; [equity figure](../reports/figures/equity_drawdown.png); `src/adaptive_stat_arb/backtest.py` |
| Combined veto 0 trades, 0% return, Sharpe undefined | Baseline −6.7146%; no selective Sharpe estimate | Same final test | Annualized mean-return difference +.0832, exploratory paired 20-session CI [.0031,.1752], **cash versus losing baseline**, not skill | `uncertainty.json`, `rejection_analysis.csv`, [rejection figure](../reports/figures/rejection_analysis.png); `src/adaptive_stat_arb/models.py` |
| Probability-only 15 trades, −4.4186% net, −2.0782 Sharpe | Baseline 24 trades, −6.7146%, −2.4393 | Same final test | Same cost model; secondary, unadjusted comparison | `strategy_metrics.csv`, [equity figure](../reports/figures/equity_drawdown.png) |
| Mature success base rate .10; logistic AUC .600, Brier .1493 | Constant model AUC .500, Brier .1489 | 50 mature exhaustive candidate events in 2026 | Overlapping dependent events; no narrow-confidence claim | `prediction_metrics.csv`, [calibration figure](../reports/figures/probability_calibration.png); `src/adaptive_stat_arb/evaluation.py` |
| 33/325 nominal exhaustive formation pairs; 0 BH/BY adjusted | Nominal p≤.05 plus fixed filters | Formation ends 2025-12-31, for 2026 trading | Screen-count sensitivity, no adjusted portfolio backtest | `multiple_testing.csv`, [candidate figure](../reports/figures/candidate_comparison.png); `src/adaptive_stat_arb/discovery.py` |
| Author-data daily reproduction OPTICS net Sharpe 1.0457 | Exhaustive .5614, category −.2405 | 2015 daily aggregation of author-linked archive, 252 sessions | Different from original five-minute study; no published-result claim | `scripts/run_reproduction.py`, `reports/reproduction/results.csv`, [reproduction notes](reproduction_results.md) |
| ARMA(1,1) MAE .5959 | One-pair persistence .7749; LSTM 2.4492 | GLD/IAU 2020 test, 251 daily predictions | Forecast error only; **not** trading return | `scripts/run_forecasting.py`, `reports/forecasting_development/metrics.csv`; `src/adaptive_stat_arb/forecasting.py` |

All `reports/runs/final_v3/` paths in the table refer to the saved local run; the public summary CSVs and figures are included in Git, while detailed source-derived rows are local by design. A new download can have different adjusted history and therefore different hashes/results.

## ATS vocabulary and exclusions

Earned terms: **Quantitative Research, Alpha Research, Statistical Arbitrage, Systematic Trading, Machine Learning, Unsupervised Learning, PCA, OPTICS, Cointegration, Time-Series Forecasting, XGBoost, LSTM, Convergence Prediction, Structural-Break Detection (causal proxy), Risk Management, Walk-Forward Backtesting, Transaction Costs, Python**. Use “market-neutral strategy research” only with the measured exposure caveat; the realized portfolio was not exactly neutral. **C++, pybind11, Kalman filtering and a 22.8× speedup are not earned by this repository.** No CoIntegral source was present to inspect or integrate.

## Candidate resume bullets

**Alpha Researcher**

- Built a causal ETF stat-arb research pipeline with PCA–OPTICS/cointegration discovery and calibrated convergence models; a frozen 2026 test exposed 10% realized success versus ~34% predicted, preventing an unsupported alpha claim.
- Tested a prespecified ML trade veto against 24 fixed-threshold trades over 209 sessions; the benchmark lost 6.71% net while the combined veto abstained, revealing payoff and calibration failure rather than reliable selection skill.

**Strategy Researcher**

- Engineered a reproducible multi-pair backtester with delayed fills, asset-netted turnover, borrow, liquidity and exposure caps; validated chronology and accounting with 52 automated tests.
- Compared exhaustive, category and PCA–OPTICS discovery with distance/correlation controls; 2025 formation produced 33 nominal exhaustive pairs from 325 tests, but none survived BH/BY correction.

**Balanced for either track**

- Designed a chronological ETF pairs-trading experiment from raw-data checksums through model calibration and a frozen 2026 holdout, preserving negative results and generated figures for audit.
- Implemented convergence and finite-horizon non-convergence risk models plus a causal CUSUM veto; found the combined rule placed zero held-out trades and documented why no risk-adjusted alpha was established.

Use one or two bullets only if space is scarce. The strongest story is rigorous falsification and engineering, not exceptional returns. Review the [35+ interview questions](interview_notes.md) before discussing any metric.
