# Complete project record: adaptive statistical arbitrage research

**Status: completed research experiment, 18 November 2026.** This document is a self-contained account of what was studied, built, run, and learned. The project tested whether machine-learning estimates of profitable pair convergence and finite-horizon failure risk could improve a conventional pairs-trading strategy after costs. The answer from the prespecified 2026 test was **no demonstrated selective alpha**: the combined model rejected every candidate and made no trades. The fixed-threshold comparator lost **6.71% net** in 24 trades. A probability-only filter reduced that loss to **4.42%**, but remained unprofitable and was a secondary comparison.

The research is a historical simulation, not a live trading record. All return figures below are hypothetical and use adjusted prices as accounting units. The [technical report](research_report.md) develops the statistical interpretation; this file records the full work sequence and outputs in one place.

## 1. The question and the scope

Classical pairs trading first identifies historically related assets, then trades a divergence from their fitted spread equilibrium. This project asked a narrower economic question: **among valid divergence signals, can a model identify those likely to converge profitably after costs and avoid those likely to stop out or time out?** It also asked whether unsupervised pair discovery, a causal deterioration flag, and alternative sizing or cost assumptions altered the answer.

The independent contribution is the *decision layer and its audit*: causal event labels, success and risk estimates, historical calibration, expected-net-payoff gating, CUSUM entry veto, cost-aware overlapping-pair portfolio, and a frozen final test. PCA, OPTICS, Engle–Granger cointegration, logistic regression, XGBoost, CUSUM, ARMA and LSTM are established methods used here, not newly invented algorithms. No CoIntegral source was available, so this repository contains **no C++/pybind11 integration, Kalman filter, or prior speedup**. The executable research code is Python.

## 2. Source research and what could actually be reproduced

The motivating work was Sarmento and Horta's [Springer book](https://link.springer.com/book/10.1007/978-3-030-47251-1), the author's [public research repository](https://github.com/simaomsarmento/PairsTrading), a full author-hosted MSc thesis, and the related journal abstract/institutional record. The thesis and public code were inspected in detail; the complete subscription book and complete journal article were unavailable. The public repository was inspected at commit `0781877c75673ceca3c61704eee9c9dca9d37b6b`. It displayed no license, so its code was cited and studied, not copied. The exact access boundaries and links are in [source attribution](source_attribution.md).

The source study mattered because the thesis prose and inspected executable code do not fully agree:

| Topic | Thesis / published description | Inspected code | Choice in this project |
|---|---|---|---|
| PCA inputs | Standardize each asset's returns before PCA | PCA on raw returns, then standardize asset loadings | Implement both; use the thesis-aligned standardized-return path for the main extension. |
| Residual test | Cointegration-style screening | Ordinary ADF on fitted residuals, including both regression orientations in inspected code | Use one prespecified alphabetical orientation and Engle–Granger p-values; retain residual ADF as a diagnostic. |
| Threshold normalization | Formation-period spread mean and standard deviation | Inspected threshold path normalizes a passed test segment with its full-segment mean and standard deviation | Freeze hedge, mean and standard deviation at formation; do not let future test values normalize current signals. |
| Forecasting | ARMA/LSTM/encoder-decoder spread forecasts | Original training scripts and external artifacts | Run compact independent forecasting baselines; do not claim exact original neural replication. |

The original authors reported average Sharpes around **3.79, 3.58 and 2.59** in different five-minute comparisons and a roughly **75% reduction in decline duration** from forecasting, accompanied by lower total profitability. Those are *their published claims*, not results achieved or numerically reproduced here. The [source analysis](original_research_analysis.md) explains the econometrics, the source discrepancies, and why shorter decline duration does not automatically mean better returns or Sharpe.

### Original-data methodological reproduction

The author-linked archive was obtained locally (archive SHA256 `4f52967ab56cd3b3948b87fd920a8b04460261335945819c6c2edaaf28fd7026`). Two OOXML price workbooks were parsed as spreadsheet XML; untrusted pickle files in the archive were **not deserialized**. The first workbook had 195,492 timestamp rows, 71 price columns and 58,278 missing price cells from 2009–18. The second had 136,668 valid rows, 60 price columns and 374,642 missing cells from 2012–18. Timezone, historical adjustment, executable quotes, volume and borrow availability could not be fully verified. The author's stated 208-ETF research universe does not mean that all 208 appear in either workbook or were continuously investible.

Using the first workbook's last row per date, the project formed pairs on 2012–14 daily observations and simulated 2015 as a held-out year. The same independent portfolio accounting was used across exhaustive, category and PCA–OPTICS discovery. This was a **daily, method-aligned execution attempt**, not a faithful numerical replication of five-minute published tables.

| 2015 author-data daily simulation | Selected pairs | Executed trades | Net Sharpe | Net return | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Exhaustive | 44 | 34 | 0.561 | +2.21% | −1.60% |
| Category | 15 | 30 | −0.241 | −0.78% | −2.53% |
| PCA–OPTICS | 9 | 29 | 1.046 | +2.41% | −0.87% |

These simulations charged 8 bp commission plus 20 bp impact per executed net asset side and 1% annual borrow. The apparently stronger OPTICS result covers only one daily year, with different selected-pair counts and turnover. It does not establish a repeatable method advantage. Frequency, missingness handling, Engle–Granger versus ordinary residual ADF, one orientation, 20-pair cap, fixed formation normalization, stops and cost accounting all differ from the author's path. Full results, manifests and trades are in [`reports/reproduction/`](../reports/reproduction/) and the [reproduction notes](reproduction_results.md).

## 3. Data built for the independent experiment

The main universe was a retrospectively chosen set of **31 US ETF/reference symbols**. SPY served as a market reference and was excluded from pair eligibility. The initial Yahoo chart API snapshot contained 4,529 observed sessions from 2 January 2008 through 31 December 2025. It preserved 470 unavailable asset-session cells, largely from pre-inception histories; they were not forward-filled. Raw API responses, metadata, splits/dividends and hashes were saved locally. The initial processed-panel SHA256 was `3753cef8a77868ccc142f51a4234ec93552618162098443d666e6bf658a4bf6e`.

After the final protocol was committed, a separate fixed-window snapshot extended the panel through **30 October 2026**. The final file `data/processed/yahoo_20261118_final2026.parquet` has **146,408 asset-date rows** and SHA256 `b538855e29d26e411dac0c113aeec554e5c6af798973e8dfa83c750b8a015201`. The 2026 evaluation window has **209 common sessions**, 6,479 rows (31 assets on each session) and no nulls in the required fields. Source bytes and processed panels remain local and outside Git because data-redistribution rights were not verified.

The data pipeline uses adjusted close for spread signals and hypothetical return accounting, and raw close times reported volume for historical liquidity checks. The latter requires 60 complete trailing volume observations and at least **$1 million** average daily dollar volume. Historical pair eligibility also requires **504 complete preceding sessions** and strictly positive prices. At the end of 2025, **26 assets** passed. Nothing unavailable is imputed. The 31-symbol list itself was selected with later knowledge, however, so the study retains **survivorship bias**. Vendor-adjusted closes are not actual historical fill quotes and can be revised retroactively. Historical delistings, point-in-time action vintages, spreads, borrow locates and corporate-action cash accounting are not validated. [Data provenance](data_provenance.md) gives the full operational boundary.

## 4. What the system implements

### Formation and five discovery methods

At each calendar-year boundary, the preceding 504 observed sessions determine eligible assets, candidate ranking, clustering, regression coefficients and normalization. For the 2026 evaluation, formation ends **31 December 2025**. A pair has a fitted log spread

`spread_t = log(price_A,t) − beta_formation × log(price_B,t)`

and z-score `(spread_t − formation_mean) / formation_standard_deviation`. The alphabetical pair orientation is fixed in advance. A candidate passes the common screen if its Engle–Granger p-value is at most **0.05**, hedge beta is positive, estimated OU half-life is **2–126 sessions**, and the formation spread crosses its own mean at least **four** times. Hurst and ordinary residual ADF are reported as diagnostics, not extra selection filters. A favorable historical p-value is neither future stationarity nor net profitability; searching many pairs also inflates false discoveries.

The five discovery paths are exhaustive unordered pairs; same-category pairs; PCA–OPTICS clusters of standardized formation returns and asset component loadings; top-100 normalized historical price-path distance; and top-100 historical return correlation. PCA uses five components and OPTICS uses `min_samples=3`, `max_eps=2`, `xi=.05`; noise points do not create candidate pairs. Every method's candidates then face the same statistical screen. The trading engine can use at most the top **20** eligible exhaustive pairs.

| 2025 formation for 2026 trading | Candidate pairs tested | Nominally eligible | Screen runtime |
|---|---:|---:|---:|
| Exhaustive | 325 | 33 | 0.356 s |
| Category | 43 | 2 | 0.046 s |
| PCA–OPTICS | 31 | 2 | 0.045 s |
| Distance | 100 | 16 | 0.126 s |
| Correlation | 100 | 16 | 0.113 s |

PCA–OPTICS tested **90.5% fewer candidate hypotheses** than exhaustive search and its measured small-universe screen ran about **87.3% faster**. This is a search-size observation on one Apple ARM environment, not a claim of scalable acceleration or better trading. The five PCA variance shares were **51.85%, 16.75%, 10.17%, 3.91% and 3.85%**. Their interpretation and cluster visuals are descriptive. After Benjamini–Hochberg and Benjamini–Yekutieli correction at 0.05, **zero pairs** from every discovery method survived. For exhaustive search, the comparison is **33 nominally eligible among 325 tested versus zero multiplicity-adjusted selections**. Corrected portfolios were not rerun; this is a screen sensitivity check. Ex-post, **0 of the top 20** exhaustive pairs had a 2026 cointegration p-value below 0.05, a diagnostic never supplied to the trading rule.

### Signals, labels, and causal predictors

A potential trade arises when the fixed formation-normalized spread crosses **|z| = 2** while inside an adverse **|z| = 4** stop. A signal observed at close enters at the next observed close. The V2/V3 directional profit target is a move back to **|z| = 1** on the appropriate side of the mean; the event also exits on the adverse four-z stop or after **20 sessions**, with exit filled at the next observed close. A success label requires that the target occur first *and* that the modeled payoff after costs be positive. A separate risk label marks stop or timeout within the horizon; it is a finite-horizon trading outcome, not proof of permanent cointegration failure. Incomplete future outcomes are retained as **censored** and excluded from supervised score metrics.

Thirteen signal-time features were implemented: `abs_z`, `signed_trend`, `variance_ratio`, `half_life`, `half_life_change`, `beta_instability`, `correlation`, `correlation_change`, `spread_autocorr`, `market_volatility`, `mean_shift`, `cusum`, and `pair_age`. Here `market_volatility` is a pair-return proxy, not an SPY forecast. The two-sided CUSUM uses formation AR(1) innovations with allowance **0.5**, alert threshold **8**, and a **20-bar** entry block. Its test policy vetoes *new entries only*; it does not liquidate existing trades early. Features and rolling state use only information available at the signal date.

### Models and decision rules

The development pipeline compares a constant-prevalence baseline, ordinary and class-weighted regularized logistic regression, shallow XGBoost, a shuffled-label XGBoost negative control, an XGBoost net-payoff regressor, and a separate logistic stop/timeout-risk model. Historical sigmoid calibration uses a later calendar period. XGBoost is evaluated at seeds **17, 41 and 73**. Event labels are separated chronologically and purged by their outcome end time, with a **five-calendar-day embargo**; no random event split is used.

The final exhaustive training pool contains **1,006 mature events** with label ends no later than **26 December 2024**. The distinct 2025 calibration pool contains **178 mature events** with label ends no later than **23 December 2025**. The 2026 test has **51 candidate events**, **50 mature** and **one censored**. The success cutoff is the 2025 calibrated-score **75th percentile**; the risk cutoff is its **25th percentile**. For seed-17 logistic, these are **0.343415** and **0.579216**, respectively.

The prespecified combined policy enters only if predicted success exceeds its historical cutoff, predicted stop/timeout risk is below its cutoff, *and* estimated net expected payoff is positive. Expected payoff is the success probability times the mean training payoff of successful events plus its complement times the mean training payoff of other events. Those payoff means already include modeled costs. The rule is simple and does not model tails, pair overlap, estimation error or payoff regime shifts. Probability-only, risk-only, CUSUM-only, payoff-regression, random veto and probability sizing are separate secondary policies.

### Portfolio and accounting

The backtester supports simultaneous pairs and aggregates overlapping positions **by asset** before charging turnover costs and enforcing caps. A close signal schedules a next-observed-close fill. It holds fixed shares between fills, marks positions daily, accrues borrow on net short assets by ACT/365 calendar days, and reconciles orders, positions, cash and equity. Initial capital is **$1 million**. Default charges are **1 bp commission plus 4 bp slippage per side** of net asset turnover and **2% annual borrow**. Each new pair receives at most **10% gross** allocation. Caps are **100% total gross**, **30% absolute net**, **25% per asset**, **10 concurrent pairs**, and **1% of previous average daily dollar volume** per entry. These constraints explain why candidate signals and executed trades are different counts.

For the final exhaustive threshold portfolio, average gross exposure was **12.66%**, average net exposure **−4.30%**, realized SPY beta **0.053**, and turnover **4.33 times** equity. The strategy is long-short; the measured portfolio is not literally dollar- or beta-neutral. A log-price hedge coefficient is not an exact fixed-share dollar hedge as prices move.

## 5. How the experimental protocol evolved

The full trail matters because the final claim depends on a genuinely reserved test. V1 proposed a full-mean (`z=0`) target and fixed probability cutoffs. In 2020–22 development, profitable targets were rare; across a pooled development assessment the success share was about **6.8% among 3,725 uncensored events**, and probability/risk/combined vetoes made no trades under the original cutoffs. The exhaustive threshold portfolio itself was weak:

| V1 development year | Threshold trades | Net return | Net Sharpe |
|---|---:|---:|---:|
| 2020 | 29 | −3.30% | −1.223 |
| 2021 | 29 | +0.29% | +0.210 |
| 2022 | 21 | −3.98% | −1.879 |

V2 documented a halfway (`|z|=1`) target and historical calibration-quantile cutoffs. A development-only first-150-event check over 2019–22 found about **9.3%** success for full reversion and **18%** for halfway reversion. With V2, exhaustive threshold returns were **−4.13%, +0.14%, −4.00%** in 2020, 2021 and 2022; corresponding Sharpes were **−1.568, +0.102, −1.881**. The combined rule traded **5, 0, 0** times; its 2020 five-trade return was **−1.46%** and Sharpe **−1.319**. V1/V2 `failures.json` files include explicit `no_entry_events` statuses for some method/year/model combinations; these are retained and are not hidden software crashes.

During V2 preparation, aggregate **2024–25 success/risk labels** in the prepared event pool were inspected. That made those years unsuitable to present as an untouched final holdout, even though their portfolio P&L had not been reviewed. V3 explicitly recorded this mistake, moved 2024–25 into historical training/calibration roles, and froze **2026-01-01 through 2026-10-31** as the final window. The V3 protocol was committed at `8eede0d2` **before 2026 data were downloaded**. The final evaluation code and development evidence were committed at `637f02a7` before the 2026 portfolio was run. This sequence is part of the result, not a retroactive claim that V1/V2 held out 2024–25 cleanly. See [V1](experiment_preregistration_v1.md), [V2](experiment_preregistration_v2.md) and [V3](experiment_preregistration_v3.md).

A separate development sensitivity sweep crossed **2020–22**, formation lengths **252/504/756**, horizons **10/20/40**, and exhaustive/OPTICS discovery: **54 configurations**, **48 with events** and **six no-event cases**. Median net Sharpe for exhaustive was **−0.84** at horizon 10 and **−0.69** at horizons 20 and 40; OPTICS medians were **−0.48**, **+0.27** and **+0.27**. These dependent exploratory values did not choose a 2026 winner and do not show reliable OPTICS superiority.

## 6. Frozen 2026 outcome

The **primary hypothesis** was that, on exhaustive-discovery opportunities, the combined calibrated success/risk/positive-expected-payoff rule would improve *net portfolio Sharpe* over trading every valid threshold signal. The protocol said zero trades would fail to demonstrate selective improvement. The final run covered **209 sessions** from 2 January through 30 October 2026 and produced **90 strategy runs with zero run failures**. Its manifest records `git_dirty=false`, executed code commit `637f02a7cc0aeacc877d624fbbd30f75c8789cb0`, code SHA256 `367ed7e22116bbf02996a2ecf3094f3dfdcd07886c62b02879fe0e39fdd6f836`, input hash, dependencies and configuration.

| Exhaustive discovery, seed-17 logistic policy | Executed trades | Net return | Net Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| Every valid threshold signal | 24 | **−6.7146%** | **−2.4393** | −7.4381% |
| Success-probability veto | 15 | −4.4186% | −2.0782 | −5.2924% |
| Stop/timeout-risk veto | 1 | +0.0565% | +0.8029 | −0.0459% |
| **Combined prespecified rule** | **0** | **0.0000%** | **undefined** | 0.0000% |
| CUSUM-only entry veto | 20 | −5.5235% | −2.0360 | −6.1849% |
| Positive-payoff regression veto | 1 | −0.0213% | −0.908 | about −0.033% |
| Random half-signal veto | 12 | −3.7599% | −2.393 | See saved table |
| Probability-based sizing | 0 | 0.0000% | undefined | 0.0000% |

The baseline's gross Sharpe was **−2.3147**. It paid approximately **$2,083** in transaction costs and **$1,360** in short carry. The probability-only rule reduced the observed net loss by **2.30 percentage points** and max drawdown by **2.15 percentage points** versus this losing baseline, but still lost money. The one-trade risk-only Sharpe annualizes mostly flat days and cannot support a skill claim. For the combined cash policy, return variance is zero, so Sharpe and a Sharpe improvement are **undefined**. Abstaining avoided loss but did not demonstrate that the model can choose profitable trades.

At the event level, threshold admitted all **51** candidate signals, but portfolio caps, scheduling and overlap resulted in **24 executed trades**. Probability-only admitted **33** and rejected **18** candidate events. Risk-only admitted **one** and rejected **50**. The combined rule rejected **all 51**. Among the **50 mature** events, **eight** had positive and **42** had nonpositive standalone hypothetical net payoffs; the combined rule skipped winners as well as losers. These counterfactual event payoffs overlap in time and assets and **cannot be summed into portfolio returns**. Of mature events, only **five** met the stricter *profitable target-first* success definition (10%); **45** hit stop or timeout (90%). One event was censored at the test endpoint.

Why did the combined filter abstain? Its training conditional net payoffs averaged roughly **+0.01929** for success and **−0.01501** otherwise, implying a positive expected payoff only above about **43.8%** success probability. The 2026 logistic success predictions ranged only **0.3428–0.3443** (mean about **0.3435**), and every candidate's predicted net payoff was negative, approximately **−0.003254 to −0.003202**. The risk cutoff admitted only one event. The realized 10% target-hit rate also indicates severe temporal calibration drift relative to near-34% predictions. This explains the abstention mechanically; it does not establish which market or model mechanism caused the drift.

| 2026 exhaustive event prediction model | ROC-AUC | PR-AUC | Brier score | Context |
|---|---:|---:|---:|---|
| Constant success prevalence | 0.500 | 0.100 | 0.1489 | Success base rate 0.10. |
| Logistic success, seed 17 | 0.600 | 0.160 | 0.1493 | Slight discrimination, worse Brier than constant. |
| Class-weighted logistic success | 0.533 | 0.132 | 0.1493 | No material improvement. |
| XGBoost success, seed 17 | 0.231 | 0.077 | 0.1843 | Worse than the simple controls. |
| XGBoost success, seeds 41 / 73 | 0.173 / 0.191 | See saved table | 0.1870 / 0.1755 | Seed variation did not rescue it. |
| Shuffled-label XGBoost success | 0.413 | See saved table | 0.1633 | Negative control. |
| Logistic stop/timeout risk | 0.400 | 0.881 | 0.1867 | Risk base rate 0.90. |

The logistic score's apparent ROC-AUC of 0.60 does not imply calibrated or economically useful probabilities. The 50 mature event outcomes are correlated because pairs share assets and dates. XGBoost's seed-17 probability-only portfolio made **13 trades**, returned **−6.06%**, and had Sharpe **−2.92**. The shuffled-label model's probability portfolio made **11 trades**, returned **−3.74%**, and had no demonstrated predictive value. All underlying metrics are in [`strategy_metrics.csv`](../reports/runs/final_v3/strategy_metrics.csv) and [`prediction_metrics.csv`](../reports/runs/final_v3/prediction_metrics.csv).

### Other discovery methods in the same holdout

| Discovery and policy | Trades | Net return | Net Sharpe | Interpretation |
|---|---:|---:|---:|---|
| Category threshold | 5 | −0.4339% | −1.719 | Very few trades. |
| PCA–OPTICS threshold | 5 | −0.4339% | −1.719 | Same observed result as category here. |
| Distance threshold | 44 | −6.3868% | −2.017 | Negative. |
| Distance probability-only | 23 | −1.3619% | −0.645 | Smaller loss, still negative. |
| Correlation threshold | 51 | −5.1058% | −1.271 | Negative. |
| Correlation probability-only | 26 | **+2.5959%** | **+1.085** | One favorable *secondary* combination among many. |

Category and OPTICS probability policies made no trades. The combined rule made no trades across these discovery variants. The correlation/probability result is the most favorable observed secondary cell, but it is **post hoc and multiplicity-exposed**. It is not the prespecified exhaustive-discovery primary result, a cross-period replication, or validated alpha.

## 7. Statistical checks, robustness and separate forecasting study

The paired circular block bootstrap resampled **20-session** blocks on shared calendar dates with **1,000 replicates**. For combined cash versus the losing threshold baseline, the annualized mean-return difference was **+8.32 percentage points**, with exploratory 95% interval **+0.31 to +17.52 points**. That interval describes the benefit of sitting out this particular losing year, not selective trading skill. A Sharpe difference for cash is undefined. CUSUM-only's Sharpe difference was about **+0.40**, with interval **−0.26 to +1.01**, which spans zero. Intervals are not adjusted for all searched models, discovery paths and policies.

Cost stress kept frozen signals and changed charges without retraining:

| Cost scenario | Commission / slippage per side; annual borrow | Threshold return | Probability-only return | Combined |
|---|---|---:|---:|---|
| Low | 0 / 1 bp; 1% | −6.49% | −4.26% | 0 trades |
| Base | 1 / 4 bp; 2% | −6.71% | −4.42% | 0 trades |
| Stressed | 3 / 12 bp; 5% | −7.32% | −4.83% | 0 trades |
| Source-inspired | 8 / 20 bp; 1% | −7.58% | −4.99% | 0 trades |

Volatility-scaled allocation altered cap interactions, making **30** threshold trades and returning **−6.07%**, with Sharpe **−3.08**; equal allocation made 24 and returned −6.71%. This does not rescue the primary result. Descriptive SPY 20-day volatility terciles were fixed from 2025; threshold daily-return sums across 2026 low/middle/high bins were approximately **−2.46%, −4.54%, +0.10%** over **90/82/37 days**. Those are within-portfolio contributions, not independent regime strategies. Event-level ROC-AUC was **0.696** among **30 unseen-pair** events and **0.490** among **20 seen-pair** events. Dependence and small subgroup counts preclude a generalization claim. Detailed checks are in [statistical validation](statistical_validation.md), the final run's `uncertainty.json`, and the robustness CSVs.

A separate one-pair forecasting comparison used **GLD/IAU**, training on 2017–18, validation on 2019 and **251 daily test predictions in 2020**. Results are standardized-spread forecast errors, *not* portfolio returns:

| Forecast | MAE | RMSE | Direction accuracy |
|---|---:|---:|---:|
| Persistence | 0.7749 | 1.0588 | 0.000 (flat forecast) |
| ARMA(1,1) | **0.5959** | **0.8183** | 0.7052 |
| Compact LSTM | 2.4492 | 2.5851 | 0.5060 |
| Compact encoder-decoder | 2.6667 | 2.7969 | 0.5060 |

ARMA outperformed persistence and the neural baselines on this one pair and period. This does not prove broad ARMA superiority or a profitable forecast-driven strategy. The [forecast metrics](../reports/forecasting_development/metrics.csv) and script preserve the specific result.

## 8. Artifacts, figures, tests and reproduction

The repository contains the `src/adaptive_stat_arb/` modules for data, discovery, features, event labels, models, backtesting, evaluation, experiments and forecasting; versioned `configs/`; executable `scripts/`; `tests/`; compact result tables; and this audit trail. The final local run retains predictions, decisions, trades, daily equity, asset positions, rejection records and trained models. Large raw and derived source rows are ignored by Git, while compact summary CSVs, manifests and figures are committed. The final `failures.json` is empty. **52 automated tests pass**, covering data eligibility, timestamp boundaries, future-data perturbation/leakage, labels and censoring, CUSUM state, model behavior, costs, portfolio caps and ledger accounting; lint passes.

There are **14 empirical PNG figures** under [`reports/figures/`](../reports/figures/), with a source/figure checksum manifest:

| Figure group | Files and purpose |
|---|---|
| Formation | `pca_explained_variance.png`, `optics_clusters.png`, `optics_reachability.png`, `candidate_comparison.png` — how the 2025 candidate set was formed. |
| Pair diagnostics | `example_spread.png`, `pair_stability.png` — frozen spread and ex-post stability. |
| Model diagnostics | `model_discrimination.png`, `probability_calibration.png`, `breakdown_risk.png`, `rejection_analysis.png` — scores, calibration and vetoed outcomes. |
| Economic results | `equity_drawdown.png`, `net_sharpe_comparison.png`, `cost_sensitivity.png`, `regime_contributions.png` — saved simulated portfolio evidence. |

![Frozen 2026 equity and drawdown](../reports/figures/equity_drawdown.png)

The exact final result is identified by [`reports/runs/final_v3/manifest.json`](../reports/runs/final_v3/manifest.json), the V3 config, the code digest and the **final data SHA256 above**. A fresh provider response may revise past adjusted prices, so it is a new input unless its hash matches. Python 3.12 and the recorded package environment are required. The project can be checked with:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e '.[deep,dev]'
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q
ruff check .
```

With authorized source access, the independent pipeline is:

```bash
python scripts/download_data.py --snapshot yahoo_20261118_final2026 --end 2026-11-01
python scripts/run_experiment.py prepare --config configs/full_strategy_v3.yaml --output artifacts/prepared_v3
python scripts/run_experiment.py final --config configs/full_strategy_v3.yaml \
  --prepared artifacts/prepared_v3 --output reports/runs/final_v3
python scripts/run_robustness.py
python scripts/build_figures.py
```

The evaluator refuses to overwrite an existing final run: use a new output identifier for a new execution and compare hashes. For lower and more deterministic CPU use, set `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. The author archive is obtained separately through the [author repository](https://github.com/simaomsarmento/PairsTrading), placed at `data/raw/author_etfs.zip`, then inspected with `scripts/inspect_author_data.py` and evaluated with `scripts/run_reproduction.py`. The executable environment and full workflow are also in the [README](../README.md).

## 9. What came out of the project, and what can honestly be claimed

The deliverables are an independently implemented Python research pipeline, a daily original-data methodology reproduction, a fully specified event and portfolio simulator, versioned chronological protocols, **90 completed final strategy runs**, a one-pair forecasting comparison, **52 passing tests**, 14 empirical figures, saved manifests/metrics/ledgers, and an auditable negative primary result. The most important scientific finding is that the calibrated combined veto could not select a single positive-expected-payoff 2026 candidate under its own estimates; the observed target success rate and near-constant predicted probabilities showed substantial calibration failure. Pair-search multiplicity also removed every nominal 2025 formation selection after correction. These are findings about this sample and implementation, not universal impossibility results.

For a resume, the defensible positives are the *scope and rigor of the build*: 31-asset research panel, five discovery methods, causal labels, multiple ML baselines, cost-aware overlapping-pair ledger, a protocol-frozen 209-session holdout, 90 final runs, 52 tests, and a 90.5% candidate-screen reduction for PCA–OPTICS. A secondary probability veto reduced this sample's loss by 2.30 percentage points, but **both policies lost money**. The [resume evidence file](resume_evidence.md) supplies ATS-friendly wording and the exact caveats. Do not claim the original authors' Sharpes, production alpha, a significant Sharpe improvement, robust market neutrality, C++ acceleration, Kalman filtering, or live capacity from this record.

The main unresolved limits are one survivor-selected ETF universe, a single partial calendar year of untouched final data, only 50 mature exhaustive test events, dependent pair outcomes, vendor-adjusted rather than executable prices, unverified point-in-time actions and borrow, and multiple exploratory comparisons. A credible next phase would require point-in-time constituents and quotes, validated action/borrow data, independent years and universes, prospective calibration checks, multiplicity control *before* pair selection, and separately prespecified early-exit research. None of those future ideas alters the recorded 2026 result.
