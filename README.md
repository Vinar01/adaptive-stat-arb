# Adaptive Statistical Arbitrage

**Unsupervised pair discovery, ML convergence prediction and causal deterioration detection — with a negative frozen holdout result.**

This repository tests a question relevant to systematic alpha research: can a model identify divergences that will converge *profitably after costs* and avoid relationships likely to stop out or time out? It implements the important pair-selection ideas from Sarmento and Horta's [2020 book](https://link.springer.com/book/10.1007/978-3-030-47251-1) and [public research code](https://github.com/simaomsarmento/PairsTrading), then adds an independently designed event-quality decision layer. The published work's reported performance is **not** this project's performance. Its source is cited, not vendored; the public author repository had no visible license.

The prespecified 2026 test **did not validate the main hypothesis**. The combined success-probability, risk and expected-net-payoff rule rejected every candidate and made no trades. A trade-every-signal exhaustive baseline made 24 trades and lost 6.71% net over 209 sessions. Cash avoided that loss, but zero trades cannot establish selective risk-adjusted alpha. The [technical report](docs/research_report.md) explains the result, calibration drift, failed multiple-testing adjustment and data limitations.

## What is implemented

- Annual, past-only asset eligibility and pair formation; exhaustive, category, normalized-distance, return-correlation and PCA–OPTICS candidate discovery with common Engle–Granger, OU half-life and crossing screens.
- Fixed historical hedge/normalization, next-observed-close divergence signals, explicit profit/stop/timeout/censored labels, and causal rolling features/CUSUM state.
- Constant, regularized logistic, class-weighted logistic, shallow XGBoost, shuffled-label negative control, payoff regression and finite-horizon risk model; historical sigmoid calibration and chronological purging/embargo.
- A multi-pair, asset-netted ledger with fixed shares, transaction and borrow charges, exposure/liquidity caps, position history and paired calendar-block uncertainty.
- A separate one-pair persistence/ARMA/PyTorch LSTM/encoder-decoder forecasting comparison, plus a daily methodological reproduction using the author-linked archive.

No CoIntegral source was available in this workspace, so **no C++/pybind11, Kalman filter or previous speedup is claimed**. Python pair screening is subsecond for this small universe. The work makes no live-market-neutrality or production-capacity claim.

## Key verified results

| Frozen 2026 exhaustive portfolio | Trades | Net return | Net Sharpe | Interpretation |
|---|---:|---:|---:|---|
| Fixed threshold | 24 | −6.71% | −2.44 | Classical baseline lost after costs |
| Probability-only veto | 15 | −4.42% | −2.08 | Smaller loss, still unfavorable |
| Risk-only veto | 1 | +0.057% | +0.80 | One trade cannot establish skill |
| **Combined veto, primary** | **0** | **0.00%** | **undefined** | **No evidence of selective improvement** |
| CUSUM-only veto | 20 | −5.52% | −2.04 | Exploratory interval spans no improvement |

Among 50 mature exhaustive candidate events, five reached a profitable target. Logistic predictions clustered near 34% although observed success was 10%. Its Brier score (.1493) was slightly worse than a constant model (.1489). All 33 nominally eligible exhaustive pairs from 325 tests vanished under BH/BY correction at the 2025 formation endpoint. The one-year, survivor-selected ETF result is not a robust alpha estimate. See [results ledger](docs/experimental_results.md), [statistical validation](docs/statistical_validation.md) and [limitations](docs/limitations.md).

![Frozen 2026 portfolio equity and drawdown](reports/figures/equity_drawdown.png)

## Repository map

- [`src/adaptive_stat_arb/`](src/adaptive_stat_arb/) — data, discovery, features, labels, models, sequential backtest, evaluation and forecasting.
- [`configs/`](configs/) — frozen V1/V2/V3 and reproduction settings; [`docs/experiment_preregistration_v3.md`](docs/experiment_preregistration_v3.md) records the final holdout boundary and earlier contamination.
- [`scripts/`](scripts/) — ingestion, author-archive inspection, experiments, robustness, sensitivity and empirical figure generation.
- [`tests/`](tests/) — 52 passing data, leakage, label, model, CUSUM and accounting checks.
- [`reports/`](reports/) — committed compact result tables and 14 figures; detailed local ledgers/models are excluded from Git.
- [`docs/research_report.md`](docs/research_report.md) — research question, econometrics, evidence, failure analysis and references; [`docs/original_research_analysis.md`](docs/original_research_analysis.md) records what was actually inspected.
- [`docs/complete_project_record.md`](docs/complete_project_record.md) — standalone, detailed record of the source study, implementation, experimental history, all major results and limitations.

## Data and reproducibility

The local final data snapshot is 31 retrospective US ETF/reference symbols from Yahoo chart API, daily 2008-01-02–2026-10-30. It has adjusted close, raw close, open and volume; the final Parquet SHA256 is `b538855e29d26e411dac0c113aeec554e5c6af798973e8dfa83c750b8a015201`. The final evaluation uses 2026-01-02–2026-10-30; training labels end before 2025 and calibration labels end before 2026. Annual 2026 formation uses only prices through 2025. The raw response hashes, actions and metadata are local. Data are **not redistributed** because provider/author rights and the original archive's terms are not verified. Provider revisions can change the historical adjusted series. The static ETF list is survivor-selected, and adjusted closes are accounting units rather than historical executable quotes; [data provenance](docs/data_provenance.md) explains these boundaries.

Python 3.12 is required. For the full CPU research environment:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e '.[deep,dev]'
pytest -q
ruff check .
```

The exact installed package snapshot is also recorded in [`requirements.lock.txt`](requirements.lock.txt) and each run manifest. To acquire the fixed Yahoo window and reproduce locally, subject to provider access/terms:

```bash
python scripts/download_data.py --snapshot yahoo_20261118_final2026 --end 2026-11-01
python scripts/run_experiment.py prepare --config configs/full_strategy_v3.yaml --output artifacts/prepared_v3
python scripts/run_experiment.py final --config configs/full_strategy_v3.yaml \
  --prepared artifacts/prepared_v3 --output reports/runs/final_v3
python scripts/run_robustness.py
python scripts/build_figures.py
```

Use `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1` for deterministic, modest CPU use. The evaluator refuses to overwrite an existing run, so use a new output identifier when repeating it. The run manifest checks source and dataset hashes. Do not treat a fresh vendor download as bitwise identical to the saved snapshot without matching its checksum. The author-linked archive must be obtained separately through its [public repository README](https://github.com/simaomsarmento/PairsTrading); save it as `data/raw/author_etfs.zip`, then run `scripts/inspect_author_data.py` and `scripts/run_reproduction.py`. The author archive's pickles are not deserialized. The reproduction is daily and method-aligned, **not** a numerical replication of the published five-minute results.

## Research integrity and references

The V1/V2 development trail, the inadvertent inspection of 2024–25 aggregate outcomes, and the newly frozen V3 2026 test are documented explicitly. Summary results and failed/no-event statuses are retained. Figure generation reads saved empirical artifacts only; no synthetic result is shown as historical performance. [Source attribution](docs/source_attribution.md) gives access boundaries for the book, thesis, paper and code. The independent interpretation, not the most flattering secondary policy, is the project result. See [resume evidence](docs/resume_evidence.md) and [47 interview questions](docs/interview_notes.md) for claims that can be defended.
