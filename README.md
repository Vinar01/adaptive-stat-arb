# Adaptive Statistical Arbitrage

A Python research pipeline for discovering ETF pairs, predicting whether divergences will converge after costs, and detecting deteriorating relationships.

## Implementation

- Past-only pair formation using correlation, distance, and PCA–OPTICS discovery.
- Cointegration, half-life, and crossing screens; causal features and CUSUM monitoring.
- Logistic and XGBoost models with chronological calibration and purged splits.
- Multi-pair portfolio accounting with transaction costs, borrow charges, and exposure limits.
- Deterministic tests, saved experiment manifests, ablations, and uncertainty estimates.

![Frozen holdout equity and drawdown](reports/figures/equity_drawdown.png)

## Results and status

The research pipeline and frozen 2026 evaluation are executed. The primary combined veto selected **zero trades**; the exhaustive baseline made 24 trades and returned **−6.71% net** over 209 sessions. This does not establish profitable alpha or successful selective trading.

**Limitations:** survivor-selected ETF universe, calibration drift, and limited holdout history. The reproduction is daily and method-aligned, not a replication of published intraday performance. Institutional execution, broader data, and prospective validation remain open.

## Run

Python 3.12 is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
pip install -e . --no-deps
pytest -q
```

Raw vendor data and model artifacts are excluded. See the [detailed guide](docs/project-guide.md) for data acquisition and the full experiment commands.

## Evidence and design

[Publication checks](docs/publication-checks.md)


[Research report](docs/research_report.md) · [Experiment results](docs/experimental_results.md) · [Methods](docs/methodology.md) · [Verified claims](docs/resume_evidence.md) · [Limitations](docs/limitations.md)

Builds on Sarmento and Horta's pair-selection methodology with an independent event-quality layer. [Source attribution](docs/source_attribution.md) distinguishes the reference work from this project's contribution; original notices and the [project license](LICENSE) are retained.
