# Adaptive Statistical Arbitrage

A Python research pipeline for ETF pair discovery, convergence prediction, and structural-break detection, with chronological evaluation and cost-aware portfolio accounting.

## Features

- Past-only pair formation using correlation, distance, and PCA–OPTICS discovery.
- Cointegration, half-life, and crossing screens with causal rolling features.
- Logistic and XGBoost models, chronological calibration, and purged validation splits.
- CUSUM monitoring, trade-selection rules, and multi-pair backtesting.
- Transaction and borrow costs, exposure limits, deterministic tests, and saved experiment manifests.

## Stack

Python, NumPy, pandas, SciPy, scikit-learn, statsmodels, XGBoost, and pytest, with optional PyTorch forecasting models.

## Run

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
pip install -e . --no-deps
pytest -q
```

Raw vendor data and model artifacts are excluded. The project guide includes data acquisition, experiment configuration, and replay commands.

## Documentation

[Methods](docs/methodology.md) · [Project guide](docs/project-guide.md) · [Technical report](docs/research_report.md) · [Data provenance](docs/data_provenance.md) · [Development status](docs/limitations.md)

Builds on Sarmento and Horta's pair-selection methodology with an independent event-quality layer. [Source attribution](docs/source_attribution.md) distinguishes the reference work from this project's contribution. Original notices and the [project license](LICENSE) are retained.
