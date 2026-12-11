# Adaptive Statistical Arbitrage

A Python research pipeline for ETF pair discovery, convergence prediction, and structural-break detection, with chronological evaluation and cost-aware portfolio accounting.

## Features

- Past-only pair formation using correlation, distance, and PCA–OPTICS discovery.
- Cointegration, half-life, and crossing screens with causal rolling features.
- Logistic and XGBoost models, chronological calibration, and purged validation splits.
- CUSUM monitoring, trade-selection rules, and multi-pair backtesting.
- Transaction and borrow costs, exposure limits, deterministic tests, and saved experiment manifests.

## Research workflow

The pipeline separates pair formation, event labeling, predictive modeling, and portfolio accounting. Candidate discovery uses historical data available at each formation date. Divergence events are labeled according to their subsequent path, while model features and calibration inputs respect the chronological boundary.

Prediction is treated as a trade-selection decision rather than a replacement for the spread model. The backtester applies position, exposure, and cost assumptions to the accepted events. Configuration and manifest files keep experiment settings inspectable, and the documentation distinguishes the independent implementation from the reference pair-discovery methodology.

| Location | Responsibility |
|---|---|
| `src/adaptive_stat_arb` | Discovery, features, models, execution, and evaluation |
| `configs` | Frozen study settings and universe configuration |
| `scripts` | Data preparation and experiment orchestration |
| `tests` | Leakage, labels, model behavior, and accounting checks |
| `docs` | Methodology, data provenance, and scope boundaries |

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
