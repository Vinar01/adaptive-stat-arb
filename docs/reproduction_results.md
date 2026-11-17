# Original data attempt: results and boundaries

Run: `python scripts/run_reproduction.py`, config `configs/reproduction.yaml`, saved `reports/reproduction/manifest.json` and daily/order/trade CSVs. Source archive hash, extracted panel hash, code hash and runtime versions are in the manifest. The author original data were accessible; this attempt actually executed. Period: 2012-2014 formation, 2015 held-out daily rows. The underlying prices are author data. These are **new simulation results**, separate from all published values.

| Discovery | Statistically selected pairs | Executed trades | 2015 net Sharpe | 2015 return | Max drawdown | Capital turnover |
|---|---:|---:|---:|---:|---:|---:|
| Exhaustive | 44 | 34 | 0.561 | 2.21% | -1.60% | 6.47× |
| Category | 15 | 30 | -0.241 | -0.78% | -2.53% | 5.86× |
| PCA + OPTICS | 9 | 29 | 1.046 | 2.41% | -0.87% | 5.61× |

All 2015 portfolios include source-inspired 8bp commission, 20bp market impact per executed net asset side and 1% annual short rental under this engine. The separate outputs report gross Sharpe, total costs and daily exposure. The 2015 OPTICS advantage is a **single-period, small-universe observation**. Pair counts and turnover differ; comparing its Sharpe to other methods without uncertainty or further time periods would overstate evidence. The results do not numerically reproduce the Springer study. The author reports average Sharpes of 3.79/3.58/2.59 in different five-minute tests and a 75% shorter decline duration for forecasting, with lower overall profitability. Those figures remain published references.

The daily aggregation changes both timing and opportunities. Missing prices are preserved instead of interpolated. We correct source normalization leakage and use Engle-Granger rather than ordinary residual ADF. The 20-pair cap, long-short capital convention, stops, and netted turnover costs also differ. Timestamp timezone/adjustment/borrow metadata are incomplete. The 2015 original-price sample is survivor-selected. Thus this is an honest **methodological reproduction and real-data execution attempt**, not a faithful replication of the original five-minute book tables.

Reproduce numerical entries by rerunning the script and reading `reports/reproduction/results.csv`; regenerate the source archive extraction with `scripts/inspect_author_data.py`. The original archive and processed price panels are ignored by Git due to unverified redistribution rights. An independent researcher must obtain the author-linked archive and compare hashes. Check `reports/reproduction/failures.json` before treating every method as executed.
