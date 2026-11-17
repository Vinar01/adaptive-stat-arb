# Original research analysis

## What was actually inspected

Read the author's September 2019 MSc thesis (including methodological chapters, implementation, results and appendices), public code at commit `0781877c75673ceca3c61704eee9c9dca9d37b6b`, and Springer overview/chapter preview. The full subscription book and full journal article were not available through the retrieved pages. The journal abstract and institutional bibliographic record were checked. See [source attribution](source_attribution.md) for direct links and access boundaries. Thesis archive SHA256: `c10fdd86493f86bd5f6edcedd71b014cf180b1494af6e3f40808f8a04e5203ae`.

The original dataset is a January-2019-selected universe of 208 commodity-linked ETFs, with experiments on subsets during 2009-2018. The author's own thesis explicitly acknowledges survivorship bias (printed pp.43-44). Public raw Excel files contain 71 and 60 price columns, respectively, not proof that all 208 are present or tradeable throughout. These include leveraged/inverse instruments; their existence does not justify assuming easy borrow.

## Relative value and conventional pairs trading

Relative-value trading expresses a view on one security compared with another, instead of requiring an estimate of either asset's absolute intrinsic value. A divergence is a trading opportunity only if it subsequently narrows enough to cover the costs and risks of both legs. Two offsetting positions do not make a trade riskless.

For a price-level relationship, fit on the formation window:

\[P_{A,t}=\alpha+\beta P_{B,t}+u_t,\quad s_t=P_{A,t}-\beta P_{B,t}.\]

One long unit of A and short beta units of B produces cash P&L proportional to the change in this level spread. The intercept is absorbed by the spread's historical mean. In a log relationship,

\[\log P_{A,t}=\alpha+\beta\log P_{B,t}+u_t,\]

beta describes relative percentage moves. Dollar weights proportional to `(1,-beta)` locally hedge log-spread movements. Holding fixed shares after entry gives an exact cash P&L that only approximates a fixed log-spread exposure as prices move. A level beta is a share hedge ratio; a log beta is not. Neither establishes beta neutrality or dollar neutrality.

### Distance, correlation and cointegration

A classical distance baseline normalizes each historical price by its first formation value, \(\tilde P_{i,t}=P_{i,t}/P_{i,0}\), then ranks pairs by \(D_{ij}=\sum_t(\tilde P_{i,t}-\tilde P_{j,t})^2\). Close paths can arise by coincidence; normalization and ranking must use formation observations only.

Correlation \(\rho_{ij}=\operatorname{Cov}(r_i,r_j)/(\sigma_i\sigma_j)\) measures contemporaneous return comovement. It does not say that a price difference has a stable long-run equilibrium. Cointegration requires integrated components with a stationary linear combination. In Engle-Granger, estimate the relationship and test residual unit roots using the **cointegration residual distribution**, not the ordinary ADF distribution as if the residual series were externally given.

The ADF regression is \(\Delta u_t=c+\gamma u_{t-1}+\sum_{j=1}^{p}\phi_j\Delta u_{t-j}+\epsilon_t\). Its null is a unit root. Rejecting it is evidence conditional on the specification, sample, lag order and critical values, not a guarantee of profitable future mean reversion. Formation tests are often weak under breaks. Searching many candidate pairs, directions and specifications adds multiplicity.

## PCA and OPTICS: a material thesis/code discrepancy

Thesis §3.3 (printed pp.17-18) first forms **simple returns**, \(r_{i,t}=(P_{i,t}-P_{i,t-1})/P_{i,t-1}\), then describes standardization per security, \(Y_{t,i}=(r_{i,t}-\bar r_i)/\sigma_i\). With time rows and asset columns, \(Y=U\Sigma V^\top\); columns of V are directions in asset space. The covariance/correlation identity includes the appropriate sample-size normalization. The prose's discussion of a resulting security-by-k representation is dimensionally less precise than the executable implementation.

**Verified executable path:** `class_DataProcessor.get_return_series` computes `pct_change()` and drops the first row. The clustering notebook passes these raw returns to `class_SeriesAnalyser.apply_PCA`. That method fits PCA to the time-by-asset return matrix, takes `components_.T` (asset-by-k component loadings), and **then standardizes each loading column across assets**. It does not standardize asset returns before PCA. The fitted scores `PCA.transform(returns)` are not what it clusters.

This project implements both representations explicitly in `discovery.cluster_assets`:

1. `author_code`: PCA on unscaled returns, followed by standardized loadings, matching the inspected code path.
2. `standardized_returns`: standardize each asset's formation returns before PCA, then standardize loadings, an explicitly identified thesis-aligned variant used in the main extension.

The leading components capture the strongest common return directions. Removing lower components can suppress idiosyncratic noise and reduce dimensionality for density estimation. It can also remove a low-variance but economically important relationship. Component sign flips do not change Euclidean distances when applied consistently; instability or rotations near equal eigenvalues can change the standardized representation and clusters across windows. Explained variance is descriptive, not evidence of better trading.

OPTICS orders security points by density reachability. For min_samples m, the core distance is the distance to the m-th neighbor; the reachability from a core point o to p is \(\max\{\operatorname{core}_m(o),d(o,p)\}\). Xi extraction identifies sufficiently steep boundaries in the ordering. Noise points labeled -1 are excluded. Candidate pairs are all unordered combinations **within the same non-noise cluster**, not pairs of clusters or pairs of principal components.

The inspected clustering notebook uses five components and min_samples=3. The helper's default max_eps is 2, xi=.05, Euclidean distance and xi extraction. The thesis explores varying components and density parameters. OPTICS is not parameter-free; min_samples, max_eps, xi, feature scaling and representation all matter. Compared with DBSCAN, OPTICS provides a density ordering that can help identify clusters across varying densities, but does not ensure economic homogeneity.

## Statistical screening and mean reversion

Thesis §3.5 proposes four filters: cointegration; Hurst below .5; half-life between one day and one year; and at least twelve mean crossings per year. It tests both dependent-variable choices and keeps the more favorable test statistic. That orientation search creates additional selection risk.

**Code discrepancy:** `check_properties` tests individual prices with ADF, fits OLS with an intercept in both directions, and applies ordinary `adfuller` to `Y-beta*X`. The statsmodels `coint` path is commented out. The half-life and Hurst diagnostics use the **price-level residual spread**, not returns. The notebook passes a 2,500-point ADF subsample; half-life remains computed on full-resolution spread observations. One inspected notebook passes p=.01 for exhaustive/category screening but p=.10 for OPTICS; saved artifact names include other p thresholds and seeds. Consequently one cannot infer a uniform published run specification from a single current notebook.

The independent extension uses one prespecified alphabetical orientation, the statsmodels Engle-Granger test, consistent eligibility across discovery methods, an ordinary residual ADF **diagnostic only**, and explicit BH/BY sensitivity. These changes deliberately prevent a claim of exact numerical replication.

For an OU process,

\[ds_t=\kappa(\theta-s_t)dt+\sigma\,dW_t,\qquad t_{1/2}=\log 2/\kappa.\]

In discrete time, \(s_{t+1}=a+\rho s_t+\epsilon_{t+1}\), \(\kappa=-\log\rho\) for a one-bar interval, \(\theta=a/(1-\rho)\), and \(\sigma_{OU}=\sigma_\epsilon\sqrt{2\kappa/(1-\rho^2)}\). Only `0<rho<1` supports this non-oscillatory OU mapping. The author's Euler approximation regresses differences on lagged levels and uses \(-\log2/(\rho-1)\). Both estimates become unstable when rho approaches one; a point estimate is not a reliable holding-time guarantee.

The Hurst diagnostic estimates a scaling slope of lagged-increment dispersion, \(\operatorname{sd}(s_{t+\tau}-s_t)\propto\tau^H\). Finite-sample estimates depend strongly on lag ranges, trends, noise and breaks. H<.5 is not a stationarity test, a trading guarantee, or a replacement for false-discovery control. Mean-crossing counts are historical opportunities, not market liquidity or a forecast of future fills.

## Fixed-threshold strategy and normalization

Thesis Table 5.3 (printed p.48, visually checked) enters at mean ±2 formation standard deviations and exits at the formation mean. The thesis says the mean and standard deviation come from the entire **formation** period. No generic stop/20-day timeout is part of that table.

The current author `threshold_strategy` instead computes the mean and standard deviation from the full `y-beta*x` passed to it. `apply_trading_strategy(test_mode=True)` passes test series. Therefore this path includes future test observations in normalization. It also shifts position instructions by one observation. That shift does **not** repair the full-segment normalization leak.

Our z-score is \(z_t=(s_t-\mu_F)/\sigma_F\), with fixed formation statistics. Daily orders fill at the subsequent observed close. The main extension adds a prespecified directional stop and finite horizon; the reproduction configuration uses a very distant stop and year-long horizon to approximate the source threshold rule. Calendar-end liquidation and account capital conventions are disclosed separately.

## Forecasting-based trading, ARMA, LSTM and encoder-decoder

Thesis §4.2 forecasts spread levels, calculates \(\Delta_{t+1}=(\hat s_{t+1}-s_t)/s_t\), and enters on sufficiently large positive/negative predicted percentage changes. Positive and negative historical changes are treated separately; decile/quintile thresholds are compared in validation. A position remains open while forecast direction persists. This is a different entry mechanism from a z-score veto. Division by a signed or near-zero spread is an important numerical and economic limitation.

An ARMA(p,q) model has

\[s_t=c+\sum_{i=1}^{p}\phi_i s_{t-i}+\epsilon_t+\sum_{j=1}^{q}\theta_j\epsilon_{t-j}.\]

AR terms describe dependence on past spread values; MA terms describe dependence on past forecast innovations. Forecasts must use parameters estimated on historical data and causal filtering. A strong persistence forecast \(\hat s_{t+1}=s_t\) is essential: accurate levels alone can conceal useless predicted changes.

An LSTM computes input, forget and output gates from current input and previous hidden state. With gates \(i_t,f_t,o_t\), candidate \(g_t\), memory is \(c_t=f_t\odot c_{t-1}+i_t\odot g_t\), and \(h_t=o_t\odot\tanh(c_t)\). An output head maps hidden state to the next spread. An encoder-decoder compresses a past sequence into a state, then rolls a separate recurrent decoder through several forecast steps. Training targets and scaling must stay within the historical training window. Multi-step labels must also be purged at cutoffs.

The public training script uses a 24-observation input, one 50-unit LSTM layer, 500 epochs, batch size 512 and RMSprop in TensorFlow 1/Keras. Encoder-decoder scripts also exist. Their Google Drive paths and serialized model artifacts are not directly portable. This project uses compact PyTorch baselines, not claims of reproducing those exact neural training runs.

## Costs, evaluation and why fewer declining days can mean less profit

Thesis Table 5.4 (printed p.52, visually checked) specifies 8bp commission, 20bp market impact and 1% annual stock rental. The figures/code mix per-position and per-leg conventions; `add_transaction_costs` uses a 28bp combined charge and 252-day rental convention. Our stressed source-cost scenario charges 28bp **per side of net executed asset notional**, and borrow ACT/365. These are not asserted equivalent to every source accounting path.

The publisher reports average portfolio Sharpes of 3.79 versus 3.58 and 2.59, and a roughly 75% reduction in portfolio-decline duration from the forecasting approach. These are **published references only**. They are not our achieved or expected values.

Thesis §6.3.3 reports neural forecasts failed to beat persistence in its test period; ARMA was more robust. §6.3.4 explains that the forecasting strategy's shorter decline duration coincided with lower profitability and Sharpe. Waiting for predicted reversals can miss profitable excursions, reduce time invested, increase churn, or exit too early. The long training period also changes which ETFs survive eligibility and the relationships fitted. The authors explicitly investigate that formation-length confound. Better drawdown duration is not automatically better drawdown magnitude, wealth, or risk-adjusted performance.

Limitations motivating this extension are survival selection, preprocessing/interpolation, uncertain execution conventions, formation/calibration overlap risk, ordinary residual ADF p-values, specification searches, few independent evaluation periods, dependent pairs, and forecast-level accuracy disconnected from net economic payoff. Our main question is whether a calibrated, causal **decision not to trade** adds value after the opportunity cost of rejected winners. The answer must come from saved out-of-sample outcomes and uncertainty, not the presence of complex models.
