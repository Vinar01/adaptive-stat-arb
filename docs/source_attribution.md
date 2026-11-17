# Source attribution and access audit

Inspected on 18 November 2026 (Asia/Kolkata). This repository started empty. No CoIntegral source, NIFTY data, C++ screening, pybind11 bindings or prior benchmark was supplied. None is reused or claimed.

## Primary materials

- Sarmento and Horta, *A Machine Learning based Pairs Trading Investment Strategy*, [Springer DOI](https://doi.org/10.1007/978-3-030-47251-1). Official overview and chapter previews accessed. Publication dates are July 2020; the page labels copyright 2021. Subscription-only full book was **not read**.
- Simão Moraes Sarmento, *Enhancing a Pairs Trading strategy with the application of Machine Learning*, MSc dissertation, Técnico Lisboa, September 2019. Public [author-hosted thesis](https://github.com/simaomsarmento/PairsTrading/blob/master/Thesis.pdf) downloaded and inspected, including equations, methodology, implementation, results and limitations. This is not João Nuno Costa dos Santos's later financial-indicator thesis.
- Sarmento and Horta, *Expert Systems with Applications* 158 (2020), 113490, [DOI](https://doi.org/10.1016/j.eswa.2020.113490). [University publication record and abstract](https://researchportal.ulisboa.pt/en/publications/enhancing-a-pairs-trading-strategy-with-the-application-of-machin/) inspected. Institute page advertises a PDF but did not expose an accessible download link in the fetched page; full journal text not claimed read.
- [Author code](https://github.com/simaomsarmento/PairsTrading), commit `0781877c75673ceca3c61704eee9c9dca9d37b6b`. Inspected classes, preprocessing/clustering/fixed-beta notebooks, configuration files and training scripts. The recursive tree has **no LICENSE file**. Public availability is not a reuse license. No source code or thesis is vendored in this repository; methods are independently implemented and cited.
- [Author-linked data](https://www.dropbox.com/sh/0w3vu1eylrfnkch/AABttIlDf64MmVf5CP1Qy-XOa?dl=0). Accessible archive; data rights and upstream vendor metadata must be audited before claiming an unrestricted dataset. Raw/processed data and downloaded training objects are excluded from Git. Never execute downloaded pickle files.

## Method lineage

| Component | Attribution |
|---|---|
| Relative-value, distance pairs | Classical pairs literature; Gatev, Goetzmann and Rouwenhorst (2006), cited by the thesis |
| Engle-Granger, ADF, OU | Established econometrics; not original contributions |
| PCA + OPTICS search restriction, Hurst/half-life/crossing filters, forecasting strategy | Sarmento and Horta; inspected source discrepancies in `original_research_analysis.md` |
| Event profitability labels, convergence/risk classifiers, calibration, expected-value veto, rejected-trade analysis | Independent project extension, built from established statistical and ML techniques; no claim of inventing these techniques |
| Purging, embargo, multiple-testing correction, block bootstrap | Established validation techniques independently implemented here |
| Python research engine, causal checks and audit trail | New implementation in this repository |
| C++/Kalman/CoIntegral | Absent, not claimed |

Library semantics checked against [statsmodels cointegration documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html) and [scikit-learn OPTICS documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.OPTICS.html). Residual ADF p-values do not replace Engle-Granger critical values after estimating the hedge ratio.
