"""Formation-only pair discovery with explicit econometric and clustering choices."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import OPTICS
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, coint


def ou_diagnostics(spread: np.ndarray) -> dict[str, float]:
    """Discrete AR(1) mapping to OU; oscillatory/explosive fits have no OU half-life."""
    x = np.asarray(spread, dtype=float)
    a, rho = np.linalg.lstsq(np.column_stack([np.ones(len(x) - 1), x[:-1]]),
                             x[1:], rcond=None)[0]
    errors = x[1:] - a - rho * x[:-1]
    kappa = -np.log(rho) if 0 < rho < 1 else np.nan
    half_life = np.log(2) / kappa if np.isfinite(kappa) else np.inf
    return {"rho": float(rho), "kappa": float(kappa), "half_life": float(half_life),
            "ou_mean": float(a / (1 - rho)) if rho != 1 else np.nan,
            "innovation_std": float(np.std(errors, ddof=1)),
            "ou_sigma": float(np.std(errors, ddof=1) * np.sqrt(2 * kappa / (1 - rho**2)))
            if np.isfinite(kappa) else np.nan,
            "half_life_euler": float(-np.log(2) / (rho - 1)) if rho < 1 else np.inf}


def hurst_diagnostic(x: np.ndarray) -> float:
    """Log-increment dispersion slope; finite-sample descriptive diagnostic only."""
    lags = np.arange(2, min(21, len(x) // 3))
    dispersion = np.array([np.std(x[k:] - x[:-k], ddof=1) for k in lags])
    good = dispersion > 0
    return float(np.polyfit(np.log(lags[good]), np.log(dispersion[good]), 1)[0]) \
        if good.sum() >= 3 else np.nan


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    beta: float
    intercept: float
    mean: float
    std: float
    half_life: float
    rho: float
    innovation_std: float
    coint_p: float
    residual_adf_p: float
    hurst: float
    crossings: int
    formation_end: str
    formulation: str = "log"

    @property
    def pair_id(self) -> str:
        return f"{self.a}__{self.b}"

    def spread(self, prices: pd.DataFrame) -> pd.Series:
        values = prices[[self.a, self.b]]
        values = np.log(values) if self.formulation == "log" else values
        return values[self.a] - self.beta * values[self.b]


def fit_pair(prices: pd.DataFrame, a: str, b: str, formulation: str = "log",
             test_lag: int = 1) -> Pair:
    values = prices[[a, b]].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Pair fitting requires positive, complete formation prices")
    if len(values) < 40:
        raise ValueError("At least 40 formation observations required")
    y, x = (np.log(values) if formulation == "log" else values).T
    if min(np.std(x), np.std(y)) < 1e-10:
        raise ValueError("Constant price series")
    intercept, beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    s = y - beta * x
    if np.std(s) < 1e-10:
        raise ValueError("Numerically identical assets are not distinct opportunities")
    p = coint(y, x, trend="c", maxlag=test_lag, autolag=None)[1]
    adf = adfuller(s, maxlag=test_lag, autolag=None, result_object=False)[1]
    ou = ou_diagnostics(s)
    crosses = int(np.sum(np.diff(np.sign(s - s.mean())) != 0))
    return Pair(a, b, float(beta), float(intercept), float(s.mean()),
                float(s.std(ddof=1)), ou["half_life"], ou["rho"], ou["innovation_std"],
                float(p), float(adf), hurst_diagnostic(s), crosses,
                str(prices.index[-1]), formulation)


def cluster_assets(prices: pd.DataFrame, cfg: dict) -> tuple[pd.Series, dict]:
    returns = prices.pct_change(fill_method=None).iloc[1:]
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Clustering input contains missing observations")
    # Author code: PCA.fit(raw returns), then standardized columns of components_.T.
    # Thesis-aligned variant: standardize each asset's returns before PCA.
    inputs = returns.to_numpy()
    if cfg.get("pca_representation", "standardized_returns") == "standardized_returns":
        inputs = StandardScaler().fit_transform(inputs)
    elif cfg["pca_representation"] != "author_code":
        raise ValueError("Unknown PCA representation")
    k = min(cfg.get("n_components", 5), min(inputs.shape))
    pca = PCA(n_components=k, svd_solver="full").fit(inputs)
    embedding = StandardScaler().fit_transform(pca.components_.T)
    model = OPTICS(min_samples=min(cfg.get("min_samples", 3), len(prices.columns)),
                   max_eps=cfg.get("max_eps", 2.0), xi=cfg.get("xi", 0.05),
                   metric="euclidean", cluster_method="xi", n_jobs=1).fit(embedding)
    labels = pd.Series(model.labels_, index=prices.columns, name="cluster")
    return labels, {"assets": list(prices.columns), "embedding": embedding.tolist(),
                    "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                    "labels": model.labels_.tolist(), "ordering": model.ordering_.tolist(),
                    "reachability": model.reachability_.tolist()}


def candidate_pairs(prices: pd.DataFrame, method: str, categories: dict[str, str],
                    cfg: dict) -> tuple[list[tuple[str, str]], dict]:
    names = sorted(prices.columns)
    pairs = list(combinations(names, 2))
    diagnostics: dict = {}
    if method == "sector":
        pairs = [(a, b) for a, b in pairs if categories.get(a) is not None
                 and categories.get(a) == categories.get(b)]
    elif method == "optics":
        if len(names) < 3:
            return [], {"reason": "fewer than three assets"}
        labels, diagnostics = cluster_assets(prices[names], cfg)
        pairs = [(a, b) for a, b in pairs if labels[a] >= 0 and labels[a] == labels[b]]
    elif method == "distance":
        normalized = prices / prices.iloc[0]
        pairs.sort(key=lambda p: float(np.mean((normalized[p[0]] - normalized[p[1]]) ** 2)))
        pairs = pairs[:cfg.get("preselect_pairs", 100)]
    elif method == "correlation":
        corr = prices.pct_change(fill_method=None).iloc[1:].corr()
        pairs.sort(key=lambda p: -corr.loc[p[0], p[1]])
        pairs = pairs[:cfg.get("preselect_pairs", 100)]
    elif method != "exhaustive":
        raise ValueError(f"Unknown method: {method}")
    return pairs, diagnostics


def discover(prices: pd.DataFrame, asof: pd.Timestamp, method: str,
             categories: dict[str, str], cfg: dict,
             eligible: list[str] | None = None) -> tuple[list[Pair], pd.DataFrame, dict]:
    """Never inspects rows after asof, including for missingness/universe screening."""
    started = perf_counter()
    formation = prices.loc[:asof].tail(cfg.get("formation_bars", 504))
    if eligible is not None:
        formation = formation[[c for c in eligible if c in formation]]
    formation = formation.loc[:, formation.notna().all() & (formation > 0).all()]
    formation = formation.loc[:, formation.pct_change(fill_method=None).std() > 1e-8]
    pairs, diagnostic = candidate_pairs(formation, method, categories, cfg)
    rows, fits = [], []
    for a, b in pairs:
        try:
            p = fit_pair(formation, a, b, cfg.get("formulation", "log"), cfg.get("test_lag", 1))
            # Prespecified alphabetical orientation: one hypothesis per unordered pair.
            fits.append(p)
            rows.append({**asdict(p), "status": "ok"})
        except (ValueError, np.linalg.LinAlgError) as error:
            fits.append(None)
            rows.append({"a": a, "b": b, "coint_p": 1.0, "status": str(error)})
    table = pd.DataFrame(rows)
    selected = []
    if len(table):
        method_fdr = cfg.get("multiple_testing", "none")
        adjusted = (multipletests(table.coint_p, method=method_fdr)[1]
                    if method_fdr != "none" else table.coint_p.to_numpy())
        table["adjusted_p"] = adjusted
        table["selected"] = False
        for i, p in enumerate(fits):
            if p is not None and (p.beta > 0 and adjusted[i] <= cfg.get("coint_alpha", .05)
                    and cfg.get("min_half_life", 2) <= p.half_life <= cfg.get("max_half_life", 126)
                    and p.crossings >= cfg.get("min_crossings", 4)
                    and (not cfg.get("filter_hurst", False) or p.hurst < .5)):
                table.loc[i, "selected"] = True
                selected.append(p)
        selected.sort(key=lambda p: (p.coint_p, p.a, p.b))
    diagnostic.update({"method": method, "formation_end": str(asof),
                       "assets": list(formation.columns), "candidate_pairs": len(pairs),
                       "statistical_tests": len(pairs), "eligible_pairs": len(selected),
                       "runtime_seconds": perf_counter() - started,
                       "formation_rows": len(formation)})
    return selected, table, diagnostic
