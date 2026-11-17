"""Prediction/economic evaluation and paired calendar-block uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_score, recall_score, roc_auc_score)


def sharpe(returns: np.ndarray, periods: int = 252) -> float:
    r = np.asarray(returns, dtype=float)
    return float(np.sqrt(periods) * r.mean() / r.std(ddof=1)) if len(r) > 1 and r.std(ddof=1) > 0 else np.nan


def trading_metrics(daily: pd.DataFrame, trades: pd.DataFrame,
                    market_returns: pd.Series | None = None) -> dict:
    r = daily.net_return.to_numpy()
    equity = np.r_[1., np.cumprod(1 + r)]
    drawdown = equity / np.maximum.accumulate(equity) - 1
    annual = equity[-1] ** (252 / len(r)) - 1
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    result = {"net_sharpe": sharpe(r), "gross_sharpe": sharpe(daily.gross_return),
              "total_return": equity[-1] - 1, "cagr": annual,
              "annualized_volatility": np.std(r, ddof=1) * np.sqrt(252),
              "max_drawdown": drawdown.min(),
              "sortino": np.sqrt(252) * np.mean(r) / downside if downside > 0 else np.nan,
              "calmar": annual / abs(drawdown.min()) if drawdown.min() < 0 else np.nan,
              "turnover": daily.turnover.sum(), "average_gross": daily.gross_exposure.mean(),
              "maximum_gross": daily.gross_exposure.max(), "average_net": daily.net_exposure.mean(),
              "maximum_asset": daily.max_asset_exposure.max(),
              "transaction_cost": daily.transaction_cost.sum(), "carry_cost": daily.carry_cost.sum(),
              "trades": len(trades), "sessions": len(daily), "market_beta": np.nan}
    if len(trades):
        wins, losses = trades.net_pnl[trades.net_pnl > 0], trades.net_pnl[trades.net_pnl <= 0]
        result.update({"hit_rate": len(wins) / len(trades), "average_win": wins.mean(),
                       "average_loss": losses.mean(), "average_holding_bars": trades.holding_bars.mean(),
                       "profit_factor": wins.sum() / abs(losses.sum()) if losses.sum() < 0 else np.nan})
    if market_returns is not None:
        matched = pd.concat([daily.net_return, market_returns.rename("market")], axis=1).dropna()
        if len(matched) > 2 and matched.market.var() > 0:
            result["market_beta"] = matched.cov().iloc[0, 1] / matched.market.var()
    return result


def prediction_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, dtype=int), np.clip(p, 1e-8, 1 - 1e-8)
    two = len(np.unique(y)) == 2
    return {"n": len(y), "base_rate": float(y.mean()), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, p, labels=[0, 1]),
            "roc_auc": roc_auc_score(y, p) if two else np.nan,
            "pr_auc": average_precision_score(y, p) if two else np.nan,
            "precision": precision_score(y, p >= .5, zero_division=0),
            "recall": recall_score(y, p >= .5, zero_division=0)}


def calibration_buckets(events: pd.DataFrame, column: str = "probability") -> pd.DataFrame:
    x = events.loc[~events.censored].copy()
    x["bucket"] = pd.cut(x[column], np.linspace(0, 1, 6), include_lowest=True)
    return x.groupby("bucket", observed=False).agg(
        n=("success", "size"), predicted=(column, "mean"), observed=("success", "mean"),
        net_payoff=("net_payoff", "mean"), risk=("risk", "mean")).reset_index().assign(
        bucket=lambda d: d.bucket.astype(str))


def paired_block_bootstrap(a: np.ndarray, b: np.ndarray, seed: int = 17,
                           block: int = 20, repetitions: int = 1000) -> dict:
    """Paired circular blocks preserve cross-strategy date alignment; no iid trade bootstrap."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("Strategies must use the same dates")
    rng = np.random.default_rng(seed)
    estimates = []
    mean_differences = []
    for _ in range(repetitions):
        starts = rng.integers(0, len(a), size=int(np.ceil(len(a) / block)))
        ix = ((starts[:, None] + np.arange(block)) % len(a)).ravel()[:len(a)]
        estimates.append(sharpe(a[ix]) - sharpe(b[ix]))
        mean_differences.append(252 * (a[ix] - b[ix]).mean())
    finite = np.asarray(estimates)[np.isfinite(estimates)]
    return {"delta_sharpe": sharpe(a) - sharpe(b),
            "sharpe_ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else [np.nan, np.nan],
            "annual_mean_difference": float(252 * (a - b).mean()),
            "mean_difference_ci95": np.quantile(mean_differences, [.025, .975]).tolist(),
            "block_sessions": block, "repetitions": repetitions, "seed": seed,
            "interpretation": "Exploratory paired CI; not adjusted for configuration selection"}
