"""Immutable snapshots, daily total-return proxies, and point-in-time eligibility."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import sha256, write_json


@dataclass
class MarketData:
    close: pd.DataFrame
    volume: pd.DataFrame
    raw_close: pd.DataFrame
    categories: dict[str, str]
    metadata: dict

    def eligible(self, asof: pd.Timestamp, lookback: int, min_dollar_volume: float) -> list[str]:
        past = self.close.loc[:asof].tail(lookback)
        if len(past) < lookback:
            return []
        observed = past.notna().all() & (past > 0).all()
        adv = (self.raw_close.loc[:asof] * self.volume.loc[:asof]).tail(60).mean()
        volume_complete = self.volume.loc[:asof].tail(60).notna().all()
        return sorted(past.columns[observed & volume_complete & (adv >= min_dollar_volume)])


def validate_panel(data: pd.DataFrame) -> None:
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("DatetimeIndex required")
    if not data.index.is_monotonic_increasing or data.index.has_duplicates:
        raise ValueError("Timestamps must be strictly increasing and unique")
    if data.columns.has_duplicates:
        raise ValueError("Duplicate security identifiers")
    values = data.to_numpy(float)
    if np.isinf(values).any() or (values[np.isfinite(values)] <= 0).any():
        raise ValueError("Invalid nonpositive or infinite price")


def process_yahoo(raw_dir: Path, categories: dict[str, str], output: Path) -> dict:
    rows, sources, actions = [], [], []
    for file in sorted(raw_dir.glob("*.json")):
        response = json.loads(file.read_text())
        result = response["chart"]["result"][0]
        symbol = result["meta"]["symbol"]
        quotes = result["indicators"]["quote"][0]
        adj = result["indicators"]["adjclose"][0]["adjclose"]
        # Daily chart timestamps are session-related instants; canonical date in exchange timezone.
        index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(
            result["meta"].get("exchangeTimezoneName", "America/New_York")).tz_localize(None).normalize()
        frame = pd.DataFrame({"date": index, "asset": symbol, "close": adj,
                              "raw_close": quotes["close"], "open": quotes["open"],
                              "volume": quotes["volume"]})
        if frame.date.duplicated().any():
            raise ValueError(f"Duplicate sessions in {symbol}")
        rows.append(frame)
        sources.append({"file": str(file), "sha256": sha256(file), "asset": symbol,
                        "first": str(index.min()), "last": str(index.max()), "rows": len(frame),
                        "missing_close": int(frame.close.isna().sum()),
                        "exchange": result["meta"].get("exchangeName")})
        actions.append({"asset": symbol, "events": result.get("events", {})})
    panel = pd.concat(rows).sort_values(["date", "asset"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite versioned dataset {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(output, index=False)
    metadata = {"source": "Yahoo Finance chart API", "dataset_sha256": sha256(output),
                "assets": sources, "categories": categories,
                "execution": "next observed session adjusted close; total-return unit proxy",
                "limitations": ["Retrospectively specified ETF universe; survivorship bias",
                    "Not point-in-time vendor vintages; adjustments may be revised",
                    "Adjusted closes are accounting units, not exchange-tradable quotes",
                    "Actual borrow availability and historical bid-ask spreads unavailable"],
                "missing_policy": "No interpolation, forward fill or backward fill",
                "adjustments": "Vendor adjusted close includes distributions and splits; raw close is split-adjusted",
                "universe_policy": "Historical observation and trailing liquidity eligibility within stated survivor universe"}
    write_json(output.with_suffix(".metadata.json"), metadata)
    write_json(output.with_suffix(".actions.json"), actions)
    return metadata


def load_market(path: str | Path) -> MarketData:
    path = Path(path)
    frame = pd.read_parquet(path)
    metadata = json.loads(path.with_suffix(".metadata.json").read_text())
    if metadata["dataset_sha256"] != sha256(path):
        raise ValueError("Dataset checksum changed")
    if frame.duplicated(["date", "asset"]).any():
        raise ValueError("Duplicate asset-session observations")
    panels = [frame.pivot(index="date", columns="asset", values=c).sort_index()
              for c in ("close", "volume", "raw_close")]
    validate_panel(panels[0])
    validate_panel(panels[2])
    return MarketData(*panels, metadata["categories"], metadata)
