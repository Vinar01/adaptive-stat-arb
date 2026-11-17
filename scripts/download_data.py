"""Download a fixed historical window; never overwrite an existing raw snapshot."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

from adaptive_stat_arb.audit import sha256, write_json
from adaptive_stat_arb.data import process_yahoo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", default="yahoo_20261118")
    parser.add_argument("--end", default="2026-01-01", help="Exclusive UTC endpoint YYYY-MM-DD")
    args = parser.parse_args()
    categories = json.loads(Path("configs/universe.json").read_text())
    folder = Path("data/raw") / args.snapshot
    folder.mkdir(parents=True, exist_ok=True)
    start = int(datetime(2008, 1, 1, tzinfo=UTC).timestamp())
    end = int(datetime.fromisoformat(args.end).replace(tzinfo=UTC).timestamp())
    sources = []
    for asset in categories:
        path = folder / f"{asset}.json"
        params = {"period1": start, "period2": end, "interval": "1d", "events": "div,splits"}
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{asset}"
        if not path.exists():
            response = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=40)
            response.raise_for_status()
            body = response.json()
            if body["chart"].get("error") or not body["chart"]["result"]:
                raise ValueError(f"Provider returned no data for {asset}")
            path.write_bytes(response.content)
            path.chmod(0o444)
            time.sleep(.2)
        sources.append({"asset": asset, "url": url, "params": params, "sha256": sha256(path)})
        print(asset, path.stat().st_size, flush=True)
    write_json(folder / "../" / f"{args.snapshot}_download_manifest.json",
               {"downloaded_utc": datetime.now(UTC).isoformat(), "sources": sources})
    output = Path("data/processed") / f"{args.snapshot}.parquet"
    if not output.exists():
        process_yahoo(folder, categories, output)
    print(output)


if __name__ == "__main__":
    main()
