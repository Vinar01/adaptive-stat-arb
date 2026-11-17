"""Read plain OOXML from the public archive. Never deserialize third-party Python objects.

Streaming extraction preserves missing observations and original timestamps; daily
values are the last *row* in a session, not last nonmissing observation per asset.
"""
from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_stat_arb.audit import sha256, write_json

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def xlsx_rows(blob: bytes):
    with zipfile.ZipFile(io.BytesIO(blob)) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            with book.open("xl/sharedStrings.xml") as stream:
                for _, item in ET.iterparse(stream, events=("end",)):
                    if item.tag == NS + "si":
                        strings.append("".join(item.itertext()))
                        item.clear()
        with book.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag != NS + "row":
                    continue
                cells = {}
                for cell in row:
                    ref = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                    index = 0
                    for char in ref:
                        index = index * 26 + ord(char) - 64
                    value = cell.find(NS + "v")
                    if value is not None:
                        text = value.text
                        cells[index - 1] = strings[int(text)] if cell.attrib.get("t") == "s" else text
                yield cells
                row.clear()


def main() -> None:
    archive = Path("data/raw/author_etfs.zip")
    details = {"archive_sha256": sha256(archive), "source": "Author Dropbox README link",
               "rights": "Unspecified; local research inspection only, no redistribution",
               "pickles_loaded": False, "files": []}
    with zipfile.ZipFile(archive) as outer:
        listing = [{"path": x.filename, "bytes": x.file_size} for x in outer.infolist()]
        write_json("data/metadata/author_archive_inventory.json", listing)
        categories = {}
        rows = xlsx_rows(outer.read("commodity_ETFs_long_updated.xlsx"))
        header = next(rows)
        for row in rows:
            if row.get(1) and row.get(0):
                categories[row[1].strip()] = row[0].strip()
        write_json("data/metadata/author_categories.json", {"header": header, "categories": categories})
        for name in ("intraday_etfs.xlsx", "intraday_etfs_2014_2019.xlsx"):
            dest = Path("data/processed") / name.replace(".xlsx", ".parquet")
            if dest.exists():
                frame = pd.read_parquet(dest)
                frame.index = frame.index.round("s")
                detail = {"file": name, "rows": len(frame), "assets": len(frame.columns),
                          "first": str(frame.index.min()), "last": str(frame.index.max()),
                          "missing_values": int(frame.isna().sum().sum()),
                          "output_sha256": sha256(dest), "cached": True}
                details["files"].append(detail)
                print("Already processed", dest, flush=True)
                continue
            rows = xlsx_rows(outer.read(name))
            names = next(rows)
            width = max(names) + 1
            records, dates = [], []
            invalid_timestamp_rows = 0
            for row in rows:
                if 0 not in row:
                    continue
                try:
                    timestamp = float(row[0])
                except ValueError:
                    invalid_timestamp_rows += 1
                    continue
                dates.append(timestamp)
                values = []
                for k in range(1, width):
                    try:
                        values.append(float(row.get(k, "nan")))
                    except ValueError:
                        values.append(np.nan)
                records.append(values)
            index = pd.to_datetime(np.asarray(dates, dtype=float), unit="D", origin="1899-12-30").round("s")
            frame = pd.DataFrame(records, index=index, columns=[names[k] for k in range(1, width)])
            frame.index.name = "timestamp_original_timezone_unknown"
            frame.to_parquet(dest)
            daily = frame.groupby(frame.index.normalize()).tail(1).copy()
            daily.index = daily.index.normalize()
            daily.to_parquet(dest.with_name(dest.stem + "_daily.parquet"))
            detail = {"file": name, "rows": len(frame), "assets": len(frame.columns),
                      "first": str(frame.index.min()), "last": str(frame.index.max()),
                      "missing_values": int(frame.isna().sum().sum()),
                      "duplicate_timestamps": int(frame.index.duplicated().sum()),
                      "nonpositive": int((frame <= 0).sum().sum()),
                      "intraday_times": sorted(set(frame.index.strftime("%H:%M"))),
                      "output_sha256": sha256(dest), "daily_rows": len(daily),
                      "invalid_timestamp_rows": invalid_timestamp_rows}
            details["files"].append(detail)
            print(json.dumps(detail), flush=True)
    write_json("data/metadata/author_data_audit.json", details)


if __name__ == "__main__":
    main()
