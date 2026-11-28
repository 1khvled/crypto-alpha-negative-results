"""Download and aggregate free Binance USDT-M daily metrics (weekly sample)."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from config import DATA, DOWNLOAD_WORKERS, REQUEST_TIMEOUT

BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
OUT = DATA / "metrics"
START = pd.Timestamp("2022-01-01")
END = pd.Timestamp("2026-10-31")
SAMPLE_DAYS = 7


def aggregate_one(symbol: str, date: pd.Timestamp) -> dict:
    pair = f"{symbol}USDT"
    day = date.strftime("%Y-%m-%d")
    name = f"{pair}-metrics-{day}.zip"
    url = f"{BASE}/{pair}/{name}"
    record = {"symbol": symbol, "date": date, "status": "missing", "sha256": "", "snapshots": 0}
    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code == 404:
            return record
        response.raise_for_status()
        checksum = requests.get(url + ".CHECKSUM", timeout=REQUEST_TIMEOUT)
        checksum.raise_for_status()
        expected = checksum.text.split()[0].lower()
        actual = hashlib.sha256(response.content).hexdigest()
        if expected != actual:
            raise RuntimeError("checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".csv"))
            frame = pd.read_csv(archive.open(member))
        columns = {
            "sum_open_interest_value": "oi_value",
            "sum_toptrader_long_short_ratio": "toptrader_ls",
            "count_long_short_ratio": "account_ls",
            "sum_taker_long_short_vol_ratio": "taker_ls",
        }
        for source, target in columns.items():
            if source not in frame.columns:
                record[target] = np.nan
                continue
            values = pd.to_numeric(frame[source], errors="coerce")
            record[target] = float(values.replace([np.inf, -np.inf], np.nan).mean())
        if not np.isfinite(record.get("oi_value", np.nan)):
            raise RuntimeError("missing open interest value")
        record["snapshots"] = int(len(frame))
        record["status"] = "ok"
        record["sha256"] = actual
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return record


def main() -> None:
    universe = pd.read_csv(DATA / "futures_universe.csv")
    symbols = universe.loc[universe["selected"], "symbol"].tolist()[:20]
    dates = pd.date_range(START, END, freq=f"{SAMPLE_DAYS}D")
    tasks = [(symbol, date) for symbol in symbols for date in dates]
    print(f"metrics symbols={len(symbols)} weekly_dates={len(dates)} tasks={len(tasks)}", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(aggregate_one, symbol, date) for symbol, date in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Binance metrics weekly"):
            records.append(future.result())
    panel = pd.DataFrame(records)
    panel["date"] = pd.to_datetime(panel["date"])
    panel.to_parquet(DATA / "metrics_weekly.parquet", index=False, compression="zstd")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "design_meta.json").write_text(json.dumps({
        "symbols": symbols, "sample_days": SAMPLE_DAYS,
        "start": START.strftime("%Y-%m-%d"), "end": END.strftime("%Y-%m-%d"),
        "raw_files_retained": False,
    }, indent=2), encoding="utf-8")
    print(panel.groupby("status").size().to_string())
    print(f"saved={len(panel)} ok={int((panel.status=='ok').sum())}")


if __name__ == "__main__":
    main()
