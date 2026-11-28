"""Download and aggregate free Binance USDT-M bookDepth snapshots (weekly sample).

Raw files are streamed and discarded after aggregation, keeping storage tiny.
"""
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

BASE = "https://data.binance.vision/data/futures/um/daily/bookDepth"
OUT = DATA / "bookdepth"
START = pd.Timestamp("2023-01-01")
END = pd.Timestamp("2026-10-31")
SAMPLE_DAYS = 7


def aggregate_one(symbol: str, date: pd.Timestamp) -> dict:
    pair = f"{symbol}USDT"
    day = date.strftime("%Y-%m-%d")
    name = f"{pair}-bookDepth-{day}.zip"
    url = f"{BASE}/{pair}/{name}"
    record = {"symbol": symbol, "date": date, "status": "missing", "sha256": "", "snapshots": 0}
    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code == 404:
            return record
        response.raise_for_status()
        checksum_response = requests.get(url + ".CHECKSUM", timeout=REQUEST_TIMEOUT)
        checksum_response.raise_for_status()
        expected = checksum_response.text.split()[0].lower()
        actual = hashlib.sha256(response.content).hexdigest()
        if expected != actual:
            raise RuntimeError("checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".csv"))
            frame = pd.read_csv(archive.open(member))
        frame["percentage"] = pd.to_numeric(frame["percentage"], errors="coerce")
        frame["depth"] = pd.to_numeric(frame["depth"], errors="coerce")
        frame["notional"] = pd.to_numeric(frame["notional"], errors="coerce")
        frame = frame.dropna(subset=["percentage", "depth", "notional"])
        wide_depth = frame.pivot_table(index="timestamp", columns="percentage", values="depth", aggfunc="last")
        wide_notional = frame.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
        for band in (1, 2, 3):
            bid_d, ask_d = wide_depth.get(-band), wide_depth.get(band)
            bid_n, ask_n = wide_notional.get(-band), wide_notional.get(band)
            if bid_d is None or ask_d is None or bid_n is None or ask_n is None:
                continue
            record[f"depth_imb_{band}"] = float(((bid_d - ask_d) / (bid_d + ask_d)).replace([np.inf, -np.inf], np.nan).mean())
            record[f"notional_imb_{band}"] = float(((bid_n - ask_n) / (bid_n + ask_n)).replace([np.inf, -np.inf], np.nan).mean())
        record["depth_imb_5"] = float(((wide_depth.get(-5) - wide_depth.get(5)) / (wide_depth.get(-5) + wide_depth.get(5))).replace([np.inf, -np.inf], np.nan).mean()) if -5 in wide_depth and 5 in wide_depth else np.nan
        record["snapshots"] = int(len(wide_depth))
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
    print(f"bookDepth symbols={len(symbols)} weekly_dates={len(dates)} tasks={len(tasks)}", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(aggregate_one, symbol, date) for symbol, date in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Binance bookDepth weekly"):
            records.append(future.result())
    panel = pd.DataFrame(records)
    panel["date"] = pd.to_datetime(panel["date"])
    panel.to_parquet(DATA / "bookdepth_weekly.parquet", index=False, compression="zstd")
    manifest = panel.drop(columns=[c for c in ["depth_imb_1", "depth_imb_2", "depth_imb_3", "depth_imb_5", "notional_imb_1", "notional_imb_2", "notional_imb_3"] if c in panel.columns])
    manifest.to_csv(DATA / "bookdepth_manifest.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "design_meta.json").write_text(json.dumps({
        "symbols": symbols, "sample_days": SAMPLE_DAYS, "start": START.strftime("%Y-%m-%d"),
        "end": END.strftime("%Y-%m-%d"), "raw_files_retained": False,
    }, indent=2), encoding="utf-8")
    print(panel.groupby("status").size().to_string())
    print(f"saved={len(panel)} rows; ok={int((panel.status=='ok').sum())}")


if __name__ == "__main__":
    main()
