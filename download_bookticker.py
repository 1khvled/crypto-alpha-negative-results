"""Stream Binance USDT-M bookTicker daily files (biweekly sample, 10 symbols).

Raw files are never stored; only sampled daily features are kept.
"""
from __future__ import annotations

import csv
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

BASE = "https://data.binance.vision/data/futures/um/daily/bookTicker"
START = pd.Timestamp("2023-05-01")
END = pd.Timestamp("2026-10-31")
SAMPLE_DAYS = 14
EVERY_N_EVENTS = 1000


def aggregate_one(symbol: str, date: pd.Timestamp) -> dict:
    pair = f"{symbol}USDT"
    day = date.strftime("%Y-%m-%d")
    name = f"{pair}-bookTicker-{day}.zip"
    url = f"{BASE}/{pair}/{name}"
    record = {"symbol": symbol, "date": date, "status": "missing", "sha256": "", "samples": 0}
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
        queue, spread, micro, qratio = [], [], [], []
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".csv"))
            with archive.open(member) as handle:
                text = io.TextIOWrapper(handle, encoding="utf-8")
                reader = csv.reader(text)
                next(reader, None)
                for index, row in enumerate(reader):
                    if len(row) < 6 or index % EVERY_N_EVENTS:
                        continue
                    bid_px, bid_qty, ask_px, ask_qty = map(float, row[1:5])
                    mid = (bid_px + ask_px) / 2.0
                    if mid <= 0 or ask_px <= bid_px or bid_qty + ask_qty <= 0:
                        continue
                    queue.append((bid_qty - ask_qty) / (bid_qty + ask_qty))
                    spread.append((ask_px - bid_px) / mid * 10_000.0)
                    micro.append(((bid_px * ask_qty + ask_px * bid_qty) / (bid_qty + ask_qty) - mid) / mid * 10_000.0)
                    qratio.append(np.log(bid_qty / ask_qty))
                    if len(queue) >= 50:
                        break
        if not queue:
            raise RuntimeError("no valid sampled quotes")
        record.update({
            "status": "ok", "sha256": actual, "samples": len(queue),
            "queue_imbalance": float(np.mean(queue)),
            "spread_bps": float(np.mean(spread)),
            "microprice_bps": float(np.mean(micro)),
            "log_qty_ratio": float(np.mean(qratio)),
        })
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return record


def main() -> None:
    universe = pd.read_csv(DATA / "futures_universe.csv")
    symbols = universe.loc[universe["selected"], "symbol"].tolist()[:10]
    dates = pd.date_range(START, END, freq=f"{SAMPLE_DAYS}D")
    tasks = [(symbol, date) for symbol in symbols for date in dates]
    print(f"bookTicker symbols={len(symbols)} dates={len(dates)} tasks={len(tasks)}", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(aggregate_one, symbol, date) for symbol, date in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="bookTicker biweekly"):
            records.append(future.result())
    panel = pd.DataFrame(records)
    panel["date"] = pd.to_datetime(panel["date"])
    panel.to_parquet(DATA / "bookticker_biweekly.parquet", index=False, compression="zstd")
    print(panel.groupby("status").size().to_string())
    print(f"saved={len(panel)} ok={int((panel.status=='ok').sum())}")


if __name__ == "__main__":
    main()
