"""Download free Binance USDT-M monthly premiumIndexKlines (1d) for frozen perps."""
from __future__ import annotations

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from config import DATA, DOWNLOAD_WORKERS, REQUEST_TIMEOUT

BASE = "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines"
START = "2021-01"
END = "2026-10"


def get_one(symbol: str, month: str) -> dict:
    pair = f"{symbol}USDT"
    filename = f"{pair}-1d-{month}.zip"
    url = f"{BASE}/{pair}/1d/{filename}"
    record = {"symbol": symbol, "month": month, "status": "missing", "rows": 0, "sha256": ""}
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
            frame = pd.read_csv(archive.open(member), header=None, skiprows=1)
        frame = frame.iloc[:, :6]
        frame.columns = ["open_time", "open", "high", "low", "close", "close_time"]
        frame["date"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True).dt.tz_convert(None).dt.normalize()
        for col in ["open", "high", "low", "close"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        record["rows"] = int(len(frame.dropna(subset=["close"])))
        record["data"] = frame[["date", "open", "high", "low", "close"]].dropna(subset=["close"])
        record["status"] = "ok"
        record["sha256"] = actual
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"[:200]
    return record


def main() -> None:
    universe = pd.read_csv(DATA / "futures_universe.csv")
    symbols = universe.loc[universe["selected"], "symbol"].tolist()
    months = [str(p) for p in pd.period_range(START, END, freq="M")]
    tasks = [(symbol, month) for symbol in symbols for month in months]
    print(f"premium symbols={len(symbols)} months={len(months)} tasks={len(tasks)}", flush=True)
    frames, records = [], []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(get_one, symbol, month) for symbol, month in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="premiumIndexKlines 1d"):
            record = future.result()
            if "data" in record:
                frame = record.pop("data")
                frame["symbol"] = record["symbol"]
                frames.append(frame)
            records.append(record)
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"])
    panel.to_parquet(DATA / "premium_daily_panel.parquet", index=False, compression="zstd")
    manifest = pd.DataFrame(records)
    manifest.to_csv(DATA / "premium_download_manifest.csv", index=False)
    print(manifest.groupby("status").size().to_string())
    print(f"saved={len(panel)} rows, ok={int((manifest.status=='ok').sum())}")


if __name__ == "__main__":
    main()
