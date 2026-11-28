"""Download checksum-verified hourly spot klines from Binance's free archive."""
from __future__ import annotations

import hashlib
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from config import (
    CDN_BASE, DATA, DOWNLOAD_WORKERS, END_MONTH, MAX_DATA_BYTES, RAW,
    REQUEST_TIMEOUT, START_MONTH, UNIVERSE_CSV,
)


def month_range(start: str, end: str) -> list[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def raw_dir(symbol: str) -> Path:
    return RAW / "spot" / "1h" / f"{symbol}USDT"


def download_one(symbol: str, month: str) -> dict:
    pair = f"{symbol}USDT"
    filename = f"{pair}-1h-{month}.zip"
    directory = raw_dir(symbol)
    zip_path = directory / filename
    checksum_path = directory / f"{filename}.CHECKSUM"
    base = f"{CDN_BASE}/data/spot/monthly/klines/{pair}/1h"
    record = {
        "symbol": symbol, "month": month, "status": "missing", "bytes": 0,
        "sha256": "", "rows": 0, "error": "",
    }
    try:
        if not zip_path.exists():
            response = requests.get(f"{base}/{filename}", timeout=REQUEST_TIMEOUT)
            if response.status_code == 404:
                return record
            response.raise_for_status()
            if len(response.content) > 20 * 1024 * 1024:
                raise RuntimeError("monthly kline zip unexpectedly exceeds 20 MiB")
            directory.mkdir(parents=True, exist_ok=True)
            temp = zip_path.with_suffix(".part")
            temp.write_bytes(response.content)
            temp.replace(zip_path)
        if not checksum_path.exists():
            response = requests.get(f"{base}/{filename}.CHECKSUM", timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            checksum_path.write_bytes(response.content)
        expected = checksum_path.read_text(encoding="utf-8").split()[0].lower()
        actual = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        if expected != actual:
            zip_path.unlink(missing_ok=True)
            checksum_path.unlink(missing_ok=True)
            raise RuntimeError(f"checksum mismatch: expected {expected}, got {actual}")
        with zipfile.ZipFile(zip_path) as archive:
            members = [n for n in archive.namelist() if n.endswith(".csv")]
            if len(members) != 1:
                raise RuntimeError(f"expected one CSV member, got {members}")
            lines = sum(1 for _ in archive.open(members[0]))
        record.update(status="ok", bytes=zip_path.stat().st_size, sha256=actual, rows=lines)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return record


def current_data_bytes() -> int:
    return sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())


def main() -> None:
    symbols = pd.read_csv(UNIVERSE_CSV)
    symbols = symbols.loc[symbols["selected"], "symbol"].tolist()
    months = month_range(START_MONTH, END_MONTH)
    tasks = [(symbol, month) for symbol in symbols for month in months]
    print(f"Downloading up to {len(tasks)} monthly archives for {len(symbols)} symbols", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(download_one, symbol, month) for symbol, month in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Binance 1h archive"):
            records.append(future.result())
            if len(records) % 200 == 0 and current_data_bytes() > MAX_DATA_BYTES:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError("Data directory exceeded the configured storage cap")
    manifest = pd.DataFrame(records).sort_values(["symbol", "month"])
    manifest.to_csv(DATA / "download_manifest.csv", index=False)
    summary = manifest.groupby("status").size().to_dict()
    print("Download status:", summary)
    errors = manifest[manifest["status"] != "ok"]
    if len(errors):
        print("Non-OK examples:")
        print(errors.head(20).to_string(index=False))
    print(f"Data bytes: {current_data_bytes() / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
