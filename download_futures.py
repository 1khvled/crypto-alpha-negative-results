"""Optional free USDT-M perpetual data downloader for funding-carry research."""
from __future__ import annotations

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from config import (
    CDN_BASE, DATA, DOWNLOAD_WORKERS, END_MONTH, MAX_DATA_BYTES, RAW,
    REQUEST_TIMEOUT, START_MONTH, UNIVERSE_CSV,
)

FUTURES_SIZE = 40


def get_zip(url: str) -> bytes | None:
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.content


def probe_symbol(symbol: str) -> dict | None:
    pair = f"{symbol}USDT"
    kline_url = f"{CDN_BASE}/data/futures/um/monthly/klines/{pair}/1d/{pair}-1d-2021-01.zip"
    funding_url = f"{CDN_BASE}/data/futures/um/monthly/fundingRate/{pair}/{pair}-fundingRate-2021-01.zip"
    try:
        kline_bytes = get_zip(kline_url)
        funding_bytes = get_zip(funding_url)
        if kline_bytes is None or funding_bytes is None:
            return None
        with zipfile.ZipFile(io.BytesIO(kline_bytes)) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".csv"))
            klines = pd.read_csv(archive.open(name), header=None)
        with zipfile.ZipFile(io.BytesIO(funding_bytes)) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".csv"))
            funding = pd.read_csv(archive.open(name))
        if len(klines) < 20 or len(funding) < 45:
            return None
        return {
            "symbol": symbol, "pair": pair, "jan2021_perp_days": len(klines),
            "jan2021_perp_quote_usd": float(pd.to_numeric(klines[7]).sum()),
            "jan2021_funding_events": len(funding),
            "jan2021_mean_funding": float(pd.to_numeric(funding["last_funding_rate"]).mean()),
        }
    except Exception:
        return None


def raw_path(kind: str, symbol: str, month: str) -> Path:
    pair = f"{symbol}USDT"
    if kind == "klines":
        return RAW / "futures" / "um" / "klines" / pair / "1d" / f"{pair}-1d-{month}.zip"
    return RAW / "futures" / "um" / "fundingRate" / pair / f"{pair}-fundingRate-{month}.zip"


def download_url(kind: str, symbol: str, month: str) -> str:
    pair = f"{symbol}USDT"
    if kind == "klines":
        return f"{CDN_BASE}/data/futures/um/monthly/klines/{pair}/1d/{pair}-1d-{month}.zip"
    return f"{CDN_BASE}/data/futures/um/monthly/fundingRate/{pair}/{pair}-fundingRate-{month}.zip"


def download_one(kind: str, symbol: str, month: str) -> dict:
    path = raw_path(kind, symbol, month)
    checksum_path = path.with_name(path.name + ".CHECKSUM")
    url = download_url(kind, symbol, month)
    record = {"kind": kind, "symbol": symbol, "month": month, "status": "missing", "bytes": 0, "sha256": "", "error": ""}
    try:
        if not path.exists():
            content = get_zip(url)
            if content is None:
                return record
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".part")
            temp.write_bytes(content)
            temp.replace(path)
        if not checksum_path.exists():
            response = requests.get(url + ".CHECKSUM", timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            checksum_path.write_bytes(response.content)
        expected = checksum_path.read_text(encoding="utf-8").split()[0].lower()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected != actual:
            path.unlink(missing_ok=True)
            checksum_path.unlink(missing_ok=True)
            raise RuntimeError("checksum mismatch")
        record.update(status="ok", bytes=path.stat().st_size, sha256=actual)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return record


def data_bytes() -> int:
    return sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())


def main() -> None:
    selected = pd.read_csv(UNIVERSE_CSV)
    symbols = selected.loc[selected["selected"], "symbol"].tolist()
    print(f"Probing {len(symbols)} historical spot names for Jan-2021 perp/funding data", flush=True)
    probes = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(probe_symbol, symbol) for symbol in symbols]
        for future in as_completed(futures):
            row = future.result()
            if row:
                probes.append(row)
    probe_frame = pd.DataFrame(probes).sort_values("jan2021_perp_quote_usd", ascending=False).reset_index(drop=True)
    if probe_frame.empty:
        raise RuntimeError("No perpetual/funding archives found")
    probe_frame["selected"] = np.arange(len(probe_frame)) < FUTURES_SIZE
    probe_frame.to_csv(DATA / "futures_universe.csv", index=False)
    chosen = probe_frame.loc[probe_frame["selected"], "symbol"].tolist()
    print(probe_frame[["symbol", "jan2021_perp_quote_usd", "jan2021_funding_events", "selected"]].to_string(index=False))
    months = [str(p) for p in pd.period_range(START_MONTH, END_MONTH, freq="M")]
    tasks = [(kind, symbol, month) for kind in ["klines", "fundingRate"] for symbol in chosen for month in months]
    print(f"Downloading {len(tasks)} perpetual/funding monthly files for {len(chosen)} symbols", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [pool.submit(download_one, *task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="USDT-M daily + funding"):
            records.append(future.result())
            if len(records) % 250 == 0 and data_bytes() > MAX_DATA_BYTES:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError("Data storage cap exceeded")
    manifest = pd.DataFrame(records).sort_values(["symbol", "kind", "month"])
    manifest.to_csv(DATA / "futures_download_manifest.csv", index=False)
    print(manifest.groupby(["kind", "status"]).size().to_string())
    print(f"Data directory: {data_bytes()/1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
