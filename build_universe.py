"""Enumerate and freeze a Jan-2021 mid-cap-like USDT universe from Binance data.

Selection uses December 2020 hourly klines only. Assets that failed or delisted
later remain eligible if they passed at the selection date.
"""
from __future__ import annotations

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import requests

from config import (
    CDN_BASE, DATA, LISTING_WORKERS, LEVERAGED_SUFFIXES, MANIFEST,
    MEGA_CAP_EXCLUDE, REQUEST_TIMEOUT, S3_BASE, STABLE_OR_FIAT_EXCLUDE,
    UNIVERSE_CSV, UNIVERSE_SIZE, WRAPPED_EXCLUDE,
)

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "crypto-alpha-research/1.0"})


def list_historical_symbols() -> list[str]:
    """Page through CommonPrefixes in the public S3 bucket."""
    endpoint = S3_BASE
    prefix = "data/spot/monthly/klines/"
    params = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": "1000"}
    token = None
    symbols: list[str] = []
    pages = 0
    while True:
        query = dict(params)
        if token:
            query["continuation-token"] = token
        response = SESSION.get(endpoint, params=query, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for node in root.findall("s3:CommonPrefixes/s3:Prefix", ns):
            symbol = node.text[len(prefix):].rstrip("/")
            if symbol.endswith("USDT") and symbol != "USDTUSDT":
                symbols.append(symbol[:-4])
        pages += 1
        token_node = root.find("s3:NextContinuationToken", ns)
        token = token_node.text if token_node is not None else None
        if not token:
            break
    out = sorted(set(symbols))
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "archive_usdt_symbols.json").write_text(
        json.dumps({"pages": pages, "symbols": out}, indent=2), encoding="utf-8"
    )
    return out


def probe_dec_2020(symbol: str) -> dict | None:
    pair = f"{symbol}USDT"
    name = f"{pair}-1h-2020-12.zip"
    url = f"{CDN_BASE}/data/spot/monthly/klines/{pair}/1h/{name}"
    try:
        response = SESSION.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            return None
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            csv_name = next(n for n in archive.namelist() if n.endswith(".csv"))
            with archive.open(csv_name) as handle:
                frame = pd.read_csv(handle, header=None, names=KLINE_COLUMNS, usecols=range(8))
    except Exception:
        return None
    if len(frame) < 480 or frame["quote_volume"].isna().all():
        return None
    # Spot timestamps are microseconds from 2025; these are 2020 milliseconds.
    times = frame["open_time"].astype("int64")
    frame["timestamp"] = pd.to_datetime(times, unit="us" if times.iloc[0] > 10**14 else "ms", utc=True)
    first = frame["timestamp"].min()
    last = frame["timestamp"].max()
    median_qv = float(frame["quote_volume"].median())
    total_qv = float(frame["quote_volume"].sum())
    if first > pd.Timestamp("2020-12-10", tz="UTC") or median_qv < 50_000:
        return None
    return {
        "symbol": symbol,
        "pair": pair,
        "dec2020_first": first.isoformat(),
        "dec2020_last": last.isoformat(),
        "dec2020_bars": int(len(frame)),
        "dec2020_median_hourly_quote_usd": median_qv,
        "dec2020_quote_usd": total_qv,
        "dec2020_median_close": float(frame["close"].median()),
    }


def main() -> None:
    symbols = list_historical_symbols()
    excluded = MEGA_CAP_EXCLUDE | STABLE_OR_FIAT_EXCLUDE | WRAPPED_EXCLUDE
    candidates = [
        s for s in symbols
        if s not in excluded and not s.endswith(LEVERAGED_SUFFIXES)
    ]
    print(f"Historical archive USDT symbols: {len(symbols)}; after exclusions: {len(candidates)}", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=LISTING_WORKERS) as pool:
        futures = {pool.submit(probe_dec_2020, symbol): symbol for symbol in candidates}
        for future in as_completed(futures):
            row = future.result()
            if row:
                rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No Dec-2020 candidates passed; check network or liquidity threshold")
    frame = frame.sort_values("dec2020_median_hourly_quote_usd", ascending=False).reset_index(drop=True)
    frame["dec2020_liquidity_rank"] = np.arange(1, len(frame) + 1)
    frame["selected"] = frame["dec2020_liquidity_rank"] <= UNIVERSE_SIZE
    frame.to_csv(UNIVERSE_CSV, index=False)
    selected = frame[frame["selected"]]
    manifest = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "selection_as_of": "2021-01-01 using December 2020 liquidity",
        "source": "Binance public archive, hourly spot klines",
        "rule": "USDT pair present in Dec 2020, >=480 hourly bars, median hourly quote volume >= $50k; exclude mega caps, stables/fiat, wrapped and leveraged products; select top 60 by Dec-2020 median hourly USD volume",
        "historical_archive_symbol_count": len(symbols),
        "eligible_count": len(frame),
        "selected_count": int(len(selected)),
        "symbols": selected["symbol"].tolist(),
        "note": "Fixed historical universe avoids selecting only current survivors. Trading eligibility must still use trailing data.",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(frame[["symbol", "dec2020_median_hourly_quote_usd", "selected"]].head(80).to_string(index=False))
    print(f"Wrote {len(selected)} selected symbols to {UNIVERSE_CSV}")


if __name__ == "__main__":
    main()
