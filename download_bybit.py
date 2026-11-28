"""Download free Bybit USDT-M perp daily klines and funding for frozen universe."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from config import DATA, UNIVERSE_CSV

BASE = "https://api.bybit.com"
OUT = DATA / "bybit"
START_MS = int(pd.Timestamp("2021-01-01", tz="UTC").timestamp() * 1000)
END_MS = int(pd.Timestamp("2026-10-31 23:59:59", tz="UTC").timestamp() * 1000)
WORKERS = 6


def get_json(session: requests.Session, path: str, params: dict, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            response = session.get(f"{BASE}{path}", params=params, timeout=30)
            response.raise_for_status()
            body = response.json()
            if body.get("retCode") != 0:
                raise RuntimeError(f"Bybit retCode={body.get('retCode')} {body.get('retMsg')}")
            return body
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 + attempt)
    raise RuntimeError("unreachable")


def get_symbols(session: requests.Session) -> list[str]:
    frozen = pd.read_csv(UNIVERSE_CSV)
    wanted = set(frozen.loc[frozen["selected"], "symbol"].tolist())
    body = get_json(session, "/v5/market/instruments-info", {"category": "linear"})
    tradable = set()
    for item in body["result"]["list"]:
        if item.get("status") == "Trading" and item.get("quoteCoin") == "USDT" and item.get("contractType") == "LinearPerpetual":
            tradable.add(item["symbol"][:-4])
    symbols = sorted(wanted & tradable)
    print(f"frozen={len(wanted)} bybit_perps={len(tradable)} matched={len(symbols)}", flush=True)
    return symbols


def download_klines(session: requests.Session, symbol: str) -> pd.DataFrame:
    pair = f"{symbol}USDT"
    rows = []
    end = END_MS
    # Bybit returns the NEWEST 1000 candles in [start,end], so walk backwards.
    while end > START_MS:
        body = get_json(session, "/v5/market/kline", {
            "category": "linear", "symbol": pair, "interval": "D",
            "start": START_MS, "end": end, "limit": 1000,
        })
        batch = body["result"]["list"]
        if not batch:
            break
        rows.extend(batch)
        min_time = min(int(row[0]) for row in batch)
        if min_time <= START_MS:
            break
        end = min_time - 1
    frame = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "turnover"]).drop_duplicates("open_time")
    frame["date"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True).dt.tz_convert(None).dt.normalize()
    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame[["date", "open", "high", "low", "close", "volume", "turnover"]].sort_values("date")


def download_funding(session: requests.Session, symbol: str) -> pd.DataFrame:
    pair = f"{symbol}USDT"
    rows = []
    end = END_MS
    # Results are newest-first; paginate backwards by moving endTime.
    while end > START_MS:
        body = get_json(session, "/v5/market/funding/history", {
            "category": "linear", "symbol": pair,
            "startTime": START_MS, "endTime": end, "limit": 200,
        })
        batch = body["result"]["list"]
        if not batch:
            break
        rows.extend(batch)
        min_time = min(int(item["fundingRateTimestamp"]) for item in batch)
        if min_time <= START_MS:
            break
        end = min_time - 1
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["timestamp", "date", "rate", "hours"])
    frame["timestamp"] = pd.to_datetime(frame["fundingRateTimestamp"].astype("int64"), unit="ms", utc=True).dt.tz_convert(None)
    frame["rate"] = pd.to_numeric(frame["fundingRate"], errors="coerce")
    frame = frame.dropna(subset=["rate"])
    midnight = frame["timestamp"].dt.normalize()
    frame["date"] = midnight + pd.to_timedelta((frame["timestamp"] > midnight).astype(int), unit="D")
    frame["hours"] = 8  # Bybit USDT perps in this universe use 8h funding intervals.
    return frame[["timestamp", "date", "rate", "hours"]].sort_values("timestamp")


def compile_symbol(symbol: str) -> tuple[pd.DataFrame, dict]:
    session = requests.Session()
    session.headers.update({"User-Agent": "cross-venue-research/1.0"})
    klines = download_klines(session, symbol)
    funding = download_funding(session, symbol)
    daily = klines.copy()
    daily["funding_sum"] = 0.0
    daily["funding_count"] = 0
    if not funding.empty:
        grouped = funding.groupby("date").agg(funding_sum=("rate", "sum"), funding_count=("rate", "size")).reset_index()
        daily = daily.drop(columns=["funding_sum", "funding_count"]).merge(grouped, on="date", how="left")
        daily[["funding_sum", "funding_count"]] = daily[["funding_sum", "funding_count"]].fillna(0)
    daily.insert(0, "symbol", symbol)
    meta = {
        "symbol": symbol, "daily_rows": len(daily), "funding_events": int(daily["funding_count"].sum()),
        "first_date": daily["date"].min().isoformat() if len(daily) else "",
        "last_date": daily["date"].max().isoformat() if len(daily) else "",
    }
    return daily, meta


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "cross-venue-research/1.0"})
    symbols = get_symbols(session)
    if not symbols:
        raise SystemExit("No matching Bybit perps")
    frames, metadata = [], []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(compile_symbol, symbol): symbol for symbol in symbols}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Bybit daily + funding"):
            daily, meta = future.result()
            frames.append(daily)
            metadata.append(meta)
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"])
    panel.to_parquet(DATA / "bybit_daily_panel.parquet", index=False, compression="zstd")
    pd.DataFrame(metadata).to_csv(DATA / "bybit_data_quality.csv", index=False)
    (OUT / "universe.json").write_text(json.dumps(symbols, indent=2), encoding="utf-8")
    print(pd.DataFrame(metadata).head(10).to_string(index=False))
    print(f"Saved {len(panel):,} Bybit rows")


if __name__ == "__main__":
    main()
