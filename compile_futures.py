"""Compile USDT-M daily klines and funding events into a research panel."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, RAW
from download_futures import raw_path

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


def read_zip_csv(path: Path, header=None) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"{path}: expected one CSV, got {names}")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"{path}: CRC failure {bad}")
        with archive.open(names[0]) as handle:
            return pd.read_csv(handle, header=header)


def compile_symbol(symbol: str) -> tuple[pd.DataFrame, dict]:
    kline_paths = sorted((RAW / "futures" / "um" / "klines" / f"{symbol}USDT" / "1d").glob("*-1d-*.zip"))
    funding_paths = sorted((RAW / "futures" / "um" / "fundingRate" / f"{symbol}USDT").glob("*fundingRate-*.zip"))
    if not kline_paths:
        raise RuntimeError(f"No perp klines for {symbol}")
    klines = pd.concat([read_zip_csv(p, header=None) for p in kline_paths], ignore_index=True)
    klines.columns = KLINE_COLUMNS
    # Some archive months repeat a header line; drop any non-numeric key rows.
    klines = klines.loc[pd.to_numeric(klines["open_time"], errors="coerce").notna()].copy()
    klines["date"] = pd.to_datetime(klines["open_time"].astype("int64"), unit="ms", utc=True).dt.tz_convert(None).dt.normalize()
    numeric = ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
    klines[numeric] = klines[numeric].apply(pd.to_numeric, errors="coerce")
    invalid = (
        klines[numeric].isna().any(axis=1)
        | (klines[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (klines["high"] < klines[["open", "close"]].max(axis=1))
        | (klines["low"] > klines[["open", "close"]].min(axis=1))
        | (klines["quote_volume"] < 0)
    )
    invalid_count = int(invalid.sum())
    klines = klines.loc[~invalid].drop_duplicates("date", keep="last").sort_values("date")
    daily = klines[["date", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]].copy()
    daily["funding_sum"] = 0.0
    daily["funding_count"] = 0
    if funding_paths:
        funding = pd.concat([read_zip_csv(p, header=0) for p in funding_paths], ignore_index=True)
        funding["timestamp"] = pd.to_datetime(funding["calc_time"].astype("int64"), unit="ms", utc=True).dt.tz_convert(None)
        funding["rate"] = pd.to_numeric(funding["last_funding_rate"], errors="coerce")
        funding = funding.dropna(subset=["rate"])
        midnight = funding["timestamp"].dt.normalize()
        # Accrue events after midnight to the next daily open; midnight events
        # belong to the interval ending at that same open.
        funding["interval_end"] = midnight + pd.to_timedelta((funding["timestamp"] > midnight).astype(int), unit="D")
        grouped = funding.groupby("interval_end").agg(funding_sum=("rate", "sum"), funding_count=("rate", "size")).reset_index().rename(columns={"interval_end": "date"})
        daily = daily.drop(columns=["funding_sum", "funding_count"]).merge(grouped, on="date", how="left")
        daily[["funding_sum", "funding_count"]] = daily[["funding_sum", "funding_count"]].fillna(0)
    daily.insert(0, "symbol", symbol)
    meta = {
        "symbol": symbol, "perp_daily_rows": len(daily), "funding_files": len(funding_paths),
        "funding_events": int(daily["funding_count"].sum()), "invalid_rows_removed": invalid_count,
        "first_date": daily["date"].min().isoformat(), "last_date": daily["date"].max().isoformat(),
    }
    return daily, meta


def main() -> None:
    universe = pd.read_csv(DATA / "futures_universe.csv")
    symbols = universe.loc[universe["selected"], "symbol"].tolist()
    frames, metadata = [], []
    for i, symbol in enumerate(symbols, 1):
        daily, meta = compile_symbol(symbol)
        frames.append(daily)
        metadata.append(meta)
        print(f"[{i:02d}/{len(symbols)}] {symbol}: {meta['perp_daily_rows']} days, {meta['funding_events']} funding events", flush=True)
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"])
    panel.to_parquet(DATA / "futures_daily_panel.parquet", index=False, compression="zstd")
    pd.DataFrame(metadata).to_csv(DATA / "futures_data_quality.csv", index=False)
    print(f"Saved {len(panel):,} rows to futures_daily_panel.parquet")


if __name__ == "__main__":
    main()
