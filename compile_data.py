"""Compile verified monthly ZIPs into compact hourly and daily Parquet files."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, RAW, UNIVERSE_CSV
from download_data import raw_dir

# Kept explicit to make the archive schema auditable.
ARCHIVE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
DAILY_AGG = {
    "open": "first", "high": "max", "low": "min", "close": "last",
    "volume": "sum", "quote_volume": "sum", "trades": "sum",
    "taker_buy_base": "sum", "taker_buy_quote": "sum", "bars": "sum",
}


def parse_archive_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path}: expected one CSV member, found {members}")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"{path}: CRC failure in {bad}")
        with archive.open(members[0]) as handle:
            frame = pd.read_csv(handle, header=None, names=ARCHIVE_COLUMNS)
    times = frame["open_time"].astype("int64")
    unit = "us" if int(times.iloc[0]) > 10**14 else "ms"
    frame["timestamp"] = pd.to_datetime(times, unit=unit, utc=True)
    frame["date"] = frame["timestamp"].dt.tz_convert(None).dt.normalize()
    frame["bars"] = 1
    frame = frame.drop(columns=["open_time", "close_time", "ignore"])
    return frame


def compile_symbol(symbol: str) -> tuple[pd.DataFrame, dict]:
    paths = sorted(raw_dir(symbol).glob("*-1h-*.zip"))
    if not paths:
        raise RuntimeError(f"No monthly files for {symbol}")
    frames = [parse_archive_zip(path) for path in paths]
    hourly = pd.concat(frames, ignore_index=True).sort_values("timestamp")
    duplicates = int(hourly.duplicated("timestamp").sum())
    hourly = hourly.drop_duplicates("timestamp", keep="last")
    numeric = ["open", "high", "low", "close", "volume", "quote_volume", "trades",
               "taker_buy_base", "taker_buy_quote"]
    hourly[numeric] = hourly[numeric].apply(pd.to_numeric, errors="coerce")
    invalid = (
        hourly[numeric].isna().any(axis=1)
        | (hourly[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (hourly["high"] < hourly[["open", "close"]].max(axis=1))
        | (hourly["low"] > hourly[["open", "close"]].min(axis=1))
        | (hourly["volume"] < 0) | (hourly["quote_volume"] < 0)
    )
    invalid_rows = int(invalid.sum())
    hourly = hourly.loc[~invalid].copy()
    hourly_path = RAW / "spot" / "1h" / f"{symbol}USDT.parquet"
    hourly.to_parquet(hourly_path, index=False, compression="zstd")
    daily = hourly.groupby("date", as_index=False).agg(DAILY_AGG)
    daily["taker_buy_ratio"] = np.where(
        daily["quote_volume"] > 0, daily["taker_buy_quote"] / daily["quote_volume"], np.nan
    )
    # Partial listing/delisting days cannot be compared with full UTC sessions.
    full_day = daily["bars"] >= 20
    partial_days = int((~full_day).sum())
    daily = daily.loc[full_day].drop(columns="bars")
    daily.insert(0, "symbol", symbol)
    meta = {
        "symbol": symbol, "months": len(paths), "hourly_rows": len(hourly),
        "daily_rows": len(daily), "duplicates_removed": duplicates,
        "invalid_rows_removed": invalid_rows, "partial_days_removed": partial_days,
        "first_hourly": hourly["timestamp"].min().isoformat(),
        "last_hourly": hourly["timestamp"].max().isoformat(),
        "first_daily": daily["date"].min().isoformat() if len(daily) else "",
        "last_daily": daily["date"].max().isoformat() if len(daily) else "",
        "hourly_parquet_bytes": hourly_path.stat().st_size,
    }
    return daily, meta


def main() -> None:
    selected = pd.read_csv(UNIVERSE_CSV)
    symbols = selected.loc[selected["selected"], "symbol"].tolist()
    daily_frames = []
    metadata = []
    for i, symbol in enumerate(symbols, 1):
        daily, meta = compile_symbol(symbol)
        daily_frames.append(daily)
        metadata.append(meta)
        print(f"[{i:02d}/{len(symbols)}] {symbol}: {meta['hourly_rows']:,} hourly, "
              f"{meta['daily_rows']:,} daily, {meta['first_daily'][:10]}..{meta['last_daily'][:10]}", flush=True)
    panel = pd.concat(daily_frames, ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    panel.to_parquet(DATA / "daily_panel.parquet", index=False, compression="zstd")
    pd.DataFrame(metadata).to_csv(DATA / "data_quality.csv", index=False)
    print(f"Daily panel: {len(panel):,} rows; bytes={panel.memory_usage(deep=True).sum()/1024**2:.1f} MiB in RAM")
    print(f"Data directory: {sum(p.stat().st_size for p in DATA.rglob('*') if p.is_file())/1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
