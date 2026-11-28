"""Derive daily intraday order-flow features from verified hourly klines.

Binance kline taker_buy_quote is computed from aggTrades buyer-maker flags.
OFI = (taker_buy_quote - taker_sell_quote) / quote_volume = 2*tb/qv - 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import DATA, RAW, UNIVERSE_CSV

COLUMNS = ["timestamp", "date", "quote_volume", "taker_buy_quote", "close"]


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not finite.any():
        return np.nan
    return float(np.average(values[finite], weights=weights[finite]))


def compile_symbol(symbol: str) -> pd.DataFrame:
    path = RAW / "spot" / "1h" / f"{symbol}USDT.parquet"
    frame = pq.read_table(path, columns=COLUMNS).to_pandas()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["hour"] = frame["timestamp"].dt.hour
    frame["date"] = frame["timestamp"].dt.tz_convert(None).dt.normalize()
    frame = frame.sort_values("timestamp")
    qv = frame["quote_volume"].to_numpy(dtype=float)
    tbq = frame["taker_buy_quote"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ofi = np.where(qv > 0, 2.0 * tbq / qv - 1.0, np.nan)
    frame["ofi"] = np.where(np.isfinite(ofi), np.clip(ofi, -1.0, 1.0), np.nan)

    rows = []
    for date, day in frame.groupby("date", sort=True):
        if len(day) < 20:
            continue
        ofi = day["ofi"].to_numpy(dtype=float)
        weights = day["quote_volume"].to_numpy(dtype=float)
        hours = day["hour"].to_numpy(dtype=int)
        full = weighted_mean(ofi, weights)
        first4 = weighted_mean(ofi[hours < 4], weights[hours < 4])
        last4 = weighted_mean(ofi[hours >= 20], weights[hours >= 20])
        first8 = weighted_mean(ofi[hours < 8], weights[hours < 8])
        last8 = weighted_mean(ofi[hours >= 16], weights[hours >= 16])
        rows.append({
            "date": date, "symbol": symbol,
            "ofi_full": full, "ofi_first4": first4, "ofi_last4": last4,
            "ofi_first8": first8, "ofi_last8": last8,
            "ofi_trend": last4 - first4,
            "ofi_close_vs_full": last4 - full,
            "ofi_positive_hour_fraction": float(np.nanmean(ofi > 0)),
            "ofi_dispersion": float(np.nanstd(ofi)),
            "ofi_hours": int(len(day)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    selected = pd.read_csv(UNIVERSE_CSV)
    symbols = selected.loc[selected["selected"], "symbol"].tolist()
    frames = []
    for i, symbol in enumerate(symbols, 1):
        frames.append(compile_symbol(symbol))
        print(f"[{i:02d}/{len(symbols)}] {symbol}: {len(frames[-1]):,} order-flow days", flush=True)
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"])
    panel.to_parquet(DATA / "orderflow_daily.parquet", index=False, compression="zstd")
    print(f"Saved {len(panel):,} rows to orderflow_daily.parquet")


if __name__ == "__main__":
    main()
