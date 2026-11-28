"""Prospective live L2 + aggTrades feature collector for paper trading.

Uses the user's .env credentials only for a read-only account capability check.
Market-data endpoints are public. NO ORDER OR WALLET ENDPOINT IS EVER CALLED.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

from config import DATA, UNIVERSE_CSV

BASE = "https://api.binance.com"
LIVE_DIR = DATA / "live"
FEATURE_DIR = LIVE_DIR / "features"
RAW_SAMPLE_DIR = LIVE_DIR / "raw_samples"
ENV_PATH = Path(r"D:\Binance_Prediction_Market_Maker_Suite\.env")
MAX_LIVE_BYTES = 2 * 1024 * 1024 * 1024  # hard cap for live prospective data


def load_env() -> dict[str, str]:
    values = {}
    for line in ENV_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def verify_credentials() -> dict:
    """Read-only signed account check. Returns capability flags, never balances."""
    env = load_env()
    key, secret = env.get("BINANCE_API_KEY"), env.get("BINANCE_API_SECRET")
    if not key or not secret:
        return {"verified": False, "reason": "missing key pair"}
    server_time = requests.get(f"{BASE}/api/v3/time", timeout=20).json()["serverTime"]
    params = {"timestamp": server_time, "recvWindow": int(env.get("RECV_WINDOW", "5000"))}
    query = urlencode(params)
    signature = hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()
    response = requests.get(
        f"{BASE}/api/v3/account?{query}&signature={signature}",
        headers={"X-MBX-APIKEY": key}, timeout=20,
    )
    if response.status_code != 200:
        return {"verified": False, "status": response.status_code}
    payload = response.json()
    return {
        "verified": True, "status": 200,
        "canTrade": bool(payload.get("canTrade")),
        "balance_count": len(payload.get("balances", [])),
        "order_endpoints_called": False,
    }


def get_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "midcap-orderflow-paper/1.0"})
    return session


def get_tradable_symbols(session: requests.Session) -> list[str]:
    universe = pd.read_csv(UNIVERSE_CSV)
    frozen = universe.loc[universe["selected"], "symbol"].tolist()
    info = session.get(f"{BASE}/api/v3/exchangeInfo", timeout=30).json()
    trading = {
        item["baseAsset"] for item in info["symbols"]
        if item["quoteAsset"] == "USDT" and item["status"] == "TRADING"
    }
    active = [symbol for symbol in frozen if symbol in trading]
    print(f"frozen_universe={len(frozen)} currently_trading={len(active)}", flush=True)
    return active


def safe_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def depth_features(depth: dict) -> dict:
    bids = [(safe_float(p), safe_float(q)) for p, q in depth.get("bids", [])]
    asks = [(safe_float(p), safe_float(q)) for p, q in depth.get("asks", [])]
    if not bids or not asks:
        return {}
    best_bid, best_ask = bids[0][0], asks[0][0]
    mid = (best_bid + best_ask) / 2.0
    if mid <= 0 or best_ask <= best_bid:
        return {}
    out = {
        "best_bid": best_bid, "best_ask": best_ask, "mid": mid,
        "spread_bps": (best_ask - best_bid) / mid * 10_000.0,
    }
    bid_qty = bids[0][1]
    ask_qty = asks[0][1]
    denom = bid_qty + ask_qty
    out["microprice_bps"] = (
        (best_bid * ask_qty + best_ask * bid_qty) / denom - mid
    ) / mid * 10_000.0 if denom > 0 else float("nan")
    for depth_n in (5, 10, 20):
        bid_notional = sum(price * qty for price, qty in bids[:depth_n])
        ask_notional = sum(price * qty for price, qty in asks[:depth_n])
        total = bid_notional + ask_notional
        out[f"queue_imbalance_{depth_n}"] = (bid_notional - ask_notional) / total if total > 0 else float("nan")
        out[f"depth_usd_{depth_n}"] = total
    return out


def trade_features(trades: list[dict], mid: float) -> dict:
    if not trades or not (mid > 0):
        return {}
    buy_quote = sell_quote = 0.0
    count_buy = count_sell = 0
    for trade in trades:
        quote = safe_float(trade.get("p")) * safe_float(trade.get("q"))
        if not (quote > 0):
            continue
        # Binance field m=true means buyer was maker => taker was a seller.
        if bool(trade.get("m")):
            sell_quote += quote
            count_sell += 1
        else:
            buy_quote += quote
            count_buy += 1
    total = buy_quote + sell_quote
    return {
        "trade_flow_imbalance": (buy_quote - sell_quote) / total if total > 0 else float("nan"),
        "trade_quote_usd": total,
        "trade_count": int(count_buy + count_sell),
        "last_trade_vs_mid_bps": (safe_float(trades[-1].get("p")) - mid) / mid * 10_000.0,
        "taker_buy_count": int(count_buy), "taker_sell_count": int(count_sell),
    }


def fetch_symbol(session: requests.Session, symbol: str, round_id: int, sample_raw: bool) -> dict:
    pair = f"{symbol}USDT"
    try:
        depth = session.get(f"{BASE}/api/v3/depth", params={"symbol": pair, "limit": 50}, timeout=10).json()
        trades_response = session.get(
            f"{BASE}/api/v3/aggTrades", params={"symbol": pair, "limit": 100}, timeout=10
        )
        trades = trades_response.json()
        if not isinstance(depth, dict) or not isinstance(trades, list) or not trades:
            return {"symbol": symbol, "error": "bad_response"}
        features = depth_features(depth)
        features.update(trade_features(trades, features.get("mid", float("nan"))))
        features.update({
            "symbol": symbol, "snapshot_round": int(round_id),
            "last_update_id": int(depth.get("lastUpdateId", 0)),
            "last_trade_time": int(trades[-1].get("T", 0)),
            "fetch_time": time.time(),
        })
        if sample_raw:
            RAW_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
            path = RAW_SAMPLE_DIR / f"{pair}_sample.json"
            if not path.exists():
                path.write_text(json.dumps({
                    "symbol": symbol, "bids": depth.get("bids", [])[:5],
                    "asks": depth.get("asks", [])[:5],
                    "aggTrades": trades[:5],
                }), encoding="utf-8")
        return features
    except Exception as exc:
        return {"symbol": symbol, "error": f"{type(exc).__name__}: {exc}"[:200]}


def live_bytes() -> int:
    return sum(p.stat().st_size for p in LIVE_DIR.rglob("*") if p.is_file()) if LIVE_DIR.exists() else 0


def flush(buffer: list[dict], round_id: int, session_id: int) -> Path:
    frame = pd.DataFrame(buffer)
    frame["snapshot_utc"] = pd.to_datetime(frame["fetch_time"], unit="s", utc=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURE_DIR / f"features_{session_id}_{round_id:06d}.parquet"
    frame.to_parquet(path, index=False, compression="zstd")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    capability = verify_credentials()
    print(f"credentials_capability={json.dumps(capability)}", flush=True)
    if not capability.get("verified"):
        raise SystemExit("Credential check failed; no data collected")
    session = get_session()
    symbols = get_tradable_symbols(session)
    if not symbols:
        raise SystemExit("No currently tradable frozen-universe symbols")
    start = time.time()
    session_id = int(start)
    deadline = start + args.seconds
    buffer = []
    round_id = 0
    errors = 0
    rows_written = 0
    while time.time() < deadline:
        round_id += 1
        round_start = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch_symbol, session, symbol, round_id, round_id == 1) for symbol in symbols]
            for future in as_completed(futures):
                row = future.result()
                if "error" in row:
                    errors += 1
                else:
                    buffer.append(row)
        if round_id % 20 == 0 and buffer:
            path = flush(buffer, round_id, session_id)
            rows_written += len(buffer)
            buffer = []
            print(f"flushed={path.name} rows={rows_written} live_bytes={live_bytes()/1024**2:.1f}MiB", flush=True)
        if live_bytes() > MAX_LIVE_BYTES:
            raise RuntimeError("Live data storage cap exceeded")
        sleep_for = args.interval - (time.time() - round_start)
        if sleep_for > 0:
            time.sleep(sleep_for)
    if buffer:
        flush(buffer, round_id, session_id)
        rows_written += len(buffer)
    manifest = {
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "seconds_requested": args.seconds, "interval_seconds": args.interval,
        "rounds": round_id, "symbols": len(symbols), "rows": rows_written,
        "errors": errors, "live_bytes": live_bytes(),
        "depth_limit": 50, "aggtrades_limit": 100,
        "order_endpoints_called": False,
        "credentials": capability,
    }
    (LIVE_DIR / "collection_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
