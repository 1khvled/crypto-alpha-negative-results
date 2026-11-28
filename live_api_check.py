"""Read-only verification of Binance credentials from the user's .env.

Never prints secret values, balances, or order data. Never calls order endpoints.
"""
from __future__ import annotations

import hashlib
import hmac
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

ENV_PATH = Path(r"D:\Binance_Prediction_Market_Maker_Suite\.env")
BASE = "https://api.binance.com"


def load_env() -> dict[str, str]:
    values = {}
    for line in ENV_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def signed_get(key: str, secret: str, path: str, params: dict, recv_window: int) -> requests.Response:
    server_time = requests.get(f"{BASE}/api/v3/time", timeout=20).json()["serverTime"]
    params = dict(params)
    params.update({"timestamp": server_time, "recvWindow": recv_window})
    query = urlencode(params)
    signature = hmac.new(secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
    headers = {"X-MBX-APIKEY": key}
    return requests.get(f"{BASE}{path}?{query}&signature={signature}", headers=headers, timeout=20)


def main() -> None:
    env = load_env()
    recv_window = int(env.get("RECV_WINDOW", "5000"))
    key_pairs = {
        "BINANCE_API_KEY": "BINANCE_API_SECRET",
        "LIVE_BINANCE_API_KEY": "LIVE_BINANCE_API_SECRET",
    }
    key_names = [
        name for name, secret_name in key_pairs.items()
        if env.get(name) and env.get(secret_name)
    ]
    if not key_names:
        raise SystemExit("No complete API key/secret pair found in .env")
    print(f"complete_key_pairs={key_names}")
    print(f"env_has_dry_run={'DRY_RUN' in env}")
    for name in key_names:
        response = signed_get(
            env[name], env[key_pairs[name]], "/api/v3/account", {}, recv_window
        )
        if response.status_code == 200:
            payload = response.json()
            print(f"{name}: status=200 canTrade={payload.get('canTrade')} "
                  f"canWithdraw={payload.get('canWithdraw')} canDeposit={payload.get('canDeposit')} "
                  f"balance_count={len(payload.get('balances', []))}")
            break
        print(f"{name}: status={response.status_code} (no account data printed)")
    print("orders_and_wallet_endpoints=NEVER_CALLED")


if __name__ == "__main__":
    main()
