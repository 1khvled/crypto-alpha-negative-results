"""Configuration for the free Binance crypto-alpha research project.

No API secret is read or required. All data comes from Binance's public archive.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
MANIFEST = DATA / "universe_manifest.json"
UNIVERSE_CSV = DATA / "universe.csv"

START_MONTH = "2021-01"
END_MONTH = "2026-10"  # last fully closed month at research date 2026-11-27
S3_BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
CDN_BASE = "https://data.binance.vision"

# Storage/CPU guardrails requested by the user.
MAX_DATA_BYTES = 750 * 1024 * 1024
MAX_PROJECT_BYTES = 1024 * 1024 * 1024
DOWNLOAD_WORKERS = 8
UNIVERSE_SIZE = 60
LISTING_WORKERS = 12
REQUEST_TIMEOUT = 45

# User asked for mid-cap coins and to exclude large, heavily arbitraged names.
MEGA_CAP_EXCLUDE = {
    "BTC", "ETH", "BNB", "XRP", "ADA", "DOGE", "LTC", "BCH", "TRX",
    "DOT", "LINK", "SOL", "AVAX", "TON", "SHIB", "USDT", "USDC",
}
STABLE_OR_FIAT_EXCLUDE = {
    "BUSD", "TUSD", "USDP", "DAI", "FDUSD", "FRAX", "USDD", "SUSD",
    "UST", "USTC", "VAI", "PAX", "PAXG", "BIDR", "IDRT", "EUR", "TRY",
    "BRL", "AUD", "GBP", "RUB", "UAH", "ZAR", "PLN", "RON", "ARS",
    "JPY", "MXN", "COP", "NGN", "EURS", "AEUR", "USDS",
}
WRAPPED_EXCLUDE = {
    "WBTC", "WETH", "RENBTC", "STBTC", "BTCB", "XBTC", "LUNAt",
    "WSOL", "WAVAX", "WBNB",
}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
