"""Independent verification of live prospective data collection and pre-registration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from config import DATA, ROOT
from live_collector import LIVE_DIR

CAP_BYTES = 10 * 1024**3


def main() -> None:
    design = json.loads(Path("results/paper_trade_design.json").read_text(encoding="utf-8"))
    manifest_path = LIVE_DIR / "collection_manifest.json"
    if not manifest_path.exists():
        raise SystemExit("No collection manifest; collector still running or failed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_paths = sorted((LIVE_DIR / "features").glob("features_*.parquet"))
    features = pd.concat([pd.read_parquet(p) for p in feature_paths], ignore_index=True) if feature_paths else pd.DataFrame()
    sample_paths = sorted((LIVE_DIR / "raw_samples").glob("*_sample.json"))
    status_path = Path("results/paper_trade_status.json")
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}

    current_hashes = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in design["source_sha256"]
    }
    source_text = "\n".join(
        Path(name).read_text(encoding="utf-8") for name in design["source_sha256"]
    )
    checks = {
        "design_pre_registered": design["status"].startswith("PRE-REGISTERED"),
        "source_hashes_unchanged": current_hashes == design["source_sha256"],
        "credentials_verified": bool(manifest.get("credentials", {}).get("verified")),
        "no_order_endpoints_called": bool(manifest.get("order_endpoints_called") is False),
        "no_order_endpoint_in_source": "/api/v3/order" not in source_text and "/fapi/v1/order" not in source_text,
        "snapshots_collected": len(features) > 0,
        "multiple_symbols_sampled": features["symbol"].nunique() >= 20 if len(features) else False,
        "raw_audit_samples_present": len(sample_paths) >= 20,
        "feature_columns_present": all(col in features.columns for col in [
            "symbol", "mid", "queue_imbalance_10", "trade_flow_imbalance", "snapshot_round"
        ]) if len(features) else False,
        "no_performance_claim_before_minimum": bool(status.get("status") == "insufficient_prospective_data")
        if features["snapshot_round"].nunique() < design["minimum_rounds_for_claim"] else True,
        "live_data_under_10gb": LIVE_DIR.exists() and sum(p.stat().st_size for p in LIVE_DIR.rglob("*") if p.is_file()) < CAP_BYTES,
        "project_under_10gb": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) < CAP_BYTES,
        "data_dir_under_10gb": sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) < CAP_BYTES,
    }
    report = pd.DataFrame([{"check": k, "passed": v} for k, v in checks.items()])
    report.to_csv("results/live_verification.csv", index=False)
    print(report.to_string(index=False))
    print(f"live_rows={len(features)} symbols={features['symbol'].nunique() if len(features) else 0} rounds={features['snapshot_round'].nunique() if len(features) else 0}")
    print(f"live_bytes={sum(p.stat().st_size for p in LIVE_DIR.rglob('*') if p.is_file())/1024**2:.1f} MiB")
    print(f"all_structural_checks_passed={all(checks.values())}")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
