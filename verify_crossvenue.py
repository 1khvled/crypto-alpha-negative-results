"""Independent verification of the pre-registered cross-venue study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, ROOT, RESULTS


def main() -> None:
    design = json.loads((RESULTS / "crossvenue_design.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS / "crossvenue_summary.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(RESULTS / "crossvenue_candidates.csv")
    daily = pd.read_csv(RESULTS / "crossvenue_selected_daily.csv", parse_dates=["date"]).set_index("date")
    audit = pd.read_csv(RESULTS / "crossvenue_target_audit.csv")
    quality = pd.read_csv(DATA / "bybit_data_quality.csv")
    universe = json.loads((DATA / "bybit" / "universe.json").read_text(encoding="utf-8"))

    current = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in design["source_sha256"]
    }
    pool = candidates[(candidates["dev_sharpe"] > 0) & (candidates["val_sharpe"] > 0)]
    expected = (pool if len(pool) else candidates).sort_values("val_sharpe", ascending=False).iloc[0]["candidate"]
    checks = {
        "design_pre_registered": design["status"].startswith("PRE-REGISTERED"),
        "source_hashes_unchanged": current == design["source_sha256"],
        "12_candidates": len(candidates) == 12 and design["candidate_count"] == 12,
        "selection_reproduced": expected == summary["selected"]["name"],
        "one_selected": int(candidates["selected"].sum()) == 1,
        "nav_matches_returns": bool(np.isclose(np.prod(1 + daily["ret"].to_numpy()), daily["nav"].iloc[-1], rtol=1e-8, atol=1e-8)),
        "no_negative_fees": bool((daily["fee_cost"] >= -1e-12).all()),
        "long_short_present": bool((daily["n_long"] > 0).any() and (daily["n_short"] > 0).any()),
        "targets_dollar_neutral": bool((audit["net"].abs() < 1e-8).all()),
        "targets_unit_gross": bool((audit.loc[audit["gross"] > 0, "gross"].sub(1.0).abs() < 1e-8).all()),
        "no_btc_eth": not any(s.startswith(("BTC", "ETH")) for s in universe),
        "bybit_funding_present": bool(quality["funding_events"].sum() > 1000),
        "data_under_10gb": sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) < 10 * 1024**3,
        "project_under_10gb": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) < 10 * 1024**3,
    }
    report = pd.DataFrame([{"check": k, "passed": v} for k, v in checks.items()])
    report.to_csv(RESULTS / "crossvenue_verification.csv", index=False)
    print(report.to_string(index=False))
    print(f"all_structural_checks_passed={all(checks.values())}")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
