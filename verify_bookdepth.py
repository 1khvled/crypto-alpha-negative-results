"""Independent verification of the pre-registered bookDepth study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, RESULTS, ROOT


def main() -> None:
    design = json.loads((RESULTS / "bookdepth_design.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS / "bookdepth_summary.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(RESULTS / "bookdepth_candidates.csv")
    daily = pd.read_csv(RESULTS / "bookdepth_selected_daily.csv", parse_dates=["date"]).set_index("date")
    audit = pd.read_csv(RESULTS / "bookdepth_target_audit.csv")
    depth = pd.read_parquet(DATA / "bookdepth_weekly.parquet")
    meta = json.loads((DATA / "bookdepth" / "design_meta.json").read_text(encoding="utf-8"))
    hashes = {n: hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in design["source_sha256"]}
    pool = candidates[(candidates["dev_sharpe"] > 0) & (candidates["val_sharpe"] > 0)]
    expected = (pool if len(pool) else candidates).sort_values("val_sharpe", ascending=False).iloc[0]["candidate"]
    checks = {
        "design_pre_registered": design["status"].startswith("PRE-REGISTERED"),
        "source_hashes_unchanged": hashes == design["source_sha256"],
        "12_candidates": len(candidates) == 12,
        "selection_reproduced": expected == summary["selected"]["name"],
        "one_selected": int(candidates["selected"].sum()) == 1,
        "nav_matches_returns": bool(np.isclose(np.prod(1 + daily["ret"].to_numpy()), daily["nav"].iloc[-1], rtol=1e-8, atol=1e-8)),
        "no_negative_fees": bool((daily["fee_cost"] >= -1e-12).all()),
        "long_short_present": bool((daily["n_long"] > 0).any() and (daily["n_short"] > 0).any()),
        "targets_dollar_neutral": bool((audit.loc[audit["gross"] > 0, "net"].abs() < 1e-8).all()),
        "targets_unit_gross": bool((audit.loc[audit["gross"] > 0, "gross"].sub(1.0).abs() < 1e-8).all()),
        "no_btc_eth": not any(s.startswith(("BTC", "ETH")) for s in meta["symbols"]),
        "bookdepth_snapshots_ok": int((depth["status"] == "ok").sum()) > 1000,
        "raw_files_not_retained": meta["raw_files_retained"] is False,
        "data_under_10gb": sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()) < 10 * 1024**3,
        "project_under_10gb": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) < 10 * 1024**3,
    }
    report = pd.DataFrame([{"check": k, "passed": v} for k, v in checks.items()])
    report.to_csv(RESULTS / "bookdepth_verification.csv", index=False)
    print(report.to_string(index=False))
    print(f"all_structural_checks_passed={all(checks.values())}")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
