"""Independent structural verification of the pre-registered order-flow search."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, MAX_DATA_BYTES, MAX_PROJECT_BYTES, RESULTS, ROOT


def main() -> None:
    design = json.loads((RESULTS / "orderflow_design.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS / "orderflow_summary.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(RESULTS / "orderflow_candidates.csv")
    daily = pd.read_csv(RESULTS / "orderflow_selected_daily.csv", parse_dates=["date"]).set_index("date")
    weights = pd.read_csv(RESULTS / "orderflow_selected_weights.csv")
    downloads = pd.read_csv(DATA / "download_manifest.csv")

    checks = {}
    checks["design_pre_registered"] = design["status"].startswith("PRE-REGISTERED")
    checks["registered_60_candidates"] = len(candidates) == 60 and design["candidate_count"] == 60
    current_hashes = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in design["source_sha256"]
    }
    checks["source_hashes_unchanged"] = current_hashes == design["source_sha256"]
    pool = candidates[(candidates["dev_sharpe"] > 0) & (candidates["val_sharpe"] > 0)]
    expected = (pool if len(pool) else candidates).sort_values("val_sharpe", ascending=False).iloc[0]["candidate"]
    checks["selection_reproduced"] = expected == summary["selected"]["name"]
    checks["one_selected_candidate"] = int(candidates["selected"].sum()) == 1
    checks["nav_matches_daily_returns"] = bool(np.isclose(
        np.prod(1.0 + daily["ret"].to_numpy()), daily["nav"].iloc[-1], rtol=1e-8, atol=1e-8
    ))
    checks["no_negative_fees"] = bool((daily[["fee_cost", "borrow_cost"]] >= -1e-12).all().all())
    checks["long_short_book_present"] = bool((daily["n_long"] > 0).any() and (daily["n_short"] > 0).any())
    checks["no_btc_eth_traded"] = not bool(weights["symbol"].str.startswith(("BTC", "ETH")).any())
    if len(weights):
        grouped = weights.groupby("execution_date")["weight"].agg(net="sum", gross=lambda x: x.abs().sum())
        checks["weights_dollar_neutral"] = bool((grouped["net"].abs() < 1e-8).all())
        checks["weights_unit_gross"] = bool((grouped["gross"].sub(1.0).abs() < 1e-8).all())
    else:
        checks["weights_dollar_neutral"] = False
        checks["weights_unit_gross"] = False
    checks["all_downloads_ok_or_missing"] = bool((~downloads["status"].isin(["ok", "missing"])).sum() == 0)
    data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    project_bytes = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    checks["data_under_10gb_cap"] = data_bytes <= 10 * 1024**3 and data_bytes <= MAX_DATA_BYTES * 4
    checks["project_under_10gb_cap"] = project_bytes <= 10 * 1024**3

    report = pd.DataFrame([{"check": k, "passed": v} for k, v in checks.items()])
    report.to_csv(RESULTS / "orderflow_verification.csv", index=False)
    print(report.to_string(index=False))
    print(f"data_bytes={data_bytes:,} ({data_bytes/1024**2:.1f} MiB)")
    print(f"project_bytes={project_bytes:,} ({project_bytes/1024**2:.1f} MiB)")
    print(f"all_structural_checks_passed={all(checks.values())}")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
