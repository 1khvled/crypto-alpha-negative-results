"""Independent evidence checks for the generated research outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, MAX_DATA_BYTES, MAX_PROJECT_BYTES, RESULTS, ROOT


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(RESULTS / "candidates.csv")
    daily = pd.read_csv(RESULTS / "selected_daily.csv", parse_dates=["date"]).set_index("date")
    weights = pd.read_csv(RESULTS / "selected_weights.csv")
    downloads = pd.read_csv(DATA / "download_manifest.csv")
    quality = pd.read_csv(DATA / "data_quality.csv")
    checks = {}

    pool = candidates[(candidates["dev_sharpe"] > 0) & (candidates["val_sharpe"] > 0)]
    expected = (pool if len(pool) else candidates).sort_values("val_sharpe", ascending=False).iloc[0]["candidate"]
    checks["selection_reproduced"] = expected == summary["selected_candidate"]["name"]
    checks["one_selected_candidate"] = int(candidates["selected"].sum()) == 1
    checks["nav_matches_daily_returns"] = bool(np.isclose(
        np.prod(1.0 + daily["ret"].to_numpy()), daily["nav"].iloc[-1], rtol=1e-8, atol=1e-8
    ))
    checks["no_negative_fees"] = bool((daily[["fee_cost", "borrow_cost", "forced_exit_cost"]] >= -1e-12).all().all())
    checks["long_short_book_present"] = bool((daily["n_long"] > 0).any() and (daily["n_short"] > 0).any())
    checks["no_btc_eth_traded"] = not bool(weights["symbol"].str.startswith(("BTC", "ETH")).any())
    if len(weights):
        by_date = weights.groupby("execution_date")["weight"].agg(net="sum", gross=lambda x: x.abs().sum())
        checks["weights_dollar_neutral"] = bool((by_date["net"].abs() < 1e-8).all())
        checks["weights_unit_gross"] = bool((by_date["gross"].sub(1.0).abs() < 1e-8).all())
    else:
        checks["weights_dollar_neutral"] = False
        checks["weights_unit_gross"] = False
    checks["all_downloads_ok_or_genuinely_missing"] = bool((~downloads["status"].isin(["ok", "missing"])).sum() == 0)
    checks["no_download_errors"] = bool(
        (downloads["error"].isna() | (downloads["error"].astype(str) == "")).all()
    )
    checks["no_invalid_ohlcv_rows"] = bool(quality["invalid_rows_removed"].sum() == 0)
    data_bytes = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    project_bytes = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    checks["data_under_storage_cap"] = data_bytes <= MAX_DATA_BYTES
    checks["project_under_storage_cap"] = project_bytes <= MAX_PROJECT_BYTES

    report = pd.DataFrame([{"check": k, "passed": v} for k, v in checks.items()])
    report.to_csv(RESULTS / "verification.csv", index=False)
    print(report.to_string(index=False))
    print(f"data_bytes={data_bytes:,} ({data_bytes/1024**2:.1f} MiB)")
    print(f"project_bytes={project_bytes:,} ({project_bytes/1024**2:.1f} MiB)")
    print(f"all_structural_checks_passed={all(checks.values())}")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
