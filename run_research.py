"""Run the frozen strategy search, holdout validation, and robustness suite."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compile_data import main as compile_data
from config import DATA, RESULTS, ROOT
from strategy_lab import (
    Candidate, MarketData, candidate_grid, hac_tstat, load_market_data,
    make_execution_dates, make_targets, metrics, simulate,
)

START = "2021-04-01"  # 90-day warm-up after Jan-2021 data start
DEV_END = "2022-12-31"
VAL_START = "2023-01-01"
VAL_END = "2024-12-31"
TEST_START = "2025-01-01"
BASE_FEE_BPS = 15.0
BASE_BORROW_APR = 0.05
BOOTSTRAP_REPS = 3000
BOOTSTRAP_BLOCK = 7


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(clean_json(value), indent=2), encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def period_metric(daily: pd.DataFrame, start: str, end: str) -> dict:
    return metrics(daily.loc[(daily.index >= pd.Timestamp(start)) & (daily.index <= pd.Timestamp(end))])


def block_bootstrap_sharpe(returns: pd.Series, reps: int = BOOTSTRAP_REPS,
                           block: int = BOOTSTRAP_BLOCK,
                           periods_per_year: float = 365.0) -> dict:
    x = returns.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 30:
        return {"n": n, "reps": 0, "p_sharpe_positive": None}
    rng = np.random.default_rng(20261127)
    samples = []
    n_blocks = math.ceil(n / block)
    chunk = 100
    for bootstrap_start in range(0, reps, chunk):
        b = min(chunk, reps - bootstrap_start)
        starts = rng.integers(0, n, size=(b, n_blocks))
        offsets = np.arange(block)
        indices = ((starts[:, :, None] + offsets) % n).reshape(b, -1)[:, :n]
        sampled = x[indices]
        std = sampled.std(axis=1, ddof=1)
        sharpe = sampled.mean(axis=1) / std * np.sqrt(periods_per_year)
        samples.extend(sharpe.tolist())
    samples = np.asarray(samples[:reps])
    observed = float(x.mean() / x.std(ddof=1) * np.sqrt(periods_per_year))
    p = float((1 + np.sum(samples <= 0)) / (reps + 1))
    return {
        "n": n, "reps": reps, "block_days": block,
        "observed_sharpe": observed,
        "sharpe_ci_2_5": float(np.quantile(samples, 0.025)),
        "sharpe_ci_50": float(np.quantile(samples, 0.50)),
        "sharpe_ci_97_5": float(np.quantile(samples, 0.975)),
        "p_sharpe_positive": p,
        "bonferroni_trials": len(candidate_grid()),
        "bonferroni_p": min(1.0, p * len(candidate_grid())),
        "hac_tstat_7d": hac_tstat(returns, 7),
    }


def run_candidate(data: MarketData, candidate: Candidate, end: str, fee_bps=BASE_FEE_BPS,
                  borrow_apr=BASE_BORROW_APR, quantile=None, delay_days=0,
                  allowed_symbols=None):
    q = candidate.quantile if quantile is None else quantile
    execution_dates = make_execution_dates(data, START, end, candidate.hold_days)
    targets, audit = make_targets(
        data, candidate.signal, execution_dates, quantile=q,
        delay_days=delay_days, allowed_symbols=allowed_symbols,
    )
    daily, trades = simulate(
        data, targets, candidate.hold_days, fee_bps=fee_bps,
        short_borrow_apr=borrow_apr, start=START, end=end,
    )
    return daily, trades, targets, audit


def yearly_table(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in daily.groupby(daily.index.year):
        row = {"year": int(year), **metrics(group)}
        rows.append(row)
    return pd.DataFrame(rows)


def make_charts(selected: Candidate, daily: pd.DataFrame, candidates: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    nav = daily["nav"]
    ax1.plot(nav.index, nav.values, color="#1565c0", lw=1.5)
    ax1.axvspan(pd.Timestamp(VAL_START), pd.Timestamp(VAL_END), color="#ffb74d", alpha=0.14, label="validation")
    ax1.axvspan(pd.Timestamp(TEST_START), daily.index.max(), color="#66bb6a", alpha=0.12, label="holdout")
    ax1.set_title(f"{selected.name}: net NAV, {BASE_FEE_BPS:g} bps fees + {BASE_BORROW_APR:.0%} short borrow")
    ax1.set_ylabel("NAV (start = 1)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.2)
    dd = nav / nav.cummax() - 1
    ax2.fill_between(dd.index, dd.values, 0, color="#c62828", alpha=0.5)
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "equity_drawdown.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(candidates["val_sharpe"], candidates["test_sharpe"], s=35, alpha=0.65)
    chosen = candidates[candidates["selected"]]
    ax.scatter(chosen["val_sharpe"], chosen["test_sharpe"], s=110, color="#d32f2f", label="selected on validation only")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("2023-2024 validation Sharpe")
    ax.set_ylabel("2025-2026 holdout Sharpe")
    ax.set_title("Out-of-sample persistence across the prespecified grid")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "validation_vs_holdout.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not (DATA / "daily_panel.parquet").exists():
        print("Compiling downloaded archives...", flush=True)
        compile_data()
    data = load_market_data(DATA / "daily_panel.parquet")
    end = data.dates[-1].strftime("%Y-%m-%d")
    grid = candidate_grid()
    design = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_start": data.dates[0].strftime("%Y-%m-%d"),
        "test_start": START, "development_end": DEV_END,
        "validation_start": VAL_START, "validation_end": VAL_END,
        "holdout_start": TEST_START, "holdout_end": end,
        "selection_rule": "Require positive development and validation net Sharpe; choose highest validation net Sharpe. Holdout is never used for selection.",
        "execution": "Signal at UTC close t; execute at UTC open t+1; open-to-open holding periods",
        "base_fee_bps_per_one_way_notional": BASE_FEE_BPS,
        "base_short_borrow_apr": BASE_BORROW_APR,
        "universe": "Fixed Dec-2020 top-60 liquid non-mega-cap USDT pairs; dynamic trailing liquidity eligibility",
        "candidate_count": len(grid),
        "candidates": [c.__dict__ for c in grid],
    }
    write_json(RESULTS / "research_design.json", design)
    print(f"Testing {len(grid)} prespecified candidates through {end}...", flush=True)

    rows = []
    daily_by_candidate = {}
    target_cache = {}
    for i, candidate in enumerate(grid, 1):
        daily, trades, targets, audit = run_candidate(data, candidate, end)
        daily_by_candidate[candidate.name] = daily
        target_cache[candidate.name] = (targets, audit, trades)
        dev = period_metric(daily, START, DEV_END)
        val = period_metric(daily, VAL_START, VAL_END)
        test = period_metric(daily, TEST_START, end)
        rows.append({
            "candidate": candidate.name, "family": candidate.family,
            "signal": candidate.signal, "hold_days": candidate.hold_days,
            "quantile": candidate.quantile,
            "full_sharpe": metrics(daily)["sharpe"],
            "dev_sharpe": dev["sharpe"], "dev_cagr": dev["cagr"], "dev_max_dd": dev["max_drawdown"],
            "val_sharpe": val["sharpe"], "val_cagr": val["cagr"], "val_max_dd": val["max_drawdown"],
            "test_sharpe": test["sharpe"], "test_cagr": test["cagr"], "test_max_dd": test["max_drawdown"],
            "test_ann_vol": test["ann_vol"], "test_calmar": test["calmar"],
            "test_fees": test["cumulative_fees"], "test_borrow": test["cumulative_borrow"],
        })
        print(f"[{i:02d}/{len(grid)}] {candidate.name}: dev={dev['sharpe']:.2f} val={val['sharpe']:.2f} test={test['sharpe']:.2f}", flush=True)

    candidates = pd.DataFrame(rows)
    pool = candidates[(candidates["dev_sharpe"] > 0) & (candidates["val_sharpe"] > 0)]
    robust_selection = len(pool) > 0
    chosen_row = (pool if robust_selection else candidates).sort_values("val_sharpe", ascending=False).iloc[0]
    selected = next(c for c in grid if c.name == chosen_row["candidate"])
    candidates["selected"] = candidates["candidate"] == selected.name
    candidates = candidates.sort_values("val_sharpe", ascending=False)
    candidates.to_csv(RESULTS / "candidates.csv", index=False)

    daily = daily_by_candidate[selected.name]
    targets, audit, trades = target_cache[selected.name]
    daily.to_csv(RESULTS / "selected_daily.csv", index_label="date")
    trades.to_csv(RESULTS / "selected_trades.csv", index=False)
    audit.to_csv(RESULTS / "selected_target_audit.csv", index=False)
    weight_rows = []
    for date, weights in targets.items():
        for symbol, weight in weights.items():
            if abs(weight) > 1e-12:
                weight_rows.append({"execution_date": date, "symbol": symbol, "weight": weight})
    pd.DataFrame(weight_rows).to_csv(RESULTS / "selected_weights.csv", index=False)

    full_metrics = metrics(daily)
    test_metrics = period_metric(daily, TEST_START, end)
    val_metrics = period_metric(daily, VAL_START, VAL_END)
    dev_metrics = period_metric(daily, START, DEV_END)
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    val_returns = daily.loc[(daily.index >= pd.Timestamp(VAL_START)) & (daily.index <= pd.Timestamp(VAL_END)), "ret"]
    bootstrap = {
        "holdout": block_bootstrap_sharpe(test_returns),
        "validation": block_bootstrap_sharpe(val_returns),
        "note": "Stationary circular block bootstrap preserves short serial dependence. Bonferroni uses all 32 prespecified candidates.",
    }
    write_json(RESULTS / "bootstrap.json", bootstrap)

    yearly = yearly_table(daily)
    yearly.to_csv(RESULTS / "yearly.csv", index=False)
    monthly_returns = (1.0 + daily["ret"]).groupby(daily.index.to_period("M")).prod() - 1.0
    monthly_returns.rename("return").to_csv(RESULTS / "monthly.csv", index_label="month")

    # Fee and borrow-cost sensitivity, with parameters otherwise frozen.
    sensitivity_rows = []
    for fee in [0, 5, 10, 15, 20, 30, 50]:
        d, _, _, _ = run_candidate(data, selected, end, fee_bps=fee, borrow_apr=BASE_BORROW_APR)
        m = period_metric(d, TEST_START, end)
        sensitivity_rows.append({"test_type": "fee_bps", "value": fee, **m})
    for borrow in [0.0, 0.05, 0.10, 0.20]:
        d, _, _, _ = run_candidate(data, selected, end, fee_bps=BASE_FEE_BPS, borrow_apr=borrow)
        m = period_metric(d, TEST_START, end)
        sensitivity_rows.append({"test_type": "short_borrow_apr", "value": borrow, **m})
    for hold in sorted({max(3, selected.hold_days - 5), selected.hold_days, selected.hold_days + 5, selected.hold_days * 2}):
        altered = Candidate(selected.name, selected.family, selected.signal, int(hold), selected.quantile)
        d, _, _, _ = run_candidate(data, altered, end)
        m = period_metric(d, TEST_START, end)
        sensitivity_rows.append({"test_type": "hold_days", "value": int(hold), **m})
    for q in [0.10, 0.15, 0.20, 0.25, 0.30]:
        d, _, _, _ = run_candidate(data, selected, end, quantile=q)
        m = period_metric(d, TEST_START, end)
        sensitivity_rows.append({"test_type": "quantile", "value": q, **m})
    for delay in [0, 1, 2]:
        d, _, _, _ = run_candidate(data, selected, end, delay_days=delay)
        m = period_metric(d, TEST_START, end)
        sensitivity_rows.append({"test_type": "extra_delay_days", "value": delay, **m})
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(RESULTS / "sensitivity.csv", index=False)

    # Liquidity-threshold sensitivity requires rebuilding trailing eligibility.
    liquidity_rows = []
    for threshold in [500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000]:
        alternate = load_market_data(DATA / "daily_panel.parquet", min_daily_quote_usd=threshold)
        d, _, _, _ = run_candidate(alternate, selected, end)
        m = period_metric(d, TEST_START, end)
        liquidity_rows.append({"min_daily_quote_usd": threshold, **m})
    pd.DataFrame(liquidity_rows).to_csv(RESULTS / "liquidity_sensitivity.csv", index=False)

    # Leave-one-asset-out: remove each name before cross-sectional ranking.
    loo_rows = []
    for symbol in data.symbols:
        allowed = set(data.symbols) - {symbol}
        d, _, _, _ = run_candidate(data, selected, end, allowed_symbols=allowed)
        m = period_metric(d, TEST_START, end)
        loo_rows.append({"excluded_symbol": symbol, **m})
    loo = pd.DataFrame(loo_rows).sort_values("sharpe")
    loo.to_csv(RESULTS / "leave_one_asset_out.csv", index=False)

    make_charts(selected, daily, candidates)

    fee30 = sensitivity[(sensitivity["test_type"] == "fee_bps") & (sensitivity["value"] == 30)]
    fee30_sharpe = float(fee30["sharpe"].iloc[0]) if len(fee30) else np.nan
    checks = {
        "positive_development": bool(dev_metrics["sharpe"] > 0),
        "positive_validation": bool(val_metrics["sharpe"] > 0),
        "positive_holdout": bool(test_metrics["sharpe"] > 0),
        "holdout_sharpe_at_least_0_5": bool(test_metrics["sharpe"] >= 0.5),
        "holdout_bootstrap_p_below_0_05": bool((bootstrap["holdout"].get("p_sharpe_positive") or 1) < 0.05),
        "holdout_bonferroni_p_below_0_10": bool((bootstrap["holdout"].get("bonferroni_p") or 1) < 0.10),
        "positive_holdout_at_30bps": bool(fee30_sharpe > 0),
        "loo_5th_percentile_positive": bool(loo["sharpe"].quantile(0.05) > 0),
        "positive_at_least_3_of_4_recent_calendar_years": bool((yearly[yearly["year"] >= 2023]["total_return"] > 0).sum() >= 3),
        "selection_pool_nonempty": bool(robust_selection),
    }
    conclusion = "REPEATABLE-EDGE CANDIDATE (still paper-trade before live use)" if all(checks.values()) else "NO FULLY VALIDATED REPEATABLE EDGE"
    summary = {
        "conclusion": conclusion,
        "selected_candidate": selected.__dict__,
        "selection_used_holdout": False,
        "development": dev_metrics, "validation": val_metrics,
        "holdout": test_metrics, "full_period": full_metrics,
        "bootstrap": bootstrap, "checks": checks,
        "fee30_holdout_sharpe": fee30_sharpe,
        "loo_sharpe_min": float(loo["sharpe"].min()),
        "loo_sharpe_5th_percentile": float(loo["sharpe"].quantile(0.05)),
        "loo_sharpe_median": float(loo["sharpe"].median()),
        "data_directory_bytes": sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file()),
        "project_directory_bytes": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()),
    }
    write_json(RESULTS / "summary.json", summary)

    report = f"""# Crypto alpha research result

**Conclusion: {conclusion}.**

Selected without looking at the holdout: **{selected.name}** ({selected.signal}, {selected.hold_days}-day holding period, top/bottom {selected.quantile:.0%}).

## Period results (net of {BASE_FEE_BPS:g} bps one-way fees and {BASE_BORROW_APR:.0%} annual short borrow)

{markdown_table(pd.DataFrame([
    {"period": "Development 2021-04..2022-12", **{k: dev_metrics[k] for k in ["sharpe", "cagr", "ann_vol", "max_drawdown", "calmar"]}},
    {"period": "Validation 2023..2024", **{k: val_metrics[k] for k in ["sharpe", "cagr", "ann_vol", "max_drawdown", "calmar"]}},
    {"period": "Holdout 2025..2026-10", **{k: test_metrics[k] for k in ["sharpe", "cagr", "ann_vol", "max_drawdown", "calmar"]}},
    {"period": "Full 2021-04..2026-10", **{k: full_metrics[k] for k in ["sharpe", "cagr", "ann_vol", "max_drawdown", "calmar"]}},
]))}

## Statistical checks

- Holdout 7-day block-bootstrap Sharpe 95% interval: {bootstrap['holdout']['sharpe_ci_2_5']:.3f} to {bootstrap['holdout']['sharpe_ci_97_5']:.3f}.
- Holdout one-sided bootstrap p: {bootstrap['holdout']['p_sharpe_positive']:.4f}; Bonferroni p across {len(grid)} candidates: {bootstrap['holdout']['bonferroni_p']:.4f}.
- Holdout HAC t-stat (7 lags): {bootstrap['holdout']['hac_tstat_7d']:.2f}.
- Holdout Sharpe at 30 bps fees: {fee30_sharpe:.3f}.
- Leave-one-asset-out holdout Sharpe: min {loo['sharpe'].min():.3f}, 5th percentile {loo['sharpe'].quantile(0.05):.3f}, median {loo['sharpe'].median():.3f}.

## Acceptance checks

{markdown_table(pd.DataFrame([{"check": k, "passed": v} for k, v in checks.items()]))}

## Important limitations

This is a historical research result, not a guarantee or live-trading recommendation. Spot shorting assumes margin/borrow availability; the modeled borrow rate may differ by asset and venue. Binance klines do not provide historical order-book depth, so slippage is represented by fee sensitivity rather than a full market-impact model. Failed and delisted assets are included, but unresolved terminal prices are conservatively charged an exit fee at their last mark. Taxes, exchange outages, and venue-specific trading restrictions are not modeled.

Reproduce with `.venv\\Scripts\\python.exe run_research.py`. Raw data and all metrics are stored under `data/` and `results/`.
"""
    (RESULTS / "REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
