"""Pre-registered intraday order-flow imbalance strategy search.

Design is frozen in results/orderflow_design.json before any evaluation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import (
    DEV_END, START, TEST_START, VAL_END, VAL_START, block_bootstrap_sharpe,
    period_metric, write_json, yearly_table,
)
from strategy_lab import (
    Candidate, MarketData, hac_tstat, make_execution_dates, make_targets,
    metrics, simulate,
)

FEE_BPS = 15.0
BORROW_APR = 0.05
TRIALS = 60


def load_orderflow_data() -> MarketData:
    panel = pd.read_parquet(DATA / "daily_panel.parquet")
    flow = pd.read_parquet(DATA / "orderflow_daily.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    flow["date"] = pd.to_datetime(flow["date"])
    merged = panel.merge(flow, on=["date", "symbol"], how="inner", validate="one_to_one")
    symbols = sorted(merged["symbol"].unique().tolist())
    dates = pd.date_range(merged["date"].min(), merged["date"].max(), freq="D")

    def wide(column: str) -> pd.DataFrame:
        return merged.pivot(index="date", columns="symbol", values=column).reindex(
            index=dates, columns=symbols
        ).astype(float)

    open_ = wide("open")
    close = wide("close")
    quote_volume = wide("quote_volume")
    daily_return = close.pct_change(fill_method=None)
    vol20 = daily_return.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(365.0)
    qv30 = quote_volume.rolling(30, min_periods=20).median()
    coverage20 = close.notna().rolling(20, min_periods=15).sum()
    eligible = (
        close.notna() & (qv30 >= 2_000_000) & (coverage20 >= 15)
        & np.isfinite(vol20) & (vol20 >= 0.05)
    )
    last4 = wide("ofi_last4")
    first4 = wide("ofi_first4")
    full = wide("ofi_full")
    trend = wide("ofi_trend")
    close_vs_full = wide("ofi_close_vs_full")
    signals = {
        "ofi_last4_reversal": -last4,
        "ofi_last4_continuation": last4,
        "ofi_first4_reversal": -first4,
        "ofi_trend_reversal": -trend,
        "ofi_trend_continuation": trend,
        "ofi_close_vs_full_reversal": -close_vs_full,
    }
    return MarketData(
        dates=dates, symbols=symbols, open=open_, high=close, low=close, close=close,
        quote_volume=quote_volume, taker_buy_ratio=(last4 + 1.0) / 2.0,
        daily_return=daily_return, vol20=vol20, eligible=eligible, signals=signals,
    )


def candidate_grid() -> list[Candidate]:
    signals = [
        "ofi_last4_reversal", "ofi_last4_continuation", "ofi_first4_reversal",
        "ofi_trend_reversal", "ofi_trend_continuation", "ofi_close_vs_full_reversal",
    ]
    return [
        Candidate(f"{signal}_h{hold}_q{q:.2f}", "orderflow", signal, hold, q)
        for signal in signals
        for hold in [1, 2, 3, 5, 10]
        for q in [0.10, 0.20]
    ]


def run_one(data: MarketData, candidate: Candidate, end: str, fee_bps=FEE_BPS, borrow=BORROW_APR,
            allowed_symbols=None):
    execution_dates = make_execution_dates(data, START, end, candidate.hold_days)
    targets, audit = make_targets(
        data, candidate.signal, execution_dates, candidate.quantile,
        allowed_symbols=allowed_symbols,
    )
    daily, trades = simulate(
        data, targets, candidate.hold_days, fee_bps=fee_bps,
        short_borrow_apr=borrow, start=START, end=end,
    )
    return daily, trades, targets, audit


def main() -> None:
    design_path = RESULTS / "orderflow_design.json"
    if not design_path.exists():
        raise SystemExit("Pre-registration missing; create orderflow_design.json before running")
    data = load_orderflow_data()
    end = data.dates[-1].strftime("%Y-%m-%d")
    grid = candidate_grid()
    if len(grid) != TRIALS:
        raise RuntimeError(f"Grid size {len(grid)} does not match registered {TRIALS}")
    rows, cached = [], {}
    for i, candidate in enumerate(grid, 1):
        daily, trades, targets, audit = run_one(data, candidate, end)
        cached[candidate.name] = (daily, trades, targets, audit)
        dev = period_metric(daily, START, DEV_END)
        val = period_metric(daily, VAL_START, VAL_END)
        test = period_metric(daily, TEST_START, end)
        rows.append({
            "candidate": candidate.name, "signal": candidate.signal,
            "hold_days": candidate.hold_days, "quantile": candidate.quantile,
            "dev_sharpe": dev["sharpe"], "val_sharpe": val["sharpe"],
            "test_sharpe": test["sharpe"], "test_cagr": test["cagr"],
            "test_max_dd": test["max_drawdown"], "test_calmar": test["calmar"],
            "test_fees": test["cumulative_fees"], "test_borrow": test["cumulative_borrow"],
            "test_turnover": test["avg_turnover"],
        })
        print(f"[{i:02d}/{len(grid)}] {candidate.name}: dev={dev['sharpe']:.2f} val={val['sharpe']:.2f} test={test['sharpe']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    pool = frame[(frame["dev_sharpe"] > 0) & (frame["val_sharpe"] > 0)]
    selection_pool_nonempty = len(pool) > 0
    chosen = (pool if selection_pool_nonempty else frame).sort_values("val_sharpe", ascending=False).iloc[0]
    selected = next(c for c in grid if c.name == chosen["candidate"])
    frame["selected"] = frame["candidate"] == chosen["candidate"]
    frame = frame.sort_values("val_sharpe", ascending=False)
    frame.to_csv(RESULTS / "orderflow_candidates.csv", index=False)
    daily, trades, targets, audit = cached[chosen["candidate"]]
    daily.to_csv(RESULTS / "orderflow_selected_daily.csv", index_label="date")
    trades.to_csv(RESULTS / "orderflow_selected_trades.csv", index=False)
    audit.to_csv(RESULTS / "orderflow_target_audit.csv", index=False)
    weight_rows = [
        {"execution_date": date, "symbol": symbol, "weight": weight}
        for date, weights in targets.items()
        for symbol, weight in weights.items()
        if abs(weight) > 1e-12
    ]
    pd.DataFrame(weight_rows).to_csv(RESULTS / "orderflow_selected_weights.csv", index=False)

    dev_metrics = period_metric(daily, START, DEV_END)
    val_metrics = period_metric(daily, VAL_START, VAL_END)
    test_metrics = period_metric(daily, TEST_START, end)
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    bootstrap = block_bootstrap_sharpe(test_returns)
    bootstrap["bonferroni_trials"] = TRIALS
    bootstrap["bonferroni_p"] = min(1.0, bootstrap["p_sharpe_positive"] * TRIALS)
    bootstrap["hac_tstat_7d"] = hac_tstat(test_returns, 7)
    write_json(RESULTS / "orderflow_bootstrap.json", bootstrap)

    yearly = yearly_table(daily)
    yearly.to_csv(RESULTS / "orderflow_yearly.csv", index=False)

    sensitivity_rows = []
    for fee in [0, 5, 15, 30, 50]:
        alt, _, _, _ = run_one(data, selected, end, fee_bps=fee)
        sensitivity_rows.append({"test_type": "fee_bps", "value": fee, **period_metric(alt, TEST_START, end)})
    for hold in sorted({max(1, selected.hold_days - 2), selected.hold_days, selected.hold_days + 2}):
        altered = Candidate(selected.name, selected.family, selected.signal, int(hold), selected.quantile)
        alt, _, _, _ = run_one(data, altered, end)
        sensitivity_rows.append({"test_type": "hold_days", "value": int(hold), **period_metric(alt, TEST_START, end)})
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(RESULTS / "orderflow_sensitivity.csv", index=False)

    loo_rows = []
    for symbol in data.symbols:
        alt, _, _, _ = run_one(data, selected, end, allowed_symbols=set(data.symbols) - {symbol})
        loo_rows.append({"excluded_symbol": symbol, **period_metric(alt, TEST_START, end)})
    loo = pd.DataFrame(loo_rows).sort_values("sharpe")
    loo.to_csv(RESULTS / "orderflow_leave_one_asset_out.csv", index=False)

    fee30 = float(sensitivity.loc[(sensitivity["test_type"] == "fee_bps") & (sensitivity["value"] == 30), "sharpe"].iloc[0])
    checks = {
        "positive_development": bool(dev_metrics["sharpe"] > 0),
        "positive_validation": bool(val_metrics["sharpe"] > 0),
        "positive_holdout": bool(test_metrics["sharpe"] > 0),
        "holdout_sharpe_at_least_0_5": bool(test_metrics["sharpe"] >= 0.5),
        "holdout_bootstrap_p_below_0_05": bool(bootstrap["p_sharpe_positive"] < 0.05),
        "holdout_bonferroni_p_below_0_10": bool(bootstrap["bonferroni_p"] < 0.10),
        "positive_at_30bps": bool(fee30 > 0),
        "loo_5th_percentile_positive": bool(loo["sharpe"].quantile(0.05) > 0),
        "selection_pool_nonempty": bool(selection_pool_nonempty),
    }
    conclusion = "REPEATABLE-ORDERFLOW EDGE CANDIDATE" if all(checks.values()) else "NO VALIDATED ORDERFLOW EDGE"
    summary = {
        "status": "pre-registered order-flow search",
        "conclusion": conclusion, "selected": selected.__dict__,
        "development": dev_metrics, "validation": val_metrics,
        "holdout": test_metrics, "full": metrics(daily),
        "bootstrap": bootstrap, "checks": checks,
        "fee30_holdout_sharpe": fee30,
        "loo_min": float(loo["sharpe"].min()),
        "loo_5th": float(loo["sharpe"].quantile(0.05)),
        "loo_median": float(loo["sharpe"].median()),
        "yearly": yearly.to_dict("records"),
    }
    write_json(RESULTS / "orderflow_summary.json", summary)
    print(f"\nSelected: {chosen['candidate']} | {conclusion}")
    print(frame.head(20).to_string(index=False))
    print(f"Holdout Sharpe={test_metrics['sharpe']:.3f} p={bootstrap['p_sharpe_positive']:.4f} bonf={bootstrap['bonferroni_p']:.4f}")


if __name__ == "__main__":
    main()
