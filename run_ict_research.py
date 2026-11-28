"""Pre-registered ICT-concept strategy research (FVG, liquidity sweeps, BOS, premium/discount)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import (
    DEV_END, START, TEST_START, VAL_END, VAL_START, block_bootstrap_sharpe,
    period_metric, write_json, yearly_table,
)
from strategy_lab import Candidate, load_market_data, make_execution_dates, make_targets, metrics, simulate


def add_ict_signals(data) -> None:
    close, high, low = data.close, data.high, data.low
    prior_high = high.shift(1).rolling(20, min_periods=15).max()
    prior_low = low.shift(1).rolling(20, min_periods=15).min()

    # Fair value gap formed on the prior bar and revisited today.
    bull_gap = (low.shift(1) > high.shift(2)) & (high.shift(1) > high.shift(2))
    bear_gap = (high.shift(1) < low.shift(2)) & (low.shift(1) < low.shift(2))
    bull_fill = bull_gap & (close <= high.shift(2) * 1.005)
    bear_fill = bear_gap & (close >= low.shift(2) * 0.995)
    fvg = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    fvg = fvg.mask(bull_fill, -np.abs(close - high.shift(2)) / close)
    fvg = fvg.mask(bear_fill, np.abs(close - low.shift(2)) / close)

    # Liquidity sweep: take out prior extreme then close back inside.
    sweep_low = (low < prior_low) & (close > prior_low)
    sweep_high = (high > prior_high) & (close < prior_high)
    sweep = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    sweep = sweep.mask(sweep_low, 1.0)
    sweep = sweep.mask(sweep_high, -1.0)

    # Break of structure: close beyond the prior 20-day swing extreme.
    bos = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    bos = bos.mask(close > prior_high, 1.0)
    bos = bos.mask(close < prior_low, -1.0)

    # Premium/discount relative to the 50% of the 20-day range.
    range20 = (prior_high - prior_low).replace(0, np.nan)
    midpoint = (prior_high + prior_low) / 2.0
    premium_discount = -(close - midpoint) / range20

    data.signals.update({
        "fvg_fill": fvg,
        "liquidity_sweep": sweep,
        "break_of_structure": bos,
        "premium_discount": premium_discount,
    })


def grid() -> list[Candidate]:
    return [
        Candidate(f"{signal}_h{hold}", "ict", signal, hold, 0.10)
        for signal in ["fvg_fill", "liquidity_sweep", "break_of_structure", "premium_discount"]
        for hold in [3, 5, 10]
    ]


def run_one(data, candidate, end, fee_bps=15.0):
    execution_dates = make_execution_dates(data, START, end, candidate.hold_days)
    targets, audit = make_targets(data, candidate.signal, execution_dates, candidate.quantile, min_per_side=4)
    daily, trades = simulate(
        data, targets, candidate.hold_days, fee_bps=fee_bps,
        short_borrow_apr=0.05, start=START, end=end,
    )
    return daily, trades, targets, audit


def main() -> None:
    design = RESULTS / "ict_design.json"
    if not design.exists():
        raise SystemExit("ICT design not pre-registered")
    data = load_market_data(DATA / "daily_panel.parquet")
    add_ict_signals(data)
    end = data.dates[-1].strftime("%Y-%m-%d")
    candidates = grid()
    rows, cached = [], {}
    for candidate in candidates:
        daily, trades, targets, audit = run_one(data, candidate, end)
        cached[candidate.name] = (daily, trades, targets, audit)
        dev = period_metric(daily, START, DEV_END)
        val = period_metric(daily, VAL_START, VAL_END)
        test = period_metric(daily, TEST_START, end)
        rows.append({
            "candidate": candidate.name, "signal": candidate.signal, "hold_days": candidate.hold_days,
            "dev_sharpe": dev["sharpe"], "val_sharpe": val["sharpe"], "test_sharpe": test["sharpe"],
            "test_cagr": test["cagr"], "test_max_dd": test["max_drawdown"],
            "test_fees": test["cumulative_fees"], "test_borrow": test["cumulative_borrow"],
        })
        print(f"{candidate.name}: dev={dev['sharpe']:.2f} val={val['sharpe']:.2f} test={test['sharpe']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    pool = frame[(frame["dev_sharpe"] > 0) & (frame["val_sharpe"] > 0)]
    chosen = (pool if len(pool) else frame).sort_values("val_sharpe", ascending=False).iloc[0]
    selected = next(c for c in candidates if c.name == chosen["candidate"])
    frame["selected"] = frame["candidate"] == chosen["candidate"]
    frame.to_csv(RESULTS / "ict_candidates.csv", index=False)
    daily, trades, targets, audit = cached[chosen["candidate"]]
    daily.to_csv(RESULTS / "ict_selected_daily.csv", index_label="date")
    trades.to_csv(RESULTS / "ict_selected_trades.csv", index=False)
    audit.to_csv(RESULTS / "ict_target_audit.csv", index=False)
    dev = period_metric(daily, START, DEV_END)
    val = period_metric(daily, VAL_START, VAL_END)
    test = period_metric(daily, TEST_START, end)
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    bootstrap = block_bootstrap_sharpe(test_returns)
    bootstrap["bonferroni_p"] = min(1.0, bootstrap["p_sharpe_positive"] * len(candidates))
    fee_rows = []
    for fee in [0, 5, 15, 30, 50]:
        alt, _, _, _ = run_one(data, selected, end, fee_bps=fee)
        fee_rows.append({"fee_bps": fee, **period_metric(alt, TEST_START, end)})
    fee_table = pd.DataFrame(fee_rows)
    fee_table.to_csv(RESULTS / "ict_fee_sensitivity.csv", index=False)
    checks = {
        "positive_dev": bool(dev["sharpe"] > 0), "positive_val": bool(val["sharpe"] > 0),
        "positive_test": bool(test["sharpe"] > 0),
        "test_sharpe_at_least_0_5": bool(test["sharpe"] >= 0.5),
        "bootstrap_p_below_0_05": bool(bootstrap["p_sharpe_positive"] < 0.05),
        "bonferroni_below_0_10": bool(bootstrap["bonferroni_p"] < 0.10),
        "positive_at_30bps": bool(fee_table.loc[fee_table["fee_bps"] == 30, "sharpe"].iloc[0] > 0),
        "selection_pool_nonempty": bool(len(pool) > 0),
    }
    summary = {
        "conclusion": "REPEATABLE ICT CANDIDATE" if all(checks.values()) else "NO ICT EDGE",
        "selected": selected.__dict__, "development": dev, "validation": val, "holdout": test,
        "bootstrap": bootstrap, "checks": checks,
        "yearly": yearly_table(daily).to_dict("records"),
    }
    write_json(RESULTS / "ict_summary.json", summary)
    print(f"\nSelected: {chosen['candidate']} | {summary['conclusion']}")
    print(frame.sort_values("val_sharpe", ascending=False).to_string(index=False))
    print(f"Holdout Sharpe={test['sharpe']:.3f} p={bootstrap['p_sharpe_positive']:.4f} bonf={bootstrap['bonferroni_p']:.4f}")


if __name__ == "__main__":
    main()
