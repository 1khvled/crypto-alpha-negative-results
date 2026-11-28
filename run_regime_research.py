"""Exploratory adaptive regime strategy (momentum in uptrends, reversal in downtrends).

Because this family was added after the initial frozen grid, its results must be
labelled exploratory; it cannot claim the same untouched-holdout status.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import (
    DEV_END, START, TEST_START, VAL_END, VAL_START,
    block_bootstrap_sharpe, markdown_table, period_metric, write_json, yearly_table,
)
from strategy_lab import Candidate, load_market_data, metrics, simulate, make_execution_dates, make_targets


def add_regime_signals(data) -> None:
    market_return = data.daily_return.median(axis=1, skipna=True).fillna(0.0)
    market_index = (1.0 + market_return).cumprod()
    trend90 = market_index / market_index.shift(90) - 1.0
    uptrend = trend90 > 0
    ret7 = data.signals["reversal_7d"] * -1.0
    ret30 = data.signals["momentum_30d"]
    ret90 = data.signals["momentum_90d"]
    data.signals.update({
        "adaptive_mom30_rev7": ret30.where(uptrend, -ret7),
        "adaptive_mom90_rev7": ret90.where(uptrend, -ret7),
        "adaptive_momcombo_rev7": data.signals["momentum_combo"].where(uptrend, -ret7),
        "trend_flipped_mom30": ret30 * np.sign(trend90).where(trend90.notna(), 0.0),
    })


def grid():
    return [
        Candidate(f"{signal}_h{hold}", "adaptive_regime", signal, hold, 0.20)
        for signal in ["adaptive_mom30_rev7", "adaptive_mom90_rev7", "adaptive_momcombo_rev7", "trend_flipped_mom30"]
        for hold in [5, 10, 20, 40]
    ]


def run_one(data, candidate, end):
    execution_dates = make_execution_dates(data, START, end, candidate.hold_days)
    targets, audit = make_targets(data, candidate.signal, execution_dates, candidate.quantile)
    daily, trades = simulate(
        data, targets, candidate.hold_days, fee_bps=15.0,
        short_borrow_apr=0.05, start=START, end=end,
    )
    return daily, trades, targets, audit


def main() -> None:
    data = load_market_data(DATA / "daily_panel.parquet")
    add_regime_signals(data)
    end = data.dates[-1].strftime("%Y-%m-%d")
    candidates = grid()
    write_json(RESULTS / "regime_design.json", {
        "status": "EXPLORATORY - added after initial frozen grid",
        "candidates": [c.__dict__ for c in candidates],
        "rule": "Cross-sectional momentum when 90d equal-weight alt-market trend is positive; 7d reversal otherwise.",
    })
    rows, cached = [], {}
    for candidate in candidates:
        daily, trades, targets, audit = run_one(data, candidate, end)
        cached[candidate.name] = daily
        dev = period_metric(daily, START, DEV_END)
        val = period_metric(daily, VAL_START, VAL_END)
        test = period_metric(daily, TEST_START, end)
        rows.append({
            "candidate": candidate.name, "signal": candidate.signal, "hold_days": candidate.hold_days,
            "dev_sharpe": dev["sharpe"], "val_sharpe": val["sharpe"],
            "test_sharpe": test["sharpe"], "test_cagr": test["cagr"],
            "test_max_dd": test["max_drawdown"], "test_calmar": test["calmar"],
        })
        print(f"{candidate.name}: dev={dev['sharpe']:.2f} val={val['sharpe']:.2f} test={test['sharpe']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    pool = frame[(frame["dev_sharpe"] > 0) & (frame["val_sharpe"] > 0)]
    chosen = (pool if len(pool) else frame).sort_values("val_sharpe", ascending=False).iloc[0]
    selected = next(c for c in candidates if c.name == chosen["candidate"])
    frame["selected"] = frame["candidate"] == chosen["candidate"]
    frame.to_csv(RESULTS / "regime_candidates.csv", index=False)
    daily = cached[chosen["candidate"]]
    daily.to_csv(RESULTS / "regime_selected_daily.csv", index_label="date")
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    bootstrap = {"holdout": block_bootstrap_sharpe(test_returns), "trials": len(candidates)}
    write_json(RESULTS / "regime_summary.json", {
        "status": "exploratory", "selected": selected.__dict__,
        "development": period_metric(daily, START, DEV_END),
        "validation": period_metric(daily, VAL_START, VAL_END),
        "holdout": period_metric(daily, TEST_START, end),
        "full": metrics(daily), "yearly": yearly_table(daily).to_dict("records"),
        "bootstrap": bootstrap,
    })
    print(f"\nExploratory selected: {chosen['candidate']}")
    print(frame.sort_values("val_sharpe", ascending=False).to_string(index=False))
    print(f"Holdout Sharpe: {period_metric(daily, TEST_START, end)['sharpe']:.3f}")
    print(f"Bootstrap p: {bootstrap['holdout']['p_sharpe_positive']:.4f}")


if __name__ == "__main__":
    main()
