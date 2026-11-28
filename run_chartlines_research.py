"""Pre-registered 'chart lines' strategy research.

Algorithmic equivalents of lines traders draw: support/resistance from prior
swing highs/lows, psychological round-number levels, classic floor pivots,
and Donchian channel boundaries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import (
    DEV_END, START, TEST_START, VAL_END, VAL_START, block_bootstrap_sharpe,
    period_metric, write_json, yearly_table,
)
from strategy_lab import Candidate, load_market_data, make_execution_dates, make_targets, metrics, simulate

TRIALS = 12


def add_chart_signals(data) -> None:
    close, high, low = data.close, data.high, data.low
    low20, high20 = low.rolling(20, min_periods=15).min(), high.rolling(20, min_periods=15).max()
    data.signals.update({
        # Positive when close sits near the lower channel line (support).
        "support_line": (high20 + low20 - 2.0 * close) / (high20 - low20).replace(0, np.nan),
        # Price above its nearest round level treats it as support; below as resistance.
        "round_number_line": round_number_signal(close),
        # Classic floor pivot from the previous session's H/L/C.
        "floor_pivot": (close - (high.shift(1) + low.shift(1) + close.shift(1)) / 3.0) / close,
        # Donchian position inverted: +1 at lower boundary, -1 at upper boundary.
        "donchian_line": -((close - (high20 + low20) / 2.0) / ((high20 - low20) / 2.0).replace(0, np.nan)),
    })


def round_number_signal(close: pd.DataFrame) -> pd.DataFrame:
    log10 = np.log10(close.where(close > 0))
    tick = np.power(10.0, np.floor(log10) - 1.0)
    nearest = (close / tick).round() * tick
    distance = (close - nearest) / close
    return np.sign(distance) * (-np.abs(distance))


def grid() -> list[Candidate]:
    signals = ["support_line", "round_number_line", "floor_pivot", "donchian_line"]
    return [
        Candidate(f"{signal}_h{hold}", "chart_lines", signal, hold, 0.20)
        for signal in signals for hold in [5, 10, 20]
    ]


def run_one(data, candidate, end, fee_bps=15.0):
    execution_dates = make_execution_dates(data, START, end, candidate.hold_days)
    targets, audit = make_targets(data, candidate.signal, execution_dates, candidate.quantile)
    daily, trades = simulate(
        data, targets, candidate.hold_days, fee_bps=fee_bps,
        short_borrow_apr=0.05, start=START, end=end,
    )
    return daily, trades, targets, audit


def main() -> None:
    design = RESULTS / "chartlines_design.json"
    if not design.exists():
        raise SystemExit("Chart-lines design not pre-registered")
    data = load_market_data(DATA / "daily_panel.parquet")
    add_chart_signals(data)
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
    frame.to_csv(RESULTS / "chartlines_candidates.csv", index=False)
    daily, trades, targets, audit = cached[chosen["candidate"]]
    daily.to_csv(RESULTS / "chartlines_selected_daily.csv", index_label="date")
    trades.to_csv(RESULTS / "chartlines_selected_trades.csv", index=False)
    audit.to_csv(RESULTS / "chartlines_target_audit.csv", index=False)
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
    fee_table.to_csv(RESULTS / "chartlines_fee_sensitivity.csv", index=False)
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
        "conclusion": "REPEATABLE CHART-LINE CANDIDATE" if all(checks.values()) else "NO CHART-LINE EDGE",
        "selected": selected.__dict__, "development": dev, "validation": val, "holdout": test,
        "bootstrap": bootstrap, "checks": checks,
        "yearly": yearly_table(daily).to_dict("records"),
    }
    write_json(RESULTS / "chartlines_summary.json", summary)
    print(f"\nSelected: {chosen['candidate']} | {summary['conclusion']}")
    print(frame.sort_values("val_sharpe", ascending=False).to_string(index=False))
    print(f"Holdout Sharpe={test['sharpe']:.3f} p={bootstrap['p_sharpe_positive']:.4f} bonf={bootstrap['bonferroni_p']:.4f}")


if __name__ == "__main__":
    main()
