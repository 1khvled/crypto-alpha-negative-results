"""GitHub-inspired pairs residual mean-reversion research under our strict protocol.

Inspired by public cointegration/pairs-arbitrage repos, but re-implemented with
the frozen mid-cap universe, next-open execution, costs, bootstrap, and holdout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import (
    DEV_END, START, TEST_START, VAL_END, VAL_START, block_bootstrap_sharpe,
    period_metric, write_json, yearly_table,
)
from strategy_lab import Candidate, load_market_data, make_execution_dates, metrics, simulate


def grid() -> list[Candidate]:
    return [
        Candidate(f"pairs_w{w}_z{z}_h{h}", "pairs_residual", f"w{w}_z{z}", h, 0.20)
        for w in [60, 90] for z in [1.5, 2.0] for h in [5, 10, 20]
    ]


def make_pair_targets(data, window: int, entry_z: float, hold: int, end: str):
    log_price = np.log(data.close.replace(0, np.nan))
    dates = data.dates
    targets = {}
    for execution_date in make_execution_dates(data, START, end, hold):
        signal_date = execution_date - pd.Timedelta(days=1)
        if signal_date not in dates:
            continue
        history = log_price.loc[:signal_date].tail(window).dropna(axis=1, thresh=window // 2)
        if len(history) < window // 2 or history.shape[1] < 5:
            continue
        eligible = data.eligible.loc[signal_date, history.columns]
        history = history.loc[:, eligible[eligible].index]
        if history.shape[1] < 5:
            continue
        corr = history.corr()
        pairs = []
        symbols = list(history.columns)
        for a_idx, a in enumerate(symbols):
            for b in symbols[a_idx + 1:]:
                c = corr.loc[a, b]
                if np.isfinite(c) and abs(c) >= 0.80:
                    x, y = history[a].to_numpy(), history[b].to_numpy()
                    beta = float(np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1)) if np.var(y) > 0 else np.nan
                    if not np.isfinite(beta):
                        continue
                    spread = x - beta * y
                    z = float((spread[-1] - spread.mean()) / spread.std(ddof=1)) if spread.std(ddof=1) > 0 else np.nan
                    if np.isfinite(z) and abs(z) >= entry_z:
                        pairs.append((abs(z), a, b, beta, z))
        if not pairs:
            targets[execution_date] = pd.Series(0.0, index=data.symbols)
            continue
        pairs.sort(reverse=True)
        pairs = pairs[:10]
        weights = pd.Series(0.0, index=data.symbols)
        for _, a, b, beta, z in pairs:
            sign = -1.0 if z > 0 else 1.0  # short stretched spread, long depressed spread
            weights[a] += sign * 0.5 / len(pairs)
            weights[b] -= sign * 0.5 * abs(beta) / len(pairs)
        weights -= weights.mean()
        gross = float(weights.abs().sum())
        if gross > 0:
            weights /= gross
        targets[execution_date] = weights
    return targets


def run_one(data, candidate, end, fee_bps=15.0):
    window, entry_z = 60 if "w60" in candidate.signal else 90, 1.5 if "z1.5" in candidate.signal else 2.0
    targets = make_pair_targets(data, window, entry_z, candidate.hold_days, end)
    daily, trades = simulate(
        data, targets, candidate.hold_days, fee_bps=fee_bps,
        short_borrow_apr=0.05, start=START, end=end,
    )
    return daily, trades


def main() -> None:
    design = RESULTS / "pairs_design.json"
    if not design.exists():
        raise SystemExit("pairs design not pre-registered")
    data = load_market_data(DATA / "daily_panel.parquet")
    end = data.dates[-1].strftime("%Y-%m-%d")
    candidates = grid()
    rows, cached = [], {}
    for candidate in candidates:
        daily, trades = run_one(data, candidate, end)
        cached[candidate.name] = daily
        dev = period_metric(daily, START, DEV_END)
        val = period_metric(daily, VAL_START, VAL_END)
        test = period_metric(daily, TEST_START, end)
        rows.append({
            "candidate": candidate.name, "window": candidate.signal.split("_")[0],
            "entry_z": candidate.signal.split("_")[1], "hold_days": candidate.hold_days,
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
    frame.to_csv(RESULTS / "pairs_candidates.csv", index=False)
    daily = cached[chosen["candidate"]]
    daily.to_csv(RESULTS / "pairs_selected_daily.csv", index_label="date")
    dev = period_metric(daily, START, DEV_END)
    val = period_metric(daily, VAL_START, VAL_END)
    test = period_metric(daily, TEST_START, end)
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    bootstrap = block_bootstrap_sharpe(test_returns)
    bootstrap["bonferroni_p"] = min(1.0, bootstrap["p_sharpe_positive"] * len(candidates))
    fee_rows = []
    for fee in [0, 5, 15, 30, 50]:
        alt, _ = run_one(data, selected, end, fee_bps=fee)
        fee_rows.append({"fee_bps": fee, **period_metric(alt, TEST_START, end)})
    fee_table = pd.DataFrame(fee_rows)
    fee_table.to_csv(RESULTS / "pairs_fee_sensitivity.csv", index=False)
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
        "conclusion": "REPEATABLE PAIRS CANDIDATE" if all(checks.values()) else "NO PAIRS EDGE",
        "selected": selected.__dict__, "development": dev, "validation": val, "holdout": test,
        "bootstrap": bootstrap, "checks": checks,
        "yearly": yearly_table(daily).to_dict("records"),
    }
    write_json(RESULTS / "pairs_summary.json", summary)
    print(f"\nSelected: {chosen['candidate']} | {summary['conclusion']}")
    print(frame.sort_values("val_sharpe", ascending=False).to_string(index=False))
    print(f"Holdout Sharpe={test['sharpe']:.3f} p={bootstrap['p_sharpe_positive']:.4f} bonf={bootstrap['bonferroni_p']:.4f}")


if __name__ == "__main__":
    main()
