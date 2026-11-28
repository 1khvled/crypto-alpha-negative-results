"""Pre-registered cross-venue perp relative-value research (Binance vs Bybit)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import block_bootstrap_sharpe, period_metric, write_json, yearly_table
from strategy_lab import (
    Candidate, MarketData, hac_tstat, make_execution_dates, make_targets, metrics,
)

# Pre-evaluation amendment: Bybit perps in this universe list from 2024-02.
START = "2024-03-01"
DEV_END = "2024-12-31"
VAL_START = "2025-01-01"
VAL_END = "2025-06-30"
TEST_START = "2025-07-01"

BASE_FEE_BPS = 10.0  # two perp legs at 5 bps each, per one-way rebalance


def load_crossvenue() -> dict:
    binance = pd.read_parquet(DATA / "futures_daily_panel.parquet")
    bybit = pd.read_parquet(DATA / "bybit_daily_panel.parquet")
    binance = binance[["date", "symbol", "open", "close", "quote_volume", "funding_sum", "funding_count"]].rename(
        columns={"open": "b_open", "close": "b_close", "quote_volume": "b_qv",
                 "funding_sum": "b_fund", "funding_count": "b_count"}
    )
    bybit = bybit[["date", "symbol", "open", "close", "turnover", "funding_sum", "funding_count"]].rename(
        columns={"open": "y_open", "close": "y_close", "turnover": "y_qv",
                 "funding_sum": "y_fund", "funding_count": "y_count"}
    )
    merged = binance.merge(bybit, on=["date", "symbol"], how="inner", validate="one_to_one")
    merged["date"] = pd.to_datetime(merged["date"])
    symbols = sorted(merged["symbol"].unique().tolist())
    dates = pd.date_range(merged["date"].min(), merged["date"].max(), freq="D")

    def wide(column):
        return merged.pivot(index="date", columns="symbol", values=column).reindex(index=dates, columns=symbols).astype(float)

    b_open, y_open = wide("b_open"), wide("y_open")
    b_close, y_close = wide("b_close"), wide("y_close")
    b_fund, y_fund = wide("b_fund").fillna(0.0), wide("y_fund").fillna(0.0)
    b_qv, y_qv = wide("b_qv"), wide("y_qv")
    b_count, y_count = wide("b_count").fillna(0), wide("y_count").fillna(0)
    b_ret = b_open.pct_change(fill_method=None)
    y_ret = y_open.pct_change(fill_method=None)
    # s=+1: long Binance perp, short Bybit perp.
    pair_ret = b_ret - y_ret - b_fund + y_fund
    vol20 = pair_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(365.0)
    eligible = (
        b_open.notna() & y_open.notna() & b_close.notna() & y_close.notna()
        & (b_qv.rolling(30, min_periods=20).median() >= 2_000_000)
        & (y_qv.rolling(30, min_periods=20).median() >= 2_000_000)
        & (b_count.rolling(30, min_periods=20).sum() >= 45)
        & (y_count.rolling(30, min_periods=20).sum() >= 45)
        & np.isfinite(vol20) & (vol20 > 0.01)
    )
    signals = {
        "funding_diff_7d": y_fund.rolling(7, min_periods=5).sum() - b_fund.rolling(7, min_periods=5).sum(),
        "funding_diff_30d": y_fund.rolling(30, min_periods=20).sum() - b_fund.rolling(30, min_periods=20).sum(),
        "venue_basis": y_close / b_close - 1.0,
    }
    market = MarketData(
        dates=dates, symbols=symbols, open=b_open, high=b_close, low=b_close,
        close=b_close, quote_volume=b_qv, taker_buy_ratio=b_open * 0 + 0.5,
        daily_return=pair_ret, vol20=vol20, eligible=eligible, signals=signals,
    )
    return {"market": market, "pair_ret": pair_ret, "b_open": b_open, "y_open": y_open}


def _sanitize(target: pd.Series, b_open: np.ndarray, y_open: np.ndarray) -> np.ndarray:
    values = target.to_numpy(dtype=float, copy=True)
    tradable = np.isfinite(b_open) & np.isfinite(y_open) & (b_open > 0) & (y_open > 0)
    values[~tradable | ~np.isfinite(values) | (values == 0)] = 0.0
    long, short = values > 0, values < 0
    if long.sum() < 2 or short.sum() < 2:
        return np.zeros_like(values)
    values[long] *= 0.5 / values[long].sum()
    values[short] *= 0.5 / np.abs(values[short]).sum()
    return values


def simulate_pair(bundle: dict, targets: dict, hold: int, fee_bps=BASE_FEE_BPS,
                  start=START, end=None):
    market = bundle["market"]
    dates, symbols = market.dates, market.symbols
    pair_values = bundle["pair_ret"].to_numpy(dtype=float)
    b_open = bundle["b_open"].to_numpy(dtype=float)
    y_open = bundle["y_open"].to_numpy(dtype=float)
    positions = [
        dates.get_loc(d) for d in sorted(targets)
        if d in dates and pd.Timestamp(start) <= d and (end is None or d <= pd.Timestamp(end))
    ]
    if not positions:
        raise ValueError("No execution positions")
    fee_rate = fee_bps / 10_000.0
    nav, exposures, records = 1.0, np.zeros(len(symbols)), []
    first = _sanitize(targets[dates[positions[0]]], b_open[positions[0]], y_open[positions[0]])
    fee = fee_rate * np.abs(first).sum()
    nav -= fee
    exposures = first * nav
    records.append({"date": dates[positions[0]], "ret": -fee, "nav": nav, "fee_cost": fee,
                    "turnover": float(np.abs(first).sum()), "gross": 1.0,
                    "n_long": int((exposures > 0).sum()), "n_short": int((exposures < 0).sum()),
                    "rebalance": True})
    for cohort, pos in enumerate(positions):
        next_pos = positions[cohort + 1] if cohort + 1 < len(positions) else None
        final_pos = dates.get_loc(pd.Timestamp(end)) if end is not None else len(dates) - 1
        actual_end = next_pos if next_pos is not None else min(pos + hold, final_pos)
        target_next = (
            _sanitize(targets[dates[next_pos]], b_open[next_pos], y_open[next_pos])
            if next_pos is not None else np.zeros(len(symbols))
        )
        for day in range(pos + 1, actual_end + 1):
            prev_nav = nav
            old = exposures.copy()
            values = pair_values[day].copy()
            values[~np.isfinite(values)] = np.nan
            missing = ~np.isfinite(values)
            clean = np.where(missing, 0.0, values)
            pnl = float(np.dot(old, clean))
            nav += pnl
            exposures *= 1.0 + clean
            forced_fee = 0.0
            if missing.any() and (np.abs(old[missing]) > 0).any():
                forced_fee = fee_rate * float(np.abs(old[missing]).sum())
                exposures[missing] = 0.0
                nav -= forced_fee
            reb_fee, turnover = 0.0, 0.0
            if day == actual_end:
                current = exposures / nav if nav > 0 else exposures * 0
                turnover = float(np.abs(target_next - current).sum())
                reb_fee = nav * fee_rate * turnover
                nav -= reb_fee
                exposures = target_next * nav
            records.append({
                "date": dates[day], "ret": nav / prev_nav - 1.0, "nav": nav,
                "pair_pnl": pnl / prev_nav, "fee_cost": (forced_fee + reb_fee) / prev_nav,
                "borrow_cost": 0.0, "forced_exit_cost": forced_fee / prev_nav,
                "turnover": turnover, "gross": float(np.abs(exposures).sum() / nav) if nav > 0 else 0,
                "n_long": int((exposures > 0).sum()), "n_short": int((exposures < 0).sum()),
                "rebalance": day == actual_end,
            })
        if next_pos is None:
            break
    daily = pd.DataFrame(records).set_index("date").sort_index()
    return daily.loc[~daily.index.duplicated(keep="last")]


def grid() -> list[Candidate]:
    return [
        Candidate(f"{signal}_h{hold}", "cross_venue", signal, hold, 0.30)
        for signal in ["funding_diff_7d", "funding_diff_30d", "venue_basis"]
        for hold in [5, 10, 20, 40]
    ]


def run_one(bundle, candidate, end, fee_bps=BASE_FEE_BPS):
    market = bundle["market"]
    execution_dates = make_execution_dates(market, START, end, candidate.hold_days)
    targets, audit = make_targets(market, candidate.signal, execution_dates, candidate.quantile, min_per_side=1)
    daily = simulate_pair(bundle, targets, candidate.hold_days, fee_bps=fee_bps, start=START, end=end)
    return daily, targets, audit


def main() -> None:
    design = RESULTS / "crossvenue_design.json"
    if not design.exists():
        raise SystemExit("Cross-venue design not pre-registered")
    bundle = load_crossvenue()
    end = bundle["market"].dates[-1].strftime("%Y-%m-%d")
    candidates = grid()
    rows, cached = [], {}
    for candidate in candidates:
        daily, targets, audit = run_one(bundle, candidate, end)
        cached[candidate.name] = (daily, targets, audit)
        dev, val, test = (period_metric(daily, START, DEV_END),
                          period_metric(daily, VAL_START, VAL_END),
                          period_metric(daily, TEST_START, end))
        rows.append({
            "candidate": candidate.name, "signal": candidate.signal, "hold_days": candidate.hold_days,
            "dev_sharpe": dev["sharpe"], "val_sharpe": val["sharpe"], "test_sharpe": test["sharpe"],
            "test_cagr": test["cagr"], "test_max_dd": test["max_drawdown"],
            "test_fees": test["cumulative_fees"],
        })
        print(f"{candidate.name}: dev={dev['sharpe']:.2f} val={val['sharpe']:.2f} test={test['sharpe']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    pool = frame[(frame["dev_sharpe"] > 0) & (frame["val_sharpe"] > 0)]
    chosen = (pool if len(pool) else frame).sort_values("val_sharpe", ascending=False).iloc[0]
    selected = next(c for c in candidates if c.name == chosen["candidate"])
    frame["selected"] = frame["candidate"] == chosen["candidate"]
    frame.to_csv(RESULTS / "crossvenue_candidates.csv", index=False)
    daily, targets, audit = cached[chosen["candidate"]]
    daily.to_csv(RESULTS / "crossvenue_selected_daily.csv", index_label="date")
    audit.to_csv(RESULTS / "crossvenue_target_audit.csv", index=False)
    dev = period_metric(daily, START, DEV_END)
    val = period_metric(daily, VAL_START, VAL_END)
    test = period_metric(daily, TEST_START, end)
    bootstrap = block_bootstrap_sharpe(daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"])
    bootstrap["bonferroni_p"] = min(1.0, bootstrap["p_sharpe_positive"] * len(candidates))
    bootstrap["hac_tstat_7d"] = hac_tstat(daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"], 7)
    fee_rows = []
    for fee in [0, 5, 10, 20, 30]:
        alt, _, _ = run_one(bundle, selected, end, fee_bps=fee)
        fee_rows.append({"fee_bps": fee, **period_metric(alt, TEST_START, end)})
    fee_table = pd.DataFrame(fee_rows)
    fee_table.to_csv(RESULTS / "crossvenue_fee_sensitivity.csv", index=False)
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
        "conclusion": "REPEATABLE CROSS-VENUE CANDIDATE" if all(checks.values()) else "NO CROSS-VENUE EDGE",
        "selected": selected.__dict__, "development": dev, "validation": val, "holdout": test,
        "bootstrap": bootstrap, "checks": checks,
        "yearly": yearly_table(daily).to_dict("records"),
    }
    write_json(RESULTS / "crossvenue_summary.json", summary)
    print(f"\nSelected: {chosen['candidate']} | {summary['conclusion']}")
    print(frame.sort_values("val_sharpe", ascending=False).head(12).to_string(index=False))
    print(f"Holdout Sharpe={test['sharpe']:.3f} p={bootstrap['p_sharpe_positive']:.4f} bonf={bootstrap['bonferroni_p']:.4f}")


if __name__ == "__main__":
    main()
