"""Spot/perpetual basis-carry search on free Binance data.

At each close, rank assets by perp-vs-spot basis. Long the perp/short the spot
when the perp is at a discount; short the perp/long the spot when it is at a
premium. The pair P&L includes funding paid/received by the perp leg.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import (
    DEV_END, START, TEST_START, VAL_END, VAL_START,
    block_bootstrap_sharpe, make_charts, period_metric, write_json, yearly_table,
)
from strategy_lab import Candidate, MarketData, make_execution_dates, make_targets, metrics


def load_basis_data(min_daily_quote_usd=2_000_000.0) -> dict:
    spot = pd.read_parquet(DATA / "daily_panel.parquet")
    futures = pd.read_parquet(DATA / "futures_daily_panel.parquet")
    spot = spot[["date", "symbol", "open", "close", "quote_volume"]].rename(
        columns={"open": "spot_open", "close": "spot_close", "quote_volume": "spot_qv"}
    )
    futures = futures[[
        "date", "symbol", "open", "close", "quote_volume", "funding_sum", "funding_count"
    ]].rename(columns={
        "open": "perp_open", "close": "perp_close", "quote_volume": "perp_qv",
    })
    merged = spot.merge(futures, on=["date", "symbol"], how="inner", validate="one_to_one")
    merged["date"] = pd.to_datetime(merged["date"])
    symbols = sorted(merged["symbol"].unique().tolist())
    dates = pd.date_range(merged["date"].min(), merged["date"].max(), freq="D")

    def wide(column):
        return merged.pivot(index="date", columns="symbol", values=column).reindex(index=dates, columns=symbols).astype(float)

    spot_open = wide("spot_open")
    spot_close = wide("spot_close")
    perp_open = wide("perp_open")
    perp_close = wide("perp_close")
    funding_sum = wide("funding_sum").fillna(0.0)
    funding_count = wide("funding_count").fillna(0.0)
    spot_qv = wide("spot_qv")
    perp_qv = wide("perp_qv")
    pair_ret = perp_open.pct_change(fill_method=None) - spot_open.pct_change(fill_method=None) - funding_sum
    basis = perp_close / spot_close - 1.0
    basis_change = basis - basis.rolling(7, min_periods=5).mean()
    vol20 = pair_ret.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(365.0)
    eligible = (
        spot_open.notna() & perp_open.notna() & spot_close.notna() & perp_close.notna()
        & (spot_qv.rolling(30, min_periods=20).median() >= min_daily_quote_usd)
        & (perp_qv.rolling(30, min_periods=20).median() >= min_daily_quote_usd)
        & (funding_count.rolling(30, min_periods=20).sum() >= 45)
        & np.isfinite(vol20) & (vol20 > 0.01)
    )
    market = MarketData(
        dates=dates, symbols=symbols, open=spot_open, high=spot_close, low=spot_close,
        close=spot_close, quote_volume=spot_qv, taker_buy_ratio=perp_open * 0 + 0.5,
        daily_return=pair_ret, vol20=vol20, eligible=eligible,
        signals={"basis_carry": -basis, "basis_change_reversal": -basis_change},
    )
    return {
        "market": market, "pair_ret": pair_ret, "basis": basis,
        "spot_open": spot_open, "perp_open": perp_open,
    }


def _sanitize_pair_target(target: pd.Series, spot_open: np.ndarray, perp_open: np.ndarray) -> np.ndarray:
    values = target.to_numpy(dtype=float, copy=True)
    tradable = np.isfinite(spot_open) & np.isfinite(perp_open) & (spot_open > 0) & (perp_open > 0)
    values[~tradable | ~np.isfinite(values) | (values == 0)] = 0.0
    long = values > 0
    short = values < 0
    if long.sum() < 2 or short.sum() < 2:
        return np.zeros_like(values)
    values[long] *= 0.5 / values[long].sum()
    values[short] *= 0.5 / np.abs(values[short]).sum()
    return values


def simulate_basis(bundle: dict, targets: dict, hold_days: int, fee_bps=15.0,
                   short_spot_borrow_apr=0.05, start=START, end=None):
    market = bundle["market"]
    dates = market.dates
    symbols = market.symbols
    pair_ret_values = bundle["pair_ret"].to_numpy(dtype=float)
    spot_open = bundle["spot_open"].to_numpy(dtype=float)
    perp_open = bundle["perp_open"].to_numpy(dtype=float)
    execution_positions = [
        dates.get_loc(date) for date in sorted(targets)
        if date in dates and pd.Timestamp(start) <= date and (end is None or date <= pd.Timestamp(end))
    ]
    if not execution_positions:
        raise ValueError("No execution dates")
    fee_rate = fee_bps / 10_000.0
    nav = 1.0
    exposures = np.zeros(len(symbols))
    records = []
    trades = []

    first_target = _sanitize_pair_target(
        targets[dates[execution_positions[0]]], spot_open[execution_positions[0]], perp_open[execution_positions[0]]
    )
    initial_fee = fee_rate * np.abs(first_target).sum()
    nav -= initial_fee
    exposures = first_target * nav
    records.append({
        "date": dates[execution_positions[0]], "ret": -initial_fee, "nav": nav,
        "pair_pnl": 0.0, "funding_component": 0.0, "fee_cost": initial_fee,
        "borrow_cost": 0.0, "forced_exit_cost": 0.0, "turnover": float(np.abs(first_target).sum()),
        "gross": 1.0, "n_long": int((exposures > 0).sum()), "n_short": int((exposures < 0).sum()),
        "rebalance": True,
    })

    for cohort, start_pos in enumerate(execution_positions):
        next_pos = execution_positions[cohort + 1] if cohort + 1 < len(execution_positions) else None
        last_pos = dates.get_loc(pd.Timestamp(end)) if end is not None else len(dates) - 1
        actual_end = next_pos if next_pos is not None else min(start_pos + hold_days, last_pos)
        next_target = (
            _sanitize_pair_target(targets[dates[next_pos]], spot_open[next_pos], perp_open[next_pos])
            if next_pos is not None else np.zeros(len(symbols))
        )
        for day_pos in range(start_pos + 1, actual_end + 1):
            previous_nav = nav
            old_exposures = exposures.copy()
            returns = pair_ret_values[day_pos].copy()
            returns[~np.isfinite(returns)] = np.nan
            missing = ~np.isfinite(returns)
            valid_returns = np.where(missing, 0.0, returns)
            pnl = float(np.dot(old_exposures, valid_returns))
            nav += pnl
            exposures *= 1.0 + valid_returns
            forced_fee = 0.0
            if missing.any() and (np.abs(old_exposures[missing]) > 0).any():
                forced_fee = fee_rate * float(np.abs(old_exposures[missing]).sum())
                exposures[missing] = 0.0
                nav -= forced_fee
            borrow = float(exposures[exposures > 0].sum()) * short_spot_borrow_apr / 365.0
            nav -= borrow
            rebalance_fee = 0.0
            turnover = 0.0
            if day_pos == actual_end:
                current_weights = exposures / nav if nav > 0 else exposures * 0
                turnover = float(np.abs(next_target - current_weights).sum())
                rebalance_fee = nav * fee_rate * turnover
                nav -= rebalance_fee
                exposures = next_target * nav
            records.append({
                "date": dates[day_pos], "ret": nav / previous_nav - 1.0, "nav": nav,
                "pair_pnl": pnl / previous_nav, "funding_component": 0.0,
                "fee_cost": (forced_fee + rebalance_fee) / previous_nav,
                "borrow_cost": borrow / previous_nav,
                "forced_exit_cost": forced_fee / previous_nav, "turnover": turnover,
                "gross": float(np.abs(exposures).sum() / nav) if nav > 0 else 0.0,
                "n_long": int((exposures > 0).sum()), "n_short": int((exposures < 0).sum()),
                "rebalance": day_pos == actual_end,
            })
        trades.append({
            "start": dates[start_pos], "end": dates[actual_end],
            "return": nav / (records[start_pos - execution_positions[0]]["nav"] if False else 1.0) - 1.0,
            "end_turnover": float(records[-1]["turnover"]),
        })
        if next_pos is None:
            break
    daily = pd.DataFrame(records).set_index("date").sort_index()
    daily = daily.loc[~daily.index.duplicated(keep="last")]
    return daily, pd.DataFrame(trades)


def candidate_grid():
    return [
        Candidate(f"{signal}_h{hold}_q{quantile:.2f}", "basis_carry", signal, hold, quantile)
        for signal in ["basis_carry", "basis_change_reversal"]
        for hold in [3, 5, 10, 20, 40]
        for quantile in [0.10, 0.20, 0.30]
    ]


def run_one(bundle, candidate, end, fee_bps=15.0, borrow=0.05):
    market = bundle["market"]
    execution_dates = make_execution_dates(market, START, end, candidate.hold_days)
    targets, audit = make_targets(
        market, candidate.signal, execution_dates, quantile=candidate.quantile
    )
    # Sanitize uses execution-time opens; simulation repeats it defensively.
    daily, trades = simulate_basis(
        bundle, targets, candidate.hold_days, fee_bps=fee_bps,
        short_spot_borrow_apr=borrow, start=START, end=end,
    )
    return daily, trades, targets, audit


def main() -> None:
    futures_present = DATA / "futures_daily_panel.parquet"
    if not futures_present.exists():
        raise SystemExit("Run download_futures.py and compile_futures.py first")
    bundle = load_basis_data()
    end = bundle["market"].dates[-1].strftime("%Y-%m-%d")
    grid = candidate_grid()
    write_json(RESULTS / "basis_design.json", {
        "start": START, "dev_end": DEV_END, "validation": [VAL_START, VAL_END],
        "holdout": [TEST_START, end], "candidates": [c.__dict__ for c in grid],
        "fee_bps_per_pair_one_way": 15, "short_spot_borrow_apr": 0.05,
        "execution": "signal at close t, pair trade at open t+1",
    })
    rows, cached = [], {}
    for candidate in grid:
        daily, trades, targets, audit = run_one(bundle, candidate, end)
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
        })
        print(f"{candidate.name}: dev={dev['sharpe']:.2f} val={val['sharpe']:.2f} test={test['sharpe']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    pool = frame[(frame["dev_sharpe"] > 0) & (frame["val_sharpe"] > 0)]
    chosen_name = (pool if len(pool) else frame).sort_values("val_sharpe", ascending=False).iloc[0]["candidate"]
    selected = next(c for c in grid if c.name == chosen_name)
    frame["selected"] = frame["candidate"] == chosen_name
    frame.to_csv(RESULTS / "basis_candidates.csv", index=False)
    daily, trades, targets, audit = cached[chosen_name]
    daily.to_csv(RESULTS / "basis_selected_daily.csv", index_label="date")
    trades.to_csv(RESULTS / "basis_selected_trades.csv", index=False)
    audit.to_csv(RESULTS / "basis_target_audit.csv", index=False)
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    bootstrap = {"holdout": block_bootstrap_sharpe(test_returns), "trials": len(grid)}
    write_json(RESULTS / "basis_summary.json", {
        "selected": selected.__dict__,
        "development": period_metric(daily, START, DEV_END),
        "validation": period_metric(daily, VAL_START, VAL_END),
        "holdout": period_metric(daily, TEST_START, end),
        "full": metrics(daily), "yearly": yearly_table(daily).to_dict("records"),
        "bootstrap": bootstrap,
    })
    print(f"\nSelected: {chosen_name}")
    print(frame.sort_values("val_sharpe", ascending=False).to_string(index=False))
    print(f"Holdout Sharpe: {period_metric(daily, TEST_START, end)['sharpe']:.3f}")
    print(f"Bootstrap p: {bootstrap['holdout']['p_sharpe_positive']:.4f}")


if __name__ == "__main__":
    main()
