"""Pre-registered historical top-of-book queue research (binance bookTicker)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import block_bootstrap_sharpe, period_metric, write_json, yearly_table
from strategy_lab import Candidate, MarketData, make_targets, metrics, simulate

START = "2023-05-01"
DEV_END = "2023-12-31"
VAL_START = "2024-01-01"
VAL_END = "2024-12-31"
TEST_START = "2025-01-01"
BASE_FEE_BPS = 5.0


def load_bookticker_market() -> dict:
    panel = pd.read_parquet(DATA / "bookticker_biweekly.parquet")
    futures = pd.read_parquet(DATA / "futures_daily_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    futures["date"] = pd.to_datetime(futures["date"])
    usable = panel[panel["status"] == "ok"].set_index(["date", "symbol"])
    symbols = sorted(usable.index.get_level_values("symbol").unique().tolist())
    dates = pd.date_range(futures["date"].min(), futures["date"].max(), freq="D")
    filtered = futures[futures["symbol"].isin(symbols)]

    def wide(column, source=filtered):
        return source.pivot(index="date", columns="symbol", values=column).reindex(index=dates, columns=symbols).astype(float)

    open_ = wide("open")
    close = wide("close")
    qv = wide("quote_volume")
    funding = wide("funding_sum").fillna(0.0)
    daily_return = close.pct_change(fill_method=None)
    vol20 = daily_return.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(365.0)
    eligible = close.notna() & (qv.rolling(30, min_periods=20).median() >= 2_000_000) & np.isfinite(vol20) & (vol20 > 0.05)

    signals = {}
    for name in ["queue_imbalance", "spread_bps", "microprice_bps", "log_qty_ratio"]:
        source = panel.pivot(index="date", columns="symbol", values=name).reindex(index=dates, columns=symbols).astype(float)
        signals[name] = source
    signals["queue_contrarian"] = -signals["queue_imbalance"]
    signals["spread_contrarian"] = -signals["spread_bps"]
    signals["microprice_reversal"] = -signals["microprice_bps"]
    signals["qty_ratio_contrarian"] = -signals["log_qty_ratio"]

    market = MarketData(
        dates=dates, symbols=symbols, open=open_, high=close, low=close, close=close,
        quote_volume=qv, taker_buy_ratio=close * 0 + 0.5, daily_return=daily_return,
        vol20=vol20, eligible=eligible,
        signals={k: signals[k] for k in ["queue_contrarian", "spread_contrarian", "microprice_reversal", "qty_ratio_contrarian"]},
        funding_sum=funding,
    )
    signal_dates = sorted(panel.loc[panel["status"] == "ok", "date"].unique())
    return {"market": market, "signal_dates": signal_dates}


def grid() -> list[Candidate]:
    return [
        Candidate(f"{signal}_s{step}", "book_ticker", signal, step * 14, 0.20)
        for signal in ["queue_contrarian", "spread_contrarian", "microprice_reversal", "qty_ratio_contrarian"]
        for step in [1, 2, 4]
    ]


def run_one(bundle, candidate, end, fee_bps=BASE_FEE_BPS):
    market = bundle["market"]
    step = max(1, candidate.hold_days // 14)
    exec_dates = [d + pd.Timedelta(days=1) for d in bundle["signal_dates"][::step]]
    exec_dates = [d for d in exec_dates if d in market.dates]
    targets, audit = make_targets(market, candidate.signal, exec_dates, candidate.quantile, min_per_side=2)
    daily, trades = simulate(
        market, targets, candidate.hold_days, fee_bps=fee_bps,
        short_borrow_apr=0.0, start=START, end=end,
    )
    return daily, trades, audit


def main() -> None:
    design = RESULTS / "bookticker_design.json"
    if not design.exists():
        raise SystemExit("bookTicker design not pre-registered")
    bundle = load_bookticker_market()
    end = bundle["market"].dates[-1].strftime("%Y-%m-%d")
    candidates = grid()
    rows, cached = [], {}
    for candidate in candidates:
        daily, trades, audit = run_one(bundle, candidate, end)
        cached[candidate.name] = (daily, trades, audit)
        dev = period_metric(daily, START, DEV_END)
        val = period_metric(daily, VAL_START, VAL_END)
        test = period_metric(daily, TEST_START, end)
        rows.append({
            "candidate": candidate.name, "signal": candidate.signal, "hold_days": candidate.hold_days,
            "dev_sharpe": dev["sharpe"], "val_sharpe": val["sharpe"], "test_sharpe": test["sharpe"],
            "test_cagr": test["cagr"], "test_max_dd": test["max_drawdown"],
            "test_fees": test["cumulative_fees"], "test_funding": test["cumulative_funding"],
        })
        print(f"{candidate.name}: dev={dev['sharpe']:.2f} val={val['sharpe']:.2f} test={test['sharpe']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    pool = frame[(frame["dev_sharpe"] > 0) & (frame["val_sharpe"] > 0)]
    chosen = (pool if len(pool) else frame).sort_values("val_sharpe", ascending=False).iloc[0]
    selected = next(c for c in candidates if c.name == chosen["candidate"])
    frame["selected"] = frame["candidate"] == chosen["candidate"]
    frame.to_csv(RESULTS / "bookticker_candidates.csv", index=False)
    daily, trades, audit = cached[chosen["candidate"]]
    daily.to_csv(RESULTS / "bookticker_selected_daily.csv", index_label="date")
    trades.to_csv(RESULTS / "bookticker_selected_trades.csv", index=False)
    audit.to_csv(RESULTS / "bookticker_target_audit.csv", index=False)
    dev = period_metric(daily, START, DEV_END)
    val = period_metric(daily, VAL_START, VAL_END)
    test = period_metric(daily, TEST_START, end)
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    bootstrap = block_bootstrap_sharpe(test_returns)
    p_value = bootstrap.get("p_sharpe_positive")
    bootstrap["bonferroni_p"] = None if p_value is None else min(1.0, p_value * len(candidates))
    insufficient_holdout = len(test_returns) < 30
    fee_rows = []
    for fee in [0, 5, 10, 20]:
        alt, _, _ = run_one(bundle, selected, end, fee_bps=fee)
        fee_rows.append({"fee_bps": fee, **period_metric(alt, TEST_START, end)})
    fee_table = pd.DataFrame(fee_rows)
    fee_table.to_csv(RESULTS / "bookticker_fee_sensitivity.csv", index=False)
    checks = {
        "positive_dev": bool(dev["sharpe"] > 0),
        "positive_val": bool(val["sharpe"] > 0),
        "sufficient_holdout_data": bool(not insufficient_holdout),
        "positive_test": bool(test["sharpe"] > 0) if not insufficient_holdout else False,
        "test_sharpe_at_least_0_5": bool(test["sharpe"] >= 0.5) if not insufficient_holdout else False,
        "bootstrap_p_below_0_05": bool(p_value is not None and p_value < 0.05),
        "bonferroni_below_0_10": bool(bootstrap["bonferroni_p"] is not None and bootstrap["bonferroni_p"] < 0.10),
        "positive_at_20bps": bool(fee_table.loc[fee_table["fee_bps"] == 20, "sharpe"].iloc[0] > 0) if not insufficient_holdout else False,
        "selection_pool_nonempty": bool(len(pool) > 0),
    }
    conclusion = (
        "INSUFFICIENT HOLDOUT DATA - NO CLAIM"
        if insufficient_holdout else
        ("REPEATABLE BOOKTICKER CANDIDATE" if all(checks.values()) else "NO BOOKTICKER EDGE")
    )
    summary = {
        "status": "data_limited" if insufficient_holdout else "evaluated",
        "conclusion": conclusion,
        "selected": selected.__dict__, "development": dev, "validation": val, "holdout": test,
        "bootstrap": bootstrap, "checks": checks,
        "yearly": yearly_table(daily).to_dict("records"),
    }
    write_json(RESULTS / "bookticker_summary.json", summary)
    print(f"\nSelected: {chosen['candidate']} | {summary['conclusion']}")
    print(frame.sort_values("val_sharpe", ascending=False).to_string(index=False))
    p_display = "n/a" if bootstrap.get("p_sharpe_positive") is None else f"{bootstrap['p_sharpe_positive']:.4f}"
    bonf_display = "n/a" if bootstrap.get("bonferroni_p") is None else f"{bootstrap['bonferroni_p']:.4f}"
    print(f"Holdout Sharpe={test['sharpe']:.3f} p={p_display} bonf={bonf_display}")


if __name__ == "__main__":
    main()
