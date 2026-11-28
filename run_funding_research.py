"""Optional USDT-M funding-carry search using the same frozen validation design."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from run_research import (
    BOOTSTRAP_REPS, DEV_END, START, TEST_START, VAL_END, VAL_START,
    block_bootstrap_sharpe, clean_json, make_charts, markdown_table,
    period_metric, write_json, yearly_table,
)
from strategy_lab import (
    Candidate, MarketData, hac_tstat, make_execution_dates, make_targets,
    metrics, simulate,
)


def load_funding_market_data(path, min_daily_quote_usd=2_000_000.0) -> MarketData:
    panel = pd.read_parquet(path)
    panel["date"] = pd.to_datetime(panel["date"])
    symbols = sorted(panel["symbol"].unique().tolist())
    dates = pd.date_range(panel["date"].min(), panel["date"].max(), freq="D")

    def wide(column):
        return panel.pivot(index="date", columns="symbol", values=column).reindex(index=dates, columns=symbols).astype(float)

    open_ = wide("open")
    high = wide("high")
    low = wide("low")
    close = wide("close")
    quote_volume = wide("quote_volume")
    funding_sum = wide("funding_sum").fillna(0.0)
    funding_count = wide("funding_count").fillna(0.0)
    taker_ratio = (wide("taker_buy_quote") / quote_volume.replace(0, np.nan)).fillna(0.5)
    daily_return = close.pct_change(fill_method=None)
    vol20 = daily_return.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(365.0)
    qv30 = quote_volume.rolling(30, min_periods=20).median()
    funding_count30 = funding_count.rolling(30, min_periods=20).sum()
    eligible = (
        close.notna() & (qv30 >= min_daily_quote_usd) & (funding_count30 >= 45)
        & np.isfinite(vol20) & (vol20 >= 0.05)
    )
    fund7 = funding_sum.rolling(7, min_periods=5).sum()
    fund30 = funding_sum.rolling(30, min_periods=20).sum()
    ret7 = close / close.shift(7) - 1.0
    ret30 = close / close.shift(30) - 1.0
    signals = {
        "funding_carry_7d": -fund7,
        "funding_carry_30d": -fund30,
        "funding_reversal_7d": -fund7 - ret7,
        "funding_momentum_30d": -fund30 + 0.5 * ret30,
    }
    return MarketData(
        dates=dates, symbols=symbols, open=open_, high=high, low=low, close=close,
        quote_volume=quote_volume, taker_buy_ratio=taker_ratio,
        daily_return=daily_return, vol20=vol20, eligible=eligible,
        signals=signals, funding_sum=funding_sum,
    )


def candidate_funding_grid() -> list[Candidate]:
    return [
        Candidate(f"{signal}_h{hold}", "funding", signal, hold, 0.20)
        for signal in ["funding_carry_7d", "funding_carry_30d", "funding_reversal_7d", "funding_momentum_30d"]
        for hold in [5, 10, 20, 40]
    ]


def run_one(data: MarketData, candidate: Candidate, end: str, fee_bps=5.0):
    execution_dates = make_execution_dates(data, START, end, candidate.hold_days)
    targets, audit = make_targets(data, candidate.signal, execution_dates, candidate.quantile)
    daily, trades = simulate(
        data, targets, candidate.hold_days, fee_bps=fee_bps,
        short_borrow_apr=0.0, start=START, end=end,
    )
    return daily, trades, targets, audit


def main() -> None:
    path = DATA / "futures_daily_panel.parquet"
    if not path.exists():
        raise SystemExit("Futures panel missing; run download_futures.py and compile_futures.py first")
    data = load_funding_market_data(path)
    end = data.dates[-1].strftime("%Y-%m-%d")
    grid = candidate_funding_grid()
    write_json(RESULTS / "funding_design.json", {
        "data": str(path), "start": START, "dev_end": DEV_END,
        "validation": [VAL_START, VAL_END], "holdout": [TEST_START, end],
        "candidates": [c.__dict__ for c in grid], "base_fee_bps": 5,
    })
    rows, daily_by_name = [], {}
    for candidate in grid:
        daily, _, _, _ = run_one(data, candidate, end)
        daily_by_name[candidate.name] = daily
        dev = period_metric(daily, START, DEV_END)
        val = period_metric(daily, VAL_START, VAL_END)
        test = period_metric(daily, TEST_START, end)
        rows.append({
            "candidate": candidate.name, "signal": candidate.signal, "hold_days": candidate.hold_days,
            "dev_sharpe": dev["sharpe"], "val_sharpe": val["sharpe"], "test_sharpe": test["sharpe"],
            "test_cagr": test["cagr"], "test_max_dd": test["max_drawdown"],
            "test_funding": test["cumulative_funding"], "test_fees": test["cumulative_fees"],
        })
    frame = pd.DataFrame(rows)
    pool = frame[(frame["dev_sharpe"] > 0) & (frame["val_sharpe"] > 0)]
    chosen_name = (pool if len(pool) else frame).sort_values("val_sharpe", ascending=False).iloc[0]["candidate"]
    selected = next(c for c in grid if c.name == chosen_name)
    frame["selected"] = frame["candidate"] == chosen_name
    frame.to_csv(RESULTS / "funding_candidates.csv", index=False)
    daily = daily_by_name[chosen_name]
    daily.to_csv(RESULTS / "funding_selected_daily.csv", index_label="date")
    test_returns = daily.loc[daily.index >= pd.Timestamp(TEST_START), "ret"]
    bootstrap = {
        "holdout": block_bootstrap_sharpe(test_returns, reps=BOOTSTRAP_REPS),
        "trials": len(grid),
    }
    write_json(RESULTS / "funding_summary.json", {
        "selected": selected.__dict__,
        "development": period_metric(daily, START, DEV_END),
        "validation": period_metric(daily, VAL_START, VAL_END),
        "holdout": period_metric(daily, TEST_START, end),
        "yearly": yearly_table(daily).to_dict("records"),
        "bootstrap": bootstrap,
    })
    print(f"Selected funding candidate: {chosen_name}")
    print(frame.sort_values("val_sharpe", ascending=False).to_string(index=False))
    print(f"Holdout Sharpe: {period_metric(daily, TEST_START, end)['sharpe']:.3f}")
    print(f"Block-bootstrap p: {bootstrap['holdout']['p_sharpe_positive']:.4f}")


if __name__ == "__main__":
    main()
