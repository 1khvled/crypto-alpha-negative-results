"""Leakage-safe cross-sectional crypto strategy research and validation.

Signals use information available at the UTC daily close. Orders execute at the
next UTC daily open. The simulator accounts for taker fees, short borrow carry,
price gaps/delistings, and weight drift between rebalances.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

TRADING_DAYS = 365.0


@dataclass
class MarketData:
    dates: pd.DatetimeIndex
    symbols: list[str]
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    quote_volume: pd.DataFrame
    taker_buy_ratio: pd.DataFrame
    daily_return: pd.DataFrame
    vol20: pd.DataFrame
    eligible: pd.DataFrame
    signals: dict[str, pd.DataFrame]
    funding_sum: pd.DataFrame | None = None


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    signal: str
    hold_days: int
    quantile: float = 0.20


def load_market_data(panel_path, min_daily_quote_usd: float = 2_000_000.0) -> MarketData:
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    symbols = sorted(panel["symbol"].unique().tolist())
    dates = pd.date_range(panel["date"].min(), panel["date"].max(), freq="D")

    def wide(column: str) -> pd.DataFrame:
        return panel.pivot(index="date", columns="symbol", values=column).reindex(
            index=dates, columns=symbols
        ).astype(float)

    open_ = wide("open")
    high = wide("high")
    low = wide("low")
    close = wide("close")
    quote_volume = wide("quote_volume")
    taker_buy_ratio = wide("taker_buy_ratio")
    daily_return = close.pct_change(fill_method=None)
    vol20 = daily_return.rolling(20, min_periods=15).std(ddof=1) * np.sqrt(TRADING_DAYS)
    qv30 = quote_volume.rolling(30, min_periods=20).median()
    coverage20 = close.notna().rolling(20, min_periods=15).sum()
    eligible = (
        close.notna() & (qv30 >= min_daily_quote_usd) & (coverage20 >= 15)
        & np.isfinite(vol20) & (vol20 >= 0.05)
    )

    def total_return(horizon: int, skip: int = 0) -> pd.DataFrame:
        return close.shift(skip) / close.shift(skip + horizon) - 1.0

    def cs_zscore(frame: pd.DataFrame) -> pd.DataFrame:
        masked = frame.where(eligible)
        mean = masked.mean(axis=1)
        std = masked.std(axis=1, ddof=1).replace(0, np.nan)
        return masked.sub(mean, axis=0).div(std, axis=0)

    ret3 = total_return(3)
    ret7 = total_return(7)
    ret14 = total_return(14)
    ret30 = total_return(30)
    ret90 = total_return(90)
    ret180 = total_return(180)
    momentum_skip = total_return(90, skip=7)
    prior_high60 = high.shift(1).rolling(60, min_periods=40).max()
    breakout60 = close / prior_high60 - 1.0
    flow7 = taker_buy_ratio.rolling(7, min_periods=4).mean() - 0.5
    market_ret7 = ret7.median(axis=1, skipna=True)

    signals = {
        "reversal_3d": -ret3,
        "reversal_7d": -ret7,
        "reversal_14d": -ret14,
        "momentum_30d": ret30,
        "momentum_90d": ret90,
        "momentum_180d": ret180,
        "momentum_90d_skip7": momentum_skip,
        "momentum_combo": 0.5 * cs_zscore(ret30) + 0.5 * cs_zscore(ret90),
        "idiosyncratic_reversal_7d": -(ret7.sub(market_ret7, axis=0)),
        "flow_reversal_7d": -flow7,
        "breakout_60d": breakout60,
        "low_volatility_20d": -vol20,
    }
    return MarketData(
        dates=dates, symbols=symbols, open=open_, high=high, low=low, close=close,
        quote_volume=quote_volume, taker_buy_ratio=taker_buy_ratio,
        daily_return=daily_return, vol20=vol20, eligible=eligible, signals=signals,
    )


def make_execution_dates(data: MarketData, start: str, end: str, hold_days: int) -> list[pd.Timestamp]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    positions = np.arange(data.dates.get_loc(start_ts), data.dates.get_loc(end_ts) + 1, hold_days)
    # Signal at close t, execute at open t+1. Start one day after requested start.
    positions = positions + 1
    positions = positions[(positions >= 0) & (positions < len(data.dates))]
    return [data.dates[p] for p in positions]


def make_targets(
    data: MarketData,
    signal_name: str,
    execution_dates: list[pd.Timestamp],
    quantile: float = 0.20,
    delay_days: int = 0,
    allowed_symbols: set[str] | None = None,
    min_per_side: int = 4,
) -> tuple[dict[pd.Timestamp, pd.Series], pd.DataFrame]:
    """Create dollar-neutral inverse-vol targets using only prior-close data."""
    signal = data.signals[signal_name]
    vol = data.vol20.clip(lower=0.10, upper=2.0)
    targets: dict[pd.Timestamp, pd.Series] = {}
    audit_rows = []
    for execution_date in execution_dates:
        actual_execution = execution_date + pd.Timedelta(days=delay_days)
        if actual_execution not in data.dates:
            continue
        signal_date = execution_date - pd.Timedelta(days=1)
        if signal_date not in data.dates:
            continue
        row = signal.loc[signal_date]
        valid = data.eligible.loc[signal_date] & np.isfinite(row)
        if allowed_symbols is not None:
            valid &= pd.Series(data.symbols, index=data.symbols).isin(allowed_symbols)
        scores = row.where(valid).rank(method="first")
        n_valid = int(valid.sum())
        k = int(np.floor(n_valid * quantile))
        long_mask = valid & (scores > n_valid - k)
        short_mask = valid & (scores <= k)
        target = pd.Series(0.0, index=data.symbols)
        if k >= min_per_side and int(long_mask.sum()) >= min_per_side and int(short_mask.sum()) >= min_per_side:
            inv_vol_long = 1.0 / vol.loc[signal_date, long_mask]
            inv_vol_short = 1.0 / vol.loc[signal_date, short_mask]
            target.loc[long_mask] = 0.5 * inv_vol_long / inv_vol_long.sum()
            target.loc[short_mask] = -0.5 * inv_vol_short / inv_vol_short.sum()
        targets[actual_execution] = target
        audit_rows.append({
            "execution_date": actual_execution, "signal_date": signal_date,
            "eligible": int(valid.sum()), "long": int(long_mask.sum()),
            "short": int(short_mask.sum()), "gross": float(target.abs().sum()),
            "net": float(target.sum()),
        })
    return targets, pd.DataFrame(audit_rows)


def _sanitize_target(target: pd.Series, open_row: np.ndarray) -> np.ndarray:
    """Execution-time quote check; preserves 50/50 dollar neutrality if possible."""
    values = target.to_numpy(dtype=float, copy=True)
    valid = np.isfinite(open_row) & (open_row > 0) & np.isfinite(values) & (values != 0)
    long = valid & (values > 0)
    short = valid & (values < 0)
    values[~valid] = 0.0
    if long.sum() < 2 or short.sum() < 2:
        return np.zeros_like(values)
    values[long] *= 0.5 / values[long].sum()
    values[short] *= 0.5 / np.abs(values[short]).sum()
    return values


def simulate(
    data: MarketData,
    targets: dict[pd.Timestamp, pd.Series],
    hold_days: int,
    fee_bps: float = 15.0,
    short_borrow_apr: float = 0.05,
    start: str | None = None,
    end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Open-to-open simulation with drift, fees, borrow costs, and gap handling."""
    if not targets:
        raise ValueError("No targets supplied")
    dates = data.dates
    symbols = data.symbols
    open_values = data.open.to_numpy(dtype=float)
    funding_values = data.funding_sum.to_numpy(dtype=float) if data.funding_sum is not None else None
    fee_rate = fee_bps / 10_000.0
    execution_dates = sorted(d for d in targets if d in dates)
    execution_positions = [dates.get_loc(d) for d in execution_dates]
    if start is not None:
        execution_positions = [p for p in execution_positions if dates[p] >= pd.Timestamp(start)]
    if end is not None:
        execution_positions = [p for p in execution_positions if dates[p] <= pd.Timestamp(end)]
    if not execution_positions:
        raise ValueError("No execution dates in requested range")
    last_allowed = dates.get_loc(pd.Timestamp(end)) if end is not None else len(dates) - 1

    nav = 1.0
    exposures = np.zeros(len(symbols), dtype=float)
    records = []
    trade_records = []

    # Initial trade from cash.
    first_pos = execution_positions[0]
    first_target = _sanitize_target(targets[dates[first_pos]], open_values[first_pos])
    initial_fee = nav * fee_rate * np.abs(first_target).sum()
    nav -= initial_fee
    exposures = first_target * nav
    records.append({
        "date": dates[first_pos], "ret": -initial_fee, "nav": nav,
        "long_pnl": 0.0, "short_pnl": 0.0, "funding_pnl": 0.0, "fee_cost": initial_fee,
        "borrow_cost": 0.0, "forced_exit_cost": 0.0, "turnover": float(np.abs(first_target).sum()),
        "gross": float(np.abs(exposures).sum() / nav) if nav > 0 else 0.0,
        "n_long": int((exposures > 0).sum()), "n_short": int((exposures < 0).sum()),
        "rebalance": True,
    })

    for cohort, start_pos in enumerate(execution_positions):
        end_pos = min(start_pos + hold_days, last_allowed)
        if end_pos <= start_pos:
            continue
        next_pos = execution_positions[cohort + 1] if cohort + 1 < len(execution_positions) else None
        if next_pos is not None and next_pos > last_allowed:
            next_pos = None
        if next_pos is None:
            next_target = np.zeros(len(symbols), dtype=float)
            actual_end_pos = end_pos
        else:
            # All regular cohorts end exactly at the next scheduled execution.
            actual_end_pos = next_pos
            next_target = _sanitize_target(targets[dates[next_pos]], open_values[next_pos])
        cohort_start_nav = nav
        cohort_long = 0.0
        cohort_short = 0.0
        cohort_funding = 0.0
        cohort_fees = 0.0
        cohort_borrow = 0.0
        cohort_forced = 0.0

        for day_pos in range(start_pos + 1, actual_end_pos + 1):
            previous_nav = nav
            old_exposures = exposures.copy()
            funding_pnl = 0.0
            if funding_values is not None:
                funding_row = np.nan_to_num(funding_values[day_pos], nan=0.0, posinf=0.0, neginf=0.0)
                # Long perps pay positive funding; short perps receive it.
                funding_pnl = -float(np.dot(old_exposures, funding_row))
                nav += funding_pnl
                cohort_funding += funding_pnl
            prev_open = open_values[day_pos - 1]
            curr_open = open_values[day_pos]
            tradable = np.isfinite(prev_open) & np.isfinite(curr_open) & (prev_open > 0) & (curr_open > 0)
            missing_after_trade = (exposures != 0) & ~tradable
            open_ret = np.zeros(len(symbols), dtype=float)
            open_ret[tradable] = curr_open[tradable] / prev_open[tradable] - 1.0
            exposures *= 1.0 + np.sign(exposures) * open_ret
            pnl = float(np.sum(exposures - old_exposures))
            long_pnl = float(np.sum((exposures - old_exposures)[old_exposures > 0]))
            short_pnl = float(np.sum((exposures - old_exposures)[old_exposures < 0]))
            nav += pnl
            cohort_long += long_pnl
            cohort_short += short_pnl

            # A vanished quote cannot be marked or traded. Liquidate the last marked
            # exposure at no price P&L, but pay the exit fee. No future re-entry until
            # the next scheduled target.
            forced_notional = float(np.abs(exposures[missing_after_trade]).sum())
            forced_fee = fee_rate * forced_notional
            if forced_notional > 0:
                exposures[missing_after_trade] = 0.0
                nav -= forced_fee
                cohort_forced += forced_fee

            short_notional = float(np.abs(exposures[exposures < 0]).sum())
            borrow_cost = short_notional * short_borrow_apr / TRADING_DAYS
            nav -= borrow_cost
            cohort_borrow += borrow_cost

            is_rebalance = day_pos == actual_end_pos
            turnover = 0.0
            rebalance_fee = 0.0
            if is_rebalance:
                current_weights = exposures / nav if nav > 0 else exposures * 0.0
                turnover = float(np.abs(next_target - current_weights).sum())
                rebalance_fee = nav * fee_rate * turnover
                nav -= rebalance_fee
                exposures = next_target * nav
                cohort_fees += rebalance_fee

            records.append({
                "date": dates[day_pos], "ret": nav / previous_nav - 1.0, "nav": nav,
                "long_pnl": long_pnl / previous_nav,
                "short_pnl": short_pnl / previous_nav,
                "funding_pnl": funding_pnl / previous_nav,
                "fee_cost": (forced_fee + rebalance_fee) / previous_nav,
                "borrow_cost": borrow_cost / previous_nav,
                "forced_exit_cost": forced_fee / previous_nav,
                "turnover": turnover, "gross": float(np.abs(exposures).sum() / nav) if nav > 0 else 0.0,
                "n_long": int((exposures > 0).sum()), "n_short": int((exposures < 0).sum()),
                "rebalance": is_rebalance,
            })

        trade_records.append({
            "start": dates[start_pos], "end": dates[actual_end_pos],
            "start_nav": cohort_start_nav, "end_nav": nav,
            "return": nav / cohort_start_nav - 1.0,
            "long_pnl": cohort_long / cohort_start_nav,
            "short_pnl": cohort_short / cohort_start_nav,
            "funding_pnl": cohort_funding / cohort_start_nav,
            "fees": cohort_fees / cohort_start_nav,
            "borrow": cohort_borrow / cohort_start_nav,
            "forced_exit_cost": cohort_forced / cohort_start_nav,
            "end_turnover": float(records[-1]["turnover"]),
            "n_long": int((next_target > 0).sum()), "n_short": int((next_target < 0).sum()),
        })

        # If this was a truncated final cohort, avoid processing it again.
        if next_pos is None:
            break

    daily = pd.DataFrame(records).set_index("date").sort_index()
    daily = daily.loc[~daily.index.duplicated(keep="last")]
    trades = pd.DataFrame(trade_records)
    return daily, trades


def metrics(daily: pd.DataFrame) -> dict:
    returns = daily["ret"].astype(float)
    nav = daily["nav"].astype(float)
    n = len(returns)
    if n < 20:
        base = {"n_days": n, "sharpe": np.nan}
        for key in [
            "total_return", "cagr", "ann_vol", "sortino", "max_drawdown", "calmar",
            "win_rate", "best_day", "worst_day", "avg_gross", "rebalances",
            "avg_turnover", "cumulative_fees", "cumulative_borrow",
            "cumulative_forced_exit_cost", "long_pnl_sum", "short_pnl_sum",
            "cumulative_funding", "ending_nav",
        ]:
            base[key] = np.nan
        return base

    def column(name: str) -> pd.Series:
        if name in daily.columns:
            return daily[name].astype(float)
        return pd.Series(0.0, index=daily.index, dtype=float)

    total_return = float(np.prod(1.0 + returns.to_numpy()) - 1.0)
    cagr = float((1.0 + total_return) ** (TRADING_DAYS / n) - 1.0)
    ann_vol = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS)) if ann_vol > 0 else np.nan
    downside = returns[returns < 0].std(ddof=1)
    sortino = float(returns.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else np.nan
    # Include the pre-trade NAV=1 point so the initial execution fee is in drawdown.
    nav_for_drawdown = pd.concat([pd.Series([1.0]), nav.reset_index(drop=True)], ignore_index=True)
    drawdown = nav_for_drawdown / nav_for_drawdown.cummax() - 1.0
    max_dd = float(drawdown.min())
    return {
        "n_days": n, "total_return": total_return, "cagr": cagr,
        "ann_vol": ann_vol, "sharpe": sharpe, "sortino": sortino,
        "max_drawdown": max_dd, "calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        "win_rate": float((returns > 0).mean()), "best_day": float(returns.max()),
        "worst_day": float(returns.min()), "avg_gross": float(column("gross").mean()),
        "rebalances": int(column("rebalance").sum()),
        "avg_turnover": float(column("turnover")[column("rebalance") > 0].mean())
        if column("rebalance").sum() > 0 else np.nan,
        "cumulative_fees": float(column("fee_cost").sum()),
        "cumulative_borrow": float(column("borrow_cost").sum()),
        "cumulative_forced_exit_cost": float(column("forced_exit_cost").sum()),
        "long_pnl_sum": float(column("long_pnl").sum()),
        "short_pnl_sum": float(column("short_pnl").sum()),
        "cumulative_funding": float(column("funding_pnl").sum()),
        "ending_nav": total_return + 1.0,
    }


def hac_tstat(returns: pd.Series, lags: int = 7) -> float:
    x = returns.dropna().to_numpy(dtype=float)
    x = x - x.mean()
    n = len(x)
    gamma0 = float(np.dot(x, x) / n)
    long_run = gamma0
    for lag in range(1, min(lags, n - 1) + 1):
        gamma = float(np.dot(x[lag:], x[:-lag]) / n)
        long_run += 2.0 * (1.0 - lag / (lags + 1.0)) * gamma
    variance_mean = max(long_run / n, 1e-20)
    return float(returns.mean() / np.sqrt(variance_mean))


def candidate_grid() -> list[Candidate]:
    grid = []
    for signal in ["reversal_3d", "reversal_7d", "reversal_14d"]:
        for hold in [5, 10, 20]:
            grid.append(Candidate(f"{signal}_h{hold}", "reversal", signal, hold))
    for signal in ["momentum_30d", "momentum_90d", "momentum_180d", "momentum_90d_skip7", "momentum_combo"]:
        for hold in [20, 40, 60]:
            grid.append(Candidate(f"{signal}_h{hold}", "momentum", signal, hold))
    for signal in ["idiosyncratic_reversal_7d", "flow_reversal_7d"]:
        for hold in [7, 14]:
            grid.append(Candidate(f"{signal}_h{hold}", "cross_sectional", signal, hold))
    for signal in ["breakout_60d", "low_volatility_20d"]:
        for hold in [20, 40]:
            grid.append(Candidate(f"{signal}_h{hold}", "volatility", signal, hold))
    return grid
