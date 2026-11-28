"""Prospective paper-trading evaluator for live L2/aggTrades features.

No orders are sent. Signals use round r data and execute at round r+1 mid,
with fees and short-borrow carry. Evaluation is daily walk-forward:
first 50% of a UTC day's rounds = train, next 25% = validation, final 25% = test.
Candidate selection uses validation only; the test slice is untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, RESULTS
from live_collector import LIVE_DIR
from run_research import block_bootstrap_sharpe

MIN_ROUNDS = 400
FEE_BPS = 5.0
BORROW_APR = 0.05
TRAIN_FRACTION = 0.50
VAL_FRACTION = 0.25


def load_features() -> pd.DataFrame:
    paths = sorted((LIVE_DIR / "features").glob("features_*.parquet"))
    if not paths:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def candidates() -> list[dict]:
    return [
        {
            "name": f"{signal}_r{rebalance}_q{q:.2f}",
            "signal": signal, "rebalance_rounds": rebalance, "quantile": q,
        }
        for signal in ["flow_combo", "flow_reversal"]
        for rebalance in [2, 4, 8]
        for q in [0.10, 0.20]
    ]


def build_signal_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    frame = frame.copy()
    combo = frame["queue_imbalance_10"] + frame["trade_flow_imbalance"]
    frame["flow_combo"] = combo
    frame["flow_reversal"] = -combo
    wide_mid = frame.pivot_table(index="snapshot_round", columns="symbol", values="mid", aggfunc="last")
    signal_frames = {
        name: frame.pivot_table(index="snapshot_round", columns="symbol", values=name, aggfunc="last")
        for name in ["flow_combo", "flow_reversal"]
    }
    return wide_mid, signal_frames


def simulate_candidate(mid: pd.DataFrame, signal: pd.DataFrame, rebalance: int, q: float,
                       fee_bps: float = FEE_BPS, borrow_apr: float = BORROW_APR) -> pd.DataFrame:
    rounds = mid.index.to_numpy()
    symbols = mid.columns.tolist()
    nav = 1.0
    exposures = np.zeros(len(symbols))
    records = []
    execution_rounds = list(range(1, len(rounds) - 1, rebalance))
    if not execution_rounds:
        return pd.DataFrame()
    for cohort, execution_round in enumerate(execution_rounds):
        signal_round = rounds[execution_round - 1]
        row = signal.loc[signal_round]
        next_mid = mid.loc[rounds[execution_round]]
        valid = row.notna() & next_mid.notna()
        scores = row.where(valid).rank(method="first")
        n = int(valid.sum())
        k = int(np.floor(n * q))
        if k < 2:
            continue
        target = pd.Series(0.0, index=symbols)
        target.loc[scores[scores > n - k].index] = 0.5 / k
        target.loc[scores[scores <= k].index] = -0.5 / k
        turnover = float(np.abs(target.to_numpy() - exposures / nav).sum()) if cohort else 1.0
        nav *= max(0.0, 1.0 - fee_bps / 10_000.0 * turnover)
        exposures = target.to_numpy() * nav
        next_round = execution_rounds[cohort + 1] if cohort + 1 < len(execution_rounds) else len(rounds) - 1
        for current_round in range(execution_round + 1, next_round + 1):
            prev = mid.loc[rounds[current_round - 1]].to_numpy(dtype=float)
            curr = mid.loc[rounds[current_round]].to_numpy(dtype=float)
            tradable = np.isfinite(prev) & np.isfinite(curr) & (prev > 0) & (curr > 0)
            ret = np.zeros(len(symbols))
            ret[tradable] = curr[tradable] / prev[tradable] - 1.0
            pnl = float(np.dot(exposures, ret))
            nav += pnl
            exposures *= 1.0 + ret
            short_notional = float(np.abs(exposures[exposures < 0]).sum())
            nav -= short_notional * borrow_apr / (365.0 * 24.0 * 4.0)
            records.append({"snapshot_round": rounds[current_round], "ret": pnl, "nav": nav})
    return pd.DataFrame(records).set_index("snapshot_round")


def sharpe(returns: pd.Series) -> float:
    clean = returns.dropna()
    if len(clean) < 10 or clean.std(ddof=1) <= 0:
        return np.nan
    return float(clean.mean() / clean.std(ddof=1) * np.sqrt(365 * 24 * 4))


def main() -> None:
    frame = load_features()
    if frame.empty:
        raise SystemExit("No live features collected yet")
    rounds_total = frame["snapshot_round"].nunique()
    print(f"live_feature_rows={len(frame)} rounds={rounds_total} symbols={frame['symbol'].nunique()}")
    if rounds_total < MIN_ROUNDS:
        status = {
            "status": "insufficient_prospective_data",
            "rounds": rounds_total, "required_rounds": MIN_ROUNDS,
            "note": "No performance claim made; collector continues accumulating data.",
        }
        (RESULTS / "paper_trade_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2))
        return

    frame["date"] = pd.to_datetime(frame["fetch_time"], unit="s", utc=True).dt.date
    mid, signals = build_signal_matrix(frame)
    grid = candidates()
    day_rows = []
    oos_returns = []
    fee_sensitivity = {fee: [] for fee in (0, 5, 10, 20)}
    for day, day_frame in frame.groupby("date"):
        day_rounds = np.array(sorted(day_frame["snapshot_round"].unique()))
        n = len(day_rounds)
        if n < 40:
            continue
        train_end = int(n * TRAIN_FRACTION)
        val_end = train_end + int(n * VAL_FRACTION)
        train_rounds, val_rounds, test_rounds = day_rounds[:train_end], day_rounds[train_end:val_end], day_rounds[val_end:]
        if len(val_rounds) < 10 or len(test_rounds) < 10:
            continue
        mid_day = mid.loc[mid.index.isin(day_rounds)]
        scores = []
        daily_simulations = {}
        for candidate in grid:
            daily = simulate_candidate(
                mid_day, signals[candidate["signal"]].loc[signals[candidate["signal"]].index.isin(day_rounds)],
                candidate["rebalance_rounds"], candidate["quantile"],
            )
            if daily.empty:
                continue
            daily_simulations[candidate["name"]] = daily
            val_sharpe = sharpe(daily.loc[daily.index.isin(val_rounds), "ret"])
            scores.append({"candidate": candidate["name"], "val_sharpe": val_sharpe})
        if not scores:
            continue
        score_frame = pd.DataFrame(scores).dropna().sort_values("val_sharpe", ascending=False)
        if score_frame.empty or score_frame["val_sharpe"].iloc[0] <= 0:
            chosen_name = None
            test_daily = pd.Series(0.0, index=test_rounds)
        else:
            chosen_name = score_frame["candidate"].iloc[0]
            chosen = next(c for c in grid if c["name"] == chosen_name)
            test_daily = daily_simulations[chosen_name].loc[
                daily_simulations[chosen_name].index.isin(test_rounds), "ret"
            ]
            for fee in fee_sensitivity:
                alternate = simulate_candidate(
                    mid_day, signals[chosen["signal"]].loc[signals[chosen["signal"]].index.isin(day_rounds)],
                    chosen["rebalance_rounds"], chosen["quantile"], fee_bps=fee,
                )
                fee_sensitivity[fee].append(
                    alternate.loc[alternate.index.isin(test_rounds), "ret"]
                )
        oos_returns.append(test_daily)
        day_rows.append({
            "date": day, "rounds": n, "train_rounds": len(train_rounds),
            "validation_rounds": len(val_rounds), "test_rounds": len(test_rounds),
            "selected": chosen_name or "FLAT",
            "best_val_sharpe": float(score_frame["val_sharpe"].iloc[0]) if len(score_frame) else np.nan,
            "test_sharpe": sharpe(test_daily),
            "test_return": float(np.prod(1.0 + test_daily) - 1.0),
        })

    walkforward = pd.DataFrame(day_rows)
    walkforward.to_csv(RESULTS / "paper_trade_walkforward.csv", index=False)
    oos = pd.concat(oos_returns).sort_index() if oos_returns else pd.Series(dtype=float)
    oos_frame = pd.DataFrame({"ret": oos})
    oos_frame["nav"] = (1.0 + oos).cumprod()
    oos_frame.to_csv(RESULTS / "paper_trade_oos.csv", index_label="snapshot_round")
    bootstrap = block_bootstrap_sharpe(
        oos, reps=2000, block=20, periods_per_year=365.0 * 24.0 * 4.0
    ) if len(oos) >= 40 else {}
    bootstrap["trials"] = len(grid)
    bootstrap["bonferroni_p"] = min(1.0, bootstrap.get("p_sharpe_positive", 1.0) * len(grid))
    fee_rows = []
    for fee, series_list in fee_sensitivity.items():
        merged = pd.concat(series_list).sort_index() if series_list else pd.Series(dtype=float)
        fee_rows.append({"fee_bps": fee, "oos_sharpe": sharpe(merged), "oos_observations": len(merged)})
    fee_table = pd.DataFrame(fee_rows)
    fee_table.to_csv(RESULTS / "paper_trade_fee_sensitivity.csv", index=False)
    oos_sharpe = sharpe(oos)
    checks = {
        "oos_sharpe_at_least_0_5": bool(oos_sharpe >= 0.5),
        "bootstrap_p_below_0_05": bool(bootstrap.get("p_sharpe_positive", 1.0) < 0.05),
        "bonferroni_p_below_0_10": bool(bootstrap["bonferroni_p"] < 0.10),
        "positive_at_20bps": bool(fee_table.loc[fee_table["fee_bps"] == 20, "oos_sharpe"].iloc[0] > 0),
        "positive_majority_of_days": bool((walkforward["test_return"] > 0).mean() >= 0.5),
    }
    conclusion = "PROSPECTIVE EDGE CANDIDATE" if all(checks.values()) else "NO PROSPECTIVE EDGE"
    summary = {
        "status": "prospective_walk_forward_evaluated",
        "conclusion": conclusion,
        "days": len(walkforward), "oos_observations": len(oos),
        "oos_sharpe": oos_sharpe,
        "oos_total_return": float(np.prod(1.0 + oos) - 1.0) if len(oos) else np.nan,
        "positive_days": int((walkforward["test_return"] > 0).sum()) if len(walkforward) else 0,
        "trials": len(grid), "bootstrap": bootstrap,
        "fee_sensitivity": fee_table.to_dict("records"),
        "checks": checks,
    }
    (RESULTS / "paper_trade_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(walkforward.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
