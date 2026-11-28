"""Focused tests for timing, neutrality, costs, and look-ahead safety."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from strategy_lab import MarketData, load_market_data, make_execution_dates, make_targets, simulate


def synthetic_market(n_days=120, n_symbols=24) -> MarketData:
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    symbols = [f"S{i}" for i in range(n_symbols)]
    rng = np.random.default_rng(7)
    returns = rng.normal(0, 0.02, size=(n_days, n_symbols))
    close = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=symbols)
    open_ = close.shift(1).fillna(100) * (1 + rng.normal(0, 0.002, close.shape))
    volume = pd.DataFrame(10_000_000.0, index=dates, columns=symbols)
    eligible = pd.DataFrame(True, index=dates, columns=symbols)
    vol = pd.DataFrame(0.5, index=dates, columns=symbols)
    signal = pd.DataFrame(rng.normal(size=close.shape), index=dates, columns=symbols)
    return MarketData(
        dates, symbols, open_, close * 1.01, close * 0.99, close, volume,
        pd.DataFrame(0.5, index=dates, columns=symbols), close.pct_change(fill_method=None),
        vol, eligible, {"test_signal": signal},
    )


class StrategyTests(unittest.TestCase):
    def test_target_is_neutral_and_uses_prior_close(self):
        data = synthetic_market()
        execution = [data.dates[30]]
        targets, audit = make_targets(data, "test_signal", execution)
        target = targets[data.dates[30]]
        self.assertAlmostEqual(float(target.sum()), 0.0, places=10)
        self.assertAlmostEqual(float(target.abs().sum()), 1.0, places=10)
        self.assertEqual(int((target > 0).sum()), 4)
        self.assertEqual(int((target < 0).sum()), 4)
        signal_row = data.signals["test_signal"].iloc[29]
        self.assertTrue((target.loc[signal_row.nlargest(4).index] > 0).all())
        self.assertTrue((target.loc[signal_row.nsmallest(4).index] < 0).all())
        self.assertEqual(audit.iloc[0]["signal_date"], data.dates[29])

        # Changing the execution-day signal must not change the target.
        changed = synthetic_market()
        changed.signals["test_signal"].iloc[30] = changed.signals["test_signal"].iloc[30].rank(ascending=False) * 1000
        targets2, _ = make_targets(changed, "test_signal", execution)
        pd.testing.assert_series_equal(target, targets2[data.dates[30]])

    def test_flat_strategy_has_zero_return(self):
        data = synthetic_market()
        targets = {data.dates[10]: pd.Series(0.0, index=data.symbols)}
        daily, _ = simulate(data, targets, hold_days=5, fee_bps=15, short_borrow_apr=0.05, end="2021-03-01")
        self.assertTrue(np.allclose(daily["ret"], 0.0))
        self.assertAlmostEqual(daily["nav"].iloc[-1], 1.0)

    def test_fees_reduce_nav(self):
        data = synthetic_market()
        target = pd.Series(0.0, index=data.symbols)
        target.iloc[0:2] = 0.25
        target.iloc[2:4] = -0.25
        targets = {data.dates[10]: target}
        cheap, _ = simulate(data, targets, hold_days=5, fee_bps=0, short_borrow_apr=0, end="2021-02-15")
        costly, _ = simulate(data, targets, hold_days=5, fee_bps=50, short_borrow_apr=0.20, end="2021-02-15")
        self.assertLess(costly["nav"].iloc[-1], cheap["nav"].iloc[-1])
        self.assertGreater(costly["fee_cost"].sum(), 0)
        self.assertGreater(costly["borrow_cost"].sum(), 0)

    def test_funding_sign_long_pays_short_receives(self):
        data = synthetic_market()
        funding = pd.DataFrame(0.0, index=data.dates, columns=data.symbols)
        funding.iloc[11, 0] = 0.01  # positive funding on the long leg
        data.funding_sum = funding
        target = pd.Series(0.0, index=data.symbols)
        target.iloc[0:2] = 0.25
        target.iloc[2:4] = -0.25
        daily, _ = simulate(
            data, {data.dates[10]: target}, hold_days=1, fee_bps=0,
            short_borrow_apr=0, end="2021-01-12",
        )
        self.assertAlmostEqual(daily["funding_pnl"].sum(), -0.0025, places=10)

    def test_future_prices_do_not_change_past_features(self):
        dates = pd.date_range("2021-01-01", periods=100, freq="D")
        symbols = [f"S{i}" for i in range(6)]
        rng = np.random.default_rng(11)
        rows = []
        for date in dates:
            for symbol in symbols:
                price = float(np.exp(rng.normal(0, 0.02)))
                rows.append({
                    "date": date, "symbol": symbol, "open": price, "high": price * 1.01,
                    "low": price * 0.99, "close": price, "volume": 1000.0,
                    "quote_volume": 10_000_000.0, "trades": 100,
                    "taker_buy_base": 500.0, "taker_buy_quote": 5_000_000.0,
                    "taker_buy_ratio": 0.5,
                })
        frame = pd.DataFrame(rows)
        cutoff = dates[60]
        changed = frame.copy()
        future = changed["date"] > cutoff
        changed.loc[future, "close"] *= 3.0
        changed.loc[future, "open"] *= 3.0
        with tempfile.TemporaryDirectory() as temp:
            p1, p2 = Path(temp) / "a.parquet", Path(temp) / "b.parquet"
            frame.to_parquet(p1, index=False)
            changed.to_parquet(p2, index=False)
            original = load_market_data(p1)
            modified = load_market_data(p2)
        for signal_name in ["reversal_7d", "momentum_30d", "low_volatility_20d"]:
            pd.testing.assert_frame_equal(
                original.signals[signal_name].loc[:cutoff],
                modified.signals[signal_name].loc[:cutoff],
            )
        pd.testing.assert_frame_equal(original.eligible.loc[:cutoff], modified.eligible.loc[:cutoff])


if __name__ == "__main__":
    unittest.main(verbosity=2)
