# Crypto Alpha Research: A Negative-Result Case Study

This repository documents a systematic search for a repeatable, cost-net long/short edge in mid-cap Binance crypto markets using **only free public data**. The result is negative: across nine distinct strategy families and one disciplined composite, **no candidate produced statistically significant out-of-sample net alpha** under next-open execution, explicit costs, block-bootstrap inference, and Bonferroni correction.

This is a research artifact, not an investment recommendation. Do not deploy any strategy in this repository.

## Headline result

| Information set | Validation-selected candidate | Holdout Sharpe | Bootstrap p | Verdict |
|---|---|---:|---:|---|
| Spot cross-sectional | momentum_30d_h60 | 0.252 | 0.357 | Fail |
| USDT-M funding carry | funding_carry_7d_h20 | -0.229 | 0.647 | Fail |
| Spot/perp basis carry | basis_carry_h40_q0.20 | 0.474 | 0.338 | Fail |
| AggTrades-derived order flow | ofi_trend_continuation_h10_q0.20 | -0.623 | 0.849 | Fail |
| Live L2 queue imbalance (prospective) | flow_reversal_r8_q0.20 | -12.03 | 0.881 | Fail |
| Cross-venue Binance/Bybit RV | funding_diff_30d_h40 | 0.322 | 0.242 | Fail |
| Binance bookDepth queue imbalance | depth_imb_1_h28 | -0.082 | 0.561 | Fail |
| ICT-style chart concepts | liquidity_sweep_h10 | -0.432 | 0.752 | Fail |
| Adaptive regime | adaptive_mom90_rev7_h40 | -0.622 | 0.839 | Fail |
| Spot+funding composite | fixed 50/50 weights | 0.016 | 0.500 | Fail |

Best validation-selected spot strategy had holdout Sharpe 0.252, bootstrap p 0.357, and Bonferroni p 1.0. Its full-period max drawdown was 92%.

## Design principles

- **Frozen historical universe:** top 60 liquid USDT pairs as of December 2020, excluding BTC/ETH/other mega caps, stables/fiat, wrapped and leveraged tokens. Failed/delisted assets remain in scope.
- **Point-in-time eligibility:** trailing 30-day quote-volume filter, no future symbols.
- **No look-ahead:** signal at close `t`, execution at open `t+1`, open-to-open P&L.
- **Dollar-neutral:** top/bottom quantiles, inverse-vol weights where applicable.
- **Realistic costs:** 15 bps one-way spot, 5–10 bps perp, 5% short-borrow APR, explicit funding where relevant.
- **Multiple testing:** stationary block bootstrap and Bonferroni correction across each frozen candidate grid.
- **Untouched holdout:** 2025-01 to 2026-10 for historical studies; prospective live study has its own pre-registered daily walk-forward.
- **Resource limits:** under 10 GB disk and ~128 MB research Python RSS; raw files streamed/discarded where large.

See [`PAPER.md`](PAPER.md) for the full methodology and results discussion.

## Repository layout

- `config.py` — paths, universe size, storage caps.
- `build_universe.py` — historical point-in-time universe construction.
- `download_data.py`, `compile_data.py` — hourly spot archive and daily panel.
- `download_futures.py`, `compile_futures.py` — Binance USDT-M klines/funding.
- `build_orderflow_features.py`, `run_orderflow_research.py` — aggTrades-derived flow.
- `download_bybit.py`, `run_crossvenue_research.py` — cross-venue Binance/Bybit RV.
- `download_bookdepth.py`, `run_bookdepth_research.py` — free historical Binance bookDepth.
- `download_metrics.py`, `run_metrics_research.py` — open interest / long-short ratios.
- `run_ict_research.py` — ICT-style concepts.
- `live_api_check.py`, `live_collector.py`, `paper_trade_engine.py` — prospective live paper trading. No orders are sent.
- `strategy_lab.py` — shared leakage-safe simulator and metrics.
- `*_design.json` — pre-registered designs frozen before evaluation.
- `results/` — candidate tables, summaries, verification CSVs, charts.
- `FINAL_VERDICT.md` — running final verdict.

Raw market data is intentionally excluded from git. It can be regenerated with the download scripts.

## Reproduce

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_strategy_lab.py test_live_collector.py
.\.venv\Scripts\python.exe build_universe.py
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe compile_data.py
.\.venv\Scripts\python.exe run_research.py
```

Other families have their own `download_*` and `run_*_research.py` scripts. Each `results/*_design.json` records the candidate grid, splits, costs, and source hashes before evaluation.

## Credentials and safety

The original task referenced `D:\Binance_Prediction_Market_Maker_Suite\.env`. This repository contains **no API keys, secrets, wallet IDs, or personal account data**. The live collector uses the Binance API key only for a read-only `/api/v3/account` capability check and never calls an order, wallet, or withdrawal endpoint. Market data comes from public endpoints/archives.

No paid model, paid data feed, or proprietary dataset was used.

## License

MIT. See `LICENSE`.
