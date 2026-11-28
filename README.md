# Crypto Alpha Research: A Negative-Result Case Study

[![tests](https://github.com/1khvled/crypto-alpha-negative-results/actions/workflows/tests.yml/badge.svg)](https://github.com/1khvled/crypto-alpha-negative-results/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![python](https://img.shields.io/badge/python-3.12-blue)](requirements.txt)
[![data](https://img.shields.io/badge/data-free%20public%20only-orange)](README.md#data-sources)

**A reproducible, pre-registered search for a repeatable long/short edge in mid-cap crypto — and a clean negative result.**

No paid data, no paid models, no secrets, no live orders.

---

## Table of contents

- [Why this repo exists](#why-this-repo-exists)
- [Headline result](#headline-result)
- [Protocol](#protocol)
- [Data sources](#data-sources)
- [What was tested](#what-was-tested)
- [Quickstart](#quickstart)
- [Repository map](#repository-map)
- [Verification](#verification)
- [Safety and credentials](#safety-and-credentials)
- [Citation](#citation)

---

## Why this repo exists

Most crypto "alpha" claims fail because of look-ahead, ignored fees, survivorship bias, and parameter search on the same holdout. This repo does the opposite: it freezes the universe, pre-registers each candidate grid, executes at the next open, charges costs, corrects for multiple testing, and publishes the failures.

The finding is negative: **no tested strategy produced statistically significant net alpha on the untouched holdout.** Publishing that result is the point.

## Headline result

| Family | Selected candidate | Holdout Sharpe | Bootstrap p | Verdict |
|---|---|---:|---:|---|
| Spot cross-sectional | momentum_30d_h60 | 0.252 | 0.357 | Fail |
| USDT-M funding carry | funding_carry_7d_h20 | -0.229 | 0.647 | Fail |
| Spot/perp basis carry | basis_carry_h40_q0.20 | 0.474 | 0.338 | Fail |
| AggTrades order flow | ofi_trend_continuation_h10_q0.20 | -0.623 | 0.849 | Fail |
| Live L2 queue imbalance | flow_reversal_r8_q0.20 | -12.03 | 0.881 | Fail |
| Cross-venue Binance/Bybit RV | funding_diff_30d_h40 | 0.322 | 0.242 | Fail |
| Binance bookDepth | depth_imb_1_h28 | -0.082 | 0.561 | Fail |
| ICT chart concepts | liquidity_sweep_h10 | -0.432 | 0.752 | Fail |
| Adaptive regime | adaptive_mom90_rev7_h40 | -0.622 | 0.839 | Fail |
| Spot+funding composite | fixed 50/50 weights | 0.016 | 0.500 | Fail |
| GitHub-inspired pairs residual | pairs_w60_z1.5_h20 | -0.756 | 0.917 | Fail |
| Open interest / long-short metrics | toptrader_contrarian_h28 | -0.017 | 0.511 | Fail |
| PremiumIndex basis / term structure | premium_carry_30_h5 | -0.461 | 0.768 | Fail |
| Top-of-book queue (bookTicker) | spread_contrarian_s1 | n/a | n/a | Data-limited: no 2025–26 data |

Best validation-selected spot strategy: holdout Sharpe **0.252**, bootstrap p **0.357**, Bonferroni p **1.0**, 95% Sharpe CI **[-0.969, 1.504]**, full-period max drawdown **92%**. That is not an edge.

Full write-up: [`PAPER.md`](PAPER.md). LaTeX source: [`paper/main.tex`](paper/main.tex). Typeset PDF: [`paper/CRYPTO_ALPHA_RESEARCH.pdf`](paper/CRYPTO_ALPHA_RESEARCH.pdf). Running verdict: [`FINAL_VERDICT.md`](FINAL_VERDICT.md).

## Protocol

1. **Frozen universe:** Dec-2020 top-60 liquid USDT pairs, excluding BTC/ETH/other mega caps, stables, wrapped and leveraged tokens. Delisted assets remain in scope.
2. **Point-in-time eligibility:** trailing 30-day quote volume only; no future symbols.
3. **No look-ahead:** signal at close `t`, execution at open `t+1`, open-to-open P&L.
4. **Costs:** 15 bps one-way spot, 5–10 bps perp, 5% short-borrow APR, explicit funding where applicable; fee sensitivities included.
5. **Inference:** 7-day stationary block bootstrap, one-sided p-value, Bonferroni correction across each frozen grid, HAC t-stat, yearly/monthly attribution.
6. **Holdout:** 2025-01 to 2026-10 untouched for historical families; prospective live study has its own pre-registered daily walk-forward.

Every `results/*_design.json` records the grid, splits, costs, and source hashes **before** evaluation.

## Data sources

- Binance public spot archive: monthly 1h klines.
- Binance USDT-M public archive: klines, funding, metrics, bookDepth.
- Bybit v5 public market API: daily klines and funding history.
- Prospective live L2 depth and aggTrades via public Binance REST endpoints.
- GitHub survey of open-source "edges": [`GITHUB_SURVEY.md`](GITHUB_SURVEY.md).

No proprietary dataset, paid feed, or paid model was used.

## What was tested

Daily OHLCV + taker flow, funding carry, spot/perp basis, 1h order-flow imbalance, live L2 queue imbalance, cross-venue relative value, historical book-depth imbalance, open interest / long-short ratios, ICT-style chart concepts, adaptive regimes, and disciplined composites. See the paper for details.

## Quickstart

```powershell
git clone https://github.com/1khvled/crypto-alpha-negative-results.git
cd crypto-alpha-negative-results

uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# Unit tests (CI runs the same)
.\.venv\Scripts\python.exe -m unittest -v test_strategy_lab.py test_live_collector.py

# Rebuild the headline spot study
.\.venv\Scripts\python.exe build_universe.py
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe compile_data.py
.\.venv\Scripts\python.exe run_research.py
.\.venv\Scripts\python.exe verify_outputs.py
```

Each additional family has `download_*.py` / `run_*_research.py` scripts and a matching design file. Raw market data is excluded from git but regenerable.

## Repository map

| Path | Purpose |
|---|---|
| `config.py` | paths, caps, universe settings |
| `strategy_lab.py` | leakage-safe simulator, metrics, targets |
| `build_universe.py` | point-in-time universe |
| `download_*.py` / `compile_*.py` | free data acquisition and compaction |
| `run_*_research.py` | pre-registered strategy families |
| `verify_*.py` | independent structural checks |
| `live_*.py`, `paper_trade_engine.py` | read-only live paper trading (no orders) |
| `results/` | candidate tables, summaries, verifications, charts |
| `docs` / `PAPER.md` | research write-up |
| `FINAL_VERDICT.md` | conclusion and all-family table |

## Verification

- 6/6 unit tests pass.
- Structural verifiers check selection reproducibility, source hashes, NAV reconciliation, dollar-neutral weights, no BTC/ETH traded, nonnegative fees, no order endpoints, storage caps.
- CI runs the unit tests on every push via GitHub Actions.

## Safety and credentials

The original task referenced a local `.env` containing Binance credentials. **No key, secret, wallet ID, balance, or personal account data is in this repository.** The live collector uses the API key only for a read-only `/api/v3/account` capability check and never calls an order or wallet endpoint.

This is research, not financial advice. Do not deploy these strategies.

## Citation

See [`CITATION.cff`](CITATION.cff). Short form:

> Abdelli Khaled. *Searching for Repeatable Alpha in Mid-Cap Crypto: A Negative-Result Study with Free Public Data.* 2026.

MIT licensed.
