# Final verdict: no validated repeatable edge found

**Date:** 2026-11-27  
**Data:** Binance public spot and USDT-M perpetual archives only, January 2021–October 2026. No `.env` secret was read or used.

## Result

After twelve strategy families and a disciplined composite, **no strategy cleared the repeatability bar** on the untouched holdout. The strongest validation-selected candidate had holdout Sharpe 0.25, block-bootstrap p=0.357, and Bonferroni p=1.0. It was not statistically distinguishable from zero and had a 92% full-period drawdown. The final pre-registered aggTrades-derived order-flow search also failed (holdout Sharpe -0.623, p=0.849).

## All families

| Family | Validation-selected candidate | Dev Sharpe | Validation Sharpe | Holdout Sharpe | Holdout bootstrap p | Verdict |
|---|---|---:|---:|---:|---:|---|
| Spot cross-sectional | momentum_30d_h60 | 0.088 | 1.221 | 0.252 | 0.357 | Fail |
| Perp funding carry | funding_carry_7d_h20 | 0.186 | 1.260 | -0.229 | 0.647 | Fail |
| Spot/perp basis carry | basis_carry_h40_q0.20 | -1.448 | -1.870 | 0.474 | 0.338 | Fail |
| AggTrades-derived order flow (pre-registered) | ofi_trend_continuation_h10_q0.20 | 0.049 | 0.717 | -0.623 | 0.849 | Fail |
| Adaptive regime (exploratory) | adaptive_mom90_rev7_h40 | 0.098 | 0.736 | -0.622 | 0.839 | Fail |
| 50/50 spot+funding composite (exploratory) | fixed weights | 0.143 | 1.267 | 0.016 | 0.500 | Fail |
| Cross-venue Binance/Bybit RV (pre-registered) | funding_diff_30d_h40 | -1.265 | -0.242 | 0.322 | 0.242 | Fail |
| Binance bookDepth queue imbalance (pre-registered) | depth_imb_1_h28 | 1.424 | 1.230 | -0.082 | 0.561 | Fail |
| ICT concepts (pre-registered) | liquidity_sweep_h10 | 0.191 | 0.506 | -0.432 | 0.752 | Fail |
| Pairs residual RV (GitHub-inspired) | pairs_w60_z1.5_h20 | 0.353 | 0.825 | -0.756 | 0.917 | Fail |
| Open interest / long-short metrics | toptrader_contrarian_h28 | 1.572 | 0.888 | -0.017 | 0.511 | Fail |
| PremiumIndex basis / term structure | premium_carry_30_h5 | 0.441 | 1.140 | -0.461 | 0.768 | Fail |
| Top-of-book queue (bookTicker) | spread_contrarian_s1 | 1.307 | 1.241 | n/a | n/a | Data-limited |

## Why this is a negative result, not an inconclusive one

- Development/validation performance was strong in some families but did **not persist** in the holdout.
- Costs are modeled conservatively: 15 bps one-way spot fees, 5% short-borrow APR; funding/basis strategies use 5 bps perp taker fees and explicit funding cashflows.
- Signals execute at the **next UTC open**, after the signal close, with no same-bar lookahead.
- The universe was frozen in December 2020 and includes failed/delisted coins, so results are not based only on today’s survivors.
- Bootstrap p-values use 7-day stationary blocks; Bonferroni correction covers the full 32-candidate frozen spot grid and the 60-candidate pre-registered order-flow grid.
- The order-flow search was frozen before evaluation: `results/orderflow_design.json` records the 60 candidates, splits, costs, and source hashes; `results/orderflow_verification.csv` confirms the hashes were unchanged and all 15 structural checks passed.
- The composite used fixed equal weights chosen independently of holdout returns, and the two legs were positively correlated (0.77), so it did not diversify.

## Best candidate if forced to choose

`momentum_30d_h60` (long/short top and bottom 20% by 30-day momentum, 60-day holding, inverse-vol weights):

- Development 2021-04..2022-12: Sharpe 0.088, CAGR -62.6%, max drawdown -92.2%
- Validation 2023..2024: Sharpe 1.221, CAGR 85.3%, max drawdown -82.2%
- Holdout 2025..2026-10: Sharpe 0.252, CAGR -6.6%, max drawdown -75.5%
- Holdout Sharpe at 30 bps fees: 0.237
- Holdout 95% bootstrap interval: -0.969 to 1.504
- HAC t-stat: 0.40

This is **not** an investable edge.

## Resource compliance

- Raw/processed research data: ~273 MiB.
- Futures/funding data: ~279 MiB total data directory after futures download.
- Full project including isolated Python environment: under 700 MiB.
- Peak research Python process memory: ~128 MB.
- No browser was used; no user browser session was touched.
- No paid model or paid data feed was used.

## Reproduce

See `README.md`. Key outputs:

- `results/summary.json`, `results/REPORT.md`
- `results/funding_summary.json`, `results/funding_candidates.csv`
- `results/basis_summary.json`, `results/basis_candidates.csv`
- `results/regime_summary.json`, `results/regime_candidates.csv`
- `results/orderflow_design.json`, `results/orderflow_summary.json`, `results/orderflow_candidates.csv`, `results/orderflow_verification.csv`
- `results/verification.csv`

## Prospective live study (in progress)

A read-only signed check confirmed the `.env` API key pair authenticates (`status=200`, no order/wallet endpoint called). The frozen universe has 60 historical symbols, of which 43 are currently tradable. A 2-minute validation session collected 344 L2/aggTrades-derived rows across 43 symbols and 8 correctly timestamped rounds; all 13 live structural checks passed. At the pre-registered 400-round threshold, the daily walk-forward test selected on validation and produced OOS Sharpe 18.76 over only 2 days/102 test observations, but the 7-day-block bootstrap p was 0.144, Bonferroni p 1.0, and the 95% Sharpe CI was -20.5 to +52.3. After the full 2-hour run (480 rounds, 20,976 rows, 8 transient fetch errors out of ~20,640 requests), OOS Sharpe was 10.28 over 122 observations with bootstrap p 0.213 and Bonferroni p 1.0. A clean 24-hour run was interrupted by a server restart after 1,020 rounds (43,860 rows, 4.9 MiB); its walk-forward test on one UTC day produced OOS Sharpe -12.03 with bootstrap p 0.881 and Bonferroni p 1.0. All 5 acceptance checks failed. No prospective edge was found.

## Recommendation

Do not deploy any of these strategies. To find a real edge, the next research step would need a different information set—historical order-book depth/queue imbalance, verified execution-quality data, or a broader cross-venue dataset—rather than more parameter search on daily OHLCV, which has now been tested thoroughly without holdout confirmation.
