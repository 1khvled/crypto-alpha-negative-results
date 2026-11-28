# Searching for Repeatable Alpha in Mid-Cap Crypto: A Negative-Result Study with Free Public Data

**Author:** Abdelli Khaled  
**Date:** 2026-11-28  
**Status:** Research note / reproducible negative result

## Abstract

We test whether a repeatable, cost-net long/short edge exists in liquid mid-cap Binance crypto markets using only free public data. The frozen universe consists of 60 USDT spot pairs selected as of December 2020, excluding BTC, ETH, other mega caps, stables, wrapped assets, and leveraged tokens; failed and delisted assets remain in scope. We evaluate twelve distinct information sets, including daily OHLCV, funding rates, spot/perp basis, aggTrades-derived order flow, prospective live L2 queue data, cross-venue Binance/Bybit relative value, historical Binance bookDepth, open-interest/long-short metrics, ICT-style chart concepts, adaptive regimes, GitHub-inspired pairs residual mean reversion, and Binance premium-index basis. Every family uses next-open execution, explicit trading costs, a 7-day stationary block bootstrap, Bonferroni correction, and an untouched 2025–2026 holdout where history permits. No strategy achieved statistically significant net alpha. The best validation-selected spot strategy produced holdout Sharpe 0.252 (bootstrap p = 0.357, Bonferroni p = 1.0) and a 92% full-period drawdown. We conclude that, for this universe and free public information sets, there is no evidence of a deployable repeatable edge. All code, pre-registrations, and results are public.

## 1. Introduction

Crypto markets are often claimed to be inefficient, but transaction costs, short availability, delistings, and data snooping make naive backtests unreliable. This study applies a quant-style protocol: freeze the universe and candidate grid before evaluation, execute at the next open after the signal, charge realistic costs, correct for multiple testing, and reserve a final holdout.

The guiding question is simple: can a mid-cap crypto long/short strategy earn repeatable net alpha using data anyone can download for free?

## 2. Data and universe

### 2.1 Sources

All historical data came from free public endpoints:

- Binance spot monthly 1h klines (`data.binance.vision`).
- Binance USDT-M monthly/daily klines, funding rates, metrics, and bookDepth.
- Bybit v5 market kline and funding history APIs.
- Free historical L2 sources were surveyed; only Binance's own bookDepth archive provided multi-year mid-cap coverage. Commercial L2 archives were excluded because the task required free data.
- Prospective live L2 depth and aggTrades snapshots were collected directly via public Binance REST endpoints.

No proprietary or paid dataset was used. No API secret was printed or stored.

### 2.2 Universe construction

The universe was frozen in December 2020 using median hourly quote volume, requiring at least 480 hourly bars and $50k median hourly volume. BTC, ETH, BNB, XRP, ADA, DOGE, LTC, BCH, TRX, DOT, LINK, SOL, AVAX, TON, SHIB, stablecoins, fiat pairs, wrapped assets, and leveraged tokens were excluded. The top 60 names were selected. Delisted assets were retained, avoiding survivorship bias.

Daily eligibility was recomputed at each signal date using only trailing data: 30-day median quote volume ≥ $2M and sufficient valid price/vol observations.

### 2.3 Storage and compute

The raw archive occupied roughly 120 MiB after download; compiled daily panels were ~11 MiB in RAM. Large bookDepth files were streamed and discarded after aggregation. Total project size including the isolated Python environment remained under 700 MiB.

## 3. Methodology

### 3.1 Execution model

Signals computed at UTC close `t` execute at UTC open `t+1`. Returns are open-to-open. Position weights are dollar-neutral, with gross exposure normalized to one. Weights drift between rebalances, and turnover costs are charged on each rebalance. For perpetual futures, funding is included as a cashflow; for spot shorts, a 5% annual borrow cost is charged.

### 3.2 Cost model

- Spot: 15 bps one-way fees plus 5% borrow APR.
- Perps: 5 bps one-way per leg; cross-venue pair trades: 10 bps one-way.
- Fee sensitivities: 0–50 bps.
- Missing/delisted prices force an exit at the last mark with an exit fee.

### 3.3 Statistical protocol

Development and validation periods are used for candidate selection; the 2025–2026 holdout is untouched. Significance uses a 7-day stationary circular block bootstrap with 2,000–3,000 resamples, a one-sided p-value for positive Sharpe, and Bonferroni correction across each family's candidate count. HAC t-statistics and yearly/monthly returns are also reported.

## 4. Strategy families

We tested twelve families plus a composite:

1. **Spot cross-sectional:** 3/7/14-day reversal, 30/90/180-day momentum, breakout, flow, low-volatility; 32 candidates.
2. **Funding carry:** cross-sectional long low funding / short high funding; 16 candidates.
3. **Spot/perp basis carry:** long perp/short spot at discount and reverse at premium; 30 candidates.
4. **AggTrades-derived order flow:** intraday taker-buy imbalance at close, open, and trend; 60 pre-registered candidates.
5. **Live L2 queue imbalance:** prospective depth50 + aggTrades polling, 12 pre-registered candidates with daily walk-forward.
6. **Cross-venue RV:** Binance vs Bybit funding differential and venue basis; 12 pre-registered candidates.
7. **Historical binance bookDepth:** queue imbalance at ±1/2/5% bands, weekly sampled from 2023; 12 pre-registered candidates.
8. **ICT-style concepts:** fair-value-gap fills, liquidity sweeps, break-of-structure, premium/discount zones; 12 pre-registered candidates.
9. **Adaptive regime:** momentum in uptrends, reversal in downtrends; 16 exploratory candidates.
10. **Pairs residual RV:** correlation-screened OLS hedge ratios and spread z-scores, inspired by GitHub stat-arb repos; 12 pre-registered candidates.
11. **Open interest / long-short metrics:** weekly OI, top-trader L/S, account L/S, taker L/S; 12 pre-registered candidates.
12. **PremiumIndex basis:** perpetual premium-index carry, reversal, and premium-vs-funding; 12 pre-registered candidates.
13. **Composite:** fixed 50/50 spot momentum + funding carry.

## 5. Results

| Family | Selected candidate | Dev Sharpe | Validation Sharpe | Holdout Sharpe | Bootstrap p |
|---|---|---:|---:|---:|---:|
| Spot cross-sectional | momentum_30d_h60 | 0.088 | 1.221 | 0.252 | 0.357 |
| Funding carry | funding_carry_7d_h20 | 0.186 | 1.260 | -0.229 | 0.647 |
| Basis carry | basis_carry_h40_q0.20 | -1.448 | -1.870 | 0.474 | 0.338 |
| AggTrades order flow | ofi_trend_continuation_h10_q0.20 | 0.049 | 0.717 | -0.623 | 0.849 |
| Live L2 queue imbalance | flow_reversal_r8_q0.20 | — | — | -12.03 | 0.881 |
| Cross-venue RV | funding_diff_30d_h40 | -1.265 | -0.242 | 0.322 | 0.242 |
| bookDepth queue imbalance | depth_imb_1_h28 | 1.424 | 1.230 | -0.082 | 0.561 |
| ICT concepts | liquidity_sweep_h10 | 0.191 | 0.506 | -0.432 | 0.752 |
| Adaptive regime | adaptive_mom90_rev7_h40 | 0.098 | 0.736 | -0.622 | 0.839 |
| Composite | fixed weights | 0.143 | 1.267 | 0.016 | 0.500 |
| GitHub-inspired pairs residual | pairs_w60_z1.5_h20 | 0.353 | 0.825 | -0.756 | 0.917 |
| Open interest / long-short metrics | toptrader_contrarian_h28 | 1.572 | 0.888 | -0.017 | 0.511 |
| PremiumIndex basis | premium_carry_30_h5 | 0.441 | 1.140 | -0.461 | 0.768 |
| Top-of-book queue | spread_contrarian_s1 | 1.307 | 1.241 | n/a (archive ends 2024-03) | n/a |

Every family failed at least one acceptance criterion, usually holdout sign, bootstrap significance, or Bonferroni correction. The strongest spot candidate's 95% bootstrap Sharpe interval was [-0.969, 1.504]; its HAC t-stat was 0.40; its full-period CAGR was -10.4% with a 92.2% max drawdown.

## 6. Robustness and structural checks

Independent verifiers checked selection reproducibility, source hashes against pre-registration, NAV reconciliation, nonnegative fees, dollar-neutral weights, no BTC/ETH traded, no order endpoints in live code, and storage caps. All structural checks passed in every completed family. Unit tests covered look-ahead safety, fee/borrow accounting, funding sign, and collector timestamp integrity.

## 7. Limitations

- Binance klines do not include full historical L3 order flow; bookDepth provides only percentage-band depth from 2023.
- Live prospective data covered a short sample and was interrupted by a server restart.
- L2 queue position is not observable in public data; queue-imbalance proxies are incomplete.
- Borrow availability and venue-specific margin rules are approximated.
- Cross-venue and bookDepth universes were smaller (15–20 symbols) due to data availability.
- A negative result does not prove no edge exists globally; it proves none was found under this universe, data, and protocol.

## 8. Conclusion

For liquid mid-cap Binance crypto markets, free public OHLCV, funding, basis, order-flow, cross-venue, book-depth, and chart-concept data did not yield a repeatable net-alpha strategy after costs and multiple-testing correction. The appropriate conclusion is to reject the hypothesis of an easily exploitable edge in this data class, not to lower the statistical threshold. Finding a real edge would require a genuinely different information set or execution advantage.

## 9. Reproducibility

All code, pre-registration files, designs, candidate tables, summaries, and verification outputs are included in this repository. Raw data is excluded but regenerable. See `README.md` for commands.

## 10. Ethics and disclosure

This is academic research, not financial advice. No personal account was used for posting or trading. No paid model or paid data feed was used. The live collector never sent orders.
