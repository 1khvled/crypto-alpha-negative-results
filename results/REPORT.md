# Crypto alpha research result

**Conclusion: NO FULLY VALIDATED REPEATABLE EDGE.**

Selected without looking at the holdout: **momentum_30d_h60** (momentum_30d, 60-day holding period, top/bottom 20%).

## Period results (net of 15 bps one-way fees and 5% annual short borrow)

| period | sharpe | cagr | ann_vol | max_drawdown | calmar |
|---|---|---|---|---|---|
| Development 2021-04..2022-12 | 0.0878 | -0.6256 | 1.5109 | -0.9220 | -0.6785 |
| Validation 2023..2024 | 1.2214 | 0.8527 | 0.7159 | -0.8216 | 1.0378 |
| Holdout 2025..2026-10 | 0.2519 | -0.0662 | 0.6983 | -0.7552 | -0.0876 |
| Full 2021-04..2026-10 | 0.4012 | -0.1035 | 1.0288 | -0.9220 | -0.1123 |

## Statistical checks

- Holdout 7-day block-bootstrap Sharpe 95% interval: -0.969 to 1.504.
- Holdout one-sided bootstrap p: 0.3569; Bonferroni p across 32 candidates: 1.0000.
- Holdout HAC t-stat (7 lags): 0.40.
- Holdout Sharpe at 30 bps fees: 0.237.
- Leave-one-asset-out holdout Sharpe: min -0.449, 5th percentile 0.210, median 0.247.

## Acceptance checks

| check | passed |
|---|---|
| positive_development | True |
| positive_validation | True |
| positive_holdout | True |
| holdout_sharpe_at_least_0_5 | False |
| holdout_bootstrap_p_below_0_05 | False |
| holdout_bonferroni_p_below_0_10 | False |
| positive_holdout_at_30bps | True |
| loo_5th_percentile_positive | True |
| positive_at_least_3_of_4_recent_calendar_years | True |
| selection_pool_nonempty | True |

## Important limitations

This is a historical research result, not a guarantee or live-trading recommendation. Spot shorting assumes margin/borrow availability; the modeled borrow rate may differ by asset and venue. Binance klines do not provide historical order-book depth, so slippage is represented by fee sensitivity rather than a full market-impact model. Failed and delisted assets are included, but unresolved terminal prices are conservatively charged an exit fee at their last mark. Taxes, exchange outages, and venue-specific trading restrictions are not modeled.

Reproduce with `.venv\Scripts\python.exe run_research.py`. Raw data and all metrics are stored under `data/` and `results/`.
