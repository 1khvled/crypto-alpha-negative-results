# GitHub open-source edge survey

Date: 2026-11-28. Performed with Agent Reach's GitHub CLI backend (`gh search repos`, `gh search code`, `gh api`).

## Searches

- `binance arbitrage`
- `crypto funding rate arbitrage binance`
- `crypto statistical arbitrage`
- `crypto market neutral funding`
- `crypto trading bot`

## Findings

The GitHub ecosystem is dominated by **execution frameworks**, not published, independently validated alpha:

| Repository | Stars | Claim | Assessment |
|---|---:|---|---|
| `freqtrade/freqtrade` | 57k | Open-source trading bot framework | Framework, not an edge. |
| `hummingbot/hummingbot` | 21k | Market-making/HFT framework | Framework, not an edge. |
| `abailey81/Crypto-Statistical-Arbitrage` | 6 | Altcoin stat-arb Sharpe 1.61; BTC futures curve Sharpe 5.81 | Most credible claim. Uses 211 symbols, 32 venues, ML filters, 2022–2024 walk-forward, 0.20% CEX / 0.5–1.5% DEX costs. Different universe, period and information set from this study; not directly comparable. |
| `SpencerLuck/Crypto-Statistical-Arbitrage` | 3 | Exploration of stat arb | Research demo, no robust holdout evidence. |
| `Snow-Ouyang/crypto-pca-stat-arb` | 3 | PCA residual OU mean reversion | Same idea class as above; no independent validation here. |
| `bradleyboyuyang/Binance-Arbitrage` | 81 | Binance cash-and-carry arbitrage bot | Execution bot. The underlying basis/funding trade was tested in this study and failed net-of-cost holdout. |
| Other arbitrage bots | <20 | Triangular/internal arbitrage | Latency/execution opportunities, not a 6-year mid-cap long/short alpha. |

## Conclusion from the survey

No public repository provided a directly transferable, pre-registered, costed edge on the same frozen mid-cap universe. The one substantive claim — cointegration/PCA residual mean reversion — inspired a new family in this study (`run_pairs_research.py`), re-implemented with next-open execution, explicit costs, block bootstrap, Bonferroni correction, and the untouched 2025–2026 holdout. See `results/pairs_summary.json`: validation Sharpe 0.83 but holdout Sharpe -0.76, bootstrap p 0.917, Bonferroni p 1.0 — the claimed edge did not replicate.

High advertised Sharpe ratios from short walk-forward windows with many symbols/venues and ML filters are vulnerable to selection bias and are not evidence of a repeatable edge without an untouched holdout and multiple-testing correction.
