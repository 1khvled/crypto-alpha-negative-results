# Contributing

Contributions are welcome, especially replications with different universes, cost models, or data sources.

## Rules of the road

1. **Pre-register before evaluation.** Add a `*_design.json` with candidate grid, splits, costs, and source hashes before running any backtest. Amendment after seeing results must be recorded explicitly.
2. **No look-ahead.** Signals at close `t` execute at open `t+1`. Tests must cover this.
3. **Costs are mandatory.** Report gross and net results; include fee and borrow sensitivity.
4. **Multiple testing is mandatory.** Bootstrap p-values plus Bonferroni or an equivalent correction.
5. **Holdout stays untouched.** Never tune on the holdout. State clearly if a family is exploratory.
6. **No secrets, no live orders.** This repo must never contain API keys or order-placement code paths.
7. **Small resources.** Keep raw market data out of git and stream/discard large archives after aggregation.

## Development

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_strategy_lab.py test_live_collector.py
```

Add new families as `run_<family>_research.py` with a matching `verify_<family>.py` where practical. Record results under `results/`.

## Reporting negative results

Negative results are first-class contributions here. Do not lower statistical thresholds to manufacture an edge. Document the protocol, the exact candidate grid, and the rejection criteria.
