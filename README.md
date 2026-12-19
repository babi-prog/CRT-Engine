# CRT Engine

A streaming, memory-bounded backtester and strategy-validation lab for
Candle Range Theory (CRT) models, written in Python.

It streams M1 OHLCV data from Parquet in a single causal pass — no full
dataset in memory, no lookahead — aggregates it into higher timeframes,
simulates trades with realistic friction and execution rules, and then
subjects the result to the tests most backtests skip: matched random-entry
nulls, train/out-of-sample splits, and per-run reproducibility manifests.

> Repository: [github.com/babi-prog/CRT-Engine](https://github.com/babi-prog/CRT-Engine.git)

## The headline result

This engine was built rigorous enough to disprove its own strategy.

Raw V2 three-candle CRT on ~5.8 years of XAUUSD M1 data (2.56M bars):

| Segment | Trades | Net PnL | Net PF | Expectancy |
| --- | ---: | ---: | ---: | ---: |
| Train (70%) | 22 | -$716 | 0.66 | -0.33R |
| Out-of-sample (30%) | 24 | -$888 | 0.62 | -0.37R |

- 20-seed matched random-entry null: **p = 0.5238** — indistinguishable
  from randomized direction on identical triggers.
- Breakeven roundtrip fee: **-0.85 bps**, against a 15 bps viability floor.
- Verdict: **zero standalone alpha.** Friction, not tuning, is the binding
  constraint: breakeven bps ≈ gross expectancy × average stop bps, so
  micro-stop geometries can never clear realistic costs.

A V3 model (HTF bias + liquidity pools + FVG-limit entry) was then
pre-registered and run exactly once — baseline, 60/40 split, and
100-seed matched null, kill criteria fixed before results were seen.
It took **zero trades** in 5.84 years: 8,746 HTF-bias, 845 POE, and
421 range rejections starved the gate conjunction to an empty
intersection. Verdict, sealed with zero gate tuning afterward:
**underpowered / unproven** — no evidence of edge, and no loosening
the gates after the fact to manufacture some.

Four structural hypotheses were then pre-registered and tested the
same way, each judged in net bps against a 15 bps friction floor,
out-of-sample data never opened for any of them:

| Hypothesis | Result |
| --- | --- |
| H0: Asian compression → London expansion | Killed — effect inverted (compression predicts a quiet London, Spearman +0.29); sign not flipped post-hoc |
| H1: London breakout of Asian range + displacement | Killed on Train — gross −2.2 bps at +120m, net −17.2 bps, p = 0.886 |
| H2: Fade ≥35 bps displacement impulses with rejection wick | Killed — gross reversion positive but n = 9 in Train; rarity and friction |
| H4: London direction → NY morning continuation | Killed — r = 0.0196, gross +3.0 bps vs 15 bps friction, n = 281 |

No alpha is claimed anywhere in this repository. What is claimed is
the machinery that produced those verdicts honestly.

## Engineering constraints

- **Streaming only.** Parquet batches via PyArrow; scalar and
  ring-buffer state; `@dataclass(slots=True)` throughout. No `.collect()`
  on large frames.
- **Memory budget:** peak RSS strictly under 120 MB (verified < 95 MB on
  2.56M bars, 8 GB machine).
- **Throughput:** 110k–185k M1 bars/second end to end.
- **Fail loud.** Inapplicable config combinations, unknown symbols, and
  invalid bars raise or are counted — never silently ignored.
- **Net-first metrics.** Headline win rate, profit factor, expectancy and
  R are net of roundtrip friction; gross variants are labelled as such.

## Models

- `v1_mss` — 4H sweep followed by a 5m Market Structure Shift displacement.
- `v2_3candle` — pure three-candle CRT state machine
  (C1 range → C2 sweep/close-inside → C3 entry).
- `v3_htf` — H1 CRT trigger gated by 4H/Daily bias, external liquidity-pool
  sweeps in premium/discount, London/NY killzones, and FVG-limit entry
  with fill-rate accounting.

## Validation machinery

- **Matched ablation:** identical triggers and geometry, randomized
  direction — plus multi-seed null distributions with empirical p-values.
- **Train/OOS splits** by timespan with warmup and entry suppression at
  the boundary.
- **Funnel audit:** stage-by-stage counters (geometry → session → bps
  gates → RR → fills) and a trigger-census script, so sample starvation
  is measured per gate instead of guessed.
- **Execution realism:** gap-through stop fills at bar open, entry-bar
  fill rules per entry mode, instrument contract specs (multiplier, tick,
  lot step) for XAUUSD/NQ/MNQ, DST-aware sessions, invalid/duplicate bar
  accounting, intra-trade MAE/MFE and mark-to-market drawdown.
- **Pre-registered event studies:** hypothesis definitions frozen before
  Train is opened, OOS behind an explicit flag, sign-flip and block-
  bootstrap nulls, independence checked against prior trigger sets
  (Jaccard *and* containment), futility bounds that kill a hypothesis
  on Train so OOS is never burned on a dead idea.
- **Reproducibility:** every run writes a manifest (config hash, git SHA,
  streamed data SHA-256) and never overwrites prior outputs.

## Quick start

```bash
pip install -r requirements.txt

# V3 sealed verdict run (baseline arm; reproduces the zero-trade result)
python backtest.py --data XAUUSD_M1.parquet --symbol XAUUSD \
  --crt-model v3_htf --entry-mode fvg_limit \
  --session-filter london_ny --min-rr 1.5 --max-leverage 10.0

# Trigger census before believing any filter stack
python scripts/funnel_audit.py --data XAUUSD_M1.parquet --symbol XAUUSD

python -m pytest -q
```

Input: M1 Parquet with `timestamp`, `open`, `high`, `low`, `close`
(case-insensitive; `volume` optional). Timestamps may be a Parquet
timestamp type or integer epoch in s/ms/µs/ns, auto-detected.

## Project structure

```
crt-engine/
├── backtest.py            # CLI runner: splits, ablation seeds, manifests
├── core/
│   ├── aggregator.py      # M1 → M5/H1/4H streaming aggregation, DST sessions
│   ├── timeframes.py      # Multi-timeframe scalar state machines
│   ├── bias.py            # HTF bias / premium-discount state
│   ├── liquidity.py       # Liquidity pools and FVG registry
│   ├── instruments.py     # Contract specs, lot flooring, tick quantization
│   ├── engine.py          # v1/v2/v3 models, accounting, funnel counters
│   └── telemetry.py       # Peak-RSS measurement
├── scripts/
│   ├── funnel_audit.py    # H1/4H trigger census grid
│   ├── h0_compression_study.py  # H0 volatility-compression event study
│   └── research/          # H1/H2/H4/H5 pre-registered event studies (Train-gated)
└── tests/                 # 259 tests
```

## What this project demonstrates

- Low-latency streaming systems design under a hard memory budget.
- Statistical validation discipline: pre-registration, matched nulls,
  multiple-testing awareness, out-of-sample verdicts, kill criteria.
- The willingness to publish a negative result with the evidence attached.

## Notes

- Generated reports and raw Parquet data are git-ignored.
- Backtest results are sensitive to data quality and friction assumptions;
  every run's manifest records exactly what produced its numbers.
- This is research software, not financial advice. No live execution is
  performed or recommended on the basis of these results.

## License

No license has been specified for this repository yet.
