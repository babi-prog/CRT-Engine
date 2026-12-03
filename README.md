# CRT Engine

A high-performance, **streaming backtester** for Candle Range Theory (CRT) trading models, written in Python.
It reads M1 OHLCV data directly from Parquet, aggregates it into 5-minute and 4-hour bars in a single
causal pass, and simulates trades with realistic fees, slippage, partial take-profits and a strict
memory budget.

> Repository: [github.com/babi-prog/CRT-Engine](https://github.com/babi-prog/CRT-Engine.git)

---

## Features

- **Streaming architecture** — Parquet batches are consumed with PyArrow; no full dataset is loaded into memory.
- **Causal bar aggregation** — M1 → 5m → 4H, with 4H sessions anchored to New York time.
- **Two strategy models**
  - `v1_mss` — 4H sweep followed by a 5m Market Structure Shift (MSS) displacement.
  - `v2_3candle` — pure three-candle CRT state machine (`C1` range → `C2` sweep/close-inside → `C3` entry).
- **Multiple entry modes** — market, 50% retrace, C3 open, 50% OEZ limit, and lower-timeframe MSS.
- **Risk & execution realism** — configurable R:R filter, ATR/body displacement filter, fees, slippage,
  partial 50% take-profit with breakeven stop, or static TP1/TP2.
- **Session killzones** — all sessions, New York only, or London + New York.
- **Memory telemetry** — live/peak RSS reporting with a strict configurable budget.
- **CSV reporting** — trade-by-trade log plus a one-row performance summary.
- **Test suite** — 39 pytest tests covering aggregation, both models, execution edge cases and the CLI.

---

## Project structure

```
crt-engine/
├── backtest.py            # CLI entry point and Parquet streaming driver
├── core/
│   ├── aggregator.py      # M1 → 5m / 4H streaming aggregation, NY session anchors
│   ├── engine.py          # CRT models, trade lifecycle and performance accounting
│   └── telemetry.py       # Cross-platform RSS / peak-memory helpers
├── tests/
│   ├── test_aggregator.py
│   ├── test_crt.py
│   ├── test_engine_logic.py
│   └── test_v2_crt.py
├── output/                # Generated trades/summary CSVs (git-ignored)
├── requirements.txt
└── pytest.ini
```

---

## Requirements

- Python 3.10+
- Dependencies in [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

`psutil` is optional; when it is unavailable the engine falls back to native OS memory APIs.

---

## Input data

The backtester expects an **M1 Parquet** file with OHLC columns. Column names are matched
case-insensitively:

| Required | Optional |
| --- | --- |
| `timestamp` / `datetime` / `time`, `open`, `high`, `low`, `close` | `volume` |

Timestamps may be a Parquet timestamp type or an integer in seconds, milliseconds,
microseconds or nanoseconds — the correct unit is detected automatically.

Example layout:

```
output/NAS100_M1.parquet
```

---

## Usage

Run a backtest from the repository root:

```bash
python backtest.py --data ./output/NAS100_M1.parquet --symbol NAS100
```

### V1 — MSS model

```bash
python backtest.py \
  --data ./output/NAS100_M1.parquet \
  --symbol NAS100 \
  --crt-model v1_mss \
  --entry-mode retrace_50 \
  --min-rr 3.0 \
  --tp-mode partial_50_be \
  --session-filter ny
```

### V2 — three-candle model

```bash
python backtest.py \
  --data ./output/NAS100_M1.parquet \
  --symbol NAS100 \
  --crt-model v2_3candle \
  --entry-mode wick_oez \
  --min-rr 2.0 \
  --sl-buffer 2.0 \
  --zero-friction
```

### CLI reference

| Option | Default | Description |
| --- | --- | --- |
| `--data` | *(required)* | Path to the M1 Parquet file. |
| `--symbol` | `NAS100` | Symbol label written to the reports. |
| `--batch-size` | `32768` | Rows per Parquet batch. |
| `--fractal-bars` | `3` | Fractal window (`3` or `5`) for the v1 swing tracker. |
| `--min-rr` | `3.0` | Minimum reward-to-risk required to take a trade. |
| `--tp-mode` | `partial_50_be` | `partial_50_be`, `static_tp1` or `static_tp2`. |
| `--min-body-ratio` | `0.55` | Minimum body/range ratio for v1 MSS displacement. |
| `--min-atr-mult` | `1.0` | Minimum displacement size in ATRs for v1 MSS. |
| `--ny-anchor-offset` | `0` | Hour offset applied to the New York 4H anchor. |
| `--session-filter` | `all` | `all`, `ny` (13:30–16:30 UTC) or `london_ny` (07:00–10:00 + 13:30–16:30 UTC). |
| `--crt-model` | `v1_mss` | `v1_mss` or `v2_3candle`. |
| `--entry-mode` | `market` | `market` / `retrace_50` (v1); `c3_open` / `wick_oez` / `ltf_mss` (v2). |
| `--ltf-swing-lookback` | `5` | M1 swing lookback for the `ltf_mss` entry mode. |
| `--sl-buffer` | `0.0` | Extra stop distance beyond the sweep extreme / swing. |
| `--min-c1-range-bps` | `0.0` | Minimum C1 range in basis points (v2). |
| `--htf-trend-filter` | off | Require C2 close to align with the HTF EMA trend (v2). |
| `--htf-ema-period` | `120` | EMA period used by the HTF trend filter (v2). |
| `--risk-usd` | `100.0` | Risk per trade in USD. |
| `--initial-equity` | `10000.0` | Starting account equity. |
| `--fee-bps` | `2.0` | Fee in basis points per side. |
| `--slippage-bps` | `0.5` | Slippage in basis points per side. |
| `--zero-friction` | off | Disable fees and slippage. |
| `--max-rss-mb` | `120.0` | Strict peak-RSS memory budget in MB. |
| `--trades-out` | `./output/crt_trades.csv` | Trade log output path. |
| `--summary-out` | `./output/crt_summary.csv` | Summary output path. |

---

## Strategy overview

### `v1_mss`

1. A 5m candle **sweeps** the previous 4H high or low.
2. A later 5m candle **displaces** through the most recent fractal swing with
   sufficient body ratio and ATR multiple — the Market Structure Shift.
3. Entry is taken at the next 5m open (`market`) or on a 50% retrace of the
   displacement leg (`retrace_50`).
4. Stop sits beyond the sweep extreme; targets are the 4H equilibrium and the
   opposite 4H range boundary.

### `v2_3candle`

1. **C1** defines the reference 4H range.
2. **C2** must sweep exactly one side of C1 and close back *inside* the C1 range.
3. **C3** provides entry:
   - `c3_open` — enter at the first M1 open of C3.
   - `wick_oez` — place a limit at the 50% optimal entry zone of the C2 sweep.
   - `ltf_mss` — wait for a lower-timeframe MSS before entering.
4. Stop sits beyond the C2 sweep extreme (+ optional buffer); targets are the C1
   equilibrium and the opposite C1 boundary.

Both models use a pessimistic intrabar model: if a bar could hit the stop and the
target, the stop is assumed to fill first.

---

## Output

### Trade log (`crt_trades.csv`)

`Trade_ID`, `Symbol`, `Side`, `Entry_TS`, `Exit_TS`, `Entry_Price`, `Exit_Price`,
`SL_Price`, `TP1_Price`, `TP2_Price`, `Planned_RR`, `TP1_Hit`, `Exit_Reason`,
`Gross_PnL`, `Net_PnL`, `R_Multiple`

### Summary (`crt_summary.csv`)

`Symbol`, `Bars_Processed`, `Trades`, `Rejected_RR`, `Rejected_C1_Range`,
`Rejected_HTF_Trend`, `Win_Rate%`, `Gross_PnL`, `Net_PnL`, `Profit_Factor`,
`Expectancy_R`, `Max_DD%`, `Max_Breakeven_Fee_bps`, `Peak_RSS_MB`, `Elapsed_Sec`

---

## Testing

```bash
python -m pytest -q
```

The suite covers bar aggregation and NY anchoring, fractal causality, the full v1
trade lifecycle, R:R rejection, pessimistic SL/TP conflicts, partial/breakeven
exits, v2 C1/C2/C3 validation, OEZ math, LTF MSS entries, config validation and
the CLI wiring.

---

## Notes

- Generated reports and raw Parquet data are git-ignored to keep the repository small.
- `Peak_RSS_MB` is measured from the operating system, not Python's allocator.
- Backtest results are sensitive to data quality, spread assumptions and the
  chosen session filter. Review configs before drawing conclusions.

## License

No license has been specified for this repository yet. Add one before distributing
or reusing the code.
