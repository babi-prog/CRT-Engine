from __future__ import annotations
import argparse
import csv
import dataclasses
import datetime
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Generator, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.aggregator import Bar, StreamingBarAggregator
from core.engine import CRTConfig, ClosedTradeRecord, create_crt_engine
from core.telemetry import enforce_rss_budget, get_current_rss_mb, get_peak_rss_mb


def stream_m1_parquet(
    path: str, batch_size: int = 32768
) -> Generator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None]:
    pf = pq.ParquetFile(path)
    names_lower = {name.lower(): name for name in pf.schema.names}

    ts_name = None
    for cand in ("timestamp", "datetime", "time"):
        if cand in names_lower:
            ts_name = names_lower[cand]
            break
    if ts_name is None:
        raise ValueError(f"No timestamp column found in {path}")

    open_name = names_lower.get("open")
    high_name = names_lower.get("high")
    low_name = names_lower.get("low")
    close_name = names_lower.get("close")
    vol_name = names_lower.get("volume")

    if not all([open_name, high_name, low_name, close_name]):
        raise ValueError("Missing required OHLC columns")

    cols = [ts_name, open_name, high_name, low_name, close_name]
    if vol_name:
        cols.append(vol_name)

    batch_idx = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        batch_idx += 1
        ts_col = batch.column(ts_name)

        if pa.types.is_timestamp(ts_col.type):
            unit = ts_col.type.unit
            ts_raw = ts_col.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if unit == "ns":
                ts_sec = ts_raw // 1_000_000_000
            elif unit == "us":
                ts_sec = ts_raw // 1_000_000
            elif unit == "ms":
                ts_sec = ts_raw // 1_000
            else:
                ts_sec = ts_raw
        elif pa.types.is_integer(ts_col.type) or pa.types.is_floating(ts_col.type):
            ts_raw = ts_col.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            if len(ts_raw) > 0 and ts_raw[0] > 1e16:
                ts_sec = ts_raw // 1_000_000_000
            elif len(ts_raw) > 0 and ts_raw[0] > 1e13:
                ts_sec = ts_raw // 1_000_000
            elif len(ts_raw) > 0 and ts_raw[0] > 1e11:
                ts_sec = ts_raw // 1_000
            else:
                ts_sec = ts_raw
        else:
            ts_sec = ts_col.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

        o = np.ascontiguousarray(batch.column(open_name).to_numpy(zero_copy_only=False), dtype=np.float64)
        h = np.ascontiguousarray(batch.column(high_name).to_numpy(zero_copy_only=False), dtype=np.float64)
        l = np.ascontiguousarray(batch.column(low_name).to_numpy(zero_copy_only=False), dtype=np.float64)
        c = np.ascontiguousarray(batch.column(close_name).to_numpy(zero_copy_only=False), dtype=np.float64)
        if vol_name:
            v = np.ascontiguousarray(batch.column(vol_name).to_numpy(zero_copy_only=False), dtype=np.float64)
        else:
            v = np.zeros(len(o), dtype=np.float64)

        del batch
        if batch_idx % 10 == 0:
            pa.default_memory_pool().release_unused()
            gc.collect()

        yield ts_sec, o, h, l, c, v


# ---------------------------------------------------------------------------
# Batch D: run manifests, non-overwriting outputs, split + null statistics
# ---------------------------------------------------------------------------

_SUMMARY_COLUMNS = [
    "Segment", "Symbol", "Contract_Multiplier", "Tick_Size", "Lot_Step",
    "Min_Qty", "Bars_Processed", "Trades", "EOF_Closed_Trades",
    "Rejected_RR", "Rejected_C1_Range", "Rejected_HTF_Trend",
    "Rejected_SL_Bounds", "Rejected_Min_SL_Bps", "Rejected_Min_TP_Bps",
    "Clamped_Max_Leverage", "Rejected_Min_Qty", "Invalid_Bars_Skipped",
    "Duplicate_Or_Out_Of_Order_Skipped", "Win_Rate%", "Gross_Win_Rate%",
    "Gross_PnL", "Net_PnL", "Profit_Factor", "Gross_Profit_Factor",
    "Expectancy_R", "Gross_Expectancy_R", "Max_DD%", "Worst_MAE_R",
    "Max_Breakeven_Fee_Per_Side_bps", "Max_Breakeven_Roundtrip_bps",
    "Peak_RSS_MB", "Elapsed_Sec",
    # Funnel audit stage counters (spec section 10.1)
    "Funnel_4H_Closes", "Funnel_Pairs_Evaluated",
    "Funnel_Sweep_Geometry_Pass", "Funnel_C1_Range_Pass", "Funnel_HTF_Pass",
    "Funnel_Session_Pass", "Funnel_SL_Bounds_Pass", "Funnel_BPS_Gates_Pass",
    "Funnel_RR_Pass", "Funnel_Entries_Opened", "Funnel_Limit_Pended",
    "Funnel_Limit_Filled", "Funnel_Limit_Cancelled", "Funnel_MSS_Armed",
    "Funnel_MSS_Confirmed",
    # V3 gate rejection counters (0 for V1/V2 runs)
    "Rejected_V3_Session", "Rejected_V3_Bias", "Rejected_V3_HTF_Range",
    "Rejected_V3_POE", "Rejected_V3_Displacement", "Rejected_V3_No_FVG",
    "Rejected_V3_Friction_Floors", "Rejected_V3_SL_Too_Wide",
]

_V3_COLUMNS = [c for c in _SUMMARY_COLUMNS if c.startswith("Rejected_V3_")]
_FUNNEL_COLUMNS = [c for c in _SUMMARY_COLUMNS if c.startswith("Funnel_")]

_NULL_METRICS = ("Trades", "Net_PnL", "Expectancy_R", "Win_Rate%", "Profit_Factor", "Max_DD%")


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _config_hash(config_dict: dict) -> str:
    return hashlib.sha256(_canonical_json(config_dict).encode("utf-8")).hexdigest()


def _json_safe(obj):
    """Recursively replace non-finite floats so manifests are strict JSON."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _data_fingerprint(path: str) -> dict:
    """Streamed SHA-256 fingerprint; scalar memory regardless of file size.

    A missing/unreadable file records nulls plus the error instead of
    raising here: the streaming pass remains the authority that fails
    the run, and the manifest still documents what was attempted.
    """
    fp: dict = {"path": path, "size_bytes": None, "mtime_utc": None, "sha256": None}
    try:
        st = os.stat(path)
        fp["size_bytes"] = st.st_size
        fp["mtime_utc"] = datetime.datetime.fromtimestamp(
            st.st_mtime, tz=datetime.timezone.utc
        ).isoformat()
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        fp["sha256"] = digest.hexdigest()
    except OSError as exc:
        fp["error"] = f"{type(exc).__name__}: {exc}"
    return fp


def _git_sha() -> str:
    """Best-effort HEAD SHA of the repo containing this file; never raises."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    return "unknown"


def _suffixed_path(path: str, suffix: str) -> str:
    p = Path(path)
    return str(p.with_name(f"{p.stem}{suffix}{p.suffix}"))


def _resolve_output_path(path: str, run_id: str) -> str:
    """Non-overwriting output resolution.

    Returns ``path`` if free; otherwise inserts ``_<run_id>`` before the
    extension, then a counter if that is also taken. Existing files are
    never truncated or replaced.
    """
    if not os.path.exists(path):
        return path
    candidate = _suffixed_path(path, f"_{run_id}")
    if not os.path.exists(candidate):
        return candidate
    counter = 2
    while True:
        candidate = _suffixed_path(path, f"_{run_id}_{counter}")
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def _percentile(sorted_values: list, q: float) -> float:
    """Linear-interpolation percentile of pre-sorted values, q in [0, 1]."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def _null_aggregate(seed_rows: list, baseline: dict) -> dict:
    """Aggregate matched-null seed rows and empirical p-values vs baseline.

    std is the population standard deviation across seeds. Empirical
    p-value p = (1 + #{null >= baseline}) / (1 + N), so p is in (0, 1]
    and small p means the baseline beat (almost) every null seed.
    """
    aggregate: dict = {}
    for metric in _NULL_METRICS:
        values = sorted(float(r[metric]) for r in seed_rows)
        n = len(values)
        mean = sum(values) / n if n else 0.0
        var = sum((v - mean) ** 2 for v in values) / n if n else 0.0
        aggregate[metric] = {
            "mean": mean,
            "std": math.sqrt(var),
            "min": values[0] if values else 0.0,
            "p5": _percentile(values, 0.05),
            "p50": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
            "max": values[-1] if values else 0.0,
        }
    p_values: dict = {}
    for metric in ("Net_PnL", "Expectancy_R"):
        base_val = float(baseline[metric])
        ge = sum(1 for r in seed_rows if float(r[metric]) >= base_val)
        p_values[metric] = (1 + ge) / (1 + len(seed_rows))
    return {"seeds": seed_rows, "aggregate": aggregate, "p_values": p_values,
            "baseline": {m: baseline[m] for m in _NULL_METRICS}}


def _summary_row(segment: str, symbol: str, run: dict) -> list:
    s = run["summary"]
    return [
        segment,
        symbol,
        s.get("Contract_Multiplier", 1.0),
        s.get("Tick_Size", 0.0),
        s.get("Lot_Step", 0.0),
        s.get("Min_Qty", 0.0),
        run["bars_processed"],
        s["Trades"],
        s.get("EOF_Closed_Trades", 0),
        s["Rejected_RR"],
        s.get("Rejected_C1_Range", 0),
        s.get("Rejected_HTF_Trend", 0),
        s.get("Rejected_SL_Bounds", 0),
        s.get("Rejected_Min_SL_Bps", 0),
        s.get("Rejected_Min_TP_Bps", 0),
        s.get("Clamped_Max_Leverage", 0),
        s.get("Rejected_Min_Qty", 0),
        run["invalid_bars_skipped"],
        run["duplicate_or_out_of_order_skipped"],
        f"{s['Win_Rate%']:.2f}",
        f"{s.get('Gross_Win_Rate%', 0.0):.2f}",
        f"{s['Gross_PnL']:.2f}",
        f"{s['Net_PnL']:.2f}",
        f"{s['Profit_Factor']:.2f}",
        f"{s.get('Gross_Profit_Factor', 0.0):.2f}",
        f"{s['Expectancy_R']:.2f}",
        f"{s.get('Gross_Expectancy_R', 0.0):.2f}",
        f"{s['Max_DD%']:.2f}",
        f"{s.get('Worst_MAE_R', 0.0):.2f}",
        f"{s['Max_Breakeven_Fee_Per_Side_bps']:.2f}",
        f"{s.get('Max_Breakeven_Roundtrip_bps', 0.0):.2f}",
        f"{run['peak_rss_mb']:.2f}",
        f"{run['elapsed_sec']:.2f}",
    ] + [s.get(c, 0) for c in _FUNNEL_COLUMNS] + [s.get(c, 0) for c in _V3_COLUMNS]


def _print_summary_table(segment: str, symbol: str, run: dict, max_rss_mb: float) -> None:
    s = run["summary"]
    console = Console()
    rss_style = "green" if run["peak_rss_mb"] < max_rss_mb else "red"
    table = Table(title=f"CRT Engine Backtest Summary - {symbol} [{segment}]")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Contract Multiplier", f"{s.get('Contract_Multiplier', 1.0):g}")
    table.add_row("Tick Size", f"{s.get('Tick_Size', 0.0):g}")
    table.add_row("Lot Step", f"{s.get('Lot_Step', 0.0):g}")
    table.add_row("Min Qty", f"{s.get('Min_Qty', 0.0):g}")
    table.add_row("Bars Processed", f"{run['bars_processed']:,}")
    table.add_row("Trades", str(s["Trades"]))
    table.add_row("EOF Closed Trades", str(s.get("EOF_Closed_Trades", 0)))
    table.add_row("Rejected R:R", str(s["Rejected_RR"]))
    table.add_row("Rejected C1 Range", str(s.get("Rejected_C1_Range", 0)))
    table.add_row("Rejected HTF Trend", str(s.get("Rejected_HTF_Trend", 0)))
    table.add_row("Rejected SL Bounds", str(s.get("Rejected_SL_Bounds", 0)))
    table.add_row("Rejected Min SL Bps", str(s.get("Rejected_Min_SL_Bps", 0)))
    table.add_row("Rejected Min TP Bps", str(s.get("Rejected_Min_TP_Bps", 0)))
    table.add_row("Clamped Max Leverage", str(s.get("Clamped_Max_Leverage", 0)))
    table.add_row("Rejected Min Qty", str(s.get("Rejected_Min_Qty", 0)))
    table.add_row("Invalid Bars Skipped", str(run["invalid_bars_skipped"]))
    table.add_row("Duplicate/Out-of-Order Skipped", str(run["duplicate_or_out_of_order_skipped"]))
    table.add_row("Win Rate (net)", f"{s['Win_Rate%']:.2f}%")
    table.add_row("Win Rate (gross)", f"{s.get('Gross_Win_Rate%', 0.0):.2f}%")
    table.add_row("Gross PnL", f"${s['Gross_PnL']:,.2f}")
    table.add_row("Net PnL", f"${s['Net_PnL']:,.2f}")
    table.add_row("Profit Factor (net)", f"{s['Profit_Factor']:.2f}")
    table.add_row("Profit Factor (gross)", f"{s.get('Gross_Profit_Factor', 0.0):.2f}")
    table.add_row("Expectancy R (net)", f"{s['Expectancy_R']:.2f}R")
    table.add_row("Expectancy R (gross)", f"{s.get('Gross_Expectancy_R', 0.0):.2f}R")
    table.add_row("Max Drawdown", f"{s['Max_DD%']:.2f}%")
    table.add_row("Worst MAE", f"{s.get('Worst_MAE_R', 0.0):.2f}R")
    table.add_row("Max Breakeven Fee (per side)", f"{s['Max_Breakeven_Fee_Per_Side_bps']:.2f} bps")
    table.add_row("Max Breakeven Fee (roundtrip)", f"{s.get('Max_Breakeven_Roundtrip_bps', 0.0):.2f} bps")
    # Compact funnel section: stage counts in entry-path order.
    table.add_row("Funnel 4H Closes / Pairs", f"{s.get('Funnel_4H_Closes', 0)} / {s.get('Funnel_Pairs_Evaluated', 0)}")
    table.add_row("Funnel Geometry/C1/HTF", f"{s.get('Funnel_Sweep_Geometry_Pass', 0)} / {s.get('Funnel_C1_Range_Pass', 0)} / {s.get('Funnel_HTF_Pass', 0)}")
    table.add_row("Funnel Session/SL/BPS/RR", f"{s.get('Funnel_Session_Pass', 0)} / {s.get('Funnel_SL_Bounds_Pass', 0)} / {s.get('Funnel_BPS_Gates_Pass', 0)} / {s.get('Funnel_RR_Pass', 0)}")
    table.add_row("Funnel Entries Opened", str(s.get("Funnel_Entries_Opened", 0)))
    table.add_row("Funnel Limit Pend/Fill/Cancel", f"{s.get('Funnel_Limit_Pended', 0)} / {s.get('Funnel_Limit_Filled', 0)} / {s.get('Funnel_Limit_Cancelled', 0)}")
    table.add_row("Funnel MSS Armed/Confirmed", f"{s.get('Funnel_MSS_Armed', 0)} / {s.get('Funnel_MSS_Confirmed', 0)}")
    if any(s.get(c, 0) for c in _V3_COLUMNS):
        table.add_row("V3 Rejected Sess/Bias/Range", f"{s.get('Rejected_V3_Session', 0)} / {s.get('Rejected_V3_Bias', 0)} / {s.get('Rejected_V3_HTF_Range', 0)}")
        table.add_row("V3 Rejected POE/Disp/FVG", f"{s.get('Rejected_V3_POE', 0)} / {s.get('Rejected_V3_Displacement', 0)} / {s.get('Rejected_V3_No_FVG', 0)}")
        table.add_row("V3 Rejected Friction/SLWide", f"{s.get('Rejected_V3_Friction_Floors', 0)} / {s.get('Rejected_V3_SL_Too_Wide', 0)}")
    table.add_row("Peak RSS", f"[{rss_style}]{run['peak_rss_mb']:.2f} MB[/{rss_style}]")
    elapsed = run["elapsed_sec"]
    table.add_row("Elapsed Time", f"{elapsed:.2f}s ({run['bars_processed'] / elapsed:.0f} bars/s)" if elapsed > 0 else "0.00s")
    console.print(Panel(table, title="[bold green]Backtest Completed[/bold green]"))


def _run_single(
    *,
    data: str,
    cfg: CRTConfig,
    batch_size: int,
    ny_anchor_offset: int,
    max_rss_mb: float,
    symbol: str,
    trades_path: Optional[str],
    ts_start: Optional[int] = None,
    ts_end: Optional[int] = None,
    entries_from_ts: Optional[int] = None,
    show_ui: bool = True,
    label: str = "Full",
) -> dict:
    """Stream the data once through a fresh aggregator+engine.

    Optional [ts_start, ts_end) window filters bars before aggregation.
    ``entries_from_ts`` suppresses entries until that timestamp (warmup:
    aggregator/EMA/fractals/ATR warm, pending cleared at the boundary so
    warmup setups cannot leak into the live segment). Trades are written
    only when ``trades_path`` is given (null-seed runs skip trade files).
    """
    trades_file = None
    trades_writer = None
    if trades_path is not None:
        trades_file = open(trades_path, "w", newline="", encoding="utf-8")
        trades_writer = csv.writer(trades_file)
        trades_writer.writerow([
            "Trade_ID", "Symbol", "Side", "Entry_TS", "Exit_TS",
            "Entry_Price", "Exit_Price", "SL_Price", "TP1_Price", "TP2_Price", "Qty",
            "Planned_RR", "TP1_Hit", "Exit_Reason", "Gross_PnL", "Net_PnL", "R_Multiple",
            "Gross_R_Multiple", "MAE_R", "MFE_R",
            "HTF_Depth", "Bias_Score", "Pool_Kind", "Sweep_Depth_Bps", "FVG_TF",
        ])

    def on_trade_close(rec: ClosedTradeRecord) -> None:
        if trades_writer is None:
            return
        trades_writer.writerow([
            rec.trade_id, symbol, rec.side, rec.entry_ts, rec.exit_ts,
            f"{rec.entry_price:.5f}", f"{rec.exit_price:.5f}",
            f"{rec.sl:.5f}", f"{rec.tp1:.5f}", f"{rec.tp2:.5f}",
            f"{rec.qty:.10g}", f"{rec.planned_rr:.2f}", rec.tp1_hit,
            rec.exit_reason, f"{rec.gross_pnl:.2f}", f"{rec.net_pnl:.2f}",
            f"{rec.r_multiple:.2f}", f"{rec.gross_r_multiple:.2f}",
            f"{rec.mae_r:.2f}", f"{rec.mfe_r:.2f}",
            f"{rec.htf_depth:.3f}", f"{rec.bias_score:.2f}", rec.pool_kind,
            f"{rec.sweep_depth_bps:.2f}", rec.fvg_tf,
        ])
        trades_file.flush()

    agg = StreamingBarAggregator(ny_anchor_hour_offset=ny_anchor_offset)
    engine = create_crt_engine(cfg, on_trade_close=on_trade_close)
    if entries_from_ts is not None:
        engine.entries_enabled = False

    t_start = time.time()
    bars_processed = 0
    accepted = 0
    last_close = 0.0
    last_ts = 0

    progress = None
    task_id = None
    if show_ui:
        console = Console()
        progress = Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TimeElapsedColumn(), console=console,
        )
        progress.start()
        task_id = progress.add_task(f"Processing {symbol} [{label}]...", total=None)

    try:
        for ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr in stream_m1_parquet(data, batch_size=batch_size):
            n = len(ts_arr)
            for i in range(n):
                ts = int(ts_arr[i])
                if ts_start is not None and ts < ts_start:
                    continue
                if ts_end is not None and ts >= ts_end:
                    continue
                bars_processed += 1
                if (
                    entries_from_ts is not None
                    and not engine.entries_enabled
                    and ts >= entries_from_ts
                ):
                    engine.entries_enabled = True
                    engine.clear_pending()
                bar = Bar(ts, float(o_arr[i]), float(h_arr[i]), float(l_arr[i]),
                          float(c_arr[i]), float(v_arr[i]))
                step_res = agg.step(bar)
                if not step_res.bar_skipped:
                    engine.step(bar, step_res)
                    accepted += 1
                    last_close = bar.close
                    last_ts = bar.ts_open

            del ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr
            gc.collect()
            enforce_rss_budget(max_rss_mb, strict=True)

            if show_ui and progress and task_id is not None:
                elapsed = time.time() - t_start
                bps = bars_processed / elapsed if elapsed > 0 else 0
                progress.update(
                    task_id,
                    description=(
                        f"[cyan]{symbol}[/] [{label}] | Bars: {bars_processed:,} | "
                        f"{bps:.0f} bars/s | RSS: {get_current_rss_mb():.1f}MB "
                        f"(Peak: {get_peak_rss_mb():.1f}MB)"
                    ),
                )

        # End-of-data: flush incomplete aggregates without trading on
        # them, force-close any open trade at the last accepted M1 close.
        agg.flush()
        if accepted > 0:
            engine.finalize_eof(last_close, last_ts)
    finally:
        if trades_file is not None:
            trades_file.close()
        if show_ui and progress:
            progress.stop()

    return {
        "summary": engine.summary(),
        "bars_processed": bars_processed,
        "invalid_bars_skipped": agg.invalid_bars_skipped,
        "duplicate_or_out_of_order_skipped": agg.duplicate_or_out_of_order_skipped,
        "peak_rss_mb": get_peak_rss_mb(),
        "elapsed_sec": time.time() - t_start,
    }


def _data_timespan(data: str, batch_size: int) -> tuple[int, int]:
    """Scalar min/max timestamp pass (streamed batches, no collect)."""
    start: Optional[int] = None
    end: Optional[int] = None
    for ts_arr, *_rest in stream_m1_parquet(data, batch_size=batch_size):
        if len(ts_arr) == 0:
            continue
        lo = int(np.min(ts_arr))
        hi = int(np.max(ts_arr))
        start = lo if start is None or lo < start else start
        end = hi if end is None or hi > end else end
        del ts_arr, _rest
    if start is None or end is None or end <= start:
        raise ValueError("Cannot split: data has no usable timestamp span")
    return start, end


def run_backtest(
    data: str,
    symbol: str = "GENERIC",
    batch_size: int = 32768,
    fractal_bars: int = 3,
    min_rr: float = 3.0,
    tp_mode: str = "partial_50_be",
    min_body_ratio: float = 0.55,
    min_atr_mult: float = 1.0,
    ny_anchor_offset: int = 0,
    risk_usd: float = 100.0,
    initial_equity: float = 10000.0,
    fee_bps: float = 2.0,
    slippage_bps: float = 0.5,
    zero_friction: bool = False,
    max_rss_mb: float = 120.0,
    trades_out: str = "./output/crt_trades.csv",
    summary_out: str = "./output/crt_summary.csv",
    show_ui: bool = True,
    session_filter: str = "all",
    crt_model: str = "v1_mss",
    entry_mode: str = "market",
    sl_buffer: float = 0.0,
    min_c1_range_bps: float = 0.0,
    htf_trend_filter: bool = False,
    htf_ema_period: int = 120,
    ltf_swing_lookback: int = 5,
    min_sl_points: float = 0.0,
    max_sl_points: float = 0.0,
    max_leverage: float = 0.0,
    min_sl_bps: float = 0.0,
    min_tp_bps: float = 0.0,
    ablation_random_entry: bool = False,
    ablation_seed: int = 42,
    ablation_prob: float = 0.05,
    ablation_matched_entry: bool = False,
    ablation_seeds: Optional[list] = None,
    split_ratio: float = 0.0,
    split_warmup_days: float = 0.0,
    v3_no_killzone: bool = False,
    v3_no_bias: bool = False,
    v3_no_poe: bool = False,
    v3_no_fvg: bool = False,
    v3_no_friction_floors: bool = False,
    v3_raw_stop: bool = False,
    v3_fvg_entry: str = "edge",
    v3_sl_floor_bps: float = 15.0,
    v3_tp1_floor_bps: float = 20.0,
    v3_sweep_min_bps: float = 2.0,
    v3_time_stop_hours: float = 8.0,
) -> dict:
    """Run a backtest (plain, train/OOS split, or matched-null multi-seed).

    Outputs never overwrite: existing trades/summary/manifest/null paths
    get a ``_<run_id>`` suffix. Every invocation writes a manifest JSON
    next to the summary with config hash, git SHA, and a streamed
    SHA-256 data fingerprint (hashing a multi-GB parquet adds IO time;
    that is the intended fingerprinting cost).

    ``ablation_seeds`` implies matched random-entry ablation: baseline
    runs once, then one matched-null run per seed (null trades are not
    written; per-seed metrics land in the ablation-null CSV).
    ``split_ratio`` in (0, 1) splits by timespan into Train/OOS with
    optional OOS warmup days (entries suppressed until the boundary;
    warmup=0 means the OOS engine cold-starts at the boundary).
    Split and ablation_seeds cannot be combined yet.
    """
    # ---- Validate runner-level options before any output is created ----
    if ablation_seeds is not None:
        if split_ratio:
            raise ValueError(
                "split_ratio and ablation_seeds cannot be combined yet; "
                "run the split and the matched null separately."
            )
        if not ablation_seeds:
            raise ValueError("ablation_seeds must be a non-empty list of ints")
        for seed in ablation_seeds:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"ablation_seeds entries must be ints, got {seed!r}")
        if len(set(ablation_seeds)) != len(ablation_seeds):
            raise ValueError(f"ablation_seeds contains duplicates: {ablation_seeds!r}")
        ablation_random_entry = True
        ablation_matched_entry = True
        ablation_seed = ablation_seeds[0]
    if split_ratio:
        if not (0.0 < split_ratio < 1.0):
            raise ValueError(f"split_ratio must be in (0, 1) exclusive, got {split_ratio!r}")
    if split_warmup_days < 0.0:
        raise ValueError(f"split_warmup_days must be >= 0, got {split_warmup_days!r}")
    if split_warmup_days and not split_ratio:
        raise ValueError("split_warmup_days requires split_ratio > 0")

    # Config construction validates everything (symbol, applicability
    # guards) before any output file is opened or fingerprinted.
    cfg = CRTConfig(
        symbol=symbol,
        fractal_bars=fractal_bars,
        min_body_ratio=min_body_ratio,
        min_atr_mult=min_atr_mult,
        min_rr=min_rr,
        tp_mode=tp_mode,
        sl_buffer_pts=sl_buffer,
        risk_per_trade_usd=risk_usd,
        initial_equity=initial_equity,
        fee_bps_per_side=fee_bps,
        slippage_bps_per_side=slippage_bps,
        zero_friction=zero_friction,
        session_filter=session_filter,
        crt_model=crt_model,
        entry_mode=entry_mode,
        min_c1_range_bps=min_c1_range_bps,
        htf_trend_filter=htf_trend_filter,
        htf_ema_period=htf_ema_period,
        ltf_swing_lookback=ltf_swing_lookback,
        min_sl_points=min_sl_points,
        max_sl_points=max_sl_points,
        max_leverage=max_leverage,
        min_sl_bps=min_sl_bps,
        min_tp_bps=min_tp_bps,
        ablation_random_entry=ablation_random_entry,
        ablation_seed=ablation_seed,
        ablation_prob=ablation_prob,
        ablation_matched_entry=ablation_matched_entry,
        v3_no_killzone=v3_no_killzone,
        v3_no_bias=v3_no_bias,
        v3_no_poe=v3_no_poe,
        v3_no_fvg=v3_no_fvg,
        v3_no_friction_floors=v3_no_friction_floors,
        v3_raw_stop=v3_raw_stop,
        v3_fvg_entry=v3_fvg_entry,
        v3_sl_floor_bps=v3_sl_floor_bps,
        v3_tp1_floor_bps=v3_tp1_floor_bps,
        v3_sweep_min_bps=v3_sweep_min_bps,
        v3_time_stop_hours=v3_time_stop_hours,
    )
    symbol = cfg.symbol

    config_dict = {
        "crt_config": dataclasses.asdict(cfg),
        "runner": {
            "data": data,
            "symbol": symbol,
            "batch_size": batch_size,
            "ny_anchor_offset": ny_anchor_offset,
            "max_rss_mb": max_rss_mb,
            "trades_out": trades_out,
            "summary_out": summary_out,
            "ablation_seeds": list(ablation_seeds) if ablation_seeds else None,
            "split_ratio": split_ratio,
            "split_warmup_days": split_warmup_days,
        },
    }
    config_hash = _config_hash(config_dict)
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    run_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}-{config_hash[:8]}"
    fingerprint = _data_fingerprint(data)

    for out_path in (trades_out, summary_out):
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    summary_path = _resolve_output_path(summary_out, run_id)
    manifest_path = _resolve_output_path(
        str(Path(summary_path).with_name(f"{Path(summary_path).stem}.manifest.json")),
        run_id,
    )

    common = dict(
        data=data, batch_size=batch_size, ny_anchor_offset=ny_anchor_offset,
        max_rss_mb=max_rss_mb, symbol=symbol, show_ui=show_ui,
    )

    segments: dict = {}
    summary_rows: list = []
    outputs: dict = {"summary": summary_path, "manifest": manifest_path}
    split_info = None
    null_info = None
    result: dict = {}

    if split_ratio:
        data_start, data_end = _data_timespan(data, batch_size)
        boundary_ts = int(data_start + split_ratio * (data_end - data_start))
        warmup_start = boundary_ts - int(split_warmup_days * 86400)
        split_info = {
            "ratio": split_ratio,
            "warmup_days": split_warmup_days,
            "data_start_ts": data_start,
            "data_end_ts": data_end,
            "boundary_ts": boundary_ts,
            "boundary_iso_utc": datetime.datetime.fromtimestamp(
                boundary_ts, tz=datetime.timezone.utc
            ).isoformat(),
            "warmup_start_ts": warmup_start if split_warmup_days else None,
        }
        trades_paths = {}
        for segment, kwargs in (
            ("Train", dict(ts_end=boundary_ts)),
            ("OOS", dict(
                ts_start=warmup_start if split_warmup_days else boundary_ts,
                entries_from_ts=boundary_ts if split_warmup_days else None,
            )),
        ):
            trades_path = _resolve_output_path(
                _suffixed_path(trades_out, f"_{segment.lower()}"), run_id
            )
            trades_paths[segment] = trades_path
            run = _run_single(
                cfg=cfg, trades_path=trades_path, label=segment, **kwargs, **common
            )
            segments[segment] = run
            summary_rows.append(_summary_row(segment, symbol, run))
            if show_ui:
                _print_summary_table(segment, symbol, run, max_rss_mb)
        outputs["trades"] = trades_paths
        result = {
            "Segments": {
                seg: {
                    **dict(run["summary"]),
                    "Symbol": symbol,
                    "Bars_Processed": run["bars_processed"],
                    "Invalid_Bars_Skipped": run["invalid_bars_skipped"],
                    "Duplicate_Or_Out_Of_Order_Skipped": run["duplicate_or_out_of_order_skipped"],
                    "Peak_RSS_MB": run["peak_rss_mb"],
                    "Elapsed_Sec": run["elapsed_sec"],
                    "Trades_Path": trades_paths[seg],
                }
                for seg, run in segments.items()
            },
            "Split_Boundary_TS": boundary_ts,
            "Split_Boundary_ISO": split_info["boundary_iso_utc"],
            "Trades_Paths": trades_paths,
        }
        result["Train"] = result["Segments"]["Train"]
        result["OOS"] = result["Segments"]["OOS"]
    elif ablation_seeds:
        baseline_cfg = dataclasses.replace(
            cfg,
            ablation_random_entry=False,
            ablation_matched_entry=False,
            ablation_seed=42,
            ablation_prob=0.05,
            ltf_swing_lookback=5,
        )
        trades_path = _resolve_output_path(trades_out, run_id)
        baseline_run = _run_single(
            cfg=baseline_cfg, trades_path=trades_path, label="Baseline", **common
        )
        segments["Full"] = baseline_run
        summary_rows.append(_summary_row("Full", symbol, baseline_run))
        if show_ui:
            _print_summary_table("Baseline", symbol, baseline_run, max_rss_mb)

        seed_rows = []
        for seed in ablation_seeds:
            null_cfg = dataclasses.replace(cfg, ablation_seed=seed)
            null_run = _run_single(
                cfg=null_cfg, trades_path=None, label=f"Null seed {seed}", **common
            )
            s = null_run["summary"]
            seed_rows.append({
                "Seed": seed,
                "Trades": s["Trades"],
                "Net_PnL": s["Net_PnL"],
                "Expectancy_R": s["Expectancy_R"],
                "Win_Rate%": s["Win_Rate%"],
                "Profit_Factor": s["Profit_Factor"],
                "Max_DD%": s["Max_DD%"],
            })

        null_info = _null_aggregate(seed_rows, baseline_run["summary"])
        null_path = _resolve_output_path(
            _suffixed_path(summary_path, "_ablation_null"), run_id
        )
        with open(null_path, "w", newline="", encoding="utf-8") as nf:
            nw = csv.writer(nf)
            nw.writerow(["Seed", "Trades", "Net_PnL", "Expectancy_R",
                         "Win_Rate%", "Profit_Factor", "Max_DD%"])
            for row in seed_rows:
                nw.writerow([
                    row["Seed"], row["Trades"], f"{row['Net_PnL']:.2f}",
                    f"{row['Expectancy_R']:.4f}", f"{row['Win_Rate%']:.2f}",
                    f"{row['Profit_Factor']:.4f}", f"{row['Max_DD%']:.2f}",
                ])
            for stat in ("mean", "std", "min", "p5", "p50", "p95", "max"):
                agg = null_info["aggregate"]
                nw.writerow([
                    stat, f"{agg['Trades'][stat]:.2f}", f"{agg['Net_PnL'][stat]:.2f}",
                    f"{agg['Expectancy_R'][stat]:.4f}", f"{agg['Win_Rate%'][stat]:.2f}",
                    f"{agg['Profit_Factor'][stat]:.4f}", f"{agg['Max_DD%'][stat]:.2f}",
                ])
            nw.writerow(["baseline", baseline_run["summary"]["Trades"],
                         f"{baseline_run['summary']['Net_PnL']:.2f}",
                         f"{baseline_run['summary']['Expectancy_R']:.4f}",
                         f"{baseline_run['summary']['Win_Rate%']:.2f}",
                         f"{baseline_run['summary']['Profit_Factor']:.4f}",
                         f"{baseline_run['summary']['Max_DD%']:.2f}"])
            nw.writerow(["p_value_net_pnl", f"{null_info['p_values']['Net_PnL']:.4f}"])
            nw.writerow(["p_value_expectancy_r", f"{null_info['p_values']['Expectancy_R']:.4f}"])
        outputs["trades"] = trades_path
        outputs["ablation_null"] = null_path

        if show_ui:
            console = Console()
            agg = null_info["aggregate"]
            console.print(
                f"[bold]Matched null[/bold] ({len(seed_rows)} seeds): "
                f"Net_PnL mean ${agg['Net_PnL']['mean']:,.2f} "
                f"std ${agg['Net_PnL']['std']:,.2f} "
                f"p95 ${agg['Net_PnL']['p95']:,.2f} | "
                f"baseline ${baseline_run['summary']['Net_PnL']:,.2f} | "
                f"p(Net_PnL)={null_info['p_values']['Net_PnL']:.4f} "
                f"p(Expectancy_R)={null_info['p_values']['Expectancy_R']:.4f}"
            )

        result = dict(baseline_run["summary"])
        result.update({
            "Symbol": symbol,
            "Bars_Processed": baseline_run["bars_processed"],
            "Invalid_Bars_Skipped": baseline_run["invalid_bars_skipped"],
            "Duplicate_Or_Out_Of_Order_Skipped": baseline_run["duplicate_or_out_of_order_skipped"],
            "Peak_RSS_MB": baseline_run["peak_rss_mb"],
            "Elapsed_Sec": baseline_run["elapsed_sec"],
            "Trades_Path": trades_path,
            "Ablation_Null": null_info,
            "Ablation_Null_Path": null_path,
        })
    else:
        trades_path = _resolve_output_path(trades_out, run_id)
        run = _run_single(cfg=cfg, trades_path=trades_path, label="Full", **common)
        segments["Full"] = run
        summary_rows.append(_summary_row("Full", symbol, run))
        outputs["trades"] = trades_path
        if show_ui:
            _print_summary_table("Full", symbol, run, max_rss_mb)
        result = dict(run["summary"])
        result.update({
            "Symbol": symbol,
            "Bars_Processed": run["bars_processed"],
            "Invalid_Bars_Skipped": run["invalid_bars_skipped"],
            "Duplicate_Or_Out_Of_Order_Skipped": run["duplicate_or_out_of_order_skipped"],
            "Peak_RSS_MB": run["peak_rss_mb"],
            "Elapsed_Sec": run["elapsed_sec"],
            "Trades_Path": trades_path,
        })

    with open(summary_path, "w", newline="", encoding="utf-8") as sf:
        sw = csv.writer(sf)
        sw.writerow(_SUMMARY_COLUMNS)
        sw.writerows(summary_rows)

    manifest = {
        "run_id": run_id,
        "created_utc": now_utc.isoformat(),
        "git_sha": _git_sha(),
        "config": config_dict,
        "config_hash": config_hash,
        "data_fingerprint": fingerprint,
        "outputs": outputs,
        "split": split_info,
        "ablation_null": (
            {
                "seeds": list(ablation_seeds),
                "aggregate": null_info["aggregate"],
                "p_values": null_info["p_values"],
                "baseline": null_info["baseline"],
                "seed_rows": null_info["seeds"],
                "null_trades_written": False,
            }
            if null_info is not None else None
        ),
        "headline": {
            seg: {
                "Trades": run["summary"]["Trades"],
                "Net_PnL": run["summary"]["Net_PnL"],
                "Expectancy_R": run["summary"]["Expectancy_R"],
                "Win_Rate%": run["summary"]["Win_Rate%"],
                "Profit_Factor": run["summary"]["Profit_Factor"],
                "Max_DD%": run["summary"]["Max_DD%"],
                "Bars_Processed": run["bars_processed"],
                "Invalid_Bars_Skipped": run["invalid_bars_skipped"],
                "Duplicate_Or_Out_Of_Order_Skipped": run["duplicate_or_out_of_order_skipped"],
            }
            for seg, run in segments.items()
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(_json_safe(manifest), mf, indent=2, sort_keys=True)
        mf.write("\n")

    result.update({
        "Run_Id": run_id,
        "Config_Hash": config_hash,
        "Manifest_Path": manifest_path,
        "Summary_Path": summary_path,
    })
    return result


def _parse_ablation_seeds(raw: Optional[str]) -> Optional[list]:
    if raw is None:
        return None
    seeds = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        seeds.append(int(part))  # ValueError propagates: fail loud
    if not seeds:
        raise ValueError("--ablation-seeds must contain at least one integer seed")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="CRT Engine High-Performance Backtester")
    parser.add_argument(
        "--data", required=True,
        help=(
            "Path to M1 Parquet file. Every run writes a manifest JSON "
            "next to the summary with config hash, git SHA, and a "
            "streamed SHA-256 data fingerprint (hashing adds IO time "
            "proportional to file size). Outputs never overwrite: "
            "existing files get a _<run_id> suffix."
        ),
    )
    parser.add_argument(
        "--symbol",
        default="GENERIC",
        help=(
            "Instrument symbol for contract specs (multiplier/tick/lot): "
            "XAUUSD, NQ, MNQ, or GENERIC. GENERIC is the legacy $1/point "
            "spec with no tick/lot rounding; real instruments size and "
            "round quantity per contract."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32768, help="Batch size for parquet streaming")
    parser.add_argument("--fractal-bars", type=int, choices=[3, 5], default=3, help="Fractal bars window")
    parser.add_argument("--min-rr", type=float, default=3.0, help="Minimum risk/reward threshold")
    parser.add_argument("--tp-mode", choices=["partial_50_be", "static_tp1", "static_tp2"], default="partial_50_be", help="Take-profit execution mode")
    parser.add_argument("--min-body-ratio", type=float, default=0.55, help="Minimum candle body-to-range ratio for MSS")
    parser.add_argument("--min-atr-mult", type=float, default=1.0, help="Minimum ATR multiplier for MSS displacement")
    parser.add_argument("--ny-anchor-offset", type=int, default=0, help="NY anchor hour offset (0-23)")
    parser.add_argument(
        "--session-filter",
        choices=["all", "ny", "london_ny", "kz_xau"],
        default="all",
        help=(
            "Session killzone filter for trade entries, in exchange-local "
            "time (DST-aware): ny = 09:30-12:30 America/New_York; "
            "london_ny adds 08:00-11:00 Europe/London; kz_xau = tighter "
            "killzones (London 08:00-10:00, NY 09:30-11:30)"
        ),
    )
    parser.add_argument(
        "--crt-model",
        choices=["v1_mss", "v2_3candle", "v3_htf"],
        default="v1_mss",
        help="CRT engine model version (v3_htf = HTF bias/POE/FVG-limit, use --entry-mode fvg_limit --session-filter london_ny --min-rr 1.5)",
    )
    parser.add_argument(
        "--entry-mode",
        choices=["c3_open", "wick_oez", "ltf_mss", "market", "retrace_50", "fvg_limit"],
        default="market",
        help="Trade entry execution mode",
    )
    parser.add_argument("--ltf-swing-lookback", type=int, default=5)
    parser.add_argument("--min-sl-points", type=float, default=0.0, help="Minimum allowed SL distance in price points (0=unbounded)")
    parser.add_argument("--max-sl-points", type=float, default=0.0, help="Maximum allowed SL distance in price points (0=unbounded)")
    parser.add_argument("--max-leverage", type=float, default=0.0)
    parser.add_argument("--min-sl-bps", type=float, default=0.0, help="Minimum SL distance in basis points (0=unbounded)")
    parser.add_argument("--min-tp-bps", type=float, default=0.0, help="Minimum TP1 distance in basis points (0=unbounded)")
    parser.add_argument("--ablation-random-entry", action="store_true")
    parser.add_argument("--ablation-seed", type=int, default=42)
    parser.add_argument("--ablation-prob", type=float, default=0.05)
    parser.add_argument(
        "--ablation-matched-entry", action="store_true",
        help=(
            "Matched random-entry null (requires --ablation-random-entry, "
            "v2/v3): baseline triggers/conditions, seeded direction "
            "flip with mirrored SL/TP geometry at the entry point"
        ),
    )
    parser.add_argument(
        "--ablation-seeds", default=None,
        help=(
            "Comma-separated seeds, e.g. '42,43,44'. Implies matched "
            "ablation: runs baseline once plus one matched-null run per "
            "seed, writes <summary>_ablation_null.csv with the null "
            "distribution and empirical p-values. Null trades are not "
            "written. Cannot combine with --split-ratio."
        ),
    )
    parser.add_argument(
        "--split-ratio", type=float, default=0.0,
        help=(
            "Train/OOS timespan split in (0,1), e.g. 0.7. Summary gains "
            "Train/OOS rows; trades files are suffixed _train/_oos"
        ),
    )
    parser.add_argument(
        "--split-warmup-days", type=float, default=0.0,
        help=(
            "OOS warmup days before the split boundary: aggregator/EMA/"
            "fractals warm with entries suppressed until the boundary "
            "(0 = OOS cold-starts at the boundary)"
        ),
    )
    parser.add_argument("--v3-no-killzone", action="store_true", help="V3 ablation: disable G1 session gate")
    parser.add_argument("--v3-no-bias", action="store_true", help="V3 ablation: disable G2 HTF bias/depth gate")
    parser.add_argument("--v3-no-poe", action="store_true", help="V3 ablation: disable G3 pool sweep/displacement gate")
    parser.add_argument("--v3-no-fvg", action="store_true", help="V3 ablation: disable G3b FVG gate (entry at swept C1 edge)")
    parser.add_argument("--v3-no-friction-floors", action="store_true", help="V3 ablation: disable G4 bps floors")
    parser.add_argument("--v3-raw-stop", action="store_true", help="V3 ablation: raw C2 extreme stop instead of pool-anchored")
    parser.add_argument("--v3-fvg-entry", choices=["edge", "ce"], default="edge", help="V3 FVG limit at near edge or 50%% CE")
    parser.add_argument("--v3-sl-floor-bps", type=float, default=15.0)
    parser.add_argument("--v3-tp1-floor-bps", type=float, default=20.0)
    parser.add_argument("--v3-sweep-min-bps", type=float, default=2.0)
    parser.add_argument("--v3-time-stop-hours", type=float, default=8.0)
    parser.add_argument("--sl-buffer", type=float, default=0.0, help="Stop-loss tick buffer beyond sweep extreme")
    parser.add_argument("--min-c1-range-bps", type=float, default=0.0)
    parser.add_argument("--htf-trend-filter", action="store_true")
    parser.add_argument("--htf-ema-period", type=int, default=120)
    parser.add_argument("--risk-usd", type=float, default=100.0, help="Risk per trade in USD")
    parser.add_argument("--initial-equity", type=float, default=10000.0, help="Initial account equity")
    parser.add_argument("--fee-bps", type=float, default=2.0, help="Trading fee bps per side")
    parser.add_argument("--slippage-bps", type=float, default=0.5, help="Slippage bps per side")
    parser.add_argument("--zero-friction", action="store_true", help="Zero out fees and slippage")
    parser.add_argument("--max-rss-mb", type=float, default=120.0, help="Strict peak OS RSS memory budget in MB")
    parser.add_argument("--trades-out", default="./output/crt_trades.csv", help="Path to write trade logs CSV (non-overwriting)")
    parser.add_argument("--summary-out", default="./output/crt_summary.csv", help="Path to write summary metrics CSV (non-overwriting; manifest JSON alongside)")

    args = parser.parse_args()
    run_backtest(
        data=args.data,
        symbol=args.symbol,
        batch_size=args.batch_size,
        fractal_bars=args.fractal_bars,
        min_rr=args.min_rr,
        tp_mode=args.tp_mode,
        min_body_ratio=args.min_body_ratio,
        min_atr_mult=args.min_atr_mult,
        ny_anchor_offset=args.ny_anchor_offset,
        risk_usd=args.risk_usd,
        initial_equity=args.initial_equity,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        zero_friction=args.zero_friction,
        max_rss_mb=args.max_rss_mb,
        trades_out=args.trades_out,
        summary_out=args.summary_out,
        show_ui=True,
        session_filter=args.session_filter,
        crt_model=args.crt_model,
        entry_mode=args.entry_mode,
        sl_buffer=args.sl_buffer,
        min_c1_range_bps=args.min_c1_range_bps,
        htf_trend_filter=args.htf_trend_filter,
        htf_ema_period=args.htf_ema_period,
        ltf_swing_lookback=args.ltf_swing_lookback,
        min_sl_points=args.min_sl_points,
        max_sl_points=args.max_sl_points,
        max_leverage=args.max_leverage,
        min_sl_bps=args.min_sl_bps,
        min_tp_bps=args.min_tp_bps,
        ablation_random_entry=args.ablation_random_entry,
        ablation_seed=args.ablation_seed,
        ablation_prob=args.ablation_prob,
        ablation_matched_entry=args.ablation_matched_entry,
        ablation_seeds=_parse_ablation_seeds(args.ablation_seeds),
        split_ratio=args.split_ratio,
        split_warmup_days=args.split_warmup_days,
        v3_no_killzone=args.v3_no_killzone,
        v3_no_bias=args.v3_no_bias,
        v3_no_poe=args.v3_no_poe,
        v3_no_fvg=args.v3_no_fvg,
        v3_no_friction_floors=args.v3_no_friction_floors,
        v3_raw_stop=args.v3_raw_stop,
        v3_fvg_entry=args.v3_fvg_entry,
        v3_sl_floor_bps=args.v3_sl_floor_bps,
        v3_tp1_floor_bps=args.v3_tp1_floor_bps,
        v3_sweep_min_bps=args.v3_sweep_min_bps,
        v3_time_stop_hours=args.v3_time_stop_hours,
    )


if __name__ == "__main__":
    main()
