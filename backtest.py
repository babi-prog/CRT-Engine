from __future__ import annotations
import argparse
import csv
import gc
import os
import sys
import time
from pathlib import Path
from typing import Generator, Tuple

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
) -> dict:
    trades_dir = os.path.dirname(os.path.abspath(trades_out))
    summary_dir = os.path.dirname(os.path.abspath(summary_out))
    if trades_dir:
        os.makedirs(trades_dir, exist_ok=True)
    if summary_dir:
        os.makedirs(summary_dir, exist_ok=True)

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
    )

    # Normalized instrument symbol (unknown symbols already raised in
    # CRTConfig, before the trades file is opened/truncated).
    symbol = cfg.symbol

    trades_file = open(trades_out, "w", newline="", encoding="utf-8")
    trades_writer = csv.writer(trades_file)
    trades_writer.writerow([
        "Trade_ID", "Symbol", "Side", "Entry_TS", "Exit_TS",
        "Entry_Price", "Exit_Price", "SL_Price", "TP1_Price", "TP2_Price", "Qty",
        "Planned_RR", "TP1_Hit", "Exit_Reason", "Gross_PnL", "Net_PnL", "R_Multiple",
        "Gross_R_Multiple", "MAE_R", "MFE_R",
    ])

    def on_trade_close(rec: ClosedTradeRecord) -> None:
        trades_writer.writerow([
            rec.trade_id,
            symbol,
            rec.side,
            rec.entry_ts,
            rec.exit_ts,
            f"{rec.entry_price:.5f}",
            f"{rec.exit_price:.5f}",
            f"{rec.sl:.5f}",
            f"{rec.tp1:.5f}",
            f"{rec.tp2:.5f}",
            f"{rec.qty:.10g}",
            f"{rec.planned_rr:.2f}",
            rec.tp1_hit,
            rec.exit_reason,
            f"{rec.gross_pnl:.2f}",
            f"{rec.net_pnl:.2f}",
            f"{rec.r_multiple:.2f}",
            f"{rec.gross_r_multiple:.2f}",
            f"{rec.mae_r:.2f}",
            f"{rec.mfe_r:.2f}",
        ])
        trades_file.flush()

    agg = StreamingBarAggregator(ny_anchor_hour_offset=ny_anchor_offset)
    engine = create_crt_engine(cfg, on_trade_close=on_trade_close)

    t_start = time.time()
    bars_processed = 0
    last_close = 0.0
    last_ts = 0

    progress = None
    task_id = None
    if show_ui:
        console = Console()
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console,
        )
        progress.start()
        task_id = progress.add_task(f"Processing {symbol}...", total=None)

    try:
        for ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr in stream_m1_parquet(data, batch_size=batch_size):
            n = len(ts_arr)
            for i in range(n):
                bar = Bar(
                    int(ts_arr[i]),
                    float(o_arr[i]),
                    float(h_arr[i]),
                    float(l_arr[i]),
                    float(c_arr[i]),
                    float(v_arr[i]),
                )
                step_res = agg.step(bar)
                if not step_res.bar_skipped:
                    engine.step(bar, step_res)
                    last_close = bar.close
                    last_ts = bar.ts_open

            bars_processed += n
            del ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr
            gc.collect()
            enforce_rss_budget(max_rss_mb, strict=True)

            if show_ui and progress and task_id is not None:
                elapsed = time.time() - t_start
                bps = bars_processed / elapsed if elapsed > 0 else 0
                curr_rss = get_current_rss_mb()
                pk_rss = get_peak_rss_mb()
                progress.update(
                    task_id,
                    description=f"[cyan]{symbol}[/] | Bars: {bars_processed:,} | {bps:.0f} bars/s | RSS: {curr_rss:.1f}MB (Peak: {pk_rss:.1f}MB)",
                )

        # End-of-data: flush incomplete aggregates without trading on them,
        # and force-close any open trade at the last M1 close (reason EOF)
        # while the trades file is still open for the close callback.
        agg.flush()
        if bars_processed > 0:
            engine.finalize_eof(last_close, last_ts)
    finally:
        trades_file.close()
        if show_ui and progress:
            progress.stop()

    elapsed = time.time() - t_start
    peak_rss = get_peak_rss_mb()
    summary = engine.summary()

    with open(summary_out, "w", newline="", encoding="utf-8") as sf:
        sw = csv.writer(sf)
        sw.writerow([
            "Symbol", "Contract_Multiplier", "Tick_Size", "Lot_Step", "Min_Qty", "Bars_Processed", "Trades", "EOF_Closed_Trades", "Rejected_RR", "Rejected_C1_Range", "Rejected_HTF_Trend", "Rejected_SL_Bounds", "Rejected_Min_SL_Bps", "Rejected_Min_TP_Bps", "Clamped_Max_Leverage", "Rejected_Min_Qty", "Invalid_Bars_Skipped", "Duplicate_Or_Out_Of_Order_Skipped", "Win_Rate%",
            "Gross_Win_Rate%", "Gross_PnL", "Net_PnL", "Profit_Factor", "Gross_Profit_Factor",
            "Expectancy_R", "Gross_Expectancy_R", "Max_DD%", "Worst_MAE_R",
            "Max_Breakeven_Fee_Per_Side_bps", "Max_Breakeven_Roundtrip_bps",
            "Peak_RSS_MB", "Elapsed_Sec",
        ])
        sw.writerow([
            symbol,
            summary.get("Contract_Multiplier", 1.0),
            summary.get("Tick_Size", 0.0),
            summary.get("Lot_Step", 0.0),
            summary.get("Min_Qty", 0.0),
            bars_processed,
            summary["Trades"],
            summary.get("EOF_Closed_Trades", 0),
            summary["Rejected_RR"],
            summary.get("Rejected_C1_Range", 0),
            summary.get("Rejected_HTF_Trend", 0),
            summary.get("Rejected_SL_Bounds", 0),
            summary.get("Rejected_Min_SL_Bps", 0),
            summary.get("Rejected_Min_TP_Bps", 0),
            summary.get("Clamped_Max_Leverage", 0),
            summary.get("Rejected_Min_Qty", 0),
            agg.invalid_bars_skipped,
            agg.duplicate_or_out_of_order_skipped,
            f"{summary['Win_Rate%']:.2f}",
            f"{summary.get('Gross_Win_Rate%', 0.0):.2f}",
            f"{summary['Gross_PnL']:.2f}",
            f"{summary['Net_PnL']:.2f}",
            f"{summary['Profit_Factor']:.2f}",
            f"{summary.get('Gross_Profit_Factor', 0.0):.2f}",
            f"{summary['Expectancy_R']:.2f}",
            f"{summary.get('Gross_Expectancy_R', 0.0):.2f}",
            f"{summary['Max_DD%']:.2f}",
            f"{summary.get('Worst_MAE_R', 0.0):.2f}",
            f"{summary['Max_Breakeven_Fee_Per_Side_bps']:.2f}",
            f"{summary.get('Max_Breakeven_Roundtrip_bps', 0.0):.2f}",
            f"{peak_rss:.2f}",
            f"{elapsed:.2f}",
        ])

    if show_ui:
        console = Console()
        rss_style = "green" if peak_rss < max_rss_mb else "red"
        table = Table(title=f"CRT Engine Backtest Summary - {symbol}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")

        table.add_row("Contract Multiplier", f"{summary.get('Contract_Multiplier', 1.0):g}")
        table.add_row("Tick Size", f"{summary.get('Tick_Size', 0.0):g}")
        table.add_row("Lot Step", f"{summary.get('Lot_Step', 0.0):g}")
        table.add_row("Min Qty", f"{summary.get('Min_Qty', 0.0):g}")
        table.add_row("Bars Processed", f"{bars_processed:,}")
        table.add_row("Trades", str(summary["Trades"]))
        table.add_row("EOF Closed Trades", str(summary.get("EOF_Closed_Trades", 0)))
        table.add_row("Rejected R:R", str(summary["Rejected_RR"]))
        table.add_row("Rejected C1 Range", str(summary.get("Rejected_C1_Range", 0)))
        table.add_row("Rejected HTF Trend", str(summary.get("Rejected_HTF_Trend", 0)))
        table.add_row("Rejected SL Bounds", str(summary.get("Rejected_SL_Bounds", 0)))
        table.add_row("Rejected Min SL Bps", str(summary.get("Rejected_Min_SL_Bps", 0)))
        table.add_row("Rejected Min TP Bps", str(summary.get("Rejected_Min_TP_Bps", 0)))
        table.add_row("Clamped Max Leverage", str(summary.get("Clamped_Max_Leverage", 0)))
        table.add_row("Rejected Min Qty", str(summary.get("Rejected_Min_Qty", 0)))
        table.add_row("Invalid Bars Skipped", str(agg.invalid_bars_skipped))
        table.add_row("Duplicate/Out-of-Order Skipped", str(agg.duplicate_or_out_of_order_skipped))
        table.add_row("Win Rate (net)", f"{summary['Win_Rate%']:.2f}%")
        table.add_row("Win Rate (gross)", f"{summary.get('Gross_Win_Rate%', 0.0):.2f}%")
        table.add_row("Gross PnL", f"${summary['Gross_PnL']:,.2f}")
        table.add_row("Net PnL", f"${summary['Net_PnL']:,.2f}")
        table.add_row("Profit Factor (net)", f"{summary['Profit_Factor']:.2f}")
        table.add_row("Profit Factor (gross)", f"{summary.get('Gross_Profit_Factor', 0.0):.2f}")
        table.add_row("Expectancy R (net)", f"{summary['Expectancy_R']:.2f}R")
        table.add_row("Expectancy R (gross)", f"{summary.get('Gross_Expectancy_R', 0.0):.2f}R")
        table.add_row("Max Drawdown", f"{summary['Max_DD%']:.2f}%")
        table.add_row("Worst MAE", f"{summary.get('Worst_MAE_R', 0.0):.2f}R")
        table.add_row("Max Breakeven Fee (per side)", f"{summary['Max_Breakeven_Fee_Per_Side_bps']:.2f} bps")
        table.add_row("Max Breakeven Fee (roundtrip)", f"{summary.get('Max_Breakeven_Roundtrip_bps', 0.0):.2f} bps")
        table.add_row("Peak RSS", f"[{rss_style}]{peak_rss:.2f} MB[/{rss_style}]")
        table.add_row("Elapsed Time", f"{elapsed:.2f}s ({bars_processed / elapsed:.0f} bars/s)")

        console.print(Panel(table, title="[bold green]Backtest Completed[/bold green]"))

    result = dict(summary)
    result.update({
        "Symbol": symbol,
        "Bars_Processed": bars_processed,
        "Invalid_Bars_Skipped": agg.invalid_bars_skipped,
        "Duplicate_Or_Out_Of_Order_Skipped": agg.duplicate_or_out_of_order_skipped,
        "Peak_RSS_MB": peak_rss,
        "Elapsed_Sec": elapsed,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="CRT Engine High-Performance Backtester")
    parser.add_argument("--data", required=True, help="Path to M1 Parquet file")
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
        choices=["all", "ny", "london_ny"],
        default="all",
        help=(
            "Session killzone filter for trade entries, in exchange-local "
            "time (DST-aware): ny = 09:30-12:30 America/New_York; "
            "london_ny adds 08:00-11:00 Europe/London"
        ),
    )
    parser.add_argument(
        "--crt-model",
        choices=["v1_mss", "v2_3candle"],
        default="v1_mss",
        help="CRT engine model version",
    )
    parser.add_argument(
        "--entry-mode",
        choices=["c3_open", "wick_oez", "ltf_mss", "market", "retrace_50"],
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
    parser.add_argument("--trades-out", default="./output/crt_trades.csv", help="Path to write trade logs CSV")
    parser.add_argument("--summary-out", default="./output/crt_summary.csv", help="Path to write summary metrics CSV")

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
    )


if __name__ == "__main__":
    main()
