import csv
import gc
import os
import subprocess
import sys
from pathlib import Path
import pytest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import run_backtest, stream_m1_parquet
from core.aggregator import Bar, StreamingBarAggregator
from core.engine import CRTConfig, StreamingCRTState
from core.telemetry import get_current_rss_mb, get_peak_rss_mb


def _generate_synthetic_crt_parquet(path: str, num_bars: int = 4000) -> None:
    base_ts = 1704067200  # 2024-01-01 00:00:00 UTC
    timestamps = np.array([base_ts + i * 60 for i in range(num_bars)], dtype=np.int64)

    opens = np.empty(num_bars, dtype=np.float64)
    highs = np.empty(num_bars, dtype=np.float64)
    lows = np.empty(num_bars, dtype=np.float64)
    closes = np.empty(num_bars, dtype=np.float64)
    volumes = np.full(num_bars, 100.0, dtype=np.float64)

    for i in range(num_bars):
        phase = (i % 600) / 600.0
        drift = 100.0 * np.sin(phase * 2 * np.pi)
        curr_p = 15000.0 + drift + (i % 5) * 2.0
        opens[i] = curr_p
        highs[i] = curr_p + 15.0
        lows[i] = curr_p - 15.0
        closes[i] = curr_p + 5.0

    tbl = pa.Table.from_arrays(
        [
            pa.array(timestamps),
            pa.array(opens),
            pa.array(highs),
            pa.array(lows),
            pa.array(closes),
            pa.array(volumes),
        ],
        names=["timestamp", "open", "high", "low", "close", "volume"],
    )
    pq.write_table(tbl, path)


def test_e2e_synthetic_multiday_parquet_and_csv_schemas(tmp_path):
    parquet_path = str(tmp_path / "synthetic_m1.parquet")
    _generate_synthetic_crt_parquet(parquet_path, num_bars=3000)

    zero_trades = str(tmp_path / "zero_trades.csv")
    zero_summary = str(tmp_path / "zero_summary.csv")
    res_zero = run_backtest(
        data=parquet_path,
        symbol="GENERIC",
        zero_friction=True,
        min_rr=1.0,
        trades_out=zero_trades,
        summary_out=zero_summary,
        show_ui=False,
    )

    live_trades = str(tmp_path / "live_trades.csv")
    live_summary = str(tmp_path / "live_summary.csv")
    res_live = run_backtest(
        data=parquet_path,
        symbol="GENERIC",
        zero_friction=False,
        fee_bps=2.0,
        slippage_bps=0.5,
        min_rr=1.0,
        trades_out=live_trades,
        summary_out=live_summary,
        show_ui=False,
    )

    assert os.path.exists(zero_trades)
    assert os.path.exists(zero_summary)
    assert os.path.exists(live_trades)
    assert os.path.exists(live_summary)

    expected_trade_headers = [
        "Trade_ID", "Symbol", "Side", "Entry_TS", "Exit_TS",
        "Entry_Price", "Exit_Price", "SL_Price", "TP1_Price", "TP2_Price", "Qty",
        "Planned_RR", "TP1_Hit", "Exit_Reason", "Gross_PnL", "Net_PnL", "R_Multiple",
        "Gross_R_Multiple", "MAE_R", "MFE_R",
        "HTF_Depth", "Bias_Score", "Pool_Kind", "Sweep_Depth_Bps", "FVG_TF",
    ]
    with open(zero_trades, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        assert headers == expected_trade_headers

    expected_summary_headers = [
        "Segment", "Symbol", "Contract_Multiplier", "Tick_Size", "Lot_Step", "Min_Qty", "Bars_Processed", "Trades", "EOF_Closed_Trades", "Rejected_RR", "Rejected_C1_Range", "Rejected_HTF_Trend", "Rejected_SL_Bounds", "Rejected_Min_SL_Bps", "Rejected_Min_TP_Bps", "Clamped_Max_Leverage", "Rejected_Min_Qty", "Invalid_Bars_Skipped", "Duplicate_Or_Out_Of_Order_Skipped", "Win_Rate%",
        "Gross_Win_Rate%", "Gross_PnL", "Net_PnL", "Profit_Factor", "Gross_Profit_Factor",
        "Expectancy_R", "Gross_Expectancy_R", "Max_DD%", "Worst_MAE_R",
        "Max_Breakeven_Fee_Per_Side_bps", "Max_Breakeven_Roundtrip_bps",
        "Peak_RSS_MB", "Elapsed_Sec",
        "Funnel_4H_Closes", "Funnel_Pairs_Evaluated",
        "Funnel_Sweep_Geometry_Pass", "Funnel_C1_Range_Pass", "Funnel_HTF_Pass",
        "Funnel_Session_Pass", "Funnel_SL_Bounds_Pass", "Funnel_BPS_Gates_Pass",
        "Funnel_RR_Pass", "Funnel_Entries_Opened", "Funnel_Limit_Pended",
        "Funnel_Limit_Filled", "Funnel_Limit_Cancelled", "Funnel_MSS_Armed",
        "Funnel_MSS_Confirmed",
        "Rejected_V3_Session", "Rejected_V3_Bias", "Rejected_V3_HTF_Range",
        "Rejected_V3_POE", "Rejected_V3_Displacement", "Rejected_V3_No_FVG",
        "Rejected_V3_Friction_Floors", "Rejected_V3_SL_Too_Wide",
    ]
    with open(zero_summary, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader)
        assert headers == expected_summary_headers

    assert res_zero["Gross_PnL"] == res_zero["Net_PnL"]
    if res_live["Trades"] > 0:
        assert res_live["Net_PnL"] < res_live["Gross_PnL"]


def test_500k_chunked_synthetic_parquet_stress(tmp_path):
    parquet_path = str(tmp_path / "stress_500k.parquet")
    schema = pa.schema([
        ("timestamp", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
    ])

    chunk_size = 32768
    num_chunks = 16
    base_ts = 1704067200

    with pq.ParquetWriter(parquet_path, schema) as writer:
        for c_idx in range(num_chunks):
            ts_chunk = np.arange(
                base_ts + c_idx * chunk_size * 60,
                base_ts + (c_idx + 1) * chunk_size * 60,
                60,
                dtype=np.int64,
            )[:chunk_size]
            tbl = pa.Table.from_arrays([
                pa.array(ts_chunk),
                pa.array(np.full(chunk_size, 100.0)),
                pa.array(np.full(chunk_size, 105.0)),
                pa.array(np.full(chunk_size, 95.0)),
                pa.array(np.full(chunk_size, 102.0)),
                pa.array(np.full(chunk_size, 10.0)),
            ], schema=schema)
            writer.write_table(tbl)

    agg = StreamingBarAggregator()
    cfg = CRTConfig()
    engine = StreamingCRTState(cfg)

    batch_idx = 0
    rss_batch_5 = None

    for ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr in stream_m1_parquet(parquet_path, batch_size=chunk_size):
        batch_idx += 1
        n = len(ts_arr)
        for i in range(n):
            bar = Bar(int(ts_arr[i]), float(o_arr[i]), float(h_arr[i]), float(l_arr[i]), float(c_arr[i]), float(v_arr[i]))
            step_res = agg.step(bar)
            engine.step(bar, step_res)

        if batch_idx == 5:
            gc.collect()
            rss_batch_5 = get_current_rss_mb()

    gc.collect()
    rss_final = get_current_rss_mb()
    peak_rss = get_peak_rss_mb()

    assert peak_rss < 120.0
    assert abs(rss_final - rss_batch_5) < 15.0


def test_cli_smoke():
    cli_path = str(Path(__file__).resolve().parent.parent / "crt-engine" / "backtest.py")
    if not os.path.exists(cli_path):
        cli_path = str(Path(__file__).resolve().parent.parent / "backtest.py")
    res = subprocess.run([sys.executable, cli_path, "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "--data" in res.stdout
    assert "--symbol" in res.stdout
    assert "--min-rr" in res.stdout
