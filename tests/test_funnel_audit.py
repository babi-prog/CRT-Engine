"""Funnel audit instrumentation tests (spec section 10).

Engine stage counters + standalone trigger census script. Fixtures are
hand-planted sweep geometries with hand-checked stage counts.
"""

import csv
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from core.aggregator import AggregatorStepResult, Bar
from core.engine import CRT3CandleEngine, CRTConfig
from funnel_audit import SessionClock, run_census


def _feed_c1_c2(engine, c1, c2, c3_open_m1):
    engine.step(Bar(c1.ts_open, c1.open, c1.open, c1.open, c1.open, 1.0),
                AggregatorStepResult(new_4h_opened=True))
    engine.step(Bar(c2.ts_open, c2.open, c2.open, c2.open, c2.open, 1.0),
                AggregatorStepResult(closed_4h=c1, new_4h_opened=True))
    engine.step(c3_open_m1, AggregatorStepResult(closed_4h=c2, new_4h_opened=True))


# ---------------------------------------------------------------------------
# Engine funnel counters
# ---------------------------------------------------------------------------

def test_funnel_c3_open_stage_counts_and_monotonicity():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="c3_open",
                    min_rr=1.0, zero_friction=True)
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 185.0, 210.0, 180.0, 190.0, 10.0)  # sweep high, close inside
    _feed_c1_c2(eng, c1, c2, Bar(28800, 190.0, 192.0, 185.0, 187.0, 1.0))
    assert eng.state == "IN_TRADE"
    s = eng.summary()
    assert s["Funnel_4H_Closes"] == 2
    stages = [
        s["Funnel_Pairs_Evaluated"], s["Funnel_Sweep_Geometry_Pass"],
        s["Funnel_C1_Range_Pass"], s["Funnel_HTF_Pass"],
        s["Funnel_Session_Pass"], s["Funnel_SL_Bounds_Pass"],
        s["Funnel_BPS_Gates_Pass"], s["Funnel_RR_Pass"],
        s["Funnel_Entries_Opened"],
    ]
    assert stages == [1] * 9
    assert stages == sorted(stages, reverse=True)  # non-increasing


def test_funnel_geometry_rejection_stops_funnel():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="c3_open",
                    min_rr=1.0, zero_friction=True)
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 100.0, 110.0, 90.0, 105.0, 10.0)
    c2 = Bar(14400, 105.0, 115.0, 85.0, 102.0, 10.0)  # whipsaw: both sides
    _feed_c1_c2(eng, c1, c2, Bar(28800, 102.0, 103.0, 101.0, 102.0, 1.0))
    s = eng.summary()
    assert s["Funnel_Pairs_Evaluated"] == 1
    assert s["Funnel_Sweep_Geometry_Pass"] == 0
    assert s["Funnel_Entries_Opened"] == 0


def test_funnel_wick_oez_pended_filled_and_cancelled():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez",
                    min_rr=1.0, tp_mode="static_tp1", zero_friction=True)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)  # sweep low, OEZ=90

    eng = CRT3CandleEngine(cfg)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng.state == "WAITING_LIMIT"
    s = eng.summary()
    assert s["Funnel_Limit_Pended"] == 1
    assert s["Funnel_Limit_Filled"] == 0
    assert s["Funnel_RR_Pass"] == 1
    eng.step(Bar(28860, 105.0, 106.0, 89.0, 100.0, 1.0), AggregatorStepResult())
    assert eng.state == "IN_TRADE"
    s = eng.summary()
    assert s["Funnel_Limit_Filled"] == 1
    assert s["Funnel_Limit_Cancelled"] == 0
    assert s["Funnel_Session_Pass"] == 1
    assert s["Funnel_Entries_Opened"] == 1

    # Same setup expiring on 4H rollover counts as cancelled, not filled.
    eng2 = CRT3CandleEngine(cfg)
    _feed_c1_c2(eng2, c1, c2, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    eng2.step(Bar(43200, 110.0, 111.0, 109.0, 110.0, 1.0),
              AggregatorStepResult(new_4h_opened=True))
    s2 = eng2.summary()
    assert s2["Funnel_Limit_Pended"] == 1
    assert s2["Funnel_Limit_Filled"] == 0
    assert s2["Funnel_Limit_Cancelled"] == 1
    assert s2["Funnel_Entries_Opened"] == 0


def test_funnel_ltf_mss_armed():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss",
                    min_rr=1.0, zero_friction=True)
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng.state == "WAITING_LTF_MSS"
    s = eng.summary()
    assert s["Funnel_MSS_Armed"] == 1
    assert s["Funnel_MSS_Confirmed"] == 0
    assert s["Funnel_HTF_Pass"] == 1


def test_funnel_bps_gate_rejection_reconciles():
    # 10/15 bps gates with a micro-stop setup: geometry passes, bps fails.
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="c3_open",
                    min_rr=1.0, min_sl_bps=5000.0, zero_friction=True)
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 185.0, 210.0, 180.0, 190.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 190.0, 192.0, 185.0, 187.0, 1.0))
    s = eng.summary()
    assert s["Funnel_SL_Bounds_Pass"] == 1
    assert s["Funnel_BPS_Gates_Pass"] == 0
    assert s["Rejected_Min_SL_Bps"] == 1
    # pass + rejected-at-stage = previous stage
    assert s["Funnel_BPS_Gates_Pass"] + s["Rejected_Min_SL_Bps"] == s["Funnel_SL_Bounds_Pass"]


# ---------------------------------------------------------------------------
# Census script
# ---------------------------------------------------------------------------

def _write_parquet(path, rows):
    table = pa.table({
        "timestamp": pa.array([r[0] for r in rows], type=pa.int64()),
        "open": pa.array([r[1] for r in rows], type=pa.float64()),
        "high": pa.array([r[2] for r in rows], type=pa.float64()),
        "low": pa.array([r[3] for r in rows], type=pa.float64()),
        "close": pa.array([r[4] for r in rows], type=pa.float64()),
        "volume": pa.array([1.0] * len(rows), type=pa.float64()),
    })
    pq.write_table(table, str(path))
    return str(path)


# 2026-07-01 12:00 UTC (08:00 EDT). H1 buckets at 12/13/14 UTC;
# C3 open 14:00 UTC = 10:00 EDT, inside kz_xau NY AM window.
JUL1_12UTC = 1782907200


def test_census_h1_geometry_grid_and_percentiles(tmp_path):
    rows = [
        (JUL1_12UTC,        100.0, 110.0, 90.0, 105.0),   # C1 H1
        (JUL1_12UTC + 3600, 105.0, 115.0, 104.0, 108.0),  # C2 sweep high
        (JUL1_12UTC + 7200, 108.0, 109.0, 107.0, 108.0),  # C3 open 108
        (JUL1_12UTC + 10800, 108.0, 109.0, 107.0, 108.0),
        (JUL1_12UTC + 14400, 108.0, 109.0, 107.0, 108.0),
    ]
    result = run_census(_write_parquet(tmp_path / "h1.parquet", rows))
    h1 = result["headline"]["H1"]
    assert h1["geometry_pass"] == 1
    # sl_dist = 115-108 = 7 -> 648.15 bps; tp1_dist = |100-108| = 8, RR 1.14
    assert h1["sl_bps_p50"] == pytest.approx(648.15, abs=0.01)
    grid = {(r["session"], r["min_sl_bps"], r["min_rr"]): r["triggers"]
            for r in result["grid"] if r["timeframe"] == "H1"}
    assert grid[("kz_xau", 20.0, 1.0)] == 1
    assert grid[("kz_xau", 20.0, 1.5)] == 0
    assert grid[("all", 0.0, 1.0)] == 1
    assert result["invalid_bars_skipped"] == 0


def test_census_4h_geometry(tmp_path):
    # NY-anchored 4H buckets in July (EDT): 04/08/12/16 UTC starts.
    base = JUL1_12UTC - 8 * 3600  # 04:00 UTC
    rows = [
        (base,           100.0, 110.0, 90.0, 105.0),   # C1 4H
        (base + 14400,   105.0, 115.0, 104.0, 108.0),  # C2 sweep high
        (base + 28800,   108.0, 109.0, 107.0, 108.0),  # C3 open
        (base + 43200,   108.0, 109.0, 107.0, 108.0),
    ]
    result = run_census(_write_parquet(tmp_path / "h4.parquet", rows))
    assert result["headline"]["4H"]["geometry_pass"] == 1
    assert result["headline"]["4H"]["pairs_evaluated"] >= 1


def test_census_gap_breaks_consecutiveness_and_invalid_skipped(tmp_path):
    rows = [
        (JUL1_12UTC,        100.0, 110.0, 90.0, 105.0),
        # hour 13 missing: C2 candidate at 14 is not consecutive with C1
        (JUL1_12UTC + 7200, 105.0, 115.0, 104.0, 108.0),
        (JUL1_12UTC + 7200, 105.0, 115.0, 104.0, 108.0),  # duplicate ts
        (JUL1_12UTC + 7260, 108.0, 100.0, 107.0, 108.0),  # invalid: high < close
        (JUL1_12UTC + 10800, 108.0, 109.0, 107.0, 108.0),
        (JUL1_12UTC + 14400, 108.0, 109.0, 107.0, 108.0),
    ]
    result = run_census(_write_parquet(tmp_path / "gap.parquet", rows))
    assert result["headline"]["H1"]["geometry_pass"] == 0
    assert result["duplicate_or_out_of_order_skipped"] == 1
    assert result["invalid_bars_skipped"] == 1


def test_census_session_dst_boundaries():
    clock = SessionClock()
    # Summer: 13:30 UTC = 09:30 EDT -> kz_xau true. Winter: 13:30 UTC =
    # 08:30 EST -> false; 14:30 UTC = 09:30 EST -> true.
    jul_1330 = JUL1_12UTC + 5400
    jan_1330 = 1768483800  # 2026-01-15 13:30 UTC
    jan_1430 = jan_1330 + 3600
    assert clock.in_session("kz_xau", jul_1330) is True
    assert clock.in_session("kz_xau", jan_1330) is False
    assert clock.in_session("kz_xau", jan_1430) is True
    assert clock.in_session("all", jan_1330) is True


def test_census_script_end_to_end_outputs(tmp_path):
    import subprocess
    rows = [
        (JUL1_12UTC,        100.0, 110.0, 90.0, 105.0),
        (JUL1_12UTC + 3600, 105.0, 115.0, 104.0, 108.0),
        (JUL1_12UTC + 7200, 108.0, 109.0, 107.0, 108.0),
        (JUL1_12UTC + 10800, 108.0, 109.0, 107.0, 108.0),
    ]
    data = _write_parquet(tmp_path / "e2e.parquet", rows)
    prefix = str(tmp_path / "funnel_audit")
    script = Path(__file__).resolve().parent.parent / "scripts" / "funnel_audit.py"
    out = subprocess.run(
        [sys.executable, str(script), "--data", data, "--symbol", "XAUUSD",
         "--out-prefix", prefix],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert "geometry=1" in out.stdout
    with open(f"{prefix}.csv", encoding="utf-8") as f:
        grid_rows = list(csv.DictReader(f))
    assert len(grid_rows) == 2 * 3 * 3 * 4  # TF x session x bps x RR
    with open(f"{prefix}.json", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["headline"]["H1"]["geometry_pass"] == 1
    assert payload["span_years"] > 0
    assert "git_sha" in payload

    # Second run must not overwrite the first outputs.
    first_csv = Path(f"{prefix}.csv").read_bytes()
    out2 = subprocess.run(
        [sys.executable, str(script), "--data", data, "--symbol", "XAUUSD",
         "--out-prefix", prefix],
        capture_output=True, text=True, timeout=120,
    )
    assert out2.returncode == 0, out2.stderr
    assert Path(f"{prefix}.csv").read_bytes() == first_csv
