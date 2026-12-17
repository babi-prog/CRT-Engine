"""Batch B (Realism): gap-through stops, instrument specs, entry-bar rule.

All numbers are hand-checked. Zero friction is used wherever it isolates
geometry/sizing from fee math.
"""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import run_backtest
from core.aggregator import AggregatorStepResult, Bar
from core.engine import CRTConfig, CRT3CandleEngine, StreamingCRTState
from core.instruments import SUPPORTED_SYMBOLS, get_instrument_spec


def _pending_v1(cfg, closed, side="LONG", sl=90.0, tp1=120.0, tp2=150.0):
    engine = StreamingCRTState(cfg, on_trade_close=closed.append)
    engine.state = "PENDING_ENTRY"
    engine._pending_side = side
    engine._pending_sl = sl
    engine._pending_tp1 = tp1
    engine._pending_tp2 = tp2
    return engine


def _enter_v1(engine, entry=100.0):
    engine.step(
        Bar(0, entry, entry, entry, entry, 10.0),
        AggregatorStepResult(new_5m_opened=True),
    )
    assert engine.state == "IN_TRADE"


# ---------------------------------------------------------------------------
# 1. Gap-through stop execution
# ---------------------------------------------------------------------------

def test_gap_through_long_stop_fills_at_bar_open():
    cfg = CRTConfig(min_rr=1.0, tp_mode="static_tp1", zero_friction=True)
    closed = []
    engine = _pending_v1(cfg, closed)  # entry 100, SL 90, qty 10, risk $100
    _enter_v1(engine)

    # Bar gaps open at 85, already through the 90 stop: fill at 85.
    engine.step(Bar(60, 85.0, 86.0, 84.0, 85.0, 10.0), AggregatorStepResult())
    assert engine.state == "IDLE"
    assert len(closed) == 1
    rec = closed[0]
    assert rec.exit_reason == "SL"
    assert rec.exit_price == pytest.approx(85.0)
    assert rec.net_pnl == pytest.approx(-150.0)  # 15 pts * qty 10
    assert rec.r_multiple == pytest.approx(-1.5)  # worse than -1R
    assert rec.mae_r == pytest.approx(-1.5)
    assert engine.summary()["Worst_MAE_R"] == pytest.approx(-1.5)


def test_gap_through_short_stop_fills_at_bar_open():
    cfg = CRTConfig(min_rr=1.0, tp_mode="static_tp1", zero_friction=True)
    closed = []
    engine = _pending_v1(cfg, closed, side="SHORT", sl=110.0, tp1=80.0, tp2=50.0)
    _enter_v1(engine)

    engine.step(Bar(60, 115.0, 116.0, 114.0, 115.0, 10.0), AggregatorStepResult())
    assert len(closed) == 1
    assert closed[0].exit_reason == "SL"
    assert closed[0].exit_price == pytest.approx(115.0)
    assert closed[0].net_pnl == pytest.approx(-150.0)
    assert closed[0].r_multiple == pytest.approx(-1.5)
    assert closed[0].mae_r == pytest.approx(-1.5)


def test_non_gap_stop_still_fills_at_sl_price():
    cfg = CRTConfig(min_rr=1.0, tp_mode="static_tp1", zero_friction=True)
    closed = []
    engine = _pending_v1(cfg, closed)
    _enter_v1(engine)

    # Opens at 95 (above SL 90), trades down through the stop: fill at 90.
    engine.step(Bar(60, 95.0, 96.0, 89.0, 92.0, 10.0), AggregatorStepResult())
    assert len(closed) == 1
    assert closed[0].exit_price == pytest.approx(90.0)
    assert closed[0].net_pnl == pytest.approx(-100.0)
    assert closed[0].r_multiple == pytest.approx(-1.0)


def test_gap_through_breakeven_stop_after_partial():
    cfg = CRTConfig(min_rr=1.0, tp_mode="partial_50_be", zero_friction=True)
    closed = []
    engine = _pending_v1(cfg, closed)  # qty 10, TP1 120, BE stop 100
    _enter_v1(engine)

    engine.step(Bar(60, 100.0, 121.0, 99.0, 119.0, 10.0), AggregatorStepResult())
    assert engine.state == "IN_TRADE"
    assert engine._tp1_taken is True
    assert engine._active_sl == pytest.approx(100.0)

    # Gap open at 95 through the breakeven stop: remaining 5 exit at 95.
    engine.step(Bar(120, 95.0, 96.0, 94.0, 95.0, 10.0), AggregatorStepResult())
    assert len(closed) == 1
    rec = closed[0]
    assert rec.exit_reason == "BE"
    assert rec.exit_price == pytest.approx(95.0)
    # +20*5 (partial) - 5*5 (gap BE exit) = +75
    assert rec.net_pnl == pytest.approx(75.0)


# ---------------------------------------------------------------------------
# 2. Instrument specification layer
# ---------------------------------------------------------------------------

def test_instrument_registry_values_and_unknown_symbol():
    xau = get_instrument_spec("XAUUSD")
    assert (xau.multiplier, xau.tick_size, xau.lot_step, xau.min_qty) == (
        100.0, 0.01, 0.01, 0.01,
    )
    assert xau.tick_value == pytest.approx(1.0)

    nq = get_instrument_spec("nq")  # case-insensitive
    assert (nq.multiplier, nq.tick_size, nq.lot_step, nq.min_qty) == (
        20.0, 0.25, 1.0, 1.0,
    )
    assert nq.tick_value == pytest.approx(5.0)

    mnq = get_instrument_spec("MNQ")
    assert (mnq.multiplier, mnq.tick_size, mnq.lot_step, mnq.min_qty) == (
        2.0, 0.25, 1.0, 1.0,
    )

    generic = get_instrument_spec("GENERIC")
    assert (generic.multiplier, generic.tick_size, generic.lot_step, generic.min_qty) == (
        1.0, 0.0, 0.0, 0.0,
    )

    assert set(SUPPORTED_SYMBOLS) == {"XAUUSD", "NQ", "MNQ", "GENERIC"}
    with pytest.raises(ValueError, match="Unknown symbol.*XAUUSD"):
        get_instrument_spec("NAS100")
    with pytest.raises(ValueError, match="Unknown symbol"):
        CRTConfig(symbol="US100")


def test_config_symbol_normalization_and_summary_fields():
    cfg = CRTConfig(symbol=" xauusd ")
    assert cfg.symbol == "XAUUSD"
    summary = StreamingCRTState(cfg).summary()
    assert summary["Symbol"] == "XAUUSD"
    assert summary["Contract_Multiplier"] == 100.0
    assert summary["Tick_Size"] == 0.01
    assert summary["Lot_Step"] == 0.01
    assert summary["Min_Qty"] == 0.01
    assert summary["Rejected_Min_Qty"] == 0


def test_xauusd_sizing_and_dollar_pnl_use_multiplier():
    cfg = CRTConfig(
        symbol="XAUUSD", min_rr=1.0, tp_mode="static_tp1", zero_friction=True,
        risk_per_trade_usd=100.0,
    )
    closed = []
    engine = _pending_v1(cfg, closed, sl=1990.0, tp1=2030.0, tp2=2060.0)
    _enter_v1(engine, entry=2000.0)
    # qty = 100 / (10 pts * 100 $/pt) = 0.10 lots; notional 0.1*2000*100.
    assert engine._initial_qty == pytest.approx(0.10)
    assert engine._entry_notional == pytest.approx(20000.0)
    assert engine._active_risk_usd == pytest.approx(100.0)

    engine.step(Bar(60, 2000.0, 2031.0, 2000.0, 2030.0, 10.0), AggregatorStepResult())
    assert len(closed) == 1
    assert closed[0].qty == pytest.approx(0.10)
    assert closed[0].net_pnl == pytest.approx(300.0)  # 30 pts * 0.1 * 100
    assert closed[0].r_multiple == pytest.approx(3.0)


def test_xauusd_lot_step_flooring_and_honest_risk():
    cfg = CRTConfig(
        symbol="XAUUSD", min_rr=1.0, tp_mode="static_tp1", zero_friction=True,
        risk_per_trade_usd=100.0,
    )
    closed = []
    # sl_dist 3 pts: raw qty = 100/300 = 0.333..., floored to 0.33 lots.
    engine = _pending_v1(cfg, closed, sl=1997.0, tp1=2009.0, tp2=2018.0)
    _enter_v1(engine, entry=2000.0)
    assert engine._initial_qty == pytest.approx(0.33)
    assert engine._active_risk_usd == pytest.approx(99.0)  # 0.33*3*100

    engine.step(Bar(60, 2000.0, 2010.0, 2000.0, 2009.0, 10.0), AggregatorStepResult())
    assert closed[0].net_pnl == pytest.approx(297.0)  # 9 * 0.33 * 100
    assert closed[0].r_multiple == pytest.approx(3.0)  # 297 / 99 actual risk


def test_nq_one_contract_sizing_and_pnl():
    cfg = CRTConfig(
        symbol="NQ", min_rr=1.0, tp_mode="static_tp1", zero_friction=True,
        risk_per_trade_usd=100.0,
    )
    closed = []
    # sl_dist 5 pts: qty = 100 / (5 * 20) = 1 contract exactly.
    engine = _pending_v1(cfg, closed, sl=14995.0, tp1=15015.0, tp2=15030.0)
    _enter_v1(engine, entry=15000.0)
    assert engine._initial_qty == pytest.approx(1.0)
    assert engine._entry_notional == pytest.approx(300000.0)  # 1*15000*20

    engine.step(Bar(60, 15000.0, 15016.0, 15000.0, 15015.0, 10.0), AggregatorStepResult())
    assert closed[0].net_pnl == pytest.approx(300.0)  # 15 pts * 1 * 20
    assert closed[0].r_multiple == pytest.approx(3.0)


def test_nq_min_qty_rejection_is_counted_and_no_trade():
    cfg = CRTConfig(
        symbol="NQ", min_rr=1.0, tp_mode="static_tp1", zero_friction=True,
        risk_per_trade_usd=100.0,
    )
    closed = []
    # sl_dist 10 pts: raw qty = 100/(10*20) = 0.5 -> floored to 0 < min 1.
    engine = _pending_v1(cfg, closed, sl=14990.0, tp1=15030.0, tp2=15060.0)
    engine.step(
        Bar(0, 15000.0, 15000.0, 15000.0, 15000.0, 10.0),
        AggregatorStepResult(new_5m_opened=True),
    )
    assert engine.state == "IDLE"
    assert len(closed) == 0
    assert engine.summary()["Trades"] == 0
    assert engine.summary()["Rejected_Min_Qty"] == 1


def test_leverage_clamp_uses_multiplier():
    cfg = CRTConfig(
        symbol="XAUUSD", min_rr=1.0, tp_mode="static_tp1", zero_friction=True,
        risk_per_trade_usd=100.0, initial_equity=10000.0, max_leverage=10.0,
    )
    closed = []
    # sl_dist 0.10: raw qty = 100/(0.1*100) = 10 lots.
    # max_qty = 10000*10 / (2000*100) = 0.5 lots.
    engine = _pending_v1(cfg, closed, sl=1999.90, tp1=2000.30, tp2=2000.60)
    _enter_v1(engine, entry=2000.0)
    assert engine._initial_qty == pytest.approx(0.5)
    assert engine.summary()["Clamped_Max_Leverage"] == 1
    assert engine._active_risk_usd == pytest.approx(5.0)  # 0.5*0.1*100
    assert engine._entry_notional == pytest.approx(100000.0)


def test_tick_quantization_long_and_short():
    cfg = CRTConfig(
        symbol="NQ", min_rr=1.0, tp_mode="static_tp1", zero_friction=True,
        risk_per_trade_usd=1000.0,
    )
    closed = []
    # LONG: SL 14990.10 floors to 14990.00; TP1 15030.30 -> 15030.25;
    # TP2 15060.60 -> 15060.50 (tick 0.25, TP toward entry).
    engine = _pending_v1(cfg, closed, sl=14990.10, tp1=15030.30, tp2=15060.60)
    _enter_v1(engine, entry=15000.0)
    assert engine._sl == pytest.approx(14990.0)
    assert engine._tp1 == pytest.approx(15030.25)
    assert engine._tp2 == pytest.approx(15060.50)
    assert engine._initial_qty == pytest.approx(5.0)  # 1000/(10*20)

    # SHORT mirror: SL ceils away, TPs ceil toward entry.
    engine_s = _pending_v1(
        cfg, [], side="SHORT", sl=15009.90, tp1=14969.70, tp2=14939.40
    )
    _enter_v1(engine_s, entry=15000.0)
    assert engine_s._sl == pytest.approx(15010.0)
    assert engine_s._tp1 == pytest.approx(14969.75)
    assert engine_s._tp2 == pytest.approx(14939.50)


def test_tick_quantization_geometry_break_rejected():
    cfg = CRTConfig(
        symbol="NQ", min_rr=0.0, tp_mode="static_tp1", zero_friction=True,
        risk_per_trade_usd=1000.0,
    )
    closed = []
    # TP1 15000.10 quantizes down to the 15000.00 entry: geometry broken.
    engine = _pending_v1(cfg, closed, sl=14990.0, tp1=15000.10, tp2=15030.0)
    engine.step(
        Bar(0, 15000.0, 15000.0, 15000.0, 15000.0, 10.0),
        AggregatorStepResult(new_5m_opened=True),
    )
    assert engine.state == "IDLE"
    assert len(closed) == 0
    assert engine.rejected_rr_count == 1


def test_nq_single_contract_tp1_closes_full_position():
    cfg = CRTConfig(
        symbol="NQ", min_rr=1.0, tp_mode="partial_50_be", zero_friction=True,
        risk_per_trade_usd=100.0,
    )
    closed = []
    engine = _pending_v1(cfg, closed, sl=14995.0, tp1=15015.0, tp2=15030.0)
    _enter_v1(engine, entry=15000.0)
    assert engine._initial_qty == pytest.approx(1.0)

    # Half of 1 contract is not tradable: TP1 closes the full position.
    engine.step(Bar(60, 15000.0, 15016.0, 15000.0, 15015.0, 10.0), AggregatorStepResult())
    assert engine.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "TP1"
    assert closed[0].tp1_hit is True
    assert closed[0].net_pnl == pytest.approx(300.0)


def test_xauusd_partial_qty_floored_to_lot_step():
    cfg = CRTConfig(
        symbol="XAUUSD", min_rr=1.0, tp_mode="partial_50_be", zero_friction=True,
        risk_per_trade_usd=30.0,
    )
    closed = []
    # qty = 30/(10*100) = 0.03; partial floor(0.015) = 0.01, remaining 0.02.
    engine = _pending_v1(cfg, closed, sl=1990.0, tp1=2030.0, tp2=2060.0)
    _enter_v1(engine, entry=2000.0)
    assert engine._initial_qty == pytest.approx(0.03)
    engine.step(Bar(60, 2000.0, 2031.0, 2000.0, 2030.0, 10.0), AggregatorStepResult())
    assert engine.state == "IN_TRADE"
    assert engine._tp1_taken is True
    assert engine._remaining_qty == pytest.approx(0.02)


def test_generic_legacy_math_unchanged():
    cfg = CRTConfig(min_rr=1.0, tp_mode="static_tp1", zero_friction=True)
    assert cfg.symbol == "GENERIC"
    closed = []
    engine = _pending_v1(cfg, closed)
    _enter_v1(engine)
    assert engine._initial_qty == pytest.approx(10.0)  # $1/point legacy
    engine.step(Bar(60, 100.0, 121.0, 100.0, 120.0, 10.0), AggregatorStepResult())
    assert closed[0].net_pnl == pytest.approx(200.0)
    summary = engine.summary()
    assert summary["Contract_Multiplier"] == 1.0
    assert summary["Tick_Size"] == 0.0
    assert summary["Rejected_Min_Qty"] == 0


# ---------------------------------------------------------------------------
# 3. Entry-bar evaluation consistency
# ---------------------------------------------------------------------------

def _pending_ltf(cfg, closed):
    engine = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    engine.state = "PENDING_LTF_OPEN"
    engine._pending_side = "LONG"
    engine._pending_sl = 90.0
    engine._pending_tp1 = 120.0
    engine._pending_tp2 = 150.0
    engine._ltf_c2_extreme = 80.0
    return engine


def test_ltf_mss_entry_bar_tp_credited_when_sl_untouched():
    cfg = CRTConfig(
        crt_model="v2_3candle", entry_mode="ltf_mss", min_rr=1.0,
        tp_mode="partial_50_be", zero_friction=True,
    )
    closed = []
    engine = _pending_ltf(cfg, closed)
    # Open fill at 100; bar reaches TP1 120 without touching SL 90.
    engine.step(Bar(0, 100.0, 121.0, 99.0, 119.0, 10.0), AggregatorStepResult())
    assert engine.state == "IN_TRADE"
    assert engine._tp1_taken is True
    assert engine._active_sl == pytest.approx(100.0)
    assert len(closed) == 0


def test_ltf_mss_entry_bar_sl_wins_when_both_touched():
    cfg = CRTConfig(
        crt_model="v2_3candle", entry_mode="ltf_mss", min_rr=1.0,
        tp_mode="partial_50_be", zero_friction=True,
    )
    closed = []
    engine = _pending_ltf(cfg, closed)
    engine.step(Bar(0, 100.0, 121.0, 89.0, 110.0, 10.0), AggregatorStepResult())
    assert engine.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "SL"
    assert closed[0].exit_price == pytest.approx(90.0)
    assert closed[0].tp1_hit is False


def test_v1_market_entry_bar_full_resolution():
    cfg = CRTConfig(min_rr=1.0, tp_mode="partial_50_be", zero_friction=True)
    closed = []
    engine = _pending_v1(cfg, closed)
    # Market fill at open 100; TP1 touched same bar, SL untouched.
    engine.step(
        Bar(0, 100.0, 121.0, 99.0, 119.0, 10.0),
        AggregatorStepResult(new_5m_opened=True),
    )
    assert engine.state == "IN_TRADE"
    assert engine._tp1_taken is True


def _waiting_limit_v2(cfg, closed, side="LONG", limit=90.0, sl=80.0, tp1=150.0, tp2=200.0):
    engine = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    engine.state = "WAITING_LIMIT"
    engine.limit_price = limit
    engine._pending_side = side
    engine._pending_sl = sl
    engine._pending_tp1 = tp1
    engine._pending_tp2 = tp2
    engine._planned_rr = 6.0
    return engine


def test_wick_oez_fill_bar_both_touched_fills_then_stops_at_sl():
    cfg = CRTConfig(
        crt_model="v2_3candle", entry_mode="wick_oez", min_rr=1.0,
        tp_mode="static_tp1", zero_friction=True,
    )
    closed = []
    engine = _waiting_limit_v2(cfg, closed)
    # Bar touches limit 90, SL 80, and TP1 150: fill at 90, stop at 80,
    # TP never credited. Exit is the SL price, not the bar open (105).
    engine.step(Bar(0, 105.0, 160.0, 79.0, 95.0, 10.0), AggregatorStepResult())
    assert engine.state == "IDLE"
    assert len(closed) == 1
    rec = closed[0]
    assert rec.entry_price == pytest.approx(90.0)
    assert rec.exit_price == pytest.approx(80.0)
    assert rec.exit_reason == "SL"
    assert rec.net_pnl == pytest.approx(-100.0)  # qty 10 * -10 pts
    assert rec.mae_r == pytest.approx(-1.0)


def test_wick_oez_fill_bar_tp_not_credited():
    cfg = CRTConfig(
        crt_model="v2_3candle", entry_mode="wick_oez", min_rr=1.0,
        tp_mode="partial_50_be", zero_friction=True,
    )
    closed = []
    engine = _waiting_limit_v2(cfg, closed)
    # Limit 90 touched, SL 80 untouched, TP1 150 printed same bar.
    engine.step(Bar(0, 105.0, 160.0, 89.0, 155.0, 10.0), AggregatorStepResult())
    assert engine.state == "IN_TRADE"
    assert engine._entry_price == pytest.approx(90.0)
    assert engine._tp1_taken is False
    assert len(closed) == 0


def test_limit_cancel_when_sl_touched_without_limit_fill():
    # With normal geometry (SL beyond limit) any bar reaching the SL
    # necessarily crosses the limit, so this branch is a guard; seed it
    # directly to pin the cancel behavior.
    cfg = CRTConfig(
        crt_model="v2_3candle", entry_mode="wick_oez", min_rr=1.0,
        zero_friction=True,
    )
    closed = []
    engine = _waiting_limit_v2(cfg, closed, limit=80.0, sl=90.0)
    engine.step(Bar(0, 100.0, 101.0, 85.0, 95.0, 10.0), AggregatorStepResult())
    assert engine.state == "IDLE"
    assert len(closed) == 0
    assert engine.summary()["Trades"] == 0


def test_retrace_50_fill_bar_sl_only_evaluation():
    cfg = CRTConfig(
        entry_mode="retrace_50", min_rr=1.0, tp_mode="partial_50_be",
        zero_friction=True,
    )
    closed = []
    engine = StreamingCRTState(cfg, on_trade_close=closed.append)
    engine.state = "WAITING_LIMIT"
    engine.purge_extreme = 95.0
    engine.limit_price = 115.0
    engine._pending_side = "LONG"
    engine._pending_sl = 95.0
    engine._pending_tp1 = 150.0
    engine._pending_tp2 = 200.0

    # Limit 115, SL 95, TP1 150 all touched: fill 115, stop 95, no TP.
    engine.step(Bar(0, 120.0, 160.0, 94.0, 130.0, 10.0), AggregatorStepResult())
    assert engine.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].entry_price == pytest.approx(115.0)
    assert closed[0].exit_price == pytest.approx(95.0)
    assert closed[0].exit_reason == "SL"
    assert closed[0].net_pnl == pytest.approx(-100.0)  # qty 5 * -20 pts


# ---------------------------------------------------------------------------
# CLI / run_backtest wiring
# ---------------------------------------------------------------------------

def test_invalid_symbol_fails_before_trades_file_truncation(tmp_path):
    trades_out = tmp_path / "trades.csv"
    trades_out.write_text("sentinel\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown symbol"):
        run_backtest(
            data=str(tmp_path / "missing.parquet"),
            symbol="NAS100",
            trades_out=str(trades_out),
            summary_out=str(tmp_path / "summary.csv"),
            show_ui=False,
        )
    assert trades_out.read_text(encoding="utf-8") == "sentinel\n"


def test_run_backtest_symbol_reflected_in_outputs(tmp_path):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 120
    base_ts = 1704067200
    tbl = pa.Table.from_arrays(
        [
            pa.array(np.array([base_ts + i * 60 for i in range(n)], dtype=np.int64)),
            pa.array(np.full(n, 2000.0)),
            pa.array(np.full(n, 2001.0)),
            pa.array(np.full(n, 1999.0)),
            pa.array(np.full(n, 2000.0)),
            pa.array(np.full(n, 10.0)),
        ],
        names=["timestamp", "open", "high", "low", "close", "volume"],
    )
    parquet_path = str(tmp_path / "xau_m1.parquet")
    pq.write_table(tbl, parquet_path)

    trades_out = str(tmp_path / "trades.csv")
    summary_out = str(tmp_path / "summary.csv")
    result = run_backtest(
        data=parquet_path,
        symbol="xauusd",  # normalized to XAUUSD
        trades_out=trades_out,
        summary_out=summary_out,
        show_ui=False,
    )
    assert result["Symbol"] == "XAUUSD"
    assert result["Contract_Multiplier"] == 100.0
    assert result["Tick_Size"] == 0.01
    assert result["Lot_Step"] == 0.01
    assert result["Min_Qty"] == 0.01
    assert result["Rejected_Min_Qty"] == 0

    with open(trades_out, encoding="utf-8") as f:
        assert "Qty" in next(csv.reader(f))
    with open(summary_out, encoding="utf-8") as f:
        headers = next(csv.reader(f))
    for col in ("Contract_Multiplier", "Tick_Size", "Lot_Step", "Min_Qty", "Rejected_Min_Qty"):
        assert col in headers
