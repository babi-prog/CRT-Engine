
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.aggregator import Bar, HTFLevels, AggregatorStepResult
from core.engine import (
    CRTConfig,
    CausalFractalTracker,
    StreamingCRTState,
    ClosedTradeRecord,
)


def test_causal_fractal_tracker_non_lookahead():
    # 3-bar tracker
    t3 = CausalFractalTracker(fractal_bars=3)
    b0 = Bar(0, 100.0, 102.0, 95.0, 101.0, 10.0)
    b1 = Bar(300, 101.0, 115.0, 85.0, 105.0, 20.0)
    b2 = Bar(600, 105.0, 108.0, 92.0, 100.0, 15.0)

    t3.update(b0)
    assert t3.last_swing_high is None
    assert t3.last_swing_low is None

    t3.update(b1)
    assert t3.last_swing_high is None
    assert t3.last_swing_low is None

    # Only after b2 closes is b1 confirmed
    t3.update(b2)
    assert t3.last_swing_high == 115.0
    assert t3.last_swing_low == 85.0

    # 5-bar tracker
    t5 = CausalFractalTracker(fractal_bars=5)
    bars5 = [
        Bar(0, 100.0, 105.0, 95.0, 102.0, 10.0),
        Bar(300, 102.0, 108.0, 93.0, 104.0, 10.0),
        Bar(600, 104.0, 125.0, 80.0, 110.0, 10.0),  # center
        Bar(900, 110.0, 112.0, 90.0, 105.0, 10.0),
        Bar(1200, 105.0, 107.0, 91.0, 100.0, 10.0),
    ]
    for b in bars5[:4]:
        t5.update(b)
        assert t5.last_swing_high is None
        assert t5.last_swing_low is None
    t5.update(bars5[4])
    assert t5.last_swing_high == 125.0
    assert t5.last_swing_low == 80.0


def test_full_crt_lifecycle_long_and_short():
    cfg = CRTConfig(min_rr=1.0, zero_friction=True)
    closed_trades = []
    engine = StreamingCRTState(cfg, on_trade_close=closed_trades.append)

    # 1. SHORT lifecycle
    htf = HTFLevels(p4h_high=200.0, p4h_low=100.0, p4h_eq=150.0, p4h_open_ts=0)

    # Establish swing low at 170
    engine.step(Bar(0, 172.0, 175.0, 171.0, 174.0, 10.0), AggregatorStepResult(closed_5m=Bar(0, 172.0, 175.0, 171.0, 174.0, 10.0), htf_levels=htf))
    engine.step(Bar(300, 174.0, 176.0, 170.0, 173.0, 10.0), AggregatorStepResult(closed_5m=Bar(300, 174.0, 176.0, 170.0, 173.0, 10.0), htf_levels=htf))
    engine.step(Bar(600, 173.0, 178.0, 172.0, 177.0, 10.0), AggregatorStepResult(closed_5m=Bar(600, 173.0, 178.0, 172.0, 177.0, 10.0), htf_levels=htf))
    assert engine.fractal_tracker.last_swing_low == 170.0
    assert engine.state == "IDLE"

    # Sweep 4H high (200.0) -> high = 205.0
    m5_sweep = Bar(900, 180.0, 205.0, 178.0, 202.0, 50.0)
    engine.step(m5_sweep, AggregatorStepResult(closed_5m=m5_sweep, htf_levels=htf))
    assert engine.state == "SWEPT_BEAR"
    assert engine.purge_extreme == 205.0

    # MSS: displacement down breaking swing low 170, closing inside range at 165
    m5_mss = Bar(1200, 185.0, 186.0, 164.0, 165.0, 50.0)
    engine.step(m5_mss, AggregatorStepResult(closed_5m=m5_mss, htf_levels=htf))
    assert engine.state == "PENDING_ENTRY"

    # Next 5m opens: incoming M1 open = 165.0 -> Fills SHORT
    m1_entry = Bar(1500, 165.0, 166.0, 164.0, 165.0, 5.0)
    engine.step(m1_entry, AggregatorStepResult(new_5m_opened=True, htf_levels=htf))
    assert engine.state == "IN_TRADE"
    assert engine._side == "SHORT"
    assert engine._entry_price == 165.0

    # Hit TP1 (150.0) -> partial 50% closed, stop moved to entry 165.0
    m1_tp1 = Bar(1560, 164.0, 165.0, 149.0, 151.0, 5.0)
    engine.step(m1_tp1, AggregatorStepResult(htf_levels=htf))
    assert engine.state == "IN_TRADE"
    assert engine._tp1_taken is True
    assert engine._active_sl == 165.0

    # Hit TP2 (100.0) -> remaining 50% closed
    m1_tp2 = Bar(1620, 151.0, 152.0, 99.0, 102.0, 5.0)
    engine.step(m1_tp2, AggregatorStepResult(htf_levels=htf))
    assert engine.state == "IDLE"
    assert len(closed_trades) == 1
    assert closed_trades[-1].side == "SHORT"
    assert closed_trades[-1].exit_reason == "TP2"

    # 2. LONG lifecycle
    # Establish swing high at 130
    engine.step(Bar(1800, 125.0, 128.0, 124.0, 127.0, 10.0), AggregatorStepResult(closed_5m=Bar(1800, 125.0, 128.0, 124.0, 127.0, 10.0), htf_levels=htf))
    engine.step(Bar(2100, 127.0, 130.0, 126.0, 128.0, 10.0), AggregatorStepResult(closed_5m=Bar(2100, 127.0, 130.0, 126.0, 128.0, 10.0), htf_levels=htf))
    engine.step(Bar(2400, 128.0, 129.0, 125.0, 126.0, 10.0), AggregatorStepResult(closed_5m=Bar(2400, 128.0, 129.0, 125.0, 126.0, 10.0), htf_levels=htf))
    assert engine.fractal_tracker.last_swing_high == 130.0

    # Sweep 4H low (100.0) -> low = 95.0
    m5_bull_sweep = Bar(2700, 110.0, 112.0, 95.0, 98.0, 50.0)
    engine.step(m5_bull_sweep, AggregatorStepResult(closed_5m=m5_bull_sweep, htf_levels=htf))
    assert engine.state == "SWEPT_BULL"
    assert engine.purge_extreme == 95.0

    # MSS displacement up breaking 130 swing high, closing at 135
    m5_bull_mss = Bar(3000, 105.0, 136.0, 104.0, 135.0, 50.0)
    engine.step(m5_bull_mss, AggregatorStepResult(closed_5m=m5_bull_mss, htf_levels=htf))
    assert engine.state == "PENDING_ENTRY"

    # Fill on next 5m open at 135.0
    m1_bull_entry = Bar(3300, 135.0, 136.0, 134.0, 135.0, 5.0)
    engine.step(m1_bull_entry, AggregatorStepResult(new_5m_opened=True, htf_levels=htf))
    assert engine.state == "IN_TRADE"
    assert engine._side == "LONG"


def test_rr_filter_reject_vs_execute():
    htf = HTFLevels(p4h_high=200.0, p4h_low=100.0, p4h_eq=150.0, p4h_open_ts=0)

    # 1. Reject when R:R < 3.0 (e.g. 2.8R)
    cfg_reject = CRTConfig(min_rr=3.0, zero_friction=True)
    eng_reject = StreamingCRTState(cfg_reject)
    eng_reject.state = "PENDING_ENTRY"
    eng_reject._pending_side = "LONG"
    # Entry=120, SL=100 (dist=20). TP1=160 (dist=40, RR=2.0), TP2=192 (dist=72, RR=3.6) -> 0.5*2.0 + 0.5*3.6 = 2.8R
    eng_reject._pending_sl = 100.0
    eng_reject._pending_tp1 = 160.0
    eng_reject._pending_tp2 = 192.0

    m1_bar = Bar(300, 120.0, 121.0, 119.0, 120.0, 10.0)
    eng_reject.step(m1_bar, AggregatorStepResult(new_5m_opened=True, htf_levels=htf))
    assert eng_reject.state == "IDLE"
    assert eng_reject.rejected_rr_count == 1

    # 2. Execute when R:R >= 3.0 (e.g. 3.2R)
    cfg_exec = CRTConfig(min_rr=3.0, zero_friction=True)
    eng_exec = StreamingCRTState(cfg_exec)
    eng_exec.state = "PENDING_ENTRY"
    eng_exec._pending_side = "LONG"
    # Entry=120, SL=100 (dist=20). TP1=160 (dist=40, RR=2.0), TP2=208 (dist=88, RR=4.4) -> 0.5*2.0 + 0.5*4.4 = 3.2R
    eng_exec._pending_sl = 100.0
    eng_exec._pending_tp1 = 160.0
    eng_exec._pending_tp2 = 208.0

    eng_exec.step(m1_bar, AggregatorStepResult(new_5m_opened=True, htf_levels=htf))
    assert eng_exec.state == "IN_TRADE"
    assert eng_exec.rejected_rr_count == 0


def test_sl_first_intrabar_conflict():
    cfg = CRTConfig(min_rr=1.0, zero_friction=True)
    closed = []
    engine = StreamingCRTState(cfg, on_trade_close=closed.append)

    engine.state = "PENDING_ENTRY"
    engine._pending_side = "LONG"
    engine._pending_sl = 90.0
    engine._pending_tp1 = 120.0
    engine._pending_tp2 = 150.0

    # Entry at 100
    engine.step(Bar(0, 100.0, 101.0, 99.0, 100.0, 10.0), AggregatorStepResult(new_5m_opened=True))
    assert engine.state == "IN_TRADE"

    # Conflicting bar: low breaches SL (85 <= 90) and high breaches TP1 (125 >= 120)
    conflict_bar = Bar(60, 100.0, 125.0, 85.0, 110.0, 10.0)
    engine.step(conflict_bar, AggregatorStepResult())

    assert engine.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "SL"
    assert closed[0].gross_pnl < 0


def test_partial_50_be_tp1_and_breakeven_stop():
    cfg = CRTConfig(tp_mode="partial_50_be", min_rr=1.0, zero_friction=True)
    closed = []
    engine = StreamingCRTState(cfg, on_trade_close=closed.append)

    engine.state = "PENDING_ENTRY"
    engine._pending_side = "LONG"
    engine._pending_sl = 90.0
    engine._pending_tp1 = 115.0
    engine._pending_tp2 = 130.0

    # Enter at 100
    engine.step(Bar(0, 100.0, 101.0, 99.0, 100.0, 10.0), AggregatorStepResult(new_5m_opened=True))
    assert engine.state == "IN_TRADE"

    # Hit TP1 (115) on bar 1 -> 50% closed at 115, active_sl moved to 100
    engine.step(Bar(60, 100.0, 116.0, 98.0, 114.0, 10.0), AggregatorStepResult())
    assert engine.state == "IN_TRADE"
    assert engine._tp1_taken is True
    assert engine._active_sl == 100.0

    # Bar 2 drops to 99 -> hits breakeven stop at 100
    engine.step(Bar(120, 114.0, 115.0, 99.0, 101.0, 10.0), AggregatorStepResult())
    assert engine.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "BE"
    assert closed[0].gross_pnl > 0
    summary = engine.summary()
    assert summary["Trades"] == 1
    assert summary["Gross_PnL"] > 0


def test_zero_friction_and_max_breakeven_fee():
    cfg = CRTConfig(min_rr=1.0, zero_friction=True)
    engine = StreamingCRTState(cfg)

    engine.state = "PENDING_ENTRY"
    engine._pending_side = "LONG"
    engine._pending_sl = 90.0
    engine._pending_tp1 = 120.0
    engine._pending_tp2 = 150.0

    # Enter at 100 (qty = 100 / 10 = 10.0)
    engine.step(Bar(0, 100.0, 101.0, 99.0, 100.0, 10.0), AggregatorStepResult(new_5m_opened=True))
    # Hit TP1 on bar 1 (closes 5.0 qty at 120)
    engine.step(Bar(60, 100.0, 122.0, 98.0, 119.0, 10.0), AggregatorStepResult())
    # Hit TP2 on bar 2 (closes 5.0 qty at 150)
    engine.step(Bar(120, 119.0, 152.0, 118.0, 149.0, 10.0), AggregatorStepResult())

    summary = engine.summary()
    assert summary["Trades"] == 1
    assert summary["Gross_PnL"] == summary["Net_PnL"]
    assert summary["Gross_PnL"] > 0

    expected_bps = (350.0 / 2350.0) * 10000.0
    assert summary["Max_Breakeven_Fee_bps"] == pytest.approx(expected_bps, rel=1e-5)
