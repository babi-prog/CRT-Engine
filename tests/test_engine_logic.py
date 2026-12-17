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
    assert closed[0].gross_pnl > 0  # profitable because first 50% captured +15 pts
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
    # Under zero friction: Gross PnL strictly equals Net PnL
    assert summary["Gross_PnL"] == summary["Net_PnL"]
    assert summary["Gross_PnL"] > 0

    # Exact Max_Breakeven_Fee_bps
    # Entry: 10 * 100 = 1000
    # Exit1: 5 * 120 = 600
    # Exit2: 5 * 150 = 750
    # Total roundtrip notional = 1000 + 600 + 750 = 2350
    # Gross PnL = 5*(120-100) + 5*(150-100) = 100 + 250 = 350
    # Max_Breakeven_Fee_bps = (350 / 2350) * 10000 = 1489.3617...
    expected_bps = (350.0 / 2350.0) * 10000.0
    assert summary["Max_Breakeven_Fee_bps"] == pytest.approx(expected_bps, rel=1e-5)


def test_retrace_50_short_and_long_limit_fill_and_config_validation():
    with pytest.raises(ValueError):
        CRTConfig(entry_mode="invalid_mode")

    # (a) SHORT & LONG 50% limit math, WAITING_LIMIT transition, 1m fill at exact limit_price
    cfg = CRTConfig(min_rr=1.0, zero_friction=True, entry_mode="retrace_50")
    closed_trades = []
    engine = StreamingCRTState(cfg, on_trade_close=closed_trades.append)
    htf = HTFLevels(p4h_high=200.0, p4h_low=100.0, p4h_eq=150.0, p4h_open_ts=0)

    # SHORT setup: swing low at 170.0
    engine.step(Bar(0, 172.0, 175.0, 171.0, 174.0, 10.0), AggregatorStepResult(closed_5m=Bar(0, 172.0, 175.0, 171.0, 174.0, 10.0), htf_levels=htf))
    engine.step(Bar(300, 174.0, 176.0, 170.0, 173.0, 10.0), AggregatorStepResult(closed_5m=Bar(300, 174.0, 176.0, 170.0, 173.0, 10.0), htf_levels=htf))
    engine.step(Bar(600, 173.0, 178.0, 172.0, 177.0, 10.0), AggregatorStepResult(closed_5m=Bar(600, 173.0, 178.0, 172.0, 177.0, 10.0), htf_levels=htf))

    # Sweep 4H high -> sweep_extreme = 205.0
    m5_sweep = Bar(900, 180.0, 205.0, 178.0, 202.0, 50.0)
    engine.step(m5_sweep, AggregatorStepResult(closed_5m=m5_sweep, htf_levels=htf))
    assert engine.state == "SWEPT_BEAR"

    # MSS down -> disp_high=205.0, disp_low=165.0 -> limit_price=185.0
    m5_mss = Bar(1200, 185.0, 186.0, 165.0, 166.0, 50.0)
    # First 1m bar of the next bucket stays below limit_price -> WAITING_LIMIT
    engine.step(Bar(1500, 170.0, 184.0, 168.0, 180.0, 5.0), AggregatorStepResult(closed_5m=m5_mss, new_5m_opened=True, htf_levels=htf))
    assert engine.state == "WAITING_LIMIT"
    assert engine.limit_price == pytest.approx(185.0)

    # 1m bar touches limit_price=185.0 (even if low crosses 150.0, TP not credited on fill bar)
    engine.step(Bar(1560, 180.0, 186.0, 149.0, 152.0, 5.0), AggregatorStepResult(htf_levels=htf))
    assert engine.state == "IN_TRADE"
    assert engine._side == "SHORT"
    assert engine._entry_price == pytest.approx(185.0)
    assert engine._sl == pytest.approx(205.0)
    assert engine._tp1 == pytest.approx(150.0)
    assert engine._tp2 == pytest.approx(100.0)
    assert engine._initial_qty == pytest.approx(100.0 / 20.0)
    assert engine._tp1_taken is False

    # Next 1m bar credits TP1 (150.0), then TP2 (100.0)
    engine.step(Bar(1620, 155.0, 156.0, 149.0, 151.0, 5.0), AggregatorStepResult(htf_levels=htf))
    assert engine._tp1_taken is True
    engine.step(Bar(1680, 151.0, 152.0, 99.0, 101.0, 5.0), AggregatorStepResult(htf_levels=htf))
    assert engine.state == "IDLE"
    assert len(closed_trades) == 1
    assert closed_trades[-1].entry_price == pytest.approx(185.0)
    assert closed_trades[-1].exit_reason == "TP2"

    # LONG setup: swing high at 130.0
    engine.step(Bar(1800, 125.0, 128.0, 124.0, 127.0, 10.0), AggregatorStepResult(closed_5m=Bar(1800, 125.0, 128.0, 124.0, 127.0, 10.0), htf_levels=htf))
    engine.step(Bar(2100, 127.0, 130.0, 126.0, 128.0, 10.0), AggregatorStepResult(closed_5m=Bar(2100, 127.0, 130.0, 126.0, 128.0, 10.0), htf_levels=htf))
    engine.step(Bar(2400, 128.0, 129.0, 125.0, 126.0, 10.0), AggregatorStepResult(closed_5m=Bar(2400, 128.0, 129.0, 125.0, 126.0, 10.0), htf_levels=htf))

    # Sweep 4H low -> sweep_extreme = 95.0
    m5_bull_sweep = Bar(2700, 110.0, 112.0, 95.0, 98.0, 50.0)
    engine.step(m5_bull_sweep, AggregatorStepResult(closed_5m=m5_bull_sweep, htf_levels=htf))
    assert engine.state == "SWEPT_BULL"

    # MSS up -> disp_low=95.0, disp_high=135.0 -> limit_price=115.0
    m5_bull_mss = Bar(3000, 105.0, 135.0, 104.0, 134.0, 50.0)
    # First 1m bar of the next bucket stays above limit_price -> WAITING_LIMIT
    engine.step(Bar(3300, 125.0, 128.0, 120.0, 126.0, 5.0), AggregatorStepResult(closed_5m=m5_bull_mss, new_5m_opened=True, htf_levels=htf))
    assert engine.state == "WAITING_LIMIT"
    assert engine.limit_price == pytest.approx(115.0)

    # 1m bar touches limit_price=115.0 (high above 150 does not credit TP on fill bar)
    engine.step(Bar(3360, 125.0, 160.0, 114.0, 130.0, 5.0), AggregatorStepResult(htf_levels=htf))
    assert engine.state == "IN_TRADE"
    assert engine._side == "LONG"
    assert engine._entry_price == pytest.approx(115.0)
    assert engine._sl == pytest.approx(95.0)
    assert engine._tp1 == pytest.approx(150.0)
    assert engine._tp2 == pytest.approx(200.0)
    assert engine._tp1_taken is False

    # RR rejection gate on retrace_50 limit price (min_rr=5.0 rejects 3.0R setup)
    cfg_hi = CRTConfig(min_rr=5.0, zero_friction=True, entry_mode="retrace_50")
    eng_rr = StreamingCRTState(cfg_hi)
    eng_rr.step(Bar(0, 172.0, 175.0, 171.0, 174.0, 10.0), AggregatorStepResult(closed_5m=Bar(0, 172.0, 175.0, 171.0, 174.0, 10.0), htf_levels=htf))
    eng_rr.step(Bar(300, 174.0, 176.0, 170.0, 173.0, 10.0), AggregatorStepResult(closed_5m=Bar(300, 174.0, 176.0, 170.0, 173.0, 10.0), htf_levels=htf))
    eng_rr.step(Bar(600, 173.0, 178.0, 172.0, 177.0, 10.0), AggregatorStepResult(closed_5m=Bar(600, 173.0, 178.0, 172.0, 177.0, 10.0), htf_levels=htf))
    eng_rr.step(m5_sweep, AggregatorStepResult(closed_5m=m5_sweep, htf_levels=htf))
    eng_rr.step(m5_mss, AggregatorStepResult(closed_5m=m5_mss, htf_levels=htf))
    assert eng_rr.state == "IDLE"
    assert eng_rr.rejected_rr_count == 1


def test_retrace_50_expires_on_4h_rollover():
    cfg = CRTConfig(min_rr=1.0, zero_friction=True, entry_mode="retrace_50")
    engine = StreamingCRTState(cfg)
    htf = HTFLevels(p4h_high=200.0, p4h_low=100.0, p4h_eq=150.0, p4h_open_ts=0)

    engine.state = "WAITING_LIMIT"
    engine.purge_extreme = 205.0
    engine.limit_price = 185.0
    engine._pending_side = "SHORT"
    engine._pending_sl = 205.0
    engine._pending_tp1 = 150.0
    engine._pending_tp2 = 100.0

    # Even if m1_bar crosses limit_price, 4H rollover expires limit first
    new_htf = HTFLevels(p4h_high=210.0, p4h_low=140.0, p4h_eq=175.0, p4h_open_ts=14400)
    engine.step(
        Bar(14400, 180.0, 190.0, 179.0, 188.0, 5.0),
        AggregatorStepResult(new_4h_opened=True, new_5m_opened=True, htf_levels=new_htf),
    )
    assert engine.state == "IDLE"
    assert engine.limit_price == 0.0
    assert engine.purge_extreme is None
    assert engine._pending_side is None
    assert engine.summary()["Trades"] == 0


def test_retrace_50_fill_then_sl_on_sweep_extreme_break():
    cfg = CRTConfig(min_rr=1.0, zero_friction=True, entry_mode="retrace_50")
    htf = HTFLevels(p4h_high=200.0, p4h_low=100.0, p4h_eq=150.0, p4h_open_ts=0)

    # Batch B entry-bar rule: the bar touches both limit (185) and the
    # sweep extreme/SL (205), so it fills then stops out at the SL price
    # (previously the setup was cancelled with no trade).
    closed_short = []
    eng_short = StreamingCRTState(cfg, on_trade_close=closed_short.append)
    eng_short.state = "WAITING_LIMIT"
    eng_short.purge_extreme = 205.0
    eng_short.limit_price = 185.0
    eng_short._pending_side = "SHORT"
    eng_short._pending_sl = 205.0
    eng_short._pending_tp1 = 150.0
    eng_short._pending_tp2 = 100.0

    eng_short.step(Bar(1500, 180.0, 205.0, 179.0, 190.0, 5.0), AggregatorStepResult(htf_levels=htf))
    assert eng_short.state == "IDLE"
    assert eng_short.limit_price == 0.0
    assert eng_short.purge_extreme is None
    assert eng_short._pending_side is None
    assert eng_short.summary()["Trades"] == 1
    assert closed_short[0].exit_reason == "SL"
    assert closed_short[0].entry_price == pytest.approx(185.0)
    assert closed_short[0].exit_price == pytest.approx(205.0)

    # LONG mirror: limit (115) and sweep extreme/SL (95) both touched
    closed_long = []
    eng_long = StreamingCRTState(cfg, on_trade_close=closed_long.append)
    eng_long.state = "WAITING_LIMIT"
    eng_long.purge_extreme = 95.0
    eng_long.limit_price = 115.0
    eng_long._pending_side = "LONG"
    eng_long._pending_sl = 95.0
    eng_long._pending_tp1 = 150.0
    eng_long._pending_tp2 = 200.0

    eng_long.step(Bar(1500, 120.0, 121.0, 94.0, 100.0, 5.0), AggregatorStepResult(htf_levels=htf))
    assert eng_long.state == "IDLE"
    assert eng_long.limit_price == 0.0
    assert eng_long.purge_extreme is None
    assert eng_long._pending_side is None
    assert eng_long.summary()["Trades"] == 1
    assert closed_long[0].exit_reason == "SL"
    assert closed_long[0].entry_price == pytest.approx(115.0)
    assert closed_long[0].exit_price == pytest.approx(95.0)


def test_cli_entry_mode_parsing_and_forwarding(monkeypatch, tmp_path):
    import backtest

    captured = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(backtest, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(sys, "argv", ["backtest.py", "--data", "dummy.parquet"])
    backtest.main()
    assert captured["entry_mode"] == "market"

    captured.clear()
    monkeypatch.setattr(
        sys, "argv", ["backtest.py", "--data", "dummy.parquet", "--entry-mode", "retrace_50"]
    )
    backtest.main()
    assert captured["entry_mode"] == "retrace_50"

    # Invalid CLI choice fails argparse
    monkeypatch.setattr(
        sys, "argv", ["backtest.py", "--data", "dummy.parquet", "--entry-mode", "bad"]
    )
    with pytest.raises(SystemExit):
        backtest.main()

    # Verify run_backtest forwards entry_mode into CRTConfig
    monkeypatch.undo()
    seen_cfgs = []
    real_engine_factory = backtest.create_crt_engine

    def capture_engine(cfg, on_trade_close=None):
        seen_cfgs.append(cfg)
        return real_engine_factory(cfg, on_trade_close=on_trade_close)

    monkeypatch.setattr(backtest, "stream_m1_parquet", lambda path, batch_size=32768: iter(()))
    monkeypatch.setattr(backtest, "create_crt_engine", capture_engine)
    backtest.run_backtest(
        data="dummy.parquet",
        entry_mode="retrace_50",
        trades_out=str(tmp_path / "trades.csv"),
        summary_out=str(tmp_path / "summary.csv"),
        show_ui=False,
    )
    assert len(seen_cfgs) == 1
    assert seen_cfgs[0].entry_mode == "retrace_50"
