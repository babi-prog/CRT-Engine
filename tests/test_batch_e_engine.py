"""Batch E piece 3: v3_htf engine gate stack (spec sections 9+11).

Run: python -m pytest tests/test_batch_e_engine.py -q

Scenario (long): H4 range 1900-2100 (EQ 2000), PDL pool 1985 swept
by H1 C2 (low 1980, close 1996 back inside C1 1990-2005), bullish
H1 FVG [1990, 1993] limit entry at near edge 1993, anchored stop
1980 - 0.6 buffer = 1979.4, TP1 = EQ 2000, TP2 = PDH pool 2025.
"""
import datetime

import pytest

from core.aggregator import AggregatorStepResult, Bar
from core.engine import CRTConfig, create_crt_engine
from core.liquidity import PoolKind
from core.timeframes import FVG

# Monday 2024-01-15 08:30 UTC = 08:30 London (winter) -> in london_ny.
TS = int(datetime.datetime(2024, 1, 15, 8, 30,
                           tzinfo=datetime.timezone.utc).timestamp())
C1 = Bar(TS - 7200, 1995.0, 2005.0, 1990.0, 2000.0, 1.0, m1_count=60)
C2 = Bar(TS - 3600, 1982.0, 1998.0, 1980.0, 1996.0, 1.0, m1_count=60)


def make_engine(records=None, **over):
    kw = dict(crt_model="v3_htf", entry_mode="fvg_limit",
              session_filter="london_ny", min_rr=1.5, symbol="XAUUSD")
    kw.update(over)
    cfg = CRTConfig(**kw)
    eng = create_crt_engine(
        cfg, on_trade_close=records.append if records is not None else None)
    mtf = eng.mtf
    mtf.h4.swing_high, mtf.h4.swing_low = 2100.0, 1900.0
    mtf.h4.ema_fast, mtf.h4.ema_slow = 2010.0, 2000.0
    mtf.h4.last_close = 1990.0
    mtf.daily.swing_high, mtf.daily.swing_low = 2050.0, 1850.0
    mtf.daily.last_close = 1980.0
    mtf.h1.atr = 8.0
    mtf.m15.atr = 4.0
    eng.liquidity.add_pool(1985.0, PoolKind.PDL, TS - 86400)
    eng.liquidity.add_pool(2025.0, PoolKind.PDH, TS - 86400)
    mtf.h1.fvgs.append(FVG(tf=60, direction=1, top=1993.0, bottom=1990.0,
                           ts_formed=TS - 60))
    return eng


def step(eng, ts, o, h, l, c):
    eng.step(Bar(ts, o, h, l, c, 1.0), AggregatorStepResult())


def test_config_guards():
    with pytest.raises(ValueError):
        CRTConfig(crt_model="v3_htf", entry_mode="c3_open")
    with pytest.raises(ValueError):
        CRTConfig(crt_model="v2_3candle", entry_mode="c3_open",
                  v3_no_bias=True)
    with pytest.raises(ValueError):  # unmatched ablation fail-loud on v3
        CRTConfig(crt_model="v3_htf", entry_mode="fvg_limit",
                  ablation_random_entry=True)
    with pytest.raises(ValueError):
        CRTConfig(crt_model="v3_htf", entry_mode="fvg_limit",
                  htf_trend_filter=True)
    # matched ablation is allowed on v3
    CRTConfig(crt_model="v3_htf", entry_mode="fvg_limit",
              ablation_random_entry=True, ablation_matched_entry=True)


def test_end_to_end_long_fill_tp1_tp2_meta():
    records = []
    eng = make_engine(records)
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.state == "WAITING_LIMIT"
    assert eng.limit_price == 1993.0
    assert eng._pending_sl == pytest.approx(1979.4)
    assert eng._pending_tp1 == 2000.0
    assert eng._pending_tp2 == 2025.0
    assert eng.funnel_limit_pended == 1
    step(eng, TS + 60, 1996.0, 1997.0, 1992.5, 1996.0)  # limit fill
    assert eng.state == "IN_TRADE"
    assert eng.funnel_limit_filled == 1
    step(eng, TS + 120, 1996.0, 2001.0, 1995.0, 2000.5)  # TP1 partial+BE
    assert eng.state == "IN_TRADE"
    step(eng, TS + 180, 2000.5, 2026.0, 2000.0, 2025.0)  # TP2
    assert eng.state == "IDLE"
    assert len(records) == 1
    rec = records[0]
    assert rec.side == "LONG" and rec.exit_reason == "TP2"
    assert rec.entry_price == 1993.0 and rec.tp1_hit
    assert rec.pool_kind == "PDL" and rec.fvg_tf == 60
    assert rec.sweep_depth_bps == pytest.approx(25.05, abs=0.1)
    assert 0.0 < rec.htf_depth <= 0.5
    assert rec.net_pnl > 0


def test_gate_rejections_counted():
    eng = make_engine()
    eng.mtf.h4.swing_high = eng.mtf.h4.swing_low = 0.0  # no range
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.rejected_v3_htf_range_count == 1

    eng = make_engine()
    eng.mtf.h4.ema_fast, eng.mtf.h4.ema_slow = 1990.0, 2010.0  # bias<0
    eng.mtf.daily.last_close = 1900.0
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.rejected_v3_bias_count == 1

    eng = make_engine()
    eng.liquidity._pools.clear()
    eng.liquidity.add_pool(2025.0, PoolKind.PDH, TS - 86400)
    eng._evaluate_trigger(C1, C2, TS)  # no swept pool
    assert eng.rejected_v3_poe_count == 1

    eng = make_engine()
    weak_c2 = Bar(TS - 3600, 1995.0, 1998.0, 1980.0, 1996.0, 1.0, 60)
    eng._evaluate_trigger(C1, weak_c2, TS)  # body 1/18: no displacement
    assert eng.rejected_v3_displacement_count == 1

    eng = make_engine()
    eng.mtf.h1.fvgs.clear()
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.rejected_v3_no_fvg_count == 1

    eng = make_engine(v3_sl_floor_bps=100.0)  # sl 68bps < floor
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.rejected_v3_friction_count == 1

    eng = make_engine(min_rr=3.0)  # RR 2.35 < 3
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.rejected_rr_count == 1

    night = int(datetime.datetime(2024, 1, 15, 3, 0,
                                  tzinfo=datetime.timezone.utc).timestamp())
    eng = make_engine()
    eng._evaluate_trigger(C1, C2, night)  # 03:00 London, next window >2h
    assert eng.rejected_v3_session_count == 1


def test_ablation_toggles_bypass_gates():
    eng = make_engine(v3_no_bias=True)
    eng.mtf.h4.swing_high = eng.mtf.h4.swing_low = 0.0
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.state == "WAITING_LIMIT"

    eng = make_engine(v3_no_poe=True)
    eng.liquidity._pools.clear()
    eng.liquidity.add_pool(2025.0, PoolKind.PDH, TS - 86400)
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.state == "WAITING_LIMIT"
    assert eng._pend_meta[2] == "NONE"

    eng = make_engine(v3_no_fvg=True)
    eng.mtf.h1.fvgs.clear()
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.state == "WAITING_LIMIT"
    assert eng.limit_price == pytest.approx(1990.0)  # swept C1 edge

    eng = make_engine(v3_no_friction_floors=True, v3_sl_floor_bps=100.0)
    eng._evaluate_trigger(C1, C2, TS)
    assert eng.state == "WAITING_LIMIT"

    night = int(datetime.datetime(2024, 1, 15, 3, 0,
                                  tzinfo=datetime.timezone.utc).timestamp())
    eng = make_engine(v3_no_killzone=True)
    eng._evaluate_trigger(C1, C2, night)
    assert eng.state == "WAITING_LIMIT"


def test_raw_stop_vs_anchored_identical_trigger():
    anchored = make_engine()
    anchored._evaluate_trigger(C1, C2, TS)
    raw = make_engine(v3_raw_stop=True)
    raw._evaluate_trigger(C1, C2, TS)
    assert anchored.limit_price == raw.limit_price == 1993.0
    assert anchored._pending_sl == pytest.approx(1979.4)  # extreme-buffer
    assert raw._pending_sl == 1980.0  # raw C2 extreme


def test_pending_cancellation_target_swept_and_expiry():
    eng = make_engine()
    eng._evaluate_trigger(C1, C2, TS)
    step(eng, TS + 60, 1996.0, 2026.0, 1995.0, 2020.0)  # TP2 pool swept
    assert eng.state == "IDLE"
    assert eng.funnel_limit_cancelled == 1

    eng = make_engine()
    eng._evaluate_trigger(C1, C2, TS)
    # London window ends 11:00; bar after expiry cancels unfilled.
    step(eng, TS + 3 * 3600, 1996.0, 1997.0, 1995.0, 1996.0)
    assert eng.state == "IDLE"
    assert eng.funnel_limit_cancelled == 1


def test_time_stop_and_fill_bar_sl_only():
    records = []
    eng = make_engine(records, v3_time_stop_hours=1.0)
    eng._evaluate_trigger(C1, C2, TS)
    step(eng, TS + 60, 1996.0, 1997.0, 1992.5, 1996.0)
    assert eng.state == "IN_TRADE"
    step(eng, TS + 60 + 3600, 1995.0, 1996.0, 1994.0, 1995.0)
    assert eng.state == "IDLE"
    assert records[0].exit_reason == "TIME"

    # Fill bar touching both limit and stop: filled then stopped out,
    # TP never credited on the fill bar.
    records = []
    eng = make_engine(records)
    eng._evaluate_trigger(C1, C2, TS)
    step(eng, TS + 60, 1996.0, 2001.0, 1979.0, 1990.0)
    assert eng.state == "IDLE"
    assert records[0].exit_reason == "SL"


def test_matched_flip_mirrors_at_fill():
    # Find a seed that flips: geometry mirrors around limit 1993.
    for seed in range(50):
        records = []
        eng = make_engine(records, ablation_random_entry=True,
                          ablation_matched_entry=True, ablation_seed=seed)
        eng._evaluate_trigger(C1, C2, TS)
        step(eng, TS + 60, 1996.0, 1997.0, 1992.5, 1996.0)
        if eng.state == "IN_TRADE" and eng._side == "SHORT":
            assert eng._entry_price == 1993.0
            assert eng._sl == pytest.approx(1993.0 + 13.6)
            assert eng._tp2 == pytest.approx(1993.0 - 32.0)
            return
    raise AssertionError("no flipping seed in 0..49")


def test_kz_xau_session_window():
    eng = make_engine(session_filter="kz_xau")
    # 10:30 London winter: inside london_ny (to 11:00), outside kz_xau.
    ts = int(datetime.datetime(2024, 1, 15, 10, 30,
                               tzinfo=datetime.timezone.utc).timestamp())
    assert not eng._in_session(ts)
    eng2 = make_engine()
    assert eng2._in_session(ts)
