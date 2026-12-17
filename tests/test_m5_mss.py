import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.aggregator import (
    AggregatorStepResult,
    Bar,
    M5Aggregator,
    SyntheticM5Bar,
    _floor_m5_bucket,
    _is_m5_last_minute,
)
from core.engine import CRT3CandleEngine, CRTConfig


def _feed_c1_c2(
    engine: CRT3CandleEngine,
    c1: Bar,
    c2: Bar,
    c3_open_m1: Bar,
) -> None:
    engine.step(Bar(c1.ts_open, c1.open, c1.open, c1.open, c1.open, 1.0), AggregatorStepResult(new_4h_opened=True))
    engine.step(Bar(c2.ts_open, c2.open, c2.open, c2.open, c2.open, 1.0), AggregatorStepResult(closed_4h=c1, new_4h_opened=True))
    engine.step(c3_open_m1, AggregatorStepResult(closed_4h=c2, new_4h_opened=True))


def test_slotted_and_bounded_memory():
    bar = SyntheticM5Bar(bucket_ts=0, open=100.0, high=105.0, low=95.0, close=102.0, volume=10.0)
    agg = M5Aggregator()
    eng = CRT3CandleEngine(CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss"))

    assert not hasattr(bar, "__dict__")
    assert not hasattr(agg, "__dict__")
    assert not hasattr(eng, "__dict__")

    # Feed 50 M1 bars (10 full M5 bars) plus another 50 M1 bars -> buffer must stay strictly capped at 10
    base_ts = 1704067200
    for i in range(100):
        ts = base_ts + i * 60
        agg.update(ts, 100.0 + i, 105.0 + i, 95.0 + i, 101.0 + i, 1.0, _floor_m5_bucket(ts), _is_m5_last_minute(ts))
    assert len(agg.buffer) == 10


def test_exact_synthetic_m5_ohlcv_and_gap_rollover():
    agg = M5Aggregator()
    base_ts = 1704067200  # :00

    # Normal 5-bar M5 candle (:00 .. :04)
    m1_inputs = [
        (base_ts + 0, 100.0, 103.0, 99.0, 101.0, 10.0),
        (base_ts + 60, 101.0, 108.0, 100.0, 106.0, 20.0),
        (base_ts + 120, 106.0, 106.5, 95.0, 97.0, 15.0),
        (base_ts + 180, 97.0, 104.0, 96.0, 102.0, 25.0),
    ]
    for ts, o, h, l, c, v in m1_inputs:
        out = agg.update(ts, o, h, l, c, v, _floor_m5_bucket(ts), _is_m5_last_minute(ts))
        assert out == ()

    # Minute :04 closes immediately
    closed_tuple = agg.update(
        base_ts + 240, 102.0, 105.0, 101.0, 104.5, 30.0,
        _floor_m5_bucket(base_ts + 240), _is_m5_last_minute(base_ts + 240),
    )
    assert len(closed_tuple) == 1
    closed = closed_tuple[0]
    assert closed.bucket_ts == base_ts
    assert closed.open == 100.0
    assert closed.high == 108.0
    assert closed.low == 95.0
    assert closed.close == 104.5
    assert closed.volume == 100.0
    assert closed.m1_count == 5

    # Gap rollover: feed :05 and :06 (skip :07, :08, :09), then arrive at :10
    b1_ts = base_ts + 300
    assert agg.update(b1_ts + 0, 104.5, 110.0, 104.0, 109.0, 12.0, _floor_m5_bucket(b1_ts), False) == ()
    assert agg.update(b1_ts + 60, 109.0, 111.0, 103.0, 107.0, 8.0, _floor_m5_bucket(b1_ts + 60), False) == ()

    # Rollover at :10 flushes the incomplete :05 bucket cleanly
    b2_ts = base_ts + 600
    rolled_tuple = agg.update(b2_ts, 107.0, 112.0, 106.0, 111.0, 5.0, _floor_m5_bucket(b2_ts), False)
    assert len(rolled_tuple) == 1
    rolled = rolled_tuple[0]
    assert rolled.bucket_ts == b1_ts
    assert rolled.open == 104.5
    assert rolled.high == 111.0
    assert rolled.low == 103.0
    assert rolled.close == 107.0
    assert rolled.volume == 20.0
    assert rolled.m1_count == 2


def test_zero_lookahead_3bar_fractal_confirmation():
    agg = M5Aggregator()
    base_ts = 1704067200

    def feed_m5(idx: int, o: float, h: float, l: float, c: float) -> tuple[SyntheticM5Bar, ...]:
        bts = base_ts + idx * 300
        out: tuple[SyntheticM5Bar, ...] = ()
        for m in range(5):
            ts = bts + m * 60
            bar_o = o if m == 0 else c
            bar_h = h if m == 2 else max(o, c)
            bar_l = l if m == 2 else min(o, c)
            bar_c = c
            out = agg.update(ts, bar_o, bar_h, bar_l, bar_c, 1.0, bts, m == 4)
        return out

    # Bar 0 (left): high=105, low=95
    feed_m5(0, 100.0, 105.0, 95.0, 102.0)
    assert agg.last_fractal_high is None
    assert agg.last_fractal_low is None

    # Bar 1 (t): peak high=120, low=90 -> MUST NOT be visible at bar t close
    feed_m5(1, 102.0, 120.0, 90.0, 110.0)
    assert agg.last_fractal_high is None
    assert agg.last_fractal_low is None

    # Bar 2 (t+1): high=112 (< 120), low=92 (> 90) -> confirms BOTH fractal high=120 and fractal low=90 ONLY upon bar 2 close
    for m in range(4):
        ts = base_ts + 2 * 300 + m * 60
        agg.update(ts, 110.0, 112.0, 92.0, 108.0, 1.0, base_ts + 2 * 300, False)
        assert agg.last_fractal_high is None
        assert agg.last_fractal_low is None

    ts_close = base_ts + 2 * 300 + 240
    agg.update(ts_close, 108.0, 112.0, 92.0, 108.0, 1.0, base_ts + 2 * 300, True)
    assert agg.last_fractal_high == pytest.approx(120.0)
    assert agg.last_fractal_high_ts == base_ts + 300
    assert agg.last_fractal_low == pytest.approx(90.0)
    assert agg.last_fractal_low_ts == base_ts + 300


def test_m1_noise_rejection_vs_m5_close_break_and_next_m1_open_fill():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        min_rr=2.0,
        tp_mode="partial_50_be",
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)

    # Pre-warm M5 buffer during C2 with an earlier fractal high at 115 -> must be cleared/ignored at C3 open
    for idx, (h, l) in enumerate([(112.0, 100.0), (115.0, 98.0), (111.0, 99.0)]):
        bts = 27900 + idx * 300
        for m in range(5):
            eng.step(Bar(bts + m * 60, 108.0, h, l, 109.0, 1.0), AggregatorStepResult())

    # Open C3 (28800)
    _feed_c1_c2(eng, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng.state == "WAITING_LTF_MSS"
    assert eng.m5_aggregator.last_fractal_high is None

    # M1 noise spikes inside first M5 candle (117.0 > C2 fractal 115.0) MUST NOT trigger MSS
    for ts in (28860, 28920, 28980, 29040):
        eng.step(Bar(ts, 115.0, 118.0, 105.0, 117.0, 1.0), AggregatorStepResult())
        assert eng.state == "WAITING_LTF_MSS"

    # M5 bar 1 (29100..29340) creates manipulation swing low=102.0 and candidate peak=119.0
    for ts, h, l, c in [
        (29100, 117.0, 102.0, 110.0),
        (29160, 119.0, 108.0, 116.0),
        (29220, 118.0, 112.0, 115.0),
        (29280, 117.0, 113.0, 114.0),
        (29340, 116.0, 113.0, 114.0),
    ]:
        eng.step(Bar(ts, 114.0, h, l, c, 1.0), AggregatorStepResult())
        assert eng.state == "WAITING_LTF_MSS"

    # M5 bar 2 (29400..29640) closes lower -> confirms C3 3-bar M5 fractal high=119.0
    for ts in (29400, 29460, 29520, 29580, 29640):
        eng.step(Bar(ts, 114.0, 116.0, 108.0, 113.0, 1.0), AggregatorStepResult())
        assert eng.state == "WAITING_LTF_MSS"
    assert eng.m5_aggregator.last_fractal_high == pytest.approx(119.0)

    # M5 bar 3 (29700..29940): first 4 M1 bars wick/close > 119.0 -> STILL WAITING_LTF_MSS until M5 bar closes!
    for ts in (29700, 29760, 29820, 29880):
        eng.step(Bar(ts, 113.0, 121.0, 112.0, 120.5, 1.0), AggregatorStepResult())
        assert eng.state == "WAITING_LTF_MSS"

    # Minute :19 (29940) closes M5 bar strictly above 119.0 (close=119.5) -> PENDING_LTF_OPEN
    eng.step(Bar(29940, 118.0, 120.0, 117.5, 119.5, 1.0), AggregatorStepResult())
    assert eng.state == "PENDING_LTF_OPEN"
    assert eng._pending_sl == pytest.approx(102.0)

    # Next M1 bar (30000) opens at 116.0 -> sl_dist=14.0, tp1=150 -> rr_tp1=34/14=2.43 >= 2.0 -> fills LONG
    eng.step(Bar(30000, 116.0, 118.0, 115.0, 117.0, 1.0), AggregatorStepResult())
    assert eng.state == "IN_TRADE"
    assert eng._side == "LONG"
    assert eng._entry_price == pytest.approx(116.0)
    assert eng._sl == pytest.approx(102.0)


def test_pessimistic_invalidation_first_all_paths():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", min_rr=1.0, zero_friction=True)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)

    def build_ready_to_trigger_engine():
        closed = []
        e = CRT3CandleEngine(cfg, on_trade_close=closed.append)
        _feed_c1_c2(e, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
        for ts in (28860, 28920, 28980, 29040):
            e.step(Bar(ts, 111.0, 112.0, 105.0, 111.0, 1.0), AggregatorStepResult())
        for ts, h, l in [(29100, 113.0, 102.0), (29160, 116.0, 104.0), (29220, 115.0, 108.0), (29280, 114.0, 109.0), (29340, 114.0, 109.0)]:
            e.step(Bar(ts, 111.0, h, l, 113.0, 1.0), AggregatorStepResult())
        for ts in (29400, 29460, 29520, 29580, 29640):
            e.step(Bar(ts, 113.0, 114.0, 106.0, 112.0, 1.0), AggregatorStepResult())
        for ts in (29700, 29760, 29820, 29880):
            e.step(Bar(ts, 112.0, 115.0, 111.0, 114.0, 1.0), AggregatorStepResult())
        return e, closed

    # Case A: WAITING_LTF_MSS bar hits BOTH 4H C2 invalidation (low <= 80) AND M5 close break (close > 116) -> invalidates (no trade)
    eng_a, closed_a = build_ready_to_trigger_engine()
    eng_a.step(Bar(29940, 114.0, 120.0, 79.0, 119.0, 1.0), AggregatorStepResult())
    assert eng_a.state == "IDLE"
    assert eng_a.summary()["Trades"] == 0
    assert len(closed_a) == 0

    # Case B: PENDING_LTF_OPEN whose next M1 open gaps beyond pending_sl (open <= 102.0) -> cancels without filling
    eng_b, closed_b = build_ready_to_trigger_engine()
    eng_b.step(Bar(29940, 114.0, 119.0, 113.0, 118.0, 1.0), AggregatorStepResult())
    assert eng_b.state == "PENDING_LTF_OPEN"
    assert eng_b._pending_sl == pytest.approx(102.0)
    eng_b.step(Bar(30000, 101.5, 160.0, 101.0, 155.0, 1.0), AggregatorStepResult())
    assert eng_b.state == "IDLE"
    assert eng_b.summary()["Trades"] == 0
    assert len(closed_b) == 0

    # Case C: IN_TRADE M1 bar whose [low, high] hits BOTH SL and TP -> resolves strictly as SL
    eng_c, closed_c = build_ready_to_trigger_engine()
    eng_c.step(Bar(29940, 114.0, 119.0, 113.0, 118.0, 1.0), AggregatorStepResult())
    assert eng_c.state == "PENDING_LTF_OPEN"
    eng_c.step(Bar(30000, 118.0, 119.0, 117.0, 118.5, 1.0), AggregatorStepResult())
    assert eng_c.state == "IN_TRADE"
    eng_c.step(Bar(30060, 118.5, 210.0, 100.0, 190.0, 1.0), AggregatorStepResult())
    assert eng_c.state == "IDLE"
    assert len(closed_c) == 1
    assert closed_c[0].exit_reason == "SL"
    assert closed_c[0].exit_price == pytest.approx(102.0)


def test_min_max_sl_points_bounds_enforced():
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)

    def run_with_bounds(min_sl: float, max_sl: float) -> CRT3CandleEngine:
        e = CRT3CandleEngine(
            CRTConfig(
                crt_model="v2_3candle",
                entry_mode="ltf_mss",
                min_rr=1.0,
                min_sl_points=min_sl,
                max_sl_points=max_sl,
                zero_friction=True,
            )
        )
        _feed_c1_c2(e, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
        for ts in (28860, 28920, 28980, 29040):
            e.step(Bar(ts, 111.0, 112.0, 105.0, 111.0, 1.0), AggregatorStepResult())
        for ts, h, l in [(29100, 113.0, 102.0), (29160, 116.0, 104.0), (29220, 115.0, 108.0), (29280, 114.0, 109.0), (29340, 114.0, 109.0)]:
            e.step(Bar(ts, 111.0, h, l, 113.0, 1.0), AggregatorStepResult())
        for ts in (29400, 29460, 29520, 29580, 29640):
            e.step(Bar(ts, 113.0, 114.0, 106.0, 112.0, 1.0), AggregatorStepResult())
        for ts in (29700, 29760, 29820, 29880):
            e.step(Bar(ts, 112.0, 115.0, 111.0, 114.0, 1.0), AggregatorStepResult())
        e.step(Bar(29940, 114.0, 119.0, 113.0, 118.0, 1.0), AggregatorStepResult())
        # Entry at 118.0, SL=102.0 -> sl_dist = 16.0
        e.step(Bar(30000, 118.0, 119.0, 117.0, 118.5, 1.0), AggregatorStepResult())
        return e

    # Bounds [8, 18] accept sl_dist=16.0
    eng_ok = run_with_bounds(8.0, 18.0)
    assert eng_ok.state == "IN_TRADE"
    assert eng_ok._sl == pytest.approx(102.0)

    # Bounds [17, 25] reject sl_dist=16.0 without widening SL
    eng_small = run_with_bounds(17.0, 25.0)
    assert eng_small.state == "IDLE"
    assert eng_small.rejected_sl_bounds_count == 1

    # Bounds [5, 15] reject sl_dist=16.0 without tightening SL
    eng_big = run_with_bounds(5.0, 15.0)
    assert eng_big.state == "IDLE"
    assert eng_big.rejected_sl_bounds_count == 1
