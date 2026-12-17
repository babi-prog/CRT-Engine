"""Batch E piece 1: core/timeframes.py — streaming multi-TF aggregation.

Run: python -m pytest tests/test_batch_e_timeframes.py -q
"""
from core.aggregator import Bar
from core.timeframes import MultiTimeframeAggregator, expected_m1_count

T0 = 1704067200  # 2024-01-01 00:00:00 UTC (Monday)


def feed(agg, ts, o, h, l, c, minutes=1):
    res = None
    for i in range(minutes):
        res = agg.step(Bar(ts + i * 60, o, h, l, c, 1.0))
    return res


def feed_hour(agg, hour_ts, o, h, l, c):
    """Feed 60 M1 bars forming one H1 candle (extremes on first bar)."""
    agg.step(Bar(hour_ts, o, h, l, o, 1.0))
    res = None
    for i in range(1, 60):
        res = agg.step(Bar(hour_ts + i * 60, c, max(o, c), min(o, c), c, 1.0))
    return res


def test_expected_counts():
    assert expected_m1_count(15) == 15
    assert expected_m1_count(60) == 60
    assert expected_m1_count(240) == 240


def test_h1_close_visibility_no_lookahead():
    agg = MultiTimeframeAggregator()
    res = feed_hour(agg, T0, 100.0, 105.0, 99.0, 104.0)
    # Bucket not closed until first bar of next bucket arrives.
    assert res.closed_h1 is None
    assert agg.h1.bars_closed == 0
    res = agg.step(Bar(T0 + 3600, 104.0, 104.5, 103.5, 104.0, 1.0))
    assert res.closed_h1 is not None
    assert res.closed_h1.ts_open == T0
    assert res.closed_h1.open == 100.0
    assert res.closed_h1.high == 105.0
    assert res.closed_h1.low == 99.0
    assert res.closed_h1.close == 104.0
    assert res.closed_h1.m1_count == 60
    assert agg.h1.bars_closed == 1


def test_bullish_fvg_formation_and_mitigation():
    agg = MultiTimeframeAggregator()
    # H1 bars: bar1 high=101, bar2 displacement up, bar3 low=103 > 101 => FVG [101,103]
    feed_hour(agg, T0, 100.0, 101.0, 99.0, 100.5)
    feed_hour(agg, T0 + 3600, 100.5, 104.0, 100.4, 103.8)
    feed_hour(agg, T0 + 7200, 103.8, 105.0, 103.0, 104.5)
    agg.step(Bar(T0 + 10800, 104.5, 104.6, 104.4, 104.5, 1.0))  # closes bar3
    fvgs = [f for f in agg.h1.fvgs if f.direction == 1]
    assert len(fvgs) == 1
    fvg = fvgs[0]
    assert fvg.bottom == 101.0 and fvg.top == 103.0
    assert not fvg.mitigated and not fvg.invalidated
    # M1 close through CE (102) mitigates; close below bottom invalidates.
    agg.step(Bar(T0 + 10860, 102.0, 102.1, 101.9, 102.0, 1.0))
    assert fvg.mitigated and not fvg.invalidated
    agg.step(Bar(T0 + 10920, 100.5, 100.6, 100.4, 100.5, 1.0))
    assert fvg.invalidated


def test_fractal_swing_confirmation():
    agg = MultiTimeframeAggregator()
    feed_hour(agg, T0, 100.0, 102.0, 99.0, 101.0)
    feed_hour(agg, T0 + 3600, 101.0, 106.0, 100.0, 105.0)  # swing high candidate
    feed_hour(agg, T0 + 7200, 105.0, 105.5, 103.0, 104.0)
    agg.step(Bar(T0 + 10800, 104.0, 104.1, 103.9, 104.0, 1.0))
    assert agg.h1.swing_high == 106.0
    assert agg.h1.swing_high_ts == T0 + 3600


def test_large_gap_resets_h1_ring_keeps_atr():
    agg = MultiTimeframeAggregator()
    for k in range(3):
        feed_hour(agg, T0 + k * 3600, 100.0 + k, 102.0 + k, 99.0 + k, 101.0 + k)
    agg.step(Bar(T0 + 10800, 103.0, 103.1, 102.9, 103.0, 1.0))
    assert len(agg.h1.ring) == 3
    atr_before = agg.h1.atr
    assert atr_before > 0
    # Weekend-scale jump (>4h gap).
    res = agg.step(Bar(T0 + 10800 + 49 * 3600, 110.0, 110.1, 109.9, 110.0, 1.0))
    assert res.large_gap
    assert len(agg.h1.ring) == 0
    assert agg.h1.atr > 0  # ATR state kept (updated by pre-gap bucket close)


def test_daily_anchor_and_prev_day_levels():
    agg = MultiTimeframeAggregator()
    # 2024-01-01 22:00 UTC = 17:00 EST: daily bucket starts.
    start = T0 + 22 * 3600
    feed(agg, start, 100.0, 110.0, 95.0, 105.0, minutes=60)
    # Next daily bucket first bar closes previous day.
    res = agg.step(Bar(start + 24 * 3600, 105.0, 106.0, 104.0, 105.0, 1.0))
    assert res.closed_daily is not None
    assert agg.prev_day_high == 110.0
    assert agg.prev_day_low == 95.0
