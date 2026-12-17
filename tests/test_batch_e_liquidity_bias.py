"""Batch E.2: core/liquidity.py + core/bias.py.

Run: python -m pytest tests/test_batch_e_liquidity_bias.py -q
"""
import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from core.aggregator import Bar
from core.bias import HTFBias, sign
from core.liquidity import MAX_POOLS, LiquidityMap, PoolKind
from core.liquidity import FVG as LiquidityFVG
from core.timeframes import FVG as TimeframesFVG

NY = ZoneInfo("America/New_York")


def ny_ts(year, month, day, hour, minute=0):
    return int(datetime.datetime(year, month, day, hour, minute, tzinfo=NY).timestamp())


def bar(ts, h, l, o=None, c=None):
    o = (h + l) / 2.0 if o is None else o
    c = o if c is None else c
    return Bar(ts, o, h, l, c, 1.0)


def kinds(lm):
    return [p.kind for p in lm.pools]


# ----------------------------------------------------------------------
# LiquidityMap: add / dedupe / equal / eviction
# ----------------------------------------------------------------------


def test_fvg_reexport_is_identical_class():
    assert LiquidityFVG is TimeframesFVG


def test_add_pool_basic_and_invalid_price():
    lm = LiquidityMap()
    assert lm.add_pool(0.0, PoolKind.PDH, 100) is None
    assert lm.add_pool(-5.0, PoolKind.PDH, 100) is None
    assert len(lm) == 0
    pool = lm.add_pool(110.0, PoolKind.PDH, 100)
    assert pool is not None
    assert pool.is_high_side and pool.name == "PDH"
    assert not pool.swept and not pool.equal and pool.ts_formed == 100
    low = lm.add_pool(90.0, PoolKind.PDL, 100)
    assert not low.is_high_side and low.name == "PDL"
    assert lm.pools == (pool, low)


def test_add_pool_dedupe_refreshes_and_unsweeps():
    lm = LiquidityMap()
    pool = lm.add_pool(110.0, PoolKind.PDH, 100)
    lm.mark_swept(111.0, 100.0, 200)
    assert pool.swept and pool.swept_ts == 200
    again = lm.add_pool(110.0, PoolKind.PDH, 300)
    assert again is pool and len(lm) == 1
    assert pool.ts_formed == 300
    # Re-formed pool: swept state cleared.
    assert not pool.swept and pool.swept_ts == 0
    # Same price, different kind is a distinct pool.
    lm.add_pool(110.0, PoolKind.SWING_H, 300)
    assert len(lm) == 2


def test_equal_highs_flag_within_2bps_same_side_only():
    lm = LiquidityMap()
    a = lm.add_pool(100.0, PoolKind.SWING_H, 1)
    b = lm.add_pool(100.01, PoolKind.PDH, 2)  # 1 bp away, same side
    assert a.equal and b.equal
    far = lm.add_pool(101.0, PoolKind.PWH, 3)  # 100 bps away
    assert not far.equal
    # Opposite side at a near-identical price does not cluster.
    lm2 = LiquidityMap()
    hi = lm2.add_pool(100.0, PoolKind.PDH, 1)
    lo = lm2.add_pool(99.99, PoolKind.PDL, 2)
    assert not hi.equal and not lo.equal


def test_equal_flag_ignores_swept_partner():
    lm = LiquidityMap()
    a = lm.add_pool(100.0, PoolKind.SWING_H, 1)
    lm.mark_swept(100.5, 90.0, 2)
    assert a.swept
    b = lm.add_pool(100.01, PoolKind.PDH, 3)
    assert not b.equal


def test_eviction_oldest_when_none_swept():
    lm = LiquidityMap()
    for i in range(MAX_POOLS):
        lm.add_pool(100.0 + i, PoolKind.SWING_H, i)
    lm.add_pool(500.0, PoolKind.PDH, 999)
    assert len(lm) == MAX_POOLS
    prices = [p.price for p in lm.pools]
    assert 100.0 not in prices  # oldest evicted
    assert 101.0 in prices and 500.0 in prices


def test_eviction_prefers_oldest_swept_over_oldest():
    lm = LiquidityMap()
    for i in range(MAX_POOLS - 1):
        lm.add_pool(100.0 + i, PoolKind.SWING_H, i)
    low = lm.add_pool(50.0, PoolKind.PDL, 100)  # newest, low side
    assert lm.mark_swept(60.0, 49.0, 101) == 1  # sweeps only the low pool
    assert low.swept
    lm.add_pool(500.0, PoolKind.PDH, 102)
    assert len(lm) == MAX_POOLS
    prices = [p.price for p in lm.pools]
    assert 50.0 not in prices  # swept pool evicted despite being newest
    assert 100.0 in prices  # oldest unswept kept


# ----------------------------------------------------------------------
# mark_swept / nearest_external / swept_pool_for
# ----------------------------------------------------------------------


def test_mark_swept_strict_pierce_and_idempotent():
    lm = LiquidityMap()
    hi = lm.add_pool(110.0, PoolKind.PDH, 1)
    lo = lm.add_pool(90.0, PoolKind.PDL, 1)
    # Touching exactly is not a sweep.
    assert lm.mark_swept(110.0, 90.0, 2) == 0
    assert not hi.swept and not lo.swept
    assert lm.mark_swept(110.01, 89.99, 3) == 2
    assert hi.swept and hi.swept_ts == 3
    assert lo.swept and lo.swept_ts == 3
    # Second call: nothing newly swept, swept_ts stands.
    assert lm.mark_swept(120.0, 80.0, 4) == 0
    assert hi.swept_ts == 3


def test_nearest_external_both_directions():
    lm = LiquidityMap()
    lm.add_pool(105.0, PoolKind.PDH, 1)
    lm.add_pool(103.0, PoolKind.SWING_H, 1)
    lm.add_pool(95.0, PoolKind.PDL, 1)
    lm.add_pool(97.0, PoolKind.SWING_L, 1)
    assert lm.nearest_external(+1, 100.0).price == 103.0
    assert lm.nearest_external(-1, 100.0).price == 97.0
    # Strictly beyond ref_price: pool at ref does not count.
    assert lm.nearest_external(+1, 103.0).price == 105.0
    assert lm.nearest_external(-1, 97.0).price == 95.0
    assert lm.nearest_external(+1, 200.0) is None
    assert lm.nearest_external(-1, 50.0) is None
    assert lm.nearest_external(0, 100.0) is None


def test_nearest_external_excludes_swept_by_default():
    lm = LiquidityMap()
    near = lm.add_pool(103.0, PoolKind.SWING_H, 1)
    lm.add_pool(105.0, PoolKind.PDH, 1)
    lm.mark_swept(103.5, 90.0, 2)
    assert near.swept
    assert lm.nearest_external(+1, 100.0).price == 105.0
    assert lm.nearest_external(+1, 100.0, exclude_swept=False).price == 103.0


def test_swept_pool_for_long_picks_closest_to_close():
    lm = LiquidityMap()
    lm.add_pool(99.0, PoolKind.PDL, 1)
    lm.add_pool(98.0, PoolKind.SWING_L, 1)
    lm.add_pool(97.0, PoolKind.ASIA_L, 1)
    result = lm.swept_pool_for(+1, sweep_extreme=96.9, close_price=100.0,
                               min_depth_bps=2.0)
    assert result is not None
    pool, depth = result
    assert pool.price == 99.0  # deepest relevant pool swept+reclaimed
    assert depth == pytest.approx((99.0 - 96.9) / 100.0 * 1e4)


def test_swept_pool_for_long_depth_threshold_and_reclaim():
    lm = LiquidityMap()
    lm.add_pool(99.0, PoolKind.PDL, 1)
    # Wick only 1 bp beyond the pool: below the 2 bp floor.
    assert lm.swept_pool_for(+1, 98.99, 100.0, 2.0) is None
    # Deep wick but close not back above the pool: breakout, no trade.
    assert lm.swept_pool_for(+1, 98.0, 98.95, 2.0) is None
    # Close exactly at the pool is not a reclaim.
    assert lm.swept_pool_for(+1, 98.0, 99.0, 2.0) is None
    # Wick never reached the pool.
    assert lm.swept_pool_for(+1, 99.5, 100.0, 2.0) is None
    # Qualifying sweep.
    pool, depth = lm.swept_pool_for(+1, 98.5, 100.0, 2.0)
    assert pool.price == 99.0
    assert depth == pytest.approx(50.0)


def test_swept_pool_for_excludes_already_swept():
    lm = LiquidityMap()
    lm.add_pool(99.0, PoolKind.PDL, 1)
    lm.mark_swept(100.0, 98.0, 2)
    assert lm.swept_pool_for(+1, 98.5, 100.0, 2.0) is None


def test_swept_pool_for_short_mirror():
    lm = LiquidityMap()
    lm.add_pool(101.0, PoolKind.PDH, 1)
    lm.add_pool(102.0, PoolKind.SWING_H, 1)
    pool, depth = lm.swept_pool_for(-1, sweep_extreme=103.0,
                                    close_price=100.0, min_depth_bps=2.0)
    assert pool.price == 101.0  # closest to close
    assert depth == pytest.approx((103.0 - 101.0) / 100.0 * 1e4)
    # Close above both pools: nothing reclaimed.
    assert lm.swept_pool_for(-1, 103.0, 102.05, 2.0) is None
    lm2 = LiquidityMap()
    lm2.add_pool(101.0, PoolKind.PDH, 1)
    # Close not back below the pool / exactly at it / shallow wick.
    assert lm2.swept_pool_for(-1, 103.0, 101.05, 2.0) is None
    assert lm2.swept_pool_for(-1, 103.0, 101.0, 2.0) is None
    assert lm2.swept_pool_for(-1, 101.01, 100.0, 2.0) is None
    assert lm2.swept_pool_for(0, 103.0, 100.0, 2.0) is None
    assert lm2.swept_pool_for(-1, 103.0, 0.0, 2.0) is None


# ----------------------------------------------------------------------
# Session trackers (winter NY times, EST = UTC-5)
# ----------------------------------------------------------------------


def test_asia_session_emission_winter():
    lm = LiquidityMap()
    # 2024-01-15 is a Monday; Asia window 19:00 -> 02:00 NY.
    assert lm.step_session(bar(ny_ts(2024, 1, 15, 18, 59), 200.0, 50.0)) == ()
    assert lm.step_session(bar(ny_ts(2024, 1, 15, 19, 0), 105.0, 95.0)) == ()
    assert lm.step_session(bar(ny_ts(2024, 1, 15, 23, 30), 106.0, 94.0)) == ()
    assert lm.step_session(bar(ny_ts(2024, 1, 16, 1, 59), 104.0, 96.0)) == ()
    assert len(lm) == 0
    emitted = lm.step_session(bar(ny_ts(2024, 1, 16, 2, 0), 100.0, 99.0))
    assert [p.kind for p in emitted] == [PoolKind.ASIA_H, PoolKind.ASIA_L]
    assert emitted[0].price == 106.0 and emitted[1].price == 94.0
    assert emitted[0].ts_formed == ny_ts(2024, 1, 16, 2, 0)
    # Outside both windows afterwards: nothing more.
    assert lm.step_session(bar(ny_ts(2024, 1, 16, 2, 30), 120.0, 80.0)) == ()
    assert len(lm) == 2


def test_london_session_emission_winter():
    lm = LiquidityMap()
    assert lm.step_session(bar(ny_ts(2024, 1, 16, 2, 59), 200.0, 50.0)) == ()
    assert lm.step_session(bar(ny_ts(2024, 1, 16, 3, 0), 110.0, 100.0)) == ()
    assert lm.step_session(bar(ny_ts(2024, 1, 16, 7, 59), 111.0, 99.0)) == ()
    emitted = lm.step_session(bar(ny_ts(2024, 1, 16, 8, 0), 105.0, 104.0))
    assert [p.kind for p in emitted] == [PoolKind.LDN_H, PoolKind.LDN_L]
    assert emitted[0].price == 111.0 and emitted[1].price == 99.0
    assert emitted[0].ts_formed == ny_ts(2024, 1, 16, 8, 0)


def test_session_emission_summer_dst():
    # July: EDT = UTC-4. Window is defined in NY local time, so the
    # same local schedule must emit regardless of the UTC offset.
    lm = LiquidityMap()
    lm.step_session(bar(ny_ts(2024, 7, 15, 19, 0), 105.0, 95.0))
    lm.step_session(bar(ny_ts(2024, 7, 16, 1, 59), 106.0, 94.0))
    emitted = lm.step_session(bar(ny_ts(2024, 7, 16, 2, 0), 100.0, 99.0))
    assert [p.price for p in emitted] == [106.0, 94.0]


def test_session_gap_into_next_day_same_window_emits_previous():
    lm = LiquidityMap()
    lm.step_session(bar(ny_ts(2024, 1, 15, 20, 0), 105.0, 95.0))
    # Next bar is inside the *next* day's Asia window: previous
    # session must emit, not merge into the new accumulator.
    emitted = lm.step_session(bar(ny_ts(2024, 1, 16, 20, 0), 115.0, 85.0))
    assert [p.price for p in emitted] == [105.0, 95.0]
    emitted = lm.step_session(bar(ny_ts(2024, 1, 17, 2, 0), 100.0, 99.0))
    assert [p.price for p in emitted] == [115.0, 85.0]
    # Same kind, new prices: both sessions' pools coexist.
    assert kinds(lm) == [
        PoolKind.ASIA_H, PoolKind.ASIA_L, PoolKind.ASIA_H, PoolKind.ASIA_L,
    ]


# ----------------------------------------------------------------------
# update_from_aggregator with a stub mtf
# ----------------------------------------------------------------------


def stub_mtf():
    return SimpleNamespace(
        prev_day_high=0.0,
        prev_day_low=0.0,
        prev_week_high=0.0,
        prev_week_low=0.0,
        h4=SimpleNamespace(swing_high=0.0, swing_high_ts=0,
                           swing_low=0.0, swing_low_ts=0),
        daily=SimpleNamespace(swing_high=0.0, swing_high_ts=0,
                              swing_low=0.0, swing_low_ts=0),
    )


def test_update_from_aggregator_idempotent_and_changes():
    lm = LiquidityMap()
    mtf = stub_mtf()
    lm.update_from_aggregator(mtf, 1000)
    assert len(lm) == 0  # all zeros: nothing to add

    mtf.prev_day_high = 110.0
    mtf.prev_day_low = 90.0
    mtf.prev_week_high = 115.0
    mtf.prev_week_low = 85.0
    mtf.h4.swing_high, mtf.h4.swing_high_ts = 108.0, 500
    mtf.h4.swing_low, mtf.h4.swing_low_ts = 92.0, 600
    mtf.daily.swing_high, mtf.daily.swing_high_ts = 112.0, 700
    mtf.daily.swing_low, mtf.daily.swing_low_ts = 88.0, 800
    lm.update_from_aggregator(mtf, 1000)
    assert len(lm) == 8
    assert set(kinds(lm)) == {
        PoolKind.PDH, PoolKind.PDL, PoolKind.PWH, PoolKind.PWL,
        PoolKind.SWING_H, PoolKind.SWING_L,
    }
    # Idempotent: same state, later ts -> no duplicates, no ts refresh.
    lm.update_from_aggregator(mtf, 2000)
    assert len(lm) == 8
    assert all(p.ts_formed == 1000 for p in lm.pools)

    # New PDH next day: added alongside the old one.
    mtf.prev_day_high = 111.0
    lm.update_from_aggregator(mtf, 3000)
    assert len(lm) == 9
    pdhs = [p for p in lm.pools if p.kind == PoolKind.PDH]
    assert [p.price for p in pdhs] == [110.0, 111.0]

    # New H4 swing at the same price as an existing swing pool:
    # dedupe refresh, no growth.
    mtf.h4.swing_high_ts = 900
    lm.update_from_aggregator(mtf, 4000)
    assert len(lm) == 9
    swing_h_108 = [p for p in lm.pools
                   if p.kind == PoolKind.SWING_H and p.price == 108.0]
    assert len(swing_h_108) == 1 and swing_h_108[0].ts_formed == 4000

    # Swing reset re-arms the tracker.
    mtf.h4.swing_low, mtf.h4.swing_low_ts = 0.0, 0
    lm.update_from_aggregator(mtf, 5000)
    mtf.h4.swing_low, mtf.h4.swing_low_ts = 93.0, 600
    lm.update_from_aggregator(mtf, 6000)
    assert any(p.kind == PoolKind.SWING_L and p.price == 93.0
               for p in lm.pools)


def test_update_from_aggregator_does_not_unsweep_on_repeat():
    lm = LiquidityMap()
    mtf = stub_mtf()
    mtf.prev_day_high = 110.0
    lm.update_from_aggregator(mtf, 1000)
    lm.mark_swept(111.0, 90.0, 1500)
    lm.update_from_aggregator(mtf, 2000)  # unchanged scalar: no re-add
    assert lm.pools[0].swept


# ----------------------------------------------------------------------
# HTFBias
# ----------------------------------------------------------------------


def bias_mtf(h4_high=110.0, h4_low=90.0, ema_fast=105.0, ema_slow=100.0,
             h4_close=105.0, atr=4.0, bars_closed=50,
             d_high=120.0, d_low=80.0, d_close=110.0):
    return SimpleNamespace(
        h4=SimpleNamespace(
            swing_high=h4_high, swing_low=h4_low,
            ema_fast=ema_fast, ema_slow=ema_slow,
            last_close=h4_close, atr=atr, bars_closed=bars_closed,
        ),
        daily=SimpleNamespace(
            swing_high=d_high, swing_low=d_low, last_close=d_close,
        ),
    )


def test_sign_helper():
    assert sign(0.5) == 1 and sign(-0.5) == -1 and sign(0.0) == 0


def test_bias_valid_range_depth_and_clamping():
    tracker = HTFBias()
    mtf = bias_mtf()
    snap = tracker.compute(mtf, 95.0)
    assert snap.valid
    assert snap.range_high == 110.0 and snap.range_low == 90.0
    assert snap.eq == 100.0
    assert snap.depth == pytest.approx(0.25)
    assert tracker.compute(mtf, 100.0).depth == pytest.approx(0.5)
    assert tracker.compute(mtf, 110.0).depth == pytest.approx(1.0)
    # Beyond the range edge: clamped, documented.
    assert tracker.compute(mtf, 130.0).depth == 1.0
    assert tracker.compute(mtf, 80.0).depth == 0.0


def test_bias_invalid_when_range_too_narrow():
    tracker = HTFBias()
    # Width 0.2 at price 100 = 20 bps < 30 bps floor.
    mtf = bias_mtf(h4_high=100.1, h4_low=99.9)
    snap = tracker.compute(mtf, 100.0)
    assert not snap.valid
    assert snap.bias == 0.0
    assert snap.eq == pytest.approx(100.0)
    assert snap.depth == pytest.approx(0.5)
    # 29 bps wide invalid, 31 bps wide valid (30 bps floor; exact
    # boundary avoided -- 100.3-100.0 is 29.999... bps in float).
    mtf = bias_mtf(h4_high=100.29, h4_low=100.0)
    assert not tracker.compute(mtf, 100.0).valid
    mtf = bias_mtf(h4_high=100.31, h4_low=100.0)
    assert tracker.compute(mtf, 100.0).valid


def test_bias_invalid_without_swings():
    tracker = HTFBias()
    snap = tracker.compute(bias_mtf(h4_high=0.0, h4_low=0.0), 100.0)
    assert not snap.valid and snap.bias == 0.0
    assert snap.eq == 0.0 and snap.depth == 0.0
    # Crossed / degenerate swings.
    snap = tracker.compute(bias_mtf(h4_high=90.0, h4_low=110.0), 100.0)
    assert not snap.valid and snap.bias == 0.0
    snap = tracker.compute(bias_mtf(), 0.0)
    assert not snap.valid and snap.bias == 0.0


def test_bias_score_components():
    tracker = HTFBias()
    # EMA up (+1), H4 close above EQ (+1), daily close above daily
    # EQ=100 (+0.5), no BOS -> +2.5.
    assert tracker.compute(bias_mtf(), 100.0).bias == pytest.approx(2.5)
    # All flipped -> -2.5.
    mtf = bias_mtf(ema_fast=95.0, ema_slow=100.0, h4_close=95.0, d_close=90.0)
    assert tracker.compute(mtf, 100.0).bias == pytest.approx(-2.5)
    # Flat EMA / close exactly at EQ contribute 0.
    mtf = bias_mtf(ema_fast=100.0, ema_slow=100.0, h4_close=100.0,
                   d_close=100.0)
    assert tracker.compute(mtf, 100.0).bias == 0.0


def test_bias_daily_term_absent_without_daily_swings():
    tracker = HTFBias()
    mtf = bias_mtf(d_high=0.0, d_low=0.0, d_close=0.0)
    assert tracker.compute(mtf, 100.0).bias == pytest.approx(2.0)
    # Degenerate daily pair also contributes nothing.
    mtf = bias_mtf(d_high=80.0, d_low=120.0)
    assert tracker.compute(mtf, 100.0).bias == pytest.approx(2.0)


def _prime_tracker(tracker, mtf, close=105.0):
    """One H4 close that stores the swing pair as break levels."""
    mtf.h4.bars_closed += 1
    tracker.on_h4_close(Bar(0, close, close + 1, close - 1, close, 1.0), mtf)


def test_bos_up_sets_and_adds_to_bias():
    tracker = HTFBias()
    mtf = bias_mtf()  # swing_high 110, atr 4
    _prime_tracker(tracker, mtf, close=105.0)
    assert tracker.compute(mtf, 100.0).bos_direction == 0
    # Close crosses 110 with body 3 >= 0.5*ATR=2.
    mtf.h4.bars_closed += 1
    bos = tracker.on_h4_close(Bar(0, 108.0, 111.5, 107.5, 111.0, 1.0), mtf)
    assert bos == 1
    snap = tracker.compute(mtf, 100.0)
    assert snap.bos_direction == 1
    assert snap.bias == pytest.approx(3.5)  # 2.5 + BOS


def test_bos_requires_displacement_body():
    tracker = HTFBias()
    mtf = bias_mtf()
    _prime_tracker(tracker, mtf, close=105.0)
    mtf.h4.bars_closed += 1
    # Crosses 110 but body 0.1 << 0.5*ATR: no BOS.
    bos = tracker.on_h4_close(Bar(0, 110.4, 110.6, 110.3, 110.5, 1.0), mtf)
    assert bos == 0
    assert tracker.compute(mtf, 100.0).bos_direction == 0


def test_bos_uses_swing_known_before_close():
    tracker = HTFBias()
    mtf = bias_mtf()  # swing_high 110 stored by priming close
    _prime_tracker(tracker, mtf, close=105.0)
    # This close confirms a *new* higher swing (115) in the aggregator,
    # but the break level is the previously known 110.
    mtf.h4.swing_high = 115.0
    mtf.h4.bars_closed += 1
    bos = tracker.on_h4_close(Bar(0, 108.0, 111.5, 107.5, 111.0, 1.0), mtf)
    assert bos == 1


def test_bos_down_mirror():
    tracker = HTFBias()
    mtf = bias_mtf(ema_fast=95.0, ema_slow=100.0, h4_close=95.0, d_close=90.0)
    _prime_tracker(tracker, mtf, close=95.0)
    mtf.h4.bars_closed += 1
    # Crosses swing_low 90 downward, body 3 >= 2.
    bos = tracker.on_h4_close(Bar(0, 92.0, 92.5, 88.5, 89.0, 1.0), mtf)
    assert bos == -1
    snap = tracker.compute(mtf, 100.0)
    assert snap.bos_direction == -1
    assert snap.bias == pytest.approx(-3.5)


def test_bos_staleness_after_10_h4_bars():
    tracker = HTFBias()
    mtf = bias_mtf()
    _prime_tracker(tracker, mtf, close=105.0)
    mtf.h4.bars_closed += 1
    tracker.on_h4_close(Bar(0, 108.0, 111.5, 107.5, 111.0, 1.0), mtf)
    bos_bar = mtf.h4.bars_closed
    # Staying above the swing does not refresh the BOS (crossing event).
    for _ in range(10):
        mtf.h4.bars_closed += 1
        tracker.on_h4_close(Bar(0, 111.0, 112.0, 110.5, 111.5, 1.0), mtf)
    assert mtf.h4.bars_closed - bos_bar == 10
    assert tracker.compute(mtf, 100.0).bos_direction == 1  # age 10: live
    mtf.h4.bars_closed += 1
    tracker.on_h4_close(Bar(0, 111.0, 112.0, 110.5, 111.5, 1.0), mtf)
    snap = tracker.compute(mtf, 100.0)
    assert snap.bos_direction == 0  # age 11: stale
    assert snap.bias == pytest.approx(2.5)


def test_bos_opposite_crossing_replaces():
    tracker = HTFBias()
    mtf = bias_mtf()
    _prime_tracker(tracker, mtf, close=105.0)
    mtf.h4.bars_closed += 1
    tracker.on_h4_close(Bar(0, 108.0, 111.5, 107.5, 111.0, 1.0), mtf)
    assert tracker.compute(mtf, 100.0).bos_direction == 1
    # Price returns inside, then crosses the swing low: BOS flips.
    mtf.h4.bars_closed += 1
    tracker.on_h4_close(Bar(0, 100.0, 101.0, 99.0, 100.0, 1.0), mtf)
    mtf.h4.bars_closed += 1
    bos = tracker.on_h4_close(Bar(0, 92.0, 92.5, 88.5, 89.0, 1.0), mtf)
    assert bos == -1
    assert tracker.compute(mtf, 100.0).bos_direction == -1
