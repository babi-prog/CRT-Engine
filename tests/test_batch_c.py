"""Batch C (Integrity): DST sessions, bar validation, gap rollover, v1 timing."""

import datetime
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.aggregator import (
    AggregatorStepResult,
    Bar,
    HTFLevels,
    M5Aggregator,
    StreamingBarAggregator,
    validate_m1_bar,
)
from core.engine import (
    CRT3CandleEngine,
    CRTConfig,
    CausalFractalTracker,
    StreamingCRTState,
)


def _ts(year, month, day, hour=0, minute=0):
    return int(
        datetime.datetime(year, month, day, hour, minute, tzinfo=datetime.timezone.utc).timestamp()
    )


def _session_engine(session_filter):
    return StreamingCRTState(CRTConfig(session_filter=session_filter))


# ---------------------------------------------------------------------------
# 1. DST-aware session filters
# ---------------------------------------------------------------------------

def test_ny_session_summer_matches_legacy_utc_window():
    eng = _session_engine("ny")
    # EDT (UTC-4): 09:30-12:30 NY == 13:30-16:30 UTC, as hardcoded before.
    assert not eng._in_session(_ts(2026, 7, 1, 13, 29))
    assert eng._in_session(_ts(2026, 7, 1, 13, 30))
    assert eng._in_session(_ts(2026, 7, 1, 16, 29))
    assert not eng._in_session(_ts(2026, 7, 1, 16, 30))


def test_ny_session_winter_shifts_one_hour_utc():
    eng = _session_engine("ny")
    # EST (UTC-5): 09:30-12:30 NY == 14:30-17:30 UTC.
    assert not eng._in_session(_ts(2026, 1, 15, 13, 30))
    assert not eng._in_session(_ts(2026, 1, 15, 14, 29))
    assert eng._in_session(_ts(2026, 1, 15, 14, 30))
    assert eng._in_session(_ts(2026, 1, 15, 17, 29))
    assert not eng._in_session(_ts(2026, 1, 15, 17, 30))


def test_london_session_summer_and_winter():
    eng = _session_engine("london_ny")
    # BST (UTC+1): 08:00-11:00 London == 07:00-10:00 UTC, as hardcoded before.
    assert not eng._in_session(_ts(2026, 7, 1, 6, 59))
    assert eng._in_session(_ts(2026, 7, 1, 7, 0))
    assert eng._in_session(_ts(2026, 7, 1, 9, 59))
    assert not eng._in_session(_ts(2026, 7, 1, 10, 0))
    # GMT (UTC+0): 08:00-11:00 London == 08:00-11:00 UTC.
    assert not eng._in_session(_ts(2026, 1, 15, 7, 0))
    assert eng._in_session(_ts(2026, 1, 15, 8, 0))
    assert eng._in_session(_ts(2026, 1, 15, 10, 59))
    assert not eng._in_session(_ts(2026, 1, 15, 11, 0))


def test_session_dst_transition_weekends():
    ny = _session_engine("ny")
    london_ny = _session_engine("london_ny")
    # US spring forward 2026-03-08: Sat EST, Sun EDT.
    assert not ny._in_session(_ts(2026, 3, 7, 13, 30))
    assert ny._in_session(_ts(2026, 3, 7, 14, 30))
    assert not ny._in_session(_ts(2026, 3, 8, 12, 30))
    assert ny._in_session(_ts(2026, 3, 8, 13, 30))
    # EU spring forward 2026-03-29: Sat GMT, Sun BST.
    assert not london_ny._in_session(_ts(2026, 3, 28, 7, 0))
    assert london_ny._in_session(_ts(2026, 3, 28, 8, 0))
    assert not london_ny._in_session(_ts(2026, 3, 29, 6, 0))
    assert london_ny._in_session(_ts(2026, 3, 29, 7, 0))
    # EU fall back 2026-10-25: Sat BST, Sun GMT.
    assert london_ny._in_session(_ts(2026, 10, 24, 7, 0))
    assert not london_ny._in_session(_ts(2026, 10, 25, 7, 0))
    assert london_ny._in_session(_ts(2026, 10, 25, 8, 0))
    # US fall back 2026-11-01: Sat EDT, Sun EST.
    assert ny._in_session(_ts(2026, 10, 31, 13, 30))
    assert not ny._in_session(_ts(2026, 11, 1, 13, 30))
    assert ny._in_session(_ts(2026, 11, 1, 14, 30))


def test_session_all_always_true():
    eng = _session_engine("all")
    assert eng._in_session(_ts(2026, 1, 15, 3, 0))
    assert eng._in_session(0)


# ---------------------------------------------------------------------------
# 2. Bar validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bar",
    [
        (30, 100.0, 101.0, 99.0, 100.0, 1.0),          # not minute-aligned
        (0, 100.0, 101.0, 99.0, math.nan, 1.0),        # NaN close
        (0, 100.0, math.inf, 99.0, 100.0, 1.0),        # inf high
        (0, 0.0, 101.0, 99.0, 100.0, 1.0),             # zero open
        (0, 100.0, 101.0, -1.0, 100.0, 1.0),           # negative low
        (0, 100.0, 100.5, 99.0, 101.0, 1.0),           # high < close
        (0, 100.0, 101.0, 100.5, 101.0, 1.0),          # low > open
        (0, 100.0, 101.0, 99.0, 100.0, -1.0),          # negative volume
    ],
)
def test_validate_m1_bar_rejects_invalid(bar):
    assert not validate_m1_bar(*bar)


def test_validate_m1_bar_accepts_zero_volume():
    assert validate_m1_bar(0, 100.0, 101.0, 99.0, 100.0, 0.0)


def test_streaming_aggregator_skips_invalid_and_counts():
    agg = StreamingBarAggregator()
    agg.step(0, 100.0, 105.0, 95.0, 102.0, 10.0)
    bad = agg.step(60, 102.0, 101.0, 100.0, 105.0, 10.0)  # high < close
    assert bad.bar_skipped
    assert bad.closed_5m is None and bad.closed_4h is None
    assert not bad.new_5m_opened and not bad.new_4h_opened
    assert agg.invalid_bars_skipped == 1
    # Next valid bars aggregate as if the corrupt bar never existed.
    agg.step(120, 102.0, 108.0, 101.0, 107.0, 20.0)
    res = agg.step(300, 107.0, 110.0, 106.0, 109.0, 5.0)
    assert res.closed_5m is not None
    assert res.closed_5m.high == 108.0
    assert res.closed_5m.volume == 30.0
    assert res.closed_5m.m1_count == 2


def test_streaming_aggregator_skips_duplicate_and_out_of_order():
    agg = StreamingBarAggregator()
    agg.step(0, 100.0, 105.0, 95.0, 102.0, 10.0)
    agg.step(60, 102.0, 106.0, 101.0, 104.0, 10.0)
    dup = agg.step(60, 104.0, 120.0, 90.0, 119.0, 99.0)
    assert dup.bar_skipped
    ooo = agg.step(0, 100.0, 130.0, 80.0, 129.0, 99.0)
    assert ooo.bar_skipped
    assert agg.duplicate_or_out_of_order_skipped == 2
    res = agg.step(300, 104.0, 107.0, 103.0, 106.0, 5.0)
    assert res.closed_5m.high == 106.0  # duplicate extremes never landed
    assert res.closed_5m.m1_count == 2


def test_gap_seconds_and_large_gap_flags():
    agg = StreamingBarAggregator()
    first = agg.step(0, 100.0, 101.0, 99.0, 100.0, 1.0)
    assert first.gap_seconds == 0 and not first.large_gap
    consecutive = agg.step(60, 100.0, 101.0, 99.0, 100.0, 1.0)
    assert consecutive.gap_seconds == 0
    # Two missing minutes: expected 120, arrived 300.
    gapped = agg.step(300, 100.0, 101.0, 99.0, 100.0, 1.0)
    assert gapped.gap_seconds == 180
    assert not gapped.large_gap
    # Daily 1h maintenance break must not read as a weekend.
    daily = agg.step(300 + 3660, 100.0, 101.0, 99.0, 100.0, 1.0)
    assert daily.gap_seconds == 3600
    assert not daily.large_gap
    weekend = agg.step(300 + 3660 + 49 * 3600, 100.0, 101.0, 99.0, 100.0, 1.0)
    assert weekend.large_gap


def test_m5_aggregator_skips_invalid_and_duplicate():
    agg = M5Aggregator()
    assert agg.update(0, 100.0, 105.0, 95.0, 102.0, 1.0) == ()
    assert agg.update(60, 102.0, 101.0, 100.0, 105.0, 1.0) == ()  # high < close
    assert agg.update(0, 100.0, 105.0, 95.0, 102.0, 1.0) == ()    # duplicate
    assert agg.invalid_bars_skipped == 1
    assert agg.duplicate_or_out_of_order_skipped == 1
    closed = agg.update(300, 102.0, 106.0, 101.0, 104.0, 1.0)
    assert len(closed) == 1
    assert closed[0].m1_count == 1
    assert closed[0].high == 105.0


# ---------------------------------------------------------------------------
# 3. Gap / weekend rollover integrity
# ---------------------------------------------------------------------------

def test_m5_double_close_returns_both_bars_chronological():
    agg = M5Aggregator()
    agg.update(0, 100.0, 105.0, 95.0, 102.0, 1.0)
    agg.update(60, 102.0, 106.0, 101.0, 104.0, 1.0)
    # Gap into bucket 300 landing on its last minute (540): the partial
    # bucket 0 and the single-bar bucket 300 both close on this bar.
    closed = agg.update(540, 104.0, 108.0, 103.0, 107.0, 1.0)
    assert [b.bucket_ts for b in closed] == [0, 300]
    assert closed[0].m1_count == 2
    assert closed[1].m1_count == 1


def _feed_m5_bucket(agg, bucket_ts, high, low, minutes=5):
    out = ()
    for m in range(minutes):
        out = agg.update(
            bucket_ts + m * 60, 100.0, high, low, 100.0, 1.0,
            bucket_ts, m == 4,
        )
    return out


def test_m5_fractal_not_confirmed_across_missing_bucket():
    agg = M5Aggregator()
    _feed_m5_bucket(agg, 0, 105.0, 95.0)
    _feed_m5_bucket(agg, 300, 120.0, 90.0)   # candidate peak
    _feed_m5_bucket(agg, 900, 110.0, 92.0)   # bucket 600 missing
    assert agg.last_fractal_high is None
    assert agg.last_fractal_low is None


def test_m5_fractal_not_confirmed_on_partial_mid():
    agg = M5Aggregator()
    _feed_m5_bucket(agg, 0, 105.0, 95.0)
    _feed_m5_bucket(agg, 300, 120.0, 90.0, minutes=3)  # partial mid
    _feed_m5_bucket(agg, 600, 110.0, 92.0)
    assert agg.last_fractal_high is None
    assert agg.last_fractal_low is None


def test_causal_fractal_tracker_consecutive_and_complete_center():
    tracker = CausalFractalTracker(3)
    tracker.update(Bar(0, 100.0, 105.0, 95.0, 102.0, 1.0, m1_count=5))
    tracker.update(Bar(300, 102.0, 120.0, 90.0, 110.0, 1.0, m1_count=5))
    high, low = tracker.update(Bar(600, 110.0, 112.0, 92.0, 108.0, 1.0, m1_count=5))
    assert high == 120.0 and low == 90.0

    gapped = CausalFractalTracker(3)
    gapped.update(Bar(0, 100.0, 105.0, 95.0, 102.0, 1.0, m1_count=5))
    gapped.update(Bar(300, 102.0, 120.0, 90.0, 110.0, 1.0, m1_count=5))
    high, _ = gapped.update(Bar(900, 110.0, 112.0, 92.0, 108.0, 1.0, m1_count=5))
    assert high is None

    partial = CausalFractalTracker(3)
    partial.update(Bar(0, 100.0, 105.0, 95.0, 102.0, 1.0, m1_count=5))
    partial.update(Bar(300, 102.0, 120.0, 90.0, 110.0, 1.0, m1_count=3))
    high, _ = partial.update(Bar(600, 110.0, 112.0, 92.0, 108.0, 1.0, m1_count=5))
    assert high is None

    # m1_count == 0 (directly constructed) is treated as complete.
    unknown = CausalFractalTracker(3)
    unknown.update(Bar(0, 100.0, 105.0, 95.0, 102.0, 1.0))
    unknown.update(Bar(300, 102.0, 120.0, 90.0, 110.0, 1.0))
    high, _ = unknown.update(Bar(600, 110.0, 112.0, 92.0, 108.0, 1.0))
    assert high == 120.0


def _arm_v2_waiting_ltf_mss(eng):
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)
    eng.step(Bar(0, 120.0, 120.0, 120.0, 120.0, 1.0), AggregatorStepResult(new_4h_opened=True))
    eng.step(Bar(14400, 120.0, 120.0, 120.0, 120.0, 1.0), AggregatorStepResult(closed_4h=c1, new_4h_opened=True))
    eng.step(Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0), AggregatorStepResult(closed_4h=c2, new_4h_opened=True))
    assert eng.state == "WAITING_LTF_MSS"
    for ts in (28860, 28920, 28980, 29040):
        eng.step(Bar(ts, 111.0, 112.0, 105.0, 111.0, 1.0), AggregatorStepResult())
    for ts, h, l in [(29100, 113.0, 102.0), (29160, 116.0, 104.0), (29220, 115.0, 108.0),
                     (29280, 114.0, 109.0), (29340, 114.0, 109.0)]:
        eng.step(Bar(ts, 111.0, h, l, 113.0, 1.0), AggregatorStepResult())
    for ts in (29400, 29460, 29520, 29580, 29640):
        eng.step(Bar(ts, 113.0, 114.0, 106.0, 112.0, 1.0), AggregatorStepResult())
    assert eng.m5_aggregator.last_fractal_high == pytest.approx(116.0)


def test_v2_partial_m5_close_does_not_trigger_mss():
    eng = CRT3CandleEngine(
        CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", min_rr=1.0, zero_friction=True)
    )
    _arm_v2_waiting_ltf_mss(eng)
    # Partial bucket 29700 closes above the fractal high on gap rollover:
    # must not trigger.
    eng.step(Bar(29700, 113.0, 118.0, 112.0, 117.0, 1.0), AggregatorStepResult())
    eng.step(Bar(29760, 117.0, 118.0, 116.0, 117.0, 1.0), AggregatorStepResult())
    eng.step(Bar(30000, 117.0, 118.0, 116.0, 117.0, 1.0), AggregatorStepResult())
    assert eng.state == "WAITING_LTF_MSS"
    # The subsequent complete bucket closing above the fractal triggers.
    for ts in (30060, 30120, 30180, 30240):
        eng.step(Bar(ts, 117.0, 118.0, 116.0, 117.0, 1.0), AggregatorStepResult())
    assert eng.state == "PENDING_LTF_OPEN"


def _v1_swept_bear_engine():
    eng = StreamingCRTState(CRTConfig(min_rr=1.0, zero_friction=True))
    htf = HTFLevels(p4h_high=200.0, p4h_low=100.0, p4h_eq=150.0, p4h_open_ts=0)
    for ts, o, h, l, c in [
        (0, 172.0, 175.0, 171.0, 174.0),
        (300, 174.0, 176.0, 170.0, 173.0),
        (600, 173.0, 178.0, 172.0, 177.0),
    ]:
        eng.step(Bar(ts, o, h, l, c, 10.0), AggregatorStepResult(closed_5m=Bar(ts, o, h, l, c, 10.0), htf_levels=htf))
    m5_sweep = Bar(900, 180.0, 205.0, 178.0, 202.0, 50.0)
    eng.step(m5_sweep, AggregatorStepResult(closed_5m=m5_sweep, htf_levels=htf))
    assert eng.state == "SWEPT_BEAR"
    return eng, htf


def test_v1_partial_m5_does_not_confirm_mss():
    eng, htf = _v1_swept_bear_engine()
    partial_mss = Bar(1200, 185.0, 186.0, 164.0, 165.0, 50.0, m1_count=3)
    eng.step(
        Bar(1500, 165.0, 166.0, 164.0, 165.0, 5.0),
        AggregatorStepResult(closed_5m=partial_mss, new_5m_opened=True, htf_levels=htf),
    )
    assert eng.state == "SWEPT_BEAR"
    complete_mss = Bar(1500, 185.0, 186.0, 164.0, 165.0, 50.0, m1_count=5)
    eng.step(
        Bar(1800, 165.0, 166.0, 164.0, 165.0, 5.0),
        AggregatorStepResult(closed_5m=complete_mss, new_5m_opened=True, htf_levels=htf),
    )
    assert eng.state == "IN_TRADE"
    assert eng._entry_ts == 1800


def test_v2_weekend_gap_resets_pair_and_pending():
    eng = CRT3CandleEngine(
        CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", min_rr=1.0, zero_friction=True)
    )
    _arm_v2_waiting_ltf_mss(eng)
    pre_gap_close = Bar(28800, 110.0, 130.0, 90.0, 115.0, 10.0)
    eng.step(
        Bar(200000, 115.0, 116.0, 114.0, 115.0, 1.0),
        AggregatorStepResult(closed_4h=pre_gap_close, new_4h_opened=True, large_gap=True, gap_seconds=170000),
    )
    assert eng.state == "IDLE"
    assert eng._c1 is None and eng._c2 is None
    # One fresh post-gap close is not a pair yet.
    post1 = Bar(201600, 120.0, 200.0, 100.0, 180.0, 10.0)
    eng.step(
        Bar(216000, 180.0, 181.0, 179.0, 180.0, 1.0),
        AggregatorStepResult(closed_4h=post1, new_4h_opened=True),
    )
    assert eng.state == "IDLE"
    # Second consecutive fresh close forms the pair and evaluates.
    post2 = Bar(216000, 120.0, 125.0, 80.0, 110.0, 10.0)
    eng.step(
        Bar(230400, 110.0, 112.0, 105.0, 111.0, 1.0),
        AggregatorStepResult(closed_4h=post2, new_4h_opened=True),
    )
    assert eng.state == "WAITING_LTF_MSS"


def test_v1_weekend_gap_clears_swept_and_stale_htf():
    eng, htf = _v1_swept_bear_engine()
    eng.step(
        Bar(200000, 180.0, 181.0, 179.0, 180.0, 1.0),
        AggregatorStepResult(new_4h_opened=True, htf_levels=htf, large_gap=True, gap_seconds=170000),
    )
    assert eng.state == "IDLE"
    assert eng.purge_extreme is None
    assert eng._prev_5m_close is None
    assert eng.fractal_tracker.last_swing_low is None
    # Sweep against stale pre-gap levels is ignored.
    m5_sweep = Bar(200100, 180.0, 205.0, 178.0, 202.0, 50.0)
    eng.step(
        Bar(200400, 202.0, 203.0, 201.0, 202.0, 1.0),
        AggregatorStepResult(closed_5m=m5_sweep, new_5m_opened=True, htf_levels=htf),
    )
    assert eng.state == "IDLE"
    # Fresh levels (new 4h bucket) drive sweeps again.
    fresh = HTFLevels(p4h_high=200.0, p4h_low=100.0, p4h_eq=150.0, p4h_open_ts=201600)
    eng.step(
        Bar(200700, 202.0, 203.0, 201.0, 202.0, 1.0),
        AggregatorStepResult(closed_5m=m5_sweep, new_5m_opened=True, htf_levels=fresh),
    )
    assert eng.state == "SWEPT_BEAR"


def test_closed_4h_emitted_once_across_weekend():
    agg = StreamingBarAggregator(ny_anchor_hour_offset=0)
    ts_fri_1600 = 1710532800
    ts_fri_1659 = 1710536340
    ts_sun_1800 = 1710712800
    agg.step(ts_fri_1600, 100.0, 110.0, 98.0, 105.0, 50.0)
    agg.step(ts_fri_1659, 105.0, 115.0, 95.0, 108.0, 50.0)
    res_sun = agg.step(ts_sun_1800, 112.0, 120.0, 110.0, 118.0, 60.0)
    assert res_sun.large_gap
    assert res_sun.closed_4h is not None
    assert res_sun.closed_4h.m1_count == 2
    assert res_sun.closed_5m is not None
    assert res_sun.closed_5m.m1_count == 1
    res_next = agg.step(ts_sun_1800 + 60, 118.0, 121.0, 117.0, 120.0, 10.0)
    assert res_next.closed_4h is None
    assert not res_next.large_gap
    b5, b4 = agg.flush()
    assert b5 is not None and b4 is not None
    assert agg.flush() == (None, None)


# ---------------------------------------------------------------------------
# 4. v1 MSS 5-minute delay fix
# ---------------------------------------------------------------------------

def test_v1_mss_entry_fills_at_first_m1_of_next_bucket():
    eng, htf = _v1_swept_bear_engine()
    m5_mss = Bar(1200, 185.0, 186.0, 164.0, 165.0, 50.0)
    # Aggregator delivers closed_5m (bucket 1200) on the first M1 of the
    # next bucket (1500): the market entry must fill at 1500, not 1800.
    eng.step(
        Bar(1500, 165.0, 166.0, 164.0, 165.0, 5.0),
        AggregatorStepResult(closed_5m=m5_mss, new_5m_opened=True, htf_levels=htf),
    )
    assert eng.state == "IN_TRADE"
    assert eng._side == "SHORT"
    assert eng._entry_ts == 1500
    assert eng._entry_price == pytest.approx(165.0)
