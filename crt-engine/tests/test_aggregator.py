import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.aggregator import Bar, HTFLevels, AggregatorStepResult, StreamingBarAggregator
from core.telemetry import get_peak_rss_mb, enforce_rss_budget


def test_5m_aggregation_and_zero_lookahead():
    agg = StreamingBarAggregator()
    bars = [
        (0, 100.0, 105.0, 95.0, 102.0, 10.0),
        (60, 102.0, 108.0, 101.0, 107.0, 20.0),
        (120, 107.0, 107.0, 90.0, 92.0, 15.0),
        (180, 92.0, 99.0, 91.0, 98.0, 25.0),
        (240, 98.0, 104.0, 97.0, 103.0, 30.0),
    ]
    for i, b in enumerate(bars):
        res = agg.step(b[0], b[1], b[2], b[3], b[4], b[5])
        assert res.closed_5m is None
        assert res.new_5m_opened is (i == 0)

    res6 = agg.step(300, 103.0, 110.0, 102.0, 109.0, 50.0)
    assert res6.new_5m_opened is True
    assert res6.closed_5m is not None
    c5 = res6.closed_5m
    assert c5.ts_open == 0
    assert c5.open == 100.0
    assert c5.high == 108.0
    assert c5.low == 90.0
    assert c5.close == 103.0
    assert c5.volume == 100.0


def test_dst_shifts_march_and_november():
    agg_mar = StreamingBarAggregator(ny_anchor_hour_offset=0)
    ts_00_ny = 1710046800
    ts_01_ny = 1710050400
    ts_04_ny = 1710057600

    r1 = agg_mar.step(ts_00_ny, 10.0, 15.0, 9.0, 12.0, 100.0)
    assert r1.new_4h_opened is True
    assert r1.closed_4h is None
    assert r1.htf_levels is None

    r2 = agg_mar.step(ts_01_ny, 12.0, 18.0, 11.0, 16.0, 200.0)
    assert r2.closed_4h is None

    r3 = agg_mar.step(ts_04_ny, 16.0, 20.0, 15.0, 19.0, 150.0)
    assert r3.new_4h_opened is True
    assert r3.closed_4h is not None
    assert r3.closed_4h.ts_open == ts_00_ny
    assert r3.closed_4h.high == 18.0
    assert r3.closed_4h.low == 9.0
    assert r3.closed_4h.close == 16.0
    assert r3.closed_4h.volume == 300.0
    assert r3.htf_levels is not None
    assert r3.htf_levels.p4h_high == 18.0
    assert r3.htf_levels.p4h_low == 9.0
    assert r3.htf_levels.p4h_eq == 13.5
    assert r3.htf_levels.p4h_open_ts == ts_00_ny

    agg_nov = StreamingBarAggregator(ny_anchor_hour_offset=0)
    ts_nov_00 = 1730606400
    ts_nov_02 = 1730617200
    ts_nov_04 = 1730624400

    nr1 = agg_nov.step(ts_nov_00, 50.0, 55.0, 48.0, 52.0, 100.0)
    assert nr1.new_4h_opened is True
    assert nr1.closed_4h is None

    nr2 = agg_nov.step(ts_nov_02, 52.0, 60.0, 51.0, 58.0, 150.0)
    assert nr2.closed_4h is None

    nr3 = agg_nov.step(ts_nov_04, 58.0, 62.0, 56.0, 60.0, 120.0)
    assert nr3.closed_4h is not None
    assert nr3.closed_4h.ts_open == ts_nov_00
    assert nr3.closed_4h.high == 60.0
    assert nr3.closed_4h.low == 48.0
    assert nr3.closed_4h.close == 58.0
    assert nr3.closed_4h.volume == 250.0
    assert nr3.htf_levels.p4h_eq == 54.0


def test_friday_to_sunday_gap_handling():
    agg = StreamingBarAggregator(ny_anchor_hour_offset=0)
    ts_fri_1600 = 1710532800
    ts_fri_1659 = 1710536340
    ts_sun_1800 = 1710712800

    agg.step(ts_fri_1600, 100.0, 110.0, 98.0, 105.0, 50.0)
    agg.step(ts_fri_1659, 105.0, 115.0, 95.0, 108.0, 50.0)

    res_sun = agg.step(ts_sun_1800, 112.0, 120.0, 110.0, 118.0, 60.0)

    assert res_sun.closed_4h is not None
    assert res_sun.closed_4h.ts_open == ts_fri_1600
    assert res_sun.closed_4h.high == 115.0
    assert res_sun.closed_4h.low == 95.0
    assert res_sun.closed_4h.close == 108.0
    assert res_sun.closed_4h.volume == 100.0

    assert res_sun.htf_levels is not None
    assert res_sun.htf_levels.p4h_high == 115.0
    assert res_sun.htf_levels.p4h_low == 95.0
    assert res_sun.htf_levels.p4h_eq == 105.0
    assert res_sun.htf_levels.p4h_open_ts == ts_fri_1600

    assert res_sun.new_4h_opened is True
    assert agg._curr_4h_start_utc == 1710705600
    assert agg._next_4h_start_utc == 1710720000

    assert res_sun.closed_5m is not None
    assert res_sun.closed_5m.ts_open == (ts_fri_1659 // 300) * 300
    assert res_sun.new_5m_opened is True


def test_50k_synthetic_m1_rss_budget():
    agg = StreamingBarAggregator(ny_anchor_hour_offset=0)
    start_ts = 1704067200
    for i in range(50000):
        ts = start_ts + i * 60
        agg.step(ts, 100.0, 105.0, 95.0, 102.0, 1.0)
    peak_mb = enforce_rss_budget(limit_mb=120.0, strict=True)
    assert peak_mb < 120.0
