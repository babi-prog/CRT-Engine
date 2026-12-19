"""H4 intraday momentum event study tests (freeze 2026-12-19)."""

import datetime
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "research"))

from h1_breakout_event_study import sign_flip_p  # noqa: E402
from h4_momentum_event_study import (  # noqa: E402
    H4Collector, analyze, direction_of, passes_filter, run_study,
    week_block_bootstrap,
)

NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")


def _weekdays(start, n):
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += datetime.timedelta(days=1)
    return days


def _feed_day(collector, day, r_london_bps=40.0, ny_move_bps=40.0,
              entry_delay_min=0, london_bars=180):
    """London session with given return, NY continuation from entry."""
    open_px = 2000.0
    close_px = open_px * (1 + r_london_bps / 1e4)
    start = datetime.datetime.combine(day, datetime.time(8, 0), tzinfo=LONDON)
    ts0 = int(start.timestamp())
    for i in range(london_bars):
        frac = i / max(1, london_bars - 1)
        price = open_px + (close_px - open_px) * frac
        o = open_px if i == 0 else price
        collector.feed(ts0 + i * 60, o, max(o, price), min(o, price), price)
    entry = close_px
    target = entry * (1 + ny_move_bps / 1e4)
    ny_start = datetime.datetime.combine(
        day, datetime.time(9, 30), tzinfo=NY)
    ts_ny = int(ny_start.timestamp()) + entry_delay_min * 60
    for i in range(190 - entry_delay_min):
        minutes_from_open = entry_delay_min + i
        frac = min(1.0, minutes_from_open / 120.0)
        price = entry + (target - entry) * frac
        if minutes_from_open == 0:
            price = entry
        collector.feed(ts_ny + i * 60, price, price, price, price)


def _analyze_all(collector, days):
    first = int(datetime.datetime.combine(
        days[0], datetime.time(0, 0), tzinfo=LONDON).timestamp())
    last = int(datetime.datetime.combine(
        days[-1] + datetime.timedelta(days=1), datetime.time(0, 0),
        tzinfo=LONDON).timestamp())
    return analyze(collector, first, last, segment="all",
                   permutations=2000, bootstrap_resamples=2000)


def test_planted_momentum_detected():
    collector = H4Collector()
    days = _weekdays(datetime.date(2024, 1, 8), 40)
    for i, day in enumerate(days):
        _feed_day(collector, day, r_london_bps=40.0,
                  ny_move_bps=35.0 + (i % 5))
    collector.flush()
    result = _analyze_all(collector, days)
    assert result["n_eligible_days"] == 40
    assert result["n_events"] == 40
    assert result["n_long"] == 40 and result["n_short"] == 0
    primary = result["horizons"]["120"]
    assert primary["gross"]["mean_bps"] > 30
    assert primary["net15"]["mean_bps"] > 15
    assert result["sign_flip_p_primary_net15"] < 0.01
    corr = result["descriptive_correlation"]
    assert corr["n_days"] == 40  # R constant -> r may be None; labelled
    assert "not a test" in corr["label"]


def test_filter_boundary_and_direction():
    assert passes_filter(25.0) and passes_filter(-25.0)
    assert not passes_filter(24.9) and not passes_filter(-24.9)
    assert direction_of(25.0) == 1 and direction_of(-25.0) == -1
    collector = H4Collector()
    day = datetime.date(2024, 1, 8)
    _feed_day(collector, day, r_london_bps=25.0, ny_move_bps=30.0)
    _feed_day(collector, datetime.date(2024, 1, 9),
              r_london_bps=-40.0, ny_move_bps=-40.0)
    _feed_day(collector, datetime.date(2024, 1, 10),
              r_london_bps=10.0, ny_move_bps=30.0)
    collector.flush()
    result = _analyze_all(collector, _weekdays(day, 3))
    assert result["n_eligible_days"] == 3
    assert result["n_filtered"] == 2
    assert result["n_long"] == 1 and result["n_short"] == 1
    # Short continuation: NY falls, signed return positive.
    assert result["short_horizons"]["120"]["gross"]["mean_bps"] > 30


def test_entry_missing_excluded_and_counted():
    collector = H4Collector()
    day = datetime.date(2024, 1, 8)
    _feed_day(collector, day, entry_delay_min=10)  # first bar 09:40 NY
    collector.flush()
    result = _analyze_all(collector, [day])
    assert result["n_filtered"] == 1
    assert result["n_entry_missing"] == 1
    assert result["n_events"] == 0


def test_entry_within_tolerance_accepted():
    collector = H4Collector()
    day = datetime.date(2024, 1, 8)
    _feed_day(collector, day, entry_delay_min=5)  # bar starting 09:35
    collector.flush()
    result = _analyze_all(collector, [day])
    assert result["n_events"] == 1
    assert result["n_entry_missing"] == 0


def test_london_completeness_gate():
    collector = H4Collector()
    day = datetime.date(2024, 1, 8)
    _feed_day(collector, day, london_bars=100)  # 100/180 < 80%
    collector.flush()
    result = _analyze_all(collector, [day])
    assert result["n_eligible_days"] == 0
    assert result["n_events"] == 0


def test_dst_mismatch_week_assignment():
    # 2024-03-15: US on DST (from Mar 10), EU not yet (Mar 31).
    collector = H4Collector()
    day = datetime.date(2024, 3, 15)
    _feed_day(collector, day)
    collector.flush()
    acc = collector.days[day]
    assert acc.dst_mismatch is True
    assert acc.eligible
    assert acc.entry_price is not None
    result = _analyze_all(collector, [day])
    assert result["n_events"] == 1
    # Normal winter day: no mismatch.
    collector2 = H4Collector()
    _feed_day(collector2, datetime.date(2024, 1, 8))
    collector2.flush()
    assert collector2.days[datetime.date(2024, 1, 8)].dst_mismatch is False


def test_train_oos_boundary_and_independence_within_segment():
    collector = H4Collector()
    days = _weekdays(datetime.date(2024, 1, 8), 20)
    for day in days:
        _feed_day(collector, day)
    collector.flush()
    first = int(datetime.datetime.combine(
        days[0], datetime.time(0, 0), tzinfo=LONDON).timestamp())
    last = int(datetime.datetime.combine(
        days[-1] + datetime.timedelta(days=1), datetime.time(0, 0),
        tzinfo=LONDON).timestamp())
    train = analyze(collector, first, last, segment="train",
                    permutations=100, bootstrap_resamples=100)
    oos = analyze(collector, first, last, segment="oos",
                  permutations=100, bootstrap_resamples=100)
    assert train["n_events"] + oos["n_events"] == 20
    assert train["n_events"] > oos["n_events"] > 0
    # A V2 trigger timestamped in OOS must not enter Train independence.
    boundary = first + 0.6 * (last - first)
    collector.v2_triggers.append(
        (int(boundary) + 86400, (days[0], "long")))
    train2 = analyze(collector, first, last, segment="train",
                     permutations=100, bootstrap_resamples=100)
    assert train2["independence"]["v2_trigger_count"] == \
        train["independence"]["v2_trigger_count"]


def test_week_block_bootstrap_sanity():
    collector = H4Collector()
    days = _weekdays(datetime.date(2024, 1, 8), 40)
    for i, day in enumerate(days):
        _feed_day(collector, day, ny_move_bps=20.0 + (i % 7) * 5.0)
    collector.flush()
    events = [d for d in collector.days.values() if d.eligible]
    boot = week_block_bootstrap(events, resamples=2000, seed=42)
    assert boot["n"] == 40 and boot["n_weeks"] >= 8
    assert boot["clustered_se_bps"] > 0
    lo, hi = boot["ci95_bps"]
    assert lo <= boot["mean_net_bps"] <= hi
    assert abs(boot["mde_bps"] - 2.8 * boot["clustered_se_bps"]) < 0.01
    assert boot["mde_gate_bps"] == 4.0


def test_sign_flip_null_not_significant():
    gross = [40.0, -38.0, 35.0, -40.0, 30.0, -32.0, 38.0, -35.0]
    p = sign_flip_p(gross, permutations=2000, seed=42)
    assert p is not None and p > 0.10


def test_parquet_integration(tmp_path):
    rows = {"timestamp": [], "open": [], "high": [], "low": [],
            "close": [], "volume": []}

    class Recorder(H4Collector):
        def feed(self, ts, o, h, l, c):
            rows["timestamp"].append(ts)
            rows["open"].append(o)
            rows["high"].append(h)
            rows["low"].append(l)
            rows["close"].append(c)
            rows["volume"].append(1.0)
            super().feed(ts, o, h, l, c)

    recorder = Recorder()
    for day in _weekdays(datetime.date(2024, 1, 8), 10):
        _feed_day(recorder, day)
    path = tmp_path / "synthetic.parquet"
    pq.write_table(pa.table(rows), path)
    result, events = run_study(str(path), segment="all",
                               permutations=100, bootstrap_resamples=100)
    assert result["n_events"] == 10
    assert len(events) == 10
    assert result["horizons"]["120"]["gross"]["mean_bps"] > 30
    assert result["independence"]["scope"] == "within segment only"
