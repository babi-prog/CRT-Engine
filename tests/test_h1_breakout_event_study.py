"""H1 breakout event study tests (pre-registration frozen 2026-12-19)."""

import datetime
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "research"))

from h0_compression_study import SessionClock, expected_session_minutes  # noqa: E402
from h1_breakout_event_study import (  # noqa: E402
    Event, H1Collector, analyze, breakout_direction, displacement_passes,
    jaccard, run_study, segment_of, sign_flip_p, M5Bar,
)

NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")


def _feed_day(collector, day, breakout=True, displacement=True,
              follow_bps=40.0):
    """Asian 1990-2010, London breakout long with follow-through."""
    asian_start = datetime.datetime.combine(
        day - datetime.timedelta(days=1), datetime.time(19, 0), tzinfo=NY)
    ts0 = int(asian_start.timestamp())
    for i in range(expected_session_minutes("asian", day)):
        h, l = (2010.0, 1990.0) if i == 0 else (2000.0, 2000.0)
        collector.feed(ts0 + i * 60, 2000.0, h, l, 2000.0)
    london_start = datetime.datetime.combine(
        day, datetime.time(8, 0), tzinfo=LONDON)
    ts1 = int(london_start.timestamp())
    if not breakout:
        for i in range(240):
            collector.feed(ts1 + i * 60, 2000.0, 2000.0, 2000.0, 2000.0)
        return
    if displacement:
        # First M5: 2010 -> 2022, body/range = 1.0, range >> ATR.
        for i in range(5):
            o = 2010.0 + i * 2.4
            c = o + 2.4
            collector.feed(ts1 + i * 60, o, c, o, c)
        entry = 2022.0
    else:
        # First M5: small body, tiny range; close exceeds high ~10bps.
        for i in range(5):
            collector.feed(ts1 + i * 60, 2011.5, 2012.0, 2011.0, 2012.0)
        entry = 2012.0
    target = entry * (1 + follow_bps / 1e4)
    for i in range(5, 240):
        frac = min(1.0, (i - 5) / 115.0)
        price = entry + (target - entry) * frac
        collector.feed(ts1 + i * 60, price, price, price, price)


def _weekdays(start, n):
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += datetime.timedelta(days=1)
    return days


def test_planted_breakout_followthrough_detected():
    collector = H1Collector()
    days = _weekdays(datetime.date(2024, 1, 8), 10)
    for day in days:
        _feed_day(collector, day)
    collector.flush()
    assert len(collector.events) == 10
    assert all(ev.displacement for ev in collector.events)
    assert all(ev.direction == 1 for ev in collector.events)
    fwd = [ev.forward_gross_bps[120] for ev in collector.events]
    assert all(v is not None and v > 25 for v in fwd)
    assert sign_flip_p(fwd, permutations=2000, seed=42) < 0.01


def test_breakout_without_displacement_counted_not_primary():
    collector = H1Collector()
    _feed_day(collector, datetime.date(2024, 1, 8), displacement=False)
    collector.flush()
    assert len(collector.events) == 1
    assert collector.events[0].displacement is False


def test_breakout_threshold_boundary():
    # Exactly +5.0 bps above Asian high qualifies; +4.9 does not.
    close_exact = 2010.0 * 1.0005
    direction, exceed = breakout_direction(close_exact, 2010.0, 1990.0)
    assert direction == 1 and abs(exceed - 5.0) < 1e-6
    assert breakout_direction(2010.0 * 1.00049, 2010.0, 1990.0)[0] == 0
    assert breakout_direction(1990.0 * 0.9995, 2010.0, 1990.0)[0] == -1
    assert breakout_direction(2000.0, 2010.0, 1990.0)[0] == 0


def test_first_breakout_per_day_only():
    collector = H1Collector()
    day = datetime.date(2024, 1, 8)
    _feed_day(collector, day)
    collector.flush()
    assert len([e for e in collector.events if e.day == day]) == 1


def test_atr_strictly_prior_excludes_breakout_bar():
    collector = H1Collector()
    _feed_day(collector, datetime.date(2024, 1, 8))
    collector.flush()
    ev = collector.events[0]
    # Breakout M5 range is 12; prior ATR from flat Asian bars is small.
    assert ev.atr20 is not None and ev.atr20 < ev.m5_range
    m5 = M5Bar(0, 2010.0, 2022.0, 2010.0, 2022.0, 5, 240)
    assert displacement_passes(m5, 1.0)
    assert not displacement_passes(m5, None)
    assert not displacement_passes(m5, 100.0)


def test_dst_session_assignment():
    clock = SessionClock()
    # Winter: London 08:00 GMT; Asian night keyed to London date.
    winter_london = datetime.datetime(2024, 1, 8, 8, 30, tzinfo=LONDON)
    session, day, mismatch = clock.classify(int(winter_london.timestamp()))
    assert (session, day) == ("london", datetime.date(2024, 1, 8))
    assert mismatch is False
    # Summer: London 08:30 BST.
    summer_london = datetime.datetime(2024, 7, 8, 8, 30, tzinfo=LONDON)
    session, day, mismatch = clock.classify(int(summer_london.timestamp()))
    assert (session, day) == ("london", datetime.date(2024, 7, 8))
    assert mismatch is False
    # US DST starts before EU: late March mismatch week.
    mismatch_london = datetime.datetime(2024, 3, 25, 8, 30, tzinfo=LONDON)
    session, day, mismatch = clock.classify(int(mismatch_london.timestamp()))
    assert session == "london" and mismatch is True
    # Asian 20:00 NY belongs to next London date.
    asian = datetime.datetime(2024, 1, 7, 20, 0, tzinfo=NY)
    session, day, _ = clock.classify(int(asian.timestamp()))
    assert (session, day) == ("asian", datetime.date(2024, 1, 8))


def test_jaccard_including_kill_case():
    a = {(datetime.date(2024, 1, 8), "long"), (datetime.date(2024, 1, 9), "long")}
    b = {(datetime.date(2024, 1, 8), "long")}
    jac, inter, union = jaccard(a, b)
    assert (inter, union) == (1, 2) and jac == 0.5
    jac, _, _ = jaccard(a, a)
    assert jac == 1.0 and jac > 0.50
    assert jaccard(set(), set())[0] == 0.0


def test_train_oos_boundary_assignment():
    assert segment_of(599, 600.0) == "train"
    assert segment_of(600, 600.0) == "oos"
    collector = H1Collector()
    days = _weekdays(datetime.date(2024, 1, 8), 10)
    for day in days:
        _feed_day(collector, day)
    collector.flush()
    first = int(datetime.datetime.combine(
        days[0], datetime.time(0, 0), tzinfo=LONDON).timestamp())
    last = int(datetime.datetime.combine(
        days[-1] + datetime.timedelta(days=1), datetime.time(0, 0),
        tzinfo=LONDON).timestamp())
    train = analyze(collector, first, last, segment="train",
                    permutations=100)
    oos = analyze(collector, first, last, segment="oos", permutations=100)
    assert train["n_displacement_subset"] + oos["n_displacement_subset"] == 10
    assert train["n_displacement_subset"] >= oos["n_displacement_subset"]


def test_sign_flip_null_not_significant():
    gross = [30.0, -28.0, 25.0, -30.0, 20.0, -22.0, 28.0, -25.0]
    p = sign_flip_p(gross, permutations=2000, seed=42)
    assert p is not None and p > 0.10


def test_parquet_integration(tmp_path):
    rows = {"timestamp": [], "open": [], "high": [], "low": [],
            "close": [], "volume": []}

    class Recorder(H1Collector):
        def feed(self, ts, o, h, l, c):
            rows["timestamp"].append(ts)
            rows["open"].append(o)
            rows["high"].append(h)
            rows["low"].append(l)
            rows["close"].append(c)
            rows["volume"].append(1.0)
            super().feed(ts, o, h, l, c)

    recorder = Recorder()
    for day in _weekdays(datetime.date(2024, 1, 8), 5):
        _feed_day(recorder, day)
    path = tmp_path / "synthetic.parquet"
    pq.write_table(pa.table(rows), path)
    result, events = run_study(str(path), segment="all", permutations=100)
    assert result["n_breakouts"] == 5
    assert result["n_displacement_subset"] == 5
    assert len(events) == 5
    assert result["independence_gate"]["jaccard"] <= 0.50
