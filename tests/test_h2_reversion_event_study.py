"""H2 reversion event study tests (pre-registration frozen 2026-12-19)."""

import datetime
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "research"))

from h1_breakout_event_study import M5Bar, jaccard, segment_of, sign_flip_p  # noqa: E402
from h2_reversion_event_study import (  # noqa: E402
    H2Collector, analyze, impulse_assessment, impulse_bps,
    opposing_wick_ratio, run_study, window_of,
)

NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")


def _feed_impulse_day(collector, day, window="london", rejection=True,
                      revert_bps=40.0, second_impulse=False):
    """Up impulse +40bps in first M5 of window, then fade reversion."""
    if window == "london":
        start = datetime.datetime.combine(day, datetime.time(8, 0), tzinfo=LONDON)
    else:
        start = datetime.datetime.combine(day, datetime.time(9, 30), tzinfo=NY)
    ts0 = int(start.timestamp())
    # M5 aggregate: open 2000, close 2008 (+40 bps).
    # rejection: high 2012 -> upper wick 4/12 = 0.333.
    # no rejection: high 2008 -> upper wick 0.
    high = 2012.0 if rejection else 2008.0
    collector.feed(ts0, 2000.0, high, 2000.0, 2008.0)
    for i in range(1, 5):
        collector.feed(ts0 + i * 60, 2008.0, high, 2008.0, 2008.0)
    entry = 2008.0
    target = entry * (1 - revert_bps / 1e4)
    minutes = 180
    for i in range(5, minutes):
        frac = min(1.0, (i - 5) / 55.0)
        price = entry + (target - entry) * frac
        collector.feed(ts0 + i * 60, price, price, price, price)
    if second_impulse:
        # Another qualifying impulse later in same window: must be
        # ignored (first qualifying per window-day already filled).
        ts1 = ts0 + 180 * 60
        collector.feed(ts1, 2000.0, 2012.0, 2000.0, 2008.0)
        for i in range(1, 5):
            collector.feed(ts1 + i * 60, 2008.0, 2012.0, 2008.0, 2008.0)
        for i in range(5, 70):
            collector.feed(ts1 + i * 60, 2008.0, 2008.0, 2008.0, 2008.0)


def _weekdays(start, n):
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += datetime.timedelta(days=1)
    return days


def test_planted_impulse_rejection_reversion_detected():
    collector = H2Collector()
    days = _weekdays(datetime.date(2024, 1, 8), 10)
    for day in days:
        _feed_impulse_day(collector, day)
    collector.flush()
    assert len(collector.events) == 10
    assert all(ev.fade_direction == -1 for ev in collector.events)
    assert all(ev.window == "london" for ev in collector.events)
    fwd = [ev.forward_gross_bps[60] for ev in collector.events]
    assert all(v is not None and v > 25 for v in fwd)
    assert sign_flip_p(fwd, permutations=2000, seed=42) < 0.01


def test_impulse_without_rejection_counted_excluded():
    collector = H2Collector()
    _feed_impulse_day(collector, datetime.date(2024, 1, 8), rejection=False)
    collector.flush()
    assert len(collector.events) == 0
    assert len(collector.no_rejection) == 1


def test_impulse_threshold_boundary():
    # Exactly +35.0 bps qualifies; +34.9 does not. Down impulse too.
    exact = M5Bar(0, 2000.0, 2012.0, 2000.0, 2007.0, 5, 240)
    assert abs(impulse_bps(exact) - 35.0) < 1e-9
    is_imp, rej, fade = impulse_assessment(exact)
    assert is_imp and fade == -1
    below = M5Bar(0, 2000.0, 2012.0, 2000.0, 2006.98, 5, 240)
    assert impulse_assessment(below) == (False, False, 0)
    down = M5Bar(0, 2000.0, 2000.0, 1988.0, 1993.0, 5, 240)
    is_imp, rej, fade = impulse_assessment(down)
    assert is_imp and fade == 1 and rej  # lower wick 5/12 >= 0.30


def test_wick_ratio_boundary():
    # Range 10, upper wick 3 -> exactly 0.30 passes; 2.9 fails.
    exact = M5Bar(0, 2000.0, 2010.0, 2000.0, 2007.0, 5, 240)
    assert abs(opposing_wick_ratio(exact) - 0.30) < 1e-9
    assert impulse_assessment(exact)[1] is True
    below = M5Bar(0, 2000.0, 2009.9, 2000.0, 2007.0, 5, 240)
    assert impulse_assessment(below)[1] is False
    flat = M5Bar(0, 2000.0, 2000.0, 2000.0, 2000.0, 5, 240)
    assert opposing_wick_ratio(flat) == 0.0


def test_first_qualifying_per_window_only():
    collector = H2Collector()
    day = datetime.date(2024, 1, 8)
    _feed_impulse_day(collector, day, second_impulse=True)
    collector.flush()
    assert len([e for e in collector.events if e.day == day]) == 1


def test_ny_window_event():
    collector = H2Collector()
    _feed_impulse_day(collector, datetime.date(2024, 1, 8), window="ny")
    collector.flush()
    assert len(collector.events) == 1
    assert collector.events[0].window == "ny"
    assert collector.events[0].day == datetime.date(2024, 1, 8)


def test_dst_window_assignment():
    # Winter London 08:30 GMT, summer 08:30 BST, mismatch week.
    for dt, mismatch in [
            (datetime.datetime(2024, 1, 8, 8, 30, tzinfo=LONDON), False),
            (datetime.datetime(2024, 7, 8, 8, 30, tzinfo=LONDON), False),
            (datetime.datetime(2024, 3, 25, 8, 30, tzinfo=LONDON), True)]:
        window, day, mm = window_of(int(dt.timestamp()))
        assert window == "london" and day == dt.date() and mm is mismatch
    # NY 09:30 winter and summer.
    for dt in [datetime.datetime(2024, 1, 8, 9, 30, tzinfo=NY),
               datetime.datetime(2024, 7, 8, 9, 30, tzinfo=NY)]:
        window, day, _ = window_of(int(dt.timestamp()))
        assert window == "ny" and day == dt.date()
    # Outside both windows: London 12:00.
    outside = datetime.datetime(2024, 1, 8, 12, 0, tzinfo=LONDON)
    assert window_of(int(outside.timestamp()))[0] is None
    # Window end exclusive: London 11:00 start not in window.
    end = datetime.datetime(2024, 1, 8, 11, 0, tzinfo=LONDON)
    assert window_of(int(end.timestamp()))[0] is None


def test_jaccard_and_containment():
    h2 = {(datetime.date(2024, 1, 8), "short"),
          (datetime.date(2024, 1, 9), "short")}
    v2 = {(datetime.date(2024, 1, 8), "short")}
    jac, inter, union = jaccard(h2, v2)
    assert (inter, union) == (1, 2) and jac == 0.5
    assert inter / len(h2) == 0.5  # containment
    jac, inter, _ = jaccard(h2, h2)
    assert jac == 1.0 and jac > 0.50 and inter / len(h2) == 1.0


def test_train_oos_boundary_assignment():
    assert segment_of(599, 600.0) == "train"
    assert segment_of(600, 600.0) == "oos"
    collector = H2Collector()
    days = _weekdays(datetime.date(2024, 1, 8), 10)
    for day in days:
        _feed_impulse_day(collector, day)
    collector.flush()
    first = int(datetime.datetime.combine(
        days[0], datetime.time(0, 0), tzinfo=LONDON).timestamp())
    last = int(datetime.datetime.combine(
        days[-1] + datetime.timedelta(days=1), datetime.time(0, 0),
        tzinfo=LONDON).timestamp())
    train = analyze(collector, first, last, segment="train", permutations=100)
    oos = analyze(collector, first, last, segment="oos", permutations=100)
    assert train["n_events"] + oos["n_events"] == 10
    assert train["n_events"] >= oos["n_events"]
    assert train["per_window"]["london"]["n"] == train["n_events"]
    assert train["independence_gate"]["containment"] <= 1.0


def test_sign_flip_null_not_significant():
    gross = [40.0, -38.0, 35.0, -40.0, 30.0, -32.0, 38.0, -35.0]
    p = sign_flip_p(gross, permutations=2000, seed=42)
    assert p is not None and p > 0.10


def test_parquet_integration(tmp_path):
    rows = {"timestamp": [], "open": [], "high": [], "low": [],
            "close": [], "volume": []}

    class Recorder(H2Collector):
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
        _feed_impulse_day(recorder, day)
    path = tmp_path / "synthetic.parquet"
    pq.write_table(pa.table(rows), path)
    result, events = run_study(str(path), segment="all", permutations=100)
    assert result["n_events"] == 5
    assert result["n_impulse_no_rejection"] == 0
    assert len(events) == 5
    assert result["horizons"]["60"]["gross"]["mean_bps"] > 25
