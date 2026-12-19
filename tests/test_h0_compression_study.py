"""H0 compression event study tests (research v5 §6 + v5.1 A1).

Synthetic planted-effect and null series, no-lookahead label
stability, DST session assignment, completeness exclusion,
block-shift enumeration, decile monotonicity.
"""

import datetime
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from h0_compression_study import (  # noqa: E402
    DayCollector, SessionClock, admissible_shifts, analyze,
    block_bootstrap_p, block_shift_p, expected_session_minutes,
    label_compression, run_study, spearman,
)

NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
BASE = 2000.0


def _weekdays(start: datetime.date, n: int) -> list[datetime.date]:
    days = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += datetime.timedelta(days=1)
    return days


def _feed_day(collector, day, asian_range_bps, london_abs_bps,
              asian_minutes=None, london_minutes=None):
    """Feed one full Asian night + London morning at BASE price."""
    asian_start = datetime.datetime.combine(
        day - datetime.timedelta(days=1), datetime.time(19, 0), tzinfo=NY)
    asian_exp = expected_session_minutes("asian", day)
    n_asian = asian_exp if asian_minutes is None else asian_minutes
    half = BASE * asian_range_bps / 1e4 / 2.0
    ts0 = int(asian_start.timestamp())
    for i in range(n_asian):
        # First bar carries the full range; rest flat at BASE.
        h = BASE + half if i == 0 else BASE
        l = BASE - half if i == 0 else BASE
        collector.feed(ts0 + i * 60, BASE, h, l, BASE)
    london_start = datetime.datetime.combine(
        day, datetime.time(8, 0), tzinfo=LONDON)
    london_exp = expected_session_minutes("london", day)
    n_london = london_exp if london_minutes is None else london_minutes
    move = BASE * london_abs_bps / 1e4
    ts1 = int(london_start.timestamp())
    for i in range(n_london):
        close = BASE + move if i == n_london - 1 else BASE
        collector.feed(ts1 + i * 60, BASE, max(BASE, close),
                       min(BASE, close), close)


def _planted_records(n_days=400, effect=True):
    collector = DayCollector()
    days = _weekdays(datetime.date(2024, 1, 1), n_days)  # Monday
    for i, day in enumerate(days):
        asian = 10.0 + ((i * 37) % 50)  # deterministic, non-weekday-periodic
        if effect:
            london = 80.0 if asian < 20.0 else 20.0 + (i % 3)
        else:
            london = 20.0 + (i % 7)  # independent of Asian range
        _feed_day(collector, day, asian, london)
    return collector.records()


# ---------------------------------------------------------------------------
# Planted effect / null
# ---------------------------------------------------------------------------

def test_planted_compression_expansion_detected():
    records = _planted_records(effect=True)
    result = analyze(records, bootstrap_resamples=2000, alpha_adj=0.01)
    assert result["n_labelled"] == 400 - 60
    assert result["compression_rate"] == pytest.approx(0.2, abs=0.03)
    e = result["london_abs_return"]
    assert e["median_diff_bps"] > 40
    assert e["bootstrap_p"] < 0.01
    assert e["block_shift_p"] < 0.05
    assert result["verdict"].startswith("supports")


def test_null_series_not_significant():
    records = _planted_records(effect=False)
    result = analyze(records, bootstrap_resamples=2000, alpha_adj=0.01)
    e = result["london_abs_return"]
    assert abs(e["mean_diff_bps"]) < 5
    assert e["bootstrap_p"] > 0.05
    assert not result["verdict"].startswith("supports")


def test_no_alpha_adj_reports_p_only():
    records = _planted_records(effect=True)
    result = analyze(records, bootstrap_resamples=500, alpha_adj=None)
    assert "no supports claim" in result["verdict"]


# ---------------------------------------------------------------------------
# No lookahead / strictly-prior percentile
# ---------------------------------------------------------------------------

def test_labels_stable_when_future_appended():
    short = _planted_records(n_days=200)
    long = _planted_records(n_days=300)
    short_labels = [(r.day, r.compression, r.asian_percentile)
                    for r in short if r.compression is not None]
    long_labels = {r.day: (r.compression, r.asian_percentile)
                   for r in long if r.compression is not None}
    for day, comp, pct in short_labels:
        assert long_labels[day] == (comp, pct)


def test_first_sixty_days_unlabelled():
    records = _planted_records(n_days=100)
    labelled = [r for r in records if r.compression is not None]
    assert len(labelled) == 40
    assert all(r.compression is None for r in records[:60])


def test_percentile_uses_strictly_prior_window():
    # A huge Asian range today must not raise its own threshold:
    # with prior window all 10 bps, today=1000 is not compression
    # and its percentile rank is 100.
    collector = DayCollector()
    days = _weekdays(datetime.date(2024, 1, 1), 61)
    for day in days[:60]:
        _feed_day(collector, day, 10.0, 20.0)
    _feed_day(collector, days[60], 1000.0, 20.0)
    rec = collector.records()[-1]
    assert rec.compression is False
    assert rec.asian_percentile == 100.0
    # And a tiny range after uniform history: threshold=10, 5<10.
    collector2 = DayCollector()
    for day in days[:60]:
        _feed_day(collector2, day, 10.0, 20.0)
    _feed_day(collector2, days[60], 5.0, 20.0)
    assert collector2.records()[-1].compression is True


# ---------------------------------------------------------------------------
# DST session assignment
# ---------------------------------------------------------------------------

def _ts(dt):
    return int(dt.timestamp())


def test_dst_session_assignment_winter_summer_mismatch():
    clock = SessionClock()
    # Winter: London 08:00 GMT = 03:00 EST. Asian ends 02:00 EST.
    winter_london = datetime.datetime(2024, 1, 15, 8, 30, tzinfo=LONDON)
    session, day, mismatch = clock.classify(_ts(winter_london))
    assert (session, day) == ("london", datetime.date(2024, 1, 15))
    assert mismatch is False
    # Asian bar 23:00 NY on Jan 14 belongs to Jan 15 session.
    asian = datetime.datetime(2024, 1, 14, 23, 0, tzinfo=NY)
    session, day, _ = clock.classify(_ts(asian))
    assert (session, day) == ("asian", datetime.date(2024, 1, 15))
    # Summer: London 08:00 BST = 03:00 EDT.
    summer_london = datetime.datetime(2024, 7, 15, 8, 30, tzinfo=LONDON)
    session, day, mismatch = clock.classify(_ts(summer_london))
    assert (session, day) == ("london", datetime.date(2024, 7, 15))
    assert mismatch is False
    # Mismatch week 2024: US springs forward Mar 10, EU Mar 31.
    # Mar 15: NY on EDT, London still GMT -> offset diff 4h.
    mismatch_day = datetime.datetime(2024, 3, 15, 8, 30, tzinfo=LONDON)
    session, day, mismatch = clock.classify(_ts(mismatch_day))
    assert session == "london"
    assert mismatch is True
    # Asian night before mismatch London day still keys correctly.
    asian = datetime.datetime(2024, 3, 14, 23, 0, tzinfo=NY)
    session, day, mismatch = clock.classify(_ts(asian))
    assert (session, day) == ("asian", datetime.date(2024, 3, 15))
    assert mismatch is True


def test_expected_minutes_dst_transition_night():
    # Spring forward 2024-03-10 02:00 NY: Asian night of Mar 10
    # (19:00 Mar 9 -> 02:00 Mar 10) is 7h of clock, 6h elapsed... the
    # 02:00 endpoint does not exist; zoneinfo resolves it, duration
    # must be 360 or 420, never silently wrong by more.
    assert expected_session_minutes("asian", datetime.date(2024, 1, 15)) == 420
    assert expected_session_minutes("london", datetime.date(2024, 1, 15)) == 180
    assert expected_session_minutes("london", datetime.date(2024, 7, 15)) == 180
    # Fall back 2024-11-03: 01:00-02:00 repeats, night is 8h elapsed.
    assert expected_session_minutes("asian", datetime.date(2024, 11, 3)) == 480


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------

def test_incomplete_day_excluded_and_not_in_history():
    collector = DayCollector()
    days = _weekdays(datetime.date(2024, 1, 1), 70)
    for i, day in enumerate(days):
        if i == 65:
            # Half an Asian session: below 80% coverage.
            _feed_day(collector, day, 10.0, 20.0, asian_minutes=200)
        else:
            _feed_day(collector, day, 10.0 + (i % 10) * 5.0, 20.0)
    records = collector.records()
    bad = records[65]
    assert bad.complete is False
    assert bad.compression is None
    assert bad.asian_coverage < 0.8
    # Neighbours still labelled from complete history only.
    assert records[66].compression is not None


def test_weekend_london_excluded():
    collector = DayCollector()
    saturday = datetime.date(2024, 1, 6)
    _feed_day(collector, saturday, 10.0, 20.0)
    rec = collector.records()[0]
    assert rec.complete is False


# ---------------------------------------------------------------------------
# Null machinery
# ---------------------------------------------------------------------------

def test_block_shift_enumeration_weekday_preserving():
    shifts = admissible_shifts(1520)
    assert all(k % 5 == 0 and 20 <= k <= 1500 for k in shifts)
    assert len(shifts) == 297
    assert admissible_shifts(30) == []


def test_block_shift_and_bootstrap_on_planted_labels():
    import random as _random
    _rng = _random.Random(7)
    labels = [_rng.random() < 0.2 for _ in range(200)]
    outcomes = [80.0 if lab else 20.0 for lab in labels]
    shift_p, n_shifts = block_shift_p(labels, outcomes)
    assert n_shifts > 0
    assert shift_p < 0.05
    boot_p = block_bootstrap_p(labels, outcomes, resamples=2000, seed=42)
    assert boot_p < 0.05


def test_spearman_and_decile_monotonicity_planted():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    records = _planted_records(effect=True)
    result = analyze(records, bootstrap_resamples=200)
    # Low Asian percentile -> high London |return|: negative Spearman.
    assert result["spearman_asian_pct_vs_abs_return"] < -0.3
    deciles = result["deciles"]
    assert deciles[0]["median_london_abs_return_bps"] > \
        deciles[-1]["median_london_abs_return_bps"]
    assert sum(d["n"] for d in deciles) == result["n_labelled"]


def test_regime_decomposition_present():
    records = _planted_records(effect=True)
    result = analyze(records, bootstrap_resamples=200)
    assert result["per_year_abs_return"]
    assert len(result["vol_terciles_abs_return"]) == 3
    assert result["dst_mismatch_excluded_abs_return"]["n"] <= result["n_labelled"]


# ---------------------------------------------------------------------------
# Parquet integration (small)
# ---------------------------------------------------------------------------

def test_run_study_on_synthetic_parquet(tmp_path):
    collector_days = _weekdays(datetime.date(2024, 1, 1), 80)
    rows = []
    # Rebuild bars through a collector-shaped generator: collect via
    # a recording collector is overkill; emit bars directly.
    for i, day in enumerate(collector_days):
        asian = 10.0 + ((i * 37) % 50)
        london = 80.0 if asian < 20.0 else 20.0
        half = BASE * asian / 1e4 / 2.0
        start = datetime.datetime.combine(
            day - datetime.timedelta(days=1), datetime.time(19, 0), tzinfo=NY)
        for m in range(expected_session_minutes("asian", day)):
            ts = int(start.timestamp()) + m * 60
            h = BASE + half if m == 0 else BASE
            l = BASE - half if m == 0 else BASE
            rows.append((ts, BASE, h, l, BASE, 1.0))
        start = datetime.datetime.combine(day, datetime.time(8, 0), tzinfo=LONDON)
        move = BASE * london / 1e4
        n = expected_session_minutes("london", day)
        for m in range(n):
            ts = int(start.timestamp()) + m * 60
            close = BASE + move if m == n - 1 else BASE
            rows.append((ts, BASE, max(BASE, close), min(BASE, close), close, 1.0))
    rows.sort()
    table = pa.table({
        "timestamp": pa.array([r[0] for r in rows], type=pa.int64()),
        "open": [r[1] for r in rows], "high": [r[2] for r in rows],
        "low": [r[3] for r in rows], "close": [r[4] for r in rows],
        "volume": [r[5] for r in rows],
    })
    path = tmp_path / "synthetic.parquet"
    pq.write_table(table, path)
    result, records = run_study(str(path), bootstrap_resamples=500,
                                alpha_adj=0.01)
    assert result["n_labelled"] == 20
    assert result["data_fingerprint"]["sha256"]
    assert result["git_sha"]
    assert result["london_abs_return"]["median_diff_bps"] > 40
