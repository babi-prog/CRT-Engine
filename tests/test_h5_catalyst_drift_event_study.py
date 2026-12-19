"""H5 catalyst drift event study tests (freeze 2026-12-19)."""

import datetime
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "research"))

from h5_catalyst_drift_event_study import (  # noqa: E402
    BOUNDARY_TS, CatalystEvent, H5Collector, analyze,
    direction_of_surprise, load_calendar, normalize_event_type,
    run_study, week_block_bootstrap,
)

UTC = datetime.timezone.utc


def _event(release, surprise=0.1, event_type="CPI"):
    return CatalystEvent(
        event_type=event_type, release_ts=int(release.timestamp()),
        actual=0.3, forecast=0.3 - surprise, surprise=surprise,
        direction=direction_of_surprise(surprise))


def _feed_event(collector, release, drift_bps=60.0, entry_delay_min=5):
    """M1 bars from release+entry_delay; price drifts drift_bps by +120
    in trade direction (entry price flat until entry bar)."""
    ev = collector.events[-1] if False else None
    start = int(release.timestamp()) + entry_delay_min * 60
    base = 2000.0
    direction = None
    for e in collector.events:
        if e.release_ts == int(release.timestamp()):
            direction = e.direction
    target = base * (1 + direction * drift_bps / 1e4)
    for i in range(260):
        frac = min(1.0, i / 120.0)
        price = base + (target - base) * frac
        collector.feed(start + i * 60, price, price, price, price)
    return ev


def _weekly_releases(n, start=datetime.datetime(2023, 1, 4, 13, 30, tzinfo=UTC)):
    return [start + datetime.timedelta(weeks=i) for i in range(n)]


def test_planted_drift_detected():
    releases = _weekly_releases(40)
    events = [_event(r, surprise=0.1 if i % 2 == 0 else -0.1,
                      event_type="CPI" if i % 2 == 0 else "NFP")
              for i, r in enumerate(releases)]
    collector = H5Collector(events)
    for r in releases:
        _feed_event(collector, r, drift_bps=55.0)
    collector.flush()
    result = analyze(collector, {"exclusions": {}}, segment="train",
                     permutations=2000, bootstrap_resamples=2000)
    assert result["n_events"] == 40
    assert result["n_long"] == 20 and result["n_short"] == 20
    assert result["n_by_type"] == {"CPI": 20, "NFP": 20}
    primary = result["horizons"]["120"]
    assert primary["gross"]["mean_bps"] > 45
    assert primary["net15"]["mean_bps"] > 30
    assert primary["net30"]["mean_bps"] > 15
    assert result["sign_flip_p_primary_net15"] < 0.01
    assert result["train_n_gate"]["passes"] is False  # 40 < 60


def test_surprise_sign_direction():
    assert direction_of_surprise(0.1) == -1   # hawkish -> short
    assert direction_of_surprise(-0.1) == 1   # dovish -> long
    assert direction_of_surprise(0.0) == 0
    assert normalize_event_type("CPI MoM") == "CPI"
    assert normalize_event_type("Nonfarm Payrolls") == "NFP"
    assert normalize_event_type("NFP Change") == "NFP"
    assert normalize_event_type("FOMC Rate Decision") is None


def _write_calendar(tmp_path, rows, columns=None):
    path = tmp_path / "calendar.parquet"
    table = pa.table(columns or {
        "event": [r[0] for r in rows],
        "release_ts": [r[1] for r in rows],
        "actual": [r[2] for r in rows],
        "forecast": [r[3] for r in rows],
    })
    pq.write_table(table, path)
    return str(path)


def test_calendar_exclusions_and_zero_surprise(tmp_path):
    t = datetime.datetime(2023, 2, 1, 13, 30, tzinfo=UTC)
    path = _write_calendar(tmp_path, [
        ("CPI MoM", t, 0.4, 0.3),
        ("NFP Change", t, 200.0, 200.0),          # zero surprise
        ("FOMC", t, 5.25, 5.25),                  # wrong event
        ("CPI MoM", t, None, 0.3),                # missing actual
        ("NFP Change", t, 180.0, None),           # missing forecast
    ])
    events, info = load_calendar(path)
    assert len(events) == 1
    assert info["exclusions"] == {
        "wrong_event": 1, "missing_timestamp": 0, "missing_actual": 1,
        "missing_forecast": 1, "zero_surprise": 1}
    assert events[0].direction == -1
    # String percent values parse too.
    path2 = _write_calendar(tmp_path, [("CPI MoM", t, "0.2%", "0.3%")])
    events2, _ = load_calendar(path2)
    assert len(events2) == 1 and events2[0].direction == 1


def test_calendar_column_mapping_variants_and_fail_loud(tmp_path):
    t = datetime.datetime(2023, 2, 1, 13, 30, tzinfo=UTC)
    path = _write_calendar(tmp_path, [], columns={
        "Event_Type": ["CPI"], "Timestamp": [t],
        "Actual_Value": [0.5], "Consensus": [0.3]})
    events, info = load_calendar(path)
    assert len(events) == 1
    assert info["column_mapping"]["forecast"] == "Consensus"

    bad = _write_calendar(tmp_path, [], columns={
        "event": ["CPI"], "when": [t], "actual": [0.5]})
    with pytest.raises(ValueError, match="actual columns"):
        load_calendar(bad)


def test_entry_window_boundaries_and_missing():
    release = datetime.datetime(2023, 3, 1, 13, 30, tzinfo=UTC)
    # Entry exactly at +5m and exactly at +10m both accepted.
    for delay in (5, 10):
        ev = _event(release)
        collector = H5Collector([ev])
        _feed_event(collector, release, entry_delay_min=delay)
        collector.flush()
        assert ev.entry_price is not None
        assert ev.entry_ts == int(release.timestamp()) + delay * 60
    # First bar at +11m: entry missing, excluded and counted.
    ev = _event(release)
    collector = H5Collector([ev])
    _feed_event(collector, release, entry_delay_min=11)
    collector.flush()
    result = analyze(collector, {"exclusions": {}}, segment="train",
                     permutations=100, bootstrap_resamples=100)
    assert ev.entry_price is None
    assert result["n_entry_missing"] == 1
    assert result["n_events"] == 0


def test_segment_boundary_assignment():
    before = _event(datetime.datetime.fromtimestamp(BOUNDARY_TS - 60, UTC))
    after = _event(datetime.datetime.fromtimestamp(BOUNDARY_TS + 60, UTC))
    assert before.segment == "train"
    assert after.segment == "oos"
    collector = H5Collector([before, after])
    for ev in (before, after):
        release = datetime.datetime.fromtimestamp(ev.release_ts, UTC)
        _feed_event(collector, release)
    collector.flush()
    train = analyze(collector, {"exclusions": {}}, segment="train",
                    permutations=100, bootstrap_resamples=100)
    assert train["n_events_in_segment"] == 1
    # Independence scoped to segment: no OOS keys leak into Train.
    assert train["independence"]["h5_keys"] == 1


def test_sign_flip_null_not_significant():
    releases = _weekly_releases(30)
    events = [_event(r, surprise=0.1) for r in releases]
    collector = H5Collector(events)
    for i, r in enumerate(releases):
        _feed_event(collector, r, drift_bps=40.0 if i % 2 == 0 else -40.0)
    collector.flush()
    result = analyze(collector, {"exclusions": {}}, segment="train",
                     permutations=2000, bootstrap_resamples=500)
    assert result["sign_flip_p_primary_net15"] > 0.10
    assert "futility" in result["verdict"]


def test_bootstrap_mde_gate():
    releases = _weekly_releases(40)
    events = [_event(r, surprise=-0.1) for r in releases]
    collector = H5Collector(events)
    for r in releases:
        _feed_event(collector, r, drift_bps=60.0)
    collector.flush()
    boot = week_block_bootstrap(events, resamples=2000, seed=42)
    assert boot["n"] == 40 and boot["n_weeks"] == 40
    assert boot["clustered_se_bps"] is not None
    assert boot["mde_bps"] == pytest.approx(
        2.8 * boot["clustered_se_bps"], abs=0.01)
    assert boot["mde_gate_bps"] == 4.0
    assert boot["effect_exceeds_mde_gate"] is True


def test_run_study_parquet_integration(tmp_path):
    releases = _weekly_releases(12)
    cal_path = _write_calendar(tmp_path, [
        ("CPI MoM" if i % 2 == 0 else "NFP Change", r,
         0.4 if i % 2 == 0 else 150.0, 0.3 if i % 2 == 0 else 200.0)
        for i, r in enumerate(releases)])
    ts, o, h, l, c, v = [], [], [], [], [], []
    for i, r in enumerate(releases):
        direction = -1 if i % 2 == 0 else 1
        start = int(r.timestamp()) + 300
        base, target = 2000.0, 2000.0 * (1 + direction * 50 / 1e4)
        for j in range(260):
            frac = min(1.0, j / 120.0)
            price = base + (target - base) * frac
            ts.append(datetime.datetime.fromtimestamp(start + j * 60, UTC))
            o.append(price); h.append(price); l.append(price)
            c.append(price); v.append(1.0)
    data_path = tmp_path / "xauusd.parquet"
    pq.write_table(pa.table({
        "timestamp": ts, "open": o, "high": h, "low": l,
        "close": c, "volume": v}), data_path)
    result, events = run_study(str(data_path), calendar=cal_path,
                               segment="train", permutations=1000,
                               bootstrap_resamples=1000)
    assert result["n_events"] == 12
    assert result["horizons"]["120"]["net15"]["mean_bps"] > 25
    assert result["calendar_fingerprint"]["sha256"]
    assert result["data_fingerprint"]["sha256"]
    assert len(events) == 12


def test_timestamp_utc_and_ts_utc_aliases(tmp_path):
    t = datetime.datetime(2023, 2, 1, 13, 30, tzinfo=UTC)
    for ts_col in ("timestamp_utc", "ts_utc"):
        path = _write_calendar(tmp_path, [], columns={
            ts_col: [t], "event": ["CPI"], "metric": ["CPI MoM"],
            "actual": [0.4], "forecast": [0.3],
            "surprise": [0.1], "gold_sign_expected": [-1]})
        events, info = load_calendar(path)
        assert len(events) == 1
        assert info["column_mapping"]["release_ts"] == ts_col
        assert events[0].direction == -1


def test_gold_sign_expected_validated_not_applied(tmp_path):
    t = datetime.datetime(2023, 2, 1, 13, 30, tzinfo=UTC)
    # Row 1: hawkish surprise, provided sign -1 agrees.
    # Row 2: dovish surprise, provided sign -1 MISMATCHES (should be
    # +1); direction must remain +1 (not re-inverted to provided).
    # Row 3: unparseable provided sign.
    path = _write_calendar(tmp_path, [], columns={
        "timestamp_utc": [t, t, t],
        "event": ["CPI", "CPI", "NFP"],
        "metric": ["CPI MoM", "CPI MoM", "NFP Change"],
        "actual": [0.4, 0.2, 250.0],
        "forecast": [0.3, 0.3, 200.0],
        "surprise": [0.1, -0.1, 50.0],
        "gold_sign_expected": ["-1", "-1", "???"]})
    events, info = load_calendar(path)
    assert [e.direction for e in events] == [-1, 1, -1]
    val = info["validation"]
    assert val["gold_sign_expected_present"] is True
    assert val["gold_sign_agree"] == 1
    assert val["gold_sign_mismatch"] == 1
    assert val["gold_sign_unparseable"] == 1
    # String long/short forms parse.
    path2 = _write_calendar(tmp_path, [], columns={
        "timestamp_utc": [t, t], "event": ["CPI", "NFP"],
        "actual": [0.2, 250.0], "forecast": [0.3, 200.0],
        "gold_sign_expected": ["long", "short"]})
    events2, info2 = load_calendar(path2)
    assert [e.direction for e in events2] == [1, -1]
    assert info2["validation"]["gold_sign_agree"] == 2
    assert info2["validation"]["gold_sign_mismatch"] == 0


def test_provided_surprise_sign_check(tmp_path):
    t = datetime.datetime(2023, 2, 1, 13, 30, tzinfo=UTC)
    path = _write_calendar(tmp_path, [], columns={
        "timestamp_utc": [t, t, t],
        "event": ["CPI", "CPI", "NFP"],
        "actual": [0.4, 0.2, 250.0],
        "forecast": [0.3, 0.3, 200.0],
        # Row 2 provided surprise sign disagrees with actual-forecast.
        "surprise": [0.1, 0.1, None],
        "gold_sign_expected": [-1, 1, -1]})
    events, info = load_calendar(path)
    assert len(events) == 3
    val = info["validation"]
    assert val["surprise_column_present"] is True
    assert val["surprise_sign_checked"] == 2
    assert val["surprise_sign_disagree"] == 1
    assert val["surprise_unparseable"] == 1
    # Direction still from actual-forecast, not provided surprise.
    assert events[1].direction == 1
