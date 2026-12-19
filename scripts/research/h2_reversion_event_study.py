#!/usr/bin/env python3
"""H2 displacement reversion event study (Track A).

Pre-registration frozen 2026-12-19 before Train
(h2-preregistration.md). Note amendment vs research program v5
section 5 H2: v5 defined the trigger as ~3-sigma displacement with
subset Train gross *reversion* >= 35 bps (outcome threshold). This
freeze defines the trigger by gross *impulse* >= 35.0 bps (input
threshold) plus a rejection wick; the 35 bps reversion-outcome bar
is superseded by net-bps verdict tiers. No catalyst exclusion in
this freeze (deviation from v5, recorded): scheduled-release
impulses remain in sample. No parameter tuning.

Locked definitions:
  Windows: London 08:00-11:00 Europe/London and NY 09:30-12:30
    America/New_York, local time via zoneinfo. An M5 bar belongs to
    a window if its first minute (bar start) falls in the window.
    The windows do not overlap. First qualifying event per window
    per local date (max 2/day) to limit clustering; "qualifying"
    means impulse + rejection both pass. Impulses failing rejection
    before the window slot is filled are counted separately
    (impulse_no_rejection) and do not consume the slot.
  Impulse: complete M5 bar, |close-open|/open >= 35.0 bps.
    Direction = sign(close-open); fade direction is opposite.
  Rejection: opposing wick / bar range >= 0.30 (upper wick
    (high-max(open,close))/(high-low) for up impulse; lower wick
    (min(open,close)-low)/(high-low) for down impulse).
    Zero-range bar fails.
  Forward fade return from impulse M5 close at +30/+60/+120
    minutes (primary +60): fade_bps = -sign(impulse) *
    (price_h/close - 1) * 1e4, priced at the last M1 close within
    [horizon-5min, horizon+5min], else missing. Gross and net of
    15 (base) / 22.5 (stress) bps friction.
  Independence gate: Jaccard overlap of (local date, fade
    direction) keys between H2 events and raw V2 H1 sweep triggers
    (consecutive H1 C1/C2, exactly one side swept, C2 closes inside
    C1; long if C2 swept C1 low, short if C1 high; key date =
    Europe/London date of C2's final minute). Jaccard > 0.50 kills
    H2 as independent (reported, not enforced). Containment
    |intersection|/|H2 keys| also reported (H1 lesson: Jaccard can
    look small while containment is near 1).
  Eligible window-days: (window, local date) pairs with at least
    one complete M5 bar starting in the window.
  Train/OOS: strict 60/40 timespan split, boundary =
    first_ts + 0.6 * (last_ts - first_ts) over valid bars. Default
    segment is Train; OOS requires explicit --segment oos and must
    not be run until Train is reviewed (OOS opens once).
  Null: sign-flip permutation of gross fade returns at +60
    (10,000 flips, seed 42), one-sided p for mean net15 > 0.
    No supports claim without --alpha-adj; futility p > 0.10 noted.

Memory: scalar accumulators + per-event/window-day records only.
No .collect(), no full-frame loads.

Usage (Train first; OOS locked until Train reviewed):
    python scripts/research/h2_reversion_event_study.py \
        --data XAUUSD_M1.parquet --symbol XAUUSD --segment train
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT / "scripts" / "research"))

from backtest import _data_fingerprint, _resolve_output_path, stream_m1_parquet  # noqa: E402
from core.aggregator import validate_m1_bar  # noqa: E402
from core.instruments import get_instrument_spec  # noqa: E402
from h1_breakout_event_study import (  # noqa: E402
    M5Bar, _H1Bucket, jaccard, segment_of, sign_flip_p,
)

_LONDON_TZ = ZoneInfo("Europe/London")
_NY_TZ = ZoneInfo("America/New_York")

IMPULSE_MIN_BPS = 35.0
WICK_MIN_RATIO = 0.30
HORIZONS_MIN = (30, 60, 120)
PRIMARY_HORIZON_MIN = 60
FRICTION_BASE_BPS = 15.0
FRICTION_STRESS_BPS = 22.5
DEFAULT_SEED = 42
DEFAULT_PERMUTATIONS = 10000
SPLIT_RATIO = 0.6
_EPS = 1e-9


# ---------------------------------------------------------------------------
# Window classification and impulse/rejection definitions
# ---------------------------------------------------------------------------

def window_of(ts: int) -> tuple[Optional[str], Optional[datetime.date], bool]:
    """(window, local_date, dst_mismatch) for an M5 bar start ts.

    London 08:00-11:00 Europe/London; NY 09:30-12:30
    America/New_York. Windows never overlap (London window is
    03:00-06:00 NY in winter, 04:00-07:00 in summer).
    """
    lon = datetime.datetime.fromtimestamp(ts, tz=_LONDON_TZ)
    ny = datetime.datetime.fromtimestamp(ts, tz=_NY_TZ)
    mismatch = (lon.utcoffset() - ny.utcoffset()) != datetime.timedelta(hours=5)
    lon_min = lon.hour * 60 + lon.minute
    ny_min = ny.hour * 60 + ny.minute
    if 8 * 60 <= lon_min < 11 * 60:
        return "london", lon.date(), mismatch
    if 9 * 60 + 30 <= ny_min < 12 * 60 + 30:
        return "ny", ny.date(), mismatch
    return None, None, mismatch


def impulse_bps(m5: M5Bar) -> float:
    """Signed M5 body in bps: (close-open)/open * 1e4."""
    return (m5.close - m5.open) / m5.open * 1e4 if m5.open > 0 else 0.0


def opposing_wick_ratio(m5: M5Bar) -> float:
    """Wick opposing the impulse direction, as a fraction of range."""
    if m5.range <= 0:
        return 0.0
    if m5.close >= m5.open:  # up impulse: upper wick
        wick = m5.high - max(m5.open, m5.close)
    else:  # down impulse: lower wick
        wick = min(m5.open, m5.close) - m5.low
    return wick / m5.range


def impulse_assessment(m5: M5Bar) -> tuple[bool, bool, int]:
    """(is_impulse, rejection_passes, fade_direction).

    fade_direction is +1 (fade long, impulse was down) or -1
    (fade short, impulse was up); 0 if not an impulse.
    """
    body = impulse_bps(m5)
    if abs(body) < IMPULSE_MIN_BPS - _EPS:
        return False, False, 0
    fade = -1 if body > 0 else 1
    return True, opposing_wick_ratio(m5) >= WICK_MIN_RATIO - _EPS, fade


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Event:
    day: datetime.date  # local date of the event window
    window: str  # "london" | "ny"
    fade_direction: int  # +1 fade long, -1 fade short
    impulse_ts: int  # M5 close time (bucket start + 300)
    entry_price: float  # impulse M5 close
    impulse_bps_signed: float
    wick_ratio: float
    m5_range: float
    dst_mismatch: bool = False
    forward_gross_bps: dict = field(default_factory=dict)
    _candidates: dict = field(default_factory=dict, repr=False)

    @property
    def fade_label(self) -> str:
        return "long" if self.fade_direction > 0 else "short"


@dataclass(slots=True)
class WindowDay:
    window: str
    day: datetime.date
    first_ts: int  # start of first complete M5 in window
    complete_m5: int = 0


# ---------------------------------------------------------------------------
# Streaming collector
# ---------------------------------------------------------------------------

class H2Collector:
    __slots__ = ("events", "no_rejection", "window_days", "_filled",
                 "_m5", "_h1_cur", "_h1_prev",
                 "v2_trigger_keys", "v2_trigger_count")

    def __init__(self) -> None:
        self.events: list[Event] = []
        # (impulse_ts, window, day) for impulses failing rejection
        self.no_rejection: list[tuple[int, str, datetime.date]] = []
        self.window_days: dict[tuple[str, datetime.date], WindowDay] = {}
        self._filled: set[tuple[str, datetime.date]] = set()
        self._m5: Optional[M5Bar] = None
        self._h1_cur: Optional[_H1Bucket] = None
        self._h1_prev: Optional[_H1Bucket] = None
        self.v2_trigger_keys: set[tuple[datetime.date, str]] = set()
        self.v2_trigger_count = 0

    def _close_m5(self, m5: M5Bar) -> None:
        if not m5.complete:
            return
        window, day, mismatch = window_of(m5.start)
        if window is None or day is None:
            return
        key = (window, day)
        wd = self.window_days.get(key)
        if wd is None:
            wd = WindowDay(window=window, day=day, first_ts=m5.start)
            self.window_days[key] = wd
        wd.complete_m5 += 1
        if key in self._filled:
            return
        is_impulse, rejection, fade = impulse_assessment(m5)
        if not is_impulse:
            return
        if not rejection:
            self.no_rejection.append((m5.start + 300, window, day))
            return
        self._filled.add(key)
        self.events.append(Event(
            day=day, window=window, fade_direction=fade,
            impulse_ts=m5.start + 300, entry_price=m5.close,
            impulse_bps_signed=impulse_bps(m5),
            wick_ratio=opposing_wick_ratio(m5), m5_range=m5.range,
            dst_mismatch=mismatch,
        ))

    def _close_h1(self, c2: _H1Bucket) -> None:
        c1 = self._h1_prev
        self._h1_prev = c2
        if c1 is None or c2.start != c1.start + 3600:
            return
        if c1.high <= c1.low or c2.high <= c2.low:
            return
        swept_high = c2.high > c1.high
        swept_low = c2.low < c1.low
        closed_inside = c1.low < c2.close < c1.high
        if not ((swept_high ^ swept_low) and closed_inside):
            return
        self.v2_trigger_count += 1
        direction = "long" if swept_low else "short"
        c2_date = datetime.datetime.fromtimestamp(
            c2.start + 3599, tz=_LONDON_TZ).date()
        self.v2_trigger_keys.add((c2_date, direction))

    def _price_forwards(self, ts: int, close: float) -> None:
        close_time = ts + 60
        for ev in self.events:
            if ev.impulse_ts + max(HORIZONS_MIN) * 60 + 300 < close_time:
                continue
            for horizon in HORIZONS_MIN:
                if horizon in ev.forward_gross_bps:
                    continue
                target = ev.impulse_ts + horizon * 60
                if target - 300 <= close_time <= target + 300:
                    ev._candidates[horizon] = (close_time, close)
                elif close_time > target + 300:
                    cand = ev._candidates.pop(horizon, None)
                    ev.forward_gross_bps[horizon] = (
                        ev.fade_direction * (cand[1] / ev.entry_price - 1.0) * 1e4
                        if cand else None)

    def flush(self) -> None:
        if self._m5 is not None:
            self._close_m5(self._m5)
            self._m5 = None
        if self._h1_cur is not None:
            self._close_h1(self._h1_cur)
            self._h1_cur = None
        for ev in self.events:
            for horizon in HORIZONS_MIN:
                if horizon not in ev.forward_gross_bps:
                    cand = ev._candidates.pop(horizon, None)
                    ev.forward_gross_bps[horizon] = (
                        ev.fade_direction * (cand[1] / ev.entry_price - 1.0) * 1e4
                        if cand else None)

    def feed(self, ts: int, o: float, h: float, l: float, c: float) -> None:
        m5_start = (ts // 300) * 300
        if self._m5 is None:
            self._m5 = M5Bar(m5_start, o, h, l, c, 1, ts)
        elif m5_start == self._m5.start:
            m = self._m5
            m.high = max(m.high, h)
            m.low = min(m.low, l)
            m.close = c
            m.count += 1
            m.last_ts = ts
        else:
            self._close_m5(self._m5)
            self._m5 = M5Bar(m5_start, o, h, l, c, 1, ts)

        h1_start = (ts // 3600) * 3600
        if self._h1_cur is None:
            self._h1_cur = _H1Bucket(h1_start, h, l, c)
        elif h1_start == self._h1_cur.start:
            b = self._h1_cur
            b.high = max(b.high, h)
            b.low = min(b.low, l)
            b.close = c
        else:
            self._close_h1(self._h1_cur)
            self._h1_cur = _H1Bucket(h1_start, h, l, c)

        self._price_forwards(ts, c)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _median(values: list[float]) -> float:
    if not values:
        return math.nan
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return math.nan
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _round(value: float, digits: int = 3) -> Optional[float]:
    return round(value, digits) if value is not None and not math.isnan(value) else None


def horizon_stats(events: list[Event], horizon: int) -> dict:
    gross = [ev.forward_gross_bps[horizon] for ev in events
             if ev.forward_gross_bps.get(horizon) is not None]
    out: dict = {"n": len(gross), "n_missing": len(events) - len(gross)}
    for label, friction in (("gross", 0.0), ("net15", FRICTION_BASE_BPS),
                            ("net22_5", FRICTION_STRESS_BPS)):
        vals = [g - friction for g in gross]
        out[label] = {
            "mean_bps": _round(_mean(vals)),
            "median_bps": _round(_median(vals)),
            "std_bps": _round(_std(vals)),
            "hit_rate": _round(sum(1 for v in vals if v > 0) / len(vals), 4)
            if vals else None,
        }
    se = _std(gross) / math.sqrt(len(gross)) if len(gross) >= 2 else math.nan
    out["se_mean_bps_iid"] = _round(se)
    out["se_note"] = ("max 2 events/day (one per window); iid SE reported, "
                      "within-day and regime dependence not captured")
    return out


def analyze(collector: H2Collector, first_ts: int, last_ts: int,
            segment: str = "train", seed: int = DEFAULT_SEED,
            permutations: int = DEFAULT_PERMUTATIONS,
            alpha_adj: Optional[float] = None) -> dict:
    boundary = first_ts + SPLIT_RATIO * (last_ts - first_ts)

    def in_segment(name: str) -> bool:
        return segment == "all" or name == segment

    window_days = [wd for wd in collector.window_days.values()
                   if in_segment(segment_of(wd.first_ts, boundary))]
    events = [ev for ev in collector.events
              if in_segment(segment_of(ev.impulse_ts, boundary))]
    no_rej = [r for r in collector.no_rejection
              if in_segment(segment_of(r[0], boundary))]

    h2_keys = {(ev.day, ev.fade_label) for ev in collector.events}
    jac, inter, union = jaccard(h2_keys, collector.v2_trigger_keys)
    containment = inter / len(h2_keys) if h2_keys else 0.0

    gross_primary = [ev.forward_gross_bps[PRIMARY_HORIZON_MIN] for ev in events
                     if ev.forward_gross_bps.get(PRIMARY_HORIZON_MIN) is not None]
    p_value = sign_flip_p(gross_primary, permutations=permutations, seed=seed)

    per_year = []
    for year in sorted({ev.day.year for ev in events}):
        rows = [ev for ev in events if ev.day.year == year]
        per_year.append({
            "year": year, "n": len(rows),
            "horizons": {str(hz): horizon_stats(rows, hz) for hz in HORIZONS_MIN},
        })
    per_window = {}
    for window in ("london", "ny"):
        rows = [ev for ev in events if ev.window == window]
        per_window[window] = {
            "n": len(rows),
            "n_eligible_window_days": sum(
                1 for wd in window_days if wd.window == window),
            "horizons": {str(hz): horizon_stats(rows, hz) for hz in HORIZONS_MIN},
        }

    if p_value is None:
        verdict = "no events with forward data; no verdict"
    elif alpha_adj is None:
        verdict = "p reported only; no supports claim (--alpha-adj not supplied)"
        if p_value > 0.10:
            verdict += "; futility bound p>0.10 met"
    elif p_value < alpha_adj:
        verdict = "supports H2 at alpha_adj (sign-flip p, primary horizon)"
    elif p_value > 0.10:
        verdict = "kill (futility): sign-flip p > 0.10"
    else:
        verdict = "inconclusive: alpha_adj <= p <= 0.10"
    if jac > 0.50:
        verdict += "; INDEPENDENCE GATE FAILED (Jaccard > 0.50)"

    return {
        "segment": segment,
        "boundary_utc": datetime.datetime.fromtimestamp(
            boundary, tz=datetime.timezone.utc).isoformat(),
        "config": {
            "windows": "London 08:00-11:00 Europe/London; NY 09:30-12:30 America/New_York (M5 bar start in window)",
            "impulse_min_bps": IMPULSE_MIN_BPS,
            "wick_min_ratio": WICK_MIN_RATIO,
            "first_qualifying_per_window_day": True,
            "catalyst_exclusion": "none (freeze deviation from v5, recorded)",
            "horizons_min": list(HORIZONS_MIN),
            "primary_horizon_min": PRIMARY_HORIZON_MIN,
            "friction_base_bps": FRICTION_BASE_BPS,
            "friction_stress_bps": FRICTION_STRESS_BPS,
            "split_ratio": SPLIT_RATIO,
            "seed": seed,
            "permutations": permutations,
            "alpha_adj": alpha_adj,
        },
        "n_eligible_window_days": len(window_days),
        "n_impulses": len(events) + len(no_rej),
        "n_events": len(events),
        "n_impulse_no_rejection": len(no_rej),
        "n_fade_long": sum(1 for ev in events if ev.fade_direction > 0),
        "n_fade_short": sum(1 for ev in events if ev.fade_direction < 0),
        "independence_gate": {
            "v2_trigger_count": collector.v2_trigger_count,
            "v2_trigger_keys": len(collector.v2_trigger_keys),
            "h2_keys": len(h2_keys),
            "intersection": inter,
            "union": union,
            "jaccard": round(jac, 4),
            "containment": round(containment, 4),
            "kills_independence": jac > 0.50,
            "note": "Jaccard/containment over full-sample keys; segment counts above",
        },
        "horizons": {str(hz): horizon_stats(events, hz) for hz in HORIZONS_MIN},
        "fade_long_horizons": {
            str(hz): horizon_stats(
                [e for e in events if e.fade_direction > 0], hz)
            for hz in HORIZONS_MIN},
        "fade_short_horizons": {
            str(hz): horizon_stats(
                [e for e in events if e.fade_direction < 0], hz)
            for hz in HORIZONS_MIN},
        "per_window": per_window,
        "per_year": per_year,
        "sign_flip_p_primary_net15": round(p_value, 6) if p_value is not None else None,
        "verdict": verdict,
        "_events": events,
    }


# ---------------------------------------------------------------------------
# Streaming driver + CLI
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5)
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    return "unknown"


def run_study(data: str, symbol: str = "XAUUSD", segment: str = "train",
              seed: int = DEFAULT_SEED,
              permutations: int = DEFAULT_PERMUTATIONS,
              alpha_adj: Optional[float] = None,
              batch_size: int = 32768) -> tuple[dict, list[Event]]:
    get_instrument_spec(symbol)
    collector = H2Collector()
    bars = invalid = duplicate = 0
    first_ts: Optional[int] = None
    last_ts: Optional[int] = None
    for ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr in stream_m1_parquet(
            data, batch_size=batch_size):
        for i in range(len(ts_arr)):
            ts = int(ts_arr[i])
            o, h, l, c, v = (float(o_arr[i]), float(h_arr[i]),
                             float(l_arr[i]), float(c_arr[i]), float(v_arr[i]))
            bars += 1
            if last_ts is not None and ts <= last_ts:
                duplicate += 1
                continue
            if not validate_m1_bar(ts, o, h, l, c, v):
                invalid += 1
                continue
            if first_ts is None:
                first_ts = ts
            last_ts = ts
            collector.feed(ts, o, h, l, c)
    collector.flush()
    if first_ts is None or last_ts is None:
        raise ValueError("no valid bars in data")
    result = analyze(collector, first_ts, last_ts, segment=segment,
                     seed=seed, permutations=permutations, alpha_adj=alpha_adj)
    events = result.pop("_events")
    result.update({
        "data": data,
        "symbol": symbol.upper(),
        "git_sha": _git_sha(),
        "data_fingerprint": _data_fingerprint(data),
        "bars_processed": bars,
        "invalid_bars_skipped": invalid,
        "duplicate_or_out_of_order_skipped": duplicate,
        "span_start_utc": datetime.datetime.fromtimestamp(
            first_ts, tz=datetime.timezone.utc).isoformat(),
        "span_end_utc": datetime.datetime.fromtimestamp(
            last_ts, tz=datetime.timezone.utc).isoformat(),
    })
    return result, events


def main() -> int:
    parser = argparse.ArgumentParser(
        description="H2 displacement reversion event study "
                    "(pre-registered; Train first, OOS locked).")
    parser.add_argument("--data", required=True, help="Path to M1 Parquet file")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--segment", choices=("train", "oos", "all"),
                        default="train",
                        help="Default train; OOS requires explicit flag "
                             "and must not run until Train is reviewed")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--alpha-adj", type=float, default=None,
                        help="Attempt-adjusted alpha; omit to report p only")
    parser.add_argument("--output-dir", default="./output")
    args = parser.parse_args()

    result, events = run_study(
        args.data, symbol=args.symbol, segment=args.segment, seed=args.seed,
        permutations=args.permutations, alpha_adj=args.alpha_adj)

    os.makedirs(args.output_dir, exist_ok=True)
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = _resolve_output_path(
        os.path.join(args.output_dir,
                     f"h2_reversion_events_{args.segment}.csv"), run_id)
    json_path = _resolve_output_path(
        os.path.join(args.output_dir,
                     f"h2_reversion_summary_{args.segment}.json"), run_id)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "date", "window", "fade_direction", "impulse_ts_utc",
            "entry_price", "impulse_bps_signed", "wick_ratio", "m5_range",
            "dst_mismatch", "fwd30_gross_bps", "fwd60_gross_bps",
            "fwd120_gross_bps", "fwd60_net15_bps", "fwd60_net22_5_bps",
        ])
        for ev in events:
            def fmt(hz: int, friction: float = 0.0) -> str:
                val = ev.forward_gross_bps.get(hz)
                return "" if val is None else str(round(val - friction, 3))
            writer.writerow([
                ev.day.isoformat(), ev.window, ev.fade_label,
                datetime.datetime.fromtimestamp(
                    ev.impulse_ts, tz=datetime.timezone.utc).isoformat(),
                ev.entry_price, round(ev.impulse_bps_signed, 3),
                round(ev.wick_ratio, 4), round(ev.m5_range, 5),
                int(ev.dst_mismatch), fmt(30), fmt(60), fmt(120),
                fmt(60, FRICTION_BASE_BPS), fmt(60, FRICTION_STRESS_BPS),
            ])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    gate = result["independence_gate"]
    print(f"H2 reversion event study - {result['symbol']} segment={args.segment}  "
          f"span {result['span_start_utc']} .. {result['span_end_utc']} "
          f"({result['bars_processed']:,} bars, "
          f"{result['invalid_bars_skipped']} invalid + "
          f"{result['duplicate_or_out_of_order_skipped']} duplicate skipped)")
    print(f"boundary (60/40): {result['boundary_utc']}")
    print(f"eligible window-days {result['n_eligible_window_days']}, impulses "
          f"{result['n_impulses']}, events {result['n_events']} "
          f"(fade long {result['n_fade_long']} / fade short "
          f"{result['n_fade_short']}), impulse-no-rejection "
          f"{result['n_impulse_no_rejection']}")
    print(f"independence gate: V2 triggers {gate['v2_trigger_count']} "
          f"({gate['v2_trigger_keys']} keys), H2 keys {gate['h2_keys']}, "
          f"intersection {gate['intersection']}, Jaccard {gate['jaccard']}, "
          f"containment {gate['containment']} "
          f"({'KILLS independence' if gate['kills_independence'] else 'passes'})")
    for hz in HORIZONS_MIN:
        s = result["horizons"][str(hz)]
        print(f"+{hz}min fade: n={s['n']} gross mean {s['gross']['mean_bps']} "
              f"median {s['gross']['median_bps']} std {s['gross']['std_bps']} | "
              f"net15 mean {s['net15']['mean_bps']} hit {s['net15']['hit_rate']} | "
              f"net22.5 mean {s['net22_5']['mean_bps']}")
    for window in ("london", "ny"):
        w = result["per_window"][window]
        s = w["horizons"][str(PRIMARY_HORIZON_MIN)]
        print(f"window {window}: n={w['n']} eligible-days "
              f"{w['n_eligible_window_days']} +60 gross mean "
              f"{s['gross']['mean_bps']} net15 mean {s['net15']['mean_bps']}")
    print(f"sign-flip p (+60 net15): {result['sign_flip_p_primary_net15']}")
    print(f"Verdict: {result['verdict']}")
    print(f"CSV:  {csv_path}\nJSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
