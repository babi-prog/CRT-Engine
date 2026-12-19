#!/usr/bin/env python3
"""H1 session-open range expansion event study (Track A).

Pre-registration frozen 2026-12-19 before Train
(h1-preregistration.md; research program v5 + v5.1 amendments).
No parameter tuning: definitions below are locked.

Locked definitions:
  Asian range: 19:00-02:00 America/New_York high/low, keyed to the
    following London date; completeness >= 80% of expected minutes.
  Breakout: first complete London (08:00-11:00 Europe/London) M5
    close exceeding the Asian high (long) or below the Asian low
    (short) by >= 5.0 bps. One candidate per London day: the first
    breakout in either direction. If it fails displacement, the day
    is done (counted as breakout_no_displacement, no later retry).
  Displacement (primary subset): breakout M5 body/range >= 0.60 and
    M5 range >= 1.5 x trailing-20 M5 ATR. ATR is the simple mean of
    the true ranges of the 20 strictly prior complete M5 bars
    (all-hours M5 aggregation; the window may span prior
    sessions/days; the breakout bar never enters its own ATR).
    Fewer than 20 prior M5 bars -> displacement fails (counted).
  Forward outcome: signed return in breakout direction from the
    breakout M5 close at +60/+120/+180 minutes (primary +120),
    priced at the last M1 close within [horizon-5min, horizon+5min],
    else missing. Net bps deduct 15 (base) / 22.5 (stress) friction.
  Independence gate: Jaccard overlap of (London date, direction)
    keys between H1 primary-subset events and raw V2 H1 sweep
    triggers (consecutive H1 C1/C2, exactly one side swept, C2
    closes inside C1; long if C2 swept C1 low, short if C1 high;
    key date = Europe/London date of C2's final minute).
    Jaccard > 0.50 kills H1 as independent (reported, not enforced).
  Train/OOS: strict 60/40 timespan split, boundary =
    first_ts + 0.6 * (last_ts - first_ts) over valid bars. Events
    and days are assigned by timestamp after the single streaming
    pass (event/day records are small; bars are never stored).
    Default segment is Train; OOS requires explicit --segment oos.
  Null: sign-flip permutation of gross forward returns at +120
    (10,000 flips, seed 42), one-sided p for mean net (gross - 15)
    > 0. No supports claim without --alpha-adj.

Memory: scalar accumulators + per-day/event records only.
No .collect(), no full-frame loads.

Usage (Train first; do not run OOS until Train is reviewed):
    python scripts/research/h1_breakout_event_study.py \
        --data XAUUSD_M1.parquet --symbol XAUUSD --segment train
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import random
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from backtest import _data_fingerprint, _resolve_output_path, stream_m1_parquet  # noqa: E402
from core.aggregator import validate_m1_bar  # noqa: E402
from core.instruments import get_instrument_spec  # noqa: E402
from h0_compression_study import SessionClock, expected_session_minutes  # noqa: E402

_LONDON_TZ = ZoneInfo("Europe/London")

BREAKOUT_BPS = 5.0
BODY_RANGE_MIN = 0.60
ATR_MULTIPLE = 1.5
ATR_WINDOW = 20
MIN_COVERAGE = 0.80
HORIZONS_MIN = (60, 120, 180)
PRIMARY_HORIZON_MIN = 120
FRICTION_BASE_BPS = 15.0
FRICTION_STRESS_BPS = 22.5
DEFAULT_SEED = 42
DEFAULT_PERMUTATIONS = 10000
SPLIT_RATIO = 0.6


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class AsianDay:
    day: datetime.date
    high: float = 0.0
    low: float = math.inf
    bars: int = 0
    london_bars: int = 0
    dst_mismatch: bool = False

    @property
    def coverage(self) -> float:
        exp = expected_session_minutes("asian", self.day)
        return self.bars / exp if exp else 0.0

    @property
    def eligible(self) -> bool:
        return (self.day.weekday() < 5 and self.bars > 0
                and self.coverage >= MIN_COVERAGE and self.low != math.inf)


@dataclass(slots=True)
class M5Bar:
    start: int
    open: float
    high: float
    low: float
    close: float
    count: int = 1
    last_ts: int = 0

    @property
    def complete(self) -> bool:
        return self.count == 5 and self.last_ts == self.start + 240

    @property
    def range(self) -> float:
        return self.high - self.low

    @property
    def body_range_ratio(self) -> float:
        return abs(self.close - self.open) / self.range if self.range > 0 else 0.0


@dataclass(slots=True)
class Event:
    day: datetime.date
    direction: int  # +1 long, -1 short
    breakout_ts: int  # M5 close time (bucket start + 300)
    entry_price: float
    asian_high: float
    asian_low: float
    exceed_bps: float
    body_range_ratio: float
    m5_range: float
    atr20: Optional[float]
    displacement: bool
    dst_mismatch: bool = False
    forward_gross_bps: dict = field(default_factory=dict)  # horizon -> bps|None
    _candidates: dict = field(default_factory=dict, repr=False)

    @property
    def direction_label(self) -> str:
        return "long" if self.direction > 0 else "short"


def breakout_direction(close: float, asian_high: float,
                       asian_low: float) -> tuple[int, float]:
    """(direction, exceed_bps); direction 0 if no >=5bps breakout."""
    long_exceed = (close / asian_high - 1.0) * 1e4 if asian_high > 0 else -math.inf
    short_exceed = (1.0 - close / asian_low) * 1e4 if asian_low > 0 else -math.inf
    if long_exceed >= BREAKOUT_BPS - 1e-9 and long_exceed >= short_exceed:
        return 1, long_exceed
    if short_exceed >= BREAKOUT_BPS - 1e-9:
        return -1, short_exceed
    return 0, max(long_exceed, short_exceed)


def displacement_passes(m5: M5Bar, atr20: Optional[float]) -> bool:
    if atr20 is None:
        return False
    return (m5.body_range_ratio >= BODY_RANGE_MIN
            and m5.range >= ATR_MULTIPLE * atr20)


def jaccard(a: set, b: set) -> tuple[float, int, int]:
    """(jaccard, |intersection|, |union|)."""
    union = len(a | b)
    inter = len(a & b)
    return (inter / union if union else 0.0), inter, union


# ---------------------------------------------------------------------------
# Streaming collector: Asian ranges, M5/ATR, breakouts, forwards, V2 keys
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _H1Bucket:
    start: int
    high: float
    low: float
    close: float


class H1Collector:
    __slots__ = ("clock", "days", "events", "_m5", "_prev_m5_close",
                 "_tr_window", "_candidate_days", "_h1_cur", "_h1_prev",
                 "v2_trigger_keys", "v2_trigger_count")

    def __init__(self) -> None:
        self.clock = SessionClock()
        self.days: dict[datetime.date, AsianDay] = {}
        self.events: list[Event] = []
        self._m5: Optional[M5Bar] = None
        self._prev_m5_close: Optional[float] = None
        self._tr_window: deque = deque(maxlen=ATR_WINDOW)
        self._candidate_days: set[datetime.date] = set()
        self._h1_cur: Optional[_H1Bucket] = None
        self._h1_prev: Optional[_H1Bucket] = None
        self.v2_trigger_keys: set[tuple[datetime.date, str]] = set()
        self.v2_trigger_count = 0

    # -- M5 / ATR ------------------------------------------------------
    def _atr20(self) -> Optional[float]:
        if len(self._tr_window) < ATR_WINDOW:
            return None
        return sum(self._tr_window) / ATR_WINDOW

    def _close_m5(self, m5: M5Bar) -> None:
        atr = self._atr20()  # strictly prior bars only
        if m5.complete:
            self._maybe_breakout(m5, atr)
            tr = m5.range
            if self._prev_m5_close is not None:
                tr = max(tr, abs(m5.high - self._prev_m5_close),
                         abs(m5.low - self._prev_m5_close))
            self._tr_window.append(tr)
            self._prev_m5_close = m5.close

    def _maybe_breakout(self, m5: M5Bar, atr: Optional[float]) -> None:
        # M5 close time is start+300; the bar must lie inside London
        # 08:00-11:00, i.e. its first minute classifies as london.
        session, day, mismatch = self.clock.classify(m5.start)
        if session != "london" or day is None or day in self._candidate_days:
            return
        acc = self.days.get(day)
        if acc is None or not acc.eligible:
            return
        direction, exceed = breakout_direction(m5.close, acc.high, acc.low)
        if direction == 0:
            return
        self._candidate_days.add(day)
        self.events.append(Event(
            day=day, direction=direction, breakout_ts=m5.start + 300,
            entry_price=m5.close, asian_high=acc.high, asian_low=acc.low,
            exceed_bps=exceed, body_range_ratio=m5.body_range_ratio,
            m5_range=m5.range, atr20=atr,
            displacement=displacement_passes(m5, atr),
            dst_mismatch=mismatch or acc.dst_mismatch,
        ))

    # -- V2 H1 sweep triggers ------------------------------------------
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

    # -- forward pricing -------------------------------------------------
    def _price_forwards(self, ts: int, close: float) -> None:
        close_time = ts + 60
        for ev in self.events:
            if ev.breakout_ts + max(HORIZONS_MIN) * 60 + 300 < close_time:
                continue
            for horizon in HORIZONS_MIN:
                if horizon in ev.forward_gross_bps:
                    continue
                target = ev.breakout_ts + horizon * 60
                if target - 300 <= close_time <= target + 300:
                    ev._candidates[horizon] = (close_time, close)
                elif close_time > target + 300:
                    cand = ev._candidates.pop(horizon, None)
                    ev.forward_gross_bps[horizon] = (
                        ev.direction * (cand[1] / ev.entry_price - 1.0) * 1e4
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
                        ev.direction * (cand[1] / ev.entry_price - 1.0) * 1e4
                        if cand else None)

    # -- main feed --------------------------------------------------------
    def feed(self, ts: int, o: float, h: float, l: float, c: float) -> None:
        session, day, mismatch = self.clock.classify(ts)
        if day is not None and session in ("asian", "london"):
            acc = self.days.get(day)
            if acc is None:
                acc = AsianDay(day=day)
                self.days[day] = acc
            if mismatch:
                acc.dst_mismatch = True
            if session == "asian":
                acc.high = max(acc.high, h)
                acc.low = min(acc.low, l)
                acc.bars += 1
            else:
                acc.london_bars += 1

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
    out["se_note"] = ("events are one per day, so day-clustering is "
                      "identity; iid SE reported, regime dependence "
                      "not captured")
    return out


def sign_flip_p(gross_bps: list[float], friction: float = FRICTION_BASE_BPS,
                permutations: int = DEFAULT_PERMUTATIONS,
                seed: int = DEFAULT_SEED) -> Optional[float]:
    """One-sided p for mean net > 0 under sign-flip null (plus-one)."""
    if not gross_bps or permutations <= 0:
        return None
    observed = _mean([g - friction for g in gross_bps])
    rng = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        perm = _mean([(g if rng.random() < 0.5 else -g) - friction
                      for g in gross_bps])
        if perm >= observed:
            extreme += 1
    return (1 + extreme) / (1 + permutations)


def segment_of(ts: int, boundary_ts: float) -> str:
    return "train" if ts < boundary_ts else "oos"


def analyze(collector: H1Collector, first_ts: int, last_ts: int,
            segment: str = "train", seed: int = DEFAULT_SEED,
            permutations: int = DEFAULT_PERMUTATIONS,
            alpha_adj: Optional[float] = None) -> dict:
    boundary = first_ts + SPLIT_RATIO * (last_ts - first_ts)
    eligible_days = [d for d in collector.days.values() if d.eligible]

    def day_segment(d: AsianDay) -> str:
        london_open = datetime.datetime.combine(
            d.day, datetime.time(8, 0), tzinfo=_LONDON_TZ).timestamp()
        return segment_of(int(london_open), boundary)

    def in_segment(name: str) -> bool:
        return segment == "all" or name == segment

    days = [d for d in eligible_days if in_segment(day_segment(d))]
    events = [ev for ev in collector.events
              if in_segment(segment_of(ev.breakout_ts, boundary))]
    primary = [ev for ev in events if ev.displacement]

    h1_keys = {(ev.day, ev.direction_label) for ev in primary}
    all_keys = {(ev.day, ev.direction_label) for ev in events}
    jac, inter, union = jaccard(h1_keys, collector.v2_trigger_keys)
    jac_all, inter_all, union_all = jaccard(all_keys, collector.v2_trigger_keys)

    gross_primary = [ev.forward_gross_bps[PRIMARY_HORIZON_MIN] for ev in primary
                     if ev.forward_gross_bps.get(PRIMARY_HORIZON_MIN) is not None]
    p_value = sign_flip_p(gross_primary, permutations=permutations, seed=seed)

    per_year = []
    for year in sorted({ev.day.year for ev in primary}):
        rows = [ev for ev in primary if ev.day.year == year]
        per_year.append({
            "year": year, "n": len(rows),
            "horizons": {str(hz): horizon_stats(rows, hz) for hz in HORIZONS_MIN},
        })

    if p_value is None:
        verdict = "no primary-subset events with forward data; no verdict"
    elif alpha_adj is None:
        verdict = "p reported only; no supports claim (--alpha-adj not supplied)"
        if p_value > 0.10:
            verdict += "; futility bound p>0.10 met"
    elif p_value < alpha_adj:
        verdict = "supports H1 at alpha_adj (sign-flip p, primary horizon)"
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
            "breakout_bps": BREAKOUT_BPS,
            "body_range_min": BODY_RANGE_MIN,
            "atr_multiple": ATR_MULTIPLE,
            "atr_window": ATR_WINDOW,
            "atr_definition": "SMA of true ranges, 20 strictly prior complete M5 bars, all-hours",
            "min_asian_coverage": MIN_COVERAGE,
            "horizons_min": list(HORIZONS_MIN),
            "primary_horizon_min": PRIMARY_HORIZON_MIN,
            "friction_base_bps": FRICTION_BASE_BPS,
            "friction_stress_bps": FRICTION_STRESS_BPS,
            "split_ratio": SPLIT_RATIO,
            "seed": seed,
            "permutations": permutations,
            "alpha_adj": alpha_adj,
        },
        "n_eligible_days": len(days),
        "n_breakouts": len(events),
        "n_displacement_subset": len(primary),
        "n_breakout_no_displacement": len(events) - len(primary),
        "n_long": sum(1 for ev in primary if ev.direction > 0),
        "n_short": sum(1 for ev in primary if ev.direction < 0),
        "independence_gate": {
            "v2_trigger_count": collector.v2_trigger_count,
            "v2_trigger_keys": len(collector.v2_trigger_keys),
            "h1_primary_keys": len(h1_keys),
            "intersection": inter,
            "union": union,
            "jaccard": round(jac, 4),
            "jaccard_all_breakouts": round(jac_all, 4),
            "intersection_all_breakouts": inter_all,
            "union_all_breakouts": union_all,
            "kills_independence": jac > 0.50,
            "note": "Jaccard over full sample keys; segment counts above",
        },
        "primary_subset_horizons": {
            str(hz): horizon_stats(primary, hz) for hz in HORIZONS_MIN},
        "all_breakouts_horizons": {
            str(hz): horizon_stats(events, hz) for hz in HORIZONS_MIN},
        "long_horizons": {
            str(hz): horizon_stats([e for e in primary if e.direction > 0], hz)
            for hz in HORIZONS_MIN},
        "short_horizons": {
            str(hz): horizon_stats([e for e in primary if e.direction < 0], hz)
            for hz in HORIZONS_MIN},
        "per_year_primary": per_year,
        "sign_flip_p_primary_net15": round(p_value, 6) if p_value is not None else None,
        "verdict": verdict,
        "_events": events,
        "_boundary_ts": boundary,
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
    collector = H1Collector()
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
    result.pop("_boundary_ts")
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
        description="H1 London breakout of Asian range event study "
                    "(pre-registered; Train first, OOS once).")
    parser.add_argument("--data", required=True, help="Path to M1 Parquet file")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--segment", choices=("train", "oos", "all"),
                        default="train",
                        help="Default train; OOS requires explicit flag")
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
                     f"h1_breakout_events_{args.segment}.csv"), run_id)
    json_path = _resolve_output_path(
        os.path.join(args.output_dir,
                     f"h1_breakout_summary_{args.segment}.json"), run_id)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "date", "direction", "breakout_ts_utc", "entry_price",
            "asian_high", "asian_low", "exceed_bps", "body_range_ratio",
            "m5_range", "atr20", "displacement", "dst_mismatch",
            "fwd60_gross_bps", "fwd120_gross_bps", "fwd180_gross_bps",
            "fwd120_net15_bps", "fwd120_net22_5_bps",
        ])
        for ev in events:
            def fmt(hz: int, friction: float = 0.0) -> str:
                val = ev.forward_gross_bps.get(hz)
                return "" if val is None else str(round(val - friction, 3))
            writer.writerow([
                ev.day.isoformat(), ev.direction_label,
                datetime.datetime.fromtimestamp(
                    ev.breakout_ts, tz=datetime.timezone.utc).isoformat(),
                ev.entry_price, ev.asian_high, ev.asian_low,
                round(ev.exceed_bps, 3), round(ev.body_range_ratio, 4),
                round(ev.m5_range, 5),
                "" if ev.atr20 is None else round(ev.atr20, 5),
                int(ev.displacement), int(ev.dst_mismatch),
                fmt(60), fmt(120), fmt(180),
                fmt(120, FRICTION_BASE_BPS), fmt(120, FRICTION_STRESS_BPS),
            ])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    gate = result["independence_gate"]
    print(f"H1 breakout event study - {result['symbol']} segment={args.segment}  "
          f"span {result['span_start_utc']} .. {result['span_end_utc']} "
          f"({result['bars_processed']:,} bars, "
          f"{result['invalid_bars_skipped']} invalid + "
          f"{result['duplicate_or_out_of_order_skipped']} duplicate skipped)")
    print(f"boundary (60/40): {result['boundary_utc']}")
    print(f"eligible days {result['n_eligible_days']}, breakouts "
          f"{result['n_breakouts']}, displacement subset "
          f"{result['n_displacement_subset']} "
          f"(long {result['n_long']} / short {result['n_short']}), "
          f"no-displacement {result['n_breakout_no_displacement']}")
    print(f"independence gate: V2 triggers {gate['v2_trigger_count']} "
          f"({gate['v2_trigger_keys']} keys), H1 primary keys "
          f"{gate['h1_primary_keys']}, intersection {gate['intersection']}, "
          f"Jaccard {gate['jaccard']} "
          f"({'KILLS independence' if gate['kills_independence'] else 'passes'})")
    for hz in HORIZONS_MIN:
        s = result["primary_subset_horizons"][str(hz)]
        print(f"+{hz}min primary: n={s['n']} gross mean "
              f"{s['gross']['mean_bps']} median {s['gross']['median_bps']} "
              f"std {s['gross']['std_bps']} | net15 mean "
              f"{s['net15']['mean_bps']} hit {s['net15']['hit_rate']} | "
              f"net22.5 mean {s['net22_5']['mean_bps']}")
    print(f"sign-flip p (+120 net15): {result['sign_flip_p_primary_net15']}")
    print(f"Verdict: {result['verdict']}")
    print(f"CSV:  {csv_path}\nJSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
