#!/usr/bin/env python3
"""H4 intraday momentum event study (Track A, event-study row).

Pre-registration frozen 2026-12-19 before Train
(h4-preregistration.md; research program v5). No parameter tuning.

Locked definitions:
  Predictor: R_London = (close-open)/open * 1e4 bps over the London
    session 08:00-11:00 Europe/London (open = open of first M1 bar
    in session, close = close of last M1 bar starting before 11:00).
    Completeness >= 80% of expected session minutes (DST-aware).
    Weekdays only. One event per day.
  Filter: |R_London| >= 25.0 bps. Direction = sign(R_London).
  Execution (event study): enter at NY open 09:30 America/New_York
    on the same calendar date; entry price = close of the first M1
    bar starting in [09:30, 09:35] NY. No such bar -> event excluded
    and counted (entry_missing).
  Forward signed continuation return at +60/+120 (primary)/+180
    minutes from 09:30 NY (i.e. 10:30/11:30/12:30 NY):
    sign(R) * (price_h/entry - 1) * 1e4, priced at the last M1
    close within [horizon-5min, horizon+5min], else missing.
    Gross and net of 15 (base) / 22.5 (stress) bps friction.
  Descriptive (not a test): Pearson correlation of unfiltered
    R_London vs NY morning return (entry to +180, unsigned) over
    eligible days. Labelled descriptive; no verdict reads it.
  Stat gates: week-block bootstrap (calendar ISO weeks, 10,000
    resamples, seed 42) clustered SE + percentile CI for mean net15
    at primary horizon; MDE = 2.8 * clustered SE reported against
    the 4.0 bps gate. Sign-flip null (10,000, seed 42) one-sided p
    for mean net15 > 0 at primary horizon. No supports claim
    without --alpha-adj; futility p > 0.10 noted.
  Independence vs raw V2 H1 sweep triggers computed WITHIN the
    selected segment only (fixing the H2 full-span flaw): Jaccard
    and containment of (date, direction) keys. No gate threshold
    pre-registered for the H4 event-study row; reported only.
  Train/OOS: strict 60/40 timespan split, boundary =
    first_ts + 0.6 * (last_ts - first_ts) over valid bars; days
    assigned by London session open timestamp. Default segment is
    Train; OOS requires explicit --segment oos and must not be run
    until Train is reviewed (OOS opens once).

Memory: scalar per-day accumulators only. No .collect().

Usage (Train first; OOS locked until Train reviewed):
    python scripts/research/h4_momentum_event_study.py \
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
from h0_compression_study import SessionClock, expected_session_minutes  # noqa: E402
from h1_breakout_event_study import (  # noqa: E402
    _H1Bucket, jaccard, segment_of, sign_flip_p,
)

_LONDON_TZ = ZoneInfo("Europe/London")
_NY_TZ = ZoneInfo("America/New_York")

FILTER_MIN_BPS = 25.0
MIN_COVERAGE = 0.80
HORIZONS_MIN = (60, 120, 180)
PRIMARY_HORIZON_MIN = 120
FRICTION_BASE_BPS = 15.0
FRICTION_STRESS_BPS = 22.5
DEFAULT_SEED = 42
DEFAULT_PERMUTATIONS = 10000
DEFAULT_BOOTSTRAP = 10000
MDE_GATE_BPS = 4.0
SPLIT_RATIO = 0.6
_EPS = 1e-9


def passes_filter(r_london_bps: float) -> bool:
    return abs(r_london_bps) >= FILTER_MIN_BPS - _EPS


def direction_of(r_london_bps: float) -> int:
    return 1 if r_london_bps > 0 else -1 if r_london_bps < 0 else 0


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class DayAccum:
    day: datetime.date
    london_open: float = 0.0
    london_close: float = 0.0
    london_bars: int = 0
    dst_mismatch: bool = False
    entry_price: Optional[float] = None
    entry_ts: Optional[int] = None
    _candidates: dict = field(default_factory=dict, repr=False)
    horizon_prices: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        exp = expected_session_minutes("london", self.day)
        return self.london_bars / exp if exp else 0.0

    @property
    def eligible(self) -> bool:
        return (self.day.weekday() < 5 and self.london_bars > 0
                and self.london_open > 0
                and self.coverage >= MIN_COVERAGE)

    @property
    def r_london_bps(self) -> Optional[float]:
        if self.london_open <= 0 or self.london_bars == 0:
            return None
        return (self.london_close / self.london_open - 1.0) * 1e4

    @property
    def ny_open_ts(self) -> int:
        return int(datetime.datetime.combine(
            self.day, datetime.time(9, 30), tzinfo=_NY_TZ).timestamp())

    @property
    def london_open_ts(self) -> int:
        return int(datetime.datetime.combine(
            self.day, datetime.time(8, 0), tzinfo=_LONDON_TZ).timestamp())

    def forward_gross_bps(self, horizon: int) -> Optional[float]:
        r = self.r_london_bps
        price = self.horizon_prices.get(horizon)
        if r is None or self.entry_price is None or price is None:
            return None
        return direction_of(r) * (price / self.entry_price - 1.0) * 1e4

    @property
    def ny_morning_return_bps(self) -> Optional[float]:
        price = self.horizon_prices.get(180)
        if self.entry_price is None or price is None:
            return None
        return (price / self.entry_price - 1.0) * 1e4


# ---------------------------------------------------------------------------
# Streaming collector
# ---------------------------------------------------------------------------

class H4Collector:
    __slots__ = ("clock", "days", "_h1_cur", "_h1_prev",
                 "v2_triggers", "_ny_cache")

    def __init__(self) -> None:
        self.clock = SessionClock()
        self.days: dict[datetime.date, DayAccum] = {}
        self._h1_cur: Optional[_H1Bucket] = None
        self._h1_prev: Optional[_H1Bucket] = None
        # (trigger_ts, key) so independence can be segment-scoped
        self.v2_triggers: list[tuple[int, tuple[datetime.date, str]]] = []
        self._ny_cache: tuple[int, Optional[DayAccum]] = (-1, None)

    def _day(self, day: datetime.date) -> DayAccum:
        acc = self.days.get(day)
        if acc is None:
            acc = DayAccum(day=day)
            self.days[day] = acc
        return acc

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
        direction = "long" if swept_low else "short"
        c2_date = datetime.datetime.fromtimestamp(
            c2.start + 3599, tz=_LONDON_TZ).date()
        self.v2_triggers.append((c2.start + 3600, (c2_date, direction)))

    def _ny_day_for(self, ts: int) -> Optional[DayAccum]:
        """DayAccum whose NY-open window could contain ts, else None.

        Entry/horizon pricing only matters 09:25-12:35 NY; outside
        that, skip the datetime conversion cost via hour cache.
        """
        hour = ts // 3600
        cached_hour, cached = self._ny_cache
        if hour == cached_hour:
            return cached
        ny = datetime.datetime.fromtimestamp(ts, tz=_NY_TZ)
        result = None
        if datetime.time(9, 0) <= ny.time() <= datetime.time(13, 0):
            result = self._day(ny.date())
        self._ny_cache = (hour, result)
        return result

    def feed(self, ts: int, o: float, h: float, l: float, c: float) -> None:
        session, day, mismatch = self.clock.classify(ts)
        if session == "london" and day is not None:
            acc = self._day(day)
            if mismatch:
                acc.dst_mismatch = True
            if acc.london_bars == 0:
                acc.london_open = o
            acc.london_close = c
            acc.london_bars += 1

        # NY entry + horizon pricing (same calendar date as London day)
        acc = self._ny_day_for(ts)
        if acc is not None:
            ny_open = acc.ny_open_ts
            if acc.entry_price is None and ny_open <= ts <= ny_open + 300:
                acc.entry_price = c
                acc.entry_ts = ts + 60
            close_time = ts + 60
            for horizon in HORIZONS_MIN:
                if horizon in acc.horizon_prices:
                    continue
                target = ny_open + horizon * 60
                if target - 300 <= close_time <= target + 300:
                    acc._candidates[horizon] = (close_time, c)
                elif close_time > target + 300:
                    cand = acc._candidates.pop(horizon, None)
                    acc.horizon_prices[horizon] = cand[1] if cand else None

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

    def flush(self) -> None:
        if self._h1_cur is not None:
            self._close_h1(self._h1_cur)
            self._h1_cur = None
        for acc in self.days.values():
            for horizon in HORIZONS_MIN:
                if horizon not in acc.horizon_prices:
                    cand = acc._candidates.pop(horizon, None)
                    acc.horizon_prices[horizon] = cand[1] if cand else None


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


def _round(value: Optional[float], digits: int = 3) -> Optional[float]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(value, digits)


def pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs)
                    * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else None


def horizon_stats(days: list[DayAccum], horizon: int) -> dict:
    gross = [d.forward_gross_bps(horizon) for d in days]
    gross = [g for g in gross if g is not None]
    out: dict = {"n": len(gross), "n_missing": len(days) - len(gross)}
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
    return out


def week_block_bootstrap(days: list[DayAccum], horizon: int = PRIMARY_HORIZON_MIN,
                         friction: float = FRICTION_BASE_BPS,
                         resamples: int = DEFAULT_BOOTSTRAP,
                         seed: int = DEFAULT_SEED) -> dict:
    """Clustered SE/CI for mean net bps, resampling ISO calendar weeks."""
    weeks: dict[tuple[int, int], list[float]] = {}
    for d in days:
        gross = d.forward_gross_bps(horizon)
        if gross is None:
            continue
        iso = d.day.isocalendar()
        weeks.setdefault((iso[0], iso[1]), []).append(gross - friction)
    blocks = list(weeks.values())
    values = [v for block in blocks for v in block]
    if len(blocks) < 2 or not values or resamples <= 0:
        return {"n": len(values), "n_weeks": len(blocks),
                "mean_net_bps": _round(_mean(values)),
                "clustered_se_bps": None, "ci95_bps": None,
                "mde_bps": None, "mde_gate_bps": MDE_GATE_BPS,
                "effect_exceeds_mde_gate": None}
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        total = 0.0
        count = 0
        for _ in range(len(blocks)):
            block = blocks[rng.randrange(len(blocks))]
            total += sum(block)
            count += len(block)
        means.append(total / count)
    means.sort()
    se = _std(means)
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    mean_net = _mean(values)
    return {
        "n": len(values), "n_weeks": len(blocks),
        "mean_net_bps": _round(mean_net),
        "clustered_se_bps": _round(se),
        "ci95_bps": [_round(lo), _round(hi)],
        "mde_bps": _round(2.8 * se) if not math.isnan(se) else None,
        "mde_gate_bps": MDE_GATE_BPS,
        "effect_exceeds_mde_gate": bool(
            not math.isnan(se) and mean_net > MDE_GATE_BPS
            and mean_net > 2.8 * se),
        "resamples": resamples, "seed": seed,
        "note": "ISO calendar-week blocks; MDE = 2.8 * clustered SE",
    }


def analyze(collector: H4Collector, first_ts: int, last_ts: int,
            segment: str = "train", seed: int = DEFAULT_SEED,
            permutations: int = DEFAULT_PERMUTATIONS,
            bootstrap_resamples: int = DEFAULT_BOOTSTRAP,
            alpha_adj: Optional[float] = None) -> dict:
    boundary = first_ts + SPLIT_RATIO * (last_ts - first_ts)

    def in_segment(name: str) -> bool:
        return segment == "all" or name == segment

    eligible = [d for d in collector.days.values()
                if d.eligible
                and in_segment(segment_of(d.london_open_ts, boundary))]
    eligible.sort(key=lambda d: d.day)
    filtered = [d for d in eligible
                if d.r_london_bps is not None
                and passes_filter(d.r_london_bps)]
    entry_missing = [d for d in filtered if d.entry_price is None]
    events = [d for d in filtered if d.entry_price is not None]

    # Independence within segment only (H2 full-span flaw fixed):
    # V2 triggers assigned by trigger timestamp, events by London open.
    v2_in_segment = [(ts, key) for ts, key in collector.v2_triggers
                     if in_segment(segment_of(ts, boundary))]
    v2_keys = {key for _, key in v2_in_segment}
    h4_keys = {(d.day, "long" if direction_of(d.r_london_bps or 0) > 0
                else "short") for d in events}
    jac, inter, union = jaccard(h4_keys, v2_keys)
    containment = inter / len(h4_keys) if h4_keys else 0.0

    gross_primary = [d.forward_gross_bps(PRIMARY_HORIZON_MIN) for d in events]
    gross_primary = [g for g in gross_primary if g is not None]
    p_value = sign_flip_p(gross_primary, permutations=permutations, seed=seed)
    boot = week_block_bootstrap(events, resamples=bootstrap_resamples, seed=seed)

    pairs = [(d.r_london_bps, d.ny_morning_return_bps) for d in eligible
             if d.r_london_bps is not None
             and d.ny_morning_return_bps is not None]
    corr = pearson([p[0] for p in pairs], [p[1] for p in pairs])

    per_year = []
    for year in sorted({d.day.year for d in events}):
        rows = [d for d in events if d.day.year == year]
        per_year.append({
            "year": year, "n": len(rows),
            "horizons": {str(hz): horizon_stats(rows, hz)
                         for hz in HORIZONS_MIN},
        })

    if p_value is None:
        verdict = "no events with forward data; no verdict"
    elif alpha_adj is None:
        verdict = "p reported only; no supports claim (--alpha-adj not supplied)"
        if p_value > 0.10:
            verdict += "; futility bound p>0.10 met"
    elif p_value < alpha_adj:
        verdict = "supports H4 at alpha_adj (sign-flip p, primary horizon)"
    elif p_value > 0.10:
        verdict = "kill (futility): sign-flip p > 0.10"
    else:
        verdict = "inconclusive: alpha_adj <= p <= 0.10"

    return {
        "segment": segment,
        "boundary_utc": datetime.datetime.fromtimestamp(
            boundary, tz=datetime.timezone.utc).isoformat(),
        "config": {
            "predictor": "R_London 08:00-11:00 Europe/London (close-open)/open bps",
            "min_london_coverage": MIN_COVERAGE,
            "filter_min_abs_bps": FILTER_MIN_BPS,
            "entry": "first M1 close, bar starting in [09:30,09:35] America/New_York",
            "horizons_min": list(HORIZONS_MIN),
            "primary_horizon_min": PRIMARY_HORIZON_MIN,
            "friction_base_bps": FRICTION_BASE_BPS,
            "friction_stress_bps": FRICTION_STRESS_BPS,
            "split_ratio": SPLIT_RATIO,
            "seed": seed,
            "permutations": permutations,
            "bootstrap_resamples": bootstrap_resamples,
            "alpha_adj": alpha_adj,
        },
        "n_eligible_days": len(eligible),
        "n_filtered": len(filtered),
        "n_entry_missing": len(entry_missing),
        "n_events": len(events),
        "n_long": sum(1 for d in events
                      if direction_of(d.r_london_bps or 0) > 0),
        "n_short": sum(1 for d in events
                       if direction_of(d.r_london_bps or 0) < 0),
        "descriptive_correlation": {
            "label": "descriptive only, not a test",
            "n_days": len(pairs),
            "pearson_r_london_vs_ny_morning": _round(corr, 4),
        },
        "independence": {
            "scope": "within segment only",
            "v2_trigger_count": len(v2_in_segment),
            "v2_trigger_keys": len(v2_keys),
            "h4_keys": len(h4_keys),
            "intersection": inter,
            "union": union,
            "jaccard": round(jac, 4),
            "containment": round(containment, 4),
            "note": "reported only; no gate threshold pre-registered for H4",
        },
        "horizons": {str(hz): horizon_stats(events, hz)
                     for hz in HORIZONS_MIN},
        "long_horizons": {
            str(hz): horizon_stats(
                [d for d in events if direction_of(d.r_london_bps or 0) > 0],
                hz) for hz in HORIZONS_MIN},
        "short_horizons": {
            str(hz): horizon_stats(
                [d for d in events if direction_of(d.r_london_bps or 0) < 0],
                hz) for hz in HORIZONS_MIN},
        "per_year": per_year,
        "week_block_bootstrap_primary_net15": boot,
        "sign_flip_p_primary_net15": round(p_value, 6)
        if p_value is not None else None,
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
              bootstrap_resamples: int = DEFAULT_BOOTSTRAP,
              alpha_adj: Optional[float] = None,
              batch_size: int = 32768) -> tuple[dict, list[DayAccum]]:
    get_instrument_spec(symbol)
    collector = H4Collector()
    bars = invalid = duplicate = 0
    first_ts: Optional[int] = None
    last_ts: Optional[int] = None
    for ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr in stream_m1_parquet(
            data, batch_size=batch_size):
        for i in range(len(ts_arr)):
            ts = int(ts_arr[i])
            o, h, l, c, v = (float(o_arr[i]), float(h_arr[i]),
                             float(l_arr[i]), float(c_arr[i]),
                             float(v_arr[i]))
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
                     seed=seed, permutations=permutations,
                     bootstrap_resamples=bootstrap_resamples,
                     alpha_adj=alpha_adj)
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
        description="H4 intraday momentum event study "
                    "(pre-registered; Train first, OOS locked).")
    parser.add_argument("--data", required=True,
                        help="Path to M1 Parquet file")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--segment", choices=("train", "oos", "all"),
                        default="train",
                        help="Default train; OOS requires explicit flag "
                             "and must not run until Train is reviewed")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--permutations", type=int,
                        default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--bootstrap-resamples", type=int,
                        default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--alpha-adj", type=float, default=None,
                        help="Attempt-adjusted alpha; omit to report p only")
    parser.add_argument("--output-dir", default="./output")
    args = parser.parse_args()

    result, events = run_study(
        args.data, symbol=args.symbol, segment=args.segment, seed=args.seed,
        permutations=args.permutations,
        bootstrap_resamples=args.bootstrap_resamples,
        alpha_adj=args.alpha_adj)

    os.makedirs(args.output_dir, exist_ok=True)
    run_id = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = _resolve_output_path(
        os.path.join(args.output_dir,
                     f"h4_momentum_events_{args.segment}.csv"), run_id)
    json_path = _resolve_output_path(
        os.path.join(args.output_dir,
                     f"h4_momentum_summary_{args.segment}.json"), run_id)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "date", "direction", "r_london_bps", "london_coverage",
            "dst_mismatch", "entry_price", "fwd60_gross_bps",
            "fwd120_gross_bps", "fwd180_gross_bps",
            "fwd120_net15_bps", "fwd120_net22_5_bps",
        ])
        for d in events:
            def fmt(hz: int, friction: float = 0.0) -> str:
                val = d.forward_gross_bps(hz)
                return "" if val is None else str(round(val - friction, 3))
            writer.writerow([
                d.day.isoformat(),
                "long" if direction_of(d.r_london_bps or 0) > 0 else "short",
                round(d.r_london_bps or 0.0, 3), round(d.coverage, 4),
                int(d.dst_mismatch), d.entry_price,
                fmt(60), fmt(120), fmt(180),
                fmt(120, FRICTION_BASE_BPS), fmt(120, FRICTION_STRESS_BPS),
            ])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    gate = result["independence"]
    boot = result["week_block_bootstrap_primary_net15"]
    corr = result["descriptive_correlation"]
    print(f"H4 momentum event study - {result['symbol']} "
          f"segment={args.segment}  span {result['span_start_utc']} .. "
          f"{result['span_end_utc']} ({result['bars_processed']:,} bars, "
          f"{result['invalid_bars_skipped']} invalid + "
          f"{result['duplicate_or_out_of_order_skipped']} duplicate skipped)")
    print(f"boundary (60/40): {result['boundary_utc']}")
    print(f"eligible days {result['n_eligible_days']}, filtered "
          f"|R_London|>={FILTER_MIN_BPS}bps {result['n_filtered']}, "
          f"entry-missing {result['n_entry_missing']}, events "
          f"{result['n_events']} (long {result['n_long']} / short "
          f"{result['n_short']})")
    print(f"descriptive correlation R_London vs NY morning return: "
          f"r={corr['pearson_r_london_vs_ny_morning']} "
          f"(n={corr['n_days']}, not a test)")
    print(f"independence (within segment): V2 triggers "
          f"{gate['v2_trigger_count']} ({gate['v2_trigger_keys']} keys), "
          f"H4 keys {gate['h4_keys']}, intersection {gate['intersection']}, "
          f"Jaccard {gate['jaccard']}, containment {gate['containment']}")
    for hz in HORIZONS_MIN:
        s = result["horizons"][str(hz)]
        print(f"+{hz}min continuation: n={s['n']} gross mean "
              f"{s['gross']['mean_bps']} median {s['gross']['median_bps']} "
              f"std {s['gross']['std_bps']} | net15 mean "
              f"{s['net15']['mean_bps']} hit {s['net15']['hit_rate']} | "
              f"net22.5 mean {s['net22_5']['mean_bps']}")
    print(f"week-block bootstrap +120 net15: mean {boot['mean_net_bps']} "
          f"clustered SE {boot['clustered_se_bps']} CI95 {boot['ci95_bps']} "
          f"MDE {boot['mde_bps']} vs gate {boot['mde_gate_bps']} bps "
          f"(weeks {boot['n_weeks']})")
    print(f"sign-flip p (+120 net15): "
          f"{result['sign_flip_p_primary_net15']}")
    print(f"Verdict: {result['verdict']}")
    print(f"CSV:  {csv_path}\nJSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
