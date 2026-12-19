#!/usr/bin/env python3
"""H0 volatility-regime transition event study (Track B, research v5 §6).

Hypothesis: Asian-session range compression (below trailing-60-day
20th percentile, strictly prior days) precedes above-median
London-session absolute return / realized range. Direction-free;
H0 is a structural gate, not a tradable strategy. No alpha claim.

Sessions (local time, DST-aware via zoneinfo):
  Asian  19:00-02:00 America/New_York (night before the London day)
  London 08:00-11:00 Europe/London
A "day" is keyed by its London date. Asian bars at >=19:00 NY belong
to the next NY date's session; bars <02:00 NY belong to that NY date,
which aligns the Asian night with the following London morning in
both DST regimes.

Definitions (pre-registered):
  Asian range bps   = (high - low) / mid * 1e4, mid = (high + low) / 2
  London |return|   = |close - open| / open * 1e4 (session open/close)
  London range bps  = (high - low) / mid * 1e4
  Completeness: >= 80% of expected session minutes present
  (expected minutes account for DST transition nights).
  Compression: Asian range < 20th percentile (linear interpolation)
  of the trailing 60 complete Asian days, strictly prior only.

Nulls: enumerated circular block shifts of the label series
(k multiple of 5 trading days, 20 <= k <= N-20; weekday alignment and
autocorrelation preserved) and weekday-aligned one-week block
bootstrap of labels (>=10,000 resamples, fixed seed) for p-value
resolution (v5.1 amendment A1). Bootstrap p governs; shift p is a
robustness check. Test statistic: difference of group means
(compressed minus non-compressed); medians reported as effect size.

Memory: one scalar accumulator per day (~1.5k days), M1 bars stream
in batches. No .collect(), no full-frame loads.

Usage:
    python scripts/h0_compression_study.py --data XAUUSD_M1.parquet \
        --symbol XAUUSD --alpha-adj 0.00417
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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import _data_fingerprint, _resolve_output_path, stream_m1_parquet  # noqa: E402
from core.aggregator import validate_m1_bar  # noqa: E402
from core.instruments import get_instrument_spec  # noqa: E402

_NY_TZ = ZoneInfo("America/New_York")
_LONDON_TZ = ZoneInfo("Europe/London")

TRAILING_DAYS = 60
COMPRESSION_QUANTILE = 0.20
MIN_COVERAGE = 0.80
DEFAULT_SEED = 42
DEFAULT_BOOTSTRAP_RESAMPLES = 10000


# ---------------------------------------------------------------------------
# Session classification
# ---------------------------------------------------------------------------

class SessionClock:
    """DST-aware session assignment with hour-bucket cached offsets."""

    __slots__ = ("_hour", "_ny_off", "_lon_off", "_ny_date", "_lon_date",
                 "_ny_min0", "_lon_min0", "_mismatch")

    def __init__(self) -> None:
        self._hour = -1
        self._ny_off = 0
        self._lon_off = 0
        self._ny_date = datetime.date(1970, 1, 1)
        self._lon_date = datetime.date(1970, 1, 1)
        self._ny_min0 = 0
        self._lon_min0 = 0
        self._mismatch = False

    def _refresh(self, ts: int) -> None:
        hour = ts // 3600
        if hour == self._hour:
            return
        self._hour = hour
        ny = datetime.datetime.fromtimestamp(ts, tz=_NY_TZ)
        lon = datetime.datetime.fromtimestamp(ts, tz=_LONDON_TZ)
        self._ny_off = int(ny.utcoffset().total_seconds()) // 60
        self._lon_off = int(lon.utcoffset().total_seconds()) // 60
        # Local date/minute at the start of this UTC hour. NY/London
        # offsets are whole hours, so minute-of-hour is shared.
        ny0 = datetime.datetime.fromtimestamp(hour * 3600, tz=_NY_TZ)
        lon0 = datetime.datetime.fromtimestamp(hour * 3600, tz=_LONDON_TZ)
        self._ny_date = ny0.date()
        self._lon_date = lon0.date()
        self._ny_min0 = ny0.hour * 60
        self._lon_min0 = lon0.hour * 60
        # Normal London-NY offset difference is 5h; DST mismatch weeks
        # (US/EU clock changes out of sync) make it 4h.
        self._mismatch = (self._lon_off - self._ny_off) != 300

    def classify(self, ts: int) -> tuple[Optional[str], Optional[datetime.date], bool]:
        """Return (session, session_date, dst_mismatch) for an M1 bar.

        session is "asian", "london", or None. Asian session_date is
        the London date it precedes (NY date after the 19:00 start).
        """
        self._refresh(ts)
        minute = (ts % 3600) // 60
        ny_min = self._ny_min0 + minute
        lon_min = self._lon_min0 + minute
        if ny_min >= 19 * 60:
            return "asian", self._ny_date + datetime.timedelta(days=1), self._mismatch
        if ny_min < 2 * 60:
            return "asian", self._ny_date, self._mismatch
        if 8 * 60 <= lon_min < 11 * 60:
            return "london", self._lon_date, self._mismatch
        return None, None, self._mismatch


def expected_session_minutes(session: str, day: datetime.date) -> int:
    """Expected M1 count for a session, DST-transition aware."""
    if session == "asian":
        start = datetime.datetime.combine(
            day - datetime.timedelta(days=1), datetime.time(19, 0), tzinfo=_NY_TZ)
        end = datetime.datetime.combine(day, datetime.time(2, 0), tzinfo=_NY_TZ)
    elif session == "london":
        start = datetime.datetime.combine(day, datetime.time(8, 0), tzinfo=_LONDON_TZ)
        end = datetime.datetime.combine(day, datetime.time(11, 0), tzinfo=_LONDON_TZ)
    else:
        raise ValueError(f"Unknown session: {session!r}")
    return int(round((end.timestamp() - start.timestamp()) / 60.0))


# ---------------------------------------------------------------------------
# Per-day accumulation
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class DayAccum:
    day: datetime.date
    asian_high: float = 0.0
    asian_low: float = math.inf
    asian_bars: int = 0
    london_open: float = 0.0
    london_close: float = 0.0
    london_high: float = 0.0
    london_low: float = math.inf
    london_bars: int = 0
    dst_mismatch: bool = False


@dataclass(slots=True)
class DayRecord:
    day: datetime.date
    weekday: int
    asian_range_bps: Optional[float]
    asian_coverage: float
    london_abs_return_bps: Optional[float]
    london_range_bps: Optional[float]
    london_coverage: float
    dst_mismatch: bool
    complete: bool
    compression: Optional[bool] = None
    asian_percentile: Optional[float] = None  # rank vs trailing 60, 0-100
    trailing_median_asian_bps: Optional[float] = None


class DayCollector:
    """Scalar per-day session accumulators fed from the M1 stream."""

    __slots__ = ("clock", "days")

    def __init__(self) -> None:
        self.clock = SessionClock()
        self.days: dict[datetime.date, DayAccum] = {}

    def feed(self, ts: int, o: float, h: float, l: float, c: float) -> None:
        session, day, mismatch = self.clock.classify(ts)
        if session is None or day is None:
            return
        acc = self.days.get(day)
        if acc is None:
            acc = DayAccum(day=day)
            self.days[day] = acc
        if mismatch:
            acc.dst_mismatch = True
        if session == "asian":
            if h > acc.asian_high:
                acc.asian_high = h
            if l < acc.asian_low:
                acc.asian_low = l
            acc.asian_bars += 1
        else:
            if acc.london_bars == 0:
                acc.london_open = o
            acc.london_close = c
            if h > acc.london_high:
                acc.london_high = h
            if l < acc.london_low:
                acc.london_low = l
            acc.london_bars += 1

    def records(self) -> list[DayRecord]:
        out: list[DayRecord] = []
        for day in sorted(self.days):
            acc = self.days[day]
            asian_exp = expected_session_minutes("asian", day)
            london_exp = expected_session_minutes("london", day)
            asian_cov = acc.asian_bars / asian_exp if asian_exp else 0.0
            london_cov = acc.london_bars / london_exp if london_exp else 0.0
            asian_range = None
            if acc.asian_bars > 0 and acc.asian_low != math.inf:
                mid = (acc.asian_high + acc.asian_low) / 2.0
                if mid > 0:
                    asian_range = (acc.asian_high - acc.asian_low) / mid * 1e4
            london_abs = None
            london_range = None
            if acc.london_bars > 0 and acc.london_open > 0:
                london_abs = abs(acc.london_close - acc.london_open) / acc.london_open * 1e4
                mid = (acc.london_high + acc.london_low) / 2.0
                if mid > 0:
                    london_range = (acc.london_high - acc.london_low) / mid * 1e4
            complete = (
                asian_cov >= MIN_COVERAGE
                and london_cov >= MIN_COVERAGE
                and asian_range is not None
                and london_abs is not None
                and day.weekday() < 5  # weekend London days excluded
            )
            out.append(DayRecord(
                day=day, weekday=day.weekday(),
                asian_range_bps=asian_range, asian_coverage=round(asian_cov, 4),
                london_abs_return_bps=london_abs,
                london_range_bps=london_range,
                london_coverage=round(london_cov, 4),
                dst_mismatch=acc.dst_mismatch, complete=complete,
            ))
        label_compression(out)
        return out


# ---------------------------------------------------------------------------
# Compression labels (strictly prior trailing window; no lookahead)
# ---------------------------------------------------------------------------

def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return math.nan
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def label_compression(records: list[DayRecord]) -> None:
    """Label each complete day vs the trailing 60 complete Asian days.

    Only days strictly before the labelled day enter its window, so
    labels are stable under appending future data (no lookahead).
    Incomplete days neither receive labels nor enter windows.
    """
    history: list[float] = []  # complete Asian ranges, chronological
    for rec in records:
        if not rec.complete or rec.asian_range_bps is None:
            continue
        if len(history) >= TRAILING_DAYS:
            window = history[-TRAILING_DAYS:]
            threshold = _percentile(sorted(window), COMPRESSION_QUANTILE)
            rec.compression = rec.asian_range_bps < threshold
            below = sum(1 for v in window if v < rec.asian_range_bps)
            equal = sum(1 for v in window if v == rec.asian_range_bps)
            rec.asian_percentile = 100.0 * (below + 0.5 * equal) / len(window)
            rec.trailing_median_asian_bps = _percentile(sorted(window), 0.5)
        history.append(rec.asian_range_bps)


# ---------------------------------------------------------------------------
# Statistics: effect, block-shift null, block bootstrap, Spearman
# ---------------------------------------------------------------------------

def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _median(values: list[float]) -> float:
    return _percentile(sorted(values), 0.5) if values else math.nan


def _mean_diff(labels: list[bool], outcomes: list[float]) -> float:
    """Mean outcome, compressed minus non-compressed."""
    sum_c = sum_o = 0.0
    n_c = n_o = 0
    for lab, val in zip(labels, outcomes):
        if lab:
            sum_c += val
            n_c += 1
        else:
            sum_o += val
            n_o += 1
    if n_c == 0 or n_o == 0:
        return math.nan
    return sum_c / n_c - sum_o / n_o


def admissible_shifts(n: int) -> list[int]:
    """Circular shifts preserving weekday alignment + autocorrelation."""
    return [k for k in range(20, n - 19) if k % 5 == 0]


def block_shift_p(labels: list[bool], outcomes: list[float]) -> tuple[float, int]:
    """Enumerated circular block-shift permutation p-value (plus-one)."""
    observed = _mean_diff(labels, outcomes)
    shifts = admissible_shifts(len(labels))
    if not shifts or math.isnan(observed):
        return math.nan, len(shifts)
    extreme = 0
    for k in shifts:
        shifted = labels[-k:] + labels[:-k]
        if _mean_diff(shifted, outcomes) >= observed:
            extreme += 1
    return (1 + extreme) / (1 + len(shifts)), len(shifts)


def block_bootstrap_p(
    labels: list[bool], outcomes: list[float],
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = DEFAULT_SEED,
) -> float:
    """Weekday-aligned one-week block bootstrap null p-value (plus-one).

    Label series is cut into consecutive 5-trading-day blocks (weekday
    aligned when the series starts on a Monday; alignment is exact in
    trading-day steps regardless) and blocks are resampled with
    replacement against fixed outcomes, preserving within-week label
    autocorrelation while breaking the label-outcome link.
    """
    n = len(labels)
    observed = _mean_diff(labels, outcomes)
    if n < 25 or resamples <= 0 or math.isnan(observed):
        return math.nan
    blocks = [labels[i:i + 5] for i in range(0, n - 4, 5)]
    if not blocks:
        return math.nan
    rng = random.Random(seed)
    extreme = 0
    for _ in range(resamples):
        resampled: list[bool] = []
        while len(resampled) < n:
            resampled.extend(blocks[rng.randrange(len(blocks))])
        if _mean_diff(resampled[:n], outcomes) >= observed:
            extreme += 1
    return (1 + extreme) / (1 + resamples)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or len(xs) != len(ys):
        return math.nan
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(
        sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else math.nan


def _effect(labels: list[bool], outcomes: list[float]) -> dict:
    comp = [v for lab, v in zip(labels, outcomes) if lab]
    other = [v for lab, v in zip(labels, outcomes) if not lab]
    med_c, med_o = _median(comp), _median(other)
    return {
        "n_compressed": len(comp),
        "n_other": len(other),
        "median_compressed_bps": round(med_c, 3) if comp else None,
        "median_other_bps": round(med_o, 3) if other else None,
        "median_diff_bps": round(med_c - med_o, 3) if comp and other else None,
        "median_ratio": round(med_c / med_o, 4) if comp and other and med_o else None,
        "mean_compressed_bps": round(_mean(comp), 3) if comp else None,
        "mean_other_bps": round(_mean(other), 3) if other else None,
        "mean_diff_bps": round(_mean(comp) - _mean(other), 3) if comp and other else None,
    }


def analyze(
    records: list[DayRecord],
    seed: int = DEFAULT_SEED,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    alpha_adj: Optional[float] = None,
) -> dict:
    """Primary test + robustness + regime decomposition on labelled days."""
    labelled = [r for r in records if r.complete and r.compression is not None]
    labels = [bool(r.compression) for r in labelled]
    abs_ret = [float(r.london_abs_return_bps) for r in labelled]
    lon_range = [float(r.london_range_bps) for r in labelled]

    result: dict = {
        "n_days_total": len(records),
        "n_complete": sum(1 for r in records if r.complete),
        "n_labelled": len(labelled),
        "n_compressed": sum(labels),
        "compression_rate": round(sum(labels) / len(labels), 4) if labels else None,
        "dst_mismatch_days_labelled": sum(1 for r in labelled if r.dst_mismatch),
        "config": {
            "trailing_days": TRAILING_DAYS,
            "compression_quantile": COMPRESSION_QUANTILE,
            "min_coverage": MIN_COVERAGE,
            "seed": seed,
            "bootstrap_resamples": bootstrap_resamples,
            "alpha_adj": alpha_adj,
        },
    }

    for name, outcomes in (("london_abs_return", abs_ret),
                           ("london_range", lon_range)):
        shift_p, n_shifts = block_shift_p(labels, outcomes)
        boot_p = block_bootstrap_p(labels, outcomes, bootstrap_resamples, seed)
        entry = _effect(labels, outcomes)
        entry["block_shift_p"] = round(shift_p, 6) if not math.isnan(shift_p) else None
        entry["n_shifts"] = n_shifts
        entry["bootstrap_p"] = round(boot_p, 6) if not math.isnan(boot_p) else None
        result[name] = entry

    # Decile robustness: Asian percentile bin vs London outcomes.
    deciles = []
    for d in range(10):
        rows = [r for r in labelled
                if r.asian_percentile is not None
                and d * 10 <= r.asian_percentile < (d + 1) * 10]
        deciles.append({
            "decile": d + 1,
            "asian_percentile_band": f"{d * 10}-{(d + 1) * 10}",
            "n": len(rows),
            "median_london_abs_return_bps": (
                round(_median([float(r.london_abs_return_bps) for r in rows]), 3)
                if rows else None),
            "median_london_range_bps": (
                round(_median([float(r.london_range_bps) for r in rows]), 3)
                if rows else None),
        })
    pct = [float(r.asian_percentile) for r in labelled]
    result["deciles"] = deciles
    result["spearman_asian_pct_vs_abs_return"] = round(
        spearman(pct, abs_ret), 4) if labelled else None
    result["spearman_asian_pct_vs_range"] = round(
        spearman(pct, lon_range), 4) if labelled else None

    # Regime decomposition: per-year, vol terciles, DST sensitivity.
    per_year = []
    for year in sorted({r.day.year for r in labelled}):
        rows = [r for r in labelled if r.day.year == year]
        eff = _effect([bool(r.compression) for r in rows],
                      [float(r.london_abs_return_bps) for r in rows])
        per_year.append({"year": year, "n": len(rows), **eff})
    result["per_year_abs_return"] = per_year

    vol_values = sorted(float(r.trailing_median_asian_bps) for r in labelled)
    terciles = []
    if vol_values:
        t1, t2 = _percentile(vol_values, 1 / 3), _percentile(vol_values, 2 / 3)
        for name, rows in (
            ("low", [r for r in labelled if float(r.trailing_median_asian_bps) <= t1]),
            ("mid", [r for r in labelled if t1 < float(r.trailing_median_asian_bps) <= t2]),
            ("high", [r for r in labelled if float(r.trailing_median_asian_bps) > t2]),
        ):
            eff = _effect([bool(r.compression) for r in rows],
                           [float(r.london_abs_return_bps) for r in rows])
            terciles.append({"vol_tercile": name, "n": len(rows), **eff})
    result["vol_terciles_abs_return"] = terciles

    no_mismatch = [r for r in labelled if not r.dst_mismatch]
    result["dst_mismatch_excluded_abs_return"] = {
        "n": len(no_mismatch),
        **_effect([bool(r.compression) for r in no_mismatch],
                  [float(r.london_abs_return_bps) for r in no_mismatch]),
    }

    # Capped verdict language. Bootstrap p on |return| governs.
    boot_p = result["london_abs_return"]["bootstrap_p"]
    if boot_p is None:
        verdict = "insufficient labelled days; no verdict"
    elif alpha_adj is None:
        verdict = ("p-values reported only; no supports claim "
                   "(--alpha-adj not supplied)")
        if boot_p > 0.10:
            verdict += "; futility bound p>0.10 met"
    elif boot_p < alpha_adj:
        verdict = "supports H0 gate hypothesis at alpha_adj (bootstrap p governs)"
    elif boot_p > 0.10:
        verdict = "kill (futility): bootstrap p > 0.10"
    else:
        verdict = "inconclusive: alpha_adj <= p <= 0.10"
    result["verdict"] = verdict
    return result


# ---------------------------------------------------------------------------
# Streaming driver + CLI
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent.parent),
             "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    return "unknown"


def run_study(
    data: str, symbol: str = "XAUUSD", seed: int = DEFAULT_SEED,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    alpha_adj: Optional[float] = None, batch_size: int = 32768,
) -> tuple[dict, list[DayRecord]]:
    get_instrument_spec(symbol)  # fail loud on unknown symbol
    collector = DayCollector()
    bars = invalid = duplicate = 0
    last_ts: Optional[int] = None
    first_ts: Optional[int] = None
    for ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr in stream_m1_parquet(
        data, batch_size=batch_size
    ):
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
            last_ts = ts
            if first_ts is None:
                first_ts = ts
            collector.feed(ts, o, h, l, c)

    records = collector.records()
    result = analyze(records, seed=seed,
                     bootstrap_resamples=bootstrap_resamples,
                     alpha_adj=alpha_adj)
    result.update({
        "data": data,
        "symbol": symbol.upper(),
        "git_sha": _git_sha(),
        "data_fingerprint": _data_fingerprint(data),
        "bars_processed": bars,
        "invalid_bars_skipped": invalid,
        "duplicate_or_out_of_order_skipped": duplicate,
        "span_start_utc": (
            datetime.datetime.fromtimestamp(first_ts, tz=datetime.timezone.utc).isoformat()
            if first_ts is not None else None),
        "span_end_utc": (
            datetime.datetime.fromtimestamp(last_ts, tz=datetime.timezone.utc).isoformat()
            if last_ts is not None else None),
    })
    return result, records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="H0 Asian-compression -> London-expansion event study "
                    "(Track B gate; no alpha claim).")
    parser.add_argument("--data", required=True, help="Path to M1 Parquet file")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Pre-registered bootstrap seed (default 42)")
    parser.add_argument("--bootstrap-resamples", type=int,
                        default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--alpha-adj", type=float, default=None,
                        help="Attempt-adjusted alpha; omit to report p only")
    parser.add_argument("--output-dir", default="./output")
    args = parser.parse_args()

    result, records = run_study(
        args.data, symbol=args.symbol, seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples, alpha_adj=args.alpha_adj)

    os.makedirs(args.output_dir, exist_ok=True)
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = _resolve_output_path(
        os.path.join(args.output_dir, "h0_compression_days.csv"), run_id)
    json_path = _resolve_output_path(
        os.path.join(args.output_dir, "h0_compression_summary.json"), run_id)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "date", "weekday", "asian_range_bps", "asian_coverage",
            "london_abs_return_bps", "london_range_bps", "london_coverage",
            "dst_mismatch", "complete", "compression", "asian_percentile",
            "trailing_median_asian_bps",
        ])
        for r in records:
            writer.writerow([
                r.day.isoformat(), r.weekday,
                "" if r.asian_range_bps is None else round(r.asian_range_bps, 3),
                r.asian_coverage,
                "" if r.london_abs_return_bps is None else round(r.london_abs_return_bps, 3),
                "" if r.london_range_bps is None else round(r.london_range_bps, 3),
                r.london_coverage, int(r.dst_mismatch), int(r.complete),
                "" if r.compression is None else int(r.compression),
                "" if r.asian_percentile is None else round(r.asian_percentile, 2),
                "" if r.trailing_median_asian_bps is None
                else round(r.trailing_median_asian_bps, 3),
            ])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"H0 compression study - {result['symbol']}  "
          f"span {result['span_start_utc']} .. {result['span_end_utc']} "
          f"({result['bars_processed']:,} bars, "
          f"{result['invalid_bars_skipped']} invalid + "
          f"{result['duplicate_or_out_of_order_skipped']} duplicate skipped)")
    print(f"days: {result['n_days_total']} total, {result['n_complete']} complete, "
          f"{result['n_labelled']} labelled, {result['n_compressed']} compressed "
          f"(rate {result['compression_rate']}), "
          f"{result['dst_mismatch_days_labelled']} DST-mismatch labelled days")
    for name in ("london_abs_return", "london_range"):
        e = result[name]
        print(f"\n{name}: median compressed {e['median_compressed_bps']} bps vs "
              f"other {e['median_other_bps']} bps "
              f"(diff {e['median_diff_bps']} bps, ratio {e['median_ratio']}); "
              f"mean diff {e['mean_diff_bps']} bps")
        print(f"  bootstrap p={e['bootstrap_p']} (governs), "
              f"block-shift p={e['block_shift_p']} over {e['n_shifts']} shifts")
    print(f"\nSpearman Asian pct vs |return|: "
          f"{result['spearman_asian_pct_vs_abs_return']}; "
          f"vs range: {result['spearman_asian_pct_vs_range']}")
    print("deciles (Asian pct band: n, median |return| bps): " + "; ".join(
        f"{d['asian_percentile_band']}: {d['n']}, "
        f"{d['median_london_abs_return_bps']}" for d in result["deciles"]))
    print(f"\nVerdict: {result['verdict']}")
    print(f"CSV:  {csv_path}\nJSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
