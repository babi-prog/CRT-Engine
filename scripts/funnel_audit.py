#!/usr/bin/env python3
"""CRT trigger census (funnel audit, spec section 10.2).

Streams an M1 parquet once and counts raw CRT sweep geometry on H1 and
NY-anchored 4H buckets, without engine state: no in-trade blocking, no
position management. This is an upper bound on tradeable triggers and
answers, before any V3 strategy code exists:

  * Does the H1 trigger family contain >= ~700 raw triggers?
  * What do session windows, bps gates, and the RR gate each cost?
  * What stop-bps regime does the raw pattern actually offer?

Memory: scalar bucket accumulators per timeframe plus one float per
geometry-passing trigger for sl_bps percentiles (bounded by bucket
count: ~60k H1 buckets over 7 years, well under 1 MB). No .collect(),
no full-frame loads; M1 bars stream in batches via backtest.py.

Usage:
    python scripts/funnel_audit.py --data XAUUSD_M1.parquet --symbol XAUUSD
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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import _resolve_output_path, stream_m1_parquet  # noqa: E402
from core.aggregator import StreamingBarAggregator, validate_m1_bar  # noqa: E402
from core.instruments import get_instrument_spec  # noqa: E402

_NY_TZ = ZoneInfo("America/New_York")
_LONDON_TZ = ZoneInfo("Europe/London")

SESSIONS = ("all", "london_ny", "kz_xau")
BPS_GATES = ((0.0, 0.0), (10.0, 15.0), (20.0, 30.0))
RR_GATES = (1.0, 1.5, 2.0, 3.0)
TIMEFRAMES = ("H1", "4H")


@dataclass(slots=True)
class Bucket:
    start: int
    next_start: int
    open: float
    high: float
    low: float
    close: float
    m1_count: int = 1


class SessionClock:
    """DST-aware session checks with hour-bucket cached UTC offsets."""

    __slots__ = ("_hour", "_ny_off", "_lon_off")

    def __init__(self) -> None:
        self._hour = -1
        self._ny_off = 0
        self._lon_off = 0

    def _local_minutes(self, ts: int) -> tuple[int, int]:
        hour = ts // 3600
        if hour != self._hour:
            self._hour = hour
            ny = datetime.datetime.fromtimestamp(ts, tz=_NY_TZ).utcoffset()
            lon = datetime.datetime.fromtimestamp(ts, tz=_LONDON_TZ).utcoffset()
            self._ny_off = int(ny.total_seconds()) // 60 if ny else 0
            self._lon_off = int(lon.total_seconds()) // 60 if lon else 0
        utc_min = ts // 60
        return (utc_min + self._ny_off) % 1440, (utc_min + self._lon_off) % 1440

    def in_session(self, profile: str, ts: int) -> bool:
        if profile == "all":
            return True
        ny_min, lon_min = self._local_minutes(ts)
        if profile == "london_ny":
            # Legacy Batch C windows: NY 09:30-12:30, London 08:00-11:00.
            return (570 <= ny_min < 750) or (480 <= lon_min < 660)
        if profile == "kz_xau":
            # V3 killzones: London 08:00-10:00, NY 09:30-11:30.
            return (480 <= lon_min < 600) or (570 <= ny_min < 690)
        raise ValueError(f"Unknown session profile: {profile!r}")


class TriggerCensus:
    """Scalar H1/4H bucket accumulators + sweep-geometry grid counts."""

    __slots__ = (
        "clock", "_agg4h", "_cur", "_prev_closed",
        "pairs_evaluated", "geometry_pass", "geometry_no_c3",
        "grid", "sl_bps_values",
    )

    def __init__(self) -> None:
        self.clock = SessionClock()
        # Reuse the engine aggregator only for NY-anchored 4H bounds so
        # DST bucket logic exists in exactly one place.
        self._agg4h = StreamingBarAggregator()
        self._cur: dict[str, Optional[Bucket]] = {tf: None for tf in TIMEFRAMES}
        self._prev_closed: dict[str, Optional[Bucket]] = {tf: None for tf in TIMEFRAMES}
        self.pairs_evaluated: dict[str, int] = {tf: 0 for tf in TIMEFRAMES}
        self.geometry_pass: dict[str, int] = {tf: 0 for tf in TIMEFRAMES}
        self.geometry_no_c3: dict[str, int] = {tf: 0 for tf in TIMEFRAMES}
        self.grid: dict[tuple, int] = {}
        self.sl_bps_values: dict[str, list] = {tf: [] for tf in TIMEFRAMES}

    def _bounds(self, tf: str, ts: int) -> tuple[int, int]:
        if tf == "H1":
            start = (ts // 3600) * 3600
            return start, start + 3600
        cur = self._cur[tf]
        if cur is not None and cur.start <= ts < cur.next_start:
            return cur.start, cur.next_start
        return self._agg4h._calc_4h_bounds(ts)

    def feed(self, ts: int, o: float, h: float, l: float, c: float) -> None:
        for tf in TIMEFRAMES:
            start, nxt = self._bounds(tf, ts)
            cur = self._cur[tf]
            if cur is None:
                self._cur[tf] = Bucket(start, nxt, o, h, l, c)
            elif start == cur.start:
                if h > cur.high:
                    cur.high = h
                if l < cur.low:
                    cur.low = l
                cur.close = c
                cur.m1_count += 1
            else:
                # Bucket rollover: `cur` closes now. The current bar is
                # the first M1 of the next bucket; it is the C3 open
                # only when that bucket immediately follows C2.
                c3_open = o if start == cur.next_start else None
                c3_ts = ts if start == cur.next_start else None
                prev = self._prev_closed[tf]
                if prev is not None and cur.start == prev.next_start:
                    self._evaluate_pair(tf, prev, cur, c3_open, c3_ts)
                self._prev_closed[tf] = cur
                self._cur[tf] = Bucket(start, nxt, o, h, l, c)

    def _evaluate_pair(
        self,
        tf: str,
        c1: Bucket,
        c2: Bucket,
        c3_open: Optional[float],
        c3_ts: Optional[int],
    ) -> None:
        if c1.high <= c1.low or c2.high <= c2.low:
            return
        self.pairs_evaluated[tf] += 1
        swept_high = c2.high > c1.high
        swept_low = c2.low < c1.low
        closed_inside = c1.low < c2.close < c1.high
        if not ((swept_high ^ swept_low) and closed_inside):
            return
        self.geometry_pass[tf] += 1
        if c3_open is None or c3_ts is None:
            # Geometry exists but the C3 bucket is missing (gap): no
            # entry reference, so downstream gates cannot be evaluated.
            self.geometry_no_c3[tf] += 1
            return
        entry = c3_open
        if swept_high:
            sl = c2.high
            sl_dist = sl - entry
        else:
            sl = c2.low
            sl_dist = entry - sl
        tp1 = (c1.high + c1.low) * 0.5
        tp1_dist = abs(tp1 - entry)
        if sl_dist <= 0.0 or entry <= 0.0:
            return
        sl_bps = sl_dist / entry * 10000.0
        tp1_bps = tp1_dist / entry * 10000.0
        rr = tp1_dist / sl_dist
        self.sl_bps_values[tf].append(sl_bps)
        for session in SESSIONS:
            if not self.clock.in_session(session, c3_ts):
                continue
            for min_sl, min_tp in BPS_GATES:
                if sl_bps < min_sl or tp1_bps < min_tp:
                    continue
                for min_rr in RR_GATES:
                    if rr < min_rr:
                        continue
                    key = (tf, session, min_sl, min_tp, min_rr)
                    self.grid[key] = self.grid.get(key, 0) + 1

    def percentile(self, tf: str, q: float) -> float:
        values = sorted(self.sl_bps_values[tf])
        if not values:
            return 0.0
        if len(values) == 1:
            return float(values[0])
        pos = q * (len(values) - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(values) - 1)
        frac = pos - lo
        return float(values[lo]) * (1.0 - frac) + float(values[hi]) * frac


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


def run_census(data: str, symbol: str = "XAUUSD", batch_size: int = 32768) -> dict:
    get_instrument_spec(symbol)  # fail loud on unknown symbol
    census = TriggerCensus()
    bars_processed = 0
    invalid_skipped = 0
    duplicate_skipped = 0
    last_ts: Optional[int] = None
    first_ts: Optional[int] = None

    for ts_arr, o_arr, h_arr, l_arr, c_arr, v_arr in stream_m1_parquet(
        data, batch_size=batch_size
    ):
        for i in range(len(ts_arr)):
            ts = int(ts_arr[i])
            o, h, l, c, v = (
                float(o_arr[i]), float(h_arr[i]), float(l_arr[i]),
                float(c_arr[i]), float(v_arr[i]),
            )
            bars_processed += 1
            if last_ts is not None and ts <= last_ts:
                duplicate_skipped += 1
                continue
            if not validate_m1_bar(ts, o, h, l, c, v):
                invalid_skipped += 1
                continue
            last_ts = ts
            if first_ts is None:
                first_ts = ts
            census.feed(ts, o, h, l, c)

    span_years = (
        (last_ts - first_ts) / (365.25 * 86400)
        if first_ts is not None and last_ts is not None and last_ts > first_ts
        else 0.0
    )

    def iso(ts: Optional[int]) -> Optional[str]:
        if ts is None:
            return None
        return datetime.datetime.fromtimestamp(
            ts, tz=datetime.timezone.utc
        ).isoformat()

    rows = []
    for tf in TIMEFRAMES:
        for session in SESSIONS:
            for min_sl, min_tp in BPS_GATES:
                for min_rr in RR_GATES:
                    count = census.grid.get((tf, session, min_sl, min_tp, min_rr), 0)
                    rows.append({
                        "timeframe": tf,
                        "session": session,
                        "min_sl_bps": min_sl,
                        "min_tp_bps": min_tp,
                        "min_rr": min_rr,
                        "triggers": count,
                        "triggers_per_year": (
                            round(count / span_years, 2) if span_years > 0 else 0.0
                        ),
                    })

    headline = {}
    for tf in TIMEFRAMES:
        cell = census.grid.get((tf, "kz_xau", 10.0, 15.0, 1.5), 0)
        headline[tf] = {
            "pairs_evaluated": census.pairs_evaluated[tf],
            "geometry_pass": census.geometry_pass[tf],
            "geometry_no_c3_open": census.geometry_no_c3[tf],
            "geometry_per_year": (
                round(census.geometry_pass[tf] / span_years, 2)
                if span_years > 0 else 0.0
            ),
            "kz_xau_10_15_rr1.5": cell,
            "kz_xau_10_15_rr1.5_per_year": (
                round(cell / span_years, 2) if span_years > 0 else 0.0
            ),
            "sl_bps_p10": round(census.percentile(tf, 0.10), 2),
            "sl_bps_p50": round(census.percentile(tf, 0.50), 2),
            "sl_bps_p90": round(census.percentile(tf, 0.90), 2),
        }

    return {
        "data": data,
        "symbol": symbol.upper(),
        "git_sha": _git_sha(),
        "bars_processed": bars_processed,
        "invalid_bars_skipped": invalid_skipped,
        "duplicate_or_out_of_order_skipped": duplicate_skipped,
        "span_start_utc": iso(first_ts),
        "span_end_utc": iso(last_ts),
        "span_years": round(span_years, 6),
        "headline": headline,
        "grid": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CRT trigger census: raw H1/4H sweep geometry counts "
                    "by session x bps gates x RR (spec section 10.2)."
    )
    parser.add_argument("--data", required=True, help="Path to M1 Parquet file")
    parser.add_argument("--symbol", default="XAUUSD",
                        help="Instrument symbol (validated, label only)")
    parser.add_argument("--out-prefix", default="./output/funnel_audit",
                        help="Output prefix; writes <prefix>.csv and <prefix>.json, "
                             "never overwriting (run-id suffix if taken)")
    parser.add_argument("--batch-size", type=int, default=32768)
    args = parser.parse_args()

    result = run_census(args.data, symbol=args.symbol, batch_size=args.batch_size)

    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.dirname(os.path.abspath(args.out_prefix))
    os.makedirs(out_dir, exist_ok=True)
    csv_path = _resolve_output_path(f"{args.out_prefix}.csv", run_id)
    json_path = _resolve_output_path(f"{args.out_prefix}.json", run_id)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "timeframe", "session", "min_sl_bps", "min_tp_bps", "min_rr",
            "triggers", "triggers_per_year",
        ])
        writer.writeheader()
        writer.writerows(result["grid"])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"CRT trigger census - {result['symbol']}  "
          f"span {result['span_start_utc']} .. {result['span_end_utc']} "
          f"({result['span_years']} years, {result['bars_processed']:,} bars, "
          f"{result['invalid_bars_skipped']} invalid + "
          f"{result['duplicate_or_out_of_order_skipped']} duplicate skipped)")
    for tf in TIMEFRAMES:
        h = result["headline"][tf]
        print(f"\n{tf}: pairs={h['pairs_evaluated']:,}  "
              f"geometry={h['geometry_pass']:,} ({h['geometry_per_year']}/yr, "
              f"{h['geometry_no_c3_open']} without C3 open)  "
              f"sl_bps p10/p50/p90 = {h['sl_bps_p10']}/{h['sl_bps_p50']}/{h['sl_bps_p90']}")
        print(f"    kz_xau + 10/15 bps + RR>=1.5: {h['kz_xau_10_15_rr1.5']:,} "
              f"({h['kz_xau_10_15_rr1.5_per_year']}/yr)")
        for session in SESSIONS:
            cells = []
            for min_sl, min_tp in BPS_GATES:
                row = [str(next(r["triggers"] for r in result["grid"]
                                if r["timeframe"] == tf and r["session"] == session
                                and r["min_sl_bps"] == min_sl
                                and r["min_tp_bps"] == min_tp
                                and r["min_rr"] == rr))
                       for rr in RR_GATES]
                cells.append(f"bps{min_sl:g}/{min_tp:g}: " + "/".join(row))
            print(f"    {session:10s} RR 1.0/1.5/2.0/3.0  " + "   ".join(cells))
    print(f"\nCSV:  {csv_path}\nJSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
