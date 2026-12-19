#!/usr/bin/env python3
"""H5 catalyst drift event study (Track A #1).

Pre-registration frozen 2026-12-19 before Train
(h5-preregistration.md; amendments vs research program v5 S5:
FOMC excluded, entry [T+5m, T+10m], direction fixed by macro sign).

Locked definitions:
  Events: CPI MoM and NFP Change from the macro calendar parquet
    (default output/macro_catalysts_2021_2026.parquet).
    surprise = actual - forecast; filter |surprise| > 0 strictly.
    Direction = -sign(surprise): hawkish surprise -> short XAUUSD,
    dovish surprise -> long.
  Execution (event study): entry = close of first M1 bar starting
    in [T_release+5m, T_release+10m]; no such bar -> excluded and
    counted (entry_missing). Forward signed returns at +60/+120
    (primary)/+240 minutes from entry bar start:
    direction * (price_h/entry - 1) * 1e4, priced at the last M1
    close within [horizon-5min, horizon+5min], else missing.
    Gross and net of 15 (base) / 22.5 (stress) / 30 (stress x2) bps.
  Gates: Train n >= 60 reported; effect > 4.0 bps net15 MDE
    (week-block bootstrap clustered SE, MDE = 2.8 * SE); sign-flip
    null (10,000, seed 42) one-sided p for mean net15 > 0 at
    primary horizon; supports only if --alpha-adj supplied and
    p < alpha_adj; futility p > 0.10 kills.
  Independence vs raw V2 H1 sweep triggers WITHIN segment:
    Jaccard + containment of (London release date, direction) keys.
  Split: strict 60/40, boundary 2024-07-05T04:47:24Z, events
    assigned by release timestamp. Default segment Train; OOS
    requires explicit --segment oos and must not run until Train
    is reviewed (OOS opens once).

Calendar schema: flexible column mapping (case-insensitive) for
event type, release timestamp, actual, forecast; fails loud
listing actual columns if a required field cannot be mapped.
Naive release timestamps are assumed UTC (documented in output).

Memory: M1 streamed via PyArrow batches (stream_m1_parquet),
scalar per-event state, no .collect() on the large frame.
Calendar is small and read whole via PyArrow. Polars is not in
requirements.txt, so this script is PyArrow-only by design.
8GB RAM safe.

Usage (Train first; OOS locked until Train reviewed):
    python scripts/research/h5_catalyst_drift_event_study.py \
        --data XAUUSD_M1.parquet \
        --calendar output/macro_catalysts_2021_2026.parquet \
        --symbol XAUUSD --segment train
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
from h1_breakout_event_study import _H1Bucket, jaccard, sign_flip_p  # noqa: E402

_LONDON_TZ = ZoneInfo("Europe/London")
_UTC = datetime.timezone.utc

HORIZONS_MIN = (60, 120, 240)
PRIMARY_HORIZON_MIN = 120
FRICTIONS = (("gross", 0.0), ("net15", 15.0), ("net22_5", 22.5),
             ("net30", 30.0))
FRICTION_BASE_BPS = 15.0
DEFAULT_SEED = 42
DEFAULT_PERMUTATIONS = 10000
DEFAULT_BOOTSTRAP = 10000
MDE_GATE_BPS = 4.0
TRAIN_MIN_N = 60
BOUNDARY_TS = int(datetime.datetime(
    2024, 7, 5, 4, 47, 24, tzinfo=_UTC).timestamp())
DEFAULT_CALENDAR = "output/macro_catalysts_2021_2026.parquet"

_EVENT_COLS = ("event", "event_type", "type", "name", "indicator", "title")
_TS_COLS = ("timestamp_utc", "ts_utc", "release_ts", "release_time",
            "release_timestamp", "timestamp", "datetime",
            "release_date", "date", "time")
_ACTUAL_COLS = ("actual", "actual_value", "value")
_FORECAST_COLS = ("forecast", "forecast_value", "consensus",
                  "expected", "estimate")
# Optional validation columns: never used to set direction (freeze:
# direction = -sign(actual - forecast)); only cross-checked.
_GOLD_SIGN_COLS = ("gold_sign_expected", "gold_sign", "expected_sign")
_SURPRISE_COLS = ("surprise", "surprise_value")


# ---------------------------------------------------------------------------
# Calendar loading
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CatalystEvent:
    event_type: str               # "CPI" or "NFP"
    release_ts: int               # epoch seconds UTC
    actual: float
    forecast: float
    surprise: float
    direction: int                # -sign(surprise): +1 long, -1 short
    entry_price: Optional[float] = None
    entry_ts: Optional[int] = None
    _candidates: dict = field(default_factory=dict, repr=False)
    horizon_prices: dict = field(default_factory=dict)

    @property
    def release_date_london(self) -> datetime.date:
        return datetime.datetime.fromtimestamp(
            self.release_ts, tz=_LONDON_TZ).date()

    @property
    def segment(self) -> str:
        return "train" if self.release_ts < BOUNDARY_TS else "oos"

    def forward_gross_bps(self, horizon: int) -> Optional[float]:
        price = self.horizon_prices.get(horizon)
        if self.entry_price is None or price is None:
            return None
        return self.direction * (price / self.entry_price - 1.0) * 1e4


def normalize_event_type(raw: object) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if "CPI" in text or "CONSUMER PRICE" in text:
        return "CPI"
    if ("NFP" in text or "NONFARM" in text or "NON-FARM" in text
            or "PAYROLL" in text or "EMPLOYMENT SITUATION" in text):
        return "NFP"
    return None


def direction_of_surprise(surprise: float) -> int:
    """Hawkish surprise (positive) -> short (-1); dovish -> long (+1)."""
    if surprise > 0:
        return -1
    if surprise < 0:
        return 1
    return 0


def _parse_float(raw: object) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
        return value if math.isfinite(value) else None
    text = str(raw).strip().replace(",", "").rstrip("%").strip()
    if not text or text.lower() in ("nan", "none", "-", "--"):
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _parse_ts(raw: object) -> Optional[int]:
    """Epoch seconds UTC. Naive timestamps assumed UTC (documented)."""
    if raw is None:
        return None
    if isinstance(raw, datetime.datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=_UTC)
        return int(dt.timestamp())
    if isinstance(raw, datetime.date):
        return int(datetime.datetime.combine(
            raw, datetime.time(0, 0), tzinfo=_UTC).timestamp())
    if isinstance(raw, (int, float)):
        value = float(raw)
        if not math.isfinite(value):
            return None
        if abs(value) > 1e12:      # milliseconds
            value /= 1000.0
        return int(value)
    text = str(raw).strip()
    if not text:
        return None
    try:
        dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_UTC)
    return int(dt.timestamp())


def _parse_gold_sign(raw: object) -> Optional[int]:
    """Parse a provided expected gold direction: +1 long / -1 short.

    Accepts 1/-1 numerics and long/short-style strings. Returns None
    when unparseable. Validation only; never sets trade direction.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        value = float(raw)
        if not math.isfinite(value) or value == 0:
            return None
        return 1 if value > 0 else -1
    text = str(raw).strip().lower()
    if text in ("1", "+1", "long", "buy", "bullish", "up", "+"):
        return 1
    if text in ("-1", "short", "sell", "bearish", "down", "-"):
        return -1
    return None


def _map_columns(names: list[str]) -> dict[str, str]:
    lower = {name.lower(): name for name in names}
    mapping: dict[str, str] = {}
    for field_name, candidates in (
            ("event", _EVENT_COLS), ("release_ts", _TS_COLS),
            ("actual", _ACTUAL_COLS), ("forecast", _FORECAST_COLS),
            ("gold_sign_expected", _GOLD_SIGN_COLS),
            ("surprise_provided", _SURPRISE_COLS)):
        for cand in candidates:
            if cand in lower:
                mapping[field_name] = lower[cand]
                break
    missing = [f for f in ("event", "release_ts", "actual", "forecast")
               if f not in mapping]
    if missing:
        raise ValueError(
            f"calendar missing required field(s) {missing}; "
            f"actual columns: {names}. Expected one of event"
            f"{_EVENT_COLS}, release_ts{_TS_COLS}, actual{_ACTUAL_COLS}, "
            f"forecast{_FORECAST_COLS} (case-insensitive).")
    return mapping


def load_calendar(path: str) -> tuple[list[CatalystEvent], dict]:
    """Load + filter calendar. Returns (events, exclusion counts)."""
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    mapping = _map_columns(table.column_names)
    cols = {name: table.column(mapped).to_pylist()
            for name, mapped in mapping.items()}
    events: list[CatalystEvent] = []
    exclusions = {"wrong_event": 0, "missing_timestamp": 0,
                  "missing_actual": 0, "missing_forecast": 0,
                  "zero_surprise": 0}
    # Cross-checks against optional provided columns. Direction is
    # always -sign(actual - forecast) per freeze; a provided
    # gold_sign_expected is validated, never applied (no re-inversion).
    validation = {
        "gold_sign_expected_present": "gold_sign_expected" in mapping,
        "gold_sign_agree": 0, "gold_sign_mismatch": 0,
        "gold_sign_unparseable": 0,
        "surprise_column_present": "surprise_provided" in mapping,
        "surprise_sign_checked": 0, "surprise_sign_disagree": 0,
        "surprise_unparseable": 0,
    }
    for i in range(table.num_rows):
        event_type = normalize_event_type(cols["event"][i])
        if event_type is None:
            exclusions["wrong_event"] += 1
            continue
        release_ts = _parse_ts(cols["release_ts"][i])
        if release_ts is None:
            exclusions["missing_timestamp"] += 1
            continue
        actual = _parse_float(cols["actual"][i])
        if actual is None:
            exclusions["missing_actual"] += 1
            continue
        forecast = _parse_float(cols["forecast"][i])
        if forecast is None:
            exclusions["missing_forecast"] += 1
            continue
        surprise = actual - forecast
        if surprise == 0.0:
            exclusions["zero_surprise"] += 1
            continue
        direction = direction_of_surprise(surprise)
        if "gold_sign_expected" in cols:
            provided_sign = _parse_gold_sign(cols["gold_sign_expected"][i])
            if provided_sign is None:
                validation["gold_sign_unparseable"] += 1
            elif provided_sign == direction:
                validation["gold_sign_agree"] += 1
            else:
                validation["gold_sign_mismatch"] += 1
        if "surprise_provided" in cols:
            provided_surprise = _parse_float(cols["surprise_provided"][i])
            if provided_surprise is None:
                validation["surprise_unparseable"] += 1
            else:
                validation["surprise_sign_checked"] += 1
                if direction_of_surprise(provided_surprise) != direction:
                    validation["surprise_sign_disagree"] += 1
        events.append(CatalystEvent(
            event_type=event_type, release_ts=release_ts,
            actual=actual, forecast=forecast, surprise=surprise,
            direction=direction))
    events.sort(key=lambda e: e.release_ts)
    info = {
        "calendar_path": path,
        "calendar_rows": table.num_rows,
        "column_mapping": mapping,
        "calendar_columns": table.column_names,
        "naive_timestamps_assumed": "UTC",
        "exclusions": exclusions,
        "validation": validation,
        "n_events_kept": len(events),
    }
    return events, info


# ---------------------------------------------------------------------------
# Streaming collector
# ---------------------------------------------------------------------------

class H5Collector:
    """Single M1 pass: event entry/horizon pricing + V2 H1 triggers."""

    __slots__ = ("events", "_pending", "_active", "_h1_cur", "_h1_prev",
                 "v2_triggers")

    def __init__(self, events: list[CatalystEvent]) -> None:
        self.events = sorted(events, key=lambda e: e.release_ts)
        self._pending = list(self.events)
        self._active: list[CatalystEvent] = []
        self._h1_cur: Optional[_H1Bucket] = None
        self._h1_prev: Optional[_H1Bucket] = None
        self.v2_triggers: list[tuple[int, tuple[datetime.date, str]]] = []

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

    def feed(self, ts: int, o: float, h: float, l: float, c: float) -> None:
        # Activate events whose entry window has opened.
        while self._pending and self._pending[0].release_ts + 300 <= ts:
            self._active.append(self._pending.pop(0))
        if self._active:
            still_active = []
            close_time = ts + 60
            for ev in self._active:
                if ev.entry_price is None:
                    if ev.release_ts + 300 <= ts <= ev.release_ts + 600:
                        ev.entry_price = c
                        ev.entry_ts = ts
                    elif ts > ev.release_ts + 600:
                        continue  # entry missing; drop
                    else:
                        still_active.append(ev)
                        continue
                done = True
                for horizon in HORIZONS_MIN:
                    if horizon in ev.horizon_prices:
                        continue
                    target = (ev.entry_ts or ts) + horizon * 60
                    if target - 300 <= close_time <= target + 300:
                        ev._candidates[horizon] = (close_time, c)
                        done = False
                    elif close_time > target + 300:
                        cand = ev._candidates.pop(horizon, None)
                        ev.horizon_prices[horizon] = cand[1] if cand else None
                    else:
                        done = False
                if not done:
                    still_active.append(ev)
            self._active = still_active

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
        for ev in self.events:
            for horizon in HORIZONS_MIN:
                if horizon not in ev.horizon_prices:
                    cand = ev._candidates.pop(horizon, None)
                    ev.horizon_prices[horizon] = cand[1] if cand else None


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


def horizon_stats(events: list[CatalystEvent], horizon: int) -> dict:
    gross = [e.forward_gross_bps(horizon) for e in events]
    gross = [g for g in gross if g is not None]
    out: dict = {"n": len(gross), "n_missing": len(events) - len(gross)}
    for label, friction in FRICTIONS:
        vals = [g - friction for g in gross]
        out[label] = {
            "mean_bps": _round(_mean(vals)),
            "median_bps": _round(_median(vals)),
            "std_bps": _round(_std(vals)),
            "hit_rate": _round(sum(1 for v in vals if v > 0) / len(vals), 4)
            if vals else None,
        }
    return out


def week_block_bootstrap(events: list[CatalystEvent],
                         horizon: int = PRIMARY_HORIZON_MIN,
                         friction: float = FRICTION_BASE_BPS,
                         resamples: int = DEFAULT_BOOTSTRAP,
                         seed: int = DEFAULT_SEED) -> dict:
    weeks: dict[tuple[int, int], list[float]] = {}
    for e in events:
        gross = e.forward_gross_bps(horizon)
        if gross is None:
            continue
        iso = e.release_date_london.isocalendar()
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


def analyze(collector: H5Collector, calendar_info: dict,
            segment: str = "train", seed: int = DEFAULT_SEED,
            permutations: int = DEFAULT_PERMUTATIONS,
            bootstrap_resamples: int = DEFAULT_BOOTSTRAP,
            alpha_adj: Optional[float] = None) -> dict:
    def in_segment(name: str) -> bool:
        return segment == "all" or name == segment

    in_seg = [e for e in collector.events if in_segment(e.segment)]
    entry_missing = [e for e in in_seg if e.entry_price is None]
    events = [e for e in in_seg if e.entry_price is not None]

    v2_in_segment = [(ts, key) for ts, key in collector.v2_triggers
                     if in_segment(
                         "train" if ts < BOUNDARY_TS else "oos")]
    v2_keys = {key for _, key in v2_in_segment}
    h5_keys = {(e.release_date_london,
                "long" if e.direction > 0 else "short") for e in events}
    jac, inter, union = jaccard(h5_keys, v2_keys)
    containment = inter / len(h5_keys) if h5_keys else 0.0

    gross_primary = [e.forward_gross_bps(PRIMARY_HORIZON_MIN) for e in events]
    gross_primary = [g for g in gross_primary if g is not None]
    p_value = sign_flip_p(gross_primary, permutations=permutations, seed=seed)
    boot = week_block_bootstrap(events, resamples=bootstrap_resamples,
                                seed=seed)

    per_year = []
    for year in sorted({e.release_date_london.year for e in events}):
        rows = [e for e in events if e.release_date_london.year == year]
        per_year.append({
            "year": year, "n": len(rows),
            "horizons": {str(hz): horizon_stats(rows, hz)
                         for hz in HORIZONS_MIN},
        })
    per_type = {}
    for event_type in ("CPI", "NFP"):
        rows = [e for e in events if e.event_type == event_type]
        per_type[event_type] = {
            "n": len(rows),
            "n_long": sum(1 for e in rows if e.direction > 0),
            "n_short": sum(1 for e in rows if e.direction < 0),
            "horizons": {str(hz): horizon_stats(rows, hz)
                         for hz in HORIZONS_MIN},
        }

    train_n_gate = None
    if segment in ("train", "all"):
        n_train = sum(1 for e in collector.events
                      if e.segment == "train" and e.entry_price is not None)
        train_n_gate = {"n_train_events": n_train,
                        "min_n": TRAIN_MIN_N,
                        "passes": n_train >= TRAIN_MIN_N}

    if p_value is None:
        verdict = "no events with forward data; no verdict"
    elif alpha_adj is None:
        verdict = "p reported only; no supports claim (--alpha-adj not supplied)"
        if p_value > 0.10:
            verdict += "; futility bound p>0.10 met"
    elif p_value < alpha_adj:
        verdict = "supports H5 at alpha_adj (sign-flip p, primary horizon)"
    elif p_value > 0.10:
        verdict = "kill (futility): sign-flip p > 0.10"
    else:
        verdict = "inconclusive: alpha_adj <= p <= 0.10"

    return {
        "segment": segment,
        "boundary_utc": datetime.datetime.fromtimestamp(
            BOUNDARY_TS, tz=_UTC).isoformat(),
        "config": {
            "events": ["CPI", "NFP"],
            "predictor": "surprise = actual - forecast; direction = -sign(surprise)",
            "filter": "|surprise| > 0 strictly",
            "entry": "first M1 close, bar starting in [T+5m, T+10m]",
            "horizons_min": list(HORIZONS_MIN),
            "primary_horizon_min": PRIMARY_HORIZON_MIN,
            "frictions_bps": {label: f for label, f in FRICTIONS},
            "train_min_n": TRAIN_MIN_N,
            "mde_gate_bps": MDE_GATE_BPS,
            "seed": seed,
            "permutations": permutations,
            "bootstrap_resamples": bootstrap_resamples,
            "alpha_adj": alpha_adj,
        },
        "calendar": calendar_info,
        "n_events_in_segment": len(in_seg),
        "n_entry_missing": len(entry_missing),
        "n_events": len(events),
        "n_long": sum(1 for e in events if e.direction > 0),
        "n_short": sum(1 for e in events if e.direction < 0),
        "n_by_type": {t: per_type[t]["n"] for t in per_type},
        "train_n_gate": train_n_gate,
        "independence": {
            "scope": "within segment only",
            "v2_trigger_count": len(v2_in_segment),
            "v2_trigger_keys": len(v2_keys),
            "h5_keys": len(h5_keys),
            "intersection": inter,
            "union": union,
            "jaccard": round(jac, 4),
            "containment": round(containment, 4),
            "note": "reported; Jaccard > 0.50 would kill independence",
        },
        "horizons": {str(hz): horizon_stats(events, hz)
                     for hz in HORIZONS_MIN},
        "per_event_type": per_type,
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


def run_study(data: str, calendar: str = DEFAULT_CALENDAR,
              symbol: str = "XAUUSD", segment: str = "train",
              seed: int = DEFAULT_SEED,
              permutations: int = DEFAULT_PERMUTATIONS,
              bootstrap_resamples: int = DEFAULT_BOOTSTRAP,
              alpha_adj: Optional[float] = None,
              batch_size: int = 32768) -> tuple[dict, list[CatalystEvent]]:
    get_instrument_spec(symbol)
    events, calendar_info = load_calendar(calendar)
    collector = H5Collector(events)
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
    result = analyze(collector, calendar_info, segment=segment, seed=seed,
                     permutations=permutations,
                     bootstrap_resamples=bootstrap_resamples,
                     alpha_adj=alpha_adj)
    kept = result.pop("_events")
    result.update({
        "data": data,
        "symbol": symbol.upper(),
        "git_sha": _git_sha(),
        "data_fingerprint": _data_fingerprint(data),
        "calendar_fingerprint": _data_fingerprint(calendar),
        "bars_processed": bars,
        "invalid_bars_skipped": invalid,
        "duplicate_or_out_of_order_skipped": duplicate,
        "span_start_utc": datetime.datetime.fromtimestamp(
            first_ts, tz=_UTC).isoformat(),
        "span_end_utc": datetime.datetime.fromtimestamp(
            last_ts, tz=_UTC).isoformat(),
    })
    return result, kept


def main() -> int:
    parser = argparse.ArgumentParser(
        description="H5 catalyst drift event study "
                    "(pre-registered; Train first, OOS locked).")
    parser.add_argument("--data", required=True,
                        help="Path to M1 Parquet file")
    parser.add_argument("--calendar", default=DEFAULT_CALENDAR,
                        help="Macro catalyst calendar parquet")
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
        args.data, calendar=args.calendar, symbol=args.symbol,
        segment=args.segment, seed=args.seed,
        permutations=args.permutations,
        bootstrap_resamples=args.bootstrap_resamples,
        alpha_adj=args.alpha_adj)

    os.makedirs(args.output_dir, exist_ok=True)
    run_id = datetime.datetime.now(_UTC).strftime("%Y%m%dT%H%M%SZ")
    csv_path = _resolve_output_path(
        os.path.join(args.output_dir,
                     f"h5_catalyst_events_{args.segment}.csv"), run_id)
    json_path = _resolve_output_path(
        os.path.join(args.output_dir,
                     f"h5_catalyst_summary_{args.segment}.json"), run_id)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "event_type", "release_utc", "actual", "forecast", "surprise",
            "direction", "entry_utc", "entry_price",
            "fwd60_gross_bps", "fwd120_gross_bps", "fwd240_gross_bps",
            "fwd120_net15_bps", "fwd120_net22_5_bps", "fwd120_net30_bps",
        ])
        for e in events:
            def fmt(hz: int, friction: float = 0.0) -> str:
                val = e.forward_gross_bps(hz)
                return "" if val is None else str(round(val - friction, 3))
            writer.writerow([
                e.event_type,
                datetime.datetime.fromtimestamp(e.release_ts, tz=_UTC).isoformat(),
                e.actual, e.forecast, round(e.surprise, 6),
                "long" if e.direction > 0 else "short",
                datetime.datetime.fromtimestamp(e.entry_ts, tz=_UTC).isoformat()
                if e.entry_ts else "",
                e.entry_price,
                fmt(60), fmt(120), fmt(240),
                fmt(120, 15.0), fmt(120, 22.5), fmt(120, 30.0),
            ])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    gate = result["independence"]
    boot = result["week_block_bootstrap_primary_net15"]
    excl = result["calendar"]["exclusions"]
    print(f"H5 catalyst drift event study - {result['symbol']} "
          f"segment={args.segment}  span {result['span_start_utc']} .. "
          f"{result['span_end_utc']} ({result['bars_processed']:,} bars, "
          f"{result['invalid_bars_skipped']} invalid + "
          f"{result['duplicate_or_out_of_order_skipped']} duplicate skipped)")
    print(f"boundary (60/40): {result['boundary_utc']}")
    print(f"calendar rows {result['calendar']['calendar_rows']}, kept "
          f"{result['calendar']['n_events_kept']}, exclusions {excl}")
    val = result["calendar"].get("validation") or {}
    if val.get("gold_sign_expected_present"):
        print(f"gold_sign_expected validation: agree "
              f"{val['gold_sign_agree']}, mismatch "
              f"{val['gold_sign_mismatch']}, unparseable "
              f"{val['gold_sign_unparseable']} (direction remains "
              f"-sign(surprise); provided sign not applied)")
        if val["gold_sign_mismatch"] > 0:
            print("WARNING: gold_sign_expected disagrees with "
                  "-sign(actual-forecast) on "
                  f"{val['gold_sign_mismatch']} kept event(s); "
                  "direction was NOT changed. Check calendar "
                  "construction before trusting results.")
    if val.get("surprise_column_present"):
        print(f"provided surprise column check: sign checked "
              f"{val['surprise_sign_checked']}, sign disagreements "
              f"{val['surprise_sign_disagree']}, unparseable "
              f"{val['surprise_unparseable']}")
        if val["surprise_sign_disagree"] > 0:
            print("WARNING: provided surprise sign disagrees with "
                  "actual-forecast sign on "
                  f"{val['surprise_sign_disagree']} kept event(s).")
    print(f"events in segment {result['n_events_in_segment']}, "
          f"entry-missing {result['n_entry_missing']}, events "
          f"{result['n_events']} (long {result['n_long']} / short "
          f"{result['n_short']}; CPI {result['n_by_type']['CPI']} / "
          f"NFP {result['n_by_type']['NFP']})")
    if result["train_n_gate"]:
        g = result["train_n_gate"]
        print(f"train n gate: {g['n_train_events']} >= {g['min_n']} "
              f"-> {'pass' if g['passes'] else 'FAIL'}")
    print(f"independence (within segment): V2 triggers "
          f"{gate['v2_trigger_count']} ({gate['v2_trigger_keys']} keys), "
          f"H5 keys {gate['h5_keys']}, intersection {gate['intersection']}, "
          f"Jaccard {gate['jaccard']}, containment {gate['containment']}")
    for hz in HORIZONS_MIN:
        s = result["horizons"][str(hz)]
        print(f"+{hz}min drift: n={s['n']} gross mean "
              f"{s['gross']['mean_bps']} median {s['gross']['median_bps']} "
              f"std {s['gross']['std_bps']} | net15 mean "
              f"{s['net15']['mean_bps']} hit {s['net15']['hit_rate']} | "
              f"net22.5 mean {s['net22_5']['mean_bps']} | net30 mean "
              f"{s['net30']['mean_bps']}")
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
