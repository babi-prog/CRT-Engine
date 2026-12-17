"""Streaming multi-timeframe state for CRT V3.0 (Batch E).

Aggregates the M1 stream into M15 / H1 / H4 / Daily(NY 17:00 anchor)
scalar accumulators and, on each bucket close, updates Wilder ATR(14),
EMA(20/50), 3-bar fractal swings and the FVG registry. Closed bars only:
nothing here ever looks at a forming bucket's extremes for swing/FVG/BOS
purposes, so there is no lookahead. All state is bounded (8-bar ring,
16 FVGs per TF) and slot-based; no DataFrames in the hot path.

Bucket rules
------------
- M15 / H1: UTC floor (``ts // 900 * 900`` / ``ts // 3600 * 3600``).
- H4: NY-anchored 0/4/8/12/16/20 America/New_York boundaries, reusing
  ``StreamingBarAggregator._calc_4h_bounds`` (Batch B/C semantics) via an
  internal helper instance used *solely* for bounds calculation. Bounds
  are cached, so the helper runs at most once per H4 bucket.
- Daily: bucket start is the most recent 17:00 America/New_York (FX day).

Completeness (fractal mid bar)
------------------------------
A closed bar is "complete" when ``m1_count >= 0.8 * expected_m1_count``.
Exception: the H4 bucket spanning the daily 17:00-18:00 NY maintenance
break legitimately holds only 180 M1 bars (0.75 * 240); an H4 bar with
``m1_count >= 180`` therefore also counts as complete, otherwise every
day's break-spanning bucket could never confirm a swing. FVG detection
requires consecutive buckets but not completeness (spec 4.3); ATR/EMA
update on every closed bar regardless of completeness.

Gap rule (spec 3.1, Batch C semantics): a gap > 4h between consecutive
M1 bars finalizes any pre-gap buckets first (the closed bars are still
reported in the step result, flagged by ``large_gap``), then resets the
M15/H1 rings, FVGs and swings. ATR/EMA and all H4/Daily state persist:
the HTF dealing range is the context price returns to.

FVG class location: ``FVG`` is defined here (the timeframe aggregator is
its producer) and re-exported from ``core.liquidity``, so this module is
independently importable/testable without liquidity/bias and both import
paths yield the identical class.
"""
from __future__ import annotations

import datetime
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
from zoneinfo import ZoneInfo

from core.aggregator import LARGE_GAP_SECONDS, Bar, StreamingBarAggregator

__all__ = [
    "FVG",
    "TFState",
    "TFStepResult",
    "MultiTimeframeAggregator",
    "expected_m1_count",
]

_NY_TZ = ZoneInfo("America/New_York")

# Nominal M1 bars in a full bucket. Daily is 1380, not 1440: the FX day
# loses the 17:00-18:00 NY maintenance hour (23 trading hours).
_EXPECTED_M1_COUNT = {15: 15, 60: 60, 240: 240, 1440: 1380}

# H4 bucket spanning the daily break: 3 trading hours = 180 M1 bars.
_H4_BREAK_BUCKET_M1 = 180


def expected_m1_count(tf_minutes: int) -> int:
    """Nominal M1 bars in a full bucket of ``tf_minutes``.

    M15=15, H1=60, H4=240, Daily=1380 (23h FX day). Unknown timeframes
    fall back to ``tf_minutes`` itself.
    """
    return _EXPECTED_M1_COUNT.get(tf_minutes, tf_minutes)


def _is_complete(tf_minutes: int, m1_count: int) -> bool:
    """True when a closed bar holds >= 80% of its expected M1 bars.

    H4 exception: >= 180 bars (daily-break bucket) is complete; see the
    module docstring.
    """
    if m1_count >= 0.8 * expected_m1_count(tf_minutes):
        return True
    return tf_minutes == 240 and m1_count >= _H4_BREAK_BUCKET_M1


@dataclass(slots=True)
class FVG:
    """Fair Value Gap from three closed consecutive TF bars (spec 4.3).

    ``direction`` +1 bullish (gap [high[i-2], low[i]]), -1 bearish
    (gap [high[i], low[i-2]]). ``ts_formed`` is the epoch second the gap
    became known: the first M1 bar after bar i closed (== bar i's bucket
    end in continuous data). ``mitigated`` = an M1 close traded through
    the 50% consequent encroachment (CE); ``invalidated`` = an M1 close
    through the far edge (implies mitigated). Both flags latch.
    """

    tf: int  # minutes: 15, 60, 240
    direction: int  # +1 bullish, -1 bearish
    top: float
    bottom: float
    ts_formed: int
    mitigated: bool = False
    invalidated: bool = False

    @property
    def ce(self) -> float:
        """Consequent encroachment: the gap midpoint."""
        return (self.top + self.bottom) / 2.0


@dataclass(slots=True)
class TFState:
    """Scalar accumulator + closed-bar state for one timeframe.

    ``bucket_ts``/``o``/``h``/``l``/``c``/``volume``/``m1_count`` describe
    the *forming* bucket (``m1_count == 0`` means none started yet).
    ``ring`` holds the last 8 closed bars, oldest first. ``swing_high`` /
    ``swing_low`` are the last confirmed 3-bar fractal extremes (0.0 =
    none confirmed); their ``*_ts`` are the mid bar's ``ts_open``.
    ``last_close`` is the last closed bar's close (0.0 before any close).
    """

    tf_minutes: int
    bucket_ts: int = 0
    o: float = 0.0
    h: float = 0.0
    l: float = 0.0
    c: float = 0.0
    volume: float = 0.0
    m1_count: int = 0
    ring: deque = field(default_factory=lambda: deque(maxlen=8))
    atr: float = 0.0
    atr_count: int = 0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    swing_high: float = 0.0
    swing_high_ts: int = 0
    swing_low: float = 0.0
    swing_low_ts: int = 0
    fvgs: deque = field(default_factory=lambda: deque(maxlen=16))
    last_close: float = 0.0
    bars_closed: int = 0

    def reset_ring(self) -> None:
        """Clear ring, FVGs and confirmed swings (weekend-gap reset).

        ATR/EMA, ``last_close``, ``bars_closed`` and the forming bucket
        accumulator are kept: volatility/trend context survives the gap,
        price-structure context does not.
        """
        self.ring.clear()
        self.fvgs.clear()
        self.swing_high = 0.0
        self.swing_high_ts = 0
        self.swing_low = 0.0
        self.swing_low_ts = 0


@dataclass(slots=True)
class TFStepResult:
    """Bars closed by one M1 step (``None`` = that TF did not close).

    ``gap_seconds`` is missing seconds beyond the expected next minute
    (``ts - last_ts - 60`` when positive, else 0); ``large_gap`` is
    ``gap_seconds > 4h`` (weekend-scale). On a large gap the M15/H1
    closed bars reported here are the pre-gap buckets being finalized;
    their rings have already been reset, so consumers should treat them
    as stale context, not fresh triggers.
    """

    closed_m15: Optional[Bar] = None
    closed_h1: Optional[Bar] = None
    closed_h4: Optional[Bar] = None
    closed_daily: Optional[Bar] = None
    large_gap: bool = False
    gap_seconds: int = 0


def _consecutive(tf_minutes: int, left_ts: int, mid_ts: int, right_ts: int) -> bool:
    """True when three buckets are consecutive for fractal/FVG purposes.

    M15/H1 (UTC-floored): spacing must equal the TF duration exactly.
    H4/Daily (NY-anchored): DST makes bucket spacing duration +/- 1h, so
    any positive spacing up to duration + 3600 counts; a missing bucket
    (spacing >= ~2x duration, or a weekend for Daily) does not.
    """
    duration = tf_minutes * 60
    spacing_a = mid_ts - left_ts
    spacing_b = right_ts - mid_ts
    if tf_minutes >= 240:
        return 0 < spacing_a <= duration + 3600 and 0 < spacing_b <= duration + 3600
    return spacing_a == duration and spacing_b == duration


class MultiTimeframeAggregator:
    """Streaming M1 -> M15/H1/H4/Daily aggregator with HTF state.

    ``prev_day_high/low`` update on every daily close (the just-closed
    FX day = PDH/PDL for the new day). ``prev_week_high/low`` update when
    a daily close falls in a new ISO week: the accumulated H/L of the
    prior week becomes PWH/PWL. The week key uses the ISO week of the
    daily bucket's *end* date in NY time (bucket Sun 17:00 -> Mon 17:00
    is Monday's session), so Mon-Fri sessions group into one week; using
    the bucket-start date would split Monday into the prior ISO week.
    All four scalars are 0.0 until first populated.

    Duplicate/out-of-order bars (``ts <= last_ts``) return an empty
    result with no state mutation; full bar validation is the caller's
    job (the engine aggregator already filters, Batch C).
    """

    __slots__ = (
        "m15",
        "h1",
        "h4",
        "daily",
        "prev_day_high",
        "prev_day_low",
        "prev_week_high",
        "prev_week_low",
        "_bounds",
        "_last_ts",
        "_h4_next_ts",
        "_daily_next_ts",
        "_week_key",
        "_week_high",
        "_week_low",
    )

    def __init__(self, ny_anchor_hour_offset: int = 0) -> None:
        # Optional offset mirrors StreamingBarAggregator's H4 anchor
        # shift; default 0 matches the engine default.
        self.m15 = TFState(tf_minutes=15)
        self.h1 = TFState(tf_minutes=60)
        self.h4 = TFState(tf_minutes=240)
        self.daily = TFState(tf_minutes=1440)
        self.prev_day_high: float = 0.0
        self.prev_day_low: float = 0.0
        self.prev_week_high: float = 0.0
        self.prev_week_low: float = 0.0
        self._bounds = StreamingBarAggregator(
            ny_anchor_hour_offset=ny_anchor_hour_offset
        )
        self._last_ts: int = 0
        self._h4_next_ts: int = 0
        self._daily_next_ts: int = 0
        self._week_key: int = 0  # iso_year * 100 + iso_week, 0 = none
        self._week_high: float = 0.0
        self._week_low: float = 0.0

    # -- bucket resolution -------------------------------------------------

    def _h4_bucket(self, ts: int) -> int:
        if self._h4_next_ts == 0 or ts >= self._h4_next_ts or ts < self.h4.bucket_ts:
            start, nxt = self._bounds._calc_4h_bounds(ts)
            self._h4_next_ts = nxt
            return start
        return self.h4.bucket_ts

    def _daily_bucket(self, ts: int) -> int:
        if (
            self._daily_next_ts == 0
            or ts >= self._daily_next_ts
            or ts < self.daily.bucket_ts
        ):
            dt = datetime.datetime.fromtimestamp(ts, tz=_NY_TZ)
            anchor = dt.date()
            if dt.hour < 17:
                anchor -= datetime.timedelta(days=1)
            start_dt = datetime.datetime(
                anchor.year, anchor.month, anchor.day, 17, 0, 0, tzinfo=_NY_TZ
            )
            next_date = anchor + datetime.timedelta(days=1)
            next_dt = datetime.datetime(
                next_date.year, next_date.month, next_date.day, 17, 0, 0,
                tzinfo=_NY_TZ,
            )
            self._daily_next_ts = int(next_dt.timestamp())
            return int(start_dt.timestamp())
        return self.daily.bucket_ts

    # -- per-TF accumulation / close ---------------------------------------

    def _start_bucket(self, state: TFState, bucket_ts: int, bar: Bar) -> None:
        state.bucket_ts = bucket_ts
        state.o = bar.open
        state.h = bar.high
        state.l = bar.low
        state.c = bar.close
        state.volume = bar.volume
        state.m1_count = 1

    def _step_tf(self, state: TFState, bar: Bar, bucket_ts: int) -> Optional[Bar]:
        """Feed one M1 bar into one TF; return the closed bar on rollover."""
        if state.m1_count == 0:
            self._start_bucket(state, bucket_ts, bar)
            return None
        if bucket_ts == state.bucket_ts:
            if bar.high > state.h:
                state.h = bar.high
            if bar.low < state.l:
                state.l = bar.low
            state.c = bar.close
            state.volume += bar.volume
            state.m1_count += 1
            return None
        closed = Bar(
            ts_open=state.bucket_ts,
            open=state.o,
            high=state.h,
            low=state.l,
            close=state.c,
            volume=state.volume,
            m1_count=state.m1_count,
        )
        self._on_close(state, closed, bar.ts_open)
        self._start_bucket(state, bucket_ts, bar)
        return closed

    def _on_close(self, state: TFState, closed: Bar, known_ts: int) -> None:
        """Update ATR/EMA/swings/FVGs from a just-closed bar.

        ATR is Wilder(14): running mean of true range for the first 14
        closes (seed), then ``atr = (13*atr + tr) / 14``. EMAs are
        seeded at the first close, then standard k = 2/(n+1) smoothing.
        ATR/EMA update before swing/FVG checks, so FVG thresholds use
        ATR including the just-closed bar (all inputs are closed bars;
        no lookahead either way).
        """
        if state.bars_closed > 0:
            prev_close = state.last_close
            tr = max(
                closed.high - closed.low,
                abs(closed.high - prev_close),
                abs(closed.low - prev_close),
            )
        else:
            tr = closed.high - closed.low
        state.atr_count += 1
        if state.atr_count <= 14:
            state.atr += (tr - state.atr) / state.atr_count
        else:
            state.atr = (state.atr * 13.0 + tr) / 14.0

        if state.bars_closed == 0:
            state.ema_fast = closed.close
            state.ema_slow = closed.close
        else:
            state.ema_fast += (2.0 / 21.0) * (closed.close - state.ema_fast)
            state.ema_slow += (2.0 / 51.0) * (closed.close - state.ema_slow)

        state.last_close = closed.close
        state.bars_closed += 1
        state.ring.append(closed)

        if len(state.ring) < 3:
            return
        left = state.ring[-3]
        mid = state.ring[-2]
        right = state.ring[-1]
        if not _consecutive(
            state.tf_minutes, left.ts_open, mid.ts_open, right.ts_open
        ):
            return

        # Fractal swing: mid extreme strictly beyond both neighbours,
        # mid bar complete. Confirmed only now that right has closed.
        if _is_complete(state.tf_minutes, mid.m1_count):
            if mid.high > left.high and mid.high > right.high:
                state.swing_high = mid.high
                state.swing_high_ts = mid.ts_open
            if mid.low < left.low and mid.low < right.low:
                state.swing_low = mid.low
                state.swing_low_ts = mid.ts_open

        # FVG (spec 4.3), M15/H1/H4 only. Size >= max(3 bps of price,
        # 0.15*ATR); displacement (mid) body >= 0.5*ATR. atr == 0 (no
        # closes yet is impossible here, but a flat feed can pin it):
        # bps floor only, displacement check skipped.
        if state.tf_minutes > 240:
            return
        direction = 0
        top = 0.0
        bottom = 0.0
        if right.low > left.high:
            direction = 1
            bottom = left.high
            top = right.low
        elif right.high < left.low:
            direction = -1
            bottom = right.high
            top = left.low
        if direction == 0:
            return
        size = top - bottom
        min_size = 0.0003 * right.close
        if state.atr > 0.0:
            min_size = max(min_size, 0.15 * state.atr)
            if abs(mid.close - mid.open) < 0.5 * state.atr:
                return
        if size < min_size:
            return
        state.fvgs.append(
            FVG(
                tf=state.tf_minutes,
                direction=direction,
                top=top,
                bottom=bottom,
                ts_formed=known_ts,
            )
        )

    # -- FVG mitigation ------------------------------------------------------

    def _update_fvg_mitigation(self, close: float) -> None:
        """Latch mitigated/invalidated on every TF's FVGs from an M1 close.

        Runs after bucket closes are processed, so an FVG formed by this
        very step is already evaluated against this M1 close (the first
        minute after its formation bar closed; legitimate post-formation
        price action, not lookahead).
        """
        for state in (self.m15, self.h1, self.h4):
            for fvg in state.fvgs:
                if fvg.invalidated:
                    continue
                if fvg.direction > 0:
                    if close < fvg.bottom:
                        fvg.mitigated = True
                        fvg.invalidated = True
                    elif close <= (fvg.top + fvg.bottom) * 0.5:
                        fvg.mitigated = True
                else:
                    if close > fvg.top:
                        fvg.mitigated = True
                        fvg.invalidated = True
                    elif close >= (fvg.top + fvg.bottom) * 0.5:
                        fvg.mitigated = True

    # -- daily / weekly scalars ----------------------------------------------

    def _on_daily_close(self, closed: Bar) -> None:
        self.prev_day_high = closed.high
        self.prev_day_low = closed.low
        # ISO week of the bucket-end NY date (see class docstring).
        # +86400 lands on the end date even across DST (bucket is 23-25h,
        # end is 17:00 local; +/-1h stays on the same local date).
        end_date = datetime.datetime.fromtimestamp(
            closed.ts_open + 86400, tz=_NY_TZ
        ).date()
        iso = end_date.isocalendar()
        week_key = iso[0] * 100 + iso[1]
        if self._week_key == 0:
            self._week_key = week_key
            self._week_high = closed.high
            self._week_low = closed.low
        elif week_key != self._week_key:
            self.prev_week_high = self._week_high
            self.prev_week_low = self._week_low
            self._week_key = week_key
            self._week_high = closed.high
            self._week_low = closed.low
        else:
            if closed.high > self._week_high:
                self._week_high = closed.high
            if closed.low < self._week_low:
                self._week_low = closed.low

    # -- main entry ------------------------------------------------------------

    def step(self, bar: Bar) -> TFStepResult:
        """Feed one M1 bar; return any TF bars it closed."""
        ts = bar.ts_open
        if self._last_ts != 0 and ts <= self._last_ts:
            return TFStepResult()
        gap_seconds = 0
        if self._last_ts != 0 and ts - self._last_ts - 60 > 0:
            gap_seconds = ts - self._last_ts - 60
        self._last_ts = ts
        large_gap = gap_seconds > LARGE_GAP_SECONDS

        closed_m15 = self._step_tf(self.m15, bar, (ts // 900) * 900)
        closed_h1 = self._step_tf(self.h1, bar, (ts // 3600) * 3600)
        closed_h4 = self._step_tf(self.h4, bar, self._h4_bucket(ts))
        closed_daily = self._step_tf(self.daily, bar, self._daily_bucket(ts))
        if closed_daily is not None:
            self._on_daily_close(closed_daily)

        self._update_fvg_mitigation(bar.close)

        if large_gap:
            self.m15.reset_ring()
            self.h1.reset_ring()

        return TFStepResult(
            closed_m15=closed_m15,
            closed_h1=closed_h1,
            closed_h4=closed_h4,
            closed_daily=closed_daily,
            large_gap=large_gap,
            gap_seconds=gap_seconds,
        )
