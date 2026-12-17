from __future__ import annotations
from collections import deque
import datetime
from dataclasses import dataclass, field
import math
from typing import Optional
from zoneinfo import ZoneInfo

# A gap longer than this between consecutive accepted M1 bars is treated as
# a weekend-scale break: higher-timeframe state must not bridge it. The
# daily 1h maintenance break (gap_seconds == 3600) stays well below it.
LARGE_GAP_SECONDS = 4 * 3600


@dataclass(slots=True)
class Bar:
    ts_open: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    # Number of M1 bars aggregated into this bar. 0 means "unknown"
    # (directly constructed bars in tests/callers); aggregators always
    # stamp the real count on closed 5m/4h bars.
    m1_count: int = 0


@dataclass(slots=True)
class HTFLevels:
    p4h_high: float
    p4h_low: float
    p4h_eq: float
    p4h_open_ts: int


@dataclass(slots=True)
class AggregatorStepResult:
    closed_5m: Optional[Bar] = None
    closed_4h: Optional[Bar] = None
    new_5m_opened: bool = False
    new_4h_opened: bool = False
    htf_levels: Optional[HTFLevels] = None
    # True when the fed bar was rejected (invalid, duplicate, or
    # out-of-order) and no aggregator state was mutated. Engines must
    # ignore such bars entirely.
    bar_skipped: bool = False
    # Missing seconds beyond the expected next minute:
    # ts - last_accepted_ts - 60 when positive, else 0 (first bar,
    # consecutive bars, and skipped bars all report 0).
    gap_seconds: int = 0
    # gap_seconds exceeded LARGE_GAP_SECONDS (weekend-scale break).
    large_gap: bool = False


def validate_m1_bar(
    ts: int,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float,
) -> bool:
    """Return True when an M1 bar is structurally valid market data.

    Requires a minute-aligned timestamp, finite OHLCV, strictly positive
    prices, high/low bracketing open/close, and non-negative volume
    (zero volume is legitimate for illiquid minutes).
    """
    if ts % 60 != 0:
        return False
    if not (
        math.isfinite(open_)
        and math.isfinite(high)
        and math.isfinite(low)
        and math.isfinite(close)
        and math.isfinite(volume)
    ):
        return False
    if open_ <= 0.0 or high <= 0.0 or low <= 0.0 or close <= 0.0:
        return False
    if volume < 0.0:
        return False
    if high < open_ or high < close:
        return False
    if low > open_ or low > close:
        return False
    return True


def _floor_m5_bucket(ts_sec: int) -> int:
    """Floor an epoch-second timestamp to its 5-minute bucket boundary."""
    return (ts_sec // 300) * 300


def _is_m5_last_minute(ts_sec: int) -> bool:
    """Return True when an epoch-second M1 bar is the closing minute (:04, :09, ..., :59) of a 5m bucket."""
    return (ts_sec // 60) % 5 == 4


@dataclass(slots=True)
class SyntheticM5Bar:
    """Zero-dict-overhead synthetic 5-minute OHLCV bar built from streaming M1 bars."""

    bucket_ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    m1_count: int = 1


@dataclass(slots=True)
class M5Aggregator:
    """
    On-the-fly streaming M1 -> M5 aggregator with a fixed 10-bar ring buffer
    and zero-lookahead 3-bar M5 fractal swing detection.
    """

    buffer: deque[SyntheticM5Bar] = field(default_factory=lambda: deque(maxlen=10))
    _active: Optional[SyntheticM5Bar] = None
    last_fractal_high: Optional[float] = None
    last_fractal_low: Optional[float] = None
    last_fractal_high_ts: Optional[int] = None
    last_fractal_low_ts: Optional[int] = None
    _last_ts: Optional[int] = None
    invalid_bars_skipped: int = 0
    duplicate_or_out_of_order_skipped: int = 0

    def reset(self) -> None:
        """Clear aggregation/fractal state (e.g. across a weekend gap).

        The duplicate guard (_last_ts) and skip counters are cumulative
        stream integrity records and intentionally survive a reset.
        """
        self.buffer.clear()
        self._active = None
        self.last_fractal_high = None
        self.last_fractal_low = None
        self.last_fractal_high_ts = None
        self.last_fractal_low_ts = None

    def clear_fractals(self) -> None:
        """Reset tracked fractal levels when a new 4H C2 sweep initiates WAITING_LTF_MSS."""
        self.last_fractal_high = None
        self.last_fractal_low = None
        self.last_fractal_high_ts = None
        self.last_fractal_low_ts = None

    def update(
        self,
        ts: int,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        bucket_ts: Optional[int] = None,
        is_bucket_last_minute: Optional[bool] = None,
    ) -> tuple[SyntheticM5Bar, ...]:
        """
        Feed one streaming M1 bar.
        Returns the SyntheticM5Bars closed by this bar, chronological:
          - Immediately upon closing the 5th minute of the bucket (minute % 5 == 4), OR
          - Upon bucket rollover if a data gap skipped minute % 5 == 4.
        Both can happen on one bar (gap rollover into a bucket whose first
        fed bar is its last minute); both closed bars are returned, never
        overwritten. Invalid, duplicate, and out-of-order bars are skipped
        with no state mutation and counted. Updates confirmed 3-bar M5
        fractals strictly upon M5 close (zero lookahead).
        """
        if not validate_m1_bar(ts, open_, high, low, close, volume):
            self.invalid_bars_skipped += 1
            return ()
        if self._last_ts is not None and ts <= self._last_ts:
            self.duplicate_or_out_of_order_skipped += 1
            return ()
        self._last_ts = ts

        resolved_bucket = _floor_m5_bucket(ts) if bucket_ts is None else bucket_ts
        resolved_last = (
            _is_m5_last_minute(ts) if is_bucket_last_minute is None else is_bucket_last_minute
        )
        closed: list[SyntheticM5Bar] = []

        # Case A: Timestamp rolled into a new 5-minute bucket while a prior bar was still open (gap handling)
        if self._active is not None and resolved_bucket != self._active.bucket_ts:
            closed.append(self._finalize_active())

        # Open or update the current bucket in-place (zero allocation while accumulating)
        if self._active is None:
            self._active = SyntheticM5Bar(
                bucket_ts=resolved_bucket,
                open=open_,
                high=high,
                low=low,
                close=close,
                volume=volume,
                m1_count=1,
            )
        else:
            if high > self._active.high:
                self._active.high = high
            if low < self._active.low:
                self._active.low = low
            self._active.close = close
            self._active.volume += volume
            self._active.m1_count += 1

        # Case B: Exact 5-minute boundary close (e.g., :04, :09, :14, ..., :59)
        if resolved_last:
            closed.append(self._finalize_active())

        return tuple(closed)

    def _finalize_active(self) -> SyntheticM5Bar:
        bar = self._active
        assert bar is not None
        self._active = None
        self.buffer.append(bar)
        self._update_3bar_fractals()
        return bar

    def _update_3bar_fractals(self) -> None:
        """
        Confirm 3-bar M5 fractal using strictly completed bars:
          left = buffer[-3], mid = buffer[-2], right = buffer[-1].
        Mid bar is confirmed ONLY once right bar closes (zero lookahead).
        """
        if len(self.buffer) < 3:
            return
        left = self.buffer[-3]
        mid = self.buffer[-2]
        right = self.buffer[-1]

        # A fractal is only meaningful on three consecutive buckets with a
        # complete mid bar: a missing bucket or a partial mid (gap-truncated
        # extremes) must not confirm a swing.
        if mid.bucket_ts - left.bucket_ts != 300 or right.bucket_ts - mid.bucket_ts != 300:
            return
        if mid.m1_count != 5:
            return

        if mid.high > left.high and mid.high > right.high:
            self.last_fractal_high = mid.high
            self.last_fractal_high_ts = mid.bucket_ts

        if mid.low < left.low and mid.low < right.low:
            self.last_fractal_low = mid.low
            self.last_fractal_low_ts = mid.bucket_ts


class StreamingBarAggregator:
    def __init__(self, ny_anchor_hour_offset: int = 0) -> None:
        self.ny_anchor_hour_offset: int = ny_anchor_hour_offset
        self._tz = ZoneInfo("America/New_York")

        self._curr_5m_open_ts: Optional[int] = None
        self._c5_open: float = 0.0
        self._c5_high: float = 0.0
        self._c5_low: float = 0.0
        self._c5_close: float = 0.0
        self._c5_volume: float = 0.0
        self._c5_count: int = 0

        self._curr_4h_start_utc: Optional[int] = None
        self._next_4h_start_utc: Optional[int] = None
        self._c4_open: float = 0.0
        self._c4_high: float = 0.0
        self._c4_low: float = 0.0
        self._c4_close: float = 0.0
        self._c4_volume: float = 0.0
        self._c4_count: int = 0

        self.htf_levels: Optional[HTFLevels] = None

        self._last_ts: Optional[int] = None
        self.invalid_bars_skipped: int = 0
        self.duplicate_or_out_of_order_skipped: int = 0

    def _calc_4h_bounds(self, ts_sec: int) -> tuple[int, int]:
        dt = datetime.datetime.fromtimestamp(ts_sec, tz=self._tz)
        shift = self.ny_anchor_hour_offset % 24
        hours = sorted({(h + shift) % 24 for h in (0, 4, 8, 12, 16, 20)})
        candidates: list[int] = []
        for day_off in (-1, 0, 1):
            d = dt.date() + datetime.timedelta(days=day_off)
            for h in hours:
                for fold in (0, 1):
                    try:
                        cand = datetime.datetime(
                            d.year, d.month, d.day, h, 0, 0, fold=fold, tzinfo=self._tz
                        )
                        c_ts = int(cand.timestamp())
                        if c_ts not in candidates:
                            candidates.append(c_ts)
                    except Exception:
                        pass
        candidates.sort()
        curr_ts = None
        nxt_ts = None
        for i, c in enumerate(candidates):
            if c <= ts_sec:
                curr_ts = c
                if i + 1 < len(candidates):
                    nxt_ts = candidates[i + 1]
        if nxt_ts is None or nxt_ts <= ts_sec:
            d2 = dt.date() + datetime.timedelta(days=2)
            for h in hours:
                for fold in (0, 1):
                    try:
                        cand = datetime.datetime(
                            d2.year, d2.month, d2.day, h, 0, 0, fold=fold, tzinfo=self._tz
                        )
                        c_ts = int(cand.timestamp())
                        if c_ts > ts_sec:
                            if nxt_ts is None or c_ts < nxt_ts:
                                nxt_ts = c_ts
                    except Exception:
                        pass
        return curr_ts, nxt_ts

    def step(
        self,
        ts_sec: int | Bar,
        open: float = 0.0,
        high: float = 0.0,
        low: float = 0.0,
        close: float = 0.0,
        volume: float = 0.0,
    ) -> AggregatorStepResult:
        if isinstance(ts_sec, Bar):
            bar = ts_sec
            ts_sec = bar.ts_open
            o, h, l, c, v = bar.open, bar.high, bar.low, bar.close, bar.volume
        else:
            o, h, l, c, v = open, high, low, close, volume

        # Integrity gate: invalid, duplicate, and out-of-order bars are
        # skipped with no state mutation and counted, so corrupt ticks can
        # never poison a higher-timeframe bucket.
        if not validate_m1_bar(ts_sec, o, h, l, c, v):
            self.invalid_bars_skipped += 1
            return AggregatorStepResult(bar_skipped=True, htf_levels=self.htf_levels)
        if self._last_ts is not None and ts_sec <= self._last_ts:
            self.duplicate_or_out_of_order_skipped += 1
            return AggregatorStepResult(bar_skipped=True, htf_levels=self.htf_levels)
        gap_seconds = 0
        if self._last_ts is not None:
            gap_seconds = max(0, ts_sec - self._last_ts - 60)
        self._last_ts = ts_sec
        large_gap = gap_seconds > LARGE_GAP_SECONDS

        bucket_5m = (ts_sec // 300) * 300
        closed_5m: Optional[Bar] = None
        new_5m_opened: bool = False

        if self._curr_5m_open_ts is None:
            self._curr_5m_open_ts = bucket_5m
            self._c5_open = o
            self._c5_high = h
            self._c5_low = l
            self._c5_close = c
            self._c5_volume = v
            self._c5_count = 1
            new_5m_opened = True
        elif bucket_5m != self._curr_5m_open_ts:
            closed_5m = Bar(
                ts_open=self._curr_5m_open_ts,
                open=self._c5_open,
                high=self._c5_high,
                low=self._c5_low,
                close=self._c5_close,
                volume=self._c5_volume,
                m1_count=self._c5_count,
            )
            self._curr_5m_open_ts = bucket_5m
            self._c5_open = o
            self._c5_high = h
            self._c5_low = l
            self._c5_close = c
            self._c5_volume = v
            self._c5_count = 1
            new_5m_opened = True
        else:
            if h > self._c5_high:
                self._c5_high = h
            if l < self._c5_low:
                self._c5_low = l
            self._c5_close = c
            self._c5_volume += v
            self._c5_count += 1

        closed_4h: Optional[Bar] = None
        new_4h_opened: bool = False

        if (
            self._next_4h_start_utc is None
            or ts_sec >= self._next_4h_start_utc
            or (self._curr_4h_start_utc is not None and ts_sec < self._curr_4h_start_utc)
        ):
            c4_start, next_4h_start = self._calc_4h_bounds(ts_sec)
            if self._curr_4h_start_utc is not None:
                closed_4h = Bar(
                    ts_open=self._curr_4h_start_utc,
                    open=self._c4_open,
                    high=self._c4_high,
                    low=self._c4_low,
                    close=self._c4_close,
                    volume=self._c4_volume,
                    m1_count=self._c4_count,
                )
                self.htf_levels = HTFLevels(
                    p4h_high=closed_4h.high,
                    p4h_low=closed_4h.low,
                    p4h_eq=(closed_4h.high + closed_4h.low) / 2.0,
                    p4h_open_ts=closed_4h.ts_open,
                )
            self._curr_4h_start_utc = c4_start
            self._next_4h_start_utc = next_4h_start
            self._c4_open = o
            self._c4_high = h
            self._c4_low = l
            self._c4_close = c
            self._c4_volume = v
            self._c4_count = 1
            new_4h_opened = True
        else:
            if h > self._c4_high:
                self._c4_high = h
            if l < self._c4_low:
                self._c4_low = l
            self._c4_close = c
            self._c4_volume += v
            self._c4_count += 1

        return AggregatorStepResult(
            closed_5m=closed_5m,
            closed_4h=closed_4h,
            new_5m_opened=new_5m_opened,
            new_4h_opened=new_4h_opened,
            htf_levels=self.htf_levels,
            gap_seconds=gap_seconds,
            large_gap=large_gap,
        )

    update = step

    def flush(self) -> tuple[Optional[Bar], Optional[Bar]]:
        """Emit in-progress buckets once; a second flush returns (None, None)."""
        b5 = None
        b4 = None
        if self._curr_5m_open_ts is not None:
            b5 = Bar(
                self._curr_5m_open_ts,
                self._c5_open,
                self._c5_high,
                self._c5_low,
                self._c5_close,
                self._c5_volume,
                m1_count=self._c5_count,
            )
            self._curr_5m_open_ts = None
            self._c5_count = 0
        if self._curr_4h_start_utc is not None:
            b4 = Bar(
                self._curr_4h_start_utc,
                self._c4_open,
                self._c4_high,
                self._c4_low,
                self._c4_close,
                self._c4_volume,
                m1_count=self._c4_count,
            )
            self._curr_4h_start_utc = None
            self._next_4h_start_utc = None
            self._c4_count = 0
        return b5, b4
