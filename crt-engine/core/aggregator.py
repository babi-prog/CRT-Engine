from __future__ import annotations
import datetime
from dataclasses import dataclass
from typing import Optional
from zoneinfo import ZoneInfo


@dataclass(slots=True)
class Bar:
    ts_open: int
    open: float
    high: float
    low: float
    close: float
    volume: float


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

        self._curr_4h_start_utc: Optional[int] = None
        self._next_4h_start_utc: Optional[int] = None
        self._c4_open: float = 0.0
        self._c4_high: float = 0.0
        self._c4_low: float = 0.0
        self._c4_close: float = 0.0
        self._c4_volume: float = 0.0

        self.htf_levels: Optional[HTFLevels] = None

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
            new_5m_opened = True
        elif bucket_5m != self._curr_5m_open_ts:
            closed_5m = Bar(
                ts_open=self._curr_5m_open_ts,
                open=self._c5_open,
                high=self._c5_high,
                low=self._c5_low,
                close=self._c5_close,
                volume=self._c5_volume,
            )
            self._curr_5m_open_ts = bucket_5m
            self._c5_open = o
            self._c5_high = h
            self._c5_low = l
            self._c5_close = c
            self._c5_volume = v
            new_5m_opened = True
        else:
            if h > self._c5_high:
                self._c5_high = h
            if l < self._c5_low:
                self._c5_low = l
            self._c5_close = c
            self._c5_volume += v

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
            new_4h_opened = True
        else:
            if h > self._c4_high:
                self._c4_high = h
            if l < self._c4_low:
                self._c4_low = l
            self._c4_close = c
            self._c4_volume += v

        return AggregatorStepResult(
            closed_5m=closed_5m,
            closed_4h=closed_4h,
            new_5m_opened=new_5m_opened,
            new_4h_opened=new_4h_opened,
            htf_levels=self.htf_levels,
        )

    update = step

    def flush(self) -> tuple[Optional[Bar], Optional[Bar]]:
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
            )
        if self._curr_4h_start_utc is not None:
            b4 = Bar(
                self._curr_4h_start_utc,
                self._c4_open,
                self._c4_high,
                self._c4_low,
                self._c4_close,
                self._c4_volume,
            )
        return b5, b4
