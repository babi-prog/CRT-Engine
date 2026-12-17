"""External liquidity pool registry for CRT V3.0 (Batch E.2).

Implements spec section 4.1/4.2: a fixed ring (max 32) of external
liquidity pools -- PDH/PDL, PWH/PWL, Asia/London session extremes and
H4/Daily confirmed swing highs/lows -- plus the queries the V3 gate
stack needs (nearest opposing pool for targets, swept-and-reclaimed
pool for the POE gate). All state is scalar/slot-based; no DataFrames.

``FVG`` is defined in ``core.timeframes`` (its producer) and re-exported
here so both import paths yield the identical class.

Pool semantics
--------------
- High-side kinds (PDH, PWH, ASIA_H, LDN_H, SWING_H) are buy-side
  liquidity resting *above* price: a long's target, a short setup's
  sweep candidate. Low-side kinds mirror.
- ``ts_formed`` is when the pool became *known* to the engine (the
  confirmation/emission time passed by the caller), not the timestamp
  of the bar that printed the extreme. No lookahead: a pool only
  exists after the close that confirmed it.
- ``swept`` latches once price pierces the pool (strictly beyond).
  Re-adding the identical kind+price later (e.g. next day's PDH prints
  the same level) is treated as the pool *re-forming*: ``ts_formed``
  refreshes and ``swept`` clears. Callers that merely re-report state
  must not re-add -- ``update_from_aggregator`` tracks last-seen values
  precisely so idempotent calls never un-sweep a pool.
- ``equal`` flags equal-highs/lows clusters: an unswept same-side pool
  within 2 bps of another unswept same-side pool marks both. The flag
  latches; it is not cleared if the partner is later swept/evicted.

Session trackers (Asia 19:00-02:00, London 03:00-08:00, both
America/New_York local, DST via ``zoneinfo``) accumulate scalar H/L
from the M1 stream and emit pools on the first bar *outside* the
window after being inside, with ``ts_formed`` = that bar's ``ts_open``
(the first moment the completed session range is known). A gap that
jumps from inside one day's window into the next day's same window
emits the previous session at that bar and starts a fresh accumulator,
so two sessions never merge. If the stream starts mid-session the
first emitted range is partial (warmup); that is accepted and visible
in ``ts_formed``.
"""
from __future__ import annotations

import datetime
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Optional
from zoneinfo import ZoneInfo

from core.aggregator import Bar
from core.timeframes import FVG

if TYPE_CHECKING:
    from core.timeframes import MultiTimeframeAggregator

__all__ = [
    "FVG",
    "PoolKind",
    "LiquidityPool",
    "LiquidityMap",
    "MAX_POOLS",
    "EQUAL_BPS",
]

_NY_TZ = ZoneInfo("America/New_York")

MAX_POOLS = 32
# Two same-side pools this close (bps of price) form an equal H/L cluster.
EQUAL_BPS = 2.0

# Session windows in NY local minutes-of-day, [start, end). Asia wraps
# midnight: inside when minute >= 19:00 or minute < 02:00.
_ASIA_START = 19 * 60
_ASIA_END = 2 * 60
_LDN_START = 3 * 60
_LDN_END = 8 * 60


class PoolKind(IntEnum):
    """External pool taxonomy (spec 4.1). Odd/even carries no meaning;
    side is defined by ``LiquidityPool.is_high_side``."""

    PDH = 0
    PDL = 1
    PWH = 2
    PWL = 3
    ASIA_H = 4
    ASIA_L = 5
    LDN_H = 6
    LDN_L = 7
    SWING_H = 8
    SWING_L = 9


_HIGH_SIDE = frozenset(
    {
        PoolKind.PDH,
        PoolKind.PWH,
        PoolKind.ASIA_H,
        PoolKind.LDN_H,
        PoolKind.SWING_H,
    }
)


@dataclass(slots=True)
class LiquidityPool:
    """One external liquidity pool. Scalar fields only.

    ``swept_ts`` is the ``ts`` passed to ``mark_swept`` when the pool
    was pierced (0 = never / not recorded).
    """

    price: float
    kind: PoolKind
    ts_formed: int
    swept: bool = False
    swept_ts: int = 0
    equal: bool = False

    @property
    def is_high_side(self) -> bool:
        """True for buy-side liquidity above price (PDH/PWH/session H/
        swing H); False for sell-side below price."""
        return self.kind in _HIGH_SIDE

    @property
    def name(self) -> str:
        return self.kind.name


class LiquidityMap:
    """Fixed-size registry of external pools + session H/L trackers.

    Engine call pattern (Batch E.3): ``step_session(bar)`` every M1
    bar; ``update_from_aggregator(mtf, ts)`` on H4/Daily closes (cheap
    and idempotent, so calling it more often is harmless);
    ``swept_pool_for`` / ``nearest_external`` at setup evaluation.
    ``mark_swept`` is provided for bookkeeping but the engine should
    not call it blindly every bar: piercing a pool during a valid POE
    sweep must not mark the setup's own pool swept before
    ``swept_pool_for`` (which excludes swept pools) has evaluated it,
    and target pools should stay live until actually taken.
    """

    __slots__ = (
        "_pools",
        "_last_pdh",
        "_last_pdl",
        "_last_pwh",
        "_last_pwl",
        "_h4_swing_high_ts",
        "_h4_swing_low_ts",
        "_daily_swing_high_ts",
        "_daily_swing_low_ts",
        "_asia_active",
        "_asia_high",
        "_asia_low",
        "_asia_key",
        "_ldn_active",
        "_ldn_high",
        "_ldn_low",
        "_ldn_key",
        "_hour_key",
        "_hour_ordinal",
        "_hour_minute",
    )

    def __init__(self) -> None:
        self._pools: deque[LiquidityPool] = deque()
        # Last-seen aggregator scalars for idempotent updates (0 = none).
        self._last_pdh = 0.0
        self._last_pdl = 0.0
        self._last_pwh = 0.0
        self._last_pwl = 0.0
        self._h4_swing_high_ts = 0
        self._h4_swing_low_ts = 0
        self._daily_swing_high_ts = 0
        self._daily_swing_low_ts = 0
        # Session accumulators: scalars only. *_key identifies the
        # session instance (NY date ordinal of session start).
        self._asia_active = False
        self._asia_high = 0.0
        self._asia_low = 0.0
        self._asia_key = 0
        self._ldn_active = False
        self._ldn_high = 0.0
        self._ldn_low = 0.0
        self._ldn_key = 0
        # Hour-bucket cache for NY local time: DST transitions fall on
        # hour boundaries, so (ordinal, minute) at the epoch-hour start
        # plus the intra-hour offset is exact for every bar that hour.
        self._hour_key = -1
        self._hour_ordinal = 0
        self._hour_minute = 0

    # -- registry ------------------------------------------------------

    @property
    def pools(self) -> tuple[LiquidityPool, ...]:
        """Snapshot of registered pools, oldest first."""
        return tuple(self._pools)

    def __len__(self) -> int:
        return len(self._pools)

    def add_pool(
        self, price: float, kind: PoolKind, ts: int
    ) -> Optional[LiquidityPool]:
        """Register a pool; return it, or None if ``price <= 0``.

        Same kind+price (within 1e-9) already registered: refresh
        ``ts_formed`` and clear ``swept`` (pool re-formed; see module
        docstring) instead of duplicating. Equal-H/L clustering is
        (re)evaluated on both paths. When the ring is full, eviction
        prefers the oldest *swept* pool, else the oldest pool.
        """
        if price <= 0.0:
            return None
        kind = PoolKind(kind)
        for pool in self._pools:
            if pool.kind == kind and abs(pool.price - price) <= 1e-9:
                pool.ts_formed = ts
                pool.swept = False
                pool.swept_ts = 0
                self._flag_equals(pool)
                return pool
        if len(self._pools) >= MAX_POOLS:
            self._evict_one()
        pool = LiquidityPool(price=price, kind=kind, ts_formed=ts)
        self._pools.append(pool)
        self._flag_equals(pool)
        return pool

    def _flag_equals(self, pool: LiquidityPool) -> None:
        """Mark ``pool`` and any unswept same-side pool within
        ``EQUAL_BPS`` as an equal-highs/lows cluster."""
        for other in self._pools:
            if other is pool or other.swept:
                continue
            if other.is_high_side != pool.is_high_side:
                continue
            if abs(other.price - pool.price) / pool.price * 1e4 <= EQUAL_BPS:
                pool.equal = True
                other.equal = True

    def _evict_one(self) -> None:
        for i, pool in enumerate(self._pools):
            if pool.swept:
                del self._pools[i]
                return
        self._pools.popleft()

    def mark_swept(self, price_high: float, price_low: float, ts: int) -> int:
        """Mark pools pierced by a bar's range; return newly swept count.

        High-side pool swept iff ``price_high > pool.price``; low-side
        iff ``price_low < pool.price`` (touching exactly is not a
        sweep). Already-swept pools are untouched (first ``swept_ts``
        stands). See the class docstring for why the engine must not
        call this blindly on every bar.
        """
        newly = 0
        for pool in self._pools:
            if pool.swept:
                continue
            if pool.is_high_side:
                pierced = price_high > pool.price
            else:
                pierced = price_low < pool.price
            if pierced:
                pool.swept = True
                pool.swept_ts = ts
                newly += 1
        return newly

    def nearest_external(
        self,
        direction: int,
        ref_price: float,
        exclude_swept: bool = True,
    ) -> Optional[LiquidityPool]:
        """Nearest pool in the trade direction from ``ref_price``.

        ``direction`` +1 (long target): nearest high-side pool strictly
        above ``ref_price``. -1: nearest low-side pool strictly below.
        Swept pools are excluded unless ``exclude_swept`` is False
        (opposing-pool target logic may still want a swept pool, spec
        4.1). Returns None when no candidate exists or direction is 0.
        """
        best: Optional[LiquidityPool] = None
        for pool in self._pools:
            if exclude_swept and pool.swept:
                continue
            if direction > 0:
                if not pool.is_high_side or pool.price <= ref_price:
                    continue
                if best is None or pool.price < best.price:
                    best = pool
            elif direction < 0:
                if pool.is_high_side or pool.price >= ref_price:
                    continue
                if best is None or pool.price > best.price:
                    best = pool
            else:
                return None
        return best

    def swept_pool_for(
        self,
        direction: int,
        sweep_extreme: float,
        close_price: float,
        min_depth_bps: float,
    ) -> Optional[tuple[LiquidityPool, float]]:
        """Pool swept-and-reclaimed by a C2-style wick (spec 4.2 gate 1).

        Long setup (``direction`` +1, sweep below): an *unswept*
        low-side pool with ``sweep_extreme < pool.price < close_price``
        -- the wick pierced the pool and price closed back above it
        (rejection, not acceptance; a close at/below the pool is a
        breakout, not manipulation) -- and sweep depth
        ``(pool.price - sweep_extreme) / close_price * 1e4 >=
        min_depth_bps``. Among qualifying pools the one closest to the
        close (largest price) wins: the deepest relevant pool actually
        swept and reclaimed. Short setup mirrors.

        Already-swept pools are excluded: liquidity taken earlier is
        not fresh manipulation. This query does not mark the returned
        pool swept; the engine decides once the full setup validates.
        Returns ``(pool, depth_bps)`` or None.
        """
        if close_price <= 0.0 or direction == 0:
            return None
        best: Optional[LiquidityPool] = None
        best_depth = 0.0
        for pool in self._pools:
            if pool.swept:
                continue
            if direction > 0:
                if pool.is_high_side:
                    continue
                if not (sweep_extreme < pool.price < close_price):
                    continue
                depth = (pool.price - sweep_extreme) / close_price * 1e4
                if depth < min_depth_bps:
                    continue
                if best is None or pool.price > best.price:
                    best = pool
                    best_depth = depth
            else:
                if not pool.is_high_side:
                    continue
                if not (close_price < pool.price < sweep_extreme):
                    continue
                depth = (sweep_extreme - pool.price) / close_price * 1e4
                if depth < min_depth_bps:
                    continue
                if best is None or pool.price < best.price:
                    best = pool
                    best_depth = depth
        if best is None:
            return None
        return (best, best_depth)

    # -- aggregator ingestion -------------------------------------------

    def update_from_aggregator(
        self, mtf: "MultiTimeframeAggregator", ts: int
    ) -> None:
        """Ingest PDH/PDL/PWH/PWL and H4/Daily swing pools from ``mtf``.

        Idempotent: each scalar/swing is added only when it changes
        (swing identity = its ``*_ts``), so the engine may call this on
        every relevant close -- or every bar -- without duplicating or
        un-sweeping pools. ``ts_formed`` for everything added here is
        ``ts`` (knowledge time), not the swing bar's open time. A swing
        reset to ts 0 (gap reset) re-arms that tracker.
        """
        if mtf.prev_day_high > 0.0 and mtf.prev_day_high != self._last_pdh:
            self._last_pdh = mtf.prev_day_high
            self.add_pool(mtf.prev_day_high, PoolKind.PDH, ts)
        if mtf.prev_day_low > 0.0 and mtf.prev_day_low != self._last_pdl:
            self._last_pdl = mtf.prev_day_low
            self.add_pool(mtf.prev_day_low, PoolKind.PDL, ts)
        if mtf.prev_week_high > 0.0 and mtf.prev_week_high != self._last_pwh:
            self._last_pwh = mtf.prev_week_high
            self.add_pool(mtf.prev_week_high, PoolKind.PWH, ts)
        if mtf.prev_week_low > 0.0 and mtf.prev_week_low != self._last_pwl:
            self._last_pwl = mtf.prev_week_low
            self.add_pool(mtf.prev_week_low, PoolKind.PWL, ts)

        h4 = mtf.h4
        if h4.swing_high_ts == 0:
            self._h4_swing_high_ts = 0
        elif h4.swing_high > 0.0 and h4.swing_high_ts != self._h4_swing_high_ts:
            self._h4_swing_high_ts = h4.swing_high_ts
            self.add_pool(h4.swing_high, PoolKind.SWING_H, ts)
        if h4.swing_low_ts == 0:
            self._h4_swing_low_ts = 0
        elif h4.swing_low > 0.0 and h4.swing_low_ts != self._h4_swing_low_ts:
            self._h4_swing_low_ts = h4.swing_low_ts
            self.add_pool(h4.swing_low, PoolKind.SWING_L, ts)

        daily = mtf.daily
        if daily.swing_high_ts == 0:
            self._daily_swing_high_ts = 0
        elif (
            daily.swing_high > 0.0
            and daily.swing_high_ts != self._daily_swing_high_ts
        ):
            self._daily_swing_high_ts = daily.swing_high_ts
            self.add_pool(daily.swing_high, PoolKind.SWING_H, ts)
        if daily.swing_low_ts == 0:
            self._daily_swing_low_ts = 0
        elif (
            daily.swing_low > 0.0
            and daily.swing_low_ts != self._daily_swing_low_ts
        ):
            self._daily_swing_low_ts = daily.swing_low_ts
            self.add_pool(daily.swing_low, PoolKind.SWING_L, ts)

    # -- session trackers -------------------------------------------------

    def _ny_minute_and_ordinal(self, ts: int) -> tuple[int, int]:
        """(NY local minute-of-day, NY date ordinal) for epoch ``ts``,
        hour-bucket cached (see ``__init__``)."""
        hour_key = ts // 3600
        if hour_key != self._hour_key:
            dt = datetime.datetime.fromtimestamp(hour_key * 3600, tz=_NY_TZ)
            self._hour_key = hour_key
            self._hour_ordinal = dt.toordinal()
            self._hour_minute = dt.hour * 60 + dt.minute
        return self._hour_minute + (ts % 3600) // 60, self._hour_ordinal

    def step_session(self, bar: Bar) -> tuple[LiquidityPool, ...]:
        """Feed one M1 bar to the Asia/London session trackers.

        Returns the pools emitted by this bar (usually empty): a
        session's H/L pools are emitted on the first bar outside its
        window after being inside, or when a gap lands inside the next
        day's same window (previous session emitted first). Emitted
        pools are already registered in the map.
        """
        minute, ordinal = self._ny_minute_and_ordinal(bar.ts_open)
        emitted: list[LiquidityPool] = []

        asia_inside = minute >= _ASIA_START or minute < _ASIA_END
        # Session-instance key: NY date the session started (evening).
        asia_key = ordinal if minute >= _ASIA_START else ordinal - 1
        (
            self._asia_active,
            self._asia_high,
            self._asia_low,
            self._asia_key,
        ) = self._step_one_session(
            self._asia_active,
            self._asia_high,
            self._asia_low,
            self._asia_key,
            asia_inside,
            asia_key,
            bar,
            PoolKind.ASIA_H,
            PoolKind.ASIA_L,
            emitted,
        )

        ldn_inside = _LDN_START <= minute < _LDN_END
        (
            self._ldn_active,
            self._ldn_high,
            self._ldn_low,
            self._ldn_key,
        ) = self._step_one_session(
            self._ldn_active,
            self._ldn_high,
            self._ldn_low,
            self._ldn_key,
            ldn_inside,
            ordinal,
            bar,
            PoolKind.LDN_H,
            PoolKind.LDN_L,
            emitted,
        )
        return tuple(emitted)

    def _step_one_session(
        self,
        active: bool,
        high: float,
        low: float,
        key: int,
        inside: bool,
        cur_key: int,
        bar: Bar,
        kind_h: PoolKind,
        kind_l: PoolKind,
        emitted: list[LiquidityPool],
    ) -> tuple[bool, float, float, int]:
        if inside:
            if active and key != cur_key:
                # Gap jumped into the next day's same window: close out
                # the previous session before starting the new one.
                self._emit_session(high, low, bar.ts_open, kind_h, kind_l, emitted)
                active = False
            if not active:
                return True, bar.high, bar.low, cur_key
            return (
                True,
                bar.high if bar.high > high else high,
                bar.low if bar.low < low else low,
                key,
            )
        if active:
            self._emit_session(high, low, bar.ts_open, kind_h, kind_l, emitted)
        return False, 0.0, 0.0, 0

    def _emit_session(
        self,
        high: float,
        low: float,
        ts: int,
        kind_h: PoolKind,
        kind_l: PoolKind,
        emitted: list[LiquidityPool],
    ) -> None:
        pool_h = self.add_pool(high, kind_h, ts)
        if pool_h is not None:
            emitted.append(pool_h)
        pool_l = self.add_pool(low, kind_l, ts)
        if pool_l is not None:
            emitted.append(pool_l)
