"""HTF bias state machine for CRT V3.0 (Batch E.2).

Implements spec sections 3.2/3.3: the H4 dealing range (last confirmed
swing pair), premium/discount depth, the weighted bias score, and H4
break-of-structure (BOS) tracking with staleness decay. Scalar/slot
state only; every input is a closed bar (zero lookahead).

Engine call pattern (Batch E.3)::

    bias_tracker.on_h4_close(closed_h4_bar, mtf)   # on every H4 close
    snap = bias_tracker.compute(mtf, price)        # at setup evaluation

``compute`` is pure with respect to the tracker (it reads ``mtf`` and
the BOS scalars, mutates nothing), so depth can be re-evaluated at any
candidate entry price. ``mtf`` must expose ``h4`` / ``daily`` TFStates
with swing_high/low, ema_fast/slow, last_close, atr, bars_closed
(``core.timeframes.MultiTimeframeAggregator``).

Semantics worth pinning down
----------------------------
- Range validity: both H4 swings confirmed (> 0), high > low, and
  width >= 30 bps of the evaluation price. Below that the HTF is
  compressed: ``valid`` is False and ``bias`` is forced to 0.0 ("no
  bias, no trades", spec 3.2) -- gate G2 must check ``valid`` first.
  ``range_high``/``range_low``/``eq``/``depth`` are still reported
  whenever a non-degenerate swing pair exists, for diagnostics.
- ``depth`` = (price - range_low) / (range_high - range_low),
  **clamped to [0, 1]**: price beyond the range edge reports 0.0/1.0
  (deepest discount/premium), which is what the G2 depth gate
  compares. Callers needing overshoot distance should compute it from
  ``range_high``/``range_low`` directly.
- Bias score (only when valid): sign(H4 ema_fast - ema_slow)
  + sign(H4 last_close - EQ) + 0.5 * sign(daily last_close - daily EQ)
  + bos_direction. The daily term is 0 when no valid daily swing pair
  exists. Range is [-3.5, +3.5].
- BOS: an H4 close *crossing* the swing that was confirmed **before**
  that close (previous swing values are stored, so a swing confirmed
  by the same close cannot be its own break level), with displacement
  body >= 0.5 * ATR(H4) (ATR including the just-closed bar, per
  ``core.timeframes``; the body check is skipped when ATR is 0, a
  flat-feed degenerate). Crossing semantics: merely *staying* beyond
  the swing on later closes does not refresh the BOS -- it is an
  event, and it goes stale after 10 further H4 closes (still live at
  age exactly 10, zero from age 11). A fresh opposite crossing
  replaces it immediately.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.aggregator import Bar

if TYPE_CHECKING:
    from core.timeframes import MultiTimeframeAggregator

__all__ = [
    "BiasSnapshot",
    "HTFBias",
    "sign",
    "MIN_RANGE_BPS",
    "BOS_STALE_BARS",
    "BOS_BODY_ATR_MULT",
]

# Spec 3.2: dealing range narrower than this is compressed, no bias.
MIN_RANGE_BPS = 30.0
# Spec 3.3: BOS decays to 0 after this many H4 bars.
BOS_STALE_BARS = 10
# Spec 3.3: BOS displacement body >= this multiple of ATR(H4).
BOS_BODY_ATR_MULT = 0.5

_W_EMA = 1.0
_W_LOCATION = 1.0
_W_DAILY = 0.5
_W_BOS = 1.0


def sign(x: float) -> int:
    """-1 / 0 / +1 sign of ``x`` (exact zero -> 0)."""
    if x > 0.0:
        return 1
    if x < 0.0:
        return -1
    return 0


@dataclass(slots=True)
class BiasSnapshot:
    """HTF bias at one evaluation price. See module docstring for the
    validity/depth-clamping rules. ``bos_direction`` is the *effective*
    (staleness-adjusted) BOS, reported even when the range is invalid;
    ``bias`` already includes it when ``valid``."""

    valid: bool = False
    range_high: float = 0.0
    range_low: float = 0.0
    eq: float = 0.0
    depth: float = 0.0
    bias: float = 0.0
    bos_direction: int = 0


class HTFBias:
    """BOS tracker + bias computation. All scalar state."""

    __slots__ = (
        "_bos_direction",
        "_bos_bar",
        "_prev_swing_high",
        "_prev_swing_low",
        "_prev_close",
    )

    def __init__(self) -> None:
        self._bos_direction = 0
        # H4 bars_closed count at the BOS close (staleness reference).
        self._bos_bar = 0
        # Swing pair as known *before* the most recent H4 close was
        # processed; the break levels for the next close.
        self._prev_swing_high = 0.0
        self._prev_swing_low = 0.0
        self._prev_close = 0.0

    def on_h4_close(
        self, closed_bar: Bar, mtf: "MultiTimeframeAggregator"
    ) -> int:
        """Process one closed H4 bar; return current BOS direction.

        Must be called on *every* H4 close, after the aggregator has
        absorbed the bar (``mtf.h4.bars_closed`` already incremented,
        swings/ATR already updated): the break test uses the swing
        pair stored from the previous call, then the stored pair is
        refreshed from ``mtf`` for the next close.
        """
        body = abs(closed_bar.close - closed_bar.open)
        atr = mtf.h4.atr
        body_ok = atr <= 0.0 or body >= BOS_BODY_ATR_MULT * atr
        if body_ok:
            if (
                self._prev_swing_high > 0.0
                and self._prev_close <= self._prev_swing_high
                and closed_bar.close > self._prev_swing_high
            ):
                self._bos_direction = 1
                self._bos_bar = mtf.h4.bars_closed
            elif (
                self._prev_swing_low > 0.0
                and self._prev_close >= self._prev_swing_low
                and closed_bar.close < self._prev_swing_low
            ):
                self._bos_direction = -1
                self._bos_bar = mtf.h4.bars_closed
        self._prev_swing_high = mtf.h4.swing_high
        self._prev_swing_low = mtf.h4.swing_low
        self._prev_close = closed_bar.close
        return self._bos_direction

    def _effective_bos(self, h4_bars_closed: int) -> int:
        if self._bos_direction == 0:
            return 0
        if h4_bars_closed - self._bos_bar > BOS_STALE_BARS:
            return 0
        return self._bos_direction

    def compute(
        self, mtf: "MultiTimeframeAggregator", price: float
    ) -> BiasSnapshot:
        """Bias snapshot at ``price`` from current ``mtf`` state.

        Pure: mutates neither the tracker nor ``mtf``. See the module
        docstring for validity, depth clamping and score composition.
        """
        h4 = mtf.h4
        range_high = h4.swing_high
        range_low = h4.swing_low
        bos = self._effective_bos(h4.bars_closed)
        snap = BiasSnapshot(
            valid=False,
            range_high=range_high,
            range_low=range_low,
            bos_direction=bos,
        )
        if range_high <= 0.0 or range_low <= 0.0 or range_high <= range_low:
            return snap
        snap.eq = (range_high + range_low) / 2.0
        if price > 0.0:
            depth = (price - range_low) / (range_high - range_low)
            snap.depth = min(1.0, max(0.0, depth))
        if price <= 0.0:
            return snap
        width_bps = (range_high - range_low) / price * 1e4
        if width_bps < MIN_RANGE_BPS:
            return snap
        snap.valid = True

        score = _W_EMA * sign(h4.ema_fast - h4.ema_slow)
        score += _W_LOCATION * sign(h4.last_close - snap.eq)
        daily = mtf.daily
        if (
            daily.swing_high > daily.swing_low > 0.0
            and daily.last_close > 0.0
        ):
            daily_eq = (daily.swing_high + daily.swing_low) / 2.0
            score += _W_DAILY * sign(daily.last_close - daily_eq)
        score += _W_BOS * bos
        snap.bias = score
        return snap
