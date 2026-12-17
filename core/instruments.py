"""Instrument contract specifications for realistic sizing and PnL math.

A spec describes how one tradable unit ("qty") maps to dollars:

- ``multiplier``: USD gained/lost per 1.0 price point move per 1.0 qty
  (e.g. XAUUSD: 1.0 lot = 100 oz, so a $1 move is $100 per lot).
- ``tick_size``: minimum price increment; SL/TP levels are quantized to
  this grid. ``0.0`` disables quantization.
- ``lot_step``: minimum quantity increment; sized qty is floored to this
  step. ``0.0`` disables quantity rounding.
- ``min_qty``: smallest tradable quantity; setups sizing below it are
  rejected instead of silently trading a fractional contract.

``GENERIC`` is the explicit legacy spec ($1/point, no rounding) kept so
old runs remain reproducible; it is not a real contract.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class InstrumentSpec:
    symbol: str
    multiplier: float
    tick_size: float
    lot_step: float
    min_qty: float

    @property
    def tick_value(self) -> float:
        """USD value of one tick move per 1.0 qty."""
        return self.multiplier * self.tick_size


_INSTRUMENTS: dict[str, InstrumentSpec] = {
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD", multiplier=100.0, tick_size=0.01, lot_step=0.01, min_qty=0.01
    ),
    "NQ": InstrumentSpec(
        symbol="NQ", multiplier=20.0, tick_size=0.25, lot_step=1.0, min_qty=1.0
    ),
    "MNQ": InstrumentSpec(
        symbol="MNQ", multiplier=2.0, tick_size=0.25, lot_step=1.0, min_qty=1.0
    ),
    "GENERIC": InstrumentSpec(
        symbol="GENERIC", multiplier=1.0, tick_size=0.0, lot_step=0.0, min_qty=0.0
    ),
}

SUPPORTED_SYMBOLS: tuple[str, ...] = tuple(sorted(_INSTRUMENTS))


def get_instrument_spec(symbol: str) -> InstrumentSpec:
    """Look up a spec by symbol (case-insensitive); fail loud if unknown."""
    if not isinstance(symbol, str):
        raise ValueError(
            f"Invalid symbol: {symbol!r}. Supported symbols: "
            + ", ".join(SUPPORTED_SYMBOLS)
            + "."
        )
    spec = _INSTRUMENTS.get(symbol.strip().upper())
    if spec is None:
        raise ValueError(
            f"Unknown symbol: {symbol!r}. Supported symbols: "
            + ", ".join(SUPPORTED_SYMBOLS)
            + "."
        )
    return spec
