from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import datetime
import math
import random
from typing import Callable, Optional
from zoneinfo import ZoneInfo

_NY_TZ = ZoneInfo("America/New_York")
_LONDON_TZ = ZoneInfo("Europe/London")

from core.aggregator import (
    AggregatorStepResult,
    Bar,
    HTFLevels,
    M5Aggregator,
    SyntheticM5Bar,
    _floor_m5_bucket,
    _is_m5_last_minute,
)
from core.instruments import get_instrument_spec
from core.bias import HTFBias
from core.liquidity import LiquidityMap
from core.timeframes import MultiTimeframeAggregator


class SummaryDict(dict):
    def __getattr__(self, name: str):
        if name in self:
            return self[name]
        alt = name.replace("_pct", "%")
        if alt in self:
            return self[alt]
        raise AttributeError(name)


@dataclass(slots=True)
class CRTConfig:
    # Instrument contract spec key (see core.instruments). GENERIC is the
    # explicit legacy $1/point spec with no tick/lot rounding.
    symbol: str = "GENERIC"
    fractal_bars: int = 3
    min_body_ratio: float = 0.55
    min_atr_mult: float = 1.0
    atr_period: int = 14
    min_rr: float = 3.0
    tp_mode: str = "partial_50_be"
    sl_buffer_pts: float = 0.0
    risk_per_trade_usd: float = 100.0
    initial_equity: float = 10000.0
    fee_bps_per_side: float = 2.0
    slippage_bps_per_side: float = 0.5
    zero_friction: bool = False
    session_filter: str = "all"
    crt_model: str = "v1_mss"
    entry_mode: str = "market"
    min_c1_range_bps: float = 0.0
    htf_trend_filter: bool = False
    htf_ema_period: int = 120
    ltf_swing_lookback: int = 5
    min_sl_points: float = 0.0
    max_sl_points: float = 0.0
    max_leverage: float = 0.0
    min_sl_bps: float = 0.0
    min_tp_bps: float = 0.0
    ablation_random_entry: bool = False
    ablation_seed: int = 42
    ablation_prob: float = 0.05
    # Matched random-entry null: baseline trigger points/conditions are
    # evaluated exactly as in the baseline run; only direction is
    # randomized (seeded coin flip at the entry point, geometry mirrored
    # around the entry reference preserving SL/TP distances). Trade
    # count is matched at trigger level; in-trade blocking can cause
    # small count divergence vs baseline because exit timing differs.
    ablation_matched_entry: bool = False
    # V3.0 (crt_model="v3_htf") gate toggles + parameters. Defaults are
    # the amended V3.0 design (spec section 11): london_ny session,
    # pool-anchored stop, pool targets, low bps sanity floors.
    v3_no_killzone: bool = False
    v3_no_bias: bool = False
    v3_no_poe: bool = False
    v3_no_fvg: bool = False
    v3_no_friction_floors: bool = False
    v3_raw_stop: bool = False
    v3_fvg_entry: str = "edge"  # "edge" (near edge) or "ce" (50%)
    v3_sl_floor_bps: float = 15.0
    v3_tp1_floor_bps: float = 20.0
    v3_sweep_min_bps: float = 2.0
    v3_time_stop_hours: float = 8.0

    def __post_init__(self) -> None:
        # Normalize + validate the instrument symbol; unknown symbols fail
        # loud here, before any output file is opened downstream.
        self.symbol = get_instrument_spec(self.symbol).symbol
        if self.session_filter not in ("all", "ny", "london_ny", "kz_xau"):
            raise ValueError(
                f"Invalid session_filter: {self.session_filter!r}. "
                "Must be 'all', 'ny', 'london_ny', or 'kz_xau'."
            )
        if self.crt_model not in ("v1_mss", "v2_3candle", "v3_htf"):
            raise ValueError(
                f"Invalid crt_model: {self.crt_model!r}. "
                "Must be 'v1_mss', 'v2_3candle', or 'v3_htf'."
            )
        if self.ablation_random_entry and not self.ablation_matched_entry \
                and self.crt_model == "v3_htf":
            raise ValueError(
                "Unmatched random-entry ablation is not supported on v3_htf; "
                "use the matched null (ablation_matched_entry=True)."
            )
        if self.ablation_random_entry and self.crt_model == "v1_mss":
            raise ValueError(
                "Ablation random entry is only supported on v2/v3 engines. "
                "Run with --crt-model v2_3candle or v3_htf"
            )
        if self.ablation_matched_entry and not self.ablation_random_entry:
            raise ValueError(
                "ablation_matched_entry requires ablation_random_entry=True; "
                "the matched null is a mode of the random-entry ablation."
            )
        if self.ablation_matched_entry and self.crt_model == "v1_mss":
            raise ValueError(
                "Matched random-entry ablation is only supported on v2/v3 engines. "
                "Run with --crt-model v2_3candle or v3_htf"
            )
        if self.entry_mode not in ("market", "retrace_50", "c3_open", "wick_oez", "ltf_mss", "fvg_limit"):
            raise ValueError(
                f"Invalid entry_mode: {self.entry_mode!r}."
            )
        if self.crt_model == "v2_3candle" and self.entry_mode not in ("c3_open", "wick_oez", "ltf_mss"):
            raise ValueError(
                f"Invalid entry_mode {self.entry_mode!r} for crt_model='v2_3candle'. Must be 'c3_open', 'wick_oez', or 'ltf_mss'."
            )
        if self.crt_model == "v3_htf" and self.entry_mode != "fvg_limit":
            raise ValueError(
                f"Invalid entry_mode {self.entry_mode!r} for crt_model='v3_htf'. Must be 'fvg_limit'."
            )
        if self.crt_model == "v1_mss" and self.entry_mode not in ("market", "retrace_50"):
            raise ValueError(
                f"Invalid entry_mode {self.entry_mode!r} for crt_model='v1_mss'. Must be 'market' or 'retrace_50'."
            )
        if self.min_c1_range_bps < 0.0:
            raise ValueError(
                f"Invalid min_c1_range_bps: {self.min_c1_range_bps!r}. Must be >= 0.0."
            )
        if self.fractal_bars not in (3, 5):
            raise ValueError("fractal_bars must be 3 or 5")
        if self.atr_period <= 0:
            raise ValueError("atr_period must be > 0")
        if self.htf_ema_period <= 0:
            raise ValueError("htf_ema_period must be > 0")
        if self.ltf_swing_lookback < 2:
            raise ValueError("ltf_swing_lookback must be >= 2")
        if self.min_sl_points < 0.0:
            raise ValueError("min_sl_points must be >= 0.0")
        if self.max_sl_points < 0.0:
            raise ValueError("max_sl_points must be >= 0.0")
        if self.max_sl_points > 0.0 and self.max_sl_points < self.min_sl_points:
            raise ValueError("max_sl_points must be >= min_sl_points")
        if self.min_sl_bps < 0.0:
            raise ValueError("min_sl_bps must be >= 0.0")
        if self.min_tp_bps < 0.0:
            raise ValueError("min_tp_bps must be >= 0.0")
        if self.max_leverage < 0.0:
            raise ValueError("max_leverage must be >= 0.0")
        if not (0.0 < self.ablation_prob <= 1.0):
            raise ValueError("ablation_prob must be in (0.0, 1.0]")
        if self.tp_mode not in ("partial_50_be", "static_tp1", "static_tp2"):
            raise ValueError(
                f"Invalid tp_mode: {self.tp_mode!r}. "
                "Must be 'partial_50_be', 'static_tp1', or 'static_tp2'."
            )
        if self.v3_fvg_entry not in ("edge", "ce"):
            raise ValueError("v3_fvg_entry must be 'edge' or 'ce'")
        if self.v3_sl_floor_bps < 0.0 or self.v3_tp1_floor_bps < 0.0:
            raise ValueError("v3 bps floors must be >= 0.0")
        if self.v3_sweep_min_bps < 0.0:
            raise ValueError("v3_sweep_min_bps must be >= 0.0")
        if self.v3_time_stop_hours <= 0.0:
            raise ValueError("v3_time_stop_hours must be > 0")
        self._validate_applicable_options()
        if self.zero_friction:
            self.fee_bps_per_side = 0.0
            self.slippage_bps_per_side = 0.0

    def _validate_applicable_options(self) -> None:
        """Fail loudly when a non-default option would be silently ignored.

        Applicability is determined by the active model (and, for a few
        options, by whether the feature that consumes them is enabled).
        Options left at their defaults are always accepted, so CLI runs
        that forward every flag with default values keep working.
        """

        def inapplicable(name: str, value: object, applies_to: str) -> None:
            raise ValueError(
                f"Option {name}={value!r} is not applicable to "
                f"crt_model={self.crt_model!r} (entry_mode={self.entry_mode!r}); "
                f"it only applies to {applies_to}. "
                "Remove it or switch models instead of running with it ignored."
            )

        if self.crt_model == "v3_htf":
            if self.fractal_bars != 3:
                inapplicable("fractal_bars", self.fractal_bars, "v1_mss")
            if self.min_body_ratio != 0.55:
                inapplicable("min_body_ratio", self.min_body_ratio, "v1_mss")
            if self.min_atr_mult != 1.0:
                inapplicable("min_atr_mult", self.min_atr_mult, "v1_mss")
            if self.atr_period != 14:
                inapplicable("atr_period", self.atr_period, "v1_mss")
            if self.htf_trend_filter:
                inapplicable("htf_trend_filter", self.htf_trend_filter,
                             "v2_3candle (v3 uses HTF bias gate G2)")
            if self.htf_ema_period != 120:
                inapplicable("htf_ema_period", self.htf_ema_period, "v2_3candle")
        elif self.crt_model == "v2_3candle":
            # V1 MSS displacement / fractal options have no consumer in v2.
            if self.fractal_bars != 3:
                inapplicable("fractal_bars", self.fractal_bars, "v1_mss")
            if self.min_body_ratio != 0.55:
                inapplicable("min_body_ratio", self.min_body_ratio, "v1_mss")
            if self.min_atr_mult != 1.0:
                inapplicable("min_atr_mult", self.min_atr_mult, "v1_mss")
            if self.atr_period != 14:
                inapplicable("atr_period", self.atr_period, "v1_mss")
        else:
            # V2 3-candle options have no consumer in v1.
            if self.min_c1_range_bps != 0.0:
                inapplicable("min_c1_range_bps", self.min_c1_range_bps, "v2_3candle")
            if self.htf_trend_filter:
                inapplicable("htf_trend_filter", self.htf_trend_filter, "v2_3candle")
            if self.htf_ema_period != 120:
                inapplicable("htf_ema_period", self.htf_ema_period, "v2_3candle")

        if self.htf_ema_period != 120 and not self.htf_trend_filter:
            inapplicable(
                "htf_ema_period",
                self.htf_ema_period,
                "v2_3candle with htf_trend_filter=True",
            )
        if (
            self.ablation_random_entry
            and not self.ablation_matched_entry
            and self.min_c1_range_bps != 0.0
        ):
            # Unmatched random-entry ablation bypasses C1/C2 evaluation
            # entirely. In matched mode the baseline C1 range gate is a
            # trigger condition, so it stays applicable.
            inapplicable(
                "min_c1_range_bps",
                self.min_c1_range_bps,
                "v2_3candle without ablation_random_entry, or matched ablation",
            )
        if self.ltf_swing_lookback != 5 and not (
            self.ablation_random_entry and not self.ablation_matched_entry
        ):
            # Baseline MSS uses fixed 3-bar M5 fractals; the lookback only
            # sizes the unmatched random-entry ablation stop window. The
            # matched null reuses baseline geometry, so it has no window.
            inapplicable(
                "ltf_swing_lookback",
                self.ltf_swing_lookback,
                "v2_3candle with unmatched ablation_random_entry=True",
            )
        if self.ablation_matched_entry and self.ablation_prob != 0.05:
            # Matched triggers are the baseline triggers; there is no
            # entry probability to tune.
            inapplicable(
                "ablation_prob",
                self.ablation_prob,
                "v2_3candle with unmatched ablation_random_entry=True",
            )
        if self.crt_model != "v3_htf":
            for _name, _val, _default in (
                ("v3_no_killzone", self.v3_no_killzone, False),
                ("v3_no_bias", self.v3_no_bias, False),
                ("v3_no_poe", self.v3_no_poe, False),
                ("v3_no_fvg", self.v3_no_fvg, False),
                ("v3_no_friction_floors", self.v3_no_friction_floors, False),
                ("v3_raw_stop", self.v3_raw_stop, False),
                ("v3_fvg_entry", self.v3_fvg_entry, "edge"),
                ("v3_sl_floor_bps", self.v3_sl_floor_bps, 15.0),
                ("v3_tp1_floor_bps", self.v3_tp1_floor_bps, 20.0),
                ("v3_sweep_min_bps", self.v3_sweep_min_bps, 2.0),
                ("v3_time_stop_hours", self.v3_time_stop_hours, 8.0),
            ):
                if _val != _default:
                    inapplicable(_name, _val, "v3_htf")
        if self.zero_friction and (
            self.fee_bps_per_side != 2.0 or self.slippage_bps_per_side != 0.5
        ):
            inapplicable(
                "fee_bps_per_side/slippage_bps_per_side",
                (self.fee_bps_per_side, self.slippage_bps_per_side),
                "runs without zero_friction=True",
            )
        if not self.ablation_random_entry:
            if self.ablation_seed != 42:
                inapplicable(
                    "ablation_seed",
                    self.ablation_seed,
                    "v2_3candle with ablation_random_entry=True",
                )
            if self.ablation_prob != 0.05:
                inapplicable(
                    "ablation_prob",
                    self.ablation_prob,
                    "v2_3candle with ablation_random_entry=True",
                )


@dataclass(slots=True)
class ClosedTradeRecord:
    trade_id: int
    side: str
    entry_ts: int
    exit_ts: int
    entry_price: float
    sl: float
    tp1: float
    tp2: float
    qty: float
    exit_price: float
    gross_pnl: float
    net_pnl: float
    exit_reason: str
    # r_multiple is net of roundtrip friction; gross is kept for diagnosis.
    r_multiple: float
    planned_rr: float = 0.0
    tp1_hit: bool = False
    gross_r_multiple: float = 0.0
    mae_r: float = 0.0
    mfe_r: float = 0.0
    # V3 bucketing fields (defaults keep V1/V2 records unchanged).
    htf_depth: float = 0.0
    bias_score: float = 0.0
    pool_kind: str = ""
    sweep_depth_bps: float = 0.0
    fvg_tf: int = 0


class CausalFractalTracker:
    __slots__ = ("fractal_bars", "_center_idx", "_dq", "last_swing_high", "last_swing_low")

    def __init__(self, fractal_bars: int = 3) -> None:
        if fractal_bars not in (3, 5):
            raise ValueError("fractal_bars must be 3 or 5")
        self.fractal_bars = fractal_bars
        self._center_idx = fractal_bars // 2
        self._dq: deque[Bar] = deque(maxlen=fractal_bars)
        self.last_swing_high: Optional[float] = None
        self.last_swing_low: Optional[float] = None

    def reset(self) -> None:
        self._dq.clear()
        self.last_swing_high = None
        self.last_swing_low = None

    def update(self, bar: Bar) -> tuple[Optional[float], Optional[float]]:
        self._dq.append(bar)
        confirmed_high: Optional[float] = None
        confirmed_low: Optional[float] = None
        if len(self._dq) == self.fractal_bars:
            # Only consecutive 5m buckets form a fractal; a missing bucket
            # or a partial center bar (0 < m1_count < 5; 0 = unknown for
            # directly constructed bars) must not confirm a swing.
            consecutive = all(
                self._dq[i + 1].ts_open - self._dq[i].ts_open == 300
                for i in range(self.fractal_bars - 1)
            )
            c = self._dq[self._center_idx]
            center_complete = c.m1_count == 0 or c.m1_count >= 5
            if consecutive and center_complete:
                if all(c.high > b.high for i, b in enumerate(self._dq) if i != self._center_idx):
                    self.last_swing_high = c.high
                    confirmed_high = c.high
                if all(c.low < b.low for i, b in enumerate(self._dq) if i != self._center_idx):
                    self.last_swing_low = c.low
                    confirmed_low = c.low
        return confirmed_high, confirmed_low


class _BaseStreamingCRTEngine:
    """Shared zero-allocation trade lifecycle, M1 resolution, and accounting base."""

    __slots__ = (
        "cfg",
        "on_trade_close",
        "state",
        "entries_enabled",
        "limit_price",
        "rejected_rr_count",
        "min_sl_points",
        "max_sl_points",
        "rejected_sl_bounds_count",
        "rejected_min_sl_bps_count",
        "rejected_min_tp_bps_count",
        "max_leverage",
        "clamped_max_leverage_count",
        "rejected_min_qty_count",
        "_multiplier",
        "_tick_size",
        "_lot_step",
        "_min_qty",
        "_active_risk_usd",
        "_pending_side",
        "_pending_sl",
        "_pending_tp1",
        "_pending_tp2",
        "_planned_rr",
        "_trade_id",
        "_side",
        "_entry_price",
        "_entry_ts",
        "_sl",
        "_active_sl",
        "_tp1",
        "_tp2",
        "_initial_qty",
        "_remaining_qty",
        "_sl_dist",
        "_tp1_taken",
        "_just_hit_tp1",
        "_fill_entry",
        "_entry_notional",
        "_entry_fee",
        "_trade_notional",
        "_realized_gross",
        "_realized_net",
        "_mae_net_pnl",
        "_mfe_net_pnl",
        "_worst_mae_r",
        "_trades_count",
        "_wins_count",
        "_gross_wins_count",
        "_eof_closed_count",
        "_gross_pnl",
        "_net_pnl",
        "_gross_profit",
        "_gross_loss",
        "_net_profit",
        "_net_loss",
        "_total_r",
        "_total_gross_r",
        "_total_entry_notional",
        "_total_roundtrip_notional",
        "_current_equity",
        "_peak_equity",
        "_max_dd_pct",
        "_tz_cache_hour",
        "_ny_offset_min",
        "_london_offset_min",
        # Funnel audit counters (spec section 10.1): scalar stage counts,
        # non-increasing along any single entry path.
        "funnel_4h_closes",
        "funnel_pairs_evaluated",
        "funnel_sweep_geometry_pass",
        "funnel_c1_range_pass",
        "funnel_htf_pass",
        "funnel_session_pass",
        "funnel_sl_bounds_pass",
        "funnel_bps_gates_pass",
        "funnel_rr_pass",
        "funnel_entries_opened",
        "funnel_limit_pended",
        "funnel_limit_filled",
        "funnel_limit_cancelled",
        "funnel_mss_armed",
        "funnel_mss_confirmed",
        "_meta_htf_depth",
        "_meta_bias_score",
        "_meta_pool_kind",
        "_meta_sweep_depth_bps",
        "_meta_fvg_tf",
    )

    def __init__(
        self,
        cfg: CRTConfig,
        on_trade_close: Optional[Callable[[ClosedTradeRecord], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.on_trade_close = on_trade_close
        self.state = "IDLE"
        # Warmup suppression (train/OOS split): when False, setups still
        # arm and aggregators/EMA/fractals warm, but no position opens.
        self.entries_enabled: bool = True
        self.limit_price: float = 0.0
        self.rejected_rr_count: int = 0
        self.min_sl_points: float = cfg.min_sl_points
        self.max_sl_points: float = cfg.max_sl_points
        self.rejected_sl_bounds_count: int = 0
        self.rejected_min_sl_bps_count: int = 0
        self.rejected_min_tp_bps_count: int = 0
        self.max_leverage: float = cfg.max_leverage
        self.clamped_max_leverage_count: int = 0
        self.rejected_min_qty_count: int = 0
        # Resolve the instrument spec once; hot path reads scalars only.
        _spec = get_instrument_spec(cfg.symbol)
        self._multiplier: float = _spec.multiplier
        self._tick_size: float = _spec.tick_size
        self._lot_step: float = _spec.lot_step
        self._min_qty: float = _spec.min_qty
        self._active_risk_usd: float = cfg.risk_per_trade_usd
        self._pending_side: Optional[str] = None
        self._pending_sl: float = 0.0
        self._pending_tp1: float = 0.0
        self._pending_tp2: float = 0.0
        self._planned_rr: float = 0.0

        self._trade_id: int = 0
        self._side: Optional[str] = None
        self._entry_price: float = 0.0
        self._entry_ts: int = 0
        self._sl: float = 0.0
        self._active_sl: float = 0.0
        self._tp1: float = 0.0
        self._tp2: float = 0.0
        self._initial_qty: float = 0.0
        self._remaining_qty: float = 0.0
        self._sl_dist: float = 0.0
        self._tp1_taken: bool = False
        self._just_hit_tp1: bool = False
        self._fill_entry: float = 0.0
        self._entry_notional: float = 0.0
        self._entry_fee: float = 0.0
        self._trade_notional: float = 0.0
        self._realized_gross: float = 0.0
        self._realized_net: float = 0.0
        self._mae_net_pnl: float = 0.0
        self._mfe_net_pnl: float = 0.0
        self._worst_mae_r: float = 0.0

        self._trades_count: int = 0
        self._wins_count: int = 0
        self._gross_wins_count: int = 0
        self._eof_closed_count: int = 0
        self._gross_pnl: float = 0.0
        self._net_pnl: float = 0.0
        self._gross_profit: float = 0.0
        self._gross_loss: float = 0.0
        self._net_profit: float = 0.0
        self._net_loss: float = 0.0
        self._total_r: float = 0.0
        self._total_gross_r: float = 0.0
        self._total_entry_notional: float = 0.0
        self._total_roundtrip_notional: float = 0.0
        self._current_equity: float = cfg.initial_equity
        self._peak_equity: float = cfg.initial_equity
        self._max_dd_pct: float = 0.0
        # DST offset cache, keyed by UTC hour bucket: session checks stay
        # allocation-free per bar while transition hours stay exact.
        self._tz_cache_hour: int = -1
        self._ny_offset_min: int = 0
        self._london_offset_min: int = 0
        # Funnel audit stage counters. Definitions (entry-path order):
        # 4h_closes: closed 4H bars delivered to the engine.
        # pairs_evaluated: v2 C1/C2 pairs passing the flat/corrupt guard.
        # sweep_geometry_pass: one side swept + C2 close inside C1.
        # c1_range_pass / htf_pass: respective v2 filters passed (counted
        #   even when the filter is disabled, so stages reconcile).
        # session_pass: entry-time session gate passed (c3_open at
        #   evaluate, limit modes at fill, ltf_mss at pending open, v1 at
        #   MSS confirm, unmatched ablation at trigger).
        # sl_bounds_pass / bps_gates_pass / rr_pass: first successful
        #   check per setup (limit-fill bps rechecks are not recounted).
        # entries_opened: _open_trade succeeded. limit_pended/filled/
        #   cancelled: WAITING_LIMIT lifecycle. mss_armed/confirmed:
        #   WAITING_LTF_MSS entered / MSS confirmed (v1: swept / confirm).
        self.funnel_4h_closes: int = 0
        self.funnel_pairs_evaluated: int = 0
        self.funnel_sweep_geometry_pass: int = 0
        self.funnel_c1_range_pass: int = 0
        self.funnel_htf_pass: int = 0
        self.funnel_session_pass: int = 0
        self.funnel_sl_bounds_pass: int = 0
        self.funnel_bps_gates_pass: int = 0
        self.funnel_rr_pass: int = 0
        self.funnel_entries_opened: int = 0
        self.funnel_limit_pended: int = 0
        self.funnel_limit_filled: int = 0
        self.funnel_limit_cancelled: int = 0
        self.funnel_mss_armed: int = 0
        self.funnel_mss_confirmed: int = 0
        self._meta_htf_depth: float = 0.0
        self._meta_bias_score: float = 0.0
        self._meta_pool_kind: str = ""
        self._meta_sweep_depth_bps: float = 0.0
        self._meta_fvg_tf: int = 0

    @property
    def equity(self) -> float:
        return self._current_equity

    def _clear_pending(self) -> None:
        if self.state == "WAITING_LIMIT":
            # Limit setup expired/invalidated/consumed without a fill
            # (sweep breach, 4H rollover, weekend gap, fill-time gate
            # failure, warmup boundary, EOF). Successful fills set
            # IN_TRADE directly and never pass through here.
            self.funnel_limit_cancelled += 1
        self.state = "IDLE"
        self.limit_price = 0.0
        self._pending_side = None
        self._pending_sl = 0.0
        self._pending_tp1 = 0.0
        self._pending_tp2 = 0.0
        self._planned_rr = 0.0

    def clear_pending(self) -> None:
        """Public pending-state reset (e.g. warmup -> live boundary)."""
        if self.state != "IN_TRADE":
            self._clear_pending()

    def _quantize_to_tick(self, price: float, round_up: bool) -> float:
        tick = self._tick_size
        if tick <= 0.0:
            return price
        steps = price / tick
        # Epsilon-safe: a price already on the grid must not move a tick
        # because of binary floating-point dust.
        if round_up:
            quantized = math.ceil(steps - 1e-9) * tick
        else:
            quantized = math.floor(steps + 1e-9) * tick
        return round(quantized, 10)

    def _floor_to_lot_step(self, qty: float) -> float:
        step = self._lot_step
        if step <= 0.0:
            return qty
        return round(math.floor(qty / step + 1e-9) * step, 10)

    def _open_trade(
        self,
        side: str,
        entry: float,
        sl: float,
        tp1: float,
        tp2: float,
        sl_dist: float,
        effective_rr: float,
        entry_ts: int,
    ) -> bool:
        """Open a position with contract-realistic sizing.

        Returns False (setup consumed, pending cleared) when tick
        quantization breaks the geometry or the sized quantity falls
        below the instrument minimum. Quantity, notional, and risk all
        use the contract multiplier: risk_usd = qty * sl_dist * mult.
        Also returns False while entries are suppressed for warmup.
        """
        if not self.entries_enabled:
            self._clear_pending()
            return False
        if self._tick_size > 0.0:
            # SL rounds away from entry (never tighter than planned),
            # TPs round toward entry (never farther than planned).
            if side == "LONG":
                sl = self._quantize_to_tick(sl, round_up=False)
                tp1 = self._quantize_to_tick(tp1, round_up=False)
                tp2 = self._quantize_to_tick(tp2, round_up=False)
            else:
                sl = self._quantize_to_tick(sl, round_up=True)
                tp1 = self._quantize_to_tick(tp1, round_up=True)
                tp2 = self._quantize_to_tick(tp2, round_up=True)
            sl_dist = (entry - sl) if side == "LONG" else (sl - entry)

        geom_ok = (
            (sl < entry < tp1 and entry < tp2)
            if side == "LONG"
            else (sl > entry > tp1 and entry > tp2)
        )
        if sl_dist <= 1e-12 or (self._tick_size > 0.0 and not geom_ok):
            self.rejected_rr_count += 1
            self._clear_pending()
            return False

        qty = self.cfg.risk_per_trade_usd / (sl_dist * self._multiplier)
        if self.max_leverage > 0.0 and entry > 0.0:
            current_eq = self._current_equity if self._current_equity > 0.0 else 0.0
            max_qty = (current_eq * self.max_leverage) / (entry * self._multiplier)
            if qty > max_qty:
                qty = max_qty
                self.clamped_max_leverage_count += 1
        qty = self._floor_to_lot_step(qty)
        if qty <= 0.0 or qty < self._min_qty - 1e-12:
            self.rejected_min_qty_count += 1
            self._clear_pending()
            return False

        # Actual risk after leverage clamp and lot rounding, so R
        # multiples are measured against dollars truly at risk.
        self._active_risk_usd = qty * sl_dist * self._multiplier
        f_rate = 0.0 if self.cfg.zero_friction else self.cfg.fee_bps_per_side / 10000.0
        s_rate = 0.0 if self.cfg.zero_friction else self.cfg.slippage_bps_per_side / 10000.0

        fill_entry = entry * (1.0 + s_rate) if side == "LONG" else entry * (1.0 - s_rate)
        entry_notional = qty * entry * self._multiplier
        entry_fee = entry_notional * f_rate

        self._trade_id += 1
        self._side = side
        self._entry_price = entry
        self._entry_ts = entry_ts
        self._sl = sl
        self._active_sl = sl
        self._tp1 = tp1
        self._tp2 = tp2
        self._planned_rr = effective_rr
        self._initial_qty = qty
        self._remaining_qty = qty
        self._sl_dist = sl_dist
        self._tp1_taken = False
        self._just_hit_tp1 = False
        self._fill_entry = fill_entry
        self._entry_notional = entry_notional
        self._entry_fee = entry_fee
        self._trade_notional = entry_notional
        self._realized_gross = 0.0
        self._realized_net = 0.0
        self._mae_net_pnl = 0.0
        self._mfe_net_pnl = 0.0

        self.state = "IN_TRADE"
        self._pending_side = None
        self.funnel_entries_opened += 1
        return True

    def _record_equity(self, equity: float) -> None:
        if equity > self._peak_equity:
            self._peak_equity = equity
        if self._peak_equity > 0.0:
            dd = ((self._peak_equity - equity) / self._peak_equity) * 100.0
            if dd > self._max_dd_pct:
                self._max_dd_pct = dd

    def _net_pnl_at_price(self, price: float) -> float:
        """Total trade net PnL if the remaining qty exited at ``price``.

        Includes already-realized partial PnL, entry/exit slippage, and
        entry/exit fees, mirroring ``_close_partial`` without mutating state.
        """
        if self._side is None or self._initial_qty <= 0.0:
            return self._realized_net
        f_rate = 0.0 if self.cfg.zero_friction else self.cfg.fee_bps_per_side / 10000.0
        s_rate = 0.0 if self.cfg.zero_friction else self.cfg.slippage_bps_per_side / 10000.0
        qty = self._remaining_qty
        if self._side == "LONG":
            fill_exit = price * (1.0 - s_rate)
            pnl_net = (fill_exit - self._fill_entry) * qty * self._multiplier
        else:
            fill_exit = price * (1.0 + s_rate)
            pnl_net = (self._fill_entry - fill_exit) * qty * self._multiplier
        alloc_entry_fee = self._entry_fee * (qty / self._initial_qty)
        exit_fee = qty * price * self._multiplier * f_rate
        return self._realized_net + pnl_net - alloc_entry_fee - exit_fee

    def _update_intra_trade_equity(self, m1_bar: Bar) -> None:
        """Track MAE/MFE and mark-to-market drawdown on every M1 bar.

        The adverse price is capped at the active stop (the position would
        have exited there), and the favorable price at the next target, so
        excursion never credits or debits prices beyond the exit logic.
        """
        if self.state != "IN_TRADE" or self._side is None:
            return
        if self._side == "LONG":
            # Cap at the stop, unless the bar gapped through it: then the
            # exit (and the excursion) is the bar open, beyond -1R.
            adverse = max(m1_bar.low, min(self._active_sl, m1_bar.open))
            target = self._tp2 if (self._tp1_taken or self.cfg.tp_mode == "static_tp2") else self._tp1
            favorable = min(m1_bar.high, target)
        else:
            adverse = min(m1_bar.high, max(self._active_sl, m1_bar.open))
            target = self._tp2 if (self._tp1_taken or self.cfg.tp_mode == "static_tp2") else self._tp1
            favorable = max(m1_bar.low, target)

        adverse_net = self._net_pnl_at_price(adverse)
        favorable_net = self._net_pnl_at_price(favorable)
        if adverse_net < self._mae_net_pnl:
            self._mae_net_pnl = adverse_net
        if favorable_net > self._mfe_net_pnl:
            self._mfe_net_pnl = favorable_net
        # Favorable excursion can raise the equity peak; adverse excursion
        # is what drawdown is measured against. Bar-close mark is included
        # via the adverse/favorable envelope of the same bar.
        self._record_equity(self._current_equity + favorable_net)
        self._record_equity(self._current_equity + adverse_net)

    def finalize_eof(self, exit_price: float, exit_ts: int) -> bool:
        """Close any open trade at end-of-data; clear pending state.

        Returns True when an open trade was force-closed (exit reason
        ``EOF``) so it is never silently dropped from the metrics.
        """
        if self.state == "IN_TRADE" and self._side is not None:
            if exit_price <= 0.0:
                raise ValueError("EOF exit_price must be > 0")
            self._eof_closed_count += 1
            self._close_portion(exit_price, self._remaining_qty, "EOF", exit_ts)
            return True
        if self.state != "IDLE":
            self._clear_pending()
        return False

    def _resolve_m1(self, m1_bar: Bar) -> None:
        if self._just_hit_tp1:
            self._just_hit_tp1 = False

        self._update_intra_trade_equity(m1_bar)
        side = self._side
        qty = self._remaining_qty

        # 1. Check SL FIRST (pessimistic). A bar that gaps through the
        # stop fills at its open, not at the stop price: the stop was
        # already breached before the bar traded.
        sl_hit = (m1_bar.low <= self._active_sl) if side == "LONG" else (m1_bar.high >= self._active_sl)
        if sl_hit:
            if side == "LONG":
                exit_price = min(self._active_sl, m1_bar.open)
            else:
                exit_price = max(self._active_sl, m1_bar.open)
            reason = "BE" if (self._tp1_taken and self._active_sl == self._entry_price) else "SL"
            self._close_portion(exit_price, qty, reason, m1_bar.ts_open)
            return

        # 2. Check TP1
        if not self._tp1_taken:
            tp1_hit = (m1_bar.high >= self._tp1) if side == "LONG" else (m1_bar.low <= self._tp1)
            if tp1_hit:
                if self.cfg.tp_mode == "static_tp1":
                    self._close_portion(self._tp1, qty, "TP1", m1_bar.ts_open)
                    return
                elif self.cfg.tp_mode == "partial_50_be":
                    close_qty = self._floor_to_lot_step(0.5 * self._initial_qty)
                    if close_qty <= 0.0 or close_qty >= self._remaining_qty:
                        # Indivisible position (e.g. 1 NQ contract): a
                        # fractional partial is impossible, so TP1 closes
                        # the full position instead.
                        self._tp1_taken = True
                        self._close_portion(self._tp1, self._remaining_qty, "TP1", m1_bar.ts_open)
                        return
                    self._close_partial(self._tp1, close_qty)
                    self._active_sl = self._entry_price
                    self._tp1_taken = True
                    self._just_hit_tp1 = True
                    return

        # 3. Check TP2
        if not self._just_hit_tp1 and (self._tp1_taken or self.cfg.tp_mode == "static_tp2"):
            tp2_hit = (m1_bar.high >= self._tp2) if side == "LONG" else (m1_bar.low <= self._tp2)
            if tp2_hit:
                self._close_portion(self._tp2, self._remaining_qty, "TP2", m1_bar.ts_open)
                return

    def _resolve_entry_bar(self, m1_bar: Bar, fill_at_open: bool) -> None:
        """Consistent entry-bar evaluation across all entry modes.

        Open fills (v1 market, v2 c3_open, v2 ltf_mss/ablation pending
        open): the position is live for the whole bar, so the full
        SL-before-TP resolution applies on the entry bar.

        Limit fills (v1 retrace_50, v2 wick_oez): the fill happens
        intrabar at the limit price, so only the stop is evaluated on
        the fill bar -- a TP print may predate the fill and is never
        credited. If the bar touched both limit and stop, the position
        is pessimistically filled then stopped out at the stop price
        (not the bar open: the position did not exist at the open, so
        no gap-through fill applies). MAE on the fill bar is likewise
        capped at the stop and no favorable excursion is credited.
        """
        if self.state != "IN_TRADE" or self._side is None:
            return
        if fill_at_open:
            self._resolve_m1(m1_bar)
            return

        if self._side == "LONG":
            adverse = max(m1_bar.low, self._active_sl)
            sl_hit = m1_bar.low <= self._active_sl
        else:
            adverse = min(m1_bar.high, self._active_sl)
            sl_hit = m1_bar.high >= self._active_sl
        adverse_net = self._net_pnl_at_price(adverse)
        if adverse_net < self._mae_net_pnl:
            self._mae_net_pnl = adverse_net
        self._record_equity(self._current_equity + adverse_net)
        if sl_hit:
            self._close_portion(
                self._active_sl, self._remaining_qty, "SL", m1_bar.ts_open
            )

    def _close_partial(self, exit_price: float, close_qty: float) -> None:
        f_rate = 0.0 if self.cfg.zero_friction else self.cfg.fee_bps_per_side / 10000.0
        s_rate = 0.0 if self.cfg.zero_friction else self.cfg.slippage_bps_per_side / 10000.0

        if self._side == "LONG":
            fill_exit = exit_price * (1.0 - s_rate)
            pnl_gross = (exit_price - self._entry_price) * close_qty * self._multiplier
            pnl_net = (fill_exit - self._fill_entry) * close_qty * self._multiplier
        else:
            fill_exit = exit_price * (1.0 + s_rate)
            pnl_gross = (self._entry_price - exit_price) * close_qty * self._multiplier
            pnl_net = (self._fill_entry - fill_exit) * close_qty * self._multiplier

        exit_notional = close_qty * exit_price * self._multiplier
        exit_fee = exit_notional * f_rate
        alloc_entry_fee = self._entry_fee * (close_qty / self._initial_qty)
        pnl_net -= alloc_entry_fee + exit_fee

        self._realized_gross += pnl_gross
        self._realized_net += pnl_net
        self._trade_notional += exit_notional
        self._remaining_qty -= close_qty

    def _close_portion(self, exit_price: float, close_qty: float, reason: str, exit_ts: int) -> None:
        self._close_partial(exit_price, close_qty)

        # Headline R is net of roundtrip friction; gross R is diagnostic.
        trade_r = (
            self._realized_net / self._active_risk_usd
            if self._active_risk_usd > 0.0
            else 0.0
        )
        gross_trade_r = (
            self._realized_gross / self._active_risk_usd
            if self._active_risk_usd > 0.0
            else 0.0
        )
        if self._realized_net < self._mae_net_pnl:
            self._mae_net_pnl = self._realized_net
        if self._realized_net > self._mfe_net_pnl:
            self._mfe_net_pnl = self._realized_net
        mae_r = (
            self._mae_net_pnl / self._active_risk_usd
            if self._active_risk_usd > 0.0
            else 0.0
        )
        mfe_r = (
            self._mfe_net_pnl / self._active_risk_usd
            if self._active_risk_usd > 0.0
            else 0.0
        )
        if mae_r < self._worst_mae_r:
            self._worst_mae_r = mae_r

        self._trades_count += 1
        self._gross_pnl += self._realized_gross
        self._net_pnl += self._realized_net
        if self._realized_net > 0:
            self._wins_count += 1
            self._net_profit += self._realized_net
        elif self._realized_net < 0:
            self._net_loss += abs(self._realized_net)
        if self._realized_gross > 0:
            self._gross_wins_count += 1
            self._gross_profit += self._realized_gross
        elif self._realized_gross < 0:
            self._gross_loss += abs(self._realized_gross)
        self._total_r += trade_r
        self._total_gross_r += gross_trade_r
        self._total_entry_notional += self._entry_notional
        self._total_roundtrip_notional += self._trade_notional
        self._current_equity += self._realized_net
        self._record_equity(self._current_equity)

        rec = ClosedTradeRecord(
            trade_id=self._trade_id,
            side=self._side,
            entry_ts=self._entry_ts,
            exit_ts=exit_ts,
            entry_price=self._entry_price,
            sl=self._sl,
            tp1=self._tp1,
            tp2=self._tp2,
            qty=self._initial_qty,
            exit_price=exit_price,
            gross_pnl=self._realized_gross,
            net_pnl=self._realized_net,
            exit_reason=reason,
            r_multiple=trade_r,
            planned_rr=self._planned_rr,
            tp1_hit=self._tp1_taken,
            gross_r_multiple=gross_trade_r,
            mae_r=mae_r,
            mfe_r=mfe_r,
            htf_depth=self._meta_htf_depth,
            bias_score=self._meta_bias_score,
            pool_kind=self._meta_pool_kind,
            sweep_depth_bps=self._meta_sweep_depth_bps,
            fvg_tf=self._meta_fvg_tf,
        )
        if self.on_trade_close is not None:
            self.on_trade_close(rec)

        self.state = "IDLE"
        self._side = None
        self.limit_price = 0.0

    def _in_session(self, ts_sec: int) -> bool:
        """DST-aware session windows in exchange-local time.

        "ny" is 09:30-12:30 America/New_York; "london_ny" adds
        08:00-11:00 Europe/London. Summer (EDT/BST) UTC hours match the
        old hardcoded windows exactly; winter shifts +1h UTC. UTC offsets
        are cached per hour bucket so the per-bar path stays scalar.
        """
        sf = self.cfg.session_filter
        if sf == "all":
            return True
        hour_bucket = ts_sec // 3600
        if hour_bucket != self._tz_cache_hour:
            self._tz_cache_hour = hour_bucket
            ny_off = datetime.datetime.fromtimestamp(ts_sec, tz=_NY_TZ).utcoffset()
            lon_off = datetime.datetime.fromtimestamp(ts_sec, tz=_LONDON_TZ).utcoffset()
            self._ny_offset_min = int(ny_off.total_seconds()) // 60 if ny_off else 0
            self._london_offset_min = int(lon_off.total_seconds()) // 60 if lon_off else 0
        utc_min = ts_sec // 60
        ny_min = (utc_min + self._ny_offset_min) % 1440
        ny_end = 690 if sf == "kz_xau" else 750  # kz: 09:30-11:30 NY
        if 570 <= ny_min < ny_end:
            return True
        if sf in ("london_ny", "kz_xau"):
            london_min = (utc_min + self._london_offset_min) % 1440
            london_end = 600 if sf == "kz_xau" else 660  # kz: 08:00-10:00
            return 480 <= london_min < london_end
        return False

    def _session_window(self, ts_sec: int) -> tuple[bool, int, int]:
        """(in_session, minutes_to_end, minutes_to_next_start).

        Windows per session_filter in exchange-local minutes; "all" is
        always in session with a nominal 24h to end. Used by V3 for the
        last-15-minutes entry ban and pending expiry at window end.
        DST transitions inside a window make the minute arithmetic
        approximate by at most the offset shift; documented, immaterial
        for expiry purposes.
        """
        sf = self.cfg.session_filter
        if sf == "all":
            return True, 1440, 0
        # Refresh offset cache via _in_session's hour-bucket logic.
        self._in_session(ts_sec)
        utc_min = ts_sec // 60
        ny_min = (utc_min + self._ny_offset_min) % 1440
        windows = [(ny_min, 570, 690 if sf == "kz_xau" else 750)]
        if sf in ("london_ny", "kz_xau"):
            london_min = (utc_min + self._london_offset_min) % 1440
            windows.append((london_min, 480, 600 if sf == "kz_xau" else 660))
        to_end = 0
        to_start = 1440
        for local_min, start, end in windows:
            if start <= local_min < end:
                to_end = max(to_end, end - local_min)
            elif local_min < start:
                to_start = min(to_start, start - local_min)
            else:
                to_start = min(to_start, start + 1440 - local_min)
        return to_end > 0, to_end, (0 if to_end > 0 else to_start)

    def summary(self) -> SummaryDict:
        # Headline metrics are net of roundtrip friction. Gross variants are
        # reported alongside, explicitly labelled, for diagnosis only.
        def _win_rate(wins: int) -> float:
            return (wins / self._trades_count * 100.0) if self._trades_count > 0 else 0.0

        def _profit_factor(profit: float, loss: float) -> float:
            if loss > 0:
                return profit / loss
            return float("inf") if profit > 0 else 0.0

        def _expectancy(total_r: float) -> float:
            return (total_r / self._trades_count) if self._trades_count > 0 else 0.0

        # Breakeven friction budget: per side is charged on entry+exit
        # notional; roundtrip is the same budget relative to entry notional.
        be_fee_per_side_bps = (
            (self._gross_pnl / self._total_roundtrip_notional * 10000.0)
            if self._total_roundtrip_notional > 0
            else 0.0
        )
        be_fee_roundtrip_bps = (
            (self._gross_pnl / self._total_entry_notional * 10000.0)
            if self._total_entry_notional > 0
            else 0.0
        )
        return SummaryDict(
            {
                "Symbol": self.cfg.symbol,
                "Contract_Multiplier": self._multiplier,
                "Tick_Size": self._tick_size,
                "Lot_Step": self._lot_step,
                "Min_Qty": self._min_qty,
                "Trades": self._trades_count,
                "Open_Trades": 1 if self.state == "IN_TRADE" else 0,
                "EOF_Closed_Trades": self._eof_closed_count,
                "Rejected_RR": self.rejected_rr_count,
                "Rejected_C1_Range": 0,
                "Rejected_HTF_Trend": 0,
                "Rejected_SL_Bounds": self.rejected_sl_bounds_count,
                "Rejected_Min_SL_Bps": self.rejected_min_sl_bps_count,
                "Rejected_Min_TP_Bps": self.rejected_min_tp_bps_count,
                "Clamped_Max_Leverage": self.clamped_max_leverage_count,
                "Rejected_Min_Qty": self.rejected_min_qty_count,
                "Win_Rate%": _win_rate(self._wins_count),
                "Gross_Win_Rate%": _win_rate(self._gross_wins_count),
                "Gross_PnL": self._gross_pnl,
                "Net_PnL": self._net_pnl,
                "Profit_Factor": _profit_factor(self._net_profit, self._net_loss),
                "Gross_Profit_Factor": _profit_factor(self._gross_profit, self._gross_loss),
                "Expectancy_R": _expectancy(self._total_r),
                "Gross_Expectancy_R": _expectancy(self._total_gross_r),
                "Max_DD%": self._max_dd_pct,
                "Worst_MAE_R": self._worst_mae_r,
                "Max_Breakeven_Fee_bps": be_fee_per_side_bps,
                "Max_Breakeven_Fee_Per_Side_bps": be_fee_per_side_bps,
                "Max_Breakeven_Roundtrip_bps": be_fee_roundtrip_bps,
                "Funnel_4H_Closes": self.funnel_4h_closes,
                "Funnel_Pairs_Evaluated": self.funnel_pairs_evaluated,
                "Funnel_Sweep_Geometry_Pass": self.funnel_sweep_geometry_pass,
                "Funnel_C1_Range_Pass": self.funnel_c1_range_pass,
                "Funnel_HTF_Pass": self.funnel_htf_pass,
                "Funnel_Session_Pass": self.funnel_session_pass,
                "Funnel_SL_Bounds_Pass": self.funnel_sl_bounds_pass,
                "Funnel_BPS_Gates_Pass": self.funnel_bps_gates_pass,
                "Funnel_RR_Pass": self.funnel_rr_pass,
                "Funnel_Entries_Opened": self.funnel_entries_opened,
                "Funnel_Limit_Pended": self.funnel_limit_pended,
                "Funnel_Limit_Filled": self.funnel_limit_filled,
                "Funnel_Limit_Cancelled": self.funnel_limit_cancelled,
                "Funnel_MSS_Armed": self.funnel_mss_armed,
                "Funnel_MSS_Confirmed": self.funnel_mss_confirmed,
                "Rejected_V3_Session": 0,
                "Rejected_V3_Bias": 0,
                "Rejected_V3_HTF_Range": 0,
                "Rejected_V3_POE": 0,
                "Rejected_V3_Displacement": 0,
                "Rejected_V3_No_FVG": 0,
                "Rejected_V3_Friction_Floors": 0,
                "Rejected_V3_SL_Too_Wide": 0,
            }
        )

    @property
    def rejected_sl_bounds(self) -> int:
        return self.rejected_sl_bounds_count

    def _check_sl_bounds(self, sl_dist: float) -> bool:
        if self.min_sl_points > 0.0 and sl_dist < self.min_sl_points:
            self.rejected_sl_bounds_count += 1
            return False
        if self.max_sl_points > 0.0 and sl_dist > self.max_sl_points:
            self.rejected_sl_bounds_count += 1
            return False
        return True

    def _check_bps_gates(self, entry_price: float, sl_dist: float, tp_dist: float) -> bool:
        if entry_price <= 0.0:
            return True
        if self.cfg.min_sl_bps > 0.0:
            sl_bps = (sl_dist / entry_price) * 10000.0
            if sl_bps < self.cfg.min_sl_bps:
                self.rejected_min_sl_bps_count += 1
                return False
        if self.cfg.min_tp_bps > 0.0:
            tp_bps = (tp_dist / entry_price) * 10000.0
            if tp_bps < self.cfg.min_tp_bps:
                self.rejected_min_tp_bps_count += 1
                return False
        return True


class StreamingCRTState(_BaseStreamingCRTEngine):
    """V1 CRT Engine: 4H sweep + 5m MSS displacement."""

    __slots__ = (
        "purge_extreme",
        "fractal_tracker",
        "_m5_atr",
        "_atr_count",
        "_prev_5m_close",
        "_stale_htf_open_ts",
    )

    def __init__(
        self,
        cfg: CRTConfig,
        on_trade_close: Optional[Callable[[ClosedTradeRecord], None]] = None,
    ) -> None:
        super().__init__(cfg, on_trade_close=on_trade_close)
        self.purge_extreme: Optional[float] = None
        self.fractal_tracker = CausalFractalTracker(cfg.fractal_bars)
        self._m5_atr: float = 0.0
        self._atr_count: int = 0
        self._prev_5m_close: Optional[float] = None
        # p4h_open_ts of HTF levels from before a weekend-scale gap; those
        # levels are stale and must not drive sweeps after the gap.
        self._stale_htf_open_ts: Optional[int] = None

    def summary(self) -> SummaryDict:
        res = super().summary()
        res["Rejected_C1_Range"] = 0
        res["Rejected_HTF_Trend"] = 0
        return res

    def _clear_pending(self) -> None:
        super()._clear_pending()
        self.purge_extreme = None

    def _close_portion(self, exit_price: float, close_qty: float, reason: str, exit_ts: int) -> None:
        super()._close_portion(exit_price, close_qty, reason, exit_ts)
        self.purge_extreme = None

    def step(
        self,
        m1_bar: Bar | AggregatorStepResult,
        step_res: Optional[AggregatorStepResult | Bar] = None,
    ) -> None:
        if isinstance(m1_bar, AggregatorStepResult):
            step_res, m1_bar = m1_bar, step_res
        if step_res is None or m1_bar is None:
            return
        if step_res.bar_skipped:
            return
        if step_res.closed_4h is not None:
            self.funnel_4h_closes += 1

        if step_res.large_gap:
            # Weekend-scale break: pending/swept state, fractals, and the
            # previous M5 close must not bridge the gap. An open trade is
            # untouched. ATR is kept as a prior volatility estimate. The
            # pre-gap partial M5/4h closes in this same step are discarded
            # for state purposes (stale HTF levels are marked, not used).
            if self.state != "IN_TRADE":
                self._clear_pending()
            self.fractal_tracker.reset()
            self._prev_5m_close = None
            if step_res.htf_levels is not None:
                self._stale_htf_open_ts = step_res.htf_levels.p4h_open_ts
        if step_res.new_4h_opened and self.state != "IN_TRADE":
            self._clear_pending()

        if not step_res.large_gap and step_res.closed_5m is not None:
            # Process the closed M5 BEFORE entry handling: an MSS confirmed
            # by this close fills at the current bar open (first M1 of the
            # new bucket), not one M5 bucket later.
            self._process_closed_5m(step_res.closed_5m, step_res.htf_levels)

        if self.state == "IN_TRADE":
            self._resolve_m1(m1_bar)
        elif self.state == "PENDING_ENTRY" and step_res.new_5m_opened:
            self._try_enter(m1_bar)
            if self.state == "IN_TRADE":
                # Market fill at the bar open: full entry-bar resolution.
                self._resolve_entry_bar(m1_bar, fill_at_open=True)
        elif self.state == "WAITING_LIMIT":
            self._check_waiting_limit(m1_bar)

    update = step
    on_bar = step

    def _effective_rr(
        self, side: str, entry: float, sl_dist: float, tp1: float, tp2: float
    ) -> float:
        if side == "LONG":
            rr1 = (tp1 - entry) / sl_dist
            rr2 = (tp2 - entry) / sl_dist
        else:
            rr1 = (entry - tp1) / sl_dist
            rr2 = (entry - tp2) / sl_dist

        if self.cfg.tp_mode == "static_tp1":
            return rr1
        if self.cfg.tp_mode == "static_tp2":
            return rr2
        return 0.5 * rr1 + 0.5 * rr2

    def _try_enter(self, m1_bar: Bar) -> None:
        entry = m1_bar.open
        sl = self._pending_sl
        tp1 = self._pending_tp1
        tp2 = self._pending_tp2
        side = self._pending_side
        if side is None:
            self._clear_pending()
            return

        sl_dist = (entry - sl) if side == "LONG" else (sl - entry)
        if sl_dist <= 1e-12:
            self._clear_pending()
            return
        if not self._check_sl_bounds(sl_dist):
            self._clear_pending()
            return
        self.funnel_sl_bounds_pass += 1

        tp_dist = abs(tp1 - entry)
        if not self._check_bps_gates(entry, sl_dist, tp_dist):
            self._clear_pending()
            return
        self.funnel_bps_gates_pass += 1

        effective_rr = self._effective_rr(side, entry, sl_dist, tp1, tp2)
        if effective_rr < self.cfg.min_rr:
            self.rejected_rr_count += 1
            self._clear_pending()
            return
        self.funnel_rr_pass += 1

        self._open_trade(side, entry, sl, tp1, tp2, sl_dist, effective_rr, m1_bar.ts_open)

    def _check_waiting_limit(self, m1_bar: Bar) -> None:
        side = self._pending_side
        if side is None:
            self._clear_pending()
            return

        sweep_ext = self.purge_extreme if self.purge_extreme is not None else self._pending_sl
        if side == "SHORT":
            limit_touched = m1_bar.high >= self.limit_price
            sweep_breached = m1_bar.high >= sweep_ext
            sl_dist = self._pending_sl - self.limit_price
        else:
            limit_touched = m1_bar.low <= self.limit_price
            sweep_breached = m1_bar.low <= sweep_ext
            sl_dist = self.limit_price - self._pending_sl

        if not limit_touched:
            # Sweep-extreme invalidation cancels only when the limit did
            # not fill on the same bar.
            if sweep_breached:
                self._clear_pending()
            return

        if sl_dist <= 0.0:
            self._clear_pending()
            return

        tp_dist = abs(self._pending_tp1 - self.limit_price)
        if not self._check_bps_gates(self.limit_price, sl_dist, tp_dist):
            self._clear_pending()
            return

        effective_rr = self._effective_rr(
            side, self.limit_price, sl_dist, self._pending_tp1, self._pending_tp2
        )
        if self._open_trade(
            side,
            self.limit_price,
            self._pending_sl,
            self._pending_tp1,
            self._pending_tp2,
            sl_dist,
            effective_rr,
            m1_bar.ts_open,
        ):
            self.funnel_limit_filled += 1
            # Limit fill intrabar: SL-only evaluation on the fill bar.
            self._resolve_entry_bar(m1_bar, fill_at_open=False)

    def _confirm_mss(
        self, side: str, m5: Bar, p4h_h: float, p4h_l: float, p4h_eq: float
    ) -> None:
        if self.purge_extreme is None:
            self._clear_pending()
            return
        # _confirm_mss is only reached after the session gate in
        # _process_closed_5m passed.
        self.funnel_mss_confirmed += 1
        self.funnel_session_pass += 1

        if side == "SHORT":
            sl = self.purge_extreme + self.cfg.sl_buffer_pts
            tp1 = p4h_eq
            tp2 = p4h_l
        else:
            sl = self.purge_extreme - self.cfg.sl_buffer_pts
            tp1 = p4h_eq
            tp2 = p4h_h

        if self.cfg.entry_mode == "market":
            self.state = "PENDING_ENTRY"
            self._pending_side = side
            self._pending_sl = sl
            self._pending_tp1 = tp1
            self._pending_tp2 = tp2
            return

        if side == "SHORT":
            disp_high = self.purge_extreme
            disp_low = m5.low
            limit_price = disp_low + 0.5 * (disp_high - disp_low)
            sl_dist = sl - limit_price
            rr1 = (limit_price - tp1) / sl_dist if sl_dist > 0.0 else 0.0
            rr2 = (limit_price - tp2) / sl_dist if sl_dist > 0.0 else 0.0
        else:
            disp_low = self.purge_extreme
            disp_high = m5.high
            limit_price = disp_high - 0.5 * (disp_high - disp_low)
            sl_dist = limit_price - sl
            rr1 = (tp1 - limit_price) / sl_dist if sl_dist > 0.0 else 0.0
            rr2 = (tp2 - limit_price) / sl_dist if sl_dist > 0.0 else 0.0

        if sl_dist <= 1e-12:
            self._clear_pending()
            return
        if not self._check_sl_bounds(sl_dist):
            self._clear_pending()
            return
        self.funnel_sl_bounds_pass += 1

        tp_dist = abs(tp1 - limit_price)
        if not self._check_bps_gates(limit_price, sl_dist, tp_dist):
            self._clear_pending()
            return
        self.funnel_bps_gates_pass += 1

        tp_mode = self.cfg.tp_mode
        if tp_mode == "static_tp1":
            effective_rr = rr1
            geom_ok = rr1 > 0.0
        elif tp_mode == "static_tp2":
            effective_rr = rr2
            geom_ok = rr2 > 0.0
        else:
            effective_rr = 0.5 * rr1 + 0.5 * rr2
            geom_ok = rr1 > 0.0 and rr2 > 0.0

        if not geom_ok or effective_rr < self.cfg.min_rr:
            self.rejected_rr_count += 1
            self._clear_pending()
            return
        self.funnel_rr_pass += 1

        self.limit_price = limit_price
        self._pending_side = side
        self._pending_sl = sl
        self._pending_tp1 = tp1
        self._pending_tp2 = tp2
        self._planned_rr = effective_rr
        self.state = "WAITING_LIMIT"
        self.funnel_limit_pended += 1

    def _process_closed_5m(self, m5: Bar, htf_levels: Optional[HTFLevels]) -> None:
        if self._prev_5m_close is None:
            tr = m5.high - m5.low
        else:
            tr = max(
                m5.high - m5.low,
                abs(m5.high - self._prev_5m_close),
                abs(m5.low - self._prev_5m_close),
            )
        self._prev_5m_close = m5.close

        if self._atr_count == 0:
            self._m5_atr = tr
            self._atr_count = 1
        elif self._atr_count < self.cfg.atr_period:
            self._atr_count += 1
            self._m5_atr = (self._m5_atr * (self._atr_count - 1) + tr) / self._atr_count
        else:
            self._m5_atr = (self._m5_atr * (self.cfg.atr_period - 1) + tr) / self.cfg.atr_period

        self.fractal_tracker.update(m5)

        # Partial M5 (gap-truncated): ATR/fractal inputs above are real
        # data, but sweep/MSS state transitions require a complete bar.
        # m1_count == 0 means unknown (directly constructed) and is
        # treated as complete.
        if 0 < m5.m1_count < 5:
            return

        if htf_levels is None or self.state in ("IN_TRADE", "WAITING_LIMIT", "PENDING_ENTRY"):
            return
        if (
            self._stale_htf_open_ts is not None
            and htf_levels.p4h_open_ts == self._stale_htf_open_ts
        ):
            # Levels from before a weekend-scale gap: no sweeps against them.
            return

        p4h_h = htf_levels.p4h_high
        p4h_l = htf_levels.p4h_low
        p4h_eq = htf_levels.p4h_eq

        sweep_bear = m5.high > p4h_h
        sweep_bull = m5.low < p4h_l

        if sweep_bear and sweep_bull:
            self._clear_pending()
            return

        if self.state == "IDLE":
            if sweep_bear:
                self.state = "SWEPT_BEAR"
                self.purge_extreme = m5.high
                self.funnel_mss_armed += 1
            elif sweep_bull:
                self.state = "SWEPT_BULL"
                self.purge_extreme = m5.low
                self.funnel_mss_armed += 1

        if self.state == "SWEPT_BEAR":
            if sweep_bull:
                self._clear_pending()
                return
            if self.purge_extreme is None or m5.high > self.purge_extreme:
                self.purge_extreme = m5.high

            rng = m5.high - m5.low
            body = abs(m5.close - m5.open)
            if (
                rng > 0
                and m5.close < m5.open
                and (body / rng) >= self.cfg.min_body_ratio
                and body >= self.cfg.min_atr_mult * self._m5_atr
                and (p4h_l <= m5.close <= p4h_h)
                and self.fractal_tracker.last_swing_low is not None
                and m5.close < self.fractal_tracker.last_swing_low
                and self._in_session(m5.ts_open)
            ):
                self._confirm_mss("SHORT", m5, p4h_h, p4h_l, p4h_eq)

        elif self.state == "SWEPT_BULL":
            if sweep_bear:
                self._clear_pending()
                return
            if self.purge_extreme is None or m5.low < self.purge_extreme:
                self.purge_extreme = m5.low

            rng = m5.high - m5.low
            body = abs(m5.close - m5.open)
            if (
                rng > 0
                and m5.close > m5.open
                and (body / rng) >= self.cfg.min_body_ratio
                and body >= self.cfg.min_atr_mult * self._m5_atr
                and (p4h_l <= m5.close <= p4h_h)
                and self.fractal_tracker.last_swing_high is not None
                and m5.close > self.fractal_tracker.last_swing_high
                and self._in_session(m5.ts_open)
            ):
                self._confirm_mss("LONG", m5, p4h_h, p4h_l, p4h_eq)


class CRT3CandleEngine(_BaseStreamingCRTEngine):
    """V2/V3.1 Pure 3-Candle CRT Engine with causal C1/C2/C3 and Synthetic M5 fractal MSS."""

    __slots__ = (
        "_c1",
        "_c2",
        "_pair_ready",
        "min_c1_range_bps",
        "rejected_c1_range_count",
        "htf_trend_filter",
        "htf_ema_period",
        "htf_ema_val",
        "rejected_htf_trend_count",
        "ema_k",
        "ltf_swing_lookback",
        "m5_aggregator",
        "_ltf_c2_extreme",
        "_manip_swing_low",
        "_manip_swing_high",
        "_mss_anchor_ts",
        "ablation_random_entry",
        "ablation_matched_entry",
        "ablation_prob",
        "_rng",
        "_ltf_highs",
        "_ltf_lows",
    )

    def __init__(
        self,
        cfg: CRTConfig,
        on_trade_close: Optional[Callable[[ClosedTradeRecord], None]] = None,
        min_c1_range_bps: Optional[float] = None,
    ) -> None:
        super().__init__(cfg, on_trade_close=on_trade_close)
        self._c1: Optional[Bar] = None
        self._c2: Optional[Bar] = None
        self._pair_ready: bool = False
        resolved_min_c1 = float(
            cfg.min_c1_range_bps if min_c1_range_bps is None else min_c1_range_bps
        )
        if resolved_min_c1 < 0.0:
            raise ValueError(
                f"Invalid min_c1_range_bps: {resolved_min_c1!r}. Must be >= 0.0."
            )
        self.min_c1_range_bps: float = resolved_min_c1
        self.rejected_c1_range_count: int = 0
        self.htf_trend_filter: bool = cfg.htf_trend_filter
        self.htf_ema_period: int = cfg.htf_ema_period
        self.ema_k: float = 2.0 / (self.htf_ema_period + 1.0)
        self.htf_ema_val: float = 0.0
        self.rejected_htf_trend_count: int = 0
        self.ltf_swing_lookback: int = cfg.ltf_swing_lookback
        self.m5_aggregator: M5Aggregator = M5Aggregator()
        self._ltf_c2_extreme: float = 0.0
        self._manip_swing_low: float = 0.0
        self._manip_swing_high: float = 0.0
        self._mss_anchor_ts: int = 0
        self.ablation_random_entry: bool = cfg.ablation_random_entry
        self.ablation_matched_entry: bool = cfg.ablation_matched_entry
        self.ablation_prob: float = cfg.ablation_prob
        self._rng = random.Random(cfg.ablation_seed) if self.ablation_random_entry else None
        self._ltf_highs: deque[float] = deque(maxlen=self.ltf_swing_lookback)
        self._ltf_lows: deque[float] = deque(maxlen=self.ltf_swing_lookback)

    def _clear_pending(self) -> None:
        super()._clear_pending()
        self._ltf_c2_extreme = 0.0
        self._manip_swing_low = 0.0
        self._manip_swing_high = 0.0
        self._mss_anchor_ts = 0

    def _close_portion(self, exit_price: float, close_qty: float, reason: str, exit_ts: int) -> None:
        super()._close_portion(exit_price, close_qty, reason, exit_ts)
        self._ltf_c2_extreme = 0.0
        self._manip_swing_low = 0.0
        self._manip_swing_high = 0.0
        self._mss_anchor_ts = 0

    def _feed_m5(self, m1_bar: Bar) -> tuple[SyntheticM5Bar, ...]:
        ts = m1_bar.ts_open
        return self.m5_aggregator.update(
            ts,
            m1_bar.open,
            m1_bar.high,
            m1_bar.low,
            m1_bar.close,
            m1_bar.volume,
            _floor_m5_bucket(ts),
            _is_m5_last_minute(ts),
        )

    def summary(self) -> SummaryDict:
        res = super().summary()
        res["Rejected_C1_Range"] = self.rejected_c1_range_count
        res["Rejected_HTF_Trend"] = self.rejected_htf_trend_count
        return res

    def step(
        self,
        m1_bar: Bar | AggregatorStepResult,
        step_res: Optional[AggregatorStepResult | Bar] = None,
    ) -> None:
        if isinstance(m1_bar, AggregatorStepResult):
            step_res, m1_bar = m1_bar, step_res
        if step_res is None or m1_bar is None:
            return
        if step_res.bar_skipped:
            return

        # Unmatched ablation replaces baseline entry logic with random
        # timing; matched ablation runs the baseline flows untouched and
        # only flips direction at the entry point.
        is_ablation = self.ablation_random_entry and not self.ablation_matched_entry
        is_ltf_mss = self.cfg.entry_mode == "ltf_mss" and not is_ablation
        if step_res.closed_4h is not None:
            self.funnel_4h_closes += 1

        if step_res.large_gap:
            # Weekend-scale break: no C1/C2 pair may bridge the gap. The
            # pre-gap closed 4h emitted in this step is discarded for
            # pairing; two fresh consecutive post-gap closes are required.
            # Pending/waiting state clears; an open trade is untouched.
            self._c1 = None
            self._c2 = None
            self._pair_ready = False
            if self.state != "IN_TRADE":
                self._clear_pending()
            self.m5_aggregator.reset()
            self._ltf_highs.clear()
            self._ltf_lows.clear()
        elif step_res.closed_4h is not None:
            self._c1, self._c2 = self._c2, step_res.closed_4h
            # Pair only consecutive 4h buckets (3-5h start spacing across
            # DST transitions); a missing bucket breaks the pair.
            self._pair_ready = (
                self._c1 is not None
                and self._c2 is not None
                and 0 < self._c2.ts_open - self._c1.ts_open <= 5 * 3600
            )

        if step_res.new_4h_opened:
            if step_res.closed_4h is not None:
                c_close = step_res.closed_4h.close
                if self.htf_ema_val == 0.0:
                    self.htf_ema_val = c_close
                else:
                    self.htf_ema_val = (c_close * self.ema_k) + (
                        self.htf_ema_val * (1.0 - self.ema_k)
                    )
            if self.state in ("WAITING_LIMIT", "WAITING_LTF_MSS", "PENDING_LTF_OPEN"):
                self._clear_pending()
            if self._pair_ready:
                self._pair_ready = False
                if self.state != "IN_TRADE":
                    self._evaluate_c1_c2(m1_bar)
                    if self.state == "IN_TRADE":
                        # c3_open fill at the bar open: full resolution.
                        self._resolve_entry_bar(m1_bar, fill_at_open=True)
                        if is_ltf_mss:
                            self._feed_m5(m1_bar)
                        if is_ablation:
                            self._ltf_highs.append(m1_bar.high)
                            self._ltf_lows.append(m1_bar.low)
                        return
                    if self.state == "WAITING_LIMIT":
                        self._check_waiting_limit(m1_bar)
                        return

        # Priority 1: Active position exit (SL strictly before TP)
        if self.state == "IN_TRADE":
            self._resolve_m1(m1_bar)
            if is_ltf_mss:
                self._feed_m5(m1_bar)
            if is_ablation:
                self._ltf_highs.append(m1_bar.high)
                self._ltf_lows.append(m1_bar.low)
            return

        # Priority 2: Pending entry execution at next M1 bar open
        if self.state == "PENDING_LTF_OPEN":
            self._process_pending_ltf_open(m1_bar)
            if is_ltf_mss:
                self._feed_m5(m1_bar)
            if is_ablation:
                self._ltf_highs.append(m1_bar.high)
                self._ltf_lows.append(m1_bar.low)
            return

        if self.state == "WAITING_LIMIT":
            self._check_waiting_limit(m1_bar)
            return

        # Priority 3: WAITING_LTF_MSS invalidation strictly before M5 fractal MSS trigger
        if self.state == "WAITING_LTF_MSS":
            self._process_waiting_ltf_mss(m1_bar)
            return

        # Keep M5 ring buffer warm continuously across 4H boundaries when IDLE
        if is_ltf_mss:
            self._feed_m5(m1_bar)

        if is_ablation:
            self._ltf_highs.append(m1_bar.high)
            self._ltf_lows.append(m1_bar.low)
            if step_res.closed_5m is not None:
                self._process_random_ablation_5m(step_res.closed_5m)

    update = step
    on_bar = step

    def _matched_flip(
        self, side: str, entry_ref: float, sl: float, tp1: float, tp2: float
    ) -> tuple[str, float, float, float]:
        """Matched-null direction randomization at a baseline entry point.

        No-op outside matched ablation. With p=0.5 (seeded RNG) the
        direction flips and SL/TP geometry mirrors around the entry
        reference, preserving sl/tp1/tp2 distances exactly, so the null
        trade has identical entry timestamp/price, risk distance, and
        target distances as the baseline trade it replaces.
        """
        if not self.ablation_matched_entry or self._rng is None:
            return side, sl, tp1, tp2
        if self._rng.random() >= 0.5:
            return side, sl, tp1, tp2
        sl_dist = abs(entry_ref - sl)
        tp1_dist = abs(tp1 - entry_ref)
        tp2_dist = abs(tp2 - entry_ref)
        if side == "LONG":
            return "SHORT", entry_ref + sl_dist, entry_ref - tp1_dist, entry_ref - tp2_dist
        return "LONG", entry_ref - sl_dist, entry_ref + tp1_dist, entry_ref + tp2_dist

    def _evaluate_c1_c2(self, m1_bar: Bar) -> None:
        if self.ablation_random_entry and not self.ablation_matched_entry:
            return
        c1 = self._c1
        c2 = self._c2
        if c1 is None or c2 is None:
            return

        # 1. Flat / Corrupt Bar Guard FIRST (silent return, do NOT increment rejected_c1_range)
        if c1.open <= 0.0 or c1.high <= c1.low or c2.open <= 0.0 or c2.high <= c2.low:
            return
        self.funnel_pairs_evaluated += 1

        # 2. Valid CRT Sweep Geometry SECOND (must pass BEFORE C1 range check)
        c1_high = c1.high
        c1_low = c1.low
        swept_high = c2.high > c1_high
        swept_low = c2.low < c1_low
        closed_inside = c1_low < c2.close < c1_high
        if not ((swept_high ^ swept_low) and closed_inside):
            return
        self.funnel_sweep_geometry_pass += 1

        # 3. C1 Range Filter THIRD (now tallies ONLY true CRT sweeps failing range floor)
        c1_range_bps = ((c1_high - c1_low) / c1.open) * 10000.0
        if c1_range_bps < self.min_c1_range_bps:
            self.rejected_c1_range_count += 1
            return
        self.funnel_c1_range_pass += 1

        c1_eq = (c1_high + c1_low) * 0.5

        # 4. HTF Trend Filter FOURTH
        if self.htf_trend_filter and self.htf_ema_val > 0.0:
            if (swept_high and c2.close >= self.htf_ema_val) or (
                swept_low and c2.close <= self.htf_ema_val
            ):
                self.rejected_htf_trend_count += 1
                return
        self.funnel_htf_pass += 1

        if self.cfg.entry_mode == "ltf_mss":
            # Anchor fractals strictly to the active C3 manipulation structure (cannot trigger in 1st C3 M5 bar)
            self.m5_aggregator.clear_fractals()
            self._mss_anchor_ts = _floor_m5_bucket(m1_bar.ts_open)
            self._manip_swing_low = m1_bar.low
            self._manip_swing_high = m1_bar.high
            if swept_low:
                self._pending_side = "LONG"
                self._ltf_c2_extreme = c2.low
                self._pending_tp2 = c1_high
            else:
                self._pending_side = "SHORT"
                self._ltf_c2_extreme = c2.high
                self._pending_tp2 = c1_low
            self._pending_tp1 = c1_eq
            self._pending_sl = 0.0
            self._planned_rr = 0.0
            self.limit_price = 0.0
            self.state = "WAITING_LTF_MSS"
            self.funnel_mss_armed += 1
            return

        if self.cfg.entry_mode == "c3_open" and not self._in_session(m1_bar.ts_open):
            return
        if self.cfg.entry_mode == "c3_open":
            self.funnel_session_pass += 1

        if swept_high:
            side = "SHORT"
            sl = c2.high + self.cfg.sl_buffer_pts
            tp1 = c1_eq
            tp2 = c1_low
            oez = c2.high - (c2.high - c1_high) * 0.5
        else:
            side = "LONG"
            sl = c2.low - self.cfg.sl_buffer_pts
            tp1 = c1_eq
            tp2 = c1_high
            oez = c2.low + (c1_low - c2.low) * 0.5

        entry_ref = m1_bar.open if self.cfg.entry_mode == "c3_open" else oez
        sl_dist = abs(entry_ref - sl)
        if sl_dist <= 1e-12:
            return
        if not self._check_sl_bounds(sl_dist):
            return
        self.funnel_sl_bounds_pass += 1

        tp_dist = abs(tp1 - entry_ref)
        if not self._check_bps_gates(entry_ref, sl_dist, tp_dist):
            return
        self.funnel_bps_gates_pass += 1

        geom_ok = (sl < entry_ref < tp1 < tp2) if side == "LONG" else (sl > entry_ref > tp1 > tp2)
        if not geom_ok:
            if (side == "LONG" and entry_ref >= tp1) or (side == "SHORT" and entry_ref <= tp1):
                self.rejected_rr_count += 1
            return

        rr_tp1 = abs(tp1 - entry_ref) / sl_dist
        if rr_tp1 < self.cfg.min_rr:
            self.rejected_rr_count += 1
            return
        self.funnel_rr_pass += 1

        if self.cfg.entry_mode == "c3_open":
            side, sl, tp1, tp2 = self._matched_flip(side, entry_ref, sl, tp1, tp2)
            self._open_trade(side, entry_ref, sl, tp1, tp2, sl_dist, rr_tp1, m1_bar.ts_open)
            return

        self.limit_price = oez
        self._pending_side = side
        self._pending_sl = sl
        self._pending_tp1 = tp1
        self._pending_tp2 = tp2
        self._planned_rr = rr_tp1
        self.state = "WAITING_LIMIT"
        self.funnel_limit_pended += 1

    def _process_waiting_ltf_mss(self, m1_bar: Bar) -> None:
        side = self._pending_side
        if side is None:
            self._clear_pending()
            self._feed_m5(m1_bar)
            return

        # 1. Pessimistic 4H C2 Invalidation FIRST (before M5 MSS check)
        if side == "LONG":
            if m1_bar.low <= self._ltf_c2_extreme:
                self._clear_pending()
                self._feed_m5(m1_bar)
                return
        else:
            if m1_bar.high >= self._ltf_c2_extreme:
                self._clear_pending()
                self._feed_m5(m1_bar)
                return

        # 2. Track local manipulation swing extreme across M1 bars in WAITING_LTF_MSS
        if m1_bar.low < self._manip_swing_low:
            self._manip_swing_low = m1_bar.low
        if m1_bar.high > self._manip_swing_high:
            self._manip_swing_high = m1_bar.high

        # 3. Feed Synthetic M5 Aggregator and check 3-bar M5 Fractal MSS ONLY
        # on M5 close. A gap rollover can close two bars on one M1 bar;
        # evaluate each in chronological order. Partial closes (gap-
        # truncated, 0 < m1_count < 5) never trigger.
        for closed_m5 in self._feed_m5(m1_bar):
            if closed_m5.bucket_ts < self._mss_anchor_ts:
                continue
            if 0 < closed_m5.m1_count < 5:
                continue
            if side == "LONG":
                f_high = self.m5_aggregator.last_fractal_high
                f_ts = self.m5_aggregator.last_fractal_high_ts
                if (
                    f_high is not None
                    and f_ts is not None
                    and f_ts >= self._mss_anchor_ts
                    and closed_m5.close > f_high
                    and self._in_session(closed_m5.bucket_ts)
                ):
                    self._pending_sl = self._manip_swing_low - self.cfg.sl_buffer_pts
                    self.state = "PENDING_LTF_OPEN"
                    self.funnel_mss_confirmed += 1
                    return
            else:
                f_low = self.m5_aggregator.last_fractal_low
                f_ts = self.m5_aggregator.last_fractal_low_ts
                if (
                    f_low is not None
                    and f_ts is not None
                    and f_ts >= self._mss_anchor_ts
                    and closed_m5.close < f_low
                    and self._in_session(closed_m5.bucket_ts)
                ):
                    self._pending_sl = self._manip_swing_high + self.cfg.sl_buffer_pts
                    self.state = "PENDING_LTF_OPEN"
                    self.funnel_mss_confirmed += 1
                    return

    def _process_random_ablation_5m(self, m5: Bar) -> None:
        rng = self._rng
        c1 = self._c1
        if rng is None or c1 is None or c1.high <= c1.low:
            return
        if len(self._ltf_highs) < self.ltf_swing_lookback:
            return
        if not self._in_session(m5.ts_open):
            return
        self.funnel_session_pass += 1

        if self.htf_trend_filter:
            if self.htf_ema_val <= 0.0:
                return
            if m5.close > self.htf_ema_val:
                side = "LONG"
            elif m5.close < self.htf_ema_val:
                side = "SHORT"
            else:
                return
        else:
            side = "LONG" if rng.random() < 0.5 else "SHORT"

        if rng.random() >= self.ablation_prob:
            return

        c1_eq = (c1.high + c1.low) * 0.5
        if side == "LONG":
            sw_low = min(self._ltf_lows)
            sl = sw_low - self.cfg.sl_buffer_pts
            tp1 = c1_eq
            tp2 = c1.high
        else:
            sw_high = max(self._ltf_highs)
            sl = sw_high + self.cfg.sl_buffer_pts
            tp1 = c1_eq
            tp2 = c1.low

        self._pending_side = side
        self._pending_sl = sl
        self._pending_tp1 = tp1
        self._pending_tp2 = tp2
        self._ltf_c2_extreme = 0.0
        self.state = "PENDING_LTF_OPEN"

    def _process_pending_ltf_open(self, m1_bar: Bar) -> None:
        side = self._pending_side
        if side is None:
            self._clear_pending()
            return

        if not self._in_session(m1_bar.ts_open):
            self._clear_pending()
            return
        self.funnel_session_pass += 1

        entry = m1_bar.open
        sl = self._pending_sl
        tp1 = self._pending_tp1
        tp2 = self._pending_tp2

        # 1. Pessimistic Open Invalidation BEFORE Fill
        if side == "LONG":
            if entry <= sl or (
                not (self.ablation_random_entry and not self.ablation_matched_entry)
                and entry <= self._ltf_c2_extreme
            ):
                self._clear_pending()
                return
        else:
            if entry >= sl or (
                not (self.ablation_random_entry and not self.ablation_matched_entry)
                and entry >= self._ltf_c2_extreme
            ):
                self._clear_pending()
                return

        # 2. Geometry, SL Bounds, & Hard TP1 R:R Gate
        sl_dist = abs(entry - sl)
        if sl_dist <= 1e-12:
            self._clear_pending()
            return
        if not self._check_sl_bounds(sl_dist):
            self._clear_pending()
            return
        self.funnel_sl_bounds_pass += 1

        tp_dist = abs(tp1 - entry)
        if not self._check_bps_gates(entry, sl_dist, tp_dist):
            self._clear_pending()
            return
        self.funnel_bps_gates_pass += 1

        geom_ok = (sl < entry < tp1 < tp2) if side == "LONG" else (sl > entry > tp1 > tp2)
        if not geom_ok:
            self._clear_pending()
            return

        rr_tp1 = abs(tp1 - entry) / sl_dist
        if rr_tp1 < self.cfg.min_rr:
            self.rejected_rr_count += 1
            self._clear_pending()
            return
        self.funnel_rr_pass += 1

        # 3. Fill at the bar open: the position is live for the whole
        # bar, so full SL-before-TP entry-bar resolution applies. The
        # matched flip is decided here, at the actual fill, mirrored
        # around the entry open with baseline distances preserved.
        side, sl, tp1, tp2 = self._matched_flip(side, entry, sl, tp1, tp2)
        if self._open_trade(side, entry, sl, tp1, tp2, sl_dist, rr_tp1, m1_bar.ts_open):
            self._resolve_entry_bar(m1_bar, fill_at_open=True)

    def _check_waiting_limit(self, m1_bar: Bar) -> None:
        side = self._pending_side
        if side is None:
            self._clear_pending()
            return

        if side == "SHORT":
            limit_touched = m1_bar.high >= self.limit_price
            sl_touched = m1_bar.high >= self._pending_sl
        else:
            limit_touched = m1_bar.low <= self.limit_price
            sl_touched = m1_bar.low <= self._pending_sl

        if not limit_touched:
            # SL breached without a limit fill: setup invalidated.
            if sl_touched:
                self._clear_pending()
            return

        if not self._in_session(m1_bar.ts_open):
            return
        self.funnel_session_pass += 1

        # Fill at exact OEZ price; SL-only evaluation on the fill bar
        # (fill-then-stop if the bar touched both limit and stop, TP
        # never credited on the fill bar).
        sl_dist = abs(self.limit_price - self._pending_sl)
        if sl_dist <= 1e-12:
            self._clear_pending()
            return

        tp_dist = abs(self._pending_tp1 - self.limit_price)
        if not self._check_bps_gates(self.limit_price, sl_dist, tp_dist):
            self._clear_pending()
            return

        # Matched flip at the limit fill itself: pending levels stay
        # baseline, so the fill bar/price are exactly the baseline
        # fill; only the opened direction/geometry mirrors.
        side, sl, tp1, tp2 = self._matched_flip(
            side, self.limit_price, self._pending_sl, self._pending_tp1, self._pending_tp2
        )
        if self._open_trade(
            side,
            self.limit_price,
            sl,
            tp1,
            tp2,
            sl_dist,
            self._planned_rr,
            m1_bar.ts_open,
        ):
            self.funnel_limit_filled += 1
            self._resolve_entry_bar(m1_bar, fill_at_open=False)


class CRTHTFEngine(_BaseStreamingCRTEngine):
    """V3.0 HTF model (spec sections 9+11): H1 CRT trigger inside
    4H/Daily bias + external-pool POE, FVG limit entry, pool-anchored
    stop/target, london_ny session primary.

    Gate stack, each rejection counted: G1 session (entry/fill-time,
    pending expires at window end, no fills in last 15 min), G2 HTF
    bias/depth, G3 external-pool sweep + displacement, G3b FVG
    interaction, G4 friction floors + SL-too-wide cap + RR vs pool
    target. Every gate has a --v3-no-* ablation toggle; v3_raw_stop
    swaps the anchored stop for the raw C2 extreme on identical
    triggers. Matched ablation flips direction at the limit fill with
    mirrored geometry (fill bar/price identical to baseline).

    Simplifications vs spec (documented deviations):
    - A setup evaluated outside a session window pends only if the
      next window starts within 2h; expiry is that window's end.
    - Displacement is judged on the C2 H1 candle itself (body >= 0.6
      of range and >= 0.5 x ATR(M15)); no separate M15/MSS leg.
    - Entry FVG must be unmitigated H1/H4, formed within 4h before
      the trigger, between sweep extreme and C2 close.
    - TP1 = H4 EQ when strictly between entry and TP2, else the
      entry->TP2 midpoint. TP2 synthetic 2.5R when no external pool
      within 3x stop distance (pool_kind suffixed "+SYNTH_TP2").
    - Time stop is a flat v3_time_stop_hours from entry (default 8h),
      checked at bar open, only before TP1 is taken.
    """

    __slots__ = (
        "mtf",
        "liquidity",
        "bias_tracker",
        "_prev_h1",
        "_rng",
        "rejected_v3_session_count",
        "rejected_v3_bias_count",
        "rejected_v3_htf_range_count",
        "rejected_v3_poe_count",
        "rejected_v3_displacement_count",
        "rejected_v3_no_fvg_count",
        "rejected_v3_friction_count",
        "rejected_v3_sl_too_wide_count",
        "_pend_expiry_ts",
        "_pend_ts",
        "_pend_target_pool",
        "_pend_sweep_extreme",
        "_pend_meta",
    )

    def __init__(
        self,
        cfg: CRTConfig,
        on_trade_close: Optional[Callable[[ClosedTradeRecord], None]] = None,
    ) -> None:
        super().__init__(cfg, on_trade_close=on_trade_close)
        self.mtf = MultiTimeframeAggregator()
        self.liquidity = LiquidityMap()
        self.bias_tracker = HTFBias()
        self._prev_h1: Optional[Bar] = None
        self._rng = (
            random.Random(cfg.ablation_seed) if cfg.ablation_matched_entry else None
        )
        self.rejected_v3_session_count = 0
        self.rejected_v3_bias_count = 0
        self.rejected_v3_htf_range_count = 0
        self.rejected_v3_poe_count = 0
        self.rejected_v3_displacement_count = 0
        self.rejected_v3_no_fvg_count = 0
        self.rejected_v3_friction_count = 0
        self.rejected_v3_sl_too_wide_count = 0
        self._pend_expiry_ts = 0
        self._pend_ts = 0
        self._pend_target_pool = 0.0
        self._pend_sweep_extreme = 0.0
        self._pend_meta: tuple = (0.0, 0.0, "", 0.0, 0)

    def _clear_pending(self) -> None:
        super()._clear_pending()
        self._pend_expiry_ts = 0
        self._pend_target_pool = 0.0
        self._pend_sweep_extreme = 0.0

    def summary(self) -> SummaryDict:
        res = super().summary()
        res["Rejected_V3_Session"] = self.rejected_v3_session_count
        res["Rejected_V3_Bias"] = self.rejected_v3_bias_count
        res["Rejected_V3_HTF_Range"] = self.rejected_v3_htf_range_count
        res["Rejected_V3_POE"] = self.rejected_v3_poe_count
        res["Rejected_V3_Displacement"] = self.rejected_v3_displacement_count
        res["Rejected_V3_No_FVG"] = self.rejected_v3_no_fvg_count
        res["Rejected_V3_Friction_Floors"] = self.rejected_v3_friction_count
        res["Rejected_V3_SL_Too_Wide"] = self.rejected_v3_sl_too_wide_count
        return res

    # -- session helpers ---------------------------------------------------

    def _session_ok_for_pend(self, ts: int) -> tuple[bool, int]:
        """(may pend, expiry_ts). G1: in window, or next window <=2h."""
        if self.cfg.v3_no_killzone or self.cfg.session_filter == "all":
            return True, ts + 12 * 3600
        in_sess, to_end, to_start = self._session_window(ts)
        if in_sess:
            return True, ts + to_end * 60
        if to_start <= 120:
            # Expiry = end of the upcoming window (approx via re-check).
            start_ts = ts + to_start * 60
            _, win_len, _ = self._session_window(start_ts + 60)
            return True, start_ts + (win_len + 1) * 60
        return False, 0

    def _session_ok_for_fill(self, ts: int) -> bool:
        if self.cfg.v3_no_killzone or self.cfg.session_filter == "all":
            return True
        in_sess, to_end, _ = self._session_window(ts)
        return in_sess and to_end > 15

    # -- main step -----------------------------------------------------------

    def step(
        self,
        m1_bar: Bar | AggregatorStepResult,
        step_res: Optional[AggregatorStepResult | Bar] = None,
    ) -> None:
        if isinstance(m1_bar, AggregatorStepResult):
            step_res, m1_bar = m1_bar, step_res
        if step_res is None or m1_bar is None or step_res.bar_skipped:
            return

        tf = self.mtf.step(m1_bar)
        self.liquidity.step_session(m1_bar)
        if tf.closed_h4 is not None:
            self.funnel_4h_closes += 1
            self.bias_tracker.on_h4_close(tf.closed_h4, self.mtf)
            self.liquidity.update_from_aggregator(self.mtf, m1_bar.ts_open)
        if tf.closed_daily is not None:
            self.liquidity.update_from_aggregator(self.mtf, m1_bar.ts_open)

        if tf.large_gap:
            self._prev_h1 = None
            if self.state != "IN_TRADE":
                self._clear_pending()
        closed_h1 = None if tf.large_gap else tf.closed_h1

        if self.state == "IN_TRADE":
            # Time stop at bar open (before TP1 only): the AMD
            # distribution that has not happened is a failed hypothesis.
            if (
                not self._tp1_taken
                and m1_bar.ts_open - self._entry_ts
                >= self.cfg.v3_time_stop_hours * 3600
            ):
                self._close_portion(
                    m1_bar.open, self._remaining_qty, "TIME", m1_bar.ts_open
                )
            else:
                self._resolve_m1(m1_bar)
        elif self.state == "WAITING_LIMIT":
            self._check_waiting_limit(m1_bar)

        if closed_h1 is not None:
            c1, c2 = self._prev_h1, closed_h1
            self._prev_h1 = closed_h1
            if (
                c1 is not None
                and self.state == "IDLE"
                and closed_h1.ts_open - c1.ts_open == 3600
            ):
                self._evaluate_trigger(c1, c2, m1_bar.ts_open)

    update = step
    on_bar = step

    # -- trigger evaluation --------------------------------------------------

    def _evaluate_trigger(self, c1: Bar, c2: Bar, ts: int) -> None:
        cfg = self.cfg
        if c1.open <= 0.0 or c1.high <= c1.low or c2.open <= 0.0 or c2.high <= c2.low:
            return
        self.funnel_pairs_evaluated += 1
        swept_high = c2.high > c1.high
        swept_low = c2.low < c1.low
        if not ((swept_high ^ swept_low) and c1.low < c2.close < c1.high):
            return
        self.funnel_sweep_geometry_pass += 1
        c1_range_bps = (c1.high - c1.low) / c1.open * 10000.0
        if c1_range_bps < cfg.min_c1_range_bps:
            return
        self.funnel_c1_range_pass += 1

        direction = 1 if swept_low else -1  # long after low sweep
        side = "LONG" if direction > 0 else "SHORT"
        extreme = c2.low if direction > 0 else c2.high
        ref = c2.close

        # G2: HTF bias / premium-discount depth.
        snap = self.bias_tracker.compute(self.mtf, ref)
        if not cfg.v3_no_bias:
            if not snap.valid:
                self.rejected_v3_htf_range_count += 1
                return
            if direction > 0 and not (snap.depth <= 0.5 and snap.bias >= 0.0):
                self.rejected_v3_bias_count += 1
                return
            if direction < 0 and not (snap.depth >= 0.5 and snap.bias <= 0.0):
                self.rejected_v3_bias_count += 1
                return
        self.funnel_htf_pass += 1

        # G3: external-pool sweep + location + displacement.
        atr_h1 = self.mtf.h1.atr
        atr_m15 = self.mtf.m15.atr
        pool = None
        pool_kind = "NONE"
        sweep_depth_bps = 0.0
        if not cfg.v3_no_poe:
            min_depth = max(
                cfg.v3_sweep_min_bps,
                0.1 * atr_h1 / ref * 10000.0 if atr_h1 > 0.0 else 0.0,
            )
            found = self.liquidity.swept_pool_for(
                direction, extreme, ref, min_depth
            )
            if found is None:
                self.rejected_v3_poe_count += 1
                return
            pool, sweep_depth_bps = found
            pool_kind = pool.name
            if snap.valid:
                pool_depth = (pool.price - snap.range_low) / (
                    snap.range_high - snap.range_low
                )
                if (direction > 0 and pool_depth > 0.5) or (
                    direction < 0 and pool_depth < 0.5
                ):
                    self.rejected_v3_poe_count += 1
                    return
            body = abs(c2.close - c2.open)
            rng = c2.high - c2.low
            if body < 0.6 * rng or (atr_m15 > 0.0 and body < 0.5 * atr_m15):
                self.rejected_v3_displacement_count += 1
                return

        # Stop: pool-anchored + buffer, or raw C2 extreme (ablation).
        buffer = max(0.0003 * ref, 0.15 * atr_m15)
        if cfg.v3_raw_stop:
            sl = extreme
        elif pool is not None:
            anchor = min(extreme, pool.price) if direction > 0 else max(
                extreme, pool.price
            )
            sl = anchor - buffer if direction > 0 else anchor + buffer
        else:
            sl = extreme - buffer if direction > 0 else extreme + buffer
        sl += cfg.sl_buffer_pts * (-direction)

        # G3b: FVG limit entry.
        fvg_tf = 0
        if cfg.v3_no_fvg:
            # Ablation entry: retrace to the swept C1 edge.
            entry = c1.low if direction > 0 else c1.high
            if (direction > 0 and not (sl < entry < ref)) or (
                direction < 0 and not (sl > entry > ref)
            ):
                entry = ref
        else:
            entry = 0.0
            best_ts = -1
            for state in (self.mtf.h1, self.mtf.h4):
                for fvg in state.fvgs:
                    if fvg.direction != direction or fvg.mitigated or fvg.invalidated:
                        continue
                    if fvg.ts_formed < c2.ts_open - 4 * 3600:
                        continue
                    if direction > 0:
                        if not (extreme < fvg.bottom and fvg.top < ref):
                            continue
                        cand = fvg.top if cfg.v3_fvg_entry == "edge" else fvg.ce
                    else:
                        if not (extreme > fvg.top and fvg.bottom > ref):
                            continue
                        cand = fvg.bottom if cfg.v3_fvg_entry == "edge" else fvg.ce
                    if fvg.ts_formed > best_ts:
                        best_ts = fvg.ts_formed
                        entry = cand
                        fvg_tf = fvg.tf
            if entry <= 0.0:
                self.rejected_v3_no_fvg_count += 1
                return

        sl_dist = abs(entry - sl)
        if sl_dist <= 1e-12:
            return
        if not self._check_sl_bounds(sl_dist):
            return
        self.funnel_sl_bounds_pass += 1

        # Targets: TP2 opposing external pool, TP1 internal EQ/midpoint.
        target_pool = self.liquidity.nearest_external(direction, entry)
        tp2 = 0.0
        target_price = 0.0
        if target_pool is not None and abs(target_pool.price - entry) <= 3.0 * sl_dist:
            tp2 = target_pool.price
            target_price = target_pool.price
        else:
            tp2 = entry + direction * 2.5 * sl_dist
            pool_kind += "+SYNTH_TP2"
        eq = snap.eq if snap.valid else 0.0
        if (direction > 0 and entry < eq < tp2) or (
            direction < 0 and entry > eq > tp2
        ):
            tp1 = eq
        else:
            tp1 = entry + (tp2 - entry) * 0.5
        if not (
            (sl < entry < tp1 < tp2) if direction > 0 else (sl > entry > tp1 > tp2)
        ):
            self.rejected_rr_count += 1
            return

        # G4: friction floors + wide-stop cap + RR vs pool target.
        sl_bps = sl_dist / entry * 10000.0
        tp1_bps = abs(tp1 - entry) / entry * 10000.0
        atr_bps = atr_h1 / entry * 10000.0 if atr_h1 > 0.0 else 0.0
        if sl_bps > max(90.0, 2.0 * atr_bps):
            self.rejected_v3_sl_too_wide_count += 1
            return
        if not cfg.v3_no_friction_floors and (
            sl_bps < cfg.v3_sl_floor_bps or tp1_bps < cfg.v3_tp1_floor_bps
        ):
            self.rejected_v3_friction_count += 1
            return
        if not self._check_bps_gates(entry, sl_dist, abs(tp1 - entry)):
            return
        self.funnel_bps_gates_pass += 1
        rr_tp2 = abs(tp2 - entry) / sl_dist
        if rr_tp2 < cfg.min_rr:
            self.rejected_rr_count += 1
            return
        self.funnel_rr_pass += 1

        # G1: session pend gate.
        may_pend, expiry = self._session_ok_for_pend(ts)
        if not may_pend:
            self.rejected_v3_session_count += 1
            return
        self.funnel_session_pass += 1

        self.limit_price = entry
        self._pending_side = side
        self._pending_sl = sl
        self._pending_tp1 = tp1
        self._pending_tp2 = tp2
        self._planned_rr = rr_tp2
        self._pend_expiry_ts = expiry
        self._pend_ts = ts
        self._pend_target_pool = target_price
        self._pend_sweep_extreme = extreme
        self._pend_meta = (snap.depth, snap.bias, pool_kind, sweep_depth_bps, fvg_tf)
        self.state = "WAITING_LIMIT"
        self.funnel_limit_pended += 1

    # -- pending limit lifecycle ----------------------------------------------

    def _matched_flip(
        self, side: str, entry_ref: float, sl: float, tp1: float, tp2: float
    ) -> tuple[str, float, float, float]:
        if self._rng is None or self._rng.random() >= 0.5:
            return side, sl, tp1, tp2
        sl_dist = abs(entry_ref - sl)
        tp1_dist = abs(tp1 - entry_ref)
        tp2_dist = abs(tp2 - entry_ref)
        if side == "LONG":
            return "SHORT", entry_ref + sl_dist, entry_ref - tp1_dist, entry_ref - tp2_dist
        return "LONG", entry_ref - sl_dist, entry_ref + tp1_dist, entry_ref + tp2_dist

    def _check_waiting_limit(self, m1_bar: Bar) -> None:
        side = self._pending_side
        if side is None:
            self._clear_pending()
            return
        if m1_bar.ts_open <= self._pend_ts:
            return  # fill checks start the bar after evaluation
        long = side == "LONG"
        # Cancellation: expiry, target pool swept pre-fill, sweep
        # extreme breached (manipulation failed) -- all before fill.
        if m1_bar.ts_open > self._pend_expiry_ts:
            self._clear_pending()
            return
        if self._pend_target_pool > 0.0 and (
            (long and m1_bar.high >= self._pend_target_pool)
            or (not long and m1_bar.low <= self._pend_target_pool)
        ):
            self._clear_pending()
            return
        if (long and m1_bar.low <= self._pend_sweep_extreme) or (
            not long and m1_bar.high >= self._pend_sweep_extreme
        ):
            # Limit sits between extreme and price, so a breach bar
            # touched the limit first intrabar: fill-then-invalidate
            # is handled by the fill path below when limit touched.
            limit_touched = (
                m1_bar.low <= self.limit_price
                if long
                else m1_bar.high >= self.limit_price
            )
            if not limit_touched:
                self._clear_pending()
                return
        limit_touched = (
            m1_bar.low <= self.limit_price
            if long
            else m1_bar.high >= self.limit_price
        )
        if not limit_touched:
            return
        if not self._session_ok_for_fill(m1_bar.ts_open):
            return  # touched outside killzone: no fill, keep waiting
        sl_dist = abs(self.limit_price - self._pending_sl)
        if sl_dist <= 1e-12:
            self._clear_pending()
            return
        if not self._check_bps_gates(
            self.limit_price, sl_dist, abs(self._pending_tp1 - self.limit_price)
        ):
            self._clear_pending()
            return
        depth, bias, pool_kind, sweep_depth, fvg_tf = self._pend_meta
        side2, sl, tp1, tp2 = self._matched_flip(
            side, self.limit_price, self._pending_sl,
            self._pending_tp1, self._pending_tp2,
        )
        if self._open_trade(
            side2, self.limit_price, sl, tp1, tp2, sl_dist,
            self._planned_rr, m1_bar.ts_open,
        ):
            self.funnel_limit_filled += 1
            self._meta_htf_depth = depth
            self._meta_bias_score = bias
            self._meta_pool_kind = pool_kind
            self._meta_sweep_depth_bps = sweep_depth
            self._meta_fvg_tf = fvg_tf
            self._pend_expiry_ts = 0
            self._pend_target_pool = 0.0
            self._pend_sweep_extreme = 0.0
            self._resolve_entry_bar(m1_bar, fill_at_open=False)



def create_crt_engine(
    cfg: CRTConfig,
    on_trade_close: Optional[Callable[[ClosedTradeRecord], None]] = None,
) -> _BaseStreamingCRTEngine:
    if cfg.crt_model == "v2_3candle":
        return CRT3CandleEngine(cfg, on_trade_close=on_trade_close)
    if cfg.crt_model == "v3_htf":
        return CRTHTFEngine(cfg, on_trade_close=on_trade_close)
    return StreamingCRTState(cfg, on_trade_close=on_trade_close)
