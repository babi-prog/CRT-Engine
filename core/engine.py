from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

from core.aggregator import AggregatorStepResult, Bar, HTFLevels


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
    entry_mode: str = "market"

    def __post_init__(self) -> None:
        if self.session_filter not in ("all", "ny", "london_ny"):
            raise ValueError(
                f"Invalid session_filter: {self.session_filter!r}. Must be 'all', 'ny', or 'london_ny'."
            )
        if self.entry_mode not in ("market", "retrace_50"):
            raise ValueError(
                f"Invalid entry_mode: {self.entry_mode!r}. Must be 'market' or 'retrace_50'."
            )
        if self.zero_friction:
            self.fee_bps_per_side = 0.0
            self.slippage_bps_per_side = 0.0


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
    r_multiple: float
    planned_rr: float = 0.0
    tp1_hit: bool = False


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

    def update(self, bar: Bar) -> tuple[Optional[float], Optional[float]]:
        self._dq.append(bar)
        confirmed_high: Optional[float] = None
        confirmed_low: Optional[float] = None
        if len(self._dq) == self.fractal_bars:
            c = self._dq[self._center_idx]
            if all(c.high > b.high for i, b in enumerate(self._dq) if i != self._center_idx):
                self.last_swing_high = c.high
                confirmed_high = c.high
            if all(c.low < b.low for i, b in enumerate(self._dq) if i != self._center_idx):
                self.last_swing_low = c.low
                confirmed_low = c.low
        return confirmed_high, confirmed_low


class StreamingCRTState:
    __slots__ = (
        "cfg",
        "on_trade_close",
        "state",
        "purge_extreme",
        "limit_price",
        "rejected_rr_count",
        "fractal_tracker",
        "_m5_atr",
        "_atr_count",
        "_prev_5m_close",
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
        "_trades_count",
        "_wins_count",
        "_gross_pnl",
        "_net_pnl",
        "_gross_profit",
        "_gross_loss",
        "_total_r",
        "_total_roundtrip_notional",
        "_current_equity",
        "_peak_equity",
        "_max_dd_pct",
    )

    def __init__(
        self,
        cfg: CRTConfig,
        on_trade_close: Optional[Callable[[ClosedTradeRecord], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.on_trade_close = on_trade_close
        self.state = "IDLE"
        self.purge_extreme: Optional[float] = None
        self.limit_price: float = 0.0
        self.rejected_rr_count: int = 0
        self.fractal_tracker = CausalFractalTracker(cfg.fractal_bars)

        self._m5_atr: float = 0.0
        self._atr_count: int = 0
        self._prev_5m_close: Optional[float] = None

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

        self._trades_count: int = 0
        self._wins_count: int = 0
        self._gross_pnl: float = 0.0
        self._net_pnl: float = 0.0
        self._gross_profit: float = 0.0
        self._gross_loss: float = 0.0
        self._total_r: float = 0.0
        self._total_roundtrip_notional: float = 0.0
        self._current_equity: float = cfg.initial_equity
        self._peak_equity: float = cfg.initial_equity
        self._max_dd_pct: float = 0.0

    def step(
        self,
        m1_bar: Bar | AggregatorStepResult,
        step_res: Optional[AggregatorStepResult | Bar] = None,
    ) -> None:
        if isinstance(m1_bar, AggregatorStepResult):
            step_res, m1_bar = m1_bar, step_res
        if step_res is None or m1_bar is None:
            return

        # 1. Reset non-IN_TRADE on new 4H bar
        if step_res.new_4h_opened and self.state != "IN_TRADE":
            self._clear_pending()

        # 2. Intrabar M1 Resolution (while IN_TRADE) or Pending Entry / Limit Checks
        if self.state == "IN_TRADE":
            self._resolve_m1(m1_bar)
        elif self.state == "PENDING_ENTRY" and step_res.new_5m_opened:
            self._try_enter(m1_bar)
            if self.state == "IN_TRADE":
                self._resolve_m1(m1_bar)
        elif self.state == "WAITING_LIMIT":
            self._check_waiting_limit(m1_bar)

        # 4. State A & B on closed 5m bar
        if step_res.closed_5m is not None:
            self._process_closed_5m(step_res.closed_5m, step_res.htf_levels)

    update = step

    def _clear_pending(self) -> None:
        self.state = "IDLE"
        self.purge_extreme = None
        self.limit_price = 0.0
        self._pending_side = None
        self._pending_sl = 0.0
        self._pending_tp1 = 0.0
        self._pending_tp2 = 0.0
        self._planned_rr = 0.0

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
    ) -> None:
        qty = self.cfg.risk_per_trade_usd / sl_dist
        f_rate = 0.0 if self.cfg.zero_friction else self.cfg.fee_bps_per_side / 10000.0
        s_rate = 0.0 if self.cfg.zero_friction else self.cfg.slippage_bps_per_side / 10000.0

        fill_entry = entry * (1.0 + s_rate) if side == "LONG" else entry * (1.0 - s_rate)
        entry_notional = qty * entry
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

        self.state = "IN_TRADE"
        self._pending_side = None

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
        if sl_dist <= 0:
            self._clear_pending()
            return

        effective_rr = self._effective_rr(side, entry, sl_dist, tp1, tp2)
        if effective_rr < self.cfg.min_rr:
            self.rejected_rr_count += 1
            self._clear_pending()
            return

        self._open_trade(side, entry, sl, tp1, tp2, sl_dist, effective_rr, m1_bar.ts_open)

    def _check_waiting_limit(self, m1_bar: Bar) -> None:
        side = self._pending_side
        if side is None:
            self._clear_pending()
            return

        sweep_ext = self.purge_extreme if self.purge_extreme is not None else self._pending_sl
        if side == "SHORT":
            if m1_bar.high >= sweep_ext:
                self._clear_pending()
                return
            if m1_bar.high < self.limit_price:
                return
            sl_dist = self._pending_sl - self.limit_price
        else:
            if m1_bar.low <= sweep_ext:
                self._clear_pending()
                return
            if m1_bar.low > self.limit_price:
                return
            sl_dist = self.limit_price - self._pending_sl

        if sl_dist <= 0.0:
            self._clear_pending()
            return

        effective_rr = self._effective_rr(
            side, self.limit_price, sl_dist, self._pending_tp1, self._pending_tp2
        )
        self._open_trade(
            side,
            self.limit_price,
            self._pending_sl,
            self._pending_tp1,
            self._pending_tp2,
            sl_dist,
            effective_rr,
            m1_bar.ts_open,
        )

    def _resolve_m1(self, m1_bar: Bar) -> None:
        if self._just_hit_tp1:
            self._just_hit_tp1 = False

        side = self._side
        qty = self._remaining_qty

        # 1. Check SL FIRST (pessimistic)
        sl_hit = (m1_bar.low <= self._active_sl) if side == "LONG" else (m1_bar.high >= self._active_sl)
        if sl_hit:
            exit_price = self._active_sl
            reason = "BE" if (self._tp1_taken and exit_price == self._entry_price) else "SL"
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
                    close_qty = 0.5 * self._initial_qty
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

    def _close_partial(self, exit_price: float, close_qty: float) -> None:
        f_rate = 0.0 if self.cfg.zero_friction else self.cfg.fee_bps_per_side / 10000.0
        s_rate = 0.0 if self.cfg.zero_friction else self.cfg.slippage_bps_per_side / 10000.0

        if self._side == "LONG":
            fill_exit = exit_price * (1.0 - s_rate)
            pnl_gross = (exit_price - self._entry_price) * close_qty
            pnl_net = (fill_exit - self._fill_entry) * close_qty
        else:
            fill_exit = exit_price * (1.0 + s_rate)
            pnl_gross = (self._entry_price - exit_price) * close_qty
            pnl_net = (self._fill_entry - fill_exit) * close_qty

        exit_notional = close_qty * exit_price
        exit_fee = exit_notional * f_rate
        alloc_entry_fee = self._entry_fee * (close_qty / self._initial_qty)
        pnl_net -= alloc_entry_fee + exit_fee

        self._realized_gross += pnl_gross
        self._realized_net += pnl_net
        self._trade_notional += exit_notional
        self._remaining_qty -= close_qty

    def _close_portion(self, exit_price: float, close_qty: float, reason: str, exit_ts: int) -> None:
        self._close_partial(exit_price, close_qty)

        trade_r = self._realized_gross / self.cfg.risk_per_trade_usd
        self._trades_count += 1
        self._gross_pnl += self._realized_gross
        self._net_pnl += self._realized_net
        if self._realized_gross > 0:
            self._wins_count += 1
            self._gross_profit += self._realized_gross
        elif self._realized_gross < 0:
            self._gross_loss += abs(self._realized_gross)
        self._total_r += trade_r
        self._total_roundtrip_notional += self._trade_notional
        self._current_equity += self._realized_net
        if self._current_equity > self._peak_equity:
            self._peak_equity = self._current_equity
        dd = ((self._peak_equity - self._current_equity) / self._peak_equity) * 100.0
        if dd > self._max_dd_pct:
            self._max_dd_pct = dd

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
        )
        if self.on_trade_close is not None:
            self.on_trade_close(rec)

        self.state = "IDLE"
        self._side = None
        self.purge_extreme = None
        self.limit_price = 0.0

    def _in_session(self, ts_sec: int) -> bool:
        sf = self.cfg.session_filter
        if sf == "all":
            return True
        utc_min = (ts_sec % 86400) // 60
        if sf == "ny":
            return 810 <= utc_min < 990
        if sf == "london_ny":
            return (420 <= utc_min < 600) or (810 <= utc_min < 990)
        return False

    def _confirm_mss(
        self, side: str, m5: Bar, p4h_h: float, p4h_l: float, p4h_eq: float
    ) -> None:
        if self.purge_extreme is None:
            self._clear_pending()
            return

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

        if sl_dist <= 0.0:
            self._clear_pending()
            return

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

        self.limit_price = limit_price
        self._pending_side = side
        self._pending_sl = sl
        self._pending_tp1 = tp1
        self._pending_tp2 = tp2
        self._planned_rr = effective_rr
        self.state = "WAITING_LIMIT"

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

        if htf_levels is None or self.state in ("IN_TRADE", "WAITING_LIMIT"):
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
            elif sweep_bull:
                self.state = "SWEPT_BULL"
                self.purge_extreme = m5.low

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

    def summary(self) -> SummaryDict:
        win_rate = (
            (self._wins_count / self._trades_count * 100.0)
            if self._trades_count > 0
            else 0.0
        )
        if self._gross_loss > 0:
            profit_factor = self._gross_profit / self._gross_loss
        elif self._gross_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0
        expectancy_r = (
            (self._total_r / self._trades_count)
            if self._trades_count > 0
            else 0.0
        )
        be_fee_bps = (
            (self._gross_pnl / self._total_roundtrip_notional * 10000.0)
            if self._total_roundtrip_notional > 0
            else 0.0
        )
        return SummaryDict(
            {
                "Trades": self._trades_count,
                "Rejected_RR": self.rejected_rr_count,
                "Win_Rate%": win_rate,
                "Gross_PnL": self._gross_pnl,
                "Net_PnL": self._net_pnl,
                "Profit_Factor": profit_factor,
                "Expectancy_R": expectancy_r,
                "Max_DD%": self._max_dd_pct,
                "Max_Breakeven_Fee_bps": be_fee_bps,
            }
        )
