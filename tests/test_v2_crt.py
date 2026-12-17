import subprocess
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.aggregator import AggregatorStepResult, Bar
from core.engine import CRT3CandleEngine, CRTConfig, StreamingCRTState, create_crt_engine


def _feed_c1_c2(
    engine: CRT3CandleEngine,
    c1: Bar,
    c2: Bar,
    c3_open_m1: Bar,
) -> None:
    engine.step(Bar(c1.ts_open, c1.open, c1.open, c1.open, c1.open, 1.0), AggregatorStepResult(new_4h_opened=True))
    engine.step(Bar(c2.ts_open, c2.open, c2.open, c2.open, c2.open, 1.0), AggregatorStepResult(closed_4h=c1, new_4h_opened=True))
    engine.step(c3_open_m1, AggregatorStepResult(closed_4h=c2, new_4h_opened=True))


def test_c2_outside_close_invalidation():
    # Bearish sweep closing at/above C1 high -> no trade
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="c3_open", min_rr=1.0, zero_friction=True)
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 100.0, 110.0, 90.0, 105.0, 10.0)
    c2_outside = Bar(14400, 105.0, 115.0, 104.0, 110.0, 10.0)
    c3_m1 = Bar(28800, 110.0, 111.0, 109.0, 110.0, 1.0)
    _feed_c1_c2(eng, c1, c2_outside, c3_m1)
    assert eng.state == "IDLE"
    assert eng.summary()["Trades"] == 0

    # Bullish sweep closing below C1 low -> no trade
    eng2 = CRT3CandleEngine(cfg)
    c2_bull_outside = Bar(14400, 95.0, 96.0, 85.0, 89.5, 10.0)
    _feed_c1_c2(eng2, c1, c2_bull_outside, Bar(28800, 89.5, 90.0, 89.0, 89.5, 1.0))
    assert eng2.state == "IDLE"
    assert eng2.summary()["Trades"] == 0


def test_outer_bar_whipsaw_invalidation():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="c3_open", min_rr=1.0, zero_friction=True)
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 100.0, 110.0, 90.0, 105.0, 10.0)
    c2_whipsaw = Bar(14400, 100.0, 115.0, 85.0, 102.0, 10.0)
    c3_m1 = Bar(28800, 102.0, 103.0, 101.0, 102.0, 1.0)
    _feed_c1_c2(eng, c1, c2_whipsaw, c3_m1)
    assert eng.state == "IDLE"
    assert eng.summary()["Trades"] == 0


def test_oez_math_and_buffer_bull_and_bear():
    # Bullish OEZ: C2_low + (C1_low - C2_low) * 0.5
    # C1: [100, 200], C1_eq = 150. C2: low=80, close=110 (inside). OEZ = 80 + (100 - 80) * 0.5 = 90.0
    closed_bull = []
    cfg_bull = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="wick_oez",
        sl_buffer_pts=2.0,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
    )
    eng_bull = CRT3CandleEngine(cfg_bull, on_trade_close=closed_bull.append)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)
    _feed_c1_c2(eng_bull, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng_bull.state == "WAITING_LIMIT"
    assert eng_bull.limit_price == pytest.approx(90.0)

    # Touch OEZ=90.0 and TP1=150.0 on same fill bar -> must NOT credit TP on fill bar
    eng_bull.step(Bar(28860, 105.0, 160.0, 89.0, 155.0, 1.0), AggregatorStepResult())
    assert eng_bull.state == "IN_TRADE"
    assert eng_bull._entry_price == pytest.approx(90.0)
    assert eng_bull._sl == pytest.approx(78.0)
    assert len(closed_bull) == 0

    # Next bar hits TP1=150.0
    eng_bull.step(Bar(28920, 145.0, 151.0, 144.0, 150.0, 1.0), AggregatorStepResult())
    assert eng_bull.state == "IDLE"
    assert len(closed_bull) == 1
    assert closed_bull[0].exit_reason == "TP1"

    # Bearish OEZ: C2_high - (C2_high - C1_high) * 0.5
    # C1: [100, 200], C1_eq = 150. C2: high=220, close=190 (inside). OEZ = 220 - (220 - 200) * 0.5 = 210.0
    cfg_bear = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="wick_oez",
        sl_buffer_pts=1.0,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
    )
    eng_bear = CRT3CandleEngine(cfg_bear)
    c2_bear = Bar(14400, 185.0, 220.0, 180.0, 190.0, 10.0)
    _feed_c1_c2(eng_bear, c1, c2_bear, Bar(28800, 190.0, 192.0, 188.0, 190.0, 1.0))
    assert eng_bear.state == "WAITING_LIMIT"
    assert eng_bear.limit_price == pytest.approx(210.0)
    eng_bear.step(Bar(28860, 195.0, 211.0, 194.0, 208.0, 1.0), AggregatorStepResult())
    assert eng_bear.state == "IN_TRADE"
    assert eng_bear._entry_price == pytest.approx(210.0)
    assert eng_bear._sl == pytest.approx(221.0)


def test_c3_open_fill_tp_and_sl_first_conflict():
    closed = []
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_rr=1.0,
        tp_mode="partial_50_be",
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    # C1: [100, 200], C1_eq = 150. C2: high=210, close=190. SL=210, Entry=190 (dist=20, TP1=150 -> RR=2.0)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 185.0, 210.0, 180.0, 190.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 190.0, 192.0, 185.0, 187.0, 1.0))
    assert eng.state == "IN_TRADE"
    assert eng._entry_price == pytest.approx(190.0)

    # Pessimistic SL-first conflict: M1 bar touches both SL=210 and TP1=150 -> SL wins
    eng.step(Bar(28860, 190.0, 212.0, 140.0, 160.0, 1.0), AggregatorStepResult())
    assert eng.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "SL"

    # Non-conflicting path hits TP1 then TP2
    closed2 = []
    eng2 = CRT3CandleEngine(cfg, on_trade_close=closed2.append)
    _feed_c1_c2(eng2, c1, c2, Bar(28800, 190.0, 192.0, 185.0, 187.0, 1.0))
    eng2.step(Bar(28860, 187.0, 188.0, 149.0, 151.0, 1.0), AggregatorStepResult())
    assert eng2._tp1_taken is True
    assert eng2._active_sl == pytest.approx(190.0)
    eng2.step(Bar(28920, 151.0, 152.0, 99.0, 101.0, 1.0), AggregatorStepResult())
    assert eng2.state == "IDLE"
    assert closed2[0].exit_reason == "TP2"


def test_wick_oez_expiry_and_sl_cancel():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez", min_rr=1.0, zero_friction=True)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)

    # 1. Expiration on new 4H bar
    eng_exp = CRT3CandleEngine(cfg)
    _feed_c1_c2(eng_exp, c1, c2, Bar(28800, 110.0, 115.0, 105.0, 112.0, 1.0))
    assert eng_exp.state == "WAITING_LIMIT"
    c3_neutral = Bar(28800, 110.0, 120.0, 105.0, 115.0, 10.0)
    eng_exp.step(Bar(43200, 115.0, 116.0, 114.0, 115.0, 1.0), AggregatorStepResult(closed_4h=c3_neutral, new_4h_opened=True))
    assert eng_exp.state == "IDLE"
    assert eng_exp.summary()["Trades"] == 0

    # 2. Batch B entry-bar rule: bar touches both limit (90) and SL (80),
    # so the limit fills and is pessimistically stopped out at the SL
    # price on the same bar (previously the setup was cancelled).
    closed_sl = []
    eng_sl = CRT3CandleEngine(cfg, on_trade_close=closed_sl.append)
    _feed_c1_c2(eng_sl, c1, c2, Bar(28800, 110.0, 115.0, 105.0, 112.0, 1.0))
    assert eng_sl.state == "WAITING_LIMIT"
    eng_sl.step(Bar(28860, 105.0, 106.0, 79.0, 95.0, 1.0), AggregatorStepResult())
    assert eng_sl.state == "IDLE"
    assert eng_sl.summary()["Trades"] == 1
    assert closed_sl[0].exit_reason == "SL"
    assert closed_sl[0].entry_price == pytest.approx(90.0)
    assert closed_sl[0].exit_price == pytest.approx(80.0)


def test_tp1_rr_gate_rejects_even_if_tp2_meets_min_rr():
    # C1: [100, 200], C1_eq = 150. C2: low=80, close=120.
    # For c3_open at 140: SL=80 (dist=60). TP1=150 -> rr_tp1 = 10/60 = 0.167 < 1.0; TP2=200 -> rr_tp2 = 60/60 = 1.0.
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_rr=1.0,
        tp_mode="static_tp2",
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 120.0, 145.0, 80.0, 120.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 140.0, 141.0, 139.0, 140.0, 1.0))
    assert eng.state == "IDLE"
    assert eng.rejected_rr_count == 1
    assert eng.summary()["Trades"] == 0


def test_cli_smoke_v2_and_config_validation():
    with pytest.raises(ValueError):
        CRTConfig(crt_model="v1_mss", entry_mode="wick_oez")
    with pytest.raises(ValueError):
        CRTConfig(crt_model="v2_3candle", entry_mode="market")

    eng = create_crt_engine(CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez"))
    assert isinstance(eng, CRT3CandleEngine)

    cli_path = str(Path(__file__).resolve().parent.parent / "backtest.py")
    res = subprocess.run([sys.executable, cli_path, "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "--crt-model" in res.stdout
    assert "--entry-mode" in res.stdout
    assert "v2_3candle" in res.stdout
    assert "wick_oez" in res.stdout
    assert "c3_open" in res.stdout


def test_narrow_c1_rejection_and_rolling_shift():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_c1_range_bps=30.0,
        min_rr=1.0,
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg)
    # C1 range = (10010 - 9995) / 10000 * 10000 = 15.0 bps (< 30.0 bps)
    c1_narrow = Bar(0, 10000.0, 10010.0, 9995.0, 10005.0, 10.0)
    # C2 sweeps C1 high, closes inside C1, and has >= 30 bps range (50 bps)
    c2_valid = Bar(14400, 10005.0, 10050.0, 10000.0, 10005.0, 10.0)
    c3_open_m1 = Bar(28800, 10005.0, 10006.0, 10004.0, 10005.0, 1.0)
    _feed_c1_c2(eng, c1_narrow, c2_valid, c3_open_m1)
    assert eng.state == "IDLE"
    assert eng.summary()["Trades"] == 0
    assert eng.summary()["Rejected_C1_Range"] == 1

    # Verify rolling _c1/_c2 shift was preserved: c2_valid becomes next C1
    c3_sweep = Bar(28800, 10005.0, 10052.0, 10020.0, 10045.0, 10.0)
    c4_open_m1 = Bar(43200, 10045.0, 10046.0, 10044.0, 10045.0, 1.0)
    eng.step(c4_open_m1, AggregatorStepResult(closed_4h=c3_sweep, new_4h_opened=True))
    assert eng.state == "IN_TRADE"
    assert eng._entry_price == pytest.approx(10045.0)
    assert eng.summary()["Rejected_C1_Range"] == 1


def test_c1_exact_boundary_pass():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_c1_range_bps=30.0,
        min_rr=1.0,
        zero_friction=True,
    )
    closed = []
    eng = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    # Exact 30.0 bps C1: ((10020.0 - 9990.0) / 10000.0) * 10000.0 == 30.0
    c1_exact = Bar(0, 10000.0, 10020.0, 9990.0, 10010.0, 10.0)
    assert ((c1_exact.high - c1_exact.low) / c1_exact.open) * 10000.0 == 30.0
    c2_sweep = Bar(14400, 10010.0, 10022.0, 10000.0, 10016.0, 10.0)
    c3_open_m1 = Bar(28800, 10016.0, 10017.0, 10015.0, 10016.0, 1.0)
    _feed_c1_c2(eng, c1_exact, c2_sweep, c3_open_m1)

    assert eng.rejected_c1_range_count == 0
    assert eng.state == "IN_TRADE"
    assert eng._entry_price == pytest.approx(10016.0)

    # Execute through TP1 (10005.0) and TP2 (9990.0)
    eng.step(Bar(28860, 10015.0, 10016.0, 10004.0, 10005.0, 1.0), AggregatorStepResult())
    assert eng._tp1_taken is True
    eng.step(Bar(28920, 10005.0, 10006.0, 9989.0, 9990.0, 1.0), AggregatorStepResult())
    assert eng.state == "IDLE"
    assert len(closed) == 1
    assert eng.summary()["Trades"] == 1
    assert eng.summary()["Rejected_C1_Range"] == 0


def test_zero_and_corrupt_c1_open_guard():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="c3_open", min_rr=1.0, zero_friction=True)
    eng = CRT3CandleEngine(cfg)
    c1_zero = Bar(0, 0.0, 100.0, 90.0, 95.0, 10.0)
    c2 = Bar(14400, 95.0, 105.0, 92.0, 96.0, 10.0)
    _feed_c1_c2(eng, c1_zero, c2, Bar(28800, 96.0, 97.0, 95.0, 96.0, 1.0))
    assert eng.state == "IDLE"
    assert eng.summary()["Trades"] == 0
    assert eng.summary()["Rejected_C1_Range"] == 0

    # Corrupt inverted bar (high < low) also returns silently without incrementing Rejected_C1_Range
    eng2 = CRT3CandleEngine(CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez", min_c1_range_bps=30.0))
    c1_inv = Bar(0, 100.0, 90.0, 100.0, 95.0, 10.0)
    _feed_c1_c2(eng2, c1_inv, c2, Bar(28800, 96.0, 97.0, 95.0, 96.0, 1.0))
    assert eng2.state == "IDLE"
    assert eng2.summary()["Rejected_C1_Range"] == 0


def test_active_in_trade_immunity_on_narrow_c1():
    closed = []
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_c1_range_bps=30.0,
        min_rr=1.0,
        tp_mode="static_tp2",
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    c1 = Bar(0, 10000.0, 10020.0, 9980.0, 10010.0, 10.0)
    c2 = Bar(14400, 10010.0, 10022.0, 10000.0, 10016.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 10016.0, 10017.0, 10015.0, 10016.0, 1.0))
    assert eng.state == "IN_TRADE"
    orig_sl = eng._sl
    orig_active_sl = eng._active_sl
    orig_tp1 = eng._tp1
    orig_tp2 = eng._tp2

    # Narrow 4H bar closes while prior trade is active
    c3_narrow = Bar(28800, 10016.0, 10018.0, 10013.0, 10015.0, 10.0)
    eng.step(Bar(43200, 10015.0, 10016.0, 10014.0, 10015.0, 1.0), AggregatorStepResult(closed_4h=c3_narrow, new_4h_opened=True))
    assert eng.state == "IN_TRADE"
    assert eng._sl == pytest.approx(orig_sl)
    assert eng._active_sl == pytest.approx(orig_active_sl)
    assert eng._tp1 == pytest.approx(orig_tp1)
    assert eng._tp2 == pytest.approx(orig_tp2)

    # Next 4H closes so c3_narrow shifts into _c1 while still IN_TRADE
    c4 = Bar(43200, 10015.0, 10020.0, 10010.0, 10014.0, 10.0)
    eng.step(Bar(57600, 10014.0, 10015.0, 10013.0, 10014.0, 1.0), AggregatorStepResult(closed_4h=c4, new_4h_opened=True))
    assert eng.state == "IN_TRADE"
    assert eng._sl == pytest.approx(orig_sl)
    assert eng._active_sl == pytest.approx(orig_active_sl)
    assert eng._tp1 == pytest.approx(orig_tp1)
    assert eng._tp2 == pytest.approx(orig_tp2)
    assert len(closed) == 0

    # Original trade completes normally at TP2
    eng.step(Bar(57660, 10014.0, 10015.0, 9979.0, 9980.0, 1.0), AggregatorStepResult())
    assert eng.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "TP2"


def test_cli_min_c1_range_bps_wiring(monkeypatch, tmp_path):
    import csv
    import backtest

    with pytest.raises(ValueError):
        CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez", min_c1_range_bps=-1.0)
    with pytest.raises(ValueError):
        CRT3CandleEngine(CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez"), min_c1_range_bps=-0.5)
    assert StreamingCRTState(CRTConfig()).summary()["Rejected_C1_Range"] == 0

    cli_path = str(Path(__file__).resolve().parent.parent / "backtest.py")
    help_res = subprocess.run([sys.executable, cli_path, "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0
    assert "--min-c1-range-bps" in help_res.stdout

    captured = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(backtest, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest.py",
            "--data",
            "dummy.parquet",
            "--crt-model",
            "v2_3candle",
            "--entry-mode",
            "wick_oez",
            "--min-c1-range-bps",
            "25.0",
        ],
    )
    backtest.main()
    assert captured["crt_model"] == "v2_3candle"
    assert captured["entry_mode"] == "wick_oez"
    assert captured["min_c1_range_bps"] == pytest.approx(25.0)

    monkeypatch.undo()
    seen_engines = []
    real_factory = backtest.create_crt_engine

    def capture_engine(cfg, on_trade_close=None):
        eng = real_factory(cfg, on_trade_close=on_trade_close)
        seen_engines.append((cfg, eng))
        return eng

    summary_csv = str(tmp_path / "summary_v2.csv")
    monkeypatch.setattr(backtest, "stream_m1_parquet", lambda path, batch_size=32768: iter(()))
    monkeypatch.setattr(backtest, "create_crt_engine", capture_engine)
    res = backtest.run_backtest(
        data="dummy.parquet",
        crt_model="v2_3candle",
        entry_mode="wick_oez",
        min_c1_range_bps=25.0,
        trades_out=str(tmp_path / "trades_v2.csv"),
        summary_out=summary_csv,
        show_ui=False,
    )
    assert len(seen_engines) == 1
    cfg_seen, eng_seen = seen_engines[0]
    assert cfg_seen.min_c1_range_bps == pytest.approx(25.0)
    assert isinstance(eng_seen, CRT3CandleEngine)
    assert eng_seen.min_c1_range_bps == pytest.approx(25.0)
    assert res["Rejected_C1_Range"] == 0

    with open(summary_csv, "r", encoding="utf-8") as f:
        headers = next(csv.reader(f))
    assert "Rejected_C1_Range" in headers


def test_htf_trend_counter_trend_rejection():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_rr=1.0,
        zero_friction=True,
        htf_trend_filter=True,
        htf_ema_period=120,
    )

    # 1. Bullish trend (C2.close > htf_ema_val) + Bearish High sweep -> rejected
    eng_bull_trend = CRT3CandleEngine(cfg)
    c1 = Bar(0, 95.0, 110.0, 90.0, 100.0, 10.0)
    c2_bear_sweep = Bar(14400, 100.0, 112.0, 98.0, 108.0, 10.0)
    c3_m1 = Bar(28800, 108.0, 109.0, 107.0, 108.0, 1.0)
    _feed_c1_c2(eng_bull_trend, c1, c2_bear_sweep, c3_m1)
    assert c2_bear_sweep.close > eng_bull_trend.htf_ema_val
    assert eng_bull_trend.state == "IDLE"
    assert eng_bull_trend.summary()["Trades"] == 0
    assert eng_bull_trend.summary()["Rejected_HTF_Trend"] == 1

    # 2. Bearish trend (C2.close < htf_ema_val) + Bullish Low sweep -> rejected
    eng_bear_trend = CRT3CandleEngine(cfg)
    c2_bull_sweep = Bar(14400, 100.0, 102.0, 88.0, 92.0, 10.0)
    c3_m1_low = Bar(28800, 92.0, 93.0, 91.0, 92.0, 1.0)
    _feed_c1_c2(eng_bear_trend, c1, c2_bull_sweep, c3_m1_low)
    assert c2_bull_sweep.close < eng_bear_trend.htf_ema_val
    assert eng_bear_trend.state == "IDLE"
    assert eng_bear_trend.summary()["Trades"] == 0
    assert eng_bear_trend.summary()["Rejected_HTF_Trend"] == 1

    # 3. Exact neutral (C2.close == htf_ema_val) -> rejected for both high and low sweeps
    cfg_neutral = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_rr=1.0,
        zero_friction=True,
        htf_trend_filter=True,
        htf_ema_period=3,
    )
    eng_neutral = CRT3CandleEngine(cfg_neutral)
    c2_neutral_sweep = Bar(14400, 100.0, 112.0, 98.0, 100.0, 10.0)
    _feed_c1_c2(eng_neutral, c1, c2_neutral_sweep, Bar(28800, 100.0, 101.0, 99.0, 100.0, 1.0))
    assert c2_neutral_sweep.close == eng_neutral.htf_ema_val
    assert eng_neutral.state == "IDLE"
    assert eng_neutral.summary()["Trades"] == 0
    assert eng_neutral.summary()["Rejected_HTF_Trend"] == 1

    eng_neutral_low = CRT3CandleEngine(cfg_neutral)
    c2_neutral_low = Bar(14400, 100.0, 102.0, 88.0, 100.0, 10.0)
    _feed_c1_c2(eng_neutral_low, c1, c2_neutral_low, Bar(28800, 100.0, 101.0, 99.0, 100.0, 1.0))
    assert c2_neutral_low.close == eng_neutral_low.htf_ema_val
    assert eng_neutral_low.state == "IDLE"
    assert eng_neutral_low.summary()["Trades"] == 0
    assert eng_neutral_low.summary()["Rejected_HTF_Trend"] == 1


def test_htf_trend_aligned_pass():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="wick_oez",
        min_rr=1.0,
        zero_friction=True,
        htf_trend_filter=True,
        htf_ema_period=120,
    )

    # 1. Bullish trend + Bullish Low sweep -> arms WAITING_LIMIT and fills LONG
    eng_bull = CRT3CandleEngine(cfg)
    c1_bull = Bar(0, 92.0, 120.0, 90.0, 92.0, 10.0)
    c2_bull = Bar(14400, 92.0, 100.0, 88.0, 96.0, 10.0)
    _feed_c1_c2(eng_bull, c1_bull, c2_bull, Bar(28800, 96.0, 97.0, 95.0, 96.0, 1.0))
    assert c2_bull.close > eng_bull.htf_ema_val
    assert eng_bull.state == "WAITING_LIMIT"
    assert eng_bull.limit_price == pytest.approx(89.0)
    assert eng_bull.summary()["Rejected_HTF_Trend"] == 0
    eng_bull.step(Bar(28860, 95.0, 96.0, 88.5, 90.0, 1.0), AggregatorStepResult())
    assert eng_bull.state == "IN_TRADE"
    assert eng_bull._side == "LONG"
    assert eng_bull._entry_price == pytest.approx(89.0)

    # 2. Bearish trend + Bearish High sweep -> arms WAITING_LIMIT and fills SHORT
    eng_bear = CRT3CandleEngine(cfg)
    c1_bear = Bar(0, 108.0, 110.0, 80.0, 108.0, 10.0)
    c2_bear = Bar(14400, 108.0, 112.0, 100.0, 104.0, 10.0)
    _feed_c1_c2(eng_bear, c1_bear, c2_bear, Bar(28800, 104.0, 105.0, 103.0, 104.0, 1.0))
    assert c2_bear.close < eng_bear.htf_ema_val
    assert eng_bear.state == "WAITING_LIMIT"
    assert eng_bear.limit_price == pytest.approx(111.0)
    assert eng_bear.summary()["Rejected_HTF_Trend"] == 0
    eng_bear.step(Bar(28860, 105.0, 111.5, 104.0, 110.0, 1.0), AggregatorStepResult())
    assert eng_bear.state == "IN_TRADE"
    assert eng_bear._side == "SHORT"
    assert eng_bear._entry_price == pytest.approx(111.0)


def test_htf_trend_backward_compatibility():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_rr=1.0,
        zero_friction=True,
        htf_trend_filter=False,
    )
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 95.0, 110.0, 90.0, 100.0, 10.0)
    c2_counter = Bar(14400, 100.0, 112.0, 98.0, 108.0, 10.0)
    _feed_c1_c2(eng, c1, c2_counter, Bar(28800, 108.0, 109.0, 107.0, 108.0, 1.0))
    assert eng.state == "IN_TRADE"
    assert eng._side == "SHORT"
    assert eng.summary()["Rejected_HTF_Trend"] == 0
    assert StreamingCRTState(CRTConfig()).summary()["Rejected_HTF_Trend"] == 0


def test_htf_ema_validation_and_continuity():
    with pytest.raises(ValueError, match="htf_ema_period must be > 0"):
        CRTConfig(crt_model="v2_3candle", entry_mode="c3_open", htf_ema_period=0)
    with pytest.raises(ValueError, match="htf_ema_period must be > 0"):
        CRTConfig(crt_model="v2_3candle", entry_mode="c3_open", htf_ema_period=-10)

    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_rr=1.0,
        zero_friction=True,
        htf_trend_filter=True,
        htf_ema_period=10,
    )
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 108.0, 110.0, 80.0, 108.0, 10.0)
    c2 = Bar(14400, 108.0, 112.0, 100.0, 104.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 104.0, 105.0, 103.0, 104.0, 1.0))
    assert eng.state == "IN_TRADE"

    ema_before = eng.htf_ema_val
    expected_after_c2 = 104.0 * eng.ema_k + 108.0 * (1.0 - eng.ema_k)
    assert ema_before == pytest.approx(expected_after_c2)

    # Close a 4H bar while IN_TRADE; EMA must still update causally without affecting the open trade
    c3 = Bar(28800, 104.0, 106.0, 101.0, 102.0, 10.0)
    eng.step(Bar(43200, 102.0, 103.0, 101.0, 102.0, 1.0), AggregatorStepResult(closed_4h=c3, new_4h_opened=True))
    assert eng.state == "IN_TRADE"
    expected_after_c3 = 102.0 * eng.ema_k + ema_before * (1.0 - eng.ema_k)
    assert eng.htf_ema_val == pytest.approx(expected_after_c3)


def test_cli_htf_trend_filter_wiring(monkeypatch, tmp_path):
    import csv
    import backtest

    cli_path = str(Path(__file__).resolve().parent.parent / "backtest.py")
    help_res = subprocess.run([sys.executable, cli_path, "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0
    assert "--htf-trend-filter" in help_res.stdout
    assert "--htf-ema-period" in help_res.stdout

    captured = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(backtest, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest.py",
            "--data",
            "dummy.parquet",
            "--crt-model",
            "v2_3candle",
            "--entry-mode",
            "wick_oez",
            "--htf-trend-filter",
            "--htf-ema-period",
            "60",
        ],
    )
    backtest.main()
    assert captured["htf_trend_filter"] is True
    assert captured["htf_ema_period"] == 60

    monkeypatch.undo()
    seen_engines = []
    real_factory = backtest.create_crt_engine

    def capture_engine(cfg, on_trade_close=None):
        eng = real_factory(cfg, on_trade_close=on_trade_close)
        seen_engines.append((cfg, eng))
        return eng

    summary_csv = str(tmp_path / "summary_htf.csv")
    monkeypatch.setattr(backtest, "stream_m1_parquet", lambda path, batch_size=32768: iter(()))
    monkeypatch.setattr(backtest, "create_crt_engine", capture_engine)
    res = backtest.run_backtest(
        data="dummy.parquet",
        crt_model="v2_3candle",
        entry_mode="wick_oez",
        htf_trend_filter=True,
        htf_ema_period=60,
        trades_out=str(tmp_path / "trades_htf.csv"),
        summary_out=summary_csv,
        show_ui=False,
    )
    assert len(seen_engines) == 1
    cfg_seen, eng_seen = seen_engines[0]
    assert cfg_seen.htf_trend_filter is True
    assert cfg_seen.htf_ema_period == 60
    assert isinstance(eng_seen, CRT3CandleEngine)
    assert eng_seen.htf_trend_filter is True
    assert eng_seen.htf_ema_period == 60
    assert res["Rejected_HTF_Trend"] == 0

    with open(summary_csv, "r", encoding="utf-8") as f:
        headers = next(csv.reader(f))
    assert "Rejected_HTF_Trend" in headers


def test_ltf_mss_long_and_short_execution_and_tight_stop():
    # Long LTF MSS (V3.1 Synthetic M5 3-bar fractal): C1 [100, 200], C1_eq=150. C2 sweeps 80, closes 110.
    closed_long = []
    cfg_long = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        ltf_swing_lookback=5,
        sl_buffer_pts=1.0,
        min_rr=2.0,
        tp_mode="partial_50_be",
        zero_friction=True,
    )
    eng_long = CRT3CandleEngine(cfg_long, on_trade_close=closed_long.append)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)
    _feed_c1_c2(eng_long, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng_long.state == "WAITING_LTF_MSS"
    assert eng_long._mss_anchor_ts == 28800

    # Complete M5 bar 0 (28800..29040): high=112, low=105
    for ts in (28860, 28920, 28980, 29040):
        eng_long.step(Bar(ts, 111.0, 112.0, 105.0, 111.0, 1.0), AggregatorStepResult())
        assert eng_long.state == "WAITING_LTF_MSS"

    # Complete M5 bar 1 (29100..29340): manipulation low=102, peak high=116 (candidate fractal center)
    for ts, h, l, c in [
        (29100, 112.0, 102.0, 108.0),
        (29160, 114.0, 104.0, 113.0),
        (29220, 116.0, 110.0, 115.0),
        (29280, 115.0, 110.0, 114.0),
        (29340, 115.0, 110.0, 114.0),
    ]:
        eng_long.step(Bar(ts, 111.0, h, l, c, 1.0), AggregatorStepResult())
        assert eng_long.state == "WAITING_LTF_MSS"
    assert eng_long.m5_aggregator.last_fractal_high is None

    # Complete M5 bar 2 (29400..29640): high=114 < 116 -> confirms 3-bar M5 fractal high at 116.0
    for ts in (29400, 29460, 29520, 29580, 29640):
        eng_long.step(Bar(ts, 114.0, 114.0, 106.0, 113.0, 1.0), AggregatorStepResult())
        assert eng_long.state == "WAITING_LTF_MSS"
    assert eng_long.m5_aggregator.last_fractal_high == pytest.approx(116.0)

    # M5 bar 3 (29700..29940): first 4 M1 bars stay WAITING_LTF_MSS even if intrabar closes > 116; M5 close triggers
    for ts in (29700, 29760, 29820, 29880):
        eng_long.step(Bar(ts, 113.0, 117.5, 112.0, 117.0, 1.0), AggregatorStepResult())
        assert eng_long.state == "WAITING_LTF_MSS"
    eng_long.step(Bar(29940, 116.0, 118.0, 115.0, 117.0, 1.0), AggregatorStepResult())
    assert eng_long.state == "PENDING_LTF_OPEN"
    assert eng_long._pending_sl == pytest.approx(101.0)
    assert eng_long._pending_sl > c2_bull.low

    # Next M1 bar (30000) opens at 117.0 -> enters IN_TRADE at m1_open=117.0, tight SL=101.0 (rr_tp1=33/16=2.0625 >= 2.0)
    eng_long.step(Bar(30000, 117.0, 120.0, 116.0, 119.0, 1.0), AggregatorStepResult())
    assert eng_long.state == "IN_TRADE"
    assert eng_long._side == "LONG"
    assert eng_long._entry_price == pytest.approx(117.0)
    assert eng_long._sl == pytest.approx(101.0)
    assert eng_long._sl > c2_bull.low

    # Hit TP1=150.0, then TP2=200.0
    eng_long.step(Bar(30060, 119.0, 151.0, 118.0, 150.0, 1.0), AggregatorStepResult())
    assert eng_long._tp1_taken is True
    assert eng_long._active_sl == pytest.approx(117.0)
    eng_long.step(Bar(30120, 150.0, 201.0, 149.0, 200.0, 1.0), AggregatorStepResult())
    assert eng_long.state == "IDLE"
    assert len(closed_long) == 1
    assert closed_long[0].exit_reason == "TP2"

    # Short LTF MSS (V3.1 Synthetic M5 3-bar fractal): C1 [100, 200], C1_eq=150. C2 sweeps 220, closes 190.
    closed_short = []
    eng_short = CRT3CandleEngine(cfg_long, on_trade_close=closed_short.append)
    c2_bear = Bar(14400, 185.0, 220.0, 180.0, 190.0, 10.0)
    _feed_c1_c2(eng_short, c1, c2_bear, Bar(28800, 190.0, 195.0, 188.0, 189.0, 1.0))
    assert eng_short.state == "WAITING_LTF_MSS"

    # M5 bar 0 (28800..29040): low=188, high=195
    for ts in (28860, 28920, 28980, 29040):
        eng_short.step(Bar(ts, 189.0, 195.0, 188.0, 189.0, 1.0), AggregatorStepResult())
        assert eng_short.state == "WAITING_LTF_MSS"

    # M5 bar 1 (29100..29340): manipulation high=198, fractal low=184
    for ts, h, l, c in [
        (29100, 198.0, 186.0, 192.0),
        (29160, 196.0, 184.0, 186.0),
        (29220, 192.0, 185.0, 187.0),
        (29280, 191.0, 185.0, 186.0),
        (29340, 191.0, 185.0, 186.0),
    ]:
        eng_short.step(Bar(ts, 190.0, h, l, c, 1.0), AggregatorStepResult())
        assert eng_short.state == "WAITING_LTF_MSS"

    # M5 bar 2 (29400..29640): low=186 > 184 -> confirms 3-bar M5 fractal low at 184.0
    for ts in (29400, 29460, 29520, 29580, 29640):
        eng_short.step(Bar(ts, 186.0, 193.0, 186.0, 187.0, 1.0), AggregatorStepResult())
        assert eng_short.state == "WAITING_LTF_MSS"
    assert eng_short.m5_aggregator.last_fractal_low == pytest.approx(184.0)

    # M5 bar 3 (29700..29940): closes strictly below 184.0 (183.0 < 184.0) -> PENDING_LTF_OPEN
    for ts in (29700, 29760, 29820, 29880):
        eng_short.step(Bar(ts, 187.0, 188.0, 182.0, 183.0, 1.0), AggregatorStepResult())
        assert eng_short.state == "WAITING_LTF_MSS"
    eng_short.step(Bar(29940, 186.0, 187.0, 182.0, 183.0, 1.0), AggregatorStepResult())
    assert eng_short.state == "PENDING_LTF_OPEN"
    assert eng_short._pending_sl == pytest.approx(199.0)
    assert eng_short._pending_sl < c2_bear.high

    # Next M1 bar (30000) opens at 183.0 -> enters IN_TRADE SHORT (dist=16, rr_tp1=33/16=2.0625 >= 2.0)
    eng_short.step(Bar(30000, 183.0, 184.0, 180.0, 181.0, 1.0), AggregatorStepResult())
    assert eng_short.state == "IN_TRADE"
    assert eng_short._side == "SHORT"
    assert eng_short._entry_price == pytest.approx(183.0)
    assert eng_short._sl == pytest.approx(199.0)
    assert eng_short._sl < c2_bear.high

    eng_short.step(Bar(30060, 181.0, 182.0, 149.0, 150.0, 1.0), AggregatorStepResult())
    assert eng_short._tp1_taken is True
    eng_short.step(Bar(30120, 150.0, 151.0, 99.0, 100.0, 1.0), AggregatorStepResult())
    assert eng_short.state == "IDLE"
    assert len(closed_short) == 1
    assert closed_short[0].exit_reason == "TP2"


def test_ltf_mss_pessimistic_c2_invalidation():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        ltf_swing_lookback=5,
        min_rr=1.0,
        zero_friction=True,
    )
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)

    # 1. C2 extreme breached during lookback warmup
    eng1 = CRT3CandleEngine(cfg)
    _feed_c1_c2(eng1, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng1.state == "WAITING_LTF_MSS"
    eng1.step(Bar(28860, 111.0, 112.0, 80.0, 110.0, 1.0), AggregatorStepResult())
    assert eng1.state == "IDLE"
    assert eng1.summary()["Trades"] == 0

    # 2. Same-bar C2 breach + upward MSS close on bar 5 -> C2 invalidation runs FIRST
    eng2 = CRT3CandleEngine(cfg)
    _feed_c1_c2(eng2, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    for ts in (28860, 28920, 28980, 29040):
        eng2.step(Bar(ts, 111.0, 115.0, 104.0, 112.0, 1.0), AggregatorStepResult())
    assert eng2.state == "WAITING_LTF_MSS"
    eng2.step(Bar(29100, 112.0, 120.0, 79.5, 118.0, 1.0), AggregatorStepResult())
    assert eng2.state == "IDLE"
    assert eng2.summary()["Trades"] == 0


def test_ltf_mss_c3_4h_expiry():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        ltf_swing_lookback=5,
        min_rr=1.0,
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)
    _feed_c1_c2(eng, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng.state == "WAITING_LTF_MSS"

    c3_neutral = Bar(28800, 110.0, 120.0, 105.0, 115.0, 10.0)
    eng.step(
        Bar(43200, 115.0, 116.0, 114.0, 115.0, 1.0),
        AggregatorStepResult(closed_4h=c3_neutral, new_4h_opened=True),
    )
    assert eng.state == "IDLE"
    assert eng.summary()["Trades"] == 0


def _arm_m5_bull_mss(eng: CRT3CandleEngine, c1: Bar, c2_bull: Bar) -> None:
    _feed_c1_c2(eng, c1, c2_bull, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    for ts in (28860, 28920, 28980, 29040):
        eng.step(Bar(ts, 111.0, 112.0, 105.0, 111.0, 1.0), AggregatorStepResult())
    for ts, h, l in [
        (29100, 113.0, 102.0),
        (29160, 114.0, 104.0),
        (29220, 116.0, 110.0),
        (29280, 115.0, 110.0),
        (29340, 115.0, 110.0),
    ]:
        eng.step(Bar(ts, 111.0, h, l, 113.0, 1.0), AggregatorStepResult())
    for ts in (29400, 29460, 29520, 29580, 29640):
        eng.step(Bar(ts, 114.0, 114.0, 106.0, 113.0, 1.0), AggregatorStepResult())
    for ts in (29700, 29760, 29820, 29880):
        eng.step(Bar(ts, 113.0, 115.0, 112.0, 114.0, 1.0), AggregatorStepResult())
    eng.step(Bar(29940, 114.0, 118.0, 113.0, 117.0, 1.0), AggregatorStepResult())


def test_ltf_mss_fill_bar_pessimistic_sl_and_config_validation():
    with pytest.raises(ValueError, match="ltf_swing_lookback must be >= 2"):
        CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", ltf_swing_lookback=1)
    with pytest.raises(ValueError, match="ltf_swing_lookback must be >= 2"):
        CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", ltf_swing_lookback=0)
    with pytest.raises(ValueError, match="min_sl_points must be >= 0.0"):
        CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", min_sl_points=-1.0)
    with pytest.raises(ValueError, match="max_sl_points must be >= min_sl_points"):
        CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", min_sl_points=20.0, max_sl_points=10.0)

    closed = []
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        ltf_swing_lookback=5,
        sl_buffer_pts=1.0,
        min_rr=1.5,
        tp_mode="partial_50_be",
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)
    _arm_m5_bull_mss(eng, c1, c2_bull)
    assert eng.state == "PENDING_LTF_OPEN"
    assert eng._pending_sl == pytest.approx(101.0)

    # Fill bar opens cleanly at 117.0, then hits BOTH tight SL=101.0 and TP1=150.0 -> must close at SL (never TP)
    eng.step(Bar(30000, 117.0, 160.0, 100.0, 155.0, 1.0), AggregatorStepResult())
    assert eng.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "SL"
    assert closed[0].exit_price == pytest.approx(101.0)
    assert closed[0].tp1_hit is False

    # Batch B entry-bar rule: ltf_mss fills at the bar open, so the
    # position is live all bar and TP1 IS credited on the entry bar
    # when the SL is untouched (previously SL-only on the fill bar).
    closed_entry_tp = []
    eng_entry_tp = CRT3CandleEngine(cfg, on_trade_close=closed_entry_tp.append)
    _arm_m5_bull_mss(eng_entry_tp, c1, c2_bull)
    eng_entry_tp.step(Bar(30000, 117.0, 210.0, 116.0, 205.0, 1.0), AggregatorStepResult())
    assert eng_entry_tp.state == "IN_TRADE"
    assert eng_entry_tp._tp1_taken is True
    assert eng_entry_tp._active_sl == pytest.approx(117.0)
    assert len(closed_entry_tp) == 0


def test_ltf_mss_backward_compat_and_cli_wiring(monkeypatch, tmp_path):
    import backtest

    assert isinstance(create_crt_engine(CRTConfig(crt_model="v1_mss", entry_mode="market")), StreamingCRTState)
    assert isinstance(create_crt_engine(CRTConfig(crt_model="v2_3candle", entry_mode="c3_open")), CRT3CandleEngine)
    assert isinstance(create_crt_engine(CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez")), CRT3CandleEngine)
    assert isinstance(create_crt_engine(CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss")), CRT3CandleEngine)

    cli_path = str(Path(__file__).resolve().parent.parent / "backtest.py")
    help_res = subprocess.run([sys.executable, cli_path, "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0
    assert "ltf_mss" in help_res.stdout
    assert "--ltf-swing-lookback" in help_res.stdout

    captured = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(backtest, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest.py",
            "--data",
            "dummy.parquet",
            "--crt-model",
            "v2_3candle",
            "--entry-mode",
            "ltf_mss",
            "--ltf-swing-lookback",
            "5",
        ],
    )
    backtest.main()
    assert captured["entry_mode"] == "ltf_mss"
    assert captured["ltf_swing_lookback"] == 5

    monkeypatch.undo()
    seen_engines = []
    real_factory = backtest.create_crt_engine

    def capture_engine(cfg, on_trade_close=None):
        eng = real_factory(cfg, on_trade_close=on_trade_close)
        seen_engines.append((cfg, eng))
        return eng

    monkeypatch.setattr(backtest, "stream_m1_parquet", lambda path, batch_size=32768: iter(()))
    monkeypatch.setattr(backtest, "create_crt_engine", capture_engine)
    backtest.run_backtest(
        data="dummy.parquet",
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        ltf_swing_lookback=5,
        trades_out=str(tmp_path / "trades_v3.csv"),
        summary_out=str(tmp_path / "summary_v3.csv"),
        show_ui=False,
    )
    assert len(seen_engines) == 1
    cfg_seen, eng_seen = seen_engines[0]
    assert cfg_seen.entry_mode == "ltf_mss"
    assert cfg_seen.ltf_swing_lookback == 5
    assert isinstance(eng_seen, CRT3CandleEngine)
    assert eng_seen.ltf_swing_lookback == 5


def test_flat_bar_guard_silent_no_c1_rejection():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_c1_range_bps=30.0,
        min_rr=1.0,
        zero_friction=True,
    )
    # 1. Flat C1 (high == low)
    eng1 = CRT3CandleEngine(cfg)
    c1_flat = Bar(0, 2000.0, 2000.0, 2000.0, 2000.0, 0.0)
    c2_ok = Bar(14400, 2000.0, 2010.0, 1995.0, 2000.0, 10.0)
    _feed_c1_c2(eng1, c1_flat, c2_ok, Bar(28800, 2000.0, 2001.0, 1999.0, 2000.0, 1.0))
    assert eng1.state == "IDLE"
    assert eng1.summary()["Rejected_C1_Range"] == 0

    # 2. Flat C2 (high == low) with valid C1
    eng2 = CRT3CandleEngine(cfg)
    c1_ok = Bar(0, 2000.0, 2020.0, 1980.0, 2005.0, 10.0)
    c2_flat = Bar(14400, 2005.0, 2005.0, 2005.0, 2005.0, 0.0)
    _feed_c1_c2(eng2, c1_ok, c2_flat, Bar(28800, 2005.0, 2006.0, 2004.0, 2005.0, 1.0))
    assert eng2.state == "IDLE"
    assert eng2.summary()["Rejected_C1_Range"] == 0

    # 3. C1 open == 0.0 -> silent return, zero division avoided
    eng3 = CRT3CandleEngine(cfg)
    c1_zero_open = Bar(0, 0.0, 2020.0, 1980.0, 2005.0, 10.0)
    _feed_c1_c2(eng3, c1_zero_open, c2_ok, Bar(28800, 2000.0, 2001.0, 1999.0, 2000.0, 1.0))
    assert eng3.state == "IDLE"
    assert eng3.summary()["Rejected_C1_Range"] == 0


def test_filter_order_non_sweep_vs_valid_sweep_c1_range():
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_c1_range_bps=30.0,
        min_rr=1.0,
        zero_friction=True,
    )
    # Narrow C1: (10010 - 9995) / 10000 * 10000 = 15 bps < 30 bps
    c1_narrow = Bar(0, 10000.0, 10010.0, 9995.0, 10005.0, 10.0)

    # 1. Non-sweep C2 (inside bar) -> Rejected_C1_Range must stay 0
    eng_inside = CRT3CandleEngine(cfg)
    c2_inside = Bar(14400, 10002.0, 10008.0, 9998.0, 10004.0, 10.0)
    _feed_c1_c2(eng_inside, c1_narrow, c2_inside, Bar(28800, 10004.0, 10005.0, 10003.0, 10004.0, 1.0))
    assert eng_inside.summary()["Rejected_C1_Range"] == 0

    # 2. Outer whipsaw C2 (swept both high & low) -> Rejected_C1_Range must stay 0
    eng_whipsaw = CRT3CandleEngine(cfg)
    c2_whipsaw = Bar(14400, 10002.0, 10020.0, 9985.0, 10004.0, 10.0)
    _feed_c1_c2(eng_whipsaw, c1_narrow, c2_whipsaw, Bar(28800, 10004.0, 10005.0, 10003.0, 10004.0, 1.0))
    assert eng_whipsaw.summary()["Rejected_C1_Range"] == 0

    # 3. C2 closed outside C1 -> Rejected_C1_Range must stay 0
    eng_out = CRT3CandleEngine(cfg)
    c2_outside = Bar(14400, 10002.0, 10020.0, 10000.0, 10012.0, 10.0)
    _feed_c1_c2(eng_out, c1_narrow, c2_outside, Bar(28800, 10012.0, 10013.0, 10011.0, 10012.0, 1.0))
    assert eng_out.summary()["Rejected_C1_Range"] == 0

    # 4. Valid CRT sweep paired with narrow C1 -> increments Rejected_C1_Range == 1
    eng_valid = CRT3CandleEngine(cfg)
    c2_valid = Bar(14400, 10005.0, 10020.0, 10000.0, 10006.0, 10.0)
    _feed_c1_c2(eng_valid, c1_narrow, c2_valid, Bar(28800, 10006.0, 10007.0, 10005.0, 10006.0, 1.0))
    assert eng_valid.summary()["Rejected_C1_Range"] == 1


def test_sl_bounds_filtering_min_max_and_validation():
    with pytest.raises(ValueError, match="max_sl_points must be >= min_sl_points"):
        CRTConfig(crt_model="v2_3candle", entry_mode="c3_open", min_sl_points=10.0, max_sl_points=5.0)

    c1 = Bar(0, 100.0, 200.0, 100.0, 150.0, 10.0)  # C1_eq = 150.0

    # min_sl_points=3.5 rejects 2.0 pt SL (entry=190, SL=192 -> dist=2.0 < 3.5)
    cfg_min = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        min_sl_points=3.5,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
    )
    eng_rej = CRT3CandleEngine(cfg_min)
    c2_2pt = Bar(14400, 190.0, 201.5, 188.0, 199.5, 10.0)
    _feed_c1_c2(eng_rej, c1, c2_2pt, Bar(28800, 199.5, 199.8, 199.0, 199.2, 1.0))
    assert eng_rej.state == "IDLE"
    assert eng_rej.summary()["Trades"] == 0
    assert eng_rej.summary()["Rejected_SL_Bounds"] == 1

    # min_sl_points=3.5 executes 4.0 pt SL (c2 high=202, c3_open=198 -> dist=4.0 >= 3.5, RR=(198-150)/4=12.0)
    eng_pass = CRT3CandleEngine(cfg_min)
    c2_4pt = Bar(14400, 190.0, 202.0, 188.0, 198.0, 10.0)
    _feed_c1_c2(eng_pass, c1, c2_4pt, Bar(28800, 198.0, 199.0, 197.0, 198.0, 1.0))
    assert eng_pass.state == "IN_TRADE"
    assert eng_pass.summary()["Rejected_SL_Bounds"] == 0
    eng_pass.step(Bar(28860, 198.0, 199.0, 149.0, 150.0, 1.0), AggregatorStepResult())
    assert eng_pass.summary()["Trades"] == 1
    assert eng_pass.summary()["Rejected_SL_Bounds"] == 0

    # max_sl_points=15.0 rejects 18.0 pt SL (c2 high=208, c3_open=190 -> dist=18.0 > 15.0)
    cfg_max = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        max_sl_points=15.0,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
    )
    eng_max = CRT3CandleEngine(cfg_max)
    c2_18pt = Bar(14400, 188.0, 208.0, 185.0, 190.0, 10.0)
    _feed_c1_c2(eng_max, c1, c2_18pt, Bar(28800, 190.0, 191.0, 189.0, 190.0, 1.0))
    assert eng_max.state == "IDLE"
    assert eng_max.summary()["Trades"] == 0
    assert eng_max.summary()["Rejected_SL_Bounds"] == 1


def test_session_filter_at_m5_mss_trigger_time():
    # DAY = 2024-07-01 00:00:00 UTC (EDT: NY 09:30-12:30 local = 13:30-16:30 UTC)
    day = 1719792000
    t_c1 = day + 4 * 3600
    t_c2 = day + 8 * 3600
    t_c3 = day + 12 * 3600  # 12:00 UTC (outside NY 13:30-16:30 UTC)

    closed = []
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        session_filter="ny",
        sl_buffer_pts=1.0,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    c1 = Bar(t_c1, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2_bull = Bar(t_c2, 120.0, 125.0, 80.0, 110.0, 10.0)

    # C3 opens at 12:00 UTC (outside NY) -> arms WAITING_LTF_MSS
    _feed_c1_c2(eng, c1, c2_bull, Bar(t_c3, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert eng.state == "WAITING_LTF_MSS"

    # 12:00..12:04 M5 bar 0
    for off in (60, 120, 180, 240):
        eng.step(Bar(t_c3 + off, 111.0, 112.0, 105.0, 111.0, 1.0), AggregatorStepResult())
    # 12:05..12:09 M5 bar 1 (peak high 116.0, manip low 102.0)
    for off, h, l in [(300, 113.0, 102.0), (360, 116.0, 104.0), (420, 115.0, 110.0), (480, 114.0, 111.0), (540, 114.0, 111.0)]:
        eng.step(Bar(t_c3 + off, 111.0, h, l, 113.0, 1.0), AggregatorStepResult())
    # 12:10..12:14 M5 bar 2 (high 114.0 < 116.0 -> confirms M5 fractal high 116.0)
    for off in (600, 660, 720, 780, 840):
        eng.step(Bar(t_c3 + off, 113.0, 114.0, 106.0, 113.0, 1.0), AggregatorStepResult())
    assert eng.m5_aggregator.last_fractal_high == pytest.approx(116.0)

    # 12:15..12:19 M5 bar 3 (stays below 116.0)
    for off in (900, 960, 1020, 1080, 1140):
        eng.step(Bar(t_c3 + off, 113.0, 115.0, 112.0, 114.0, 1.0), AggregatorStepResult())

    # 12:20..12:24 M5 bar 4 closes at 117.0 > 116.0 (MSS outside NY) -> suppressed, keeps WAITING_LTF_MSS
    for off in (1200, 1260, 1320, 1380, 1440):
        eng.step(Bar(t_c3 + off, 114.0, 118.0, 113.0, 117.0, 1.0), AggregatorStepResult())
    assert eng.state == "WAITING_LTF_MSS"
    assert eng.summary()["Trades"] == 0

    # Later inside NY: 13:45..13:49, 13:50..13:54 (fractal high 115.5), 13:55..13:59 confirm fractal 115.5
    t_1345 = day + 13 * 3600 + 45 * 60
    for i in range(5):
        eng.step(Bar(t_1345 + i * 60, 113.0, 114.0, 111.0, 112.0, 1.0), AggregatorStepResult())
    for i in range(5):
        eng.step(Bar(t_1345 + 300 + i * 60, 112.0, 115.5, 111.0, 114.0, 1.0), AggregatorStepResult())
    for i in range(5):
        eng.step(Bar(t_1345 + 600 + i * 60, 114.0, 114.0, 112.0, 113.0, 1.0), AggregatorStepResult())
    assert eng.state == "WAITING_LTF_MSS"
    assert eng.m5_aggregator.last_fractal_high == pytest.approx(115.5)

    # 14:00..14:04 M5 bar closes at 117.0 > 115.5 (inside NY) -> arms PENDING_LTF_OPEN
    t_1400 = day + 14 * 3600
    for i in range(5):
        eng.step(Bar(t_1400 + i * 60, 113.0, 118.0, 112.5, 117.0, 1.0), AggregatorStepResult())
    assert eng.state == "PENDING_LTF_OPEN"

    # Next M1 bar (14:05 UTC) fills trade, then hits TP1=150.0
    eng.step(Bar(t_1400 + 300, 117.0, 118.0, 116.0, 117.5, 1.0), AggregatorStepResult())
    assert eng.state == "IN_TRADE"
    assert eng._entry_price == pytest.approx(117.0)
    eng.step(Bar(t_1400 + 360, 117.5, 151.0, 117.0, 150.0, 1.0), AggregatorStepResult())
    assert eng.state == "IDLE"
    assert len(closed) == 1
    assert eng.summary()["Trades"] == 1


def test_cli_sl_bounds_wiring(monkeypatch, tmp_path):
    import csv
    import backtest

    cli_path = str(Path(__file__).resolve().parent.parent / "backtest.py")
    help_res = subprocess.run([sys.executable, cli_path, "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0
    assert "--min-sl-points" in help_res.stdout
    assert "--max-sl-points" in help_res.stdout

    captured = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(backtest, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest.py",
            "--data",
            "dummy.parquet",
            "--min-sl-points",
            "3.5",
            "--max-sl-points",
            "20.0",
        ],
    )
    backtest.main()
    assert captured["min_sl_points"] == pytest.approx(3.5)
    assert captured["max_sl_points"] == pytest.approx(20.0)

    monkeypatch.undo()
    seen_engines = []
    real_factory = backtest.create_crt_engine

    def capture_engine(cfg, on_trade_close=None):
        eng = real_factory(cfg, on_trade_close=on_trade_close)
        seen_engines.append((cfg, eng))
        return eng

    summary_csv = str(tmp_path / "summary_sl_bounds.csv")
    monkeypatch.setattr(backtest, "stream_m1_parquet", lambda path, batch_size=32768: iter(()))
    monkeypatch.setattr(backtest, "create_crt_engine", capture_engine)
    res = backtest.run_backtest(
        data="dummy.parquet",
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        min_sl_points=3.5,
        max_sl_points=20.0,
        trades_out=str(tmp_path / "trades_sl.csv"),
        summary_out=summary_csv,
        show_ui=False,
    )
    assert len(seen_engines) == 1
    cfg_seen, eng_seen = seen_engines[0]
    assert cfg_seen.min_sl_points == pytest.approx(3.5)
    assert cfg_seen.max_sl_points == pytest.approx(20.0)
    assert eng_seen.min_sl_points == pytest.approx(3.5)
    assert eng_seen.max_sl_points == pytest.approx(20.0)
    assert res["Rejected_SL_Bounds"] == 0

    with open(summary_csv, "r", encoding="utf-8") as f:
        headers = next(csv.reader(f))
    assert "Rejected_SL_Bounds" in headers


def test_max_leverage_clamp_and_honest_r_multiple():
    c1 = Bar(0, 2490.0, 2501.0, 2480.0, 2500.0, 10.0)
    c2 = Bar(14400, 2505.0, 2502.0, 2495.0, 2500.0, 10.0)
    c3_open_m1 = Bar(28800, 2500.0, 2500.5, 2499.0, 2499.5, 1.0)

    closed_v2 = []
    cfg_v2 = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        initial_equity=10000.0,
        risk_per_trade_usd=100.0,
        max_leverage=5.0,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
    )
    eng_v2 = CRT3CandleEngine(cfg_v2, on_trade_close=closed_v2.append)
    _feed_c1_c2(eng_v2, c1, c2, c3_open_m1)
    assert eng_v2.state == "IN_TRADE"
    assert eng_v2._initial_qty == pytest.approx(20.0)
    assert eng_v2._entry_notional == pytest.approx(50000.0)
    assert eng_v2.summary()["Clamped_Max_Leverage"] == 1

    eng_v2.step(Bar(28860, 2500.0, 2503.0, 2499.5, 2502.5, 1.0), AggregatorStepResult())
    assert eng_v2.state == "IDLE"
    assert len(closed_v2) == 1
    assert closed_v2[0].qty == pytest.approx(20.0)
    assert closed_v2[0].exit_reason == "SL"
    assert closed_v2[0].net_pnl == pytest.approx(-40.0)
    assert closed_v2[0].r_multiple == pytest.approx(-1.0)
    assert eng_v2.summary()["Expectancy_R"] == pytest.approx(-1.0)

    # Also verify V1 StreamingCRTState max_leverage clamp + honest R-multiple
    from core.aggregator import HTFLevels

    closed_v1 = []
    cfg_v1 = CRTConfig(
        crt_model="v1_mss",
        entry_mode="market",
        initial_equity=10000.0,
        risk_per_trade_usd=100.0,
        max_leverage=5.0,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
        min_body_ratio=0.5,
        min_atr_mult=0.5,
    )
    eng_v1 = StreamingCRTState(cfg_v1, on_trade_close=closed_v1.append)
    htf = HTFLevels(p4h_open_ts=0, p4h_high=2501.0, p4h_low=2480.0, p4h_eq=2490.5)
    for ts, o, h, l, c in [
        (0, 2496.0, 2497.0, 2495.0, 2496.0),
        (300, 2496.0, 2498.0, 2494.0, 2496.0),
        (600, 2496.0, 2497.0, 2495.0, 2496.0),
        (900, 2496.0, 2497.5, 2495.5, 2496.0),
    ]:
        eng_v1.step(Bar(ts, o, h, l, c, 1.0), AggregatorStepResult(closed_5m=Bar(ts, o, h, l, c, 1.0), htf_levels=htf))
    # 5m sweep bear + MSS close below fractal low=2494.0 with purge_extreme=2502.0
    m5_mss = Bar(1200, 2501.0, 2502.0, 2492.0, 2493.0, 1.0)
    eng_v1.step(m5_mss, AggregatorStepResult(closed_5m=m5_mss, htf_levels=htf))
    assert eng_v1.state == "PENDING_ENTRY"
    # Next 5m opens at 2500.0 -> sl=2502.0, sl_dist=2.0 -> qty_risk=50 -> clamped to 20.0
    eng_v1.step(
        Bar(1500, 2500.0, 2500.5, 2499.5, 2500.0, 1.0),
        AggregatorStepResult(new_5m_opened=True, htf_levels=htf),
    )
    assert eng_v1.state == "IN_TRADE"
    assert eng_v1._initial_qty == pytest.approx(20.0)
    assert eng_v1.summary()["Clamped_Max_Leverage"] == 1
    eng_v1.step(Bar(1560, 2500.0, 2503.0, 2499.5, 2502.5, 1.0), AggregatorStepResult(htf_levels=htf))
    assert len(closed_v1) == 1
    assert closed_v1[0].r_multiple == pytest.approx(-1.0)

    # Zero/negative equity blocks entry cleanly
    eng_zero_eq = CRT3CandleEngine(
        CRTConfig(
            crt_model="v2_3candle",
            entry_mode="c3_open",
            initial_equity=0.0,
            max_leverage=5.0,
            min_rr=1.0,
            zero_friction=True,
        )
    )
    _feed_c1_c2(eng_zero_eq, c1, c2, c3_open_m1)
    assert eng_zero_eq.state == "IDLE"
    assert eng_zero_eq.summary()["Trades"] == 0


def test_max_leverage_disabled_parity():
    c1 = Bar(0, 2490.0, 2501.0, 2480.0, 2500.0, 10.0)
    c2 = Bar(14400, 2505.0, 2502.0, 2495.0, 2500.0, 10.0)
    c3_open_m1 = Bar(28800, 2500.0, 2500.5, 2499.0, 2499.5, 1.0)

    closed = []
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="c3_open",
        initial_equity=10000.0,
        risk_per_trade_usd=100.0,
        max_leverage=0.0,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
    )
    eng = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    _feed_c1_c2(eng, c1, c2, c3_open_m1)
    assert eng.state == "IN_TRADE"
    assert eng._initial_qty == pytest.approx(50.0)
    assert eng.summary()["Clamped_Max_Leverage"] == 0

    eng.step(Bar(28860, 2500.0, 2503.0, 2499.5, 2502.5, 1.0), AggregatorStepResult())
    assert len(closed) == 1
    assert closed[0].qty == pytest.approx(50.0)
    assert closed[0].net_pnl == pytest.approx(-100.0)
    assert closed[0].r_multiple == pytest.approx(-1.0)
    assert eng.summary()["Clamped_Max_Leverage"] == 0


def _run_ablation_stream(seed: int, prob: float = 1.0):
    closed = []
    cfg = CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        ltf_swing_lookback=5,
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
        ablation_random_entry=True,
        ablation_seed=seed,
        ablation_prob=prob,
    )
    eng = CRT3CandleEngine(cfg, on_trade_close=closed.append)
    c1 = Bar(0, 100.0, 200.0, 100.0, 150.0, 10.0)
    c2 = Bar(14400, 150.0, 160.0, 140.0, 145.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 145.0, 146.0, 144.0, 145.0, 1.0))

    # Feed repeating 5m blocks inside C1 [100, 200] around 140..160 so both LONG and SHORT setups clear RR >= 1.0
    t = 28800
    for block in range(12):
        base = 125.0 if (block % 2 == 0) else 175.0
        for m in range(5):
            ts = t + (block * 5 + m) * 60
            bar = Bar(ts, base, base + 2.0, base - 2.0, base, 1.0)
            step_res = AggregatorStepResult(
                closed_5m=Bar(t + block * 300, base, base + 2.0, base - 2.0, base, 5.0)
            ) if m == 4 else AggregatorStepResult()
            eng.step(bar, step_res)
        # Next M1 bar opens at base, then swings strongly to hit SL or TP1
        fill_ts = t + (block * 5 + 5) * 60
        if block % 2 == 0:
            eng.step(Bar(fill_ts, base, base + 0.5, base - 0.5, base, 1.0), AggregatorStepResult())
            eng.step(Bar(fill_ts + 60, base, 155.0, base - 0.5, 152.0, 1.0), AggregatorStepResult())
        else:
            eng.step(Bar(fill_ts, base, base + 0.5, base - 0.5, base, 1.0), AggregatorStepResult())
            eng.step(Bar(fill_ts + 60, base, base + 0.5, 145.0, 148.0, 1.0), AggregatorStepResult())
        t += 120
    return eng.summary(), closed


def test_ablation_random_entry_determinism():
    sum_a, trades_a = _run_ablation_stream(seed=42, prob=1.0)
    sum_b, trades_b = _run_ablation_stream(seed=42, prob=1.0)
    sum_c, trades_c = _run_ablation_stream(seed=99, prob=1.0)

    assert len(trades_a) > 0
    assert sum_a["Trades"] == sum_b["Trades"] == len(trades_a)
    assert [t.entry_ts for t in trades_a] == [t.entry_ts for t in trades_b]
    assert [t.side for t in trades_a] == [t.side for t in trades_b]
    assert sum_a["Net_PnL"] == pytest.approx(sum_b["Net_PnL"])
    assert [t.side for t in trades_a] != [t.side for t in trades_c]


def test_ablation_random_entry_filter_parity():
    day = 1719792000  # 2024-07-01 UTC (EDT: NY window 13:30-16:30 UTC)
    t_c1 = day + 4 * 3600
    t_c2 = day + 8 * 3600
    t_c3 = day + 12 * 3600  # 12:00 UTC (outside NY 13:30-16:30 UTC)
    c1 = Bar(t_c1, 120.0, 200.0, 100.0, 150.0, 10.0)
    c2 = Bar(t_c2, 150.0, 160.0, 140.0, 150.0, 10.0)

    # 1. htf_trend_filter=True enforces causal EMA direction only (m5.close < ema=150 -> SHORT only)
    closed_htf = []
    eng_htf = CRT3CandleEngine(
        CRTConfig(
            crt_model="v2_3candle",
            entry_mode="ltf_mss",
            htf_trend_filter=True,
            htf_ema_period=10,
            min_rr=1.0,
            tp_mode="static_tp1",
            zero_friction=True,
            ablation_random_entry=True,
            ablation_seed=42,
            ablation_prob=1.0,
        ),
        on_trade_close=closed_htf.append,
    )
    _feed_c1_c2(eng_htf, c1, c2, Bar(t_c3, 145.0, 146.0, 144.0, 145.0, 1.0))
    assert eng_htf.htf_ema_val == pytest.approx(150.0)
    # 5 M1 bars with close=170 > ema=150? Wait: above ema=150 -> LONG only!
    # Check close=130 < ema=150 -> SHORT only; and close=170 > ema=150 -> LONG only
    for i in range(5):
        ts = t_c3 + i * 60
        m5 = Bar(t_c3, 130.0, 132.0, 128.0, 130.0, 5.0)
        eng_htf.step(
            Bar(ts, 130.0, 132.0, 128.0, 130.0, 1.0),
            AggregatorStepResult(closed_5m=m5) if i == 4 else AggregatorStepResult(),
        )
    # m5.close=130 < ema=150 -> SHORT, but entry=130 < tp1=150 fails SHORT geometry (sl > entry > tp1)
    assert eng_htf.state == "PENDING_LTF_OPEN"
    assert eng_htf._pending_side == "SHORT"
    eng_htf.step(Bar(t_c3 + 300, 130.0, 131.0, 129.0, 130.0, 1.0), AggregatorStepResult())
    assert eng_htf.state == "IDLE"  # rejected by SHORT geometry since 130 < 150

    # Now m5.close=170 > ema=150 -> LONG only, rejected by LONG geometry (170 > 150) — try below ema with C1_eq=120 or above ema=150 with C1_eq=180
    eng_long = CRT3CandleEngine(
        CRTConfig(
            crt_model="v2_3candle",
            entry_mode="ltf_mss",
            htf_trend_filter=True,
            htf_ema_period=10,
            min_rr=1.0,
            tp_mode="static_tp1",
            zero_friction=True,
            ablation_random_entry=True,
            ablation_seed=42,
            ablation_prob=1.0,
        )
    )
    c1_wide = Bar(t_c1, 100.0, 200.0, 100.0, 120.0, 10.0)  # c1_eq = 150, ema after c1 = 120
    c2_wide = Bar(t_c2, 120.0, 140.0, 110.0, 120.0, 10.0)  # ema after c2 = 120
    _feed_c1_c2(eng_long, c1_wide, c2_wide, Bar(t_c3, 130.0, 131.0, 129.0, 130.0, 1.0))
    for i in range(5):
        ts = t_c3 + i * 60
        m5 = Bar(t_c3, 130.0, 132.0, 128.0, 130.0, 5.0)
        eng_long.step(
            Bar(ts, 130.0, 132.0, 128.0, 130.0, 1.0),
            AggregatorStepResult(closed_5m=m5) if i == 4 else AggregatorStepResult(),
        )
    assert eng_long.state == "PENDING_LTF_OPEN"
    assert eng_long._pending_side == "LONG"
    eng_long.step(Bar(t_c3 + 300, 130.0, 131.0, 129.5, 130.5, 1.0), AggregatorStepResult())
    assert eng_long.state == "IN_TRADE"
    assert eng_long._side == "LONG"

    # 2. session_filter="ny" suppresses 12:00 UTC triggers and allows 14:00 UTC triggers
    eng_sess = CRT3CandleEngine(
        CRTConfig(
            crt_model="v2_3candle",
            entry_mode="ltf_mss",
            session_filter="ny",
            min_rr=1.0,
            zero_friction=True,
            ablation_random_entry=True,
            ablation_seed=42,
            ablation_prob=1.0,
        )
    )
    _feed_c1_c2(eng_sess, c1, c2, Bar(t_c3, 130.0, 131.0, 129.0, 130.0, 1.0))
    for i in range(5):
        ts = t_c3 + i * 60
        m5 = Bar(t_c3, 130.0, 132.0, 128.0, 130.0, 5.0)
        eng_sess.step(
            Bar(ts, 130.0, 132.0, 128.0, 130.0, 1.0),
            AggregatorStepResult(closed_5m=m5) if i == 4 else AggregatorStepResult(),
        )
    assert eng_sess.state == "IDLE"
    assert eng_sess.summary()["Trades"] == 0

    t_1400 = day + 14 * 3600
    for i in range(5):
        ts = t_1400 + i * 60
        m5 = Bar(t_1400, 130.0, 132.0, 128.0, 130.0, 5.0)
        eng_sess.step(
            Bar(ts, 130.0, 132.0, 128.0, 130.0, 1.0),
            AggregatorStepResult(closed_5m=m5) if i == 4 else AggregatorStepResult(),
        )
    assert eng_sess.state == "PENDING_LTF_OPEN"

    # 3. min_sl_points rejects undersized stops under ablation_random_entry=True
    eng_min_sl = CRT3CandleEngine(
        CRTConfig(
            crt_model="v2_3candle",
            entry_mode="ltf_mss",
            min_sl_points=5.0,
            min_rr=1.0,
            zero_friction=True,
            ablation_random_entry=True,
            ablation_seed=42,
            ablation_prob=1.0,
        )
    )
    _feed_c1_c2(eng_min_sl, c1, c2, Bar(t_c3, 130.0, 131.0, 129.0, 130.0, 1.0))
    for i in range(5):
        ts = t_c3 + i * 60
        m5 = Bar(t_c3, 130.0, 131.0, 129.0, 130.0, 5.0)
        eng_min_sl.step(
            Bar(ts, 130.0, 131.0, 129.0, 130.0, 1.0),
            AggregatorStepResult(closed_5m=m5) if i == 4 else AggregatorStepResult(),
        )
    assert eng_min_sl.state == "PENDING_LTF_OPEN"
    eng_min_sl.step(Bar(t_c3 + 300, 130.0, 130.5, 129.5, 130.0, 1.0), AggregatorStepResult())
    assert eng_min_sl.state == "IDLE"
    assert eng_min_sl.summary()["Trades"] == 0
    assert eng_min_sl.summary()["Rejected_SL_Bounds"] == 1


def test_ablation_and_max_leverage_config_and_cli_validation(monkeypatch, tmp_path):
    import csv
    import backtest

    with pytest.raises(ValueError, match="max_leverage must be >= 0.0"):
        CRTConfig(max_leverage=-1.0)
    with pytest.raises(ValueError, match="ablation_prob must be in"):
        CRTConfig(ablation_prob=0.0)
    with pytest.raises(ValueError, match="ablation_prob must be in"):
        CRTConfig(ablation_prob=1.5)

    cli_path = str(Path(__file__).resolve().parent.parent / "backtest.py")
    help_res = subprocess.run([sys.executable, cli_path, "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0
    assert "--max-leverage" in help_res.stdout
    assert "--ablation-random-entry" in help_res.stdout
    assert "--ablation-seed" in help_res.stdout
    assert "--ablation-prob" in help_res.stdout

    captured = {}

    def fake_run_backtest(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(backtest, "run_backtest", fake_run_backtest)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backtest.py",
            "--data",
            "dummy.parquet",
            "--crt-model",
            "v2_3candle",
            "--entry-mode",
            "ltf_mss",
            "--max-leverage",
            "10.0",
            "--ablation-random-entry",
            "--ablation-seed",
            "77",
            "--ablation-prob",
            "0.1",
        ],
    )
    backtest.main()
    assert captured["max_leverage"] == pytest.approx(10.0)
    assert captured["ablation_random_entry"] is True
    assert captured["ablation_seed"] == 77
    assert captured["ablation_prob"] == pytest.approx(0.1)

    monkeypatch.undo()
    seen_engines = []
    real_factory = backtest.create_crt_engine

    def capture_engine(cfg, on_trade_close=None):
        eng = real_factory(cfg, on_trade_close=on_trade_close)
        seen_engines.append((cfg, eng))
        return eng

    summary_csv = str(tmp_path / "summary_ablation.csv")
    monkeypatch.setattr(backtest, "stream_m1_parquet", lambda path, batch_size=32768: iter(()))
    monkeypatch.setattr(backtest, "create_crt_engine", capture_engine)
    res = backtest.run_backtest(
        data="dummy.parquet",
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        max_leverage=10.0,
        ablation_random_entry=True,
        ablation_seed=77,
        ablation_prob=0.1,
        trades_out=str(tmp_path / "trades_ablation.csv"),
        summary_out=summary_csv,
        show_ui=False,
    )
    assert len(seen_engines) == 1
    cfg_seen, eng_seen = seen_engines[0]
    assert cfg_seen.max_leverage == pytest.approx(10.0)
    assert cfg_seen.ablation_random_entry is True
    assert cfg_seen.ablation_seed == 77
    assert cfg_seen.ablation_prob == pytest.approx(0.1)
    assert isinstance(eng_seen, CRT3CandleEngine)
    assert eng_seen.max_leverage == pytest.approx(10.0)
    assert eng_seen.ablation_random_entry is True
    assert res["Clamped_Max_Leverage"] == 0

    with open(summary_csv, "r", encoding="utf-8") as f:
        headers = next(csv.reader(f))
    assert "Clamped_Max_Leverage" in headers
