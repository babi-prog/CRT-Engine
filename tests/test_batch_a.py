import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import run_backtest
from core.aggregator import AggregatorStepResult, Bar
from core.engine import CRTConfig, StreamingCRTState


def _pending_long_engine(cfg, closed):
    engine = StreamingCRTState(cfg, on_trade_close=closed.append)
    engine.state = "PENDING_ENTRY"
    engine._pending_side = "LONG"
    engine._pending_sl = 90.0
    engine._pending_tp1 = 120.0
    engine._pending_tp2 = 150.0
    return engine


@pytest.mark.parametrize(
    "kwargs",
    [
        # V1-only options on the v2 model
        {"crt_model": "v2_3candle", "entry_mode": "c3_open", "fractal_bars": 5},
        {"crt_model": "v2_3candle", "entry_mode": "c3_open", "min_body_ratio": 0.6},
        {"crt_model": "v2_3candle", "entry_mode": "c3_open", "min_atr_mult": 2.0},
        {"crt_model": "v2_3candle", "entry_mode": "c3_open", "atr_period": 20},
        # V2-only options on the v1 model
        {"min_c1_range_bps": 30.0},
        {"htf_trend_filter": True},
        {"htf_ema_period": 60},
        # Feature-gated options without their feature enabled
        {
            "crt_model": "v2_3candle",
            "entry_mode": "c3_open",
            "htf_ema_period": 60,
        },
        {"crt_model": "v2_3candle", "entry_mode": "ltf_mss", "ltf_swing_lookback": 9},
        {"ablation_seed": 7},
        {"ablation_prob": 0.5},
        {
            "crt_model": "v2_3candle",
            "entry_mode": "ltf_mss",
            "ablation_random_entry": True,
            "min_c1_range_bps": 30.0,
        },
        {"zero_friction": True, "fee_bps_per_side": 5.0},
        {"tp_mode": "not_a_mode"},
    ],
)
def test_inapplicable_config_fails_loudly(kwargs):
    with pytest.raises(ValueError, match="not applicable|Invalid tp_mode"):
        CRTConfig(**kwargs)


def test_default_config_accepted_for_both_models():
    CRTConfig()
    CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss")
    CRTConfig(
        crt_model="v2_3candle",
        entry_mode="ltf_mss",
        ablation_random_entry=True,
        ablation_seed=7,
        ablation_prob=0.5,
        ltf_swing_lookback=9,
    )


def test_invalid_config_does_not_truncate_trades_output(tmp_path):
    trades_out = tmp_path / "trades.csv"
    trades_out.write_text("sentinel\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not applicable"):
        run_backtest(
            data=str(tmp_path / "missing.parquet"),
            crt_model="v2_3candle",
            entry_mode="c3_open",
            fractal_bars=5,
            trades_out=str(trades_out),
            summary_out=str(tmp_path / "summary.csv"),
            show_ui=False,
        )
    assert trades_out.read_text(encoding="utf-8") == "sentinel\n"


def test_headline_metrics_are_net_of_friction():
    # Gross winner (+$10) that loses net after 1%-per-side fees.
    cfg = CRTConfig(
        min_rr=0.05,
        tp_mode="static_tp1",
        fee_bps_per_side=100.0,
        slippage_bps_per_side=0.0,
    )
    closed = []
    engine = _pending_long_engine(cfg, closed)
    engine._pending_tp1 = 101.0
    engine._pending_tp2 = 150.0

    engine.step(Bar(0, 100.0, 100.0, 100.0, 100.0, 10.0), AggregatorStepResult(new_5m_opened=True))
    assert engine.state == "IN_TRADE"
    engine.step(Bar(60, 100.0, 102.0, 100.0, 101.0, 10.0), AggregatorStepResult())

    assert len(closed) == 1
    rec = closed[0]
    assert rec.gross_pnl == pytest.approx(10.0)
    assert rec.net_pnl == pytest.approx(-10.1)
    assert rec.r_multiple == pytest.approx(-0.101)
    assert rec.gross_r_multiple == pytest.approx(0.1)

    summary = engine.summary()
    assert summary["Win_Rate%"] == 0.0
    assert summary["Gross_Win_Rate%"] == 100.0
    assert summary["Profit_Factor"] == 0.0
    assert summary["Gross_Profit_Factor"] == float("inf")
    assert summary["Expectancy_R"] == pytest.approx(-0.101)
    assert summary["Gross_Expectancy_R"] == pytest.approx(0.1)
    # Breakeven budget: per side on entry+exit notional, roundtrip on entry.
    assert summary["Max_Breakeven_Fee_Per_Side_bps"] == pytest.approx(
        10.0 / 2010.0 * 10000.0
    )
    assert summary["Max_Breakeven_Roundtrip_bps"] == pytest.approx(100.0)


def test_eof_force_closes_open_trade_and_clears_pending():
    cfg = CRTConfig(min_rr=1.0, tp_mode="static_tp1", zero_friction=True)
    closed = []
    engine = _pending_long_engine(cfg, closed)
    engine.step(Bar(0, 100.0, 100.0, 100.0, 100.0, 10.0), AggregatorStepResult(new_5m_opened=True))
    assert engine.state == "IN_TRADE"
    assert engine.summary()["Open_Trades"] == 1

    assert engine.finalize_eof(105.0, 3600) is True
    assert engine.state == "IDLE"
    assert len(closed) == 1
    assert closed[0].exit_reason == "EOF"
    assert closed[0].exit_price == 105.0
    assert closed[0].net_pnl == pytest.approx(50.0)

    summary = engine.summary()
    assert summary["Trades"] == 1
    assert summary["Open_Trades"] == 0
    assert summary["EOF_Closed_Trades"] == 1

    # Pending state at EOF is cleared without inventing a trade.
    pending = _pending_long_engine(cfg, [])
    assert pending.finalize_eof(100.0, 3600) is False
    assert pending.state == "IDLE"
    assert pending.summary()["Trades"] == 0


def test_intra_trade_drawdown_and_mae_mfe():
    cfg = CRTConfig(
        min_rr=1.0,
        tp_mode="static_tp1",
        zero_friction=True,
        initial_equity=10000.0,
        risk_per_trade_usd=100.0,
    )
    closed = []
    engine = _pending_long_engine(cfg, closed)
    engine.step(Bar(0, 100.0, 100.0, 100.0, 100.0, 10.0), AggregatorStepResult(new_5m_opened=True))
    assert engine.state == "IN_TRADE"

    # Favorable +10 pts (qty 10 => +$100, peak equity $10,100), then
    # adverse -5 pts (-$50, equity $9,950) inside the same trade.
    engine.step(Bar(60, 100.0, 110.0, 95.0, 100.0, 10.0), AggregatorStepResult())
    assert engine.state == "IN_TRADE"
    summary = engine.summary()
    assert summary["Max_DD%"] == pytest.approx(150.0 / 10100.0 * 100.0)

    assert engine.finalize_eof(100.0, 120) is True
    assert closed[0].net_pnl == pytest.approx(0.0)
    assert closed[0].mae_r == pytest.approx(-0.5)
    assert closed[0].mfe_r == pytest.approx(1.0)
    # Drawdown survives the flat realized close.
    assert engine.summary()["Max_DD%"] == pytest.approx(150.0 / 10100.0 * 100.0)
    assert engine.summary()["Worst_MAE_R"] == pytest.approx(-0.5)
