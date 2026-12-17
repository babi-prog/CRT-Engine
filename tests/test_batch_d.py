"""Batch D (Validity): matched multi-seed null, 70/30 split, manifests.

Runner tests pass max_rss_mb huge to isolate logic from this VM's known
RSS environment issue (the dedicated stress test owns that budget).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest import _null_aggregate, _percentile, run_backtest
from core.aggregator import AggregatorStepResult, Bar
from core.engine import CRT3CandleEngine, CRTConfig

BASE_TS = 1704067200  # 2024-01-01 00:00:00 UTC


def _feed_c1_c2(engine, c1, c2, c3_open_m1):
    engine.step(
        Bar(c1.ts_open, c1.open, c1.open, c1.open, c1.open, 1.0),
        AggregatorStepResult(new_4h_opened=True),
    )
    engine.step(
        Bar(c2.ts_open, c2.open, c2.open, c2.open, c2.open, 1.0),
        AggregatorStepResult(closed_4h=c1, new_4h_opened=True),
    )
    engine.step(c3_open_m1, AggregatorStepResult(closed_4h=c2, new_4h_opened=True))


def _c3_engine(closed, **kw):
    cfg = CRTConfig(
        crt_model="v2_3candle", entry_mode="c3_open", min_rr=1.0,
        zero_friction=True, **kw,
    )
    return CRT3CandleEngine(cfg, on_trade_close=closed.append)


def _feed_bearish_sweep(eng):
    # C1 [100,200] eq 150; C2 sweeps high 210, closes 190 inside.
    # Baseline SHORT entry 190, SL 210 (dist 20), TP1 150 (40), TP2 100 (90).
    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 185.0, 210.0, 180.0, 190.0, 10.0)
    _feed_c1_c2(eng, c1, c2, Bar(28800, 190.0, 192.0, 185.0, 187.0, 1.0))


def _write_random_walk_parquet(path, n=20160, seed=7):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 3.0, n)
    close = 15000.0 + np.cumsum(steps)
    open_ = np.empty(n)
    open_[0] = 15000.0
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) + rng.uniform(0, 4, n)
    low = np.minimum(open_, close) - rng.uniform(0, 4, n)
    ts = np.array([BASE_TS + i * 60 for i in range(n)], dtype=np.int64)
    # Chunked write + pool release: fixture generation must not push
    # the test process peak RSS over the engine's 120MB budget, or
    # later default-budget run_backtest tests fail on peak alone.
    schema = pa.schema([
        ("timestamp", pa.int64()), ("open", pa.float64()),
        ("high", pa.float64()), ("low", pa.float64()),
        ("close", pa.float64()), ("volume", pa.float64()),
    ])
    with pq.ParquetWriter(path, schema) as writer:
        for lo in range(0, n, 4096):
            hi = min(lo + 4096, n)
            writer.write_table(pa.Table.from_arrays(
                [pa.array(ts[lo:hi]), pa.array(open_[lo:hi]),
                 pa.array(high[lo:hi]), pa.array(low[lo:hi]),
                 pa.array(close[lo:hi]), pa.array(np.full(hi - lo, 100.0))],
                schema=schema,
            ))
    del ts, open_, high, low, close, steps
    pa.default_memory_pool().release_unused()
    return path


# ---------------------------------------------------------------------------
# Matched ablation guards
# ---------------------------------------------------------------------------

def test_matched_requires_ablation_and_v2():
    with pytest.raises(ValueError, match="ablation_matched_entry requires"):
        CRTConfig(crt_model="v2_3candle", entry_mode="c3_open",
                  ablation_matched_entry=True)
    with pytest.raises(ValueError, match="ablation_matched_entry requires"):
        CRTConfig(crt_model="v1_mss", entry_mode="market",
                  ablation_matched_entry=True)


def test_matched_guards_prob_and_lookback_inapplicable():
    base = dict(crt_model="v2_3candle", entry_mode="ltf_mss",
                ablation_random_entry=True, ablation_matched_entry=True)
    with pytest.raises(ValueError, match="ablation_prob"):
        CRTConfig(**base, ablation_prob=0.5)
    with pytest.raises(ValueError, match="ltf_swing_lookback"):
        CRTConfig(**base, ltf_swing_lookback=9)
    # Defaults accepted.
    CRTConfig(**base)


def test_matched_allows_baseline_condition_filters():
    # C1 range + HTF filter are baseline trigger conditions in matched
    # mode; unmatched ablation still rejects min_c1_range_bps.
    CRTConfig(crt_model="v2_3candle", entry_mode="c3_open",
              ablation_random_entry=True, ablation_matched_entry=True,
              min_c1_range_bps=25.0, htf_trend_filter=True)
    with pytest.raises(ValueError, match="min_c1_range_bps"):
        CRTConfig(crt_model="v2_3candle", entry_mode="c3_open",
                  ablation_random_entry=True, min_c1_range_bps=25.0)
    # Unmatched keeps prob/lookback applicable.
    CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss",
              ablation_random_entry=True, ablation_prob=0.5,
              ltf_swing_lookback=9)


# ---------------------------------------------------------------------------
# Matched mirroring
# ---------------------------------------------------------------------------

def test_matched_c3_open_flip_mirrors_geometry_same_entry():
    closed = []
    eng = _c3_engine(closed, ablation_random_entry=True,
                     ablation_matched_entry=True, ablation_seed=1)  # rng 0.134 -> flip
    _feed_bearish_sweep(eng)
    assert eng.state == "IN_TRADE"
    assert eng._side == "LONG"  # baseline SHORT flipped
    assert eng._entry_ts == 28800
    assert eng._entry_price == pytest.approx(190.0)
    assert eng._sl == pytest.approx(170.0)    # 190 - 20
    assert eng._tp1 == pytest.approx(230.0)   # 190 + 40
    assert eng._tp2 == pytest.approx(280.0)   # 190 + 90


def test_matched_c3_open_no_flip_identical_to_baseline():
    base_closed, null_closed = [], []
    base = _c3_engine(base_closed)
    _feed_bearish_sweep(base)
    null = _c3_engine(null_closed, ablation_random_entry=True,
                      ablation_matched_entry=True, ablation_seed=42)  # rng 0.639
    _feed_bearish_sweep(null)
    for eng in (base, null):
        assert eng.state == "IN_TRADE"
        assert eng._side == "SHORT"
        assert eng._entry_price == pytest.approx(190.0)
        assert eng._sl == pytest.approx(210.0)
        assert eng._tp1 == pytest.approx(150.0)
        assert eng._tp2 == pytest.approx(100.0)


def test_matched_flip_determinism_and_seed_variation():
    def flip_sequence(seed, n=24):
        eng = _c3_engine([], ablation_random_entry=True,
                         ablation_matched_entry=True, ablation_seed=seed)
        return [eng._matched_flip("LONG", 100.0, 90.0, 130.0, 160.0)[0]
                for _ in range(n)]

    assert flip_sequence(7) == flip_sequence(7)
    assert flip_sequence(7) != flip_sequence(8)
    # Mirrored levels from the helper preserve distances exactly.
    eng = _c3_engine([], ablation_random_entry=True,
                     ablation_matched_entry=True, ablation_seed=1)
    side, sl, tp1, tp2 = eng._matched_flip("LONG", 100.0, 90.0, 130.0, 160.0)
    assert (side, sl, tp1, tp2) == ("SHORT", 110.0, 70.0, 40.0)
    # Unmatched / baseline: helper is a no-op.
    plain = _c3_engine([])
    assert plain._matched_flip("LONG", 100.0, 90.0, 130.0, 160.0) == (
        "LONG", 90.0, 130.0, 160.0)


def test_matched_wick_oez_flip_at_limit_fill():
    # Bullish sweep: OEZ 90, baseline LONG SL 78 (buffer 2), TP1 150.
    def make(**kw):
        cfg = CRTConfig(crt_model="v2_3candle", entry_mode="wick_oez",
                        sl_buffer_pts=2.0, min_rr=1.0, tp_mode="static_tp1",
                        zero_friction=True, **kw)
        return CRT3CandleEngine(cfg)

    c1 = Bar(0, 120.0, 200.0, 100.0, 180.0, 10.0)
    c2 = Bar(14400, 120.0, 125.0, 80.0, 110.0, 10.0)
    fill_bar = Bar(28860, 95.0, 96.0, 89.0, 94.0, 1.0)

    base = make()
    _feed_c1_c2(base, c1, c2, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    assert base.state == "WAITING_LIMIT" and base.limit_price == pytest.approx(90.0)
    base.step(fill_bar, AggregatorStepResult())
    assert base.state == "IN_TRADE" and base._side == "LONG"
    assert base._entry_price == pytest.approx(90.0)
    assert base._sl == pytest.approx(78.0)

    null = make(ablation_random_entry=True, ablation_matched_entry=True,
                ablation_seed=1)
    _feed_c1_c2(null, c1, c2, Bar(28800, 110.0, 112.0, 105.0, 111.0, 1.0))
    # Pending stays baseline (same limit/SL) until the fill itself.
    assert null.state == "WAITING_LIMIT"
    assert null.limit_price == pytest.approx(90.0)
    assert null._pending_sl == pytest.approx(78.0)
    null.step(fill_bar, AggregatorStepResult())
    assert null.state == "IN_TRADE" and null._side == "SHORT"
    assert null._entry_ts == base._entry_ts == 28860
    assert null._entry_price == pytest.approx(90.0)
    assert null._sl == pytest.approx(102.0)   # 90 + 12
    assert null._tp1 == pytest.approx(30.0)   # 90 - 60


def test_matched_ltf_mss_flip_at_pending_open():
    cfg = CRTConfig(crt_model="v2_3candle", entry_mode="ltf_mss", min_rr=1.0,
                    zero_friction=True, ablation_random_entry=True,
                    ablation_matched_entry=True, ablation_seed=1)
    eng = CRT3CandleEngine(cfg)
    eng.state = "PENDING_LTF_OPEN"
    eng._pending_side = "LONG"
    eng._pending_sl = 90.0
    eng._pending_tp1 = 130.0
    eng._pending_tp2 = 160.0
    eng._ltf_c2_extreme = 85.0
    eng.step(Bar(60000, 100.0, 101.0, 99.0, 100.5, 1.0), AggregatorStepResult())
    assert eng.state == "IN_TRADE"
    assert eng._side == "SHORT"
    assert eng._entry_price == pytest.approx(100.0)
    assert eng._sl == pytest.approx(110.0)
    assert eng._tp1 == pytest.approx(70.0)
    assert eng._tp2 == pytest.approx(40.0)


def test_entries_disabled_suppresses_open_and_clears_pending():
    eng = _c3_engine([])
    eng.entries_enabled = False
    _feed_bearish_sweep(eng)
    assert eng.state == "IDLE"
    assert eng.summary()["Trades"] == 0


# ---------------------------------------------------------------------------
# Null aggregate statistics (hand-checked)
# ---------------------------------------------------------------------------

def test_percentile_and_null_aggregate_hand_checked():
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.05) == pytest.approx(1.15)
    rows = [
        {"Seed": s, "Trades": 10, "Net_PnL": pnl, "Expectancy_R": pnl / 1000.0,
         "Win_Rate%": 40.0, "Profit_Factor": 1.0, "Max_DD%": 5.0}
        for s, pnl in [(1, -100.0), (2, 0.0), (3, 100.0), (4, 200.0)]
    ]
    baseline = {"Trades": 10, "Net_PnL": 150.0, "Expectancy_R": 0.15,
                "Win_Rate%": 45.0, "Profit_Factor": 1.2, "Max_DD%": 4.0}
    agg = _null_aggregate(rows, baseline)
    assert agg["aggregate"]["Net_PnL"]["mean"] == pytest.approx(50.0)
    # population std of [-100,0,100,200] = sqrt(12500)
    assert agg["aggregate"]["Net_PnL"]["std"] == pytest.approx(12500 ** 0.5)
    assert agg["aggregate"]["Net_PnL"]["p50"] == pytest.approx(50.0)
    # 1 of 4 nulls >= baseline 150 -> p = 2/5
    assert agg["p_values"]["Net_PnL"] == pytest.approx(0.4)
    assert agg["p_values"]["Expectancy_R"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# Multi-seed runner
# ---------------------------------------------------------------------------

def test_multi_seed_null_runner_outputs(tmp_path):
    data = _write_random_walk_parquet(str(tmp_path / "rw.parquet"))
    result = run_backtest(
        data=data, crt_model="v2_3candle", entry_mode="c3_open", min_rr=0.5,
        ablation_seeds=[1, 2, 3], batch_size=4096, max_rss_mb=100000,
        trades_out=str(tmp_path / "trades.csv"),
        summary_out=str(tmp_path / "summary.csv"), show_ui=False,
    )
    assert result["Trades"] > 0  # baseline actually traded on this fixture
    null = result["Ablation_Null"]
    assert [r["Seed"] for r in null["seeds"]] == [1, 2, 3]
    for metric in ("Net_PnL", "Expectancy_R"):
        assert 0.0 < null["p_values"][metric] <= 1.0
    null_path = Path(result["Ablation_Null_Path"])
    assert null_path.exists() and null_path.name == "summary_ablation_null.csv"
    rows = list(csv.reader(open(null_path, encoding="utf-8")))
    assert rows[0][0] == "Seed"
    assert [r[0] for r in rows[1:4]] == ["1", "2", "3"]
    labels = [r[0] for r in rows]
    for label in ("mean", "std", "p5", "p50", "p95", "baseline",
                  "p_value_net_pnl", "p_value_expectancy_r"):
        assert label in labels
    # Baseline trades written; manifest records seeds + no null trades.
    assert Path(result["Trades_Path"]).exists()
    manifest = json.loads(Path(result["Manifest_Path"]).read_text(encoding="utf-8"))
    assert manifest["ablation_null"]["seeds"] == [1, 2, 3]
    assert manifest["ablation_null"]["null_trades_written"] is False
    assert manifest["config"]["crt_config"]["ablation_matched_entry"] is True


def test_multi_seed_validation_fails_before_outputs(tmp_path):
    data = _write_random_walk_parquet(str(tmp_path / "rw.parquet"), n=600)
    trades_out = tmp_path / "trades.csv"
    trades_out.write_text("sentinel\n", encoding="utf-8")
    common = dict(data=data, crt_model="v2_3candle", entry_mode="c3_open",
                  trades_out=str(trades_out),
                  summary_out=str(tmp_path / "summary.csv"), show_ui=False)
    with pytest.raises(ValueError, match="duplicates"):
        run_backtest(ablation_seeds=[1, 1], **common)
    with pytest.raises(ValueError, match="non-empty"):
        run_backtest(ablation_seeds=[], **common)
    with pytest.raises(ValueError, match="cannot be combined"):
        run_backtest(ablation_seeds=[1], split_ratio=0.7, **common)
    assert trades_out.read_text(encoding="utf-8") == "sentinel\n"


# ---------------------------------------------------------------------------
# Train/OOS split
# ---------------------------------------------------------------------------

def test_split_70_30_with_warmup(tmp_path):
    n = 20160  # 14 days of M1
    data = _write_random_walk_parquet(str(tmp_path / "rw.parquet"), n=n)
    result = run_backtest(
        data=data, crt_model="v2_3candle", entry_mode="c3_open", min_rr=0.5,
        split_ratio=0.7, split_warmup_days=2.0, batch_size=4096, max_rss_mb=100000,
        trades_out=str(tmp_path / "trades.csv"),
        summary_out=str(tmp_path / "summary.csv"), show_ui=False,
    )
    end_ts = BASE_TS + (n - 1) * 60
    expected_boundary = int(BASE_TS + 0.7 * (end_ts - BASE_TS))
    assert result["Split_Boundary_TS"] == expected_boundary
    # Train: ts < boundary. OOS: warmup 2d (2880 bars) + live remainder.
    assert result["Train"]["Bars_Processed"] == 14112
    assert result["OOS"]["Bars_Processed"] == 8928
    assert result["Train"]["Trades"] > 0 and result["OOS"]["Trades"] > 0

    rows = list(csv.DictReader(open(result["Summary_Path"], encoding="utf-8")))
    assert [r["Segment"] for r in rows] == ["Train", "OOS"]

    for segment in ("Train", "OOS"):
        path = Path(result["Trades_Paths"][segment])
        assert path.exists() and path.name == f"trades_{segment.lower()}.csv"
    oos_trades = list(csv.DictReader(
        open(result["Trades_Paths"]["OOS"], encoding="utf-8")))
    assert oos_trades
    # Warmup suppression: no OOS entry before the boundary.
    assert all(int(r["Entry_TS"]) >= expected_boundary for r in oos_trades)
    train_trades = list(csv.DictReader(
        open(result["Trades_Paths"]["Train"], encoding="utf-8")))
    assert all(int(r["Entry_TS"]) < expected_boundary for r in train_trades)

    manifest = json.loads(Path(result["Manifest_Path"]).read_text(encoding="utf-8"))
    assert manifest["split"]["boundary_ts"] == expected_boundary
    assert manifest["split"]["ratio"] == 0.7
    assert manifest["split"]["warmup_days"] == 2.0
    assert set(manifest["headline"]) == {"Train", "OOS"}


def test_split_validation(tmp_path):
    data = _write_random_walk_parquet(str(tmp_path / "rw.parquet"), n=600)
    common = dict(data=data, trades_out=str(tmp_path / "t.csv"),
                  summary_out=str(tmp_path / "s.csv"), show_ui=False)
    for bad in (1.0, 1.5, -0.5):
        with pytest.raises(ValueError, match="split_ratio"):
            run_backtest(split_ratio=bad, **common)
    with pytest.raises(ValueError, match="split_warmup_days"):
        run_backtest(split_warmup_days=1.0, **common)
    with pytest.raises(ValueError, match="split_warmup_days"):
        run_backtest(split_ratio=0.7, split_warmup_days=-1.0, **common)


# ---------------------------------------------------------------------------
# Manifests & non-overwriting outputs
# ---------------------------------------------------------------------------

def test_manifest_contents_and_hash_stability(tmp_path):
    data = _write_random_walk_parquet(str(tmp_path / "rw.parquet"), n=3000)
    common = dict(data=data, batch_size=4096, max_rss_mb=100000, show_ui=False)
    r1 = run_backtest(trades_out=str(tmp_path / "t1.csv"),
                      summary_out=str(tmp_path / "s1.csv"), **common)
    manifest = json.loads(Path(r1["Manifest_Path"]).read_text(encoding="utf-8"))
    assert manifest["run_id"] == r1["Run_Id"]
    assert manifest["config_hash"] == r1["Config_Hash"]
    assert "git_sha" in manifest and manifest["git_sha"]
    fp = manifest["data_fingerprint"]
    assert fp["sha256"] == hashlib.sha256(Path(data).read_bytes()).hexdigest()
    assert fp["size_bytes"] == Path(data).stat().st_size
    assert manifest["outputs"]["summary"] == r1["Summary_Path"]
    assert manifest["headline"]["Full"]["Trades"] == r1["Trades"]

    # Same config (same output paths requested) -> same config hash.
    r2 = run_backtest(trades_out=str(tmp_path / "t1.csv"),
                      summary_out=str(tmp_path / "s1.csv"), **common)
    assert r2["Config_Hash"] == r1["Config_Hash"]
    # Changed parameter -> different hash.
    r3 = run_backtest(trades_out=str(tmp_path / "t3.csv"),
                      summary_out=str(tmp_path / "s3.csv"), min_rr=2.0, **common)
    assert r3["Config_Hash"] != r1["Config_Hash"]


def test_outputs_never_overwrite(tmp_path):
    data = _write_random_walk_parquet(str(tmp_path / "rw.parquet"), n=3000)
    trades_out = str(tmp_path / "trades.csv")
    summary_out = str(tmp_path / "summary.csv")
    common = dict(data=data, trades_out=trades_out, summary_out=summary_out,
                  batch_size=4096, max_rss_mb=100000, show_ui=False)
    r1 = run_backtest(**common)
    first_trades = Path(r1["Trades_Path"]).read_bytes()
    first_summary = Path(r1["Summary_Path"]).read_bytes()
    first_manifest = Path(r1["Manifest_Path"]).read_bytes()

    r2 = run_backtest(**common)
    assert r2["Trades_Path"] != r1["Trades_Path"]
    assert r2["Summary_Path"] != r1["Summary_Path"]
    assert r2["Manifest_Path"] != r1["Manifest_Path"]
    assert r2["Run_Id"] in r2["Trades_Path"]
    # First run's files untouched.
    assert Path(r1["Trades_Path"]).read_bytes() == first_trades
    assert Path(r1["Summary_Path"]).read_bytes() == first_summary
    assert Path(r1["Manifest_Path"]).read_bytes() == first_manifest
    # Summary has the Segment column with a Full row.
    rows = list(csv.DictReader(open(r1["Summary_Path"], encoding="utf-8")))
    assert [r["Segment"] for r in rows] == ["Full"]
