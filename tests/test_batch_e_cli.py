"""Batch E piece 4: CLI/runner wiring for v3_htf + integration smoke.

Run: python -m pytest tests/test_batch_e_cli.py -q
Synthetic random-walk data only: plumbing verification, no alpha claim.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from backtest import run_backtest

BASE_TS = 1704067200  # 2024-01-01 00:00 UTC (Monday)


def _write_parquet(path, n=43200, seed=11):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.35, n)
    close = 2000.0 + np.cumsum(steps)
    open_ = np.empty(n)
    open_[0] = 2000.0
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) + rng.uniform(0, 0.5, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.5, n)
    ts = np.array([BASE_TS + i * 60 for i in range(n)], dtype=np.int64)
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
                schema=schema))
    del ts, open_, high, low, close, steps
    pa.default_memory_pool().release_unused()
    return path


def _common(tmp_path, data, **over):
    kw = dict(
        data=data, symbol="XAUUSD", crt_model="v3_htf",
        entry_mode="fvg_limit", session_filter="london_ny", min_rr=1.5,
        batch_size=4096, max_rss_mb=100000, show_ui=False,
        trades_out=str(tmp_path / "trades.csv"),
        summary_out=str(tmp_path / "summary.csv"),
    )
    kw.update(over)
    return kw


def test_v3_baseline_run_outputs(tmp_path):
    data = _write_parquet(str(tmp_path / "rw.parquet"))
    result = run_backtest(**_common(tmp_path, data))
    assert result["Funnel_Pairs_Evaluated"] > 0
    assert "Rejected_V3_POE" in result
    header = next(csv.reader(open(result["Trades_Path"], encoding="utf-8")))
    for col in ("HTF_Depth", "Bias_Score", "Pool_Kind",
                "Sweep_Depth_Bps", "FVG_TF"):
        assert col in header
    summary_header = next(csv.reader(
        open(result["Summary_Path"], encoding="utf-8")))
    assert "Rejected_V3_No_FVG" in summary_header
    manifest = json.loads(Path(result["Manifest_Path"]).read_text())
    assert manifest["config"]["crt_config"]["crt_model"] == "v3_htf"


def test_v3_split_60_40(tmp_path):
    data = _write_parquet(str(tmp_path / "rw.parquet"))
    result = run_backtest(**_common(
        tmp_path, data, split_ratio=0.6, split_warmup_days=7))
    rows = list(csv.reader(open(result["Summary_Path"], encoding="utf-8")))
    assert [r[0] for r in rows[1:]] == ["Train", "OOS"]


def test_v3_matched_null_seeds_and_ablation_toggle(tmp_path):
    data = _write_parquet(str(tmp_path / "rw.parquet"))
    loose = dict(v3_no_bias=True, v3_no_poe=True, v3_no_fvg=True,
                 v3_no_killzone=True, v3_no_friction_floors=True,
                 min_rr=1.0)
    result = run_backtest(**_common(tmp_path, data, ablation_seeds=[1, 2],
                                    **loose))
    null = result["Ablation_Null"]
    assert [r["Seed"] for r in null["seeds"]] == [1, 2]
    for metric in ("Net_PnL", "Expectancy_R"):
        assert 0.0 < null["p_values"][metric] <= 1.0
    # Raw-stop ablation arm runs on identical plumbing.
    result2 = run_backtest(**_common(
        tmp_path, data, v3_raw_stop=True,
        trades_out=str(tmp_path / "t2.csv"),
        summary_out=str(tmp_path / "s2.csv"), **loose))
    assert result2["Funnel_Pairs_Evaluated"] > 0


def test_v3_toggle_inapplicable_on_v2_via_runner(tmp_path):
    data = _write_parquet(str(tmp_path / "rw.parquet"), n=600)
    with pytest.raises(ValueError, match="v3_no_bias"):
        run_backtest(**_common(tmp_path, data, crt_model="v2_3candle",
                               entry_mode="c3_open", v3_no_bias=True))
