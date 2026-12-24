from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.account_telemetry import load_cached_brain_account_telemetry
from worldquant_brain.alpha_factory_v2 import is_usable_numeric_field
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.fastexpr_linter import _GENIUS_ONLY_OPS, lint_fastexpr
from worldquant_brain.multi_sim_client import is_non_numeric_metadata_field


def test_p564_metadata_field_filter_blocks_fnd110_calendar_and_ids() -> None:
    for bad in (
        "fnd110_calendar_year",
        "VEC:fnd110_period_start",
        "fnd110_period_end",
        "fnd110_fiscal_period",
        "fnd110_revision_number",
        "fnd110_preliminary",
        "fnd110_original_value",
        "fnd110_metric",
        "fnd110_metric_fast_d1",
        "fnd6_adesinda_curcd",
        "anl69_ptp_most_recent_period_end_dt",
    ):
        assert is_non_numeric_metadata_field(bad) is True, bad
        assert is_usable_numeric_field(bad) is False, bad
    for good in ("fnd6_ebitda", "fnd6_che", "cashflow_op", "fnd6_at", "close"):
        assert is_non_numeric_metadata_field(good) is False, good
        assert is_usable_numeric_field(good) is True, good


def test_p564_crypto_feedback_excludes_statarb_and_orphan_sweep(tmp_path: Path) -> None:
    import sqlite3
    from quant_core.continuous_feedback_engine import _read_crypto_live_stats_with_hygiene

    db_p = tmp_path / "system_state.db"
    con = sqlite3.connect(str(db_p))
    con.execute(
        "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, symbol TEXT, action TEXT, pnl REAL, exchange_order_id TEXT, price REAL, amount REAL, reason TEXT)"
    )
    rows = [
        ("SUI/USDT", "CLOSE", -3.23, "e1", 0.58, 337.0, "statarb_rebalance"),
        ("SUI/USDT", "CLOSE_SHORT", -8.35, "e2", 0.56, 593.4, "statarb_leg_stop_loss"),
        ("SUI/USDT", "CLOSE_LONG", -8.19, "e3", 0.59, 531.2, "statarb_leg_usdt_stop_loss"),
        ("SOL/USDT", "CLOSE", -1.13, "e4", 57.01, 39.67, "ORPHAN_SWEEP:orphan_sweep_SOL"),
        ("ETH/USDT", "CLOSE", 12.50, "e5", 1560.0, 0.5, "CONTINUOUS_MAKER_REBALANCE"),
    ]
    con.executemany(
        "INSERT INTO trade_logs (symbol, action, pnl, exchange_order_id, price, amount, reason) VALUES (?,?,?,?,?,?,?)",
        rows,
    )
    con.commit()
    con.close()
    _src, stats, _ft, _dd = _read_crypto_live_stats_with_hygiene(tmp_path)
    assert "SUI/USDT" not in stats
    assert "SOL/USDT" not in stats
    assert "ETH/USDT" in stats and stats["ETH/USDT"]["net_pnl_usdt"] == 12.5


def test_p564_gold_vs_bronze_genius_ops_parity() -> None:
    res_gold = lint_fastexpr(
        "group_rank(ts_skewness(close, 20), subindustry)",
        {"region": "USA", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04},
        consultant_mode=True,
    )
    assert res_gold["ok"] is True
    res_bronze = lint_fastexpr("group_cartesian_product(sector, industry)", consultant_mode=False)
    assert res_bronze["ok"] is False and "FE09" in res_bronze["rules_triggered"]


def test_p564_load_cached_telemetry_picks_freshest(tmp_path: Path) -> None:
    local_dir = tmp_path / "state"
    dp_dir = tmp_path / "data_persistence"
    local_dir.mkdir(exist_ok=True)
    dp_dir.mkdir(exist_ok=True)
    (dp_dir / "brain_account_telemetry.json").write_text(
        json.dumps({"ok": True, "fetched_ts": 1000.0, "alpha_count": 28}),
        encoding="utf-8",
    )
    (local_dir / "brain_account_telemetry.json").write_text(
        json.dumps({"ok": True, "fetched_ts": 2000.0, "alpha_count": 37}),
        encoding="utf-8",
    )
    snap = load_cached_brain_account_telemetry(root=tmp_path, state_dir=local_dir)
    assert snap["alpha_count"] == 37


def test_p564_evq_exclude_regions_keeps_usa_d0(tmp_path: Path) -> None:
    q = SQLiteEVPriorityQueue(tmp_path / "evq.db")
    try:
        q.enqueue_batch([
            {
                "expression": "group_rank(ts_zscore(close, 20), subindustry)",
                "region": "DEU",
                "delay": 1,
                "universe": "TOP500",
                "ev_per_sec": 0.99,
                "settings": {"region": "DEU", "delay": 1, "universe": "TOP500", "simulationMode": "QUICK"},
            },
            {
                "expression": "group_rank(ts_zscore(cashflow_op, 40), subindustry)",
                "region": "USA",
                "delay": 0,
                "universe": "TOP3000",
                "ev_per_sec": 0.50,
                "settings": {"region": "USA", "delay": 0, "universe": "TOP3000", "simulationMode": "QUICK"},
            },
        ])
        picked = q.pop_top_slots(n_slots=4, homogeneous_region=True, exclude_regions=["DEU", "USA"])
        assert len(picked) == 1
        assert picked[0]["region"] == "USA"
        assert picked[0]["delay"] == 0
    finally:
        q.close()


def test_p564_two_stage_funnel_passes_consultant_mode() -> None:
    src = (ROOT / "worldquant_brain" / "two_stage_funnel.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        if "lint_fastexpr(" in line and "def lint_fastexpr" not in line and "import lint_fastexpr" not in line:
            assert "consultant_mode=" in line, line
