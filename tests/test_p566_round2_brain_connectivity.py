from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p566_whitespace_discovery_uses_ok_key_and_blocks_ind_statistical_and_amr(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.whitespace_discovery import REGION_UNIVERSE_DEFAULTS, run_whitespace_discovery

    monkeypatch.setenv("BRAIN_SKIP_AMR_400", "true")
    assert REGION_UNIVERSE_DEFAULTS["DEU"] == ("TOP500", "OFF")
    assert REGION_UNIVERSE_DEFAULTS["GBR"] == ("TOP700", "OFF")

    vp = tmp_path / "alpha_vault.json"
    vp.write_text(json.dumps({"submitted": [], "consultant_reserve": []}), encoding="utf-8")
    sp = tmp_path / "seeds.json"
    sp.write_text(
        json.dumps(
            {
                "seeds": [
                    {
                        "expression": "winsorize(zscore(ts_rank(divide(volume, add(adv20, 1.0)), 20)), std=3.0)",
                        "settings": {"region": "IND", "delay": 1, "universe": "TOP500", "neutralization": "STATISTICAL", "decay": 4},
                        "dataset_id": "pv1",
                    },
                    {
                        "expression": "rank(ts_delta(close, 5))",
                        "settings": {"region": "AMR", "delay": 1, "universe": "TOP600", "neutralization": "SUBINDUSTRY", "decay": 4},
                        "dataset_id": "pv1",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    dbp = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(dbp))
    conn.execute("CREATE TABLE funnel_reference_db (expression TEXT, settings_json TEXT, reason TEXT, sharpe REAL, fitness REAL, outcome TEXT)")
    conn.execute(
        "INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?, ?, ?)",
        ("group_rank(ts_delta(close, 5), industry)", json.dumps({"region": "USA", "delay": 1, "decay": 3, "neutralization": "INDUSTRY"}), "LOW_FITNESS", 1.9, 1.1, "NEAR_MISS"),
    )
    conn.commit()
    conn.close()
    qdb = tmp_path / "evq.db"
    with patch("worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate", return_value={"surrogate_active": False}), patch("worldquant_brain.d0_and_ast_engine.generate_usa_d0_candidates", return_value=[]):
        rep = run_whitespace_discovery(vault_json=vp, seeds_json=sp, ev_queue_db=qdb, db_path=dbp, max_per_deficit=4, max_total_enqueue=12)
    assert rep["ok"] is True
    assert "AMR_D1" not in rep["by_target"]
    qconn = sqlite3.connect(str(qdb))
    ind_rows = qconn.execute("SELECT neutralization FROM ev_priority_queue WHERE region = 'IND'").fetchall()
    d0_nm = qconn.execute("SELECT source FROM ev_priority_queue WHERE region = 'USA' AND delay = 0 AND source = 'NEAR_MISS_PORT_USA_D1_TO_D0'").fetchall()
    qconn.close()
    assert ind_rows and all(r[0] != "STATISTICAL" for r in ind_rows)
    assert len(d0_nm) == 1


def test_p566_post_mortem_repair_universes_and_shared_constants_live_ops_gate() -> None:
    from worldquant_brain.post_mortem_repair import _DEFAULT_UNIVERSE_BY_REGION
    from worldquant_brain.shared_constants import TEMPLATE_ALLOWED_EXTRA_OPERATORS, get_effective_gold_operators

    assert _DEFAULT_UNIVERSE_BY_REGION["GBR"] == "TOP700"
    assert _DEFAULT_UNIVERSE_BY_REGION["DEU"] == "TOP500"
    eff_ops = get_effective_gold_operators()
    locked_extras = TEMPLATE_ALLOWED_EXTRA_OPERATORS - {"tail", "pasteurize"}
    assert len(eff_ops & locked_extras) == 0


def test_p566_ai_tuned_loader_persists_cursor_to_sqlite(tmp_path: Path) -> None:
    from worldquant_brain import ai_tuned_pool_loader as loader

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True, exist_ok=True)
    items = [
        {
            "expression": f"group_rank(ts_delta(close, {5 + (i % 10)}) + ts_rank(volume, {20 + (i % 15)}), subindustry)",
            "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "decay": 6, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"},
            "dataset_id": "pv1",
        }
        for i in range(1600)
    ]
    (pool_dir / "ai_tuned_batch_master.json").write_text(json.dumps({"batch_id": "master_test", "candidates": items}), encoding="utf-8")
    dbp = tmp_path / "alpha_vault.db"
    loader._RAW_LARGE_BATCH_CURSOR.clear()
    loader._RAW_LARGE_BATCH_CACHE.clear()
    loader.load_ai_tuned_pool_batch(db_path=dbp, pool_dir=pool_dir, limit=10)
    conn = sqlite3.connect(str(dbp))
    rows = conn.execute("SELECT cache_key, cursor_pos FROM ai_tuned_cursor").fetchall()
    conn.close()
    assert len(rows) == 1
    assert int(rows[0][1]) > 0


def test_p566_export_crypto_pnl_fee_bps_inferred_maker_ratio(tmp_path: Path) -> None:
    from scripts.export_crypto_pnl_to_drive import read_sqlite_pnl_summary

    dbp = tmp_path / "system_state.db"
    conn = sqlite3.connect(str(dbp))
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, reason TEXT, timestamp TEXT)")
    conn.execute("INSERT INTO orders VALUES (1, 'O1', 'ETH/USDT', 'SELL', 'LIMIT', 1500, 1.0, 1500.0, 0.30, 'FILLED', 'rebal', '2026-12-23 00:00:00')")
    conn.execute("INSERT INTO orders VALUES (2, 'O2', 'LINK/USDT', 'SELL', 'LIMIT', 7.5, 100.0, 750.0, 0.375, 'FILLED', 'rebal', '2026-12-23 00:01:00')")
    conn.commit()
    conn.close()
    sq = read_sqlite_pnl_summary(dbp)
    assert sq["rolling_fill_source"] == "sqlite_orders_fee_bps_inferred"
    assert sq["rolling_maker_fills"] == 1
    assert sq["rolling_taker_fills"] == 1
    assert sq["rolling_maker_ratio_pct"] == 50.0
    assert abs(sq["rolling_avg_fee_bps"] - 3.0) < 0.01
