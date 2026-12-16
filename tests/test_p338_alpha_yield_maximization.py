from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2


def test_ingest_results_asi_and_chn_define_margin_and_enqueue_ladder_rescue(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    afv2 = AlphaFactoryV2(db_path, batch_size=10)
    summary = afv2.ingest_results(
        [
            {
                "success": True,
                "alpha_id": "asi_win_1",
                "expression": "group_rank(ts_rank(fnd86_earnings_score, 20), industry)",
                "dataset_id": "fundamental86",
                "archetype": "S1_CROSS_DS",
                "sharpe": 1.72,
                "fitness": 1.15,
                "turnover": 0.14,
                "margin": 0.0022,
                "failed_checks": [],
                "checks_passed": True,
                "corr_passed": True,
                "settings": {
                    "region": "ASI",
                    "universe": "MINVOL1M",
                    "delay": 1,
                    "decay": 4,
                    "neutralization": "COUNTRY",
                    "maxTrade": "ON",
                    "simulationMode": "QUICK",
                },
            },
            {
                "success": True,
                "alpha_id": "ind_ladder_1",
                "expression": "group_rank(vector_neut(ts_rank(ts_backfill(fnd86_relative_valuation_score, 20), 126), ts_rank(close / (ts_delay(close, 20) + 0.0001), 63)), subindustry)",
                "dataset_id": "fundamental86_x_analyst_base_ref",
                "archetype": "S1_CROSS_DS",
                "sharpe": 2.33,
                "fitness": 2.03,
                "turnover": 0.142,
                "margin": 0.0012,
                "failed_checks": ["IS_LADDER_SHARPE"],
                "checks_passed": False,
                "corr_passed": True,
                "settings": {
                    "region": "IND",
                    "universe": "TOP500",
                    "delay": 1,
                    "decay": 6,
                    "neutralization": "SECTOR",
                    "maxTrade": "OFF",
                    "simulationMode": "QUICK",
                },
            },
        ]
    )
    assert summary["promoted_full"] >= 1
    assert summary["stage2_enqueued"] >= 4
    with closing(sqlite3.connect(str(db_path))) as conn:
        rows = conn.execute("SELECT queue_type, region, archetype FROM afv2_queue WHERE status='PENDING'").fetchall()
    assert ("FULL_PROMOTE", "ASI", "S1_CROSS_DS") in rows
    ind_archs = {r[2] for r in rows if r[0] == "STAGE2_EXPLOIT" and r[1] == "IND"}
    assert "S2_LADDER_DECAY6" in ind_archs
    assert "S2_LADDER_MEAN8" in ind_archs


def test_stage1_prioritizes_multi_pair_cross_ds_and_caps_hybrid(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    afv2 = AlphaFactoryV2(db_path, batch_size=10)
    ds_fields = {
        "model176": ["mdl176_energy_efficiency", "mdl176_alpha_a", "mdl176_alpha_b", "mdl176_alpha_c"],
        "fundamental86": ["fnd86_earnings_score", "fnd86_relative_valuation_score", "fnd86_risk_score"],
        "risk68": ["rsk68_beta", "rsk68_residual_return", "rsk68_weight_edadv"],
    }
    batch = afv2._build_stage1_discovery_batch("IND", ds_fields, batch_size=10, forced_neut="SECTOR", forced_decay=6)
    assert len(batch) == 10
    cross_count = sum(1 for item in batch if item.get("archetype") == "S1_CROSS_DS")
    hyb_count = sum(1 for item in batch if item.get("archetype") == "S1_HYBRID_065_035")
    assert cross_count >= 6
    assert hyb_count <= 2


def test_ai_tuned_loader_exclude_regions_skips_cold_region(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "batch_id": "20261216_0900",
        "candidates": [
            {
                "expression": "group_rank(ts_zscore(close / open, 20), subindustry)",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
                "priority": 100,
            },
            {
                "expression": "group_rank(ts_zscore(close / open, 10), industry)",
                "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "neutralization": "SECTOR"},
                "priority": 80,
            },
        ],
    }
    (pool_dir / "ai_tuned_batch_20261216_0900.json").write_text(json.dumps(payload), encoding="utf-8")
    picked = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir, exclude_regions=["USA"])
    assert len(picked) == 1
    assert picked[0]["settings"]["region"] == "IND"


def test_ai_tuned_loader_date_ordering_prefers_20261216_over_labs_20261213(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    (pool_dir / "ai_tuned_batch_labs_20261213_0100.json").write_text(
        json.dumps([{"expression": "group_rank(ts_zscore(close / open, 5), industry)", "settings": {"region": "GBR", "universe": "TOP700", "delay": 1, "neutralization": "INDUSTRY"}, "priority": 900}]),
        encoding="utf-8",
    )
    (pool_dir / "ai_tuned_batch_20261216_0100.json").write_text(
        json.dumps([{"expression": "group_rank(ts_zscore(close / open, 20), industry)", "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "neutralization": "SECTOR"}, "priority": 50}]),
        encoding="utf-8",
    )
    picked = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(picked) == 1
    assert picked[0]["settings"]["region"] == "IND"


def test_ingest_results_requeues_multi_sim_timeout_to_pending(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    afv2 = AlphaFactoryV2(db_path, batch_size=6)
    sett = {
        "region": "IND",
        "universe": "TOP500",
        "delay": 1,
        "decay": 6,
        "neutralization": "SECTOR",
        "nanHandling": "ON",
        "maxTrade": "OFF",
        "simulationMode": "QUICK",
    }
    with afv2._connect() as conn:
        assert afv2._enqueue_item(
            conn,
            queue_type="STAGE2_EXPLOIT",
            expr="ts_decay_linear(rank(fnd86_relative_valuation_score), 6)",
            settings=sett,
            priority=3.0,
            dataset_id="fundamental86",
            archetype="S2_LADDER_DECAY6",
        )
    popped = afv2._pop_homogeneous_queue_batch(("STAGE2_EXPLOIT",), batch_size=6)
    assert len(popped) == 1
    item = popped[0]
    afv2.ingest_results(
        [
            {
                "success": False,
                "status": "FAILED",
                "expression": item["expression"],
                "settings": item["settings"],
                "dataset_id": item["dataset_id"],
                "archetype": item["archetype"],
                "_afv2_sim_hash": item["_afv2_sim_hash"],
                "error": "MULTI_SIM_TIMEOUT (progress=0.35)",
            }
        ]
    )
    with closing(sqlite3.connect(str(db_path))) as conn:
        st = conn.execute("SELECT status FROM afv2_queue WHERE sim_hash = ?", (item["_afv2_sim_hash"],)).fetchone()
    assert st is not None and st[0] == "PENDING"


def test_ingest_results_enqueues_conc_weight_stage2_cure(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    afv2 = AlphaFactoryV2(db_path, batch_size=6)
    ing = afv2.ingest_results(
        [
            {
                "success": True,
                "alpha_id": "GBRCONC1",
                "expression": "rank(ts_backfill(vec_stddev(mdl307_sales_pct_axj), 60))",
                "settings": {"region": "GBR", "universe": "TOP700", "delay": 1, "decay": 8, "neutralization": "STATISTICAL", "simulationMode": "QUICK"},
                "dataset_id": "model307",
                "archetype": "S1_SINGLE",
                "stage": "STAGE1",
                "sharpe": 3.69,
                "fitness": 3.50,
                "turnover": 0.092,
                "margin": 0.0025,
                "failed_checks": ["CONCENTRATED_WEIGHT", "LOW_SUB_UNIVERSE_SHARPE"],
            }
        ]
    )
    assert ing["stage2_enqueued"] >= 2
    with closing(sqlite3.connect(str(db_path))) as conn:
        rows = conn.execute(
            "SELECT archetype, settings_json FROM afv2_queue WHERE queue_type='STAGE2_EXPLOIT'"
        ).fetchall()
    conc_rows = {r[0]: json.loads(r[1]) for r in rows if str(r[0]).startswith("S2_CONC_")}
    assert {"S2_CONC_GAUSS", "S2_CONC_IND"} <= set(conc_rows.keys())
    assert conc_rows["S2_CONC_GAUSS"]["truncation"] == 0.03


def test_ucb_does_not_ban_high_hit_quick_datasets_and_blocks_meta_strong_field(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    afv2 = AlphaFactoryV2(db_path, batch_size=6)
    with afv2._connect() as conn:
        conn.execute(
            "INSERT INTO afv2_bandit_arms VALUES ('USA|model240|A01', 'USA', 'model240', 'A01', 80, 50, 0, 75.0, 0.0, '2026-12-16')"
        )
        conn.commit()
        ranked = afv2._ucb_rank_datasets(conn, "USA", ["analyst45", "model240"])
    assert ranked[0] == "model240"

    afv2.ingest_results(
        [
            {
                "success": True,
                "alpha_id": "META1",
                "expression": "rank(cashflow_op / cap)",
                "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "decay": 4, "neutralization": "SECTOR", "simulationMode": "QUICK"},
                "dataset_id": "model313",
                "archetype": "KB_RUNTIME_SEED",
                "_primary_field": "v78_v79_mega_literature_integration",
                "stage": "STAGE1",
                "sharpe": 2.17,
                "fitness": 1.52,
                "turnover": 0.02,
                "margin": 0.002,
            }
        ]
    )
    with closing(sqlite3.connect(str(db_path))) as conn:
        bad = conn.execute("SELECT field_name FROM afv2_strong_fields").fetchall()
    assert bad == []


def test_miner_service_topup_caps_batch_at_safe_size() -> None:
    ms_src = (Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert 'BRAIN_MULTI_SIM_SAFE_BATCH_SIZE' in ms_src
    assert '_target_lim = min(eff_batch, _safe_cap)' in ms_src
    assert '_promo_lim = min(eff_batch, _safe_cap)' in ms_src


