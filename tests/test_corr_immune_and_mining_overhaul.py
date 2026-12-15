"""Tests for correlation immunity, PnL failure firewall, AI-tuned cross-region filtering, and Stage-2 orthogonalization."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from worldquant_brain.active_pnl_cache import ActivePnlCache
from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.corr_immune import (
    CorrImmuneTracker,
    core_signal_signature,
    is_expression_region_compatible,
    purge_stale_corr_clones,
)
from worldquant_brain.miner_service import dedup_and_filter_dispatch_batch


def test_core_signal_signature_strips_cosmetic_wrappers() -> None:
    base = "ts_regression(ts_backfill(annualized_pd_10_year_jc7, 20), vec_avg(mdl176_energy_efficiency), 60, lag=0, rettype=0)"
    w1 = f"ts_target_tvr_decay(group_rank({base}, industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"
    w2 = f"winsorize(group_rank(group_rank({base}, industry), subindustry), std=3)"
    w3 = f"hump(quantile(signed_power(rank({base}), 1.35), driver=gaussian, sigma=1.0), hump=0.002)"
    assert core_signal_signature(w1) == core_signal_signature(w2) == core_signal_signature(w3)


def test_cross_region_field_compatibility_blocks_usa_only_field_on_eur(tmp_path: Path) -> None:
    fc = tmp_path / "region_fields_cache.json"
    fc.write_text(
        json.dumps(
            {
                "regions": {
                    "USA": {"model53": ["annualized_pd_10_year_jc7"], "pv1": ["close", "returns"]},
                    "EUR": {
                        "pv1": ["close", "returns"],
                        "analyst8": ["anl8_value"],
                        "model1": ["m1_sig"],
                        "fundamental_core": ["eps"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    from worldquant_brain.corr_immune import load_region_field_index

    idx = load_region_field_index(cache_path=fc)
    ok_usa, _ = is_expression_region_compatible("USA", "rank(ts_backfill(annualized_pd_10_year_jc7, 20))", idx)
    ok_eur, reason_eur = is_expression_region_compatible("EUR", "rank(ts_backfill(annualized_pd_10_year_jc7, 20))", idx)
    ok_pv_eur, _ = is_expression_region_compatible("EUR", "rank(-ts_delta(close, 5))", idx)
    assert ok_usa is True
    assert ok_eur is False and "CROSS_REGION_FIELD_MISMATCH" in reason_eur
    assert ok_pv_eur is True


def test_corr_immune_blocks_cosmetic_clones_and_purges_queue(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    fac = AlphaFactoryV2(db_p)
    core = "ts_regression(winsorize(rank(ts_backfill(anl4_afv4_eps, 20)), std=3.5), winsorize(rank(ts_backfill(mdl176_eff, 20)), std=3.5), 60, lag=0, rettype=0)"
    with fac._connect() as conn:
        conn.execute(
            """
            CREATE TABLE brain_candidate_pool (
                alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL,
                fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL,
                score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE qualified_alpha_archive (
                alpha_id TEXT PRIMARY KEY, expression TEXT, settings_json TEXT,
                sharpe REAL, fitness REAL, turnover REAL, margin REAL, submit_status TEXT
            )
            """
        )
        for idx in range(2):
            aid = f"FC{idx}"
            conn.execute(
                "INSERT INTO brain_candidate_pool VALUES (?, ?, 2.1, 1.8, 0.12, 0.002, 2.0, '2026-12-15', 'FAILED_CORR', '2026-12-15')",
                (aid, f"ts_decay_linear(group_rank({core}, industry), {idx + 5})"),
            )
            conn.execute(
                "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, 2.1, 1.8, 0.12, 0.002, 'FAILED_CORR')",
                (aid, core, json.dumps({"region": "USA", "neutralization": "SUBINDUSTRY"})),
            )
        conn.execute(
            "INSERT INTO afv2_queue (sim_hash, queue_type, region, universe, delay, sim_mode, priority, dataset_id, archetype, expression, settings_json, status, created_at) "
            "VALUES ('h1', 'HEALER', 'USA', 'TOP3000', 1, 'FULL', 140.0, 'corr_rescue', 'DB_CORR_GAUSS_HUMP', ?, ?, 'PENDING', '2026-12-15')",
            (f"hump(quantile({core}, driver=gaussian, sigma=1.0), hump=0.002)", json.dumps({"region": "USA", "neutralization": "SUBINDUSTRY"})),
        )
        conn.commit()

    tracker = CorrImmuneTracker(db_p)
    blocked_cosm, _ = tracker.should_block_candidate(
        "USA",
        f"winsorize(group_rank({core}, industry), std=3)",
        is_rescue=True,
        neutralization="SUBINDUSTRY",
    )
    allowed_orth, _ = tracker.should_block_candidate(
        "USA",
        f"group_neutralize(vector_neut(winsorize(rank({core}), std=3.5), rank(returns)), industry)",
        is_rescue=True,
        neutralization="CROWDING",
    )
    assert blocked_cosm is True
    assert allowed_orth is False

    purged = purge_stale_corr_clones(db_p)
    assert purged == 1


def test_active_and_failed_corr_pnl_firewall_and_region_repair(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    cache = ActivePnlCache(db_p)
    with sqlite3.connect(db_p) as conn:
        conn.execute(
            "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT, created_at TEXT, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)"
        )
        conn.execute(
            "INSERT INTO brain_daily_submissions VALUES ('ASI_A1', '2026-12-14', '2026-12-14', 'POWER_POOL_COMBINED', 'ASI', 1, 'analyst')"
        )
        conn.commit()

    cum_pnl = [float(i * 1.5 + ((i % 5) - 2) * 0.4) for i in range(60)]
    cache.upsert_cumulative_pnl("ASI_A1", "USA", cum_pnl, delay=1, is_power_pool=False)
    repaired = cache.repair_regions_from_submissions()
    assert repaired == 1

    asi_corr, asi_id = cache.max_local_self_correlation(cum_pnl, region="ASI", delay=1)
    usa_corr, _ = cache.max_local_self_correlation(cum_pnl, region="USA", delay=1)
    assert asi_id == "ASI_A1" and asi_corr > 0.99
    assert usa_corr == 0.0

    cache.upsert_failed_corr_pnl("PC_FAIL_1", "EUR", cum_pnl, delay=1, fail_kind="PROD_CORRELATION")
    risk = cache.max_local_corr_risk(cum_pnl, region="EUR", delay=1)
    assert risk["prod_cluster_alpha_id"] == "PC_FAIL_1"
    assert risk["prod_cluster_max_corr"] > 0.99


def test_dedup_caps_batch_core_signal_clones_and_afv2_stage2_orthogonalizes(tmp_path: Path) -> None:
    batch = [
        {
            "expression": f"ts_decay_linear(group_rank(close / (vwap + 0.01), industry), {d})",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": d, "simulationMode": "FULL"},
            "stage": "AI_TUNED_RESCUE",
        }
        for d in (4, 6, 8, 10)
    ]
    kept, dropped = dedup_and_filter_dispatch_batch(batch, seen_exact_keys=set(), blocked_region_skeletons=set())
    assert len(kept) == 2
    assert dropped == 2

    db_p = tmp_path / "afv2.db"
    fac = AlphaFactoryV2(db_p)
    ing = fac.ingest_results(
        [
            {
                "success": True,
                "alpha_id": "Q1",
                "expression": "group_rank(ts_delta(eps, 5), industry)",
                "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "decay": 4, "neutralization": "COUNTRY", "simulationMode": "QUICK"},
                "dataset_id": "fundamental_core",
                "archetype": "A01_grp_rank_lvl",
                "stage": "STAGE1",
                "sharpe": 1.52,
                "fitness": 0.95,
                "turnover": 0.15,
                "margin": 0.002,
            }
        ]
    )
    assert ing["stage2_enqueued"] <= 5
    with fac._connect() as conn:
        archs = {r[0] for r in conn.execute("SELECT archetype FROM afv2_queue WHERE queue_type='STAGE2_EXPLOIT'").fetchall()}
    assert "S2_ORTHO_VNEUT" in archs
    assert "S2_GAUSS_HUMP" not in archs


def test_ai_tuned_pool_loader_caps_core_clones_and_prefers_vector_neut(tmp_path: Path) -> None:
    pool_dir = tmp_path / "ai_tuned"
    pool_dir.mkdir()
    db_p = tmp_path / "vault.db"
    cands = [
        {
            "parent_alpha_id": f"C{i}",
            "expression": f"ts_decay_linear(group_rank(close / (vwap + 0.01), industry), {4 + i})",
            "settings": {"region": "USA", "universe": "TOP3000", "decay": 4, "neutralization": "SUBINDUSTRY"},
            "priority": 100,
        }
        for i in range(4)
    ]
    cands.append(
        {
            "parent_alpha_id": "VN",
            "expression": "group_neutralize(vector_neut(rank(close / (vwap + 0.01)), rank(returns)), industry)",
            "settings": {"region": "USA", "universe": "TOP3000", "decay": 4, "neutralization": "CROWDING"},
            "priority": 100,
        }
    )
    (pool_dir / "ai_tuned_batch_20261215_2200.json").write_text(json.dumps(cands), encoding="utf-8")
    popped = load_ai_tuned_pool_batch(db_p, limit=10, pool_dir=pool_dir)
    assert len(popped) == 3
    assert popped[0]["parent_alpha_id"] == "VN"


def test_fetch_alpha_pnl_retries_empty_warming_200_and_skips_none_rows() -> None:
    from unittest.mock import MagicMock
    from worldquant_brain.brain_client import BrainClient

    c = BrainClient(email="u@example.com", password="secret")
    c.authenticated = True
    r_warm = MagicMock(status_code=200, content=b"", headers={"Retry-After": "0"})
    r_ready = MagicMock(
        status_code=200,
        content=b'{"records": [["2024-01-01", 0.0], ["2024-01-02", null], ["2024-01-03", 125.5]]}',
        headers={},
    )
    r_ready.json.return_value = {"records": [["2024-01-01", 0.0], ["2024-01-02", None], ["2024-01-03", 125.5]]}
    c._get_with_reauth = MagicMock(side_effect=[r_warm, r_ready])
    pnl = c.fetch_alpha_pnl("TEST123")
    assert pnl == [0.0, 125.5]


def test_afv2_stage1_emits_hybrid_065_035_and_sparse_region_blocks_prefixed_field(tmp_path: Path) -> None:
    from worldquant_brain.corr_immune import load_region_field_index

    fc = tmp_path / "region_fields_cache.json"
    fc.write_text(
        json.dumps(
            {
                "regions": {
                    "IND": {
                        "pv1": ["close", "vwap", "returns"],
                        "analyst_consensus": ["est_eps"],
                        "analyst45": ["anl45_rev"],
                        "fundamental_core": ["assets", "sales"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    db_p = tmp_path / "vault.db"
    fac = AlphaFactoryV2(db_p)
    with fac._connect() as conn:
        conn.execute("INSERT INTO afv2_quarantine VALUES ('fld:DEU:operating_income', 'unknown_variable', '2026-12-15')")
        conn.commit()

    fidx = load_region_field_index(cache_path=fc, db_path=db_p)
    ok_fnd111, rsn_fnd = is_expression_region_compatible("IND", "rank(ts_backfill(vec_avg(fnd111_trade_price), 20))", fidx)
    ok_deu_op, rsn_deu = is_expression_region_compatible("DEU", "rank(operating_income / assets)", fidx)
    assert ok_fnd111 is False and "SPARSE_REGION_FIELD_MISSING" in rsn_fnd
    assert ok_deu_op is False and "QUARANTINED_FIELD" in rsn_deu

    batch = fac._build_stage1_discovery_batch(
        "EUR",
        {"analyst8": ["anl8_value", "anl8_ebit", "anl8_eps"], "pv1": ["close", "vwap"]},
        batch_size=10,
    )
    hybs = [it for it in batch if it.get("archetype") == "S1_HYBRID_065_035"]
    assert len(hybs) >= 2
    assert all("ts_target_tvr_decay(" in it["expression"] for it in hybs)
