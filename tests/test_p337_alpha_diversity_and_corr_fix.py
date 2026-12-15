import json
import sqlite3
from contextlib import closing
from pathlib import Path

from worldquant_brain.alpha_factory_v2 import (
    AlphaFactoryV2,
    HYBRID_PV_ANCHORS,
    build_hybrid_pv_nonpv_expr,
    build_pairwise_synergy_expr,
)


def test_multi_factor_synthesis_14_diverse_archetypes_and_hybrid_anchors() -> None:
    assert len(HYBRID_PV_ANCHORS) >= 8
    hyb_expr, _ = build_hybrid_pv_nonpv_expr("fnd6_ebitda", pv_idx=0, grp="sector", win=126)
    assert "vector_neut(" in hyb_expr and "ts_target_tvr_decay(" in hyb_expr
    variants = [build_pairwise_synergy_expr("fnd6_ebitda", "anl4_eps", grp="industry", variant=i)[0] for i in range(14)]
    assert len(set(variants)) == 14
    assert any("ts_corr(" in v for v in variants)
    assert any("trade_when(" in v for v in variants)
    assert any("ts_regression(" in v for v in variants)
    assert any("if_else(" in v for v in variants)


def test_stage1_cross_ds_enabled_for_asi_and_d0_ingest_no_unbound_local(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    af = AlphaFactoryV2(db_path, batch_size=10)
    catalog = {
        "ASI": {
            "fundamental86": ["fnd86_rev", "fnd86_ebitda", "fnd86_debt"],
            "model207": ["mdl207_score", "mdl207_mom", "mdl207_val"],
        }
    }
    b_asi = af._build_stage1_discovery_batch("ASI", catalog["ASI"], batch_size=10)
    assert any(x.get("archetype") == "S1_CROSS_DS" for x in b_asi)

    res = [
        {
            "success": True,
            "alpha_id": "A_D0_TEST",
            "expression": "rank(ts_delta(close, 5))",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "decay": 4, "neutralization": "SUBINDUSTRY", "simulationMode": "QUICK"},
            "stage": "STAGE1",
            "dataset_id": "pv1",
            "archetype": "D0_TEST",
            "sharpe": 2.45,
            "fitness": 1.35,
            "turnover": 0.25,
            "margin": 0.0012,
            "checks_passed": True,
            "failed_checks": [],
        }
    ]
    summary = af.ingest_results(res)
    assert summary["completed"] == 1
    assert summary["promoted_full"] == 1
    b_eur = af._build_stage1_discovery_batch("EUR", {"model32": ["mdl32_score", "mdl32_rank", "mdl32_mom"]}, batch_size=10)
    assert all("mdl10_inst_ownership" not in str(it.get("expression") or "") for it in b_eur)


def test_pop_skips_quarantined_fields_and_submit_api_source_has_low_vf_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    af = AlphaFactoryV2(db_path, batch_size=5)
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("INSERT INTO afv2_quarantine VALUES ('fld:CHN:est_eps_mean', 'unknown_variable', '2026-12-16')")
        conn.execute(
            "INSERT INTO afv2_queue (sim_hash, queue_type, region, universe, delay, sim_mode, priority, dataset_id, archetype, expression, settings_json, status, created_at) "
            "VALUES ('h_bad', 'HEALER', 'CHN', 'TOP2000U', 1, 'FULL', 200.0, 'corr_rescue', 'DB_CORR', 'rank(est_eps_mean)', ?, 'PENDING', '2026-12-16')",
            (json.dumps({"region": "CHN", "universe": "TOP2000U", "delay": 1, "neutralization": "SECTOR", "decay": 4, "nanHandling": "ON", "simulationMode": "FULL", "maxTrade": "ON"}),),
        )
        conn.commit()
    popped = af._pop_homogeneous_queue_batch(("HEALER",), batch_size=5)
    assert popped == []
    with closing(sqlite3.connect(str(db_path))) as conn:
        st = conn.execute("SELECT status FROM afv2_queue WHERE sim_hash='h_bad'").fetchone()
        assert st is not None and st[0] == "SKIPPED_QUARANTINED"

    s_src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "WHERE status = 'LOW_VF_STANDBY'" in s_src
    m_src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "max_datasets=60" in m_src
    assert "[AFV2_CATALOG_WARMED]" in m_src
