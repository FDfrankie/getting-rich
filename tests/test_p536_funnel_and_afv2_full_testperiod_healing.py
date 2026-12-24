from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, _sanitize_settings
from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel


def test_p536_afv2_sanitize_and_pop_heal_legacy_full_testperiod(tmp_path: Path) -> None:
    sett_full = _sanitize_settings("EUR", quick_mode=False, dataset_id="fundamental6")
    assert sett_full["simulationMode"] == "FULL"
    assert sett_full["testPeriod"] == "P0Y0M"
    assert "test_period" not in sett_full

    db_path = tmp_path / "vault.db"
    eng = AlphaFactoryV2(db_path=db_path)
    legacy_sett = json.dumps(
        {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "decay": 4,
            "neutralization": "SUBINDUSTRY",
            "nanHandling": "ON",
            "simulationMode": "FULL",
            "testPeriod": "P2Y0M",
            "test_period": "P2Y0M",
        }
    )
    with eng._connect() as conn:
        conn.execute(
            """INSERT INTO afv2_queue
               (sim_hash, queue_type, region, universe, delay, sim_mode, dataset_id, archetype, expression, settings_json, priority, status, source_alpha_id, created_at)
               VALUES ('h_legacy_p536', 'FULL_PROMOTE', 'USA', 'TOP3000', 1, 'FULL', 'pv1', 'momentum', 'rank(close / ts_mean(close, 20))', ?, 120.0, 'PENDING', 'Q999', '2026-12-21T00:00:00+00:00')""",
            (legacy_sett,),
        )
        conn.commit()

    batch = eng._pop_homogeneous_queue_batch(("FULL_PROMOTE",), batch_size=2, min_bucket_size=1)
    assert len(batch) == 1
    healed = batch[0]["settings"]
    assert healed["simulationMode"] == "FULL"
    assert healed["testPeriod"] == "P0Y0M"
    assert "test_period" not in healed


def test_p536_two_stage_funnel_immediate_refinement_resets_testperiod(tmp_path: Path) -> None:
    funnel = TwoStageAlphaFunnel(db_path=tmp_path / "vault.db", base_settings={"region": "USA", "universe": "TOP3000", "delay": 1})
    cnt = funnel._enqueue_immediate_refinement(
        {
            "expression": "rank(close / ts_mean(close, 20))",
            "sharpe": 1.45,
            "fitness": 0.85,
            "turnover": 0.22,
            "margin": 0.0012,
            "dataset_id": "pv1",
            "settings": {
                "region": "USA",
                "universe": "TOP3000",
                "delay": 1,
                "decay": 4,
                "neutralization": "SUBINDUSTRY",
                "simulationMode": "QUICK",
                "testPeriod": "P2Y0M",
                "test_period": "P2Y0M",
            },
        },
        reason="NEAR_MISS",
    )
    assert cnt >= 1
    for item in funnel._session_refinement_queue:
        sett = item.get("settings") or {}
        assert sett.get("simulationMode") == "FULL"
        assert sett.get("testPeriod") == "P0Y0M"
        assert "test_period" not in sett
