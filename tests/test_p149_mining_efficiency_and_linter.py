from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.miner_service import run_headless_miner
from worldquant_brain.near_miss_rescuer import (
    _synthesize_parametric_pv_candidates,
    build_near_miss_rescue_mutations,
)
from worldquant_brain.reserve_retest_engine import ReserveRetestEngine


def test_fe01_catches_positional_hump_and_single_input_ops() -> None:
    bad_hump = lint_fastexpr("hump(rank(close), 0.01)", {"region": "USA"}, consultant_mode=True)
    assert bad_hump["ok"] is False
    assert "FE01" in bad_hump["rules_triggered"]

    bad_norm = lint_fastexpr("normalize(rank(close), true)", {"region": "USA"}, consultant_mode=True)
    assert bad_norm["ok"] is False
    assert "FE01" in bad_norm["rules_triggered"]

    bad_quant = lint_fastexpr("quantile(rank(close), gaussian)", {"region": "USA"}, consultant_mode=True)
    assert bad_quant["ok"] is False
    assert "FE01" in bad_quant["rules_triggered"]

    good_hump = lint_fastexpr("hump(rank(close), hump=0.01)", {"region": "USA"}, consultant_mode=True)
    assert good_hump["ok"] is True


def test_near_miss_rescuer_synthesizes_valid_named_hump_and_unit_safe_divide() -> None:
    muts = build_near_miss_rescue_mutations(
        "rank(ts_delta(close, 3))",
        sharpe=1.9,
        fitness=0.95,
        turnover=0.45,
        fail_reason="HIGH_TO",
        region="USA",
    )
    for m in muts:
        res = lint_fastexpr(m["expression"], {"region": "USA"}, consultant_mode=True)
        assert res["ok"] is True, f"Invalid rescue formula {m}: {res}"
        assert "hump(" not in m["expression"] or "hump=" in m["expression"]

    synths = _synthesize_parametric_pv_candidates("IND", count=30, seed_offset=42)
    assert synths
    for expr in synths:
        res = lint_fastexpr(expr, {"region": "IND"}, consultant_mode=True)
        assert res["ok"] is True, f"Invalid synth formula {expr}: {res}"
        assert "/ (adv20 + 1.0)" not in expr
        assert "/ (ts_mean(volume," not in expr


def test_reserve_retest_engine_filters_by_job_types(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    eng = ReserveRetestEngine(db)
    eng.enqueue_job(
        job_type="RESERVE_10REGION_PORT",
        source_alpha_id="A_PORT",
        expression="rank(close)",
        settings={"region": "IND", "universe": "TOP500", "delay": 1, "simulationMode": "QUICK"},
        priority=100.0,
    )
    eng.enqueue_job(
        job_type="STAGE2_FULL_PROMOTE",
        source_alpha_id="A_STAGE2",
        expression="group_rank(close / vwap, industry)",
        settings={"region": "EUR", "universe": "TOP2500", "delay": 1, "simulationMode": "FULL"},
        priority=50.0,
    )
    popped = eng.pop_next_batch(batch_size=4, job_types=("STAGE2_FULL_PROMOTE",))
    assert len(popped) == 1
    assert popped[0]["source_alpha_id"] == "A_STAGE2"
    assert popped[0]["stage"] == "STAGE2_FULL_PROMOTE"


def test_local_prescreened_usa_not_overwritten_to_other_region(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.local_alpha_prescreener import LocalPreScreenResult, enqueue_prescreened_candidates
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    db = tmp_path / "vault.db"
    TwoStageAlphaFunnel(db)
    enqueue_prescreened_candidates(
        db,
        [
            LocalPreScreenResult(
                expression="group_neutralize(ts_decay_linear(-ts_delta(close, 5), 6), industry)",
                expr_hash="usa_pv_keep",
                valid=True,
                local_sharpe=1.65,
                local_fitness=1.20,
                local_turnover=0.18,
                local_max_dd=0.04,
                half1_sharpe=1.50,
                half2_sharpe=1.70,
                max_vault_corr=0.05,
                passed=True,
                reason="PASS",
            )
        ],
        region="USA",
        delay=1,
    )
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "1")
    monkeypatch.setenv("BRAIN_LOCAL_PV_SCREENER", "1")
    observed: list[tuple[str, str]] = []

    class _DummyClient:
        is_authenticated = True
        authenticated = True
        offline_mode = False
        BASE_URL = "https://api.worldquantbrain.com"

        def sync_remote_state(self, max_pages=1):
            return 0

        def flush_daily_candidates(self, max_daily_submissions=4):
            return []

    def _fake_sim(client, batch):
        for item in batch:
            observed.append((str(item.get("dataset_id") or ""), str((item.get("settings") or {}).get("region") or "")))
        return [
            {
                "success": True,
                "alpha_id": f"X{i}",
                "expression": x.get("expression", ""),
                "settings": x.get("settings", {}),
                "stage": x.get("stage", "STAGE1"),
                "dataset_id": x.get("dataset_id", ""),
                "sharpe": 0.5,
                "fitness": 0.3,
                "turnover": 0.2,
                "margin": 0.001,
                "checks_passed": False,
                "failed_checks": ["LOW_SHARPE"],
            }
            for i, x in enumerate(batch)
        ]

    with (
        patch("worldquant_brain.miner_service.simulate_multi_alpha", side_effect=_fake_sim),
        patch("worldquant_brain.miner_service.fetch_dataset_fields", return_value=["close", "open", "high", "low", "volume"]),
    ):
        run_headless_miner(
            brain_client=_DummyClient(),
            vault_db_path=db,
            datasets=["pv1"],
            duration_minutes=0.04,
            batch_size=4,
            num_workers=1,
        )

    pre_obs = [reg for ds, reg in observed if ds.startswith("local_prescreened_")]
    if pre_obs:
        assert all(reg == "USA" for reg in pre_obs), f"Expected USA prescreened to stay USA, got {pre_obs}"
