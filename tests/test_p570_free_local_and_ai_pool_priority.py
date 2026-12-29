from __future__ import annotations

import json
from pathlib import Path

from notifications import line_bot_handler as lbh
from worldquant_brain.miner_service import resolve_p570_dispatch_policy


def test_p570_policy_defaults_enable_local_free_only_and_fresh_ai_drain() -> None:
    pol = resolve_p570_dispatch_policy(datasets_override=False, env={})
    assert pol["local_free_only"] is True
    assert pol["allow_paid_local_stage1"] is False
    assert pol["free_track_cadence_mod"] == 3
    assert pol["free_track_turn_rem"] == 2
    assert pol["prefer_ai_on_even_turn"] is True
    assert pol["drain_oldest_ai"] is False


def test_p570_policy_respects_datasets_override_and_env_opt_out() -> None:
    pol_ds = resolve_p570_dispatch_policy(datasets_override=True, env={})
    assert pol_ds["local_free_only"] is False
    assert pol_ds["allow_paid_local_stage1"] is True
    assert pol_ds["free_track_cadence_mod"] == 3
    assert pol_ds["drain_oldest_ai"] is True

    pol_off = resolve_p570_dispatch_policy(
        datasets_override=False,
        env={"BRAIN_LOCAL_FREE_ONLY_AND_AI_DRAIN": "0"},
    )
    assert pol_off["local_free_only"] is False
    assert pol_off["allow_paid_local_stage1"] is True

    pol_old = resolve_p570_dispatch_policy(
        datasets_override=False,
        env={"BRAIN_LOCAL_FREE_ONLY_AND_AI_DRAIN": "1", "BRAIN_AI_POOL_FRESH_ONLY": "0"},
    )
    assert pol_old["local_free_only"] is True
    assert pol_old["drain_oldest_ai"] is True


def test_p570_miner_service_gates_paid_local_stage1_and_keeps_free_fallback() -> None:
    src = (Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_p570_pol = resolve_p570_dispatch_policy(datasets_override=(datasets is not None))" in src
    assert "_uf_turn_active = bool(_p599_dual[\"full_free_turn\"])" in src
    assert (
        "if not batch and (not _p570_local_free_only) and (not _daily_sim_guard[\"conserve_mode\"]) and (not _uf_turn_active) and (_dispatched_turn % 5 == 0):" in src
        or "if not batch and (not _p570_local_free_only) and (not _daily_sim_guard[\"conserve_mode\"]) and (_dispatched_turn % 3 != 2):" in src
    )
    assert "if not batch and (not _p570_local_free_only) and not _daily_sim_guard[\"conserve_mode\"] and _afv2_holder.get(\"engine\") is not None:" in src
    assert "if not batch and (not _p570_local_free_only) and not _daily_sim_guard[\"conserve_mode\"]:" in src
    assert "if not batch and _underutil_producer is not None and _underutil_producer.has_available_catalog() and (datasets is None):" in src


def test_p570_line_report_surfaces_quota_free_sims(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "updated_at_taipei": "2026-12-24 13:05:00+08:00",
                "pending_count": 2,
                "pending_alphas": [
                    {"alpha_id": "A1", "sharpe": 2.1, "fitness": 1.5, "turnover": 0.12, "score": 70.0, "region": "USA"},
                    {"alpha_id": "A2", "sharpe": 1.3, "fitness": 0.7, "turnover": 0.15, "score": 30.0, "region": "EUR"},
                ],
                "miner_stats": {
                    "batches": 10,
                    "mined": 100,
                    "completed": 80,
                    "seeds_promoted": 5,
                    "accepted": 2,
                    "failed": 20,
                    "quota_free_sims": 64,
                },
            }
        ),
        encoding="utf-8",
    )
    rep = lbh._build_profit_report(tmp_path, state_dir=None)
    assert "免費 64" in rep
    assert "可送菁英 1 / 舊庫存 1" in rep
    glossary = lbh._build_report_glossary()
    assert "Power Pool／低階候選" in glossary


def test_p572_ai_probe_turn_not_deadlocked_by_odd_modulo() -> None:
    src = (Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_ai_probe_turn = (" in src
    assert "_dispatched_turn % 12 == 11" not in src

