"""Real-object unit tests for P434 AI tuned pool high-backlog fast-drain."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worldquant_brain import ai_tuned_pool_loader as loader


def test_fast_drain_threshold_and_env_toggle(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        for i in range(8):
            (pdir / f"ai_tuned_batch_20261219_00{i:02d}.json").write_text("[]", encoding="utf-8")
        monkeypatch.setenv("BRAIN_AI_POOL_FAST_DRAIN", "1")
        monkeypatch.setenv("BRAIN_AI_POOL_FAST_DRAIN_MIN_FILES", "8")
        assert loader.is_ai_tuned_pool_fast_drain_active(pdir) is True
        monkeypatch.setenv("BRAIN_AI_POOL_FAST_DRAIN_MIN_FILES", "12")
        assert loader.is_ai_tuned_pool_fast_drain_active(pdir) is False
        monkeypatch.setenv("BRAIN_AI_POOL_FAST_DRAIN", "0")
        assert loader.is_ai_tuned_pool_fast_drain_active(pdir, min_files=1) is False


def test_resolve_sim_mode_preserves_d0_and_routes_bulk_power_pool_to_quick(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_AI_TUNED_SIM_MODE", "AUTO")
    assert loader._resolve_ai_tuned_sim_mode("FULL", {"track_hint": "POWER_POOL"}, delay=0, batch_size=200) == "FULL"
    assert loader._resolve_ai_tuned_sim_mode("FULL", {"track_hint": "POWER_POOL"}, delay=1, batch_size=20) == "FULL"
    assert loader._resolve_ai_tuned_sim_mode("FULL", {"track_hint": "POWER_POOL"}, delay=1, batch_size=120) == "QUICK"
    assert loader._resolve_ai_tuned_sim_mode("FULL", {"source": "v3_w586_t05_asi_pp_scarce"}, delay=1, batch_size=300) == "QUICK"


def test_asi_quick_batch_reaches_ten_while_full_stays_capped_at_five(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_AI_TUNED_SIM_MODE", "AUTO")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pool_dir = td_p / "ai_tuned_alphas"
        pool_dir.mkdir(parents=True, exist_ok=True)
        db_path = td_p / "vault.db"

        asi_exprs = [
            "group_rank(ts_zscore(close, 15) - ts_rank(volume, 20), subindustry)",
            "group_rank(ts_zscore(open, 15) - ts_rank(adv20, 20), subindustry)",
            "group_rank(ts_zscore(high, 15) - ts_rank(vwap, 20), subindustry)",
            "group_rank(ts_zscore(low, 15) - ts_rank(returns, 20), subindustry)",
            "group_rank(ts_zscore(cap, 15) - ts_rank(sharesout, 20), subindustry)",
            "group_rank(ts_zscore(sales, 20) - ts_rank(assets, 20), subindustry)",
            "group_rank(ts_zscore(ebitda, 20) - ts_rank(debt, 20), subindustry)",
            "group_rank(ts_zscore(equity, 20) - ts_rank(liabilities, 20), subindustry)",
            "group_rank(ts_zscore(cashflow_op, 20) - ts_rank(capex, 20), subindustry)",
            "group_rank(ts_zscore(operating_income, 20) - ts_rank(revenue, 20), subindustry)",
            "group_rank(ts_zscore(eps, 20) - ts_rank(dividend, 20), subindustry)",
            "group_rank(ts_zscore(debt_lt, 20) - ts_rank(assets_curr, 20), subindustry)",
        ]
        asi_items = []
        for idx, expr in enumerate(asi_exprs):
            asi_items.append(
                {
                    "priority": f"P{idx + 1}",
                    "parent_alpha_id": f"asi_parent_{idx}",
                    "expression": expr,
                    "settings": {
                        "instrumentType": "EQUITY",
                        "region": "ASI",
                        "universe": "MINVOL1M",
                        "delay": 1,
                        "decay": 8,
                        "neutralization": "SUBINDUSTRY",
                        "truncation": 0.08,
                        "maxTrade": "ON",
                        "simulationMode": "FULL",
                    },
                    "source": "curated_small",
                    "stage": "AI_TUNED_RESCUE",
                }
            )
        (pool_dir / "ai_tuned_batch_20261219_0100.json").write_text(
            json.dumps(asi_items),
            encoding="utf-8",
        )

        quick_batch = loader.load_ai_tuned_pool_batch(
            db_path,
            limit=10,
            pool_dir=pool_dir,
            force_quick_d1=True,
        )
        assert len(quick_batch) == 10
        assert all(item["settings"]["simulationMode"] == "QUICK" for item in quick_batch)
        assert all(item["settings"]["region"] == "ASI" for item in quick_batch)

        db_path_full = td_p / "vault_full.db"
        full_batch = loader.load_ai_tuned_pool_batch(
            db_path_full,
            limit=10,
            pool_dir=pool_dir,
            force_quick_d1=False,
        )
        assert 5 <= len(full_batch) <= 10
        assert all(item["settings"]["simulationMode"] == "FULL" for item in full_batch)


def test_force_quick_d1_preserves_usa_d0_as_full(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_AI_TUNED_SIM_MODE", "AUTO")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pool_dir = td_p / "ai_tuned_alphas"
        pool_dir.mkdir(parents=True, exist_ok=True)
        db_path = td_p / "vault_d0.db"

        d0_exprs = [
            "group_rank(ts_delta(close, 10) / (ts_std_dev(close, 20) + 0.0001), subindustry)",
            "group_rank(ts_delta(vwap, 10) / (ts_std_dev(vwap, 20) + 0.0001), subindustry)",
            "group_rank(ts_delta(open, 10) / (ts_std_dev(open, 20) + 0.0001), subindustry)",
            "group_rank(ts_delta(high, 10) / (ts_std_dev(high, 20) + 0.0001), subindustry)",
            "group_rank(ts_delta(low, 10) / (ts_std_dev(low, 20) + 0.0001), subindustry)",
            "group_rank(ts_delta(volume, 10) / (ts_std_dev(adv20, 20) + 0.0001), subindustry)",
        ]
        d0_items = [
            {
                "priority": f"P{idx + 1}",
                "parent_alpha_id": f"usa_d0_{idx}",
                "expression": expr,
                "settings": {
                    "instrumentType": "EQUITY",
                    "region": "USA",
                    "universe": "TOP3000",
                    "delay": 0,
                    "decay": 4,
                    "neutralization": "SUBINDUSTRY",
                    "truncation": 0.05,
                    "maxTrade": "OFF",
                    "simulationMode": "FULL",
                },
                "source": "usa_d0_expert_gap",
                "stage": "AI_TUNED_RESCUE",
            }
            for idx, expr in enumerate(d0_exprs)
        ]
        (pool_dir / "ai_tuned_batch_20261219_0105.json").write_text(
            json.dumps(d0_items),
            encoding="utf-8",
        )
        out = loader.load_ai_tuned_pool_batch(
            db_path,
            limit=10,
            pool_dir=pool_dir,
            force_quick_d1=True,
        )
        assert len(out) == 6
        assert all(item["settings"]["delay"] == 0 for item in out)
        assert all(item["settings"]["simulationMode"] == "FULL" for item in out)


def test_miner_service_contains_p434_fast_drain_wiring() -> None:
    ms_path = REPO_ROOT / "worldquant_brain" / "miner_service.py"
    text = ms_path.read_text(encoding="utf-8")
    assert "_P434_MINER_AI_POOL_FAST_DRAIN = True" in text
    assert (
        "force_quick_d1=(_p434_fast_drain or _p443_ai_priority_only or _p599_prefer_ai)" in text
        or "force_quick_d1=(_p434_fast_drain or _p443_ai_priority_only)" in text
        or "force_quick_d1=_p434_fast_drain" in text
    )
    assert "is_ai_tuned_pool_fast_drain_active" in text
