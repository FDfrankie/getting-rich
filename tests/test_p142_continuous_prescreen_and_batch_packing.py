"""P142 tests: homogeneous region Multi-Sim batch packing & 48-cand continuous prescreen."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from worldquant_brain.local_alpha_prescreener import LocalPreScreenResult, enqueue_prescreened_candidates, pop_prescreened_batch


def test_pop_prescreened_batch_packs_single_region_for_multisim(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    # Populate 6 EUR + 6 IND + 6 USA candidates so Multi-Sim should pack 10 from ONE region (EUR first)
    for reg in ("IND", "USA", "EUR"):
        res_list = [
            LocalPreScreenResult(
                expression=f"rank(ts_delta(close, {i + 2}))",
                expr_hash=f"{reg}_{i}",
                valid=True,
                passed=True,
                bypassed_non_pv=False,
                local_sharpe=1.50 + 0.05 * i,
                local_fitness=1.10 + 0.04 * i,
                local_turnover=0.12,
                local_max_dd=0.05,
                half1_sharpe=1.40,
                half2_sharpe=1.45,
                max_vault_corr=0.10,
                reason="PASS",
            )
            for i in range(6)
        ]
        enqueue_prescreened_candidates(db_path, res_list, region=reg, delay=1)

    batch = pop_prescreened_batch(db_path, batch_size=6, exclude_regions=("ASI", "GBR", "KOR", "TWN", "HKG"))
    assert len(batch) == 6
    regions_in_batch = {str((item.get("settings") or {}).get("region") or "") for item in batch}
    assert regions_in_batch == {"EUR"}, f"Expected homogeneous EUR batch for Multi-Sim, got {regions_in_batch}"

    # Ensure claimed rows were marked DISPATCHED
    with sqlite3.connect(str(db_path)) as conn:
        eur_pending = conn.execute(
            "SELECT COUNT(*) FROM local_prescreened_alphas WHERE region='EUR' AND status='PENDING_API_UNLOCK'"
        ).fetchone()[0]
    assert eur_pending == 0


def test_near_miss_rescuer_supports_max_candidates_kwarg(tmp_path: Path) -> None:
    import inspect
    from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
    from worldquant_brain.near_miss_rescuer import _build_offline_pv_candidates, run_offline_cooldown_prescreen_cycle

    sig = inspect.signature(run_offline_cooldown_prescreen_cycle)
    assert "max_candidates" in sig.parameters
    assert sig.parameters["max_candidates"].default == 48

    cands = _build_offline_pv_candidates("EUR", max_candidates=48, seed_offset=111)
    assert len(cands) >= 32
    assert all(is_pure_pv_fastexpr(c) for c in cands)


def test_pop_prescreened_batch_sql_exclude_prevents_starvation(tmp_path: Path) -> None:
    db_path = tmp_path / "vault_excl.db"
    # Insert 120 very high-fitness excluded ASI rows that would crowd out LIMIT without SQL exclusion
    asi_rows = [
        LocalPreScreenResult(
            expression=f"rank(ts_delta(close, {i + 2}))",
            expr_hash=f"ASI_{i}",
            valid=True,
            passed=True,
            bypassed_non_pv=False,
            local_sharpe=4.50,
            local_fitness=3.50,
            local_turnover=0.10,
            local_max_dd=0.02,
            half1_sharpe=4.10,
            half2_sharpe=4.20,
            max_vault_corr=0.05,
            reason="PASS",
        )
        for i in range(120)
    ]
    enqueue_prescreened_candidates(db_path, asi_rows, region="ASI", delay=1)
    eur_rows = [
        LocalPreScreenResult(
            expression=f"rank(-ts_zscore(close, {i + 5}))",
            expr_hash=f"EUR_{i}",
            valid=True,
            passed=True,
            bypassed_non_pv=False,
            local_sharpe=1.55,
            local_fitness=0.95,
            local_turnover=0.14,
            local_max_dd=0.05,
            half1_sharpe=1.40,
            half2_sharpe=1.45,
            max_vault_corr=0.10,
            reason="PASS",
        )
        for i in range(10)
    ]
    enqueue_prescreened_candidates(db_path, eur_rows, region="EUR", delay=1)

    batch = pop_prescreened_batch(db_path, batch_size=10, exclude_regions=("ASI", "GBR", "KOR", "TWN", "HKG"))
    assert len(batch) == 10
    assert {str((b.get("settings") or {}).get("region") or "") for b in batch} == {"EUR"}
    assert all(str(b.get("dataset_id") or "").startswith("local_prescreened_pv_") for b in batch)


def test_miner_service_continuous_prescreen_has_no_pending_cap() -> None:
    from pathlib import Path as _P
    src = _P("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "def _standby_prescreen(max_pending_cap: int = 0)" in src
    assert "_standby_prescreen(max_pending_cap=0)" in src
