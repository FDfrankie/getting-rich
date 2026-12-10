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
    from worldquant_brain.near_miss_rescuer import run_offline_cooldown_prescreen_cycle

    sig = inspect.signature(run_offline_cooldown_prescreen_cycle)
    assert "max_candidates" in sig.parameters
    assert sig.parameters["max_candidates"].default == 48
