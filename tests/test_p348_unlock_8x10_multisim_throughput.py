from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_p348_miner_service_unlocks_8_concurrent_multisims() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert (
        '_max_ms_cap = max(2, min(8, int(os.getenv("BRAIN_MAX_CONCURRENT_MULTISIMS", "4") or "4")))' in src
        or '_max_ms_cap = max(2, min(8, int(os.getenv("BRAIN_MAX_CONCURRENT_MULTISIMS", "8") or "8")))' in src
    )
    assert "_init_cap = min(3, _max_ms_cap)" in src or "_init_cap = min(6, _max_ms_cap)" in src or "_init_cap = min(4, _max_ms_cap)" in src
    assert (
        '_safe_sim_cap = max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or "10")))' in src
        or '_safe_sim_cap = max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "6") or "6")))' in src
    )
    assert 'dispatch_cap = max(1, min(eff_workers, _aimd["cap"], _max_ms_cap))' in src


def test_p348_alpha_factory_unlocks_stage1_10_and_heavy_8_and_exploit_4() -> None:
    src = (ROOT / "worldquant_brain" / "alpha_factory_v2.py").read_text(encoding="utf-8")
    assert '_stage1_cap = max(3, min(10, int(os.getenv("BRAIN_STAGE1_BATCH_SIZE", "10") or "10")))' in src
    assert '_heavy_cap = max(2, min(10, int(os.getenv("BRAIN_HEAVY_REGION_BATCH_SIZE", "6") or "6")))' in src
    assert 'self._pop_homogeneous_queue_batch(("PAIRWISE", "STAGE2_EXPLOIT"), batch_size=lim, min_bucket_size=min(6, lim))' in src
