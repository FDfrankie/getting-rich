from pathlib import Path


def test_p514_sim_api_has_progress_grace_extension():
    src = Path("worldquant_brain/sim_api.py").read_text(encoding="utf-8")
    assert "import os" in src
    assert "BRAIN_SIM_PROGRESS_GRACE_SEC" in src
    assert "hard_cap_deadline" in src
    assert "last_progress_ts" in src
    assert "WorldQuant simulation still progressing" in src


def test_p514_multi_sim_client_has_full_item_expanded():
    src = Path("worldquant_brain/multi_sim_client.py").read_text(encoding="utf-8")
    assert '("P0Y0M", "P0Y")' in src
    assert '("STAGE2", "RESCUE", "FULL", "PROMOTE")' in src
    assert 'str((it.get("settings") or {}).get("testPeriod") or "").upper()' in src


def test_p514_miner_service_counts_all_refinement_stages():
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert '("STAGE2", "REFIN", "RESCUE", "PROMOTE")' in src
    assert '_r_stage_u = str(r.get("stage") or "").upper()' in src
