from __future__ import annotations

from pathlib import Path

from worldquant_brain.multi_sim_client import _resolve_default_batch_timeout


def test_heavy_regions_including_ind_and_gbr_get_300s_quick_timeout(monkeypatch) -> None:
    monkeypatch.delenv("BRAIN_QUICK_SIM_TIMEOUT_SEC", raising=False)
    for reg in ("IND", "GBR", "EUR", "GLB", "ASI", "JPN", "CHN"):
        items = [{"expression": "rank(close)", "settings": {"region": reg, "simulationMode": "QUICK"}}]
        assert _resolve_default_batch_timeout(items) == 300.0
    usa_small = [{"expression": "rank(close)", "settings": {"region": "USA", "simulationMode": "QUICK"}}]
    assert _resolve_default_batch_timeout(usa_small) == 180.0
    usa_large = usa_small * 8
    assert _resolve_default_batch_timeout(usa_large) == 240.0


def test_miner_timeout_backoff_uses_tighter_4_to_6_cap() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert '_timeout_backoff["remaining"] = 4' in src
    assert 'max(4, min(6, eff_batch))' in src


def test_post_mortem_repair_prefilters_fe04_fe19_fe22_parents() -> None:
    src = Path("worldquant_brain/post_mortem_repair.py").read_text(encoding="utf-8")
    assert 'PARENT_PREFILTER_FE04_FE19_FE22' in src
    assert '("FE04:", "FE19:", "FE22:")' in src
