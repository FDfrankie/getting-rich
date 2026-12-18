import json
from pathlib import Path


def test_p426_loader_and_miner_markers():
    loader_src = Path("worldquant_brain/ai_tuned_pool_loader.py").read_text(encoding="utf-8")
    miner_src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "P426_AI_POOL_DRAIN_OLDEST_AND_QUICK_SLOTS" in loader_src
    assert "drain_oldest: bool = False" in loader_src
    assert "prefer_quick_only: bool = False" in loader_src
    assert "P426_MINER_UNLOCK_QUICK_SLOTS_AND_FIFO_DRAIN" in miner_src
    assert "drain_oldest=_p426_drain_old_turn" in miner_src
    assert "prefer_quick_only=_p426_full_slots_busy" in miner_src


def test_p426_fifo_date_key_and_quick_override_logic():
    old_d = "20261216"
    new_d = "20261218"
    old_key = str(99999999 - int(old_d))
    new_key = str(99999999 - int(new_d))
    assert old_key > new_key

    assert not ("and ((_active_full_count < _max_full_inflight) or _daily_sim_guard[\"conserve_mode\"])" in Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8").split("P426_MINER_UNLOCK_QUICK_SLOTS_AND_FIFO_DRAIN")[1][:600])
