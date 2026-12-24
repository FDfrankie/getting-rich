from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import _sanitize_settings


def test_p528_ai_tuned_sanitize_settings_caps_usa_d0_decay_and_unsupported_neut():
    d0 = _sanitize_settings(
        {"region": "USA", "delay": 0, "decay": 10, "neutralization": "COUNTRY", "simulationMode": "FULL"},
    )
    assert d0["decay"] == 4
    assert d0["neutralization"] != "COUNTRY"

    chn = _sanitize_settings(
        {"region": "CHN", "delay": 1, "decay": 6, "neutralization": "STATISTICAL", "simulationMode": "QUICK"},
    )
    assert chn["maxTrade"] == "ON"
    assert chn["neutralization"] != "STATISTICAL"
    assert chn["decay"] == 6


def test_p528_ai_tuned_regular_batch_stage_matches_simulation_mode():
    src = Path("worldquant_brain/ai_tuned_pool_loader.py").read_text(encoding="utf-8")
    assert src.count('"stage": "AI_TUNED_RESCUE" if str(sett.get("simulationMode") or "FULL").upper() == "FULL" else "AI_TUNED_QUICK"') >= 2


def test_p528_miner_service_releases_ai_tuned_and_evq_on_timeout_and_daily_limit():
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert '"multi_sim_timeout"' in src
    assert '"daily_sim_limit"' in src
    assert '"simulation_limit_exceeded"' in src
    assert 'if _tjid and str(_tr.get("stage") or "").upper() in ("KB_EV_PRIORITY_QUEUE", "POST_MORTEM_FULL_REFRESH"):' in src
    assert "_evq_rel_n = _rel_evq_obj.requeue_ids(_evq_release_ids)" in src
