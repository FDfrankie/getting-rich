from pathlib import Path
import importlib.util


def _load_loader_module():
    path = Path("worldquant_brain/ai_tuned_pool_loader.py").resolve()
    spec = importlib.util.spec_from_file_location("ai_tuned_pool_loader_p423", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p423_adaptive_quick_for_bulk_v3_exploration(monkeypatch):
    monkeypatch.delenv("BRAIN_AI_TUNED_SIM_MODE", raising=False)
    mod = _load_loader_module()
    bulk_item = {
        "source": "v3_w570_t01_usa_cross_ds_ortho",
        "rationale": "v3_w570_t01_usa_cross_ds_ortho | cross_scarce_ortho | a x b",
        "settings": {"region": "USA", "delay": 1, "simulationMode": "FULL"},
    }
    sett = mod._sanitize_settings(bulk_item["settings"], item=bulk_item, batch_size=280)
    assert sett["simulationMode"] == "QUICK"


def test_p423_keeps_full_for_usa_d0_and_curated_rescue(monkeypatch):
    monkeypatch.delenv("BRAIN_AI_TUNED_SIM_MODE", raising=False)
    mod = _load_loader_module()
    d0_item = {
        "source": "expert_gap_usa_d0",
        "settings": {"region": "USA", "delay": 0, "simulationMode": "FULL"},
    }
    sett_d0 = mod._sanitize_settings(d0_item["settings"], item=d0_item, batch_size=40)
    assert sett_d0["simulationMode"] == "FULL"

    curated = mod._sanitize_settings({"region": "IND", "delay": 1})
    assert curated["simulationMode"] == "FULL"


def test_p423_honors_explicit_quick_and_env_override(monkeypatch):
    mod = _load_loader_module()
    monkeypatch.delenv("BRAIN_AI_TUNED_SIM_MODE", raising=False)
    s_explicit = mod._sanitize_settings({"region": "CHN", "delay": 1, "simulationMode": "QUICK"})
    assert s_explicit["simulationMode"] == "QUICK"

    monkeypatch.setenv("BRAIN_AI_TUNED_SIM_MODE", "QUICK")
    s_env_q = mod._sanitize_settings({"region": "USA", "delay": 0, "simulationMode": "FULL"})
    assert s_env_q["simulationMode"] == "QUICK"

    monkeypatch.setenv("BRAIN_AI_TUNED_SIM_MODE", "FULL")
    s_env_f = mod._sanitize_settings({"region": "USA", "delay": 1, "simulationMode": "QUICK"}, batch_size=300)
    assert s_env_f["simulationMode"] == "FULL"


def test_p423_miner_service_preserves_quick_mode():
    text = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "_p423_ai_mode" in text
    assert '_b_is_quick = (_b_stage == "STAGE1") or (str(_b_sett.get("simulationMode") or "").strip().upper() == "QUICK")' in text
    assert '_fi_is_quick = (str(_fi.get("stage") or "STAGE1").upper() == "STAGE1") or (str(_fs.get("simulationMode") or "").strip().upper() == "QUICK")' in text
