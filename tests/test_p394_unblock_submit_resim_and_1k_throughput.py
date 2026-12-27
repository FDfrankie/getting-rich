from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest


def test_p394_submit_api_patches_present_and_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert 'os.getenv("BRAIN_SLOT2_MIN_BUFFER", "0" if os.getenv("PYTEST_CURRENT_TEST") else "2")' in src
    assert "_p394_usa_elite_slot2" in src
    assert "P394_OLD_SIM_AUTO_RESIM" in src
    assert "if (not _admitted_pp) and _aid_p and (_fit_d < max(_p221_fallback_fit, _req_fit_p591)" in src
    assert "AND datetime(COALESCE(q.archived_at, datetime('now'))) >= datetime('now', '-6 days')" in src


def test_p394_miner_service_throughput_and_startup_flush() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert (
        'os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "6")' in src
        or 'os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10")' in src
    )
    assert "target_usable_per_day=1000" in src
    assert 'os.getenv("BRAIN_FLUSH_RETRY_SEC", "60.0")' in src
    assert "elif auto_submit:\n        _trigger_async_flush_if_due()" in src
    assert "AND datetime(COALESCE(archived_at, datetime('now'))) >= datetime('now', '-6 days')" in src


def test_p394_alpha_factory_usa_d0_and_target_1000() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "alpha_factory_v2.py").read_text(encoding="utf-8")
    assert "target_usable_per_day: int = 1000," in src
    for marker in (
        "D0_PV_P394_ORTHO_VWAP",
        "D0_PV_P394_SKEW_DECAY",
        "D0_PV_P394_VOL_IMPULSE",
        "D0_PV_P394_LIQ_RESID",
        "D0_FND_P394_OANCF_AT",
        "D0_FND_P394_EB_SALE",
        "D0_FND_P394_INV_COGS",
        "D0_FND_P394_DEBT_EFF",
    ):
        assert marker in src


def test_p394_near_miss_rescuer_corr_cluster_and_old_sim() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "near_miss_rescuer.py").read_text(encoding="utf-8")
    assert "old_sim_fresh_resim" in src
    assert "corr_cluster_stat_decay8" in src
    assert "corr_double_vneut_mom_vol" in src


def test_p394_recompile_kb_runtime_seeds(tmp_path: Path) -> None:
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    script_path = root / "scripts" / "recompile_kb_runtime_seeds.py"
    assert script_path.is_file()
    spec = importlib.util.spec_from_file_location("recompile_kb_runtime_seeds", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    kb_sample = tmp_path / "worldquant_brain_kb_v759.json"
    kb_sample.write_text(
        json.dumps({"items": [{"region": "USA", "delay": 1, "expression": "group_rank(ts_zscore(fnd6_oancf, 63), subindustry)"}]}),
        encoding="utf-8",
    )
    res = mod.recompile_kb_runtime_seeds(tmp_path)
    assert res["usa_d0_seed_count"] >= 6
    assert res["total_seeds"] >= 7
    out_file = tmp_path / "data_persistence" / "kb_runtime_seeds.json"
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    cats = {x.get("category") for x in data["seeds"] if x.get("region") == "USA" and x.get("delay") == 0}
    assert {"pv", "fundamental"}.issubset(cats)


def test_p394_patch_registry_updated() -> None:
    root = Path(__file__).resolve().parents[1]
    reg_path = root / "PATCH_REGISTRY.json"
    if not reg_path.is_file():
        pytest.skip("PATCH_REGISTRY.json not present in isolated root")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    head_num = int(str(reg.get("head_applied_patch") or "").lstrip("Pp") or 0)
    assert head_num >= 394
    assert int(reg.get("next_patch_id", 0)) >= 395
