from __future__ import annotations

from pathlib import Path

from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations


def test_p542_post_mortem_unscreened_mutations_use_quick_while_old_sim_uses_full() -> None:
    bank = CrowdedFactorBank(vault_path=None)
    full_src_settings = {
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "decay": 6,
        "neutralization": "SUBINDUSTRY",
        "simulationMode": "FULL",
        "testPeriod": "P0Y0M",
        "test_period": "P0Y0M",
    }

    corr_muts = build_failure_repair_mutations(
        "rank(ts_delta(close, 5))",
        full_src_settings,
        ["PROD_CORRELATION", "HIGH_TURNOVER"],
        bank,
    )
    assert len(corr_muts) >= 2
    for tag, _expr, sett in corr_muts:
        assert tag != "FIX_OLD_SIM_REFRESH"
        assert sett["simulationMode"] == "QUICK"
        assert sett["testPeriod"] == "P2Y0M"
        assert "test_period" not in sett

    old_muts = build_failure_repair_mutations(
        "rank(ts_delta(close, 5))",
        full_src_settings,
        ["OLD_SIMULATION"],
        bank,
    )
    assert len(old_muts) == 1
    old_tag, _old_expr, old_sett = old_muts[0]
    assert old_tag == "FIX_OLD_SIM_REFRESH"
    assert old_sett["simulationMode"] == "FULL"
    assert old_sett["testPeriod"] == "P0Y0M"
    assert "test_period" not in old_sett


def test_p542_webui_brain_panel_renders_cooldown_and_whitespace_status() -> None:
    js = Path("web_ui/static/js/brain_panel.js").read_text(encoding="utf-8")
    assert "cooled_down_region_delays" in js
    assert "usa_d0_exempt_from_cooldown" in js
    assert "whitespace_discovery" in js
    assert "EVQ_SUFFICIENT" in js
    assert "空白EVQ充足(" in js
    assert "空白補血" in js
