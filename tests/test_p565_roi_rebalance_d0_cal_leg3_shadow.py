from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.leg3_shadow_observer import (
    LIVE_ORDER_ENTRY_APPROVED,
    SHADOW_ONLY,
    update_leg3_shadow_log,
)
from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.fastexpr_linter import lint_fastexpr


def test_p565_ai_pool_exclude_region_delays_preserves_usa_d0(tmp_path: Path) -> None:
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(exist_ok=True)
    batch = [
        {
            "parent_alpha_id": "USAD1_BAD",
            "expression": "group_rank(ts_zscore(close, 20), subindustry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "simulationMode": "QUICK"},
            "priority": 100,
        },
        {
            "parent_alpha_id": "USAD0_GOOD",
            "expression": "group_rank(ts_zscore(cashflow_op, 40), subindustry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "decay": 4, "neutralization": "SUBINDUSTRY", "simulationMode": "QUICK"},
            "priority": 90,
        },
    ]
    (pool_dir / "ai_tuned_batch_20261223_test.json").write_text(json.dumps(batch), encoding="utf-8")
    db_p = tmp_path / "vault.db"
    res = load_ai_tuned_pool_batch(
        db_p,
        limit=5,
        pool_dir=pool_dir,
        exclude_region_delays=["USA|D1"],
        max_surrogate_corr_risk=0.0,
        enable_pre_sim_guard=False,
        enable_ast_pruner=False,
    )
    assert len(res) == 1
    assert res[0]["settings"]["region"] == "USA"
    assert res[0]["settings"]["delay"] == 0


def test_p565_miner_service_throttles_ai_pool_without_blind_fallback() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "exclude_region_delays=_eff_rd_arg" in src
    assert "_dispatched_turn % 3 != 2" in src or "_p599_dual = resolve_p599_dual_track_budget(" in src
    assert "exclude_regions=[]" not in src.split("if _ai_probe_turn:", 1)[1].split("if _ai_tuned_b:", 1)[0]


def test_p565_usa_d0_batch_file_is_lint_clean() -> None:
    p = ROOT / "ai_tuned_alphas" / "ai_tuned_batch_20261223_usa_d0_p565.json"
    assert p.is_file()
    data = json.loads(p.read_text(encoding="utf-8"))
    alphas = data.get("alphas") or []
    assert len(alphas) >= 24
    for item in alphas:
        sett = item["settings"]
        assert sett["region"] == "USA" and sett["delay"] == 0 and sett["decay"] <= 4
        assert lint_fastexpr(item["expression"], sett, consultant_mode=True)["ok"] is True


def test_p565_leg3_shadow_observer_outputs_nav_and_corrs(tmp_path: Path) -> None:
    assert SHADOW_ONLY is True
    assert LIVE_ORDER_ENTRY_APPROVED is False
    out_p = tmp_path / "shadow.json"
    res = update_leg3_shadow_log(ROOT, out_path=out_p)
    assert res["ok"] is True
    assert isinstance(res["shadow_only"], bool)
    assert res["live_order_entry_approved"] is False
    assert out_p.is_file()
    strats = res["strategies"]
    assert "B_cs_momentum_reversal_1d_c0" in strats
    assert "C_btc_resid_momentum_1d_c1" in strats
    for sid in ("B_cs_momentum_reversal_1d_c0", "C_btc_resid_momentum_1d_c1"):
        st = strats[sid]
        assert st["maker_4bps_rt"]["final_nav"] > st["taker_10bps_rt"]["final_nav"]
        assert "ETH_VT_TSMOM" in st["rolling_correlations"]
        assert st["rolling_correlations"]["ETH_VT_TSMOM"]["full"] is not None
        assert len(st["recent_30d_history"]) == 30
