from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts.headless_crypto_bot import (
    restore_paper_state_from_heartbeat,
    restore_runtime_risk_state_from_heartbeat,
)
from worldquant_brain.consultant_rules import get_region_profile
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.post_mortem_repair import (
    build_failure_repair_mutations,
    run_post_mortem_auto_repair,
)


def test_post_mortem_repair_does_not_self_kill_old_sim_and_setting_repairs(tmp_path: Path) -> None:
    fb_path = tmp_path / "failed_checks_feedback.json"
    q_db = tmp_path / "ev_queue.db"
    rep_path = tmp_path / "repair_report.json"

    fb_payload = {
        "recent_failures": [
            {
                "alpha_id": "old123",
                "region": "USA",
                "expression": "winsorize(zscore(ts_decay_linear(divide(operating_income, add(sales, 1.0)), 8)), std=3.0)",
                "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.04},
                "failed_codes": ["OLD_SIMULATION"],
            },
            {
                "alpha_id": "tvr123",
                "region": "JPN",
                "expression": "winsorize(zscore(ts_delta(divide(ebit, add(assets, 1.0)), 5)), std=3.0)",
                "settings": {"region": "JPN", "delay": 1, "universe": "TOP1600", "neutralization": "SUBINDUSTRY", "decay": 2, "truncation": 0.04},
                "failed_codes": ["HIGH_TURNOVER"],
            },
            {
                "alpha_id": "conc123",
                "region": "EUR",
                "expression": "winsorize(zscore(ts_rank(divide(cashflow_op, add(cap, 1.0)), 20)), std=3.0)",
                "settings": {"region": "EUR", "delay": 1, "universe": "TOP2500", "neutralization": "INDUSTRY", "decay": 4, "truncation": 0.08},
                "failed_codes": ["CONCENTRATED_WEIGHT"],
            },
        ]
    }
    fb_path.write_text(json.dumps(fb_payload), encoding="utf-8")

    rep = run_post_mortem_auto_repair(
        db_path=tmp_path / "nonexistent.db",
        feedback_path=fb_path,
        queue_db_path=q_db,
        vault_path=tmp_path / "nonexistent_vault.json",
        out_report_path=rep_path,
        max_repairs=20,
    )
    assert rep["survivors_count"] >= 3
    assert rep["repair_types"].get("FIX_OLD_SIM_REFRESH", 0) >= 1
    assert rep["repair_types"].get("FIX_HIGH_TVR_DECAY8_HUMP", 0) >= 1
    assert rep["repair_types"].get("FIX_CONC_WEIGHT_WINSOR25", 0) >= 1
    assert rep["reject_counts"].get("AST_SIMILAR", 0) == 0


def test_post_mortem_repair_picks_supported_neutralization_and_full_mode() -> None:
    bank = CrowdedFactorBank(vault_path=None)
    for reg in ("USA", "EUR", "GLB", "ASI", "JPN", "CHN", "IND", "GBR", "DEU", "AMR"):
        muts = build_failure_repair_mutations(
            "winsorize(zscore(ts_rank(returns, 20)), std=3.0)",
            {"region": reg, "delay": 1},
            ["PROD_CORRELATION", "LOW_ROBUST_UNIVERSE_SHARPE"],
            bank,
        )
        unsupported = set(get_region_profile(reg).unsupported_neutralizations)
        for _tag, _expr, sett in muts:
            assert sett.get("neutralization") not in unsupported

    old_muts = build_failure_repair_mutations(
        "winsorize(zscore(ts_rank(returns, 20)), std=3.0)",
        {"region": "USA", "delay": 1, "simulationMode": "QUICK"},
        ["OLD_SIMULATION"],
        bank,
    )
    assert len(old_muts) == 1
    assert old_muts[0][0] == "FIX_OLD_SIM_REFRESH"
    assert old_muts[0][2]["simulationMode"] == "FULL"


def test_restore_runtime_risk_state_preserves_flat_cooldown_and_paper_cont_reb_sl(tmp_path: Path) -> None:
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_payload = {
        "initial_equity_usdt": 5000.0,
        "symbols": [
            {
                "symbol": "ETH/USDT",
                "balance_usdt": 4950.0,
                "position_side": "FLAT",
                "position": 0.0,
                "entry_price": 0.0,
                "post_exit_cooldown": 2,
                "locked_dir_until_reset": -1,
                "strategy_execution_mode": "CONTINUOUS_REBALANCE_MAKER",
            },
            {
                "symbol": "BTC/USDT",
                "balance_usdt": 4950.0,
                "position_side": "SHORT",
                "position": 0.5,
                "entry_price": 1564.3,
                "active_stop_loss": 1736.5,
                "strategy_execution_mode": "CONTINUOUS_REBALANCE_MAKER",
            },
        ],
    }
    hb_path.write_text(json.dumps(hb_payload), encoding="utf-8")

    eth_bot = SimpleNamespace(
        strategy_execution_mode="CONTINUOUS_REBALANCE_MAKER",
        _post_exit_cooldown=0,
        _locked_dir_until_reset=0,
        position_side="FLAT",
        position=0.0,
        entry_price=0.0,
        active_stop_loss=0.0,
    )
    btc_bot = SimpleNamespace(
        strategy_execution_mode="CONTINUOUS_REBALANCE_MAKER",
        _post_exit_cooldown=0,
        _locked_dir_until_reset=0,
        position_side="FLAT",
        position=0.0,
        entry_price=0.0,
        active_stop_loss=0.0,
    )
    mgr = SimpleNamespace(bots={"ETH/USDT": eth_bot, "BTC/USDT": btc_bot})

    restored = restore_runtime_risk_state_from_heartbeat(mgr, hb_path, "BINANCE_TESTNET")
    assert restored == 2
    assert eth_bot._post_exit_cooldown == 2
    assert eth_bot._locked_dir_until_reset == -1
    assert btc_bot.active_stop_loss == 1736.5

    btc_paper = SimpleNamespace(
        strategy_execution_mode="CONTINUOUS_REBALANCE_MAKER",
        balance_usdt=5000.0,
        _post_exit_cooldown=0,
        _locked_dir_until_reset=0,
        position_side="FLAT",
        position=0.0,
        entry_price=0.0,
        active_stop_loss=0.0,
    )
    mgr_paper = SimpleNamespace(bots={"BTC/USDT": btc_paper})
    restore_paper_state_from_heartbeat(mgr_paper, hb_path, "LOCAL_PAPER")
    assert btc_paper.active_stop_loss == 1736.5
