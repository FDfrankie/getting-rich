from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager, allocate_trend_sleeve_risk_bucket
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from data_persistence.gdrive_sync import LocalPersistenceService
from notifications import line_bot_handler as lbh
from notifications import line_remote_ops as lro
from portfolio.risk_allocator import PortfolioRiskAllocator
from web_ui.telemetry_reader import TelemetryReader
from worldquant_brain.account_telemetry import format_elite_list_block
from worldquant_brain.consultant_rules import (
    _infer_pyramid_category,
    compute_dynamic_slot_allocation,
    order_candidates_cluster_ladder,
)
from worldquant_brain.corr_immune import has_outer_orthogonalization_ast
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue, validate_usa_d0_expression
from worldquant_brain.reserve_retest_engine import _load_cooled_down_region_delays
from worldquant_brain.underutilized_free_track import UnderutilizedFreeTrackProducer


def test_ai_pool_alphas_and_audit_summary_counts(tmp_path: Path) -> None:
    f_alphas = tmp_path / "batch_alphas.json"
    f_alphas.write_text(json.dumps({"alphas": [{"expr": "a"}, {"expr": "b"}, {"expr": "c"}]}), encoding="utf-8")
    f_audit = tmp_path / "batch_audit.json"
    f_audit.write_text(json.dumps({"audit_summary": {"total_candidates": 42}}), encoding="utf-8")
    assert lbh._count_batch_candidates_fast(f_alphas, use_cache=False) == 3
    assert lbh._count_batch_candidates_fast(f_audit, use_cache=False) == 42
    tr = TelemetryReader.__new__(TelemetryReader)
    assert tr._count_ai_pool_file_cached(f_alphas) == 3
    assert tr._count_ai_pool_file_cached(f_audit) == 42


def test_line_persona_stale_prompt_suppressed_after_success(tmp_path: Path) -> None:
    (tmp_path / "brain_auth_state.json").write_text(json.dumps({"biometrics_required": False}), encoding="utf-8")
    (tmp_path / "line_pending_notices.json").write_text(
        json.dumps(
            {
                "notices": [
                    {"at": "01:00", "category": "persona_required", "text": "🔐 請於 3 分鐘內完成 Persona 驗證：https://x"},
                    {"at": "01:02", "category": "persona_ok", "text": "✅ Persona 驗證成功！新 Session 已生效"},
                    {"at": "01:03", "category": "info", "text": "一般系統通知"},
                ]
            }
        ),
        encoding="utf-8",
    )
    out = lbh._append_recent_notices_preserving_overflow("報表", tmp_path, limit=5)
    assert "請於 3 分鐘內完成 Persona 驗證" not in out
    assert "一般系統通知" in out


def test_usa_d0_category_mapping_and_slot_allocation() -> None:
    assert _infer_pyramid_category({"dataset_id": "model207"}) == "model"
    assert _infer_pyramid_category({"dataset_id": "ai_equity_alpha"}) == "model"
    assert _infer_pyramid_category({"dataset_id": "china_funda_data"}) == "fundamental"
    assert _infer_pyramid_category({"dataset_id": "price_signal_dl"}) == "pv"

    tel = {
        "pyramid_missing_themes": ["USA D0 pv", "USA D0 fundamental"],
        "pyramid_alphas": {"USA": {"D0": {"pv": 0, "fundamental": 0}}},
    }
    alloc = compute_dynamic_slot_allocation(
        submitted_records=[{"region": "CHN", "delay": 1, "category": "pv"}] * 3,
        unlocked_regions=("USA", "CHN", "EUR", "GLB", "IND"),
        total_slots=8,
    )
    slots = alloc.get("exploration_slots") or []
    usa_d0_slots = [s for s in slots if str(s.get("region")).upper() == "USA" and int(s.get("delay", 1)) == 0]
    chn_d1_slots = [s for s in slots if str(s.get("region")).upper() == "CHN" and int(s.get("delay", 1)) == 1]
    assert len(usa_d0_slots) >= 2
    assert len(chn_d1_slots) <= 2

    cands = [
        {"alpha_id": "C1", "region": "CHN", "delay": 1, "category": "pv", "sharpe": 3.5, "fitness": 2.5, "expression": "rank(close)"},
        {"alpha_id": "U0", "region": "USA", "delay": 0, "category": "pv", "sharpe": 2.8, "fitness": 1.6, "expression": "rank(vwap)"},
    ]
    ordered = order_candidates_cluster_ladder(cands, telemetry=tel, require_value_factor=False)
    assert ordered[0]["alpha_id"] == "U0"


def test_d0_validation_default_trunc_and_evq_delay_bucket(tmp_path: Path) -> None:
    res = validate_usa_d0_expression("winsorize(rank(close), std=3.0)", {"region": "USA", "delay": 0, "decay": 3, "neutralization": "SUBINDUSTRY"})
    assert res["ok"] is True
    q = SQLiteEVPriorityQueue(tmp_path / "evq.db")
    q.enqueue_batch(
        [
            {"queue_id": "d0_1", "expression": "rank(close)", "region": "USA", "delay": 0, "universe": "TOP3000", "dataset_id": "pv1", "neutralization": "SUBINDUSTRY", "decay": 2, "truncation": 0.05, "ev_per_sec": 1.0, "source": "TEST"},
            {"queue_id": "d1_1", "expression": "rank(open)", "region": "USA", "delay": 1, "universe": "TOP3000", "dataset_id": "pv1", "neutralization": "SUBINDUSTRY", "decay": 6, "truncation": 0.05, "ev_per_sec": 0.9, "source": "TEST"},
        ]
    )
    popped = q.pop_top_slots(2, max_per_region=1, homogeneous_region=False)
    assert {p["queue_id"] for p in popped} == {"d0_1", "d1_1"}


def test_underutilized_free_track_prefers_d0_before_d1(tmp_path: Path) -> None:
    cat = {
        "by_region_delay": {
            "USA_D1": ["fld_d1_a"],
            "USA_D0": ["fld_d0_a"],
        },
        "by_region_dataset": {
            "USA_D1": {"ds1": [{"id": "fld_d1_a", "type": "MATRIX"}]},
            "USA_D0": {"ds0": [{"id": "fld_d0_a", "type": "MATRIX"}]},
        },
    }
    cp = tmp_path / "uf.json"
    cp.write_text(json.dumps(cat), encoding="utf-8")
    prod = UnderutilizedFreeTrackProducer(catalog_path=cp)
    batch = prod.next_batch(batch_size=4, preferred_region="USA")
    assert batch
    assert int(batch[0]["settings"]["delay"]) == 0


def test_corr_immune_ast_blocks_embedded_dummy_vector_neut() -> None:
    assert has_outer_orthogonalization_ast("group_neutralize(winsorize(vector_neut(rank(a), rank(b)), std=3.0), subindustry)") is True
    assert has_outer_orthogonalization_ast("trade_when(adv20 > 100, winsorize(vector_neut(a, b), std=3.0), -1)") is True
    assert has_outer_orthogonalization_ast("rank(close) + 0 * vector_neut(a, b)") is False


def test_reserve_retest_loads_cooled_down_region_delays(tmp_path: Path) -> None:
    p = tmp_path / "cf.json"
    p.write_text(json.dumps({"brain": {"cooled_down_region_delays": ["USA|D1", "DEU|D1"], "cooled_down_regions": ["DEU"]}}), encoding="utf-8")
    cd = _load_cooled_down_region_delays(p)
    assert ("USA", 1) in cd
    assert ("DEU", 1) in cd
    assert ("USA", 0) not in cd


def test_tsmom_vol_normalized_brake_ignores_noise_and_brakes_shock() -> None:
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=20, fast_lookback_bars=10)
    n = 120
    rng = np.random.default_rng(7)
    base = 100.0 * np.exp(np.cumsum(np.full(n, 0.012) + rng.normal(0.0, 0.018, n)))
    df_noise = pd.DataFrame({"Open": base * 0.995, "High": base * 1.015, "Low": base * 0.985, "Close": base})
    df_noise.iloc[-5:, df_noise.columns.get_loc("Close")] *= np.linspace(1.0, 0.982, 5)
    out_n = strat.generate_signals(df_noise)
    assert float(out_n["trend_agreement_scale"].iloc[-1]) == 1.0

    df_shock = df_noise.copy()
    start_px = float(df_noise["Close"].iloc[-11])
    shock_vals = np.linspace(start_px, start_px * 0.72, 10)
    df_shock.iloc[-10:, df_shock.columns.get_loc("Close")] = shock_vals
    df_shock.iloc[-10:, df_shock.columns.get_loc("Open")] = shock_vals * 1.01
    df_shock.iloc[-10:, df_shock.columns.get_loc("High")] = shock_vals * 1.02
    df_shock.iloc[-10:, df_shock.columns.get_loc("Low")] = shock_vals * 0.98
    out_s = strat.generate_signals(df_shock)
    assert float(out_s["momentum_ret"].iloc[-1]) > 0.01
    assert float(out_s["trend_agreement_scale"].iloc[-1]) == 0.0


def test_multi_symbol_runner_dynamic_sleeve_no_double_vol_and_single_pos_corr(monkeypatch) -> None:
    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_TESTNET_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_BUDGET_RATIO", "0.75")
    monkeypatch.setattr("quant_core.continuous_feedback_engine.load_symbol_feedback_multiplier", lambda *a, **kw: 1.0)
    b_2 = allocate_trend_sleeve_risk_bucket(total_equity_usdt=4000.0, active_symbols=["ETH/USDT", "SUI/USDT"])
    assert abs(b_2["sleeve_symbol_caps_usdt"]["ETH/USDT"] - 1500.0) < 1e-3
    assert b_2["active_sleeve_count"] == 2

    bot = SimpleNamespace(
        symbol="ETH/USDT",
        position=0.0,
        position_side="FLAT",
        balance_usdt=4000.0,
        last_price=2000.0,
        entry_price=0.0,
        strategy_execution_mode="CONTINUOUS_REBALANCE_MAKER",
        strategy=SimpleNamespace(target_ann_vol=0.25, enable_pyramiding=False),
        _last_signal_dir=1,
        get_equity=lambda px: 4000.0,
    )
    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.bots = {"ETH/USDT": bot}
    mgr.portfolio_allocator = PortfolioRiskAllocator(total_equity_usdt=4000.0)
    mgr.external_positions_notional = {}
    mgr.statarb_symbols = set()
    mgr.exchange_adapter = None
    dec = mgr.evaluate_portfolio_gate(
        "ETH/USDT",
        requested_notional_usdt=2000.0,
        is_reduce_only=False,
        mark_prices={"ETH/USDT": 2000.0},
        realized_ann_vol=1.20,
        target_ann_vol=0.25,
        avg_pairwise_corr=0.95,
    )
    assert dec.allowed is True
    assert dec.approved_notional_usdt >= 1999.0


def test_vsf_4h_lookback_scales_from_1h() -> None:
    s1 = VolSqueezeFundingStrategy(timeframe="1h")
    s4 = VolSqueezeFundingStrategy(timeframe="4h")
    assert s1.squeeze_lookback == 96
    assert s4.squeeze_lookback == 24
    assert s1.funding_z_window == 180
    assert s4.funding_z_window == 45
    assert s1.cooldown_bars == 4
    assert s4.cooldown_bars == 1


def test_bot_runner_closes_all_4_trade_log_leaks(tmp_path: Path) -> None:
    db_p = tmp_path / "sys.db"
    sync = LocalPersistenceService(str(db_p))
    assert sync.has_trade_log("OID_1", action="CLOSE") is False
    sync.record_order("ETH/USDT", "SELL", "LIMIT", 2000.0, 1.0, "PARTIALLY_FILLED", "OID_1", 2000.0, 0.4, "test")
    assert sync.has_order("OID_1") is True
    assert sync.has_trade_log("OID_1", action="CLOSE") is False

    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.entry_fee_usdt = 0.0
    bot.balance_usdt = 5000.0
    bot.last_price = 2000.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.partial_tp_taken = False
    bot.pyramided = False
    bot.trade_logs = []
    bot._closed_trade_outcomes = []
    bot._maker_fills_count = 0
    bot._taker_fills_count = 0
    bot._filled_notional_usdt = 0.0
    bot._filled_fee_usdt = 0.0
    bot._last_known_entry_price = 2100.0
    bot._last_known_position_side = "LONG"
    bot.sync = sync
    bot.risk_manager = SimpleNamespace(record_realized_pnl=lambda x: None)
    bot.manual_controller = SimpleNamespace(is_symbol_locked=lambda s: False)
    bot.order_manager = MagicMock()
    bot.exchange_adapter = SimpleNamespace(
        fetch_my_trades=lambda sym, limit=10: [
            {"side": "sell", "order": "OID_9", "amount": 0.5, "price": 2050.0, "fee": {"cost": 0.2}, "info": {"realizedPnl": -25.0}}
        ]
    )
    bot.log = lambda msg: None
    assert bot._is_close_trade_logged("OID_1") is False

    ok = bot._reconcile_missing_close_from_exchange(
        closed_qty=0.5,
        prev_side="LONG",
        prev_entry=2100.0,
        fallback_px=2050.0,
        reason="ORPHAN_TEST",
        order_id="OID_9",
    )
    assert ok is True
    assert sync.has_trade_log("OID_9", action="CLOSE") is True

    pend = {
        "symbol": "ETH/USDT",
        "side": "SELL",
        "amount": 1.0,
        "limit_price": 2000.0,
        "reduce_only": True,
        "reason": "Maker TP",
        "pre_order_pos": 1.0,
        "pre_order_side": "LONG",
    }
    remote = {"id": "OID_1", "status": "closed", "filled": 1.0, "average": 2000.0, "fee": {"cost": 0.4}}
    handled, _ = bot._apply_remote_pending_order_status(pend, remote, cid="C1", ex_oid="OID_1")
    assert handled is True
    assert sync.has_trade_log("OID_1", action="CLOSE") is True


def test_account_telemetry_viable_empty_and_remote_ops_safe_parse(tmp_path: Path, monkeypatch) -> None:
    msg = format_elite_list_block(
        {
            "miner_stats": {"last_flush_summary": {"attempted": 0, "debug": {"stage": "VIABLE_EMPTY"}}},
            "pending_alphas": [{"alpha_id": "A1", "region": "USA", "sharpe": 2.2, "fitness": 1.5, "turnover": 0.15, "score": 65.0}],
        }
    )
    assert "A1" in msg

    monkeypatch.setenv("LINE_REPLY_HOLD_SECONDS", "not_a_number")
    st_dir = tmp_path / "st"
    st_dir.mkdir(parents=True, exist_ok=True)
    stg = tmp_path / "_staging"
    stg.mkdir(parents=True, exist_ok=True)
    (stg / "install_p999_dummy.py").write_text("print('ok')\n", encoding="utf-8")
    res = lro.handle_remote_ops_command(
        "套用補包 install_p999_dummy.py",
        proj_root=tmp_path,
        reply_token="rt",
        replier=lambda t, m: None,
        pusher=lambda m: {"ok": True},
        async_exec=False,
    )
    assert lro._PATCH_RUN_ACTIVE is False
    assert isinstance(res, dict)


def test_corrmodel_decoupled_save_keys_present() -> None:
    import worldquant_brain.local_alpha_prescreener as lap
    src = Path(lap.__file__).read_text(encoding="utf-8")
    assert '"pass_saved": bool(pass_accept)' in src
    assert '"corr_saved": bool(corr_accept)' in src
    assert "_use_pass_new = pass_accept or (not _prev_art.get(\"pass_model\"))" in src
    assert "_use_corr_new = corr_accept or (not _prev_art.get(\"corr_model\"))" in src
