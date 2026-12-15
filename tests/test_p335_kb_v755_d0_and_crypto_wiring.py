"""P335 regression tests for full Vol1-4 KB merge, USA D0 & corr wiring, and Crypto KB/heartbeat fixes."""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.risk_manager import RiskManager, load_crypto_kb_runtime_rules
from scripts.headless_crypto_bot import build_pnl_snapshot
from scripts.kb_pipeline import compile_kb
from worldquant_brain.alpha_factory_v2 import (
    AlphaFactoryV2,
    is_usa_d0_priority_window,
    load_feedback_failure_weights,
    load_kb_runtime_seeds,
)
from worldquant_brain.throughput_and_prescreen import PreFlightAlphaScreener


def test_kb_pipeline_merges_vol1_through_vol4(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir(parents=True)
    v1 = kb_dir / "worldquant_brain_official_kb_v230_clean_quant.json.gz"
    v2 = kb_dir / "worldquant_brain_official_kb_v454_clean_quant.json.gz"
    v3 = kb_dir / "worldquant_brain_official_kb_v715_clean_quant.json.gz"
    v4 = kb_dir / "worldquant_brain_official_kb_v755_clean_quant.json.gz"

    v1.write_bytes(gzip.compress(json.dumps({"vol1_sec": [{"title": "Vol1", "key_finding": "Vol1 rule", "expression": "group_rank(ts_delta(close, 5), subindustry)"}]}).encode("utf-8")))
    v2.write_bytes(gzip.compress(json.dumps({"vol2_sec": [{"title": "Vol2", "key_finding": "Vol2 rule", "expression": "group_neutralize(ts_zscore(open, 20), industry)"}]}).encode("utf-8")))
    v3.write_bytes(gzip.compress(json.dumps({"vol3_sec": [{"title": "Vol3", "key_finding": "Vol3 unique D0 pattern", "expression": "group_rank(fnd6_che / fnd6_ceq, subindustry)"}]}).encode("utf-8")))
    v4.write_bytes(gzip.compress(json.dumps({
        "base_volume_1_file": v1.name,
        "base_volume_2_file": v2.name,
        "base_volume_3_file": v3.name,
        "vol4_sec": [{"title": "Vol4", "key_finding": "Vol4 orthogonal pattern", "expression": "vector_neut(rank(vwap), rank(returns))"}],
    }).encode("utf-8")))

    out_root = tmp_path / "out"
    (out_root / "data_persistence").mkdir(parents=True)
    (out_root / "docs").mkdir(parents=True)
    state_dir = tmp_path / "state"
    res = compile_kb(brain_kb_path=v4, crypto_kb_path=None, out_root=out_root, local_state_dir=state_dir)
    assert res["status"] == "OK"
    seeds_data = json.loads((out_root / "data_persistence" / "kb_runtime_seeds.json").read_text(encoding="utf-8"))
    source_keys = {s.get("source_key") for s in seeds_data.get("seeds") or []}
    assert "vol1_sec" in source_keys
    assert "vol2_sec" in source_keys
    assert "vol3_sec" in source_keys
    assert "vol4_sec" in source_keys


def test_afv2_kb_seeds_feedback_weights_and_usa_d0(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("BRAIN_UNLOCK_EXPERT", raising=False)
    fb_p = tmp_path / "failed_checks_feedback.json"
    fb_p.write_text(
        json.dumps({"failure_code_counts": {"PROD_CORRELATION": 62, "SELF_CORRELATION": 16, "IS_LADDER_SHARPE": 10}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("BRAIN_FAILED_CHECKS_FEEDBACK_PATH", str(fb_p))
    w = load_feedback_failure_weights(root=tmp_path)
    assert w["corr_pressure"] > 0.5
    assert PreFlightAlphaScreener.has_fatal_quick_check(["IS_LADDER_SHARPE"]) is True
    assert PreFlightAlphaScreener.has_fatal_quick_check(["HIGH_TURNOVER"]) is False

    assert is_usa_d0_priority_window(now_utc=datetime(2026, 12, 16, 0, 10, tzinfo=timezone.utc), auth_state_path=tmp_path / "missing_auth.json") is True
    assert is_usa_d0_priority_window(now_utc=datetime(2026, 12, 15, 23, 50, tzinfo=timezone.utc), auth_state_path=tmp_path / "missing_auth.json") is False

    monkeypatch.setenv("BRAIN_FORCE_USA_D0", "1")
    af = AlphaFactoryV2(tmp_path / "afv2_d0.db", batch_size=6)
    af._dispatch_counter = 2
    batch = af._build_stage1_discovery_batch(
        "USA",
        {"fundamental6": ["fnd6_che", "fnd6_ceq", "fnd6_dlc", "fnd6_cogs", "fnd6_capxv", "fnd6_ci"]},
        batch_size=6,
    )
    assert batch
    assert all(int(item["settings"]["delay"]) == 0 for item in batch)
    assert all(float(item["settings"]["truncation"]) == 0.05 for item in batch)
    assert all("regression_neut(" not in item["expression"] for item in batch)
    assert len(load_kb_runtime_seeds(limit=10)) >= 1


def test_crypto_kb_rules_and_non_null_heartbeat_fields(tmp_path: Path) -> None:
    cfg = load_crypto_kb_runtime_rules()
    assert cfg["actionable_rules_count"] >= 1

    ok_block, scale_block, rsn_block = RiskManager.evaluate_kb_crowding_filter(1, 0.0008, kb_rules=cfg)
    assert ok_block is False and scale_block == 0.0 and "KB_FUNDING_CROWDING_BLOCK" in rsn_block

    cost_rej = RiskManager.evaluate_kb_execution_cost(0.0003, entry_mode="taker", exit_mode="taker", slippage_bps=5.0, kb_rules=cfg)
    assert cost_rej["allowed"] is False

    cost_ok = RiskManager.evaluate_kb_execution_cost(0.0030, entry_mode="maker", exit_mode="maker", slippage_bps=1.5, kb_rules=cfg)
    assert cost_ok["allowed"] is True

    mgr = MagicMock()
    real_ts = pd.Timestamp("2026-12-15T16:00:00Z")
    fake_bot = MagicMock()
    fake_bot._entry_bar_ts = real_ts
    fake_bot._last_funding_slot = 62121
    fake_bot.active_stop_loss = 95000.0
    fake_bot.active_take_profit = 105000.0
    fake_bot.entry_fee_usdt = 0.4
    fake_bot.partial_tp_taken = False
    fake_bot.pyramided = False
    fake_bot.pyramid_managed_stop = False
    fake_bot.pyramid_level = 0
    fake_bot.pyramid_last_trigger_px = 0.0
    fake_bot.pyramid_initial_equity = 0.0
    fake_bot._peak_favorable_px = 0.0
    fake_bot._bars_held = 1
    fake_bot._post_exit_cooldown = 0
    fake_bot._locked_dir_until_reset = 0
    fake_bot._pyramid_state = None
    mgr.bots = {"BTC/USDT": fake_bot}
    mgr.status_summary.return_value = [
        {"symbol": "BTC/USDT", "strategy": "s", "position_side": "LONG", "position": 0.01, "entry_price": 100000.0, "balance_usdt": 5000.0, "equity_usdt": 5000.0}
    ]
    snap = build_pnl_snapshot(mgr, initial_total_equity=5000.0, cycle=1, trading_mode="BINANCE_TESTNET")
    sym_row = snap["symbols"][0]
    assert sym_row["entry_bar_ts"] == "2026-12-15T16:00:00+00:00"
    assert sym_row["last_funding_slot"] == 62121
    json.dumps(snap)

    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "BTC/USDT"
    bot.position_side = "FLAT"
    bot.position = 0.0
    bot.entry_price = 0.0
    bot.entry_fee_usdt = 0.0
    bot.balance_usdt = 5000.0
    bot._last_bar_ts = real_ts
    bot._entry_bar_ts = None
    bot.order_manager = MagicMock()
    bot.sync = MagicMock()
    bot.risk_manager = MagicMock()
    bot._compute_order_fee = lambda notional, **kw: notional * 0.0002
    handled, skip_bar = bot._apply_remote_pending_order_status(
        {"side": "BUY", "amount": 0.01, "reduce_only": False, "created_at": "2026-12-15T15:55:00Z"},
        {"status": "closed", "filled": 0.01, "avgPrice": 100000.0, "id": "EX1"},
        cid="CID1",
        ex_oid="EX1",
    )
    assert handled is True and skip_bar is False
    assert bot.position_side == "LONG"
    assert bot._entry_bar_ts == real_ts


def test_p335_doge_p290_integer_shrink_reduceonly_2022_and_statarb_maker(tmp_path: Path) -> None:
    from crypto_trading.instrument_registry import get_instrument_spec
    from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner

    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "DOGE/USDT"
    bot.instrument_spec = get_instrument_spec("DOGE/USDT")
    bot.balance_usdt = 5000.0
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.entry_fee_usdt = 0.0
    bot._last_bar_ts = None
    bot._entry_bar_ts = None
    bot._portfolio_other_net_notional_usdt = -4980.0
    bot._portfolio_other_gross_notional_usdt = 4980.0
    bot.trade_logs = []
    bot.strategy = MagicMock(enable_crash_short_pyramider=False, enable_pyramiding=False)
    bot.reconciliation_service = MagicMock()
    bot.reconciliation_service.is_ready_for_trading.return_value = True
    bot.manual_controller = MagicMock()
    bot.manual_controller.is_symbol_locked.return_value = False
    bot.risk_manager = RiskManager(initial_capital=5000.0)
    bot.order_manager = MagicMock()
    bot.sync = MagicMock()
    bot.exchange_adapter = MagicMock()
    bot.exchange_adapter.mock_mode = False
    bot.exchange_adapter.is_connected = True
    bot.exchange_adapter.fetch_ticker.return_value = {"bid": 0.0446, "ask": 0.0447}
    bot.order_manager.has_unknown_orders.return_value = False
    bot.order_manager.execute_with_idempotency.return_value = {"success": True, "order_id": "EX_D", "filled_qty": 400.0, "price": 0.0446}
    bot.get_equity = lambda px=None: 5000.0
    bot._compute_order_fee = lambda notional, **kw: notional * 0.0002

    ok = bot.execute_order("SELL", 1000.0, 0.04462, reason="doge test")
    assert ok is True
    sent_amt = float(bot.order_manager.execute_with_idempotency.call_args.kwargs["amount"])
    assert sent_amt.is_integer() and sent_amt == 448.0

    bot2 = CryptoTradingBot.__new__(CryptoTradingBot)
    bot2.symbol = "SOL/USDT"
    bot2.instrument_spec = get_instrument_spec("SOL/USDT")
    bot2.balance_usdt = 5000.0
    bot2.position = 56.59
    bot2.position_side = "SHORT"
    bot2.entry_price = 57.0
    bot2.entry_fee_usdt = 0.0
    bot2.partial_tp_taken = False
    bot2.pyramided = False
    bot2._last_bar_ts = None
    bot2._entry_bar_ts = None
    bot2._portfolio_other_net_notional_usdt = 0.0
    bot2._portfolio_other_gross_notional_usdt = 0.0
    bot2.trade_logs = []
    bot2.strategy = MagicMock(enable_crash_short_pyramider=False, enable_pyramiding=False)
    bot2.reconciliation_service = MagicMock()
    bot2.reconciliation_service.is_ready_for_trading.return_value = True
    bot2.manual_controller = MagicMock()
    bot2.manual_controller.is_symbol_locked.return_value = False
    bot2.risk_manager = RiskManager(initial_capital=5000.0)
    bot2.order_manager = MagicMock()
    bot2.sync = MagicMock()
    bot2.order_manager.has_unknown_orders.return_value = False
    bot2.order_manager.execute_with_idempotency.return_value = {"success": False, "error": 'binance {"code":-2022,"msg":"ReduceOnly Order is rejected."}'}
    bot2.exchange_adapter = MagicMock(spec=["fetch_positions", "mock_mode", "is_connected"])
    bot2.exchange_adapter.mock_mode = False
    bot2.exchange_adapter.is_connected = True
    bot2.exchange_adapter.fetch_positions.return_value = []
    bot2.get_equity = lambda px=None: 5000.0
    ok_2022 = bot2.execute_order("BUY", 56.59, 55.22, reason="stop", reduce_only=True, prefer_maker=False)
    assert ok_2022 is False
    assert bot2.position == 0.0 and bot2.position_side == "FLAT"

    import numpy as np
    idx = pd.date_range("2026-01-01", periods=140, freq="4h", tz="UTC")
    rng = np.random.default_rng(7)
    panel = {
        sym: pd.DataFrame({"Open": 100.0, "High": 105.0, "Low": 95.0, "Close": 100.0 + np.cumsum(rng.normal(0.0, 1.0, 140)), "Volume": 1000.0}, index=idx)
        for sym in ("BNB/USDT", "ADA/USDT", "UNI/USDT", "ARB/USDT")
    }
    runner = CrossSectionalStatArbRunner(universe=("BNB/USDT", "ADA/USDT", "UNI/USDT", "ARB/USDT"), state_path=tmp_path / "sa2.json")
    runner.engine.compute_target_weights = lambda _panel: {"BNB/USDT": 0.20, "ADA/USDT": -0.20, "UNI/USDT": 0.0, "ARB/USDT": 0.0}
    adp = MagicMock()
    adp.mock_mode = False
    adp.is_connected = True
    adp.fetch_positions.return_value = []
    adp.fetch_ticker.return_value = {"bid": 99.9, "ask": 100.1}
    adp.place_order.return_value = {"success": False, "error": "-5022 Post Only order will cause match"}
    rec = MagicMock()
    rec.is_ready_for_trading.return_value = True
    runner.maybe_rebalance(adapter=adp, recon_svc=rec, account_equity=5000.0, mode_str="BINANCE_TESTNET", ohlcv_map=panel)
    assert adp.place_order.called
    assert all(c.kwargs.get("order_type") == "limit" and c.kwargs.get("time_in_force") == "GTX" for c in adp.place_order.call_args_list)


def test_p335_afv2_zero_hit_pruning_pp_ortho_and_quarantine_filter(tmp_path: Path) -> None:
    from worldquant_brain.alpha_factory_v2 import POWER_POOL_ORTHO_ARCHETYPES
    from worldquant_brain.miner_service import dedup_and_filter_dispatch_batch

    for aid, fn in POWER_POOL_ORTHO_ARCHETYPES:
        expr, _ = fn("ts_backfill(anl4_eps, 60)", "subindustry", 40, "GBR")
        ok, _, meta = PreFlightAlphaScreener.check_expression(expr, require_power_pool=True)
        assert ok, f"{aid} exceeded Power Pool budget: {meta} / {expr}"

    af = AlphaFactoryV2(tmp_path / "afv2_ucb.db", batch_size=6)
    with af._connect() as conn:
        conn.execute("INSERT INTO afv2_bandit_arms VALUES ('ASI|model68|A01', 'ASI', 'model68', 'A01', 25, 0, 0, 0.0, 9999999999.0, '2026-12-15T00:00:00Z')")
        conn.execute("INSERT INTO afv2_bandit_arms VALUES ('ASI|model68|A02', 'ASI', 'model68', 'A02', 10, 0, 0, 0.0, 0.0, '2026-12-15T00:00:00Z')")
        conn.execute("INSERT INTO afv2_bandit_arms VALUES ('ASI|model240|A01', 'ASI', 'model240', 'A01', 20, 12, 3, 25.0, 0.0, '2026-12-15T00:00:00Z')")
        ranked = af._ucb_rank_datasets(conn, "ASI", ["model68", "model240"])
    assert ranked == ["model240"]

    kept, dropped = dedup_and_filter_dispatch_batch(
        [
            {"expression": "rank(gross_profit / assets)", "settings": {"region": "GLB", "universe": "TOP3000", "delay": 1, "neutralization": "COUNTRY", "decay": 4, "simulationMode": "FULL"}},
            {"expression": "rank(ebitda / assets)", "settings": {"region": "GLB", "universe": "TOP3000", "delay": 1, "neutralization": "COUNTRY", "decay": 4, "simulationMode": "FULL"}},
        ],
        seen_exact_keys=set(),
        blocked_region_skeletons=set(),
        quarantined_fields={("GLB", "gross_profit")},
    )
    assert dropped == 1 and len(kept) == 1 and "ebitda" in kept[0]["expression"]
