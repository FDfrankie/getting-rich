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
