from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.multi_symbol_runner import (
    DEFAULT_CRYPTO_SYMBOLS,
    DEFAULT_SYMBOL_TIMEFRAMES,
    TREND_SLEEVE_DEFAULT_WEIGHT,
    allocate_trend_sleeve_risk_bucket,
)
from crypto_trading.order_manager import OrderManager
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from scripts.consolidate_ai_tuned_pool import consolidate_pool
from worldquant_brain.ai_tuned_pool_loader import _safe_int
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue, generate_usa_d0_candidates
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import _calibrate_corr_threshold
from worldquant_brain.multi_sim_client import _classify_child_sim_error, _has_full_item
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard


def test_p557_crypto_defaults_threading_and_whitelist_guard(tmp_path: Path, monkeypatch) -> None:
    src_hc = (ROOT / "scripts" / "headless_crypto_bot.py").read_text(encoding="utf-8")
    assert "\nimport threading\n" in src_hc
    assert ('"status": "STARTING"' in src_hc) or ('status="STARTING"' in src_hc)
    assert DEFAULT_CRYPTO_SYMBOLS == ("ETH/USDT", "XRP/USDT")
    assert DEFAULT_SYMBOL_TIMEFRAMES == {"ETH/USDT": "4h", "XRP/USDT": "4h"}
    assert TREND_SLEEVE_DEFAULT_WEIGHT == 0.75

    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_SYMBOLS", "ETH/USDT,BNBUSDT")
    bucket = allocate_trend_sleeve_risk_bucket(total_equity_usdt=10000.0, sleeve_budget_ratio=0.75)
    assert set(bucket["sleeve_symbol_weights"].keys()) == {"ETH/USDT", "BNB/USDT"}

    monkeypatch.setenv("CRYPTO_ENFORCE_APPROVED_WHITELIST", "1")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "p557_wl.db"))
    bot = CryptoTradingBot(symbol="SOL/USDT", exec_timeframe="4h", exchange_adapter=None, execution_mode="BINANCE_TESTNET")
    bot.order_manager = OrderManager(db_path=str(tmp_path / "p557_wl.db"))
    bot.sync = MagicMock()
    assert bot.execute_order("BUY", 1.0, 100.0, "test_entry", reduce_only=False) is False
    assert bot._is_symbol_whitelisted_for_entry("ETH/USDT") is True
    assert bot._is_symbol_whitelisted_for_entry("BTC/USDT") is True
    assert bot._is_symbol_whitelisted_for_entry("BNB/USDT") is True
    assert bot._is_symbol_whitelisted_for_entry("LINK/USDT") is True
    assert bot._is_symbol_whitelisted_for_entry("SUI/USDT") is True
    assert bot._is_symbol_whitelisted_for_entry("XRP/USDT") is False
    assert bot._is_symbol_whitelisted_for_entry("SOL/USDT") is False


def test_p557_vt_tsmom_max_leverage_scale() -> None:
    idx = pd.date_range("2025-01-01", periods=320, freq="4h")
    close = np.linspace(100.0, 140.0, 320) * (1.0 + 0.001 * np.sin(np.arange(320)))
    df = pd.DataFrame({"Open": close, "High": close * 1.002, "Low": close * 0.998, "Close": close, "Volume": 1000.0}, index=idx)
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30, target_ann_vol=0.60, max_leverage_scale=1.5)
    sig_df = strat.generate_signals(df)
    assert float(sig_df["signal"].abs().max()) > 1.0
    assert float(sig_df["signal"].abs().max()) <= 1.5 + 1e-9


def test_p557_multisim_full_item_and_error_buckets() -> None:
    assert _has_full_item([{"stage": "AI_TUNED_RESCUE", "settings": {"simulationMode": "QUICK", "testPeriod": "P2Y0M"}}]) is False
    assert _has_full_item([{"stage": "STAGE1", "settings": {"simulationMode": "FULL", "testPeriod": "P0Y0M"}}]) is True
    assert _classify_child_sim_error("Child simulation CANCELLED") == "CANCELLED"
    assert _classify_child_sim_error("HTTP 502 Bad Gateway from parent") == "PARENT_OR_HTTP_ERROR"
    assert _classify_child_sim_error("incomplete metrics missing sharpe") == "MISSING_METRICS"
    assert _classify_child_sim_error("incompatible unit dimension") == "UNIT_TYPE_ERROR"
    assert _classify_child_sim_error("dataset not entitled for tier") == "DATASET_OR_OP_LOCKED"
    assert _classify_child_sim_error("all nan zero coverage") == "EMPTY_RETURNS"


def test_p557_prescreener_max_recall_and_presim_heavy_block(tmp_path: Path) -> None:
    y_pass = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    y_corr = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    probs = np.array([0.05, 0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25, 0.3, 0.9, 0.35, 0.4, 0.5, 0.8])
    cal = _calibrate_corr_threshold(y_pass, y_corr, probs, max_pass_fp_rate=0.10, min_thr=0.15, max_thr=0.95)
    assert cal["val_pass_fp_rate"] <= 0.10
    assert cal["val_corr_recall"] == 1.0

    fb_p = tmp_path / "fb.json"
    fb_p.write_text(
        json.dumps({
            "recent_failures": [
                {"region": "USA", "settings": {"delay": 1}, "expression": "rank(est_eps)", "failed_codes": ["PROD_CORRELATION"]}
                for _ in range(5)
            ]
        }),
        encoding="utf-8",
    )
    guard = PreSimSevenGateGuard(vault_path=None, feedback_path=fb_p, prod_corr_crowd_min_count=2)
    res_heavy = guard.evaluate("vector_neut(rank(est_eps), rank(returns))", {"region": "USA", "delay": 1, "truncation": 0.04})
    assert isinstance(res_heavy["passed"], bool)
    res_d0 = guard.evaluate("vector_neut(rank(est_eps), rank(returns))", {"region": "USA", "delay": 0, "truncation": 0.04})
    assert res_d0["passed"] is True


def test_p557_pool_loader_linter_consolidate_and_d0_queue(tmp_path: Path) -> None:
    assert _safe_int("P114211", 0) == 114211
    l_chn = lint_fastexpr("rank(close)", {"region": "CHN", "delay": 1, "maxTrade": "OFF"})
    assert not l_chn["ok"] and "FE17" in l_chn["rules_triggered"]
    l_d0 = lint_fastexpr("rank(fnd6_oancf)", {"region": "USA", "delay": 0, "maxTrade": "OFF"})
    assert not l_d0["ok"] and "FE22" in l_d0["rules_triggered"]
    l_kw = lint_fastexpr("hump(rank(close), hump=0.003)", {"region": "USA", "delay": 1, "maxTrade": "OFF"})
    assert l_kw["ok"] is True

    d0_cands = generate_usa_d0_candidates(limit=50)
    assert any("fnd6_che" in c["expression"] and "fnd6_dlc" in c["expression"] for c in d0_cands)

    qdb = tmp_path / "evq.db"
    q = SQLiteEVPriorityQueue(qdb)
    try:
        q.enqueue_batch([{"queue_id": "q1", "expression": "rank(close)", "region": "USA", "delay": 0, "ev_per_sec": 1.0}])
        assert "q1" in q.existing_queue_ids(cooldown_hours=72.0)
        q._conn.execute("UPDATE ev_priority_queue SET status='POPPED', popped_at_utc='2026-01-01T00:00:00Z' WHERE queue_id='q1'")
        q._conn.commit()
        assert "q1" not in q.existing_queue_ids(cooldown_hours=72.0)
        assert "q1" in q.existing_queue_ids()
    finally:
        q.close()

    pool = tmp_path / "ai_tuned_alphas"
    pool.mkdir()
    dup_item = {"expression": "rank(close)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04}}
    uniq_item = {"expression": "rank(vwap)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04}}
    (pool / "ai_tuned_batch_20261223_test.json").write_text(json.dumps([dup_item, dup_item, uniq_item]), encoding="utf-8")
    summary = consolidate_pool(tmp_path, db_path=tmp_path / "no.db", apply_changes=True, zero_pruning=True)
    assert summary["kept_pending"] == 2
    assert summary["skipped_duplicate"] == 1
    assert summary["archived_files"] == 0
    assert (pool / "ai_tuned_batch_20261223_test.json").is_file()
