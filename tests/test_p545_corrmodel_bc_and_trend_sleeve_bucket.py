from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from crypto_trading.multi_symbol_runner import (
    MultiSymbolBotManager,
    TREND_SLEEVE_SYMBOLS,
    allocate_trend_sleeve_risk_bucket,
)
from worldquant_brain.local_alpha_prescreener import (
    score_alpha_with_surrogate,
    train_brain_surrogate_models,
)


def test_p545_corrmodel_bc_features_train_and_serve_parity(tmp_path: Path) -> None:
    db_path = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE funnel_reference_db (expression TEXT, settings_json TEXT, dataset_id TEXT, outcome TEXT, reason TEXT, updated_at TEXT)"
    )
    rng = np.random.default_rng(7)
    base_dt = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(220):
        ts = (base_dt + timedelta(hours=i * 2)).isoformat()
        is_crowded = i % 2 == 0
        if is_crowded:
            expr = f"rank(ts_mean(fnd_crowded_x, {10 + (i % 5)}))"
            ds = "fundamental6"
            reg = "USA"
            outc = "SUBMIT_FAILED"
            rsn = "PROD_CORRELATION=0.81" if rng.random() < 0.80 else "PASSED"
        else:
            expr = f"group_neutralize(winsorize(rank(ts_backfill(opt_clean_y, {20 + (i % 7)})), std=3.0), subindustry)"
            ds = "option8"
            reg = "IND" if i % 4 == 1 else "JPN"
            outc = "PASSED"
            rsn = "PROD_CORRELATION=0.72" if rng.random() < 0.15 else "PASSED"
        rows.append((expr, json.dumps({"region": reg, "delay": 1}), ds, outc, rsn, ts))
    conn.executemany("INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    res = train_brain_surrogate_models(db_path, model_dir=tmp_path, min_auc_to_save=0.50)
    assert res["ok"] is True
    assert res["saved"] is True
    assert res["corr_model_conditional"] is True
    feat_names = [f[0] for f in res["top_features_corr"]]
    assert "tok_7d_corr_mean" in feat_names
    assert "tok_7d_corr_max" in feat_names
    assert "ast_depth_x_neut" in feat_names

    s_hi = score_alpha_with_surrogate("rank(ts_mean(fnd_crowded_x, 12))", region="USA", dataset_id="fundamental6", delay=1, model_dir=tmp_path)
    s_lo = score_alpha_with_surrogate("group_neutralize(winsorize(rank(ts_backfill(opt_clean_y, 24)), std=3.0), subindustry)", region="JPN", dataset_id="option8", delay=1, model_dir=tmp_path)
    assert s_hi["ok"] is True and s_lo["ok"] is True
    assert s_hi["corr_risk_prob"] > s_lo["corr_risk_prob"]


def test_p545_trend_sleeve_risk_bucket_caps_and_keeps_live_false(monkeypatch) -> None:
    alloc = allocate_trend_sleeve_risk_bucket(
        total_equity_usdt=10000.0,
        sleeve_budget_ratio=0.50,
        max_gross_leverage=1.0,
    )
    assert alloc["live_order_entry_approved"] is False
    assert abs(alloc["sleeve_max_notional_usdt"] - 5000.0) < 1e-6
    assert abs(alloc["vsf_max_notional_usdt"] - 5000.0) < 1e-6
    assert set(alloc["sleeve_symbol_caps_usdt"].keys()) == set(TREND_SLEEVE_SYMBOLS)
    assert abs(sum(alloc["sleeve_symbol_caps_usdt"].values()) - 5000.0) < 1e-3

    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_TESTNET_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_BUDGET_RATIO", "0.50")
    mgr = object.__new__(MultiSymbolBotManager)
    mgr.exchange_adapter = None
    mgr.portfolio_allocator = MagicMock()
    mgr.portfolio_allocator.max_gross_leverage = 1.0
    mgr.portfolio_allocator.evaluate_allocation.side_effect = lambda **kw: kw
    bot_eth = MagicMock(symbol="ETH/USDT", position=1.0, last_price=1600.0, entry_price=1600.0, position_side="LONG", balance_usdt=10000.0)
    bot_eth.get_equity.return_value = 10000.0
    bot_eth.risk_manager.initial_capital = 10000.0
    mgr.bots = {"ETH/USDT": bot_eth}
    mgr.external_positions_notional = {}
    mgr.statarb_symbols = set()

    dec = mgr.evaluate_portfolio_gate("ETH/USDT", 1500.0, mark_prices={"ETH/USDT": 1600.0})
    assert isinstance(dec, dict)
    assert dec["requested_notional_usdt"] > 0.0 and dec["requested_notional_usdt"] <= 1500.0

    bot_eth.position = 1.1
    dec_full = mgr.evaluate_portfolio_gate("ETH/USDT", 500.0, mark_prices={"ETH/USDT": 1600.0})
    assert isinstance(dec_full, dict) or (hasattr(dec_full, "allowed") and dec_full.allowed is False)
