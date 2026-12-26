from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.leg3_shadow_observer import SYMBOLS_12
from crypto_trading.multi_symbol_runner import (
    MultiSymbolBotManager,
    PassiveNeutralSleeveStrategy,
    _normalize_usdt_symbol,
)
from observability.pnl_attribution import compute_five_factor_pnl_attribution
from scripts.archive_and_prune_ai_tuned_pool import _REPO_ROOT, archive_and_prune_pool
from worldquant_brain.ai_tuned_pool_loader import _iter_batch_files
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.d0_and_ast_engine import generate_usa_d0_candidates
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations


def test_p581_fe24_blocks_numeric_ts_quantile_driver() -> None:
    bad = lint_fastexpr("ts_quantile(returns, 60, 0.1)", settings={"region": "USA", "delay": 1}, consultant_mode=True)
    assert bad["ok"] is False
    assert "FE24" in bad["rules_triggered"]

    good = lint_fastexpr('ts_quantile(returns, 60, driver="gaussian")', settings={"region": "USA", "delay": 1}, consultant_mode=True)
    assert "FE24" not in (good.get("rules_triggered") or [])


def test_p581_all_68_usa_d0_templates_valid_and_desmooth_mutation() -> None:
    cands = generate_usa_d0_candidates(limit=100)
    assert len(cands) == 68
    for c in cands:
        assert c["validation"]["ok"] is True, f"{c['id']}: {c['validation']}"
        lint = lint_fastexpr(c["expression"], settings=c["settings"], consultant_mode=True)
        assert lint["ok"] is True, f"{c['id']}: {lint}"

    muts = build_failure_repair_mutations(
        "winsorize(zscore(ts_decay_linear(divide(close, vwap), 8)), std=3.0)",
        {"region": "USA", "delay": 0, "neutralization": "SUBINDUSTRY", "decay": 6, "truncation": 0.05},
        ["LOW_SHARPE"],
        CrowdedFactorBank(),
    )
    tags = {m[0] for m in muts}
    assert "FIX_D0_DESMOOTH_FAST_REACTION" in tags


def test_p581_ai_pool_loader_prioritizes_usa_d0_files(tmp_path: Path) -> None:
    d = tmp_path / "ai_tuned_alphas"
    d.mkdir()
    (d / "ai_tuned_batch_master.json").write_text("[]", encoding="utf-8")
    (d / "ai_tuned_batch_20261226_2300.json").write_text("[]", encoding="utf-8")
    (d / "ai_tuned_batch_20261224_usa_d0_p565.json").write_text("[]", encoding="utf-8")
    ordered = [p.name for p in _iter_batch_files(d)]
    assert ordered[0] == "ai_tuned_batch_20261224_usa_d0_p565.json"
    assert ordered[-1] == "ai_tuned_batch_master.json"


def test_p581_sleeve_c_12_symbol_expansion_shrinkage_and_bitunix_block(monkeypatch) -> None:
    monkeypatch.setenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_SLEEVE_C_FULL_UNIVERSE", "true")
    monkeypatch.setenv("CRYPTO_VENUE", "BINANCE_TESTNET")

    mgr = MultiSymbolBotManager(symbols=["ETH/USDT", "XRP/USDT"])
    assert len(mgr.sleeve_c_symbols) == 10
    assert len(mgr.bots) == 12
    for s in mgr.sleeve_c_symbols:
        assert isinstance(mgr.bots[s].strategy, PassiveNeutralSleeveStrategy)
        assert mgr.bots[s].strategy_execution_mode == "CONTINUOUS_REBALANCE_MAKER"
        assert CryptoTradingBot._is_symbol_whitelisted_for_entry(s) is True

    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-08-01", periods=90, freq="D", tz="UTC")
    cols = [str(s).replace("/", "") for s in SYMBOLS_12]
    data = {c: 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.025, size=len(idx))) for c in cols}
    panel = pd.DataFrame(data, index=idx)
    sc_w = {_normalize_usdt_symbol(c): (0.10 if i % 2 == 0 else -0.10) for i, c in enumerate(cols)}
    res = mgr.compute_multi_sleeve_netted_targets(
        close_panel_df=panel,
        sleeve_a_weights={"ETH/USDT": 0.25},
        sleeve_b_weights={"XRP/USDT": 0.10},
        sleeve_c_weights=sc_w,
    )
    assert res["sleeve_c_enabled"] is True
    assert float(res["sleeve_c_coverage"]) >= 0.99
    assert float(res["budget_allocation"]["shrinkage_alpha"]) > 0.0

    passive_df = pd.DataFrame(
        {
            "Open": np.linspace(10.0, 12.0, 40),
            "High": np.linspace(10.5, 12.5, 40),
            "Low": np.linspace(9.5, 11.5, 40),
            "Close": np.linspace(10.1, 12.1, 40),
        }
    )
    psig = PassiveNeutralSleeveStrategy().generate_signals(passive_df)
    assert "ATR" in psig.columns and float(psig["ATR"].iloc[-1]) > 0.0
    assert float(psig["target_weight"].iloc[-1]) == 0.0

    monkeypatch.setenv("CRYPTO_VENUE", "BITUNIX_LIVE")
    mgr_live = MultiSymbolBotManager(symbols=["ETH/USDT", "XRP/USDT"])
    assert len(mgr_live.sleeve_c_symbols) == 0
    assert len(mgr_live.bots) == 2
    assert CryptoTradingBot._is_symbol_whitelisted_for_entry("SOL/USDT") is False


def test_p581_rolling_60d_causal_beta_attribution_additivity(tmp_path: Path) -> None:
    db_p = tmp_path / "sys.db"
    mc = tmp_path / "market_cache"
    mc.mkdir()
    rng = np.random.default_rng(11)
    idx = pd.date_range("2026-09-01", periods=100, freq="D", tz="UTC")
    ts_ms = idx.as_unit("ms").asi8
    btc_r = rng.normal(0.001, 0.025, size=len(idx))
    btc_c = 60000.0 * np.cumprod(1.0 + btc_r)
    eth_c = 2500.0 * np.cumprod(1.0 + 1.3 * btc_r + rng.normal(0.0, 0.01, size=len(idx)))
    pd.DataFrame({"OpenTime": ts_ms, "Close": btc_c}).to_csv(mc / "BTCUSDT_1d_1500.csv", index=False)
    pd.DataFrame({"OpenTime": ts_ms, "Close": eth_c}).to_csv(mc / "ETHUSDT_1d_1500.csv", index=False)

    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, timestamp TEXT)")
    conn.execute("CREATE TABLE exchange_income_events (symbol TEXT, income_type TEXT, income REAL, event_time_ms INTEGER)")
    conn.execute("INSERT INTO orders VALUES ('o1', 'ETH/USDT', 'BUY', 'LIMIT', 2500, 1.0, 2500, 0.5, 'FILLED', '2026-11-10T00:00:00Z')")
    conn.execute("INSERT INTO orders VALUES ('o2', 'ETH/USDT', 'SELL', 'LIMIT', 2600, 1.0, 2600, 0.52, 'FILLED', '2026-11-25T00:00:00Z')")
    t_ms = int(datetime(2026, 11, 25, tzinfo=timezone.utc).timestamp() * 1000)
    conn.execute("INSERT INTO exchange_income_events VALUES ('ETHUSDT', 'REALIZED_PNL', 100.0, ?)", (t_ms,))
    conn.execute("INSERT INTO exchange_income_events VALUES ('ETHUSDT', 'COMMISSION', -1.02, ?)", (t_ms,))
    conn.execute("INSERT INTO exchange_income_events VALUES ('ETHUSDT', 'FUNDING_FEE', 0.25, ?)", (t_ms,))
    conn.commit()
    conn.close()

    res = compute_five_factor_pnl_attribution(
        db_p,
        mc,
        cutoff_utc=datetime(2026, 11, 1, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    assert res["ok"] is True
    assert res["cumulative"]["beta_method"] == "rolling_60d_causal_daily_path"
    assert res["cumulative"]["additivity_error_usdt"] == 0.0


def test_p581_archive_script_zero_pruning_guard(monkeypatch) -> None:
    monkeypatch.delenv("BRAIN_ALLOW_AI_POOL_PRUNE", raising=False)
    res = archive_and_prune_pool(_REPO_ROOT, dry_run=False)
    assert res["ok"] is False
    assert res["blocked_reason"] == "ZERO_PRUNING_POLICY_ACTIVE"
