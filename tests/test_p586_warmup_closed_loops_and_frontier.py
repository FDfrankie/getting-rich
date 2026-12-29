from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


def test_p586_crypto_warmup_skips_cycle1_flatten_and_enables_cycle2_netting(monkeypatch):
    from crypto_trading.multi_symbol_runner import MultiSymbolBotManager, PassiveNeutralSleeveStrategy

    monkeypatch.setenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_VENUE", "BINANCE_TESTNET")

    class _DummyStrat:
        pass

    class _PassiveStrat(PassiveNeutralSleeveStrategy):
        def __init__(self):
            pass

    def _make_bot(sym: str, mode: str, strat, pos: float = 0.0, side: str = "FLAT"):
        calls: list[str] = []
        bot = SimpleNamespace(
            symbol=sym,
            strategy=strat,
            strategy_execution_mode=mode,
            position=pos,
            position_side=side,
            balance_usdt=4600.0,
            last_price=100.0,
            exec_timeframe="4h",
            _last_raw_strategy_weight=None,
            _signal_warmed=False,
            _netted_target_weight_override=None,
            _last_exec_df=None,
            _last_signal_dir=0,
            _last_rebalance_state={},
            risk_manager=SimpleNamespace(initial_capital=4600.0),
            pyramid_level=0,
            _pyramid_state=None,
            _step_calls=calls,
        )

        def _fake_step(**_kw):
            calls.append(f"step:{bot._netted_target_weight_override}")
            if mode == "CONTINUOUS_REBALANCE_MAKER":
                bot._last_raw_strategy_weight = -0.25
                bot._signal_warmed = True
            return {"ok": True}

        bot.step = _fake_step
        return bot

    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.exchange_adapter = None
    mgr.portfolio_allocator = None
    mgr.sleeve_c_symbols = {"NEAR/USDT"}
    mgr._step_cycle_count = 0
    mgr._last_corr_matrix = {}
    mgr._last_regime_allocation = None
    mgr._btc_df_ttl_cache = {}
    mgr.bots = {
        "ETH/USDT": _make_bot("ETH/USDT", "CONTINUOUS_REBALANCE_MAKER", _DummyStrat(), pos=0.5, side="SHORT"),
        "XRP/USDT": _make_bot("XRP/USDT", "MAKER_ENTRY_TAKER_SL", _DummyStrat(), pos=0.0, side="FLAT"),
        "NEAR/USDT": _make_bot("NEAR/USDT", "CONTINUOUS_REBALANCE_MAKER", _PassiveStrat(), pos=10.0, side="SHORT"),
    }
    mgr.sync_external_positions = lambda: None
    mgr._load_cached_daily_close_panel = lambda: pd.DataFrame()
    mgr.active_positions_notional = lambda _mp=None: {}
    mgr._compute_portfolio_equity = lambda _mp=None: 4600.0
    mgr._bot_mark_equity = lambda _b, _mp=None: 4600.0
    mgr.evaluate_portfolio_gate = lambda *_a, **_kw: SimpleNamespace(allowed=True, approved_notional_usdt=1000.0, reason="OK")

    def _fake_netted(**_kw):
        res = {
            "sleeve_c_enabled": True,
            "budget_allocation": {"shrinkage_alpha": 0.12},
            "net_weights": {"ETH/USDT": -0.20, "NEAR/USDT": -0.09},
        }
        mgr._last_regime_allocation = res
        return res

    mgr.compute_multi_sleeve_netted_targets = _fake_netted

    r1 = mgr.step_all(mark_prices={"ETH/USDT": 100.0, "XRP/USDT": 1.0, "NEAR/USDT": 2.0})
    assert r1["NEAR/USDT"].get("skipped_by_cold_start_warmup") is True
    assert mgr.bots["NEAR/USDT"]._step_calls == []
    assert mgr._last_regime_allocation is None

    r2 = mgr.step_all(mark_prices={"ETH/USDT": 100.0, "XRP/USDT": 1.0, "NEAR/USDT": 2.0})
    assert "skipped_by_cold_start_warmup" not in r2["NEAR/USDT"]
    assert mgr._last_regime_allocation is not None
    assert mgr._last_regime_allocation["sleeve_c_enabled"] is True
    assert mgr._last_regime_allocation["budget_allocation"]["shrinkage_alpha"] > 0.0
    assert mgr.bots["NEAR/USDT"]._netted_target_weight_override == -0.09


def test_p586_bot_runner_discrete_strategy_sets_signal_warmed():
    src = Path("crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert "self._signal_warmed = True" in src
    assert "_disc_signed = _disc_qty" in src


def test_p586_headless_crypto_heartbeat_resolves_local_state_dir():
    src = Path("scripts/headless_crypto_bot.py").read_text(encoding="utf-8")
    assert "resolve_local_state_dir" in src


def test_p586_brain_timeout_grace_and_heavy_batch_cap():
    mc_src = Path("worldquant_brain/multi_sim_client.py").read_text(encoding="utf-8")
    ms_src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "_stall_grace_sec = 210.0 if len(items) >= 8 else 120.0" in mc_src
    assert "BRAIN_HEAVY_FULL_BATCH_CAP" in ms_src


def test_p586_corrmodel_v5_causal_prior_shift_parity_and_hygiene():
    from worldquant_brain.local_alpha_prescreener import (
        _apply_causal_prior_shift_series,
        _build_prior_shift_state,
        apply_causal_prior_shift,
    )

    raw_p = np.array([0.5, 0.5, 0.5, 0.5])
    y_true = np.array([1, 1, 1, 0])
    regs = ["IND", "IND", "IND", "IND"]
    seed_g = [1] * 15
    st = _build_prior_shift_state(seed_g, ["IND"] * 15, enabled=True, estimator_kind="xgb_prior_shift")
    series_out = _apply_causal_prior_shift_series(
        raw_p,
        y_true,
        regs,
        train_prior=0.25,
        seed_global=st["recent_labels_global"],
        seed_by_region=st["recent_labels_by_region"],
    )
    single_out = apply_causal_prior_shift(
        0.5,
        0.25,
        st["recent_labels_by_region"]["IND"],
        damp=st["damp"],
        min_obs=st["min_obs"],
        window=st["window"],
        pseudo_count=st["pseudo_count"],
    )
    assert abs(float(series_out[0]) - float(single_out)) < 1e-9
    assert float(series_out[0]) > 0.5

    lp_src = Path("worldquant_brain/local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert "int(dly) if dly is not None else 1" in lp_src
    assert 'outc in ("PASSED", "SUBMITTED", "ACCEPTED")' in lp_src


def test_p586_marginal_usd_blended_prior_preserves_usa_d0(tmp_path):
    from worldquant_brain.marginal_usd_allocator import compute_blended_marginal_prior_multipliers

    fake_eval = {
        "ok": True,
        "counterfactual_replay": {
            "static_mean_emv_per_sim": 0.02,
            "bandit_top_quartile_mean_emv_per_sim": 0.01,
        },
        "top_15_arms_ucb": [
            {"region": "IND", "delay": 1, "category": "fundamental", "expected_marginal_usd_score": 0.05},
            {"region": "EUR", "delay": 1, "category": "pv", "expected_marginal_usd_score": 0.02},
            {"region": "KOR", "delay": 1, "category": "pv", "expected_marginal_usd_score": 0.99},
        ],
        "all_arms_ucb": [
            {"region": "IND", "delay": 1, "category": "fundamental", "expected_marginal_usd_score": 0.05},
            {"region": "EUR", "delay": 1, "category": "pv", "expected_marginal_usd_score": 0.02},
            {"region": "KOR", "delay": 1, "category": "pv", "expected_marginal_usd_score": 0.99},
            {"region": "USA", "delay": 0, "category": "pv", "expected_marginal_usd_score": 0.01},
        ],
    }
    out_p = tmp_path / "blended.json"
    with patch("worldquant_brain.marginal_usd_allocator.evaluate_marginal_usd_bandit", return_value=fake_eval):
        res = compute_blended_marginal_prior_multipliers(output_path=out_p)
    bm = res["blended_multipliers"]
    assert "KOR|D1|pv" not in bm
    assert bm["USA|D0|pv"] >= 1.15
    assert bm["USA|D0|fundamental"] >= 1.15
    assert res["blended_vs_static_replay"]["retains_usa_d0_priority"] is True
    assert out_p.is_file()


def test_p586_portfolio_marginal_advisor_excludes_amr_and_builds_baskets(tmp_path, monkeypatch):
    from worldquant_brain.portfolio_marginal_advisor import analyze_portfolio_marginal_gaps

    monkeypatch.setenv("BRAIN_SKIP_AMR_400", "1")
    db_p = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE brain_candidate_pool (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, status TEXT)")
    conn.execute("CREATE TABLE qualified_alpha_archive (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, settings_json TEXT, source TEXT)")
    rows = [
        ("a1", "rank(close - open)", 2.1, 1.4, 0.12, "SUBMITTED", '{"region":"IND","delay":1}', "pv1"),
        ("a2", "rank(sales / assets)", 2.2, 1.5, 0.10, "SUBMITTED", '{"region":"EUR","delay":1}', "fnd6"),
        ("a3", "rank(anl_est - vwap)", 2.0, 1.3, 0.14, "SUBMITTED", '{"region":"GBR","delay":1}', "anl4"),
        ("a4", "rank(ebitda / debt)", 2.4, 1.6, 0.08, "SUBMITTED", '{"region":"GLB","delay":1}', "fnd1"),
    ]
    for aid, expr, sh, fit, to_v, st, sj, src in rows:
        conn.execute("INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?)", (aid, expr, sh, fit, to_v, st))
        conn.execute("INSERT INTO qualified_alpha_archive VALUES (?,?,?,?,?,?,?)", (aid, expr, sh, fit, to_v, sj, src))
    conn.commit()
    conn.close()

    out_p = tmp_path / "adv.json"
    rep = analyze_portfolio_marginal_gaps(vault_db_path=db_p, telemetry_path=tmp_path / "missing.json", output_path=out_p)
    assert rep["ok"] is True
    assert all(g["region"] != "AMR" for g in rep["top_marginal_gaps"])
    assert rep["top_marginal_gaps"][0]["region"] == "USA"
    assert rep["top_marginal_gaps"][0]["delay"] == 0
    assert len(rep["superalpha_3baskets"]) >= 1


def test_p586_ast_genetic_rolling_merge_zero_pruning(tmp_path):
    from worldquant_brain.ast_genetic_synthesizer import run_ast_genetic_synthesis

    db_p = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE funnel_reference_db (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, outcome TEXT, settings_json TEXT, dataset_id TEXT, reason TEXT)")
    conn.execute("CREATE TABLE brain_candidate_pool (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, status TEXT)")
    conn.execute("CREATE TABLE qualified_alpha_archive (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, settings_json TEXT)")
    conn.commit()
    conn.close()

    batch_p = tmp_path / "rolling.json"
    batch_p.write_text(
        json.dumps({
            "batch_id": "ast_genetic_rolling",
            "candidates": [{"expression": "rank(close)", "settings": {"region": "USA", "delay": 0}}],
        }),
        encoding="utf-8",
    )
    rep = run_ast_genetic_synthesis(
        vault_db_path=db_p,
        surrogate_model_dir=tmp_path,
        batch_output_path=batch_p,
        report_output_path=tmp_path / "rep.json",
        rolling_merge=True,
    )
    assert rep["rolling_merge"] is True
    assert rep["prior_rolling_count"] == 1
    assert batch_p.is_file()


def test_p586_tca_wired_into_export_and_line():
    exp_src = Path("scripts/export_crypto_pnl_to_drive.py").read_text(encoding="utf-8")
    line_src = Path("notifications/line_bot_handler.py").read_text(encoding="utf-8")
    assert '"tca": tca_summary' in exp_src
    assert "Crypto TCA：" in line_src
