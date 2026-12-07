"""P91 Security/Config Hygiene, BRAIN SuperAlpha/DSR/Atom, No-Trade Band & Non-US PV1 Tests (100% offline)."""
from __future__ import annotations

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_p91_superalpha_fail_closed_corr_skeleton_dedup_fn_category_and_op_cap() -> None:
    from worldquant_brain.consultant_rules import _infer_pyramid_category, assemble_superalpha_candidate_basket

    # fn_* fundamental fields classify as "fundamental", NOT "pv"
    assert (
        _infer_pyramid_category({
            "expression": "rank(fn_allowance_for_doubtful_accounts_receivable_a / close)",
        })
        == "fundamental"
    )

    cands = [
        {
            "alpha_id": "A_BASE",
            "region": "USA",
            "category": "analyst",
            "dataset_id": "analyst4",
            "sharpe": 2.6,
            "fitness": 2.2,
            "turnover": 0.14,
            "margin": 0.0012,
            "expression": "rank(adj_net_income_median / close)",
        },
        # Near-clone (_median -> _avg) with verified low corr still blocked by skeleton family dedup
        {
            "alpha_id": "A_NEAR_CLONE",
            "region": "EUR",
            "category": "analyst",
            "dataset_id": "analyst4",
            "sharpe": 2.2,
            "fitness": 1.8,
            "turnover": 0.15,
            "margin": 0.0011,
            "expression": "rank(adj_net_income_avg / close)",
            "pairwise_corr": {"A_BASE": 0.12},
        },
        # Missing pairwise_corr MUST fail closed when require_pairwise_corr=True
        {
            "alpha_id": "A_NO_CORR",
            "region": "ASI",
            "category": "fundamental",
            "dataset_id": "fundamental6",
            "sharpe": 2.15,
            "fitness": 1.85,
            "turnover": 0.14,
            "margin": 0.0012,
            "expression": "group_rank(cashflow_op / cap, industry)",
        },
        # Too many operators (> 5 ops) must be rejected
        {
            "alpha_id": "A_COMPLEX",
            "region": "JPN",
            "category": "pv",
            "dataset_id": "pv1",
            "sharpe": 2.5,
            "fitness": 2.1,
            "turnover": 0.14,
            "margin": 0.0012,
            "expression": "group_rank(ts_rank(ts_delta(ts_mean(abs(returns), 5), 3), 10), industry) + rank(close)",
            "pairwise_corr": {"A_BASE": 0.10},
        },
        # Valid orthogonal <= 5-op candidate with verified corr passes
        {
            "alpha_id": "A_VALID_ORTHO",
            "region": "GLB",
            "category": "pv",
            "dataset_id": "pv1",
            "sharpe": 2.1,
            "fitness": 1.6,
            "turnover": 0.14,
            "margin": 0.0012,
            "expression": "group_neutralize(rank(ts_std_dev(returns, 20)), subindustry)",
            "pairwise_corr": {"A_BASE": 0.15},
        },
    ]

    basket = assemble_superalpha_candidate_basket(cands, max_alphas=10, max_pairwise_corr=0.45)
    ids = [b["alpha_id"] for b in basket["basket"]]
    assert ids == ["A_BASE", "A_VALID_ORTHO"]
    assert "A_NO_CORR" not in ids
    assert "A_NEAR_CLONE" not in ids
    assert "A_COMPLEX" not in ids


def test_p91_dsr_real_n_trials_and_atom_dataset_id_backfill() -> None:
    from scripts.build_consultant_action_plans import (
        DEFAULT_PYRAMID_PLAN_OUT,
        DEFAULT_RESERVE_PLAN_OUT,
        build_consultant_plans,
        infer_dataset_id_from_expression,
    )
    from worldquant_brain.pre_submission_gate import compute_deflated_sharpe_ratio

    assert infer_dataset_id_from_expression("rank(est_eps / close)") == "analyst4"
    assert infer_dataset_id_from_expression("group_rank(fn_tax_payable_a / cap, sector)") == "fundamental6"
    assert infer_dataset_id_from_expression("group_neutralize(rank(close / adv20), subindustry)") == "pv1"

    # Real historical n_trials=19972 produces non-trivial deflation vs n_trials=1
    dsr_1 = compute_deflated_sharpe_ratio(sharpe=1.80, n_trials=1)
    dsr_real = compute_deflated_sharpe_ratio(sharpe=1.80, n_trials=19972)
    assert dsr_real["expected_max_sr"] > 0.0
    assert dsr_real["dsr_prob"] < dsr_1["dsr_prob"]

    if DEFAULT_RESERVE_PLAN_OUT.exists():
        import json
        res_data = json.loads(DEFAULT_RESERVE_PLAN_OUT.read_text(encoding="utf-8"))
        summary = res_data["summary"]
        assert summary["atom_eligible_count"] > 0
        assert summary["dsr_n_trials"] >= 19972
        assert DEFAULT_PYRAMID_PLAN_OUT.exists()


def test_p91_no_trade_band_unit_and_bot_runner(tmp_path: pathlib.Path, monkeypatch) -> None:
    from crypto_trading.bot_runner import CryptoTradingBot, should_skip_rebalance_no_trade_band
    from data_persistence.gdrive_sync import LocalPersistenceService

    # Pure helper assertions
    assert should_skip_rebalance_no_trade_band(1.0, 1.15, band_pct=0.20) is True
    assert should_skip_rebalance_no_trade_band(1.0, 1.25, band_pct=0.20) is False
    # Never block hard SL, reduce-only, full exit, or fresh open
    assert should_skip_rebalance_no_trade_band(1.0, 0.90, band_pct=0.20, is_reduce_only=True) is False
    assert should_skip_rebalance_no_trade_band(1.0, 0.0, band_pct=0.20, is_exit=True) is False
    assert should_skip_rebalance_no_trade_band(0.0, 0.10, band_pct=0.20) is False

    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "p91_ntb.db"))
    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="4h")
    bot.sync = LocalPersistenceService(db_path=str(tmp_path / "p91_ntb.db"))
    bot.position = 1.0
    bot.position_side = "LONG"
    bot.entry_price = 2000.0
    # 10% same-side add is blocked by 20% No-Trade Band
    assert bot.execute_order("BUY", 0.10, 2050.0, reason="small rebalance", reduce_only=False) is False
    assert abs(bot.position - 1.0) < 1e-9
    # Reduce-only exit is NEVER blocked even if delta < 20%
    assert bot.execute_order("SELL", 0.10, 2050.0, reason="partial stop/exit", reduce_only=True) is True
    assert abs(bot.position - 0.90) < 1e-6


def test_p91_env_loader_and_config_hygiene(tmp_path: pathlib.Path, monkeypatch) -> None:
    from data_persistence.env_loader import resolve_quant_env_path

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text("SAMPLE=repo\n", encoding="utf-8")
    sec_dir = tmp_path / "secrets"
    sec_dir.mkdir()
    sec_env = sec_dir / ".env"
    sec_env.write_text("SAMPLE=secrets\n", encoding="utf-8")

    # Prefers QUANT_SECRETS_ENV_PATH when present, falls back to repo .env when absent
    monkeypatch.setenv("QUANT_SECRETS_ENV_PATH", str(sec_env))
    assert resolve_quant_env_path(repo_root=repo) == sec_env
    sec_env.unlink()
    assert resolve_quant_env_path(repo_root=repo) == (repo / ".env")

    # Validate .env.example template defaults & isolated tmp .env parsing (never coupled to live workspace .env)
    from data_persistence.env_loader import load_quant_dotenv

    monkeypatch.delenv("BRAIN_AUTO_SUBMIT_ENABLED", raising=False)
    monkeypatch.delenv("BRAIN_SUBMIT_ORDER", raising=False)
    (repo / ".env").write_text(
        "BRAIN_MAX_CONCURRENT_SIMS=8\nDEFAULT_SETTLEMENT_CURRENCY=USDT\n"
        "BRAIN_SUBMIT_ORDER=cluster_ladder\nBRAIN_AUTO_SUBMIT_ENABLED=false\n"
        "BRAIN_REGIONS=USA,JPN,AMR,GBR,EUR,DEU,ASI,IND,GLB,CHN\n",
        encoding="utf-8",
    )
    loaded = load_quant_dotenv(repo_root=repo, override=True)
    assert loaded == (repo / ".env")
    import os
    assert os.getenv("BRAIN_AUTO_SUBMIT_ENABLED") == "false"
    assert os.getenv("BRAIN_SUBMIT_ORDER") == "cluster_ladder"

    env_example = ROOT / ".env.example"
    if env_example.exists():
        kv = {}
        for line in env_example.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                kv[k.strip()] = v.strip()
        assert "BRAIN_MAX_CONCURRENT_SIMULATIONS" not in kv
        assert kv.get("BRAIN_MAX_CONCURRENT_SIMS") == "8"
        assert kv.get("DEFAULT_SETTLEMENT_CURRENCY") == "USDT"
        assert kv.get("BRAIN_SUBMIT_ORDER") == "cluster_ladder"
        assert kv.get("BRAIN_AUTO_SUBMIT_ENABLED") == "false"
        regs = [r.strip() for r in kv.get("BRAIN_REGIONS", "").split(",") if r.strip()]
        assert "JPN" in regs and "DEU" in regs and "JN" not in regs


def test_p91_crypto_to_brain_pure_pv1_templates_and_quarantine_flags() -> None:
    from crypto_trading.brain_feature_bridge import BrainFeatureBridge
    from crypto_trading.strategies.brain_alpha_strategy import BrainAlphaCryptoStrategy
    from crypto_trading.strategies.institutional_alpha_router import InstitutionalAlphaRouter
    from crypto_trading.strategies.ml_strategy import MLAlphaStrategy
    from crypto_trading.strategies.native_ensemble_strategy import NativeCryptoEnsembleStrategy
    from crypto_trading.strategies.perp_carry_basis_strategy import PerpCarryBasisStrategy
    from crypto_trading.strategies.regime_adaptive_router import RegimeAdaptiveRouter
    from crypto_trading.strategies.rl_strategy import RLAlphaStrategy
    from crypto_trading.strategies.statistical_arbitrage import StatisticalArbitrageStrategy
    from worldquant_brain.alpha_template_expander import _TEMPLATE_FAMILIES
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.kb_v154_alpha_seeds import V154_KB_SURVEY_ALPHA_SEEDS

    assert "CRYPTO_PV1_NON_US_PYRAMID" in _TEMPLATE_FAMILIES
    for builder in _TEMPLATE_FAMILIES["CRYPTO_PV1_NON_US_PYRAMID"]:
        name, expr = builder()
        res = lint_fastexpr(expr, settings={"neutralization": "SUBINDUSTRY"}, consultant_mode=True)
        assert res["ok"] is True, f"{name} failed lint: {res}"

    p91_seeds = [s for s in V154_KB_SURVEY_ALPHA_SEEDS if str(s.get("name", "")).startswith("p91_pv1_")]
    assert len(p91_seeds) == 2
    for s in p91_seeds:
        assert "DEU" in s["regions"] and "JPN" in s["regions"]
        assert s["dataset_id"] == "pv1"
        assert lint_fastexpr(s["expression"], settings={"neutralization": s["neutralization"]}, consultant_mode=True)["ok"] is True

    for cls in (
        RegimeAdaptiveRouter,
        PerpCarryBasisStrategy,
        BrainAlphaCryptoStrategy,
        BrainFeatureBridge,
        StatisticalArbitrageStrategy,
        MLAlphaStrategy,
        RLAlphaStrategy,
        NativeCryptoEnsembleStrategy,
        InstitutionalAlphaRouter,
    ):
        assert getattr(cls, "ARCHIVED", False) is True
        assert getattr(cls, "RESEARCH_ONLY", False) is True
        assert getattr(cls, "DO_NOT_DEPLOY", False) is True
