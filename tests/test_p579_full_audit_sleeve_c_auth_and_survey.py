from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import requests

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from notifications.line_bot_handler import _persist_session_and_clear_biometrics
from worldquant_brain.auth_session import BrainAuthSessionMixin
from worldquant_brain.d0_and_ast_engine import generate_usa_d0_candidates
from worldquant_brain.fastexpr_linter import lint_fastexpr


def test_p579_sleeve_c_live_netting_and_bitunix_block(monkeypatch) -> None:
    monkeypatch.setenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_VENUE", "BINANCE_TESTNET")

    class _DummyBot:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.position = 0.0
            self.position_side = "FLAT"
            self.balance_usdt = 5000.0
            self.entry_price = 0.0
            self.last_price = 100.0
            self.exec_timeframe = "4h"
            self.strategy = SimpleNamespace(min_history_bars=100, enable_pyramiding=False)
            self.strategy_execution_mode = "CONTINUOUS_REBALANCE_MAKER"
            self._last_raw_strategy_weight = 0.40
            self._last_rebalance_state = {"target_weight": 0.40}
            self._netted_target_weight_override = None
            self.risk_manager = SimpleNamespace(initial_capital=5000.0)
            self._last_exec_df = None
            self.step_calls = 0

        def get_equity(self, px: float) -> float:
            return self.balance_usdt

        def step(self, **kwargs) -> None:
            self.step_calls += 1

    mgr = MultiSymbolBotManager(symbols=[])
    b_eth = _DummyBot("ETH/USDT")
    b_link = _DummyBot("LINK/USDT")
    mgr.bots = {"ETH/USDT": b_eth, "LINK/USDT": b_link}
    res = mgr.step_all()
    assert res["ETH/USDT"]["ok"] is True
    assert res["LINK/USDT"]["ok"] is True
    alloc = getattr(mgr, "_last_regime_allocation", None)
    assert isinstance(alloc, dict)
    assert alloc.get("sleeve_c_enabled") is False
    _br_chk = str(alloc.get("sleeve_c_block_reason") or "")
    assert ("INSUFFICIENT_COVERAGE" in _br_chk) or ("OOS_DECAY_GATED" in _br_chk)
    assert alloc.get("live_order_entry_approved") is False
    if alloc.get("chop_dampening_applied"):
        assert b_eth._netted_target_weight_override is not None
        assert abs(b_eth._netted_target_weight_override) < 0.40
    else:
        assert b_eth._netted_target_weight_override is None
    assert b_eth._last_raw_strategy_weight == 0.40

    full_res = mgr.compute_multi_sleeve_netted_targets(
        sleeve_a_weights={"ETH/USDT": 0.40, "LINK/USDT": -0.20},
        sleeve_c_weights={"ETH/USDT": 0.25, "LINK/USDT": -0.25},
    )
    assert full_res.get("sleeve_c_enabled") is True
    assert full_res.get("sleeve_c_block_reason") == ""
    assert float(full_res.get("sleeve_c_coverage") or 0.0) >= 0.99

    monkeypatch.setenv("CRYPTO_VENUE", "BITUNIX_LIVE")
    mgr.step_all()
    assert b_eth._netted_target_weight_override is None


def test_p579_bot_runner_netted_override_preserves_raw_weight() -> None:
    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="4h")
    bot.balance_usdt = 10000.0
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot._last_raw_strategy_weight = 0.0
    bot._netted_target_weight_override = 0.0
    bot._continuous_rebalance_meta = {"deadband": 0.05, "emergency_atr_mult": 4.5, "max_weight": 1.0}
    out = bot._step_continuous_rebalance(
        raw_target_weight=0.35,
        current_price=2000.0,
        atr=40.0,
        total_equity=10000.0,
        min_qty=0.001,
    )
    assert out["action"] == "HOLD"
    assert abs(bot._last_raw_strategy_weight - 0.35) < 1e-9
    assert bot._last_rebalance_state.get("netted_override_applied") is True
    assert abs(float(bot._last_rebalance_state.get("target_weight", 99.0))) < 1e-9


def test_p579_post_persona_resets_stale_signin_cooldown(tmp_path: Path) -> None:
    auth_p = tmp_path / "brain_auth_state.json"
    auth_p.write_text(
        json.dumps(
            {
                "biometrics_required": True,
                "auth_429_blocked_until_utc": "2099-01-01T00:05:00Z",
                "last_signin_epoch": 9999999999.0,
                "signin_attempts_today": 4,
                "auth_attempts_today": 8,
                "last_auth_attempt_utc": "2026-12-26T00:00:00Z",
                "last_error": "LOCAL_SIGNIN_COOLDOWN_800s",
                "persona_url": "https://example.invalid/persona",
            }
        ),
        encoding="utf-8",
    )
    sess = requests.Session()
    sess.cookies.set("t", "dummy-jwt-token")
    _persist_session_and_clear_biometrics(sess, tmp_path)
    st = json.loads(auth_p.read_text(encoding="utf-8"))
    assert st["biometrics_required"] is False
    assert st["auth_429_blocked_until_utc"] is None
    assert st["last_signin_epoch"] == 0.0
    assert st["signin_attempts_today"] == 0
    assert st["auth_attempts_today"] == 0
    assert st["last_auth_attempt_utc"] is None
    assert st["last_error"] is None
    assert "persona_url" not in st
    assert (tmp_path / "brain_session_cookies.json").is_file()


def test_p579_auth_session_clear_resets_cooldown(tmp_path: Path) -> None:
    auth_p = tmp_path / "brain_auth_state.json"
    auth_p.write_text(
        json.dumps(
            {
                "biometrics_required": True,
                "auth_429_blocked_until_utc": "2099-01-01T00:05:00Z",
                "last_signin_epoch": 1700000000.0,
                "last_auth_attempt_utc": "2026-12-26T01:00:00Z",
                "last_error": "ERR",
            }
        ),
        encoding="utf-8",
    )

    class _FakeAuth(BrainAuthSessionMixin):
        def _effective_auth_state_file(self):
            return auth_p

    _FakeAuth()._clear_auth_429_block()
    st = json.loads(auth_p.read_text(encoding="utf-8"))
    assert st["biometrics_required"] is False
    assert st["auth_429_blocked_until_utc"] is None
    assert st["last_signin_epoch"] == 0.0
    assert st["last_auth_attempt_utc"] is None
    assert st["last_error"] is None


def test_p579_usa_d0_new_templates_and_survey_audit() -> None:
    cands = generate_usa_d0_candidates(limit=100)
    assert len(cands) >= 60
    new_ids = {
        "usa_d0_fundamental_54",
        "usa_d0_fundamental_55",
        "usa_d0_fundamental_56",
        "usa_d0_pv_57",
        "usa_d0_pv_58",
        "usa_d0_pv_59",
    }
    found = [c for c in cands if c["id"] in new_ids]
    assert len(found) == 6
    for c in found:
        assert c["validation"].get("ok") is True
        lint = lint_fastexpr(c["expression"], settings=c["settings"], consultant_mode=True)
        assert lint.get("ok") is True, f"{c['id']}: {lint}"

    audit_p = Path(__file__).resolve().parents[1] / "data_persistence" / "survey_full_audit_p579.json"
    assert audit_p.is_file()
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    assert int(audit["total_audited_records"]) >= 70000
    assert int(audit["survey_consolidated"]["total_entries"]) == 55900
    actions = {a["id"]: a["status"] for a in audit["converted_top_actions_p579"]}
    assert actions["ACTION_1_SLEEVE_C_FUNDING_TILT"] == "REVERTED_KEEP_LAM_0"
    assert actions["ACTION_2_USA_D0_ORTHO_TEMPLATES"] == "KEPT_VERIFIED_FE01_FE23"


def test_p579_zero_silent_except_pass_in_prod() -> None:
    root = Path(__file__).resolve().parents[1]
    bad = []
    for rel in (
        "crypto_trading/multi_symbol_runner.py",
        "crypto_trading/bot_runner.py",
        "worldquant_brain/auth_session.py",
        "worldquant_brain/miner_service.py",
        "notifications/line_bot_handler.py",
        "worldquant_brain/d0_and_ast_engine.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8-sig"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                bad.append(f"{rel}:{node.lineno}")
    assert bad == []
