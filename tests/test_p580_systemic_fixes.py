from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from notifications.line_bot_handler import _persist_session_and_clear_biometrics
from notifications.line_remote_ops import handle_remote_ops_command
from observability.pnl_attribution import compute_five_factor_pnl_attribution
from portfolio.regime_risk_allocator import net_cross_sleeve_target_weights
from quant_core.continuous_feedback_engine import run_brain_feedback_cycle
from worldquant_brain.auth_session import AuthDailyLimitError, BrainAuthSessionMixin
from worldquant_brain.consultant_rules import (
    ACTIVE_POWER_POOL_THEMES,
    evaluate_consultant_alpha_quality,
)
from worldquant_brain.d0_and_ast_engine import generate_usa_d0_candidates
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard


def test_p580_auth_cooldown_preserves_cookies_and_load_alias(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("BRAIN_T_COOKIE", raising=False)
    monkeypatch.delenv("BRAIN_COOKIE", raising=False)
    auth_p = tmp_path / "brain_auth_state.json"
    auth_p.write_text(json.dumps({"biometrics_required": False, "last_signin_epoch": 9999999999.0}), encoding="utf-8")

    class _FakeClient(BrainAuthSessionMixin):
        BASE_URL = "https://api.worldquantbrain.com"
        timeout = 5.0
        email = "u@example.com"
        password = "pw"

        def __init__(self) -> None:
            import threading
            self._auth_lock = threading.RLock()
            self._thread_local = threading.local()
            self._fixed_session = requests.Session()
            self._fixed_session.cookies.set("t", "keep-me")
            self._shared_cookies = {"t": "keep-me"}
            self._shared_headers = {}
            self._auth_generation = 1
            self.authenticated = True

        def _effective_auth_state_file(self) -> Path:
            return auth_p

        def _effective_cookie_file(self):
            return None

        def _consume_local_signin_budget(self, *, dry_run: bool = False) -> None:
            raise AuthDailyLimitError("Local sign-in cooldown active (300s remaining)", reason="LOCAL_SIGNIN_COOLDOWN")

    c = _FakeClient()
    st = c._load_auth_state()
    assert st["last_signin_epoch"] == 9999999999.0
    c._auth_obtained_at_monotonic = 0.0
    c._jwt_exp_epoch = 1.0
    c._last_jwt_probe_monotonic = 0.0
    c._fixed_session.get = lambda *a, **kw: SimpleNamespace(status_code=401)
    c._fixed_session.post = lambda *a, **kw: (_ for _ in ()).throw(
        AuthDailyLimitError("Local sign-in cooldown active (300s remaining)", reason="LOCAL_SIGNIN_COOLDOWN")
    )
    c._consume_local_signin_budget = lambda *, dry_run=False: (
        None if dry_run else (_ for _ in ()).throw(AuthDailyLimitError("cooldown", reason="LOCAL_SIGNIN_COOLDOWN"))
    )
    c._check_and_record_auth_attempt = lambda **kw: None
    monkeypatch.setattr("worldquant_brain.auth_session.time.sleep", lambda *_: None)
    try:
        c.authenticate()
    except AuthDailyLimitError as exc:
        assert exc.reason == "LOCAL_SIGNIN_COOLDOWN"
    assert c.authenticated is True or c._fixed_session.cookies.get("t") == "keep-me"


def test_p580_sleeve_c_fail_closed_and_allocator_no_double_scale() -> None:
    mgr = MultiSymbolBotManager(symbols=[])
    b_eth = SimpleNamespace(
        symbol="ETH/USDT",
        strategy=SimpleNamespace(),
        _last_raw_strategy_weight=0.30,
        _last_rebalance_state={"target_weight": 0.30},
    )
    b_link = SimpleNamespace(
        symbol="LINK/USDT",
        strategy=SimpleNamespace(),
        _last_raw_strategy_weight=-0.30,
        _last_rebalance_state={"target_weight": -0.30},
    )
    mgr.bots = {"ETH/USDT": b_eth, "LINK/USDT": b_link}

    partial = mgr.compute_multi_sleeve_netted_targets(
        sleeve_a_weights={"ETH/USDT": 0.30},
        sleeve_c_weights={"ETH/USDT": 0.25, "LINK/USDT": -0.25, "SUI/USDT": -0.25, "BTC/USDT": 0.25},
    )
    assert partial["sleeve_c_enabled"] is False
    assert "INSUFFICIENT_COVERAGE" in partial["sleeve_c_block_reason"]
    assert partial["sleeve_c_dropped_symbols"] == ["BTC/USDT", "SUI/USDT"]
    assert partial["budget_allocation"]["budgets"]["sleeve_c_neutral"] == 0.0

    drift = mgr.compute_multi_sleeve_netted_targets(
        sleeve_a_weights={"ETH/USDT": 0.30},
        sleeve_c_weights={"ETH/USDT": 0.30, "LINK/USDT": 0.20},
    )
    assert drift["sleeve_c_enabled"] is False
    assert "NET_EXPOSURE_DRIFT" in drift["sleeve_c_block_reason"]

    rng = np.random.default_rng(42)
    ret_df = pd.DataFrame(
        rng.normal(0.0, 0.02, size=(60, 2)),
        columns=["ETH/USDT", "LINK/USDT"],
    )
    res = net_cross_sleeve_target_weights(
        {"sleeve_a_trend": {"ETH/USDT": 0.50, "LINK/USDT": -0.50}},
        {"sleeve_a_trend": 1.0},
        target_portfolio_vol=0.30,
        returns_df=ret_df,
        max_gross_leverage=5.0,
    )
    assert abs(float(res["expected_port_vol"]) - 0.30) < 0.03


def test_p580_zero_entry_close_guard_and_exec_quality_stats() -> None:
    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="4h")
    assert isinstance(bot._exec_quality_stats, dict)
    assert bot._exec_quality_stats["maker_fills"] == 0

    bot._last_known_entry_price = 0.0
    bot.exchange_adapter = SimpleNamespace(fetch_my_trades=lambda sym, limit=10: [])
    gross, eff_e = bot._resolve_close_gross_pnl(
        side="SHORT",
        entry_price=0.0,
        fill_price=1558.35,
        qty=0.63,
        order_payload={"id": "16909403305"},
        order_id="16909403305",
    )
    assert gross == 0.0
    assert eff_e == 0.0

    bot.exchange_adapter = SimpleNamespace(
        fetch_my_trades=lambda sym, limit=10: [
            {"order": "16909403305", "info": {"orderId": "16909403305", "realizedPnl": "6.4953"}}
        ]
    )
    gross_r, _ = bot._resolve_close_gross_pnl(
        side="SHORT",
        entry_price=0.0,
        fill_price=1558.35,
        qty=0.63,
        order_payload={},
        order_id="16909403305",
    )
    assert abs(gross_r - 6.4953) < 1e-6

    bot._record_exec_quality_fill(is_maker=True, side="BUY", fill_price=1999.0, arrival_mid=2000.0)
    assert bot._exec_quality_stats["maker_fills"] == 1
    assert bot._exec_quality_stats["is_bps_count"] == 1
    assert bot._exec_quality_stats["is_bps_sum"] < 0.0


def test_p580_corrmodel_no_infinite_retrain_and_no_isotonic_beta(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    models_dir = state_dir / "models"
    models_dir.mkdir(parents=True)
    db_p = state_dir / "alpha_vault.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE funnel_reference_db (id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT INTO funnel_reference_db DEFAULT VALUES", [() for _ in range(150)])
    conn.commit()
    conn.close()
    (models_dir / "brain_surrogate_prescreener.pkl").write_bytes(b"stub")
    (models_dir / "brain_surrogate_prescreener.json").write_text(
        json.dumps({"train_rows": 100, "val_rows": 50, "corr_auc": 0.60, "corr_ece": 0.20}),
        encoding="utf-8",
    )
    called = {"n": 0}
    monkeypatch.setattr(
        "worldquant_brain.local_alpha_prescreener.train_brain_surrogate_models",
        lambda *a, **kw: called.__setitem__("n", called["n"] + 1) or {"ok": True, "saved": False},
    )
    out = run_brain_feedback_cycle(base_dir=tmp_path, state_dir=state_dir, min_new_rows=50)
    assert out["new_rows"] == 0
    assert out["should_retrain"] is False
    assert called["n"] == 0
    assert "train_error" in out

    presc_src = Path(__file__).resolve().parents[1].joinpath("worldquant_brain", "local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert '"kind": "isotonic_beta"' not in presc_src


def test_p580_brain_rules_d0_pm_presim_and_line_fixes(tmp_path: Path) -> None:
    assert ("USA", 0) in ACTIVE_POWER_POOL_THEMES
    vf = evaluate_consultant_alpha_quality(
        {
            "expression": "rank(close)",
            "sharpe": 1.58,
            "fitness": 1.0,
            "turnover": 0.15,
            "margin": 0.001,
            "settings": {"region": "USA", "delay": 1},
        }
    )
    assert not any("SHARPE_BELOW" in r or "FITNESS_BELOW" in r for r in vf["reasons"])

    d0_cands = generate_usa_d0_candidates(limit=100)
    from worldquant_brain.d0_and_ast_engine import validate_usa_d0_expression
    assert all(validate_usa_d0_expression(c["expression"], c["settings"])["ok"] for c in d0_cands)

    from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
    muts = build_failure_repair_mutations(
        "rank(close)",
        {"region": "USA", "delay": 1, "neutralization": "MARKET", "decay": 2, "truncation": 0.08},
        ["LOW_MARGIN", "LOW_FITNESS", "LOW_RETURNS"],
        CrowdedFactorBank(),
    )
    tags = {m[0] for m in muts}
    assert "FIX_LOW_MARGIN_DECAY_HUMP" in tags
    assert "FIX_LOW_FITNESS_SHARPE_TVR" in tags
    assert "FIX_LOW_RETURNS_SHARPE_SCALE" in tags

    guard = PreSimSevenGateGuard()
    guard.prod_corr_heavy_fields[("USA", 1)] = {"anl4_eps_heavy"}
    g_ok = guard.evaluate("vector_neut(rank(anl4_eps_heavy), rank(returns))", {"region": "USA", "delay": 1, "truncation": 0.05})
    assert g_ok["passed"] is True
    assert g_ok["penalty"] <= -4

    rem_p = tmp_path / "line_biometrics_reminder_state.json"
    rem_p.write_text(json.dumps({"reminded_for_current_expiry": True}), encoding="utf-8")
    auth_p = tmp_path / "brain_auth_state.json"
    auth_p.write_text(
        json.dumps(
            {
                "biometrics_required": True,
                "persona_requested_at_utc": "2026-12-26T00:00:00Z",
                "biometrics_set_at_utc": "2026-12-26T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    sess = requests.Session()
    sess.cookies.set("t", "ok")
    _persist_session_and_clear_biometrics(sess, tmp_path)
    st_after = json.loads(auth_p.read_text(encoding="utf-8"))
    rem_after = json.loads(rem_p.read_text(encoding="utf-8"))
    assert "persona_requested_at_utc" not in st_after
    assert "biometrics_set_at_utc" not in st_after
    assert rem_after["reminded_for_current_expiry"] is False

    proj = tmp_path / "proj"
    (proj / "data_persistence").mkdir(parents=True)
    res_ops = handle_remote_ops_command(
        "交辦 P580 測試收單",
        proj_root=proj,
        reply_token="tok",
        replier=lambda *a, **kw: None,
        pusher=lambda *a, **kw: None,
        user_id="U1",
        async_exec=False,
    )
    assert res_ops["ok"] is True
    inbox_p = proj / "OWNER_INBOX.md"
    assert inbox_p.is_file() and "P580 測試收單" in inbox_p.read_text(encoding="utf-8")

    db_attr = tmp_path / "attr.db"
    c = sqlite3.connect(str(db_attr))
    c.execute("CREATE TABLE orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, timestamp TEXT)")
    c.execute("INSERT INTO orders VALUES ('o_none', 'ETH/USDT', 'BUY', 'LIMIT', 2000, 1, 2000, 0.4, 'FILLED', NULL)")
    c.execute("INSERT INTO orders VALUES ('o_fut', 'ETH/USDT', 'BUY', 'LIMIT', 2000, 1, 2000, 0.4, 'FILLED', '2099-01-01T00:00:00Z')")
    c.execute("INSERT INTO orders VALUES ('o_ok', 'ETH/USDT', 'BUY', 'LIMIT', 2000, 1, 2000, 0.4, 'FILLED', '2026-12-20T00:00:00Z')")
    c.commit()
    c.close()
    attr = compute_five_factor_pnl_attribution(
        db_attr,
        tmp_path,
        cutoff_utc=datetime(2026, 12, 1, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 26, tzinfo=timezone.utc),
    )
    assert attr["ok"] is True
    assert attr["cumulative"]["fee_breakdown"]["maker_fills"] == 1
