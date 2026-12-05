"""P100 Real Behavioral Verification Suite (Zero Grep-Only Fake Tests)."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd


def test_p100_jwt_exp_decoder_and_cookie_hot_wakeup(tmp_path: Path):
    from worldquant_brain.auth_session import extract_jwt_exp
    from worldquant_brain.miner_service import check_cookie_hot_wakeup

    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
    pl = base64.urlsafe_b64encode(b'{"exp":1893456000}').decode().rstrip("=")
    assert extract_jwt_exp(f"{hdr}.{pl}.sig") == 1893456000.0
    assert extract_jwt_exp("invalid") is None

    ck = tmp_path / "brain_session_cookies.json"
    ck.write_text("{}", encoding="utf-8")
    woke, mt = check_cookie_hot_wakeup(ck, 0.0)
    assert woke is True and mt > 0.0
    woke2, _ = check_cookie_hot_wakeup(ck, mt)
    assert woke2 is False


def test_p100_local_prescreener_tie_break_adv20_multigroup_and_l1():
    from worldquant_brain.local_alpha_prescreener import (
        _neutralize_and_truncate,
        evaluate_fastexpr,
        is_pure_pv_fastexpr,
    )

    # cap is NOT in pure PV without panel; adv20 IS derived from close*volume
    assert is_pure_pv_fastexpr("rank(cap)") is False
    assert is_pure_pv_fastexpr("rank(close / adv20)") is True

    dates = pd.date_range("2025-01-01", periods=30, freq="B")
    cols = [f"S{i}" for i in range(20)]
    # Tie test: max value 10.0 occurs at index -4 AND index -2 -> BRAIN returns 1.0 (most recent!)
    vals = np.zeros((30, 20), dtype=float)
    vals[-4, :] = 10.0
    vals[-2, :] = 10.0
    close = pd.DataFrame(vals + 100.0, index=dates, columns=cols)
    volume = pd.DataFrame(np.full((30, 20), 1000.0), index=dates, columns=cols)
    am = evaluate_fastexpr("ts_arg_max(close, 6)", {"close": close, "volume": volume})
    assert float(am.iloc[-1, 0]) == 1.0

    # Multi-level groups dict: market vs subindustry must differ when subindustry varies
    rng = np.random.default_rng(7)
    close_r = pd.DataFrame(rng.uniform(10, 100, size=(30, 20)), index=dates, columns=cols)
    groups_map = {"subindustry": pd.Series(["G1" if i < 10 else "G2" for i in range(20)], index=cols)}
    g_sub = evaluate_fastexpr("group_rank(close, subindustry)", {"close": close_r}, groups=groups_map)
    g_mkt = evaluate_fastexpr("group_rank(close, market)", {"close": close_r}, groups=groups_map)
    assert not np.allclose(g_sub.iloc[-1].to_numpy(), g_mkt.iloc[-1].to_numpy())

    # _neutralize_and_truncate keeps |w| <= 0.08, net == 0, AND healthy L1 booksize (not shrunk 3.1x!)
    raw_w = pd.DataFrame(rng.normal(0.0, 2.0, size=(10, 20)), index=dates[:10], columns=cols)
    nw = _neutralize_and_truncate(raw_w, truncation=0.08, iterations=3)
    assert float(nw.abs().max().max()) <= 0.0800001
    assert float(nw.sum(axis=1).abs().max()) < 1e-6
    assert float(nw.abs().sum(axis=1).mean()) > 0.85


def test_p100_order_manager_no_nameerror_and_crash_cascade_short_unlock(tmp_path: Path):
    from types import SimpleNamespace
    from crypto_trading.order_manager import OrderManager
    from crypto_trading.regime_filter import HierarchicalRegimeFilter
    from quant_core.db import managed_connection
    from quant_core.shared_factors import btc_beta_residual, rolling_skewness_and_vov, signed_amihud

    # OrderManager execute_with_idempotency accepts post_only & time_in_force without NameError!
    om = OrderManager(db_path=str(tmp_path / "om.db"))
    seen_kwargs = {}

    def _fake_exec(**kw):
        seen_kwargs.update(kw)
        return {"success": True, "order_id": "OID_1", "filled_qty": 1.0, "avg_price": 2000.0, "status": "FILLED"}

    res = om.execute_with_idempotency(
        client=SimpleNamespace(create_order=_fake_exec),
        symbol="ETH/USDT", side="SELL", order_type="LIMIT", amount=1.0, price=2000.0,
        reduce_only=False, post_only=True, time_in_force="IOC",
    )
    assert res["success"] is True
    assert seen_kwargs.get("time_in_force") == "IOC"
    assert "post_only" not in seen_kwargs  # IOC forces post_only=False!

    # HierarchicalRegimeFilter unlocks shorts during extreme crash (atr_pct > 4.5% & downtrend)
    n = 60
    prices = np.concatenate([np.linspace(100.0, 95.0, 40), np.linspace(95.0, 55.0, 20)])
    df = pd.DataFrame({
        "Open": prices * 1.03,
        "High": prices * 1.05,
        "Low": prices * 0.94,
        "Close": prices,
        "Volume": np.full(n, 5000.0),
    })
    reg = HierarchicalRegimeFilter().detect_regime(df)
    assert reg["regime"] == "CRASH_CASCADE"
    assert reg["allow_short"] is True
    assert reg["allow_long"] is False

    # Shared cross-domain factors run cleanly & causally
    sa = signed_amihud(df["Close"], df["Volume"])
    sk, vov = rolling_skewness_and_vov(df["Close"])
    res_b = btc_beta_residual(df["Close"], df["Close"] * 1.01)
    assert len(sa) == n and len(sk) == n and len(vov) == n and len(res_b) == n

    # quant_core.db isolation_level=None is preserved (autocommit) & foreign_keys=ON
    with managed_connection(str(tmp_path / "test_iso.db"), isolation_level=None) as conn:
        assert conn.isolation_level is None
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1


def test_p100_q4_submission_days_and_state_paths():
    from data_persistence.state_paths import is_cloud_synced_path
    from worldquant_brain.consultant_rules import get_quarter_submission_days_status

    assert is_cloud_synced_path(r"G:\My Drive\炒幣lpha_vault.db") is True
    st = get_quarter_submission_days_status(["2026-12-05T10:00:00Z", "2026-12-05T15:00:00Z"], today_iso="2026-12-05")
    assert st["distinct_days_completed"] == 1
    assert st["remaining_needed"] == 19
    assert st["on_track"] is True
