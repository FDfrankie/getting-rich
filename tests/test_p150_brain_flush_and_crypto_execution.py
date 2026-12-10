from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.order_manager import OrderManager, OrderState
from crypto_trading.testnet_client import _is_ambiguous_timeout_error
from worldquant_brain.brain_client import BrainClient


def test_ambiguous_timeout_excludes_binance_rejections_including_neg5022() -> None:
    assert _is_ambiguous_timeout_error(RuntimeError('binance {"code":-5022,"msg":"Due to the order could not be executed as maker, the Post Only order will be rejected."}')) is False
    assert _is_ambiguous_timeout_error(RuntimeError("Exchange rejected: -2022 ReduceOnly Order is rejected")) is False
    assert _is_ambiguous_timeout_error(RuntimeError('{"code":-2019,"msg":"Margin is insufficient."}')) is False
    assert _is_ambiguous_timeout_error(RuntimeError('{"code":-2011,"msg":"Unknown order sent."}')) is False

    assert _is_ambiguous_timeout_error(RuntimeError("HTTP 502 Bad Gateway")) is True
    assert _is_ambiguous_timeout_error(RuntimeError("503 Service Unavailable")) is True
    assert _is_ambiguous_timeout_error(RuntimeError("504 Gateway Timeout")) is True
    assert _is_ambiguous_timeout_error(RuntimeError("-1007 Timeout waiting for response")) is True
    assert _is_ambiguous_timeout_error(TimeoutError("read timed out")) is True


def test_order_manager_neg5022_marks_rejected_and_reconcile_clears_stale_locks(tmp_path: Path) -> None:
    db_file = tmp_path / "om_p150.db"
    om = OrderManager(db_path=str(db_file))

    class _RejectClient:
        def create_order(self, **kwargs):
            raise RuntimeError('{"code":-5022,"msg":"Post Only order will be rejected"}')

    res = om.execute_with_idempotency(
        client=_RejectClient(),
        symbol="LINK/USDT",
        side="BUY",
        order_type="limit",
        amount=10.0,
        price=14.5,
        post_only=True,
        time_in_force="GTX",
    )
    assert res["success"] is False
    assert res["state"] == OrderState.REJECTED.value
    assert om.has_unknown_orders("LINK/USDT") is False

    # Seed deadlocks matching historical live DB: UNKNOWN (-5022), stale ACKNOWLEDGED, stale SUBMITTING, fresh ACKNOWLEDGED, live open ACKNOWLEDGED
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    fresh_ts = (datetime.now(timezone.utc) - timedelta(seconds=20)).isoformat()
    conn = sqlite3.connect(str(db_file))
    try:
        conn.executemany(
            """
            INSERT INTO idempotent_orders
            (client_order_id, idempotency_key, exchange_order_id, symbol, side, order_type, amount, price, state, error_message, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("cid_unk_5022", "k1", None, "LINK/USDT", "BUY", "LIMIT", 5.0, 14.0, "UNKNOWN", "-5022 Post Only", old_ts, old_ts),
                ("cid_stale_ack", "k2", "ex_filled_1", "APT/USDT", "BUY", "LIMIT", 10.0, 1.5, "ACKNOWLEDGED", None, old_ts, old_ts),
                ("cid_stale_sub", "k3", None, "BTC/USDT", "SELL", "LIMIT", 0.01, 90000.0, "SUBMITTING", None, old_ts, old_ts),
                ("cid_fresh_ack", "k4", "ex_fresh", "ETH/USDT", "BUY", "LIMIT", 0.1, 3000.0, "ACKNOWLEDGED", None, fresh_ts, fresh_ts),
                ("cid_open_ack", "k5", "ex_still_open", "SOL/USDT", "BUY", "LIMIT", 1.0, 130.0, "ACKNOWLEDGED", None, old_ts, old_ts),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    def _mock_fetch(oid: str, sym: str):
        if oid == "ex_filled_1":
            return {"id": oid, "symbol": sym, "status": "filled", "filled": 10.0}
        raise RuntimeError('{"code":-2013,"msg":"Order does not exist."}')

    rec = om.reconcile_open_orders(
        remote_open_orders=[{"id": "ex_still_open", "clientOrderId": "cid_open_ack", "symbol": "SOL/USDT"}],
        fetch_order_fn=_mock_fetch,
        stale_ack_seconds=300.0,
    )
    assert rec["resolved_rejected"] == 1
    assert rec["resolved_filled"] == 1
    assert rec["resolved_cancelled"] == 1
    assert rec["still_open"] == 1

    assert om.get_order("cid_unk_5022")["state"] == OrderState.REJECTED.value
    assert om.get_order("cid_stale_ack")["state"] == OrderState.FILLED.value
    assert om.get_order("cid_stale_sub")["state"] == OrderState.CANCELLED.value
    assert om.get_order("cid_fresh_ack")["state"] == OrderState.ACKNOWLEDGED.value
    assert om.get_order("cid_open_ack")["state"] == OrderState.ACKNOWLEDGED.value
    assert om.has_unknown_orders("LINK/USDT") is False
    assert om.has_unknown_orders("APT/USDT") is False
    assert om.has_unknown_orders("BTC/USDT") is False


def test_bot_runner_passive_bbo_clamp_neg5022_retry_and_cancel_race(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BINANCE_TESTNET_MODE", "true")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "bot_state.db"))

    calls: list[dict] = []

    class _Adapter:
        is_connected = True
        mock_mode = False

        def fetch_ticker(self, symbol: str):
            return {"symbol": symbol, "bid": 14.00, "ask": 14.01, "last": 14.01}

        def create_order(self, **kwargs):
            calls.append(dict(kwargs))
            # Entry BUY: first attempt gets -5022 even at BBO, second deeper passive succeeds
            if kwargs.get("post_only") and not kwargs.get("reduce_only") and len(calls) == 1:
                raise RuntimeError('{"code":-5022,"msg":"Post Only order will be rejected"}')
            # Reduce-only exit LIMIT GTX gets -5022 -> falls back to MARKET IOC
            if kwargs.get("reduce_only") and str(kwargs.get("order_type")).lower() == "limit":
                raise RuntimeError('{"code":-5022,"msg":"Post Only order will be rejected"}')
            return {
                "success": True,
                "order_id": f"EX_{len(calls)}",
                "status": "closed",
                "filled": kwargs["amount"],
                "average": kwargs.get("price") or 14.0,
                "order": {
                    "id": f"EX_{len(calls)}",
                    "status": "closed",
                    "filled": kwargs["amount"],
                    "avgPrice": kwargs.get("price") or 14.0,
                },
            }

    bot = CryptoTradingBot(
        symbol="LINK/USDT",
        exec_timeframe="3m",
        exchange_adapter=_Adapter(),
        execution_mode="BINANCE_TESTNET",
    )
    bot.order_manager = OrderManager(db_path=str(tmp_path / "bot_state.db"))
    bot.sync = MagicMock()
    bot.reconciliation_service = SimpleNamespace(is_ready_for_trading=lambda: True)

    # 1. Entry BUY at ask 14.01 -> clamped to <= 14.00, gets -5022 -> retries deeper passive & fills
    ok_entry = bot.execute_order("BUY", 5.0, 14.01, "Entry_Test", reduce_only=False, prefer_maker=True)
    assert ok_entry is True
    assert len(calls) == 2
    assert calls[0]["price"] <= 14.00
    assert calls[1]["price"] < calls[0]["price"]
    assert bot.position_side == "LONG"
    assert bot.position == 5.0

    # 2. Reduce-only SELL -> GTX gets -5022 -> falls back immediately to MARKET IOC so position closes
    calls.clear()
    ok_exit = bot.execute_order("SELL", 5.0, 14.05, "SL_Exit", reduce_only=True, prefer_maker=True)
    assert ok_exit is True
    assert len(calls) == 2
    assert calls[0]["post_only"] is True and calls[0]["reduce_only"] is True
    assert calls[1]["order_type"] == "market" and calls[1]["time_in_force"] == "IOC" and calls[1]["reduce_only"] is True
    assert bot.position_side == "FLAT"

    # 3. Cancel race (-2011) in _reconcile_pending_limit_order recovers filled order cleanly
    om_claim = bot.order_manager.claim_order("LINK/USDT", "BUY", "LIMIT", 3.0, 14.0, client_order_id="cid_race_1")
    assert om_claim["claimed"] is True
    bot.order_manager.update_order_state("cid_race_1", OrderState.ACKNOWLEDGED, exchange_order_id="ex_race_1")
    bot.pending_limit_order = {
        "symbol": "LINK/USDT",
        "side": "BUY",
        "amount": 3.0,
        "limit_price": 14.0,
        "client_order_id": "cid_race_1",
        "exchange_order_id": "ex_race_1",
        "state": "ACKNOWLEDGED",
    }
    fetch_count = {"n": 0}

    def _race_fetch(oid, sym):
        fetch_count["n"] += 1
        if fetch_count["n"] == 1:
            return {"id": oid, "symbol": sym, "status": "open", "filled": 0.0}
        return {"id": oid, "symbol": sym, "status": "filled", "filled": 3.0, "average": 14.0}

    bot.exchange_adapter = SimpleNamespace(
        fetch_order=_race_fetch,
        cancel_order=lambda order_id=None, symbol=None, client_order_id=None: {"success": False, "error": "-2011 Unknown order sent"},
    )
    skip = bot._reconcile_pending_limit_order()
    assert skip is False
    assert bot.pending_limit_order is None
    assert bot.position_side == "LONG"
    assert bot.position == 3.0
    assert bot.order_manager.get_order("cid_race_1")["state"] == OrderState.FILLED.value


def test_brain_flush_demotes_blocked_pure_pp_and_submits_regular_combined(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "vault_p150.db"
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_GOLD_SAFE_MODE", "true")
    monkeypatch.setenv("BRAIN_DAILY_SUBMIT_LIMIT", "4")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "cluster_ladder")
    monkeypatch.setenv("BRAIN_ALPHA_VAULT_DB", str(db_path))

    sess = MagicMock()
    post_resp = MagicMock(status_code=200, headers={}, content=b'{"status":"COMPLETE"}')
    post_resp.json.return_value = {"status": "COMPLETE"}
    sess.post.return_value = post_resp
    sess.patch.return_value = MagicMock(status_code=200)
    ok_get = MagicMock(
        status_code=200,
        content=b'{"status":"ACTIVE","regular":{"code":"group_rank(ts_zscore(anl4_eps / close, 63), subindustry)"},"settings":{"region":"USA","delay":1,"universe":"TOP3000","neutralization":"SUBINDUSTRY"},"is":{"sharpe":2.3,"fitness":1.4,"turnover":0.18,"margin":0.0018,"checks":[{"name":"SELF_CORRELATION","result":"PASS"}]}}',
    )
    ok_get.json.return_value = json.loads(ok_get.content.decode("utf-8"))
    sess.get.return_value = ok_get

    client = BrainClient(
        email="u@example.com",
        password="pw",
        session=sess,
        db_path=db_path,
        cookie_file=tmp_path / "c_p150_cookies.json",
        auth_state_file=tmp_path / "c_p150_auth.json",
    )
    monkeypatch.setattr(client, "_today_taipei", lambda: "2026-12-10")
    monkeypatch.setattr(client, "authenticate", lambda: True)

    now_iso = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT, universe TEXT)"
        )
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, returns REAL, drawdown REAL, score REAL, region TEXT, settings_json TEXT, planned_date TEXT, status TEXT, source TEXT, created_at TEXT)"
        )
        # 1/1 Pure Power Pool already used today
        conn.execute(
            "INSERT INTO brain_daily_submissions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("PURE_DONE_1", "2026-12-10", now_iso, "POWER_POOL_PURE", "CHN", 1, "ANALYST", "TOP2000U"),
        )
        # Candidate 1: CHN POWER_POOL_PURE (low fitness -> PURE, would previously jump to Tier 0 CAC and block flush)
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "PURE_CHN_1",
                "rank(close / ts_delay(close, 5))",
                1.85,
                0.75,
                0.15,
                0.0025,
                0.12,
                0.04,
                2.2,
                "CHN",
                json.dumps({"region": "CHN", "delay": 1, "universe": "TOP2000U", "neutralization": "SUBINDUSTRY"}),
                "2026-12-10",
                "PENDING",
                "TEST",
                now_iso,
            ),
        )
        # Candidate 2: USA REGULAR eligible alpha
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "REG_USA_1",
                "group_rank(ts_zscore(anl4_eps / close, 63), subindustry) + group_rank(fnd6_ebitda / assets, subindustry) + rank(ts_delta(close, 5))",
                2.30,
                1.40,
                0.18,
                0.0018,
                0.14,
                0.03,
                3.1,
                "USA",
                json.dumps({"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY"}),
                "2026-12-10",
                "PENDING",
                "TEST",
                now_iso,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    verified_ids: list[str] = []

    def _mock_verify(aid: str, is_power_pool: bool = False):
        verified_ids.append(aid)
        return {
            "passed": True,
            "status": "PASSED",
            "reasons": [],
            "metrics": {"sharpe": 2.3, "fitness": 1.4, "turnover": 0.18, "margin": 0.0018},
            "expression": "group_rank(ts_zscore(anl4_eps / close, 63), subindustry)",
            "region": "USA",
            "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY"},
            "sharpe": 2.3,
            "fitness": 1.4,
        }

    monkeypatch.setattr(client, "verify_alpha_for_submission", _mock_verify)

    # Direct Pure-PP submit_alpha must fast-block without spending 20s in verify_alpha_for_submission
    pure_res = client.submit_alpha("PURE_CHN_1", submission_type="POWER_POOL_PURE", power_pool_scope="PURE", day_str="2026-12-10")
    assert pure_res["status"] == "CONSULTANT_POOL_QUOTA_BLOCKED"
    assert verified_ids == []

    # flush_daily_candidates must skip/demote PURE_CHN_1 and submit REG_USA_1 cleanly
    flushed = client.flush_daily_candidates(max_daily_submissions=4, day_str="2026-12-10")

    assert any(r.get("alpha_id") == "REG_USA_1" and r.get("success") is True for r in flushed)
    assert "PURE_CHN_1" not in verified_ids
    assert "REG_USA_1" in verified_ids
