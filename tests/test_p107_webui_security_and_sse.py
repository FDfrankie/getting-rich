"""P107 Tests: Web UI Security, Auth/CSRF, CSP, Read-Only GETs, SHORT Close, Audit Log, 7-Domain Obs, SSE & SSRF."""
from __future__ import annotations

import http.client
import json
import os
import sqlite3
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from notifications.alert_manager import (
    PinnedDNSHTTPAdapter,
    SSRFBlockedError,
    _is_safe_webhook_url,
    send_webhook_notification,
)
from observability.audit_log import AuditLog
from web_ui.auth import Role, auth_manager
from web_ui.server import APP_STATE, AppAPIHandler
from web_ui.sse_hub import SSEHub
from worldquant_brain.alpha_vault import AlphaVault


@pytest.fixture()
def web_server(tmp_path: Path):
    orig_audit = APP_STATE.audit_log
    orig_vault = APP_STATE.alpha_vault
    orig_hub = APP_STATE.sse_hub
    orig_mode = APP_STATE.execution_mode
    orig_rep = APP_STATE.last_taiwan_report
    orig_html = APP_STATE.last_taiwan_html
    orig_shut = APP_STATE._shutting_down

    test_db = tmp_path / "p107_test.db"
    APP_STATE.audit_log = AuditLog(test_db)
    APP_STATE.alpha_vault = AlphaVault(db_path=test_db)
    APP_STATE.sse_hub = SSEHub(ring_size=20, max_clients=2)
    APP_STATE._shutting_down = False

    srv = ThreadingHTTPServer(("127.0.0.1", 0), AppAPIHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield srv, port, test_db
    finally:
        APP_STATE._shutting_down = True
        APP_STATE.sse_hub.publish("shutdown", {"bye": True})
        srv.shutdown()
        srv.server_close()
        APP_STATE.audit_log = orig_audit
        APP_STATE.alpha_vault = orig_vault
        APP_STATE.sse_hub = orig_hub
        APP_STATE.execution_mode = orig_mode
        APP_STATE.last_taiwan_report = orig_rep
        APP_STATE.last_taiwan_html = orig_html
        APP_STATE._shutting_down = orig_shut


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    body: dict | bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    hdrs = dict(headers or {})
    if isinstance(body, dict):
        raw = json.dumps(body).encode("utf-8")
    elif isinstance(body, bytes):
        raw = body
    else:
        raw = b""
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_hdrs, data


def _login_session(port: int) -> tuple[str, str]:
    st, hdrs, raw = _http_req(
        port,
        "POST",
        "/api/auth/session",
        body={},
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "Sec-Fetch-Site": "same-origin",
        },
    )
    assert st == 200, raw.decode("utf-8", errors="ignore")
    set_cookie = hdrs.get("set-cookie", "")
    assert "ag_session=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=Strict" in set_cookie
    cookie_pair = set_cookie.split(";", 1)[0].strip()
    payload = json.loads(raw.decode("utf-8"))
    assert payload["authenticated"] is True
    assert payload["csrf_token"]
    return cookie_pair, payload["csrf_token"]


def test_auth_session_me_and_strict_post_guards_on_localhost(web_server):
    _, port, _ = web_server

    # 1. GET /api/auth/me without session -> 401
    st_me_unauth, _, _ = _http_req(port, "GET", "/api/auth/me")
    assert st_me_unauth == 401

    # 2. Create session via POST /api/auth/session
    cookie_pair, csrf = _login_session(port)

    # 3. GET /api/auth/me with cookie -> 200
    st_me, _, raw_me = _http_req(port, "GET", "/api/auth/me", headers={"Cookie": cookie_pair})
    assert st_me == 200
    me_data = json.loads(raw_me.decode("utf-8"))
    assert me_data["authenticated"] is True
    assert me_data["csrf_token"] == csrf

    # 4. Wrong Content-Type -> 415
    st_415, _, _ = _http_req(
        port,
        "POST",
        "/api/crypto/switch_mode",
        body=b"mode=PAPER_SANDBOX",
        headers={
            "Content-Type": "text/plain",
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": cookie_pair,
            "X-CSRF-Token": csrf,
        },
    )
    assert st_415 == 415

    # 5. Missing Origin & Sec-Fetch-Site on localhost -> 403
    st_no_orig, _, _ = _http_req(
        port,
        "POST",
        "/api/crypto/switch_mode",
        body={"mode": "PAPER_SANDBOX"},
        headers={
            "Content-Type": "application/json",
            "Cookie": cookie_pair,
            "X-CSRF-Token": csrf,
        },
    )
    assert st_no_orig == 403

    # 6. Evil Origin / cross-site Sec-Fetch-Site -> 403
    st_evil, _, _ = _http_req(
        port,
        "POST",
        "/api/crypto/switch_mode",
        body={"mode": "PAPER_SANDBOX"},
        headers={
            "Content-Type": "application/json",
            "Origin": "https://evil.example",
            "Sec-Fetch-Site": "cross-site",
            "Cookie": cookie_pair,
            "X-CSRF-Token": csrf,
        },
    )
    assert st_evil == 403

    # 7. Missing session cookie on POST -> 401
    st_401, _, _ = _http_req(
        port,
        "POST",
        "/api/crypto/switch_mode",
        body={"mode": "PAPER_SANDBOX"},
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "X-CSRF-Token": csrf,
        },
    )
    assert st_401 == 401

    # 8. Bad X-CSRF-Token -> 403
    st_bad_csrf, _, _ = _http_req(
        port,
        "POST",
        "/api/crypto/switch_mode",
        body={"mode": "PAPER_SANDBOX"},
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": cookie_pair,
            "X-CSRF-Token": "wrong-token",
        },
    )
    assert st_bad_csrf == 403

    # 9. Valid authenticated POST -> 200
    st_ok, _, raw_ok = _http_req(
        port,
        "POST",
        "/api/crypto/switch_mode",
        body={"mode": "PAPER_SANDBOX"},
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "Sec-Fetch-Site": "same-origin",
            "Cookie": cookie_pair,
            "X-CSRF-Token": csrf,
        },
    )
    assert st_ok == 200
    assert json.loads(raw_ok.decode("utf-8"))["mode"] == "PAPER_SANDBOX"


def test_frozen_brain_submit_returns_409_and_writes_audit(web_server, monkeypatch):
    _, port, test_db = web_server
    cookie_pair, csrf = _login_session(port)
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")
    headers = {
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{port}",
        "Cookie": cookie_pair,
        "X-CSRF-Token": csrf,
    }

    for endpoint, body in (
        ("/api/brain/submit_alpha", {"name": "A1", "expression": "rank(close)"}),
        ("/api/brain/submit_direct", {"brain_alpha_id": "ALPHA123"}),
    ):
        st, _, raw = _http_req(port, "POST", endpoint, body=body, headers=headers)
        assert st == 409
        payload = json.loads(raw.decode("utf-8"))
        assert payload["status"] == "SUBMISSION_FROZEN"

    conn = sqlite3.connect(str(test_db))
    rows = conn.execute("SELECT action, outcome FROM audit_events WHERE component='brain_submit'").fetchall()
    conn.close()
    assert ("submit_alpha", "BLOCKED_FROZEN") in rows
    assert ("submit_direct", "BLOCKED_FROZEN") in rows


def test_five_get_endpoints_are_strictly_readonly_and_post_routes_sync(web_server):
    _, port, test_db = web_server
    cookie_pair, csrf = _login_session(port)

    # Seed one alpha for IQC candidate lookup
    APP_STATE.alpha_vault.save_alpha("IQC_RO_TEST", "rank(close)", sharpe=1.8, fitness=1.5, turnover=20.0)
    APP_STATE.last_taiwan_report = ""
    APP_STATE.last_taiwan_html = ""

    with (
        patch.object(APP_STATE.tw_universe, "sync_from_official_apis") as m_tw_sync,
        patch.object(APP_STATE.report_gen, "generate") as m_rep_gen,
        patch.object(APP_STATE.brain_client, "fetch_challenge_score") as m_chal_fetch,
        patch.object(APP_STATE.brain_score_tracker, "record") as m_chal_rec,
    ):
        # 1 & 2: IQC candidates list & detail must NOT write audit rows on GET
        st1, _, _ = _http_req(port, "GET", "/api/brain/iqc/candidates")
        assert st1 == 200
        st2, _, _ = _http_req(port, "GET", "/api/brain/iqc/candidates/1")
        assert st2 in (200, 404)
        conn = sqlite3.connect(str(test_db))
        iqc_tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "iqc_scoring_audits" in iqc_tables:
            cnt = conn.execute("SELECT COUNT(*) FROM iqc_scoring_audits").fetchone()[0]
            assert cnt == 0
        conn.close()

        # 3: GET /api/taiwan/universe?sync=1 must NOT call sync_from_official_apis
        st3, _, raw3 = _http_req(port, "GET", "/api/taiwan/universe?sync=1")
        assert st3 == 200
        assert json.loads(raw3.decode("utf-8"))["sync_info"] is None
        m_tw_sync.assert_not_called()

        # 4: GET /api/taiwan/report must NOT generate or mutate cached report
        st4, _, raw4 = _http_req(port, "GET", "/api/taiwan/report")
        assert st4 == 200
        assert json.loads(raw4.decode("utf-8"))["generated"] is False
        m_rep_gen.assert_not_called()

        # 5: GET /api/brain/challenge_score?refresh=1 must NOT fetch or record
        st5, _, raw5 = _http_req(port, "GET", "/api/brain/challenge_score?refresh=1")
        assert st5 == 200
        assert json.loads(raw5.decode("utf-8"))["refresh_result"] is None
        m_chal_fetch.assert_not_called()
        m_chal_rec.assert_not_called()

    # Now verify POST /api/taiwan/universe/sync executes sync & writes audit_log
    with patch.object(APP_STATE.tw_universe, "sync_from_official_apis", return_value={"total_symbols": 1800}) as m_post_sync:
        st_ps, _, raw_ps = _http_req(
            port,
            "POST",
            "/api/taiwan/universe/sync",
            body={},
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{port}",
                "Cookie": cookie_pair,
                "X-CSRF-Token": csrf,
            },
        )
        assert st_ps == 200
        assert json.loads(raw_ps.decode("utf-8"))["sync_info"]["total_symbols"] == 1800
        m_post_sync.assert_called_once()


def test_short_close_sends_buy_reduce_only_and_order_forwards_sl_tp_reduce_only(web_server):
    _, port, _ = web_server
    cookie_pair, csrf = _login_session(port)
    APP_STATE.execution_mode = "PAPER_SANDBOX"
    headers = {
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{port}",
        "Cookie": cookie_pair,
        "X-CSRF-Token": csrf,
    }

    bot = APP_STATE.active_bot
    orig_pos, orig_side, orig_ep = bot.position, getattr(bot, "position_side", "FLAT"), bot.entry_price
    calls: list[tuple] = []

    def spy_paper(side, amount, current_price, reason="", reduce_only=False, **kwargs):
        calls.append((side, amount, reduce_only, kwargs))
        return True

    try:
        bot.position = 0.4
        bot.position_side = "SHORT"
        bot.entry_price = 65000.0
        with (
            patch.object(APP_STATE.testnet_client, "fetch_ticker", return_value={"last": 64000.0}),
            patch.object(bot, "execute_paper_order", side_effect=spy_paper),
        ):
            # Partial close SHORT -> must send BUY with reduce_only=True
            st_pc, _, raw_pc = _http_req(
                port,
                "POST",
                "/api/crypto/order",
                body={"action": "partial_close", "pct": 0.5, "symbol": bot.symbol},
                headers=headers,
            )
            assert st_pc == 200
            d_pc = json.loads(raw_pc.decode("utf-8"))
            assert d_pc["side"] == "BUY"
            assert d_pc["reduce_only"] is True
            assert calls[-1][0] == "BUY" and calls[-1][2] is True

            # Close all SHORT -> must send BUY with reduce_only=True
            st_ca, _, raw_ca = _http_req(
                port,
                "POST",
                "/api/crypto/close_all",
                body={},
                headers=headers,
            )
            assert st_ca == 200
            d_ca = json.loads(raw_ca.decode("utf-8"))
            assert d_ca["close_side"] == "BUY"
            assert d_ca["reduce_only"] is True
            assert calls[-1][0] == "BUY" and calls[-1][2] is True

            # Order with stop_loss, take_profit, reduce_only
            st_ord, _, raw_ord = _http_req(
                port,
                "POST",
                "/api/crypto/order",
                body={
                    "side": "BUY",
                    "amount": 0.05,
                    "symbol": bot.symbol,
                    "reduce_only": True,
                    "stop_loss": 61000.0,
                    "take_profit": 70000.0,
                },
                headers=headers,
            )
            assert st_ord == 200
            d_ord = json.loads(raw_ord.decode("utf-8"))
            assert d_ord["reduce_only"] is True
            assert d_ord["stop_loss"] == 61000.0
            assert d_ord["take_profit"] == 70000.0
            assert calls[-1][2] is True
            assert calls[-1][3]["stop_loss"] == 61000.0
            assert calls[-1][3]["take_profit"] == 70000.0
    finally:
        bot.position = orig_pos
        bot.position_side = orig_side
        bot.entry_price = orig_ep


def test_observability_seven_domains_csp_and_static_assets(web_server):
    _, port, _ = web_server
    st_obs, hdr_obs, raw_obs = _http_req(port, "GET", "/api/observability")
    assert st_obs == 200
    assert hdr_obs.get("content-security-policy") == "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'"
    obs = json.loads(raw_obs.decode("utf-8"))["data"]
    assert set(obs["domains"].keys()) == {"brain", "models", "trading", "taiwan", "risk", "execution", "notifications"}

    # Static assets served with strict CSP & ES module MIME type; old patch deleted
    st_html, hdr_html, raw_html = _http_req(port, "GET", "/")
    assert st_html == 200
    assert "frame-ancestors 'none'" in hdr_html.get("content-security-policy", "")
    html_text = raw_html.decode("utf-8")
    assert 'src="/js/app.js"' in html_text
    assert "static_snapshot_patch" not in html_text

    st_js, hdr_js, _ = _http_req(port, "GET", "/js/app.js")
    assert st_js == 200
    assert "javascript" in hdr_js.get("content-type", "")

    st_patch, _, _ = _http_req(port, "GET", "/static_snapshot_patch.js")
    assert st_patch == 404


def test_sse_stream_replay_keepalive_and_eviction_sentinel(web_server):
    _, port, _ = web_server
    # Publish 2 events before connecting
    seq1 = APP_STATE.sse_hub.publish("crypto.order", {"id": 1})
    seq2 = APP_STATE.sse_hub.publish("crypto.order", {"id": 2})

    # Unauthenticated SSE stream must return 401
    unauth_st, _, _ = _http_req(port, "GET", "/api/events/stream")
    assert unauth_st == 401

    from web_ui.auth import Role, auth_manager
    sid = auth_manager.create_session(username="sse_tester", role=Role.OPERATOR)

    # Connect with Last-Event-ID = seq1 -> must replay only seq2, then close when evicted by max_clients=2
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.request(
        "GET",
        "/api/events/stream",
        headers={"Last-Event-ID": str(seq1), "Cookie": f"ag_session={sid}"},
    )
    resp = conn.getresponse()
    assert resp.status == 200
    assert "text/event-stream" in resp.getheader("Content-Type", "")

    # Wait until server handler subscribed client 1, then subscribe 2 more clients to evict client 1 via None sentinel
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not APP_STATE.sse_hub._clients:
        time.sleep(0.02)
    q2 = APP_STATE.sse_hub.subscribe()
    q3 = APP_STATE.sse_hub.subscribe()
    body = resp.read().decode("utf-8")
    conn.close()
    APP_STATE.sse_hub.unsubscribe(q2)
    APP_STATE.sse_hub.unsubscribe(q3)

    assert f"id: {seq2}" in body
    assert f"id: {seq1}" not in body
    assert ": keepalive " in APP_STATE.sse_hub.keepalive_frame()

    # Verify settimeout(None) is ONLY applied inside /api/events/stream handler
    mock_conn = MagicMock()
    h = AppAPIHandler.__new__(AppAPIHandler)
    h.request = mock_conn
    h.connection = mock_conn
    h.path = "/api/status"
    h.setup = lambda: None
    # Simulate normal setup(): 15s timeout
    AppAPIHandler.setup(h)
    mock_conn.settimeout.assert_called_with(15.0)


def test_ssrf_dns_pinning_adapter_rejects_non_global_and_preserves_host():
    assert _is_safe_webhook_url("https://127.0.0.1/hook") is False
    assert _is_safe_webhook_url("https://10.0.0.5/hook") is False
    assert _is_safe_webhook_url("https://169.254.169.254/latest/meta-data") is False
    assert _is_safe_webhook_url("https://100.64.0.1/hook") is False
    assert _is_safe_webhook_url("https://224.0.0.1/hook") is False
    assert _is_safe_webhook_url("https://[::1]/hook") is False
    assert _is_safe_webhook_url("https://[fc00::1]/hook") is False

    # DNS resolving to loopback must fail even when hostname looks public
    with patch("notifications.alert_manager.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
        assert _is_safe_webhook_url("https://hooks.slack.com/services/T/B/X") is False
        assert send_webhook_notification("https://hooks.slack.com/services/T/B/X", "t", "c") is False

    # Adapter resolves once, pins URL to global IP, preserves Host header, and rejects non-global mid-flight
    adapter = PinnedDNSHTTPAdapter()
    import requests
    req = requests.Request("POST", "https://hooks.example.com/abc", json={"text": "hi"}).prepare()

    with (
        patch("notifications.alert_manager.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]) as m_dns,
        patch.object(requests.adapters.HTTPAdapter, "send", return_value=SimpleNamespace(status_code=204)) as m_super_send,
    ):
        resp = adapter.send(req, timeout=3.0)
        assert resp.status_code == 204
        m_dns.assert_called_once()
        sent_req = m_super_send.call_args.args[0]
        assert sent_req.url == "https://93.184.216.34/abc"
        assert sent_req.headers["Host"] == "hooks.example.com"
        assert getattr(sent_req, "_pinned_orig_host") == "hooks.example.com"

    # Reject if DNS returns a non-global IP directly inside adapter.send
    with patch("notifications.alert_manager.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("192.168.1.10", 443))]):
        with pytest.raises(SSRFBlockedError):
            adapter.send(req, timeout=3.0)


def test_all_post_control_endpoints_write_audit_log(web_server, monkeypatch):
    _, port, test_db = web_server
    cookie_pair, csrf = _login_session(port)
    headers = {
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{port}",
        "Cookie": cookie_pair,
        "X-CSRF-Token": csrf,
    }
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")
    APP_STATE.execution_mode = "PAPER_SANDBOX"
    APP_STATE.alpha_vault.save_alpha("AUD_ALPHA", "rank(close)", sharpe=1.8, fitness=1.5, turnover=20.0)

    with (
        patch.object(APP_STATE, "get_taiwan_market_analysis", return_value={"latest_close": 22000.0, "score": 60}),
        patch.object(APP_STATE.report_gen, "generate", return_value="md"),
        patch.object(APP_STATE.report_gen, "generate_html_report", return_value="<p>ok</p>"),
        patch.object(APP_STATE.tw_universe, "sync_from_official_apis", return_value={"total_symbols": 10}),
        patch.object(APP_STATE.testnet_client, "fetch_ticker", return_value={"last": 65000.0}),
        patch.object(APP_STATE.brain_client, "fetch_challenge_score", return_value={"success": False, "status": "OFFLINE"}),
    ):
        post_cases = [
            ("/api/taiwan/universe/sync", {}),
            ("/api/taiwan/generate_report", {"session_type": "盤前晨報"}),
            ("/api/crypto/switch_mode", {"mode": "PAPER_SANDBOX"}),
            ("/api/crypto/bot_control", {"action": "stop", "strategy": "momentum"}),
            ("/api/crypto/order", {"side": "BUY", "amount": 0.01}),
            ("/api/crypto/close_all", {}),
            ("/api/brain/challenge_score", {}),
            ("/api/brain/iqc/recalculate", {"alpha_id": "1"}),
            ("/api/brain/submit_alpha", {"name": "A", "expression": "rank(close)"}),
            ("/api/brain/submit_direct", {"brain_alpha_id": "A1"}),
            ("/api/brain/simulations/manual", {"expression": "rank(close)"}),
            ("/api/brain/simulations", {"expression": "rank(volume)"}),
            ("/api/brain/test_alpha", {"expression": "rank(open)"}),
        ]
        for ep, body in post_cases:
            st, _, _ = _http_req(port, "POST", ep, body=body, headers=headers)
            assert st in (200, 202, 409), f"Unexpected status {st} for {ep}"

    conn = sqlite3.connect(str(test_db))
    events = conn.execute("SELECT component, action FROM audit_events").fetchall()
    conn.close()
    actions = {f"{c}.{a}" for c, a in events}
    expected = {
        "web_auth.create_session",
        "taiwan_universe.sync_official",
        "taiwan_report.generate_report",
        "crypto_control.switch_mode",
        "crypto_control.bot_control",
        "crypto_order.place_order",
        "crypto_order.close_all",
        "brain_score.refresh_challenge_score",
        "brain_iqc.recalculate",
        "brain_submit.submit_alpha",
        "brain_submit.submit_direct",
        "brain_sim.manual_simulation",
        "brain_sim.create_simulation",
        "brain_sim.test_alpha",
    }
    assert expected.issubset(actions)


def test_observability_ssot_dedup_manifest_artifacts_and_handbook(web_server, tmp_path):
    from observability.telemetry import _validate_active_model_and_profile_artifacts

    # 1. SSOT deduplication: web_ui/server.py must not define duplicate _build_seven_domain_observability
    server_src = (Path(__file__).resolve().parent.parent / "web_ui" / "server.py").read_text(encoding="utf-8")
    assert "def _build_seven_domain_observability(" not in server_src
    assert "from observability.telemetry import build_seven_domain_observability" in server_src

    # 2. _validate_active_model_and_profile_artifacts handles approved profiles + quarantined orphan manifests
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "crypto_ppo_agent_manifest.json").write_text(
        json.dumps({"deployment_stage": "ARCHIVED", "approved_for_inference": False}),
        encoding="utf-8",
    )
    (tmp_path / "approved_crypto_profiles.json").write_text(
        json.dumps({
            "live_order_entry_approved": False,
            "profiles": [{"strategy_name": "DonchianTrend4hStrategy", "symbol": "BTC/USDT", "verdict": "PROMOTE"}],
        }),
        encoding="utf-8",
    )
    res = _validate_active_model_and_profile_artifacts(tmp_path)
    assert res["manifest_valid"] is True
    assert "approved_crypto_profiles.json" in res["verified_artifacts"]
    assert "crypto_ppo_agent_manifest.json" in res["archived_manifests"]
    assert res["approved_profiles_count"] == 1

    # 3. /handbook returns 200 HTML with strict CSP (no missing QUANT_HANDBOOK.html 500)
    _, port, _ = web_server
    st_hb, hdr_hb, raw_hb = _http_req(port, "GET", "/handbook")
    assert st_hb == 200
    assert "frame-ancestors 'none'" in hdr_hb.get("content-security-policy", "")
    assert b"<html" in raw_hb.lower()


