from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pandas as pd

from model_governance.governance import ArtifactRegistry, _safe_sha256_match, validate_ppo_action_distribution
from notifications.alert_manager import AlertManager
from observability.audit_log import scrub
from observability.telemetry import build_platform_observability_report
from quant_core.bcave_detector import BCaveChangePointDetector
from quant_core.cross_domain_signals import hump_deadband_weights, winsorize_series
from quant_core.pre_screen import triple_barrier_outcomes
from quant_core.regime_overlay import causal_mtf_align
from web_ui.auth import AuthManager
from web_ui.trading_snapshot_api import get_trading_snapshot_response
from worldquant_brain.alpha_factory_v2 import GOLD_OPERATORS, REGION_CONFIGS


def test_p233_alert_manager_governance_and_regime_overlay(tmp_path):
    def _boom(_ev):
        raise RuntimeError("sink down")

    mgr = AlertManager(cooldown_seconds=float("nan"), sink=_boom)
    assert mgr.cooldown_seconds == 60.0
    assert mgr.emit("risk", "test alert", now=float("nan")) is True

    assert _safe_sha256_match("abcd", "ABCD") is True
    assert _safe_sha256_match("abcd", "中文") is False
    assert validate_ppo_action_distribution([0.5, 0.5], min_entropy_threshold=float("nan")) == (False, 0.0)
    reg = ArtifactRegistry(str(tmp_path))
    assert reg.verify_and_quarantine_if_untrusted(str(tmp_path / "missing.bin")) == (False, "ARTIFACT_NOT_FOUND")

    idx = pd.date_range("2026-01-01", periods=4, freq="1h")
    unsorted_htf = pd.DataFrame({"x": [2.0, 1.0]}, index=[idx[2], idx[0]])
    aligned = causal_mtf_align(idx, unsorted_htf, shift_bars=1)
    assert pd.isna(aligned["x"].iloc[0])
    assert aligned["x"].iloc[2] == 1.0


def test_p234_to_p236_quant_core_guards():
    empty = pd.Series(dtype=float)
    assert triple_barrier_outcomes(empty, pd.Index([]), vol=empty).empty

    det = BCaveChangePointDetector(window=None, threshold_z=float("nan"), drift=float("inf"))  # type: ignore[arg-type]
    assert det.window == 20 and det.threshold_z == 3.0 and det.drift == 0.5

    s = winsorize_series(pd.Series([1.0, 2.0, 100.0]), std=-1.0)
    assert s.notna().all()
    weights = hump_deadband_weights([1.0, "bad", 2.0], hump=float("nan"))  # type: ignore[list-item]
    assert weights == [1.0, 1.0, 2.0]


def test_p237_p238_audit_telemetry_auth_and_snapshot(monkeypatch):
    scrubbed = scrub({"safe", "token=mysecretvalue123"})
    assert any("***" in item for item in scrubbed)

    rep = build_platform_observability_report(model_metrics={"rolling_rank_ic": float("nan")})
    assert rep["domains"]["models"]["rolling_rank_ic"] is None

    am = AuthManager()
    sid = am.create_session("op", ttl=-10)
    assert am.sessions[sid]["expires_at"] > time.time()

    class _BadSnap:
        def validated(self):
            return SimpleNamespace(to_dict=lambda: {"eq": float("nan")})

    code, _hdrs, body = get_trading_snapshot_response(lambda: _BadSnap())
    assert code == 503
    assert json.loads(body.decode("utf-8"))["error_code"] == "SNAPSHOT_PROVIDER_FAILED"


def test_p239_p240_sqlite_schema_and_kb_alpha_factory(tmp_path):
    db = tmp_path / "vault.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE alphas (alpha_id TEXT PRIMARY KEY, name TEXT, expression TEXT, "
            "sharpe REAL, fitness REAL, turnover REAL, margin REAL, status TEXT, created_at TEXT)"
        )
        conn.execute(
            "INSERT INTO alphas VALUES ('A1', 'n1', 'rank(close)', 2.0, 1.5, 0.1, 0.001, 'SUBMITTED', '2026-12-12')"
        )
    proc = subprocess.run(
        [sys.executable, "-B", "scripts/brain_ops.py", "--db", str(db), "discovered"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["count"] == 1
    assert out["alphas"][0]["id"] == "A1"

    assert "clamp" not in GOLD_OPERATORS
    assert "FAST" in REGION_CONFIGS["GLB"]["neuts"]
    assert "CROWDING" in REGION_CONFIGS["ASI"]["neuts"]
    assert "SLOW_AND_FAST" in REGION_CONFIGS["USA"]["neuts"]


def test_p239_line_webhook_server_loopback_health():
    import threading
    import urllib.request
    from scripts.line_webhook_server import ExclusiveThreadingHTTPServer, LineWebhookHandler

    srv = ExclusiveThreadingHTTPServer(("127.0.0.1", 0), LineWebhookHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert data["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()
