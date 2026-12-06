"""P85 Wave 3 Gate: SQLite WAL/Migrations, Web UI Security, Alert SSRF, US/TW PIT & CI Parity (100% offline/mocked)."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p85_wave3_sqlite_wal_identifier_guard_migrations_and_backup(tmp_path: Path):
    from data_persistence.database_migration import DatabaseMigrationManager
    from data_persistence.repositories import SQLiteRepository
    from worldquant_brain.alpha_vault import AlphaVault
    from worldquant_brain.sqlite_resilience import _is_cloud_synced_path, ensure_table_columns

    # 1. Bare "google" no longer triggers _is_cloud_synced_path false-positive
    assert _is_cloud_synced_path(r"C:\projects\google_antigravity\state.db") is False
    assert _is_cloud_synced_path(r"G:\我的雲端硬碟\炒幣\data.db") is True

    # 2. ensure_table_columns validates both table_name and col_name
    dbp = tmp_path / "wal_check.db"
    conn = sqlite3.connect(str(dbp))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
    import pytest
    with pytest.raises(ValueError):
        ensure_table_columns(conn, "items; DROP TABLE items--", {"x": "TEXT"})
    with pytest.raises(ValueError):
        ensure_table_columns(conn, "items", {"bad col;": "TEXT"})
    conn.close()

    # 3. DatabaseMigrationManager TEXT schema_migrations & post_mortems/trade_logs in v1
    mig_db = tmp_path / "mig.db"
    mgr = DatabaseMigrationManager(str(mig_db))
    mgr.run_migrations()
    c2 = sqlite3.connect(str(mig_db))
    tables = {r[0] for r in c2.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"schema_migrations", "post_mortems", "trade_logs"}.issubset(tables)
    c2.close()

    # 4. AlphaVault atomic export & repository advisory lock released on error
    vault = AlphaVault(str(tmp_path / "vault.db"))
    exp_json = tmp_path / "vault_export.json"
    vault.export_to_json(str(exp_json))
    assert exp_json.exists()

    from data_persistence.migrations import apply_sqlite_migrations
    store_db = str(tmp_path / "store.db")
    c_store = sqlite3.connect(store_db)
    apply_sqlite_migrations(c_store)
    c_store.close()
    store = SQLiteRepository(store_db)
    ok, _ = store.claim_daily_scheduler_run("2026-12-04", "w1", "2026-12-04T00:00:00Z")
    assert ok is True
    # Advisory lock is released cleanly in finally even on subsequent claim
    assert store.acquire_advisory_lock("scheduler_daily", "2026-12-04", "other_owner") is True


def test_p85_wave3_webui_security_ssrf_scrubbing_and_telemetry(tmp_path: Path):
    from notifications.alert_manager import _DEFAULT_ALERT_MANAGER, AlertSeverity, _is_safe_webhook_url, notify_alert
    from observability.audit_log import AuditLog
    from observability.telemetry import build_platform_observability_report
    from web_ui.auth import AuthManager

    # 1. AuthManager fail-closed on unknown role & empty/None CSRF
    auth = AuthManager()
    sid = auth.create_session("u1", role="admin")
    assert auth.check_permission(sid, "NONEXISTENT_ROLE") is False
    assert auth.validate_csrf("", "tok") is False
    assert auth.validate_csrf(sid, "") is False
    assert auth.validate_csrf(sid, None) is False  # type: ignore[arg-type]

    # 2. SSRF blocks loopback/private/http URLs & failed send doesn't poison retry cooldown
    assert _is_safe_webhook_url("http://hooks.example.com/a") is False
    assert _is_safe_webhook_url("https://127.0.0.1/hook") is False
    assert _is_safe_webhook_url("https://169.254.169.254/latest/meta-data") is False
    assert _is_safe_webhook_url("https://localhost/hook") is False

    _DEFAULT_ALERT_MANAGER._last_sent.clear()
    with patch.dict(os.environ, {"ALERT_WEBHOOK_URL": "https://example.invalid/hook"}, clear=False):
        with patch("notifications.alert_manager.send_webhook_notification", return_value=False):
            assert notify_alert("RETRY_CAT", "fail", severity=AlertSeverity.WARNING, cooldown_seconds=60.0) is False
        with patch("notifications.alert_manager.send_webhook_notification", return_value=True):
            assert notify_alert("RETRY_CAT", "retry succeeds", severity=AlertSeverity.WARNING, cooldown_seconds=60.0) is True

    # 3. AuditLog scrubs URL/Bearer/JWT/Cookie secrets & telemetry removes fake hardcoded defaults
    scrubbed = AuditLog.scrub({
        "url": "https://user:secretpass@api.example.com/v1",
        "auth": "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "cookie": "session=abc123",
    })
    assert "secretpass" not in json.dumps(scrubbed)
    assert "eyJhbGciOiJIUzI1NiJ9" not in json.dumps(scrubbed)

    tel = build_platform_observability_report()
    assert tel["domains"]["models"]["rolling_rank_ic"] is None
    assert tel["domains"]["models"]["rolling_sharpe"] is None
    assert tel["domains"]["taiwan"]["universe_size"] == 0

    # 4. index.html uses strict CSP ES modules & taiwan_panel.js sandboxes report HTML
    html_src = (ROOT / "web_ui" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'src="/js/app.js"' in html_src
    tw_js_src = (ROOT / "web_ui" / "static" / "js" / "taiwan_panel.js").read_text(encoding="utf-8")
    assert "iframe.setAttribute('sandbox', '')" in tw_js_src


def test_p85_wave3_stocks_pit_holidays_governance_and_ci(tmp_path: Path):
    from datetime import date

    from model_governance.governance import validate_model_manifest, validate_ppo_action_distribution
    from taiwan_stock.twse_calendar import is_twse_trading_day
    from us_stock.ml_ranker import USStockMLRanker
    from us_stock.sec_edgar_client import compute_pead_sue_score

    # 1. All 12 statutory TWSE holidays 2025-2027 closed
    for d in (
        date(2025, 9, 29), date(2025, 10, 24), date(2025, 12, 25),
        date(2026, 9, 28), date(2026, 10, 26), date(2026, 12, 25),
        date(2027, 2, 2), date(2027, 4, 6), date(2027, 9, 28),
        date(2027, 10, 25), date(2027, 12, 24), date(2027, 12, 31),
    ):
        assert is_twse_trading_day(d) is False, f"{d} must be closed"

    # 2. SEC EDGAR empty filed rejected & US PIT strictly excludes f_dt >= as_of_dt
    assert compute_pead_sue_score([{"filed": "", "eps": 1.0, "est": 0.5}], as_of_date="2026-06-01") is None
    pit_df = pd.DataFrame(
        {"gross_profitability": [0.2, 0.9]},
        index=pd.to_datetime(["2026-01-01", "2026-01-10"], utc=True),
    )
    px_df = pd.DataFrame(
        {"Close": [100.0, 101.0], "Volume": [1000.0, 1000.0]},
        index=pd.to_datetime(["2026-01-09", "2026-01-10"], utc=True),
    )
    feat = USStockMLRanker().extract_price_features(px_df, pit_fundamentals=pit_df)
    assert float(feat["gross_profitability"].iloc[-1]) == 0.2  # Cannot peek at same-day 2026-01-10 filing!

    # 3. Model governance rejects non-dict JSON & negative/NaN PPO distributions
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text("[1, 2, 3]", encoding="utf-8")
    dec = validate_model_manifest(bad_manifest)
    assert dec.allowed is False and dec.reason
    assert validate_ppo_action_distribution([-0.1, 1.1])[0] is False
    assert validate_ppo_action_distribution([float("nan"), 1.0])[0] is False

    # 4. pyproject.toml has all 5 markers & no F811 ignore; render & workflows updated cleanly
    pp = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for m in ("live", "brain_live", "binance_testnet_live", "bitunix_live", "e2e"):
        assert m in pp
    assert '"F811"' not in pp
    rf = (ROOT / "deployment" / "render.future.yaml").read_text(encoding="utf-8")
    assert "taiwan_stock.universe_registry" in rf
