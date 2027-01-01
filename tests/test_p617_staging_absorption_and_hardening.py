from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from crypto_trading.market_data_store import backfill_timestamps, normalize_ohlcv_df
from crypto_trading.reconciliation_service import reconcile_sqlite_ledger
from model_governance.governance import ArtifactRegistry
from portfolio.regime_risk_allocator import _finite_float, allocate_regime_sleeve_budgets
from quant_core.db import _capped_backoff, open_managed_connection
from quant_core.io_utils import _require_path, atomic_write_text
from quant_core.settings import _safe_float_default, _safe_int_default, _strip_outer_quotes
from web_ui.auth import AuthManager
from worldquant_brain.dispatch_scheduler import compute_scope_dispatch_weights, extract_osmosis_gaps
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard
from worldquant_brain.trial_ledger import UnifiedTrialLedger


def _init_recon_db(db_path: Path, *, with_updated_at: bool) -> None:
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE orders ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "exchange_order_id TEXT, "
            "symbol TEXT, side TEXT, order_type TEXT, "
            "amount REAL, filled REAL, status TEXT, avg_price REAL, fee REAL, timestamp TEXT)"
        )
        if with_updated_at:
            conn.execute(
                "CREATE TABLE idempotent_orders ("
                "client_order_id TEXT PRIMARY KEY, "
                "exchange_order_id TEXT, amount REAL, "
                "state TEXT, updated_at TEXT)"
            )
        else:
            conn.execute(
                "CREATE TABLE idempotent_orders ("
                "client_order_id TEXT PRIMARY KEY, "
                "exchange_order_id TEXT, amount REAL, "
                "state TEXT)"
            )
        conn.execute(
            "CREATE TABLE ledger_reconciliation_log ("
            "reconcile_key TEXT PRIMARY KEY, action TEXT, "
            "exchange_order_id TEXT, details_json TEXT, applied_at_utc TEXT)"
        )
        conn.execute(
            "INSERT INTO orders (exchange_order_id, symbol, side, order_type, amount, filled, status, avg_price, fee, timestamp) "
            "VALUES ('EX1', 'LINK/USDT', 'BUY', 'LIMIT', 4.0, 4.0, 'FILLED', 12.0, 0.01, '2027-01-01T00:00:00+00:00')"
        )
        if with_updated_at:
            conn.execute(
                "INSERT INTO idempotent_orders VALUES ('CID1', 'EX1', 10.0, 'FILLED', '2027-01-01T00:00:00+00:00')"
            )
        else:
            conn.execute("INSERT INTO idempotent_orders VALUES ('CID1', 'EX1', 10.0, 'FILLED')")
        conn.execute(
            "INSERT INTO ledger_reconciliation_log VALUES "
            "('partial_fill_qty:EX1', 'ALIGN_PARTIAL_FILL_STATUS', 'EX1', '{}', '2027-01-01T00:00:00+00:00')"
        )
        conn.commit()


@pytest.mark.parametrize("with_updated_at", [True, False])
def test_p617_reconcile_sqlite_ledger_aligns_idempotent_orders_even_when_key_exists(
    tmp_path: Path, with_updated_at: bool
) -> None:
    db_path = tmp_path / f"recon_{with_updated_at}.db"
    _init_recon_db(db_path, with_updated_at=with_updated_at)
    res = reconcile_sqlite_ledger(str(db_path), apply=True)
    assert res["ok"] is True
    with sqlite3.connect(str(db_path)) as conn:
        ord_status = conn.execute(
            "SELECT status FROM orders WHERE exchange_order_id = 'EX1'"
        ).fetchone()[0]
        idem_state = conn.execute(
            "SELECT state FROM idempotent_orders WHERE exchange_order_id = 'EX1'"
        ).fetchone()[0]
    assert ord_status == "PARTIALLY_FILLED"
    assert idem_state == "PARTIALLY_FILLED"


def test_p617_dispatch_scheduler_alias_dedup_and_delay_parse() -> None:
    now = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
    gaps = extract_osmosis_gaps(
        {
            "scopes": {
                "eur_d1": {"gap_ic_clean": 1},
                "EUR_D1": {"gap_ic_clean": 3},
                "bad": "not_a_mapping",
            }
        }
    )
    assert gaps == {"EUR_D1": 3}

    items = compute_scope_dispatch_weights(
        osmosis_gaps=None,
        pyramid_deficits={"eur_d1": 1, "EUR|D1": 4, "USA_D0_pv": 2},
        now_utc=now,
    )
    by_reg_delay = {(x.region, x.delay): x for x in items}
    assert ("EUR", 1) in by_reg_delay
    assert by_reg_delay[("EUR", 1)].reason == "PYRAMID_DEFICIT=4"
    assert ("USA", 0) in by_reg_delay
    assert by_reg_delay[("USA", 0)].delay == 0


def test_p617_market_data_store_filters_out_of_range_opentime_and_coerces() -> None:
    df = pd.DataFrame(
        {
            "OpenTime": [1700000000000, float("inf"), 10**18, "bad"],
            "Open": [1.0, 2.0, 3.0, 4.0],
            "High": [1.2, 2.2, 3.2, 4.2],
            "Low": [0.9, 1.9, 2.9, 3.9],
            "Close": [1.1, 2.1, 3.1, 4.1],
            "Volume": [10.0, 20.0, 30.0, 40.0],
        }
    )
    norm = normalize_ohlcv_df(df)
    assert len(norm) == 1
    assert int(norm["OpenTime"].iloc[0]) == 1700000000000
    bf = backfill_timestamps(pd.DataFrame({"OpenTime": [1700000000000, 10**25]}))
    assert isinstance(bf["Timestamp"].iloc[0], str)
    assert pd.isna(bf["Timestamp"].iloc[1])


def test_p617_pre_sim_guard_rlock_and_gbr_window_re() -> None:
    guard = PreSimSevenGateGuard()
    assert type(guard._lock).__name__ == "RLock"
    with guard._lock:
        with guard._lock:
            pass
    verdict = guard.evaluate("ts_mean(close, 20)", settings={"region": "GBR", "delay": 1})
    assert isinstance(verdict, dict)
    assert "passed" in verdict


def test_p617_governance_and_regime_allocator_guards(tmp_path: Path) -> None:
    reg = ArtifactRegistry(str(tmp_path / "artifacts"))
    ok, reason = reg.verify_and_quarantine_if_untrusted(12345, None)
    assert ok is False
    assert reason == "ARTIFACT_NOT_FOUND"

    assert _finite_float(float("inf"), 1.5) == 1.5
    assert _finite_float(float("nan"), -2.0) == -2.0
    assert _finite_float(10**400, 0.25) == 0.25

    df = pd.DataFrame(
        {
            "sleeve_a_trend": [0.01 * ((i % 5) - 2) for i in range(40)],
            "sleeve_b_squeeze": [0.005 * ((i % 3) - 1) for i in range(40)],
        }
    )
    dup_df = pd.concat([df, df[["sleeve_a_trend"]]], axis=1)
    alloc = allocate_regime_sleeve_budgets(
        regime_metrics={"regime": "UNKNOWN_REGIME"},
        sleeve_returns_df=dup_df,
        enable_sleeve_b=True,
        enable_sleeve_c=False,
    )
    assert alloc["regime"] == "TRANSITION"
    assert math.isfinite(sum(alloc["budgets"].values()))


def test_p617_quant_core_io_db_settings_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _require_path(123, "path")
    with pytest.raises(ValueError):
        _require_path("   ", "path")
    target = tmp_path / "sub" / "hello.txt"
    atomic_write_text(target, "abc\n")
    assert target.read_text(encoding="utf-8") == "abc\n"

    assert _capped_backoff(0.1, 50) <= 5.0
    db_file = tmp_path / "ro_test.db"
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
        conn.execute("INSERT INTO kv VALUES ('a', '1')")
        conn.commit()
    uri = db_file.resolve().as_uri()
    with open_managed_connection(uri, readonly=True) as conn:
        row = conn.execute("SELECT v FROM kv WHERE k = 'a'").fetchone()
        assert row[0] == "1"
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO kv VALUES ('b', '2')")

    assert _strip_outer_quotes('  "abc"  ') == "abc"
    assert _strip_outer_quotes(" 'xyz' ") == "xyz"
    assert _safe_int_default(True) == 0
    assert _safe_int_default("bad") == 0
    assert _safe_int_default("42") == 42
    assert _safe_float_default(True) == 0.0
    assert _safe_float_default("nan") == 0.0
    assert _safe_float_default("3.5") == 3.5


def test_p617_auth_manager_and_trial_ledger_guards(tmp_path: Path) -> None:
    mgr = AuthManager(secret_key="test-secret", max_sessions=999_999_999)
    assert mgr._max_sessions == 100_000
    assert mgr._safe_int(True, default=5, minimum=1, maximum=10) == 5
    sess = mgr.create_session("admin", "ADMIN")
    sid = sess["session_id"] if isinstance(sess, dict) else sess
    csrf = mgr.sessions[sid]["csrf_token"]
    assert mgr.validate_csrf(sid, csrf) is True
    assert mgr.validate_csrf(sid, "wrong-token") is False

    ledger = UnifiedTrialLedger(str(tmp_path / "trials.db"))
    with pytest.raises(ValueError):
        ledger.append_event("", event_type="EV", idempotency_key="K1")
    with pytest.raises(ValueError):
        ledger.record_test_access("", consumer_name="gen", purpose="check")
    assert ledger.is_promotion_blocked_by_contamination("   ") is False
