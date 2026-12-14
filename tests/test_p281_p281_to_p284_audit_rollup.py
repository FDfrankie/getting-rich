"""Unit tests for P281-P284 Audit Rollup (P281)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


class TestP281ToP284AuditRollup(unittest.TestCase):
    def test_alert_manager_inflight_dedup(self) -> None:
        from notifications.alert_manager import AlertManager, AlertSeverity, notify_alert

        mgr = AlertManager(cooldown_seconds=60.0)
        self.assertTrue(mgr.try_begin_emit("CRYPTO_HARD_DRAWDOWN", severity=AlertSeverity.CRITICAL, now=100.0))
        self.assertFalse(mgr.try_begin_emit("CRYPTO_HARD_DRAWDOWN", severity=AlertSeverity.CRITICAL, now=100.0))
        mgr.release_inflight("CRYPTO_HARD_DRAWDOWN", severity=AlertSeverity.CRITICAL)
        self.assertTrue(mgr.try_begin_emit("CRYPTO_HARD_DRAWDOWN", severity=AlertSeverity.CRITICAL, now=100.0))
        mgr.release_inflight("CRYPTO_HARD_DRAWDOWN", severity=AlertSeverity.CRITICAL)

        with patch("notifications.alert_manager.send_webhook_notification", side_effect=RuntimeError("boom")):
            ok = notify_alert("TEST_FAIL_RETRY", "msg", webhook_url="https://example.com/hook", force=True)
            self.assertFalse(ok)
        with patch("notifications.alert_manager.send_webhook_notification", return_value=True):
            ok2 = notify_alert("TEST_FAIL_RETRY", "msg", webhook_url="https://example.com/hook", force=False)
            self.assertTrue(ok2)

    def test_repositories_fallback_pragma_and_finally_safety(self) -> None:
        from data_persistence.repositories import SQLiteRepository

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "repo.db"
            with patch("quant_core.db.open_managed_connection", side_effect=RuntimeError("force fallback")):
                repo = SQLiteRepository(db_path)
                conn = repo.connect()
                try:
                    fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
                    self.assertEqual(fk, 1)
                finally:
                    conn.close()

            with patch.object(repo, "_run_write_tx", side_effect=ValueError("primary_err")), patch.object(
                repo, "release_advisory_lock", side_effect=RuntimeError("lock_err")
            ):
                with self.assertRaisesRegex(ValueError, "primary_err"):
                    repo.claim_daily_scheduler_run("2026-12-14", "w1", "2026-12-14T00:00:00Z")

    def test_multi_engine_allocator_weights_sum_to_one(self) -> None:
        from portfolio.multi_engine_allocator import compute_inverse_vol_hrp_weights

        df_flat = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0], "c": [0.0, 0.0]})
        w_flat = compute_inverse_vol_hrp_weights(df_flat)
        self.assertAlmostEqual(sum(w_flat.values()), 1.0, places=9)

        df_active = pd.DataFrame(
            {
                "a": [0.01, -0.02, 0.015, -0.005, 0.02],
                "b": [0.02, -0.01, 0.005, -0.015, 0.01],
                "c": [-0.01, 0.015, -0.02, 0.01, -0.005],
            }
        )
        w_active = compute_inverse_vol_hrp_weights(df_active)
        self.assertAlmostEqual(sum(w_active.values()), 1.0, places=9)

    def test_governance_alias_and_none_fields(self) -> None:
        from model_governance.governance import MANIFEST_ALIASES, normalize_manifest_fields

        self.assertEqual(MANIFEST_ALIASES.get("crypto_lgbm_weights.joblib"), "crypto_lgbm_manifest.json")
        out = normalize_manifest_fields({"feature_cols": None, "universe_symbols": None})
        self.assertNotIn("feature_columns", out)
        self.assertNotIn("symbols", out)

    def test_telemetry_none_counts_and_nan_position(self) -> None:
        from observability.telemetry import build_platform_observability_report

        rep = build_platform_observability_report(
            brain_metrics={
                "queue_depth": None,
                "running_workers": None,
                "candidate_inventory": None,
                "submitted_count": None,
                "unknown_submission_count": None,
            },
            model_metrics={"manifest_validity": True, "shadow_pnl": None},
            trading_metrics={"unknown_orders": None, "duplicate_orders": None, "position_mismatch": None},
            taiwan_metrics={"universe_size": None, "fundamental_lag_violations": None},
        )
        self.assertEqual(rep["domains"]["brain"]["queue_depth"], 0)
        self.assertEqual(rep["domains"]["brain"]["running_workers"], 1)
        self.assertEqual(rep["domains"]["trading"]["unknown_orders"], 0)
        self.assertEqual(rep["domains"]["taiwan"]["fundamental_lag_violations"], 0)

    def test_multiple_testing_suffix_sum_equivalence(self) -> None:
        from quant_core.multiple_testing import stepwise_cauchy_fwer

        self.assertEqual(stepwise_cauchy_fwer([], alpha=0.05), [])
        pvals = [0.0001, 0.0005, 0.8, 0.9]
        accepted = stepwise_cauchy_fwer(pvals, alpha=0.05)
        self.assertEqual(accepted, [0, 1])

    def test_cross_domain_signals_invalid_window(self) -> None:
        from quant_core.cross_domain_signals import ts_rank_series, ts_zscore_series

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        r = ts_rank_series(s, window=float("nan"))
        z = ts_zscore_series(s, window=None)
        self.assertEqual(len(r), 5)
        self.assertEqual(len(z), 5)

    def test_line_notifier_bool_and_https(self) -> None:
        from datetime import datetime, timezone
        from notifications.line_notifier import DEFAULT_BRAIN_LOGIN_URL, check_and_remind_brain_biometrics

        now_utc = datetime(2026, 12, 14, 6, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            auth_p = Path(td) / "auth.json"
            rem_p = Path(td) / "rem.json"
            rem_p.write_text(
                json.dumps({"timer_anchor_utc": now_utc.isoformat()}),
                encoding="utf-8",
            )
            auth_p.write_text(
                json.dumps({"biometrics_required": "false", "last_signin_utc": now_utc.isoformat(), "persona_url": "http://insecure.example.com/auth"}),
                encoding="utf-8",
            )
            res = check_and_remind_brain_biometrics(
                auth_state_path=auth_p,
                reminder_state_path=rem_p,
                now_utc=now_utc,
                force=False,
                dry_run=True,
            )
            self.assertFalse(res.get("sent", True))
            self.assertFalse(res.get("biometrics_required", True))

            auth_p.write_text(
                json.dumps({"biometrics_required": "true", "persona_url": "javascript:alert(1)"}),
                encoding="utf-8",
            )
            res2 = check_and_remind_brain_biometrics(
                auth_state_path=auth_p,
                reminder_state_path=rem_p,
                now_utc=now_utc,
                force=True,
                dry_run=True,
            )
            self.assertIn(DEFAULT_BRAIN_LOGIN_URL, res2.get("message", ""))

    def test_shared_factors_inf_and_invalid_window(self) -> None:
        from quant_core.shared_factors import benchmark_beta_residual, rolling_skewness_and_vov, signed_amihud

        close = pd.Series([0.0, 100.0, 101.0, 0.0, 102.0, 103.0])
        vol = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        am = signed_amihud(close, vol, window=float("nan"))
        self.assertTrue(np.isfinite(am.to_numpy()).all())

        skew, vov = rolling_skewness_and_vov(pd.Series([0.01, -0.01, 0.02, -0.02, 0.01, 0.0]), window=None)
        self.assertEqual(len(skew), 6)
        self.assertEqual(len(vov), 6)

        res = benchmark_beta_residual(close, vol, window=float("inf"))
        self.assertEqual(len(res), 6)

    def test_audit_log_nan_scrub(self) -> None:
        from observability.audit_log import scrub

        cleaned = scrub({"a": float("nan"), "b": float("inf"), "c": [float("-inf"), 1.5]})
        self.assertEqual(cleaned, {"a": None, "b": None, "c": [None, 1.5]})
        encoded = json.dumps(cleaned, allow_nan=False)
        self.assertIn("null", encoded)

    def test_state_paths_missing_src_and_dot_filename(self) -> None:
        from data_persistence.state_paths import _atomic_sqlite_backup, backup_sqlite_to_drive

        with tempfile.TemporaryDirectory() as td:
            missing_src = Path(td) / "does_not_exist.db"
            dst = Path(td) / "dst.db"
            with self.assertRaises(FileNotFoundError):
                _atomic_sqlite_backup(missing_src, dst)
            self.assertFalse(missing_src.exists())

            real_src = Path(td) / "real.db"
            real_src.write_bytes(b"")
            import sqlite3

            conn = sqlite3.connect(str(real_src))
            try:
                conn.execute("CREATE TABLE t (x INT)")
                conn.commit()
            finally:
                conn.close()
            bdir = Path(td) / "backups"
            out = backup_sqlite_to_drive(real_src, bdir, filename=".")
            self.assertEqual(Path(out).name, "real.db")
            self.assertTrue(Path(out).is_file())


if __name__ == "__main__":
    unittest.main()
