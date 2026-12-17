"""Unit tests for P395 quant_core.settings and quant_core.db defensive guards."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from quant_core.db import (
    _safe_base_delay,
    _safe_retry_count,
    _safe_timeout_seconds,
    execute_with_retry,
    is_cloud_sync_path,
    managed_connection,
    open_managed_connection,
)
from quant_core.settings import (
    get_bool_env,
    get_env,
    get_float_env,
    get_int_env,
)


class TestP395QuantCoreDbAndSettingsGuard(unittest.TestCase):
    def test_settings_env_getters_guard_none_blank_and_non_str(self) -> None:
        self.assertEqual(get_env("", "fallback"), "fallback")
        self.assertEqual(get_env("   ", "fallback"), "fallback")
        self.assertEqual(get_env(None, "fallback"), "fallback")
        self.assertEqual(get_env(123, "fallback"), "fallback")
        self.assertFalse(get_bool_env(None, False))
        self.assertTrue(get_bool_env("   ", True))
        self.assertEqual(get_int_env(None, 42), 42)
        self.assertEqual(get_int_env("", 7), 7)
        self.assertEqual(get_float_env(None, 1.25), 1.25)
        self.assertEqual(get_float_env("  ", 2.5), 2.5)

    def test_db_numeric_and_path_helpers_guard_bool_nan_inf_and_blank(self) -> None:
        self.assertEqual(_safe_timeout_seconds(True, default=15.0), 15.0)
        self.assertEqual(_safe_timeout_seconds(False, default=15.0), 15.0)
        self.assertEqual(_safe_timeout_seconds(float("nan"), default=15.0), 15.0)
        self.assertEqual(_safe_timeout_seconds(99999.0, default=15.0), 300.0)

        self.assertEqual(_safe_retry_count(True, default=5), 5)
        self.assertEqual(_safe_retry_count(float("inf"), default=5), 5)
        self.assertEqual(_safe_retry_count(float("nan"), default=5), 5)
        self.assertEqual(_safe_retry_count(0, default=5), 1)
        self.assertEqual(_safe_retry_count(999, default=5), 50)

        self.assertEqual(_safe_base_delay(True, default=0.08), 0.08)
        self.assertEqual(_safe_base_delay(-1.0, default=0.08), 0.08)
        self.assertEqual(_safe_base_delay(float("nan"), default=0.08), 0.08)
        self.assertEqual(_safe_base_delay(100.0, default=0.08), 5.0)

        self.assertFalse(is_cloud_sync_path(None))
        self.assertFalse(is_cloud_sync_path(""))
        self.assertFalse(is_cloud_sync_path("   "))
        self.assertTrue(is_cloud_sync_path(str(Path("My Drive") / "quant" / "a.db")))

    def test_managed_connection_and_execute_with_retry_handle_bad_retry_params(self) -> None:
        conn = open_managed_connection("   ", timeout=True, max_retries=float("nan"), base_delay=-5.0)
        try:
            row = conn.execute("SELECT 1").fetchone()
            self.assertEqual(row[0], 1)
        finally:
            conn.close()

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "p395.db"
            with managed_connection(
                str(db_path),
                timeout=float("inf"),
                max_retries=True,
                base_delay=float("nan"),
                immediate_write=True,
            ) as c:
                c.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
                c.execute("INSERT INTO items (val) VALUES (?)", ("ok",))

            val = execute_with_retry(
                str(db_path),
                lambda c: c.execute("SELECT val FROM items").fetchone()[0],
                max_retries=float("nan"),
                base_delay=True,
                timeout=False,
            )
            self.assertEqual(val, "ok")


if __name__ == "__main__":
    unittest.main()
