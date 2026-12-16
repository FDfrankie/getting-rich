from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import gc
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notifications.alert_manager import AlertManager, AlertSeverity, notify_alert
from notifications.line_notifier import check_and_remind_brain_biometrics
from notifications import line_remote_ops as lro


class TestP322NotificationsResilienceHardening(unittest.TestCase):
    def test_alert_manager_safe_bounds_and_non_str_webhook(self) -> None:
        mgr = AlertManager(cooldown_seconds=True, max_history=float("nan"))
        self.assertEqual(mgr.cooldown_seconds, 60.0)
        self.assertEqual(mgr._history.maxlen, 200)
        self.assertTrue(mgr.emit("TEST_CAT", "hello", severity=AlertSeverity.INFO, now=100.0))
        self.assertEqual(len(mgr.recent_alerts(limit=float("inf"))), 1)
        self.assertFalse(notify_alert("TEST_CAT", "msg", webhook_url=123))

    def test_line_notifier_handles_bool_quota_and_sender_exception(self) -> None:
        td = tempfile.mkdtemp(prefix="p322_ln_")
        try:
            tdir = Path(td)
            auth_p = tdir / "brain_auth_state.json"
            rem_p = tdir / "line_rem.json"
            auth_p.write_text('{"biometrics_required": true, "last_signin_epoch": true}', encoding="utf-8")
            rem_p.write_text('{"monthly_push_counts": {"2026-12": true}}', encoding="utf-8")

            def _boom(_msg: str) -> dict:
                raise RuntimeError("network down")

            res = check_and_remind_brain_biometrics(
                auth_state_path=auth_p,
                reminder_state_path=rem_p,
                now_utc=datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc),
                sender=_boom,
            )
            self.assertFalse(res["sent"])
            self.assertIn("RuntimeError", res["sender_result"]["error"])
        finally:
            gc.collect()
            shutil.rmtree(td, ignore_errors=True)

    def test_line_remote_ops_list_and_positional_installer(self) -> None:
        td = tempfile.mkdtemp(prefix="p322_ro_")
        try:
            root = Path(td)
            stg = root / "_staging"
            stg.mkdir(parents=True, exist_ok=True)
            inst = stg / "install_p999_sample.py"
            inst.write_text(
                "import sys\nfrom pathlib import Path\nprint(Path(sys.argv[1]).name)\n",
                encoding="utf-8",
            )
            items = lro.list_staging_installers(root, limit=True)
            self.assertEqual(len(items), 1)

            seen_cmds: list[list[str]] = []

            def _fake_run(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                if "--root" in cmd or "--repo-root" in cmd:
                    return mock.Mock(returncode=2, stdout="", stderr="unrecognized arguments: --root")
                return mock.Mock(returncode=0, stdout=root.name, stderr="")

            with (
                mock.patch.object(lro.subprocess, "run", side_effect=_fake_run),
                mock.patch.object(lro, "auto_git_commit_and_push", return_value={"ok": False, "skipped": True}),
            ):
                out = lro.run_whitelisted_installer(root, inst)
            self.assertTrue(out["ok"])
            self.assertEqual(len(seen_cmds), 3)
            self.assertEqual(seen_cmds[2][-1], str(root))
        finally:
            gc.collect()
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
