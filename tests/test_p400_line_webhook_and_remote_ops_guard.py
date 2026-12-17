from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from notifications import line_bot_handler, line_remote_ops


class _FakeResp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestP400LineWebhookAndRemoteOpsGuard(unittest.TestCase):
    def test_markers_present(self) -> None:
        self.assertTrue(getattr(line_bot_handler, "_P400_LINE_BOT_HANDLER_GUARD", False))
        self.assertTrue(getattr(line_remote_ops, "_P400_LINE_REMOTE_OPS_GUARD", False))

    def test_verify_line_signature_type_guards_and_valid_hmac(self) -> None:
        self.assertFalse(line_bot_handler.verify_line_signature("not-bytes", "sig", "sec"))
        self.assertFalse(line_bot_handler.verify_line_signature(b"body", 12345, "sec"))
        self.assertFalse(line_bot_handler.verify_line_signature(b"body", "sig", 999))
        body = b'{"events":[]}'
        secret = "top_secret_key"
        sig = base64.b64encode(hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()).decode("ascii")
        self.assertTrue(line_bot_handler.verify_line_signature(body, f" {sig} ", secret))

    def test_send_line_reply_message_guards_str_messages_and_bool_timeout(self) -> None:
        res_bad = line_bot_handler.send_line_reply_message(
            12345,
            ["hi"],
            channel_access_token=67890,
        )
        self.assertFalse(res_bad["ok"])
        self.assertTrue(res_bad["skipped"])
        self.assertEqual(res_bad["reason"], "LINE_REPLY_NOT_CONFIGURED")

        captured = {}

        def _fake_urlopen(req, timeout=None):
            captured["timeout"] = timeout
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        with patch.object(line_bot_handler.urllib.request, "urlopen", side_effect=_fake_urlopen):
            res_ok = line_bot_handler.send_line_reply_message(
                "rtok_123",
                "hello world",
                channel_access_token="tok_xyz",
                timeout=True,
            )
        self.assertTrue(res_ok["ok"])
        self.assertEqual(captured["timeout"], 10.0)
        self.assertEqual(len(captured["payload"]["messages"]), 1)
        self.assertEqual(captured["payload"]["messages"][0]["text"], "hello world")

    def test_remote_ops_corrupt_applied_log_and_order_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            staging = root / "_staging"
            dp = root / "data_persistence"
            staging.mkdir(parents=True)
            dp.mkdir(parents=True)
            (staging / "install_p400_sample.py").write_text("print(1)", encoding="utf-8")
            (dp / "line_applied_patches.json").write_text(
                json.dumps({"applied": {"install_p400_sample.py": "corrupted_str"}}),
                encoding="utf-8",
            )
            items = line_remote_ops.list_staging_installers(root, limit=5)
            self.assertEqual(len(items), 1)
            self.assertIsNone(items[0]["applied_at"])

            (dp / "line_applied_patches.json").write_text(
                json.dumps({"applied": ["not_a_dict"]}),
                encoding="utf-8",
            )
            items2 = line_remote_ops.list_staging_installers(root, limit=5)
            self.assertEqual(len(items2), 1)

            (dp / "line_applied_patches.json").write_text(
                json.dumps({"applied": {"install_p400_sample.py": {"applied_at": 202612171811}}}),
                encoding="utf-8",
            )
            msg = line_remote_ops.format_patch_list_message(root)
            self.assertIn("install_p400_sample.py", msg)

        self.assertEqual(
            line_remote_ops._patch_apply_order_key({"name": "install_p400_x.py", "mtime": "bad"}),
            (400, 0.0, "install_p400_x.py"),
        )
        self.assertEqual(
            line_remote_ops._patch_apply_order_key({"name": "install_p400_x.py", "mtime": float("nan")}),
            (400, 0.0, "install_p400_x.py"),
        )
        self.assertEqual(
            line_remote_ops._patch_apply_order_key("not_a_dict"),
            (999999, 0.0, ""),
        )


if __name__ == "__main__":
    unittest.main()
