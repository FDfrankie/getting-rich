from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from notifications import line_notifier
from observability import telemetry


class _FakeQueue:
    num_workers = 2

    def queue_depth(self) -> int:
        return 3


class _FakeVault:
    def list_alphas(self):
        return [
            {"status": "UNKNOWN_STATE"},
            "corrupted_row",
            None,
            {"status": "SUBMITTED"},
        ]


class _FakeBrainClient:
    def get_daily_submission_count(self) -> int:
        return 1


class _FakeReconService:
    def __init__(self, payload):
        self._payload = payload

    def get_latest_result(self):
        return self._payload


class _FakeTwUniverse:
    fundamental_lag_violations = 0

    def search(self, limit: int = 2500):
        return [f"TW{i}" for i in range(210)]

    def current_equities(self, limit: int = 2500):
        return [f"TW{i}" for i in range(210)]


class _FakeResp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestP399ObservabilityAndLineNotifierGuard(unittest.TestCase):
    def test_markers_present(self) -> None:
        self.assertTrue(getattr(telemetry, "_P399_TELEMETRY_GUARD", False))
        self.assertTrue(getattr(line_notifier, "_P399_LINE_NOTIFIER_GUARD", False))

    def test_build_platform_observability_report_handles_non_mapping(self) -> None:
        report = telemetry.build_platform_observability_report(
            brain_metrics=["bad"],
            model_metrics="bad",
            trading_metrics=123,
            taiwan_metrics=("bad",),
        )
        self.assertEqual(report["domains"]["brain"]["unknown_submission_count"], 0)
        self.assertEqual(report["domains"]["trading"]["unknown_orders"], 0)
        self.assertEqual(report["domains"]["taiwan"]["universe_size"], 0)

    def test_build_seven_domain_observability_handles_corrupt_rows_and_recon(self) -> None:
        state = SimpleNamespace(
            brain_job_queue=_FakeQueue(),
            alpha_vault=_FakeVault(),
            brain_client=_FakeBrainClient(),
            alpha_miner=SimpleNamespace(total_mined=5, total_accepted=2),
            active_bot=None,
            reconciliation_service=_FakeReconService(
                {
                    "unknown_order_count": None,
                    "duplicate_order_count": "not_an_int",
                    "in_sync": False,
                    "discrepancy_count": float("nan"),
                }
            ),
            tw_universe=_FakeTwUniverse(),
            testnet_client=SimpleNamespace(is_connected=True, mock_mode=False),
            bitunix_client=SimpleNamespace(is_live=False),
        )
        tmp_dir = Path(__file__).resolve().parent
        obs = telemetry.build_seven_domain_observability(state, data_dir=tmp_dir)
        self.assertEqual(obs["domains"]["brain"]["unknown_submission_count"], 1)
        self.assertEqual(obs["domains"]["trading"]["unknown_orders"], 0)
        self.assertEqual(obs["domains"]["trading"]["duplicate_orders"], 0)
        self.assertEqual(obs["domains"]["trading"]["position_mismatch"], 1)

    def test_line_notifier_parse_hhmm_and_quiet_hours_non_string(self) -> None:
        self.assertIsNone(line_notifier._parse_hhmm(None))
        self.assertIsNone(line_notifier._parse_hhmm(1234))
        self.assertEqual(line_notifier._parse_hhmm("08:30"), (8, 30))
        dt = datetime(2026, 12, 17, 3, 0, tzinfo=line_notifier.TAIPEI_TZ)
        self.assertFalse(line_notifier.is_quiet_hours(now_local=dt, quiet_hours_spec=False))
        self.assertFalse(line_notifier.is_quiet_hours(now_local=dt, quiet_hours_spec=0))
        self.assertTrue(line_notifier.is_quiet_hours(now_local=dt, quiet_hours_spec="01:00-08:00"))

    def test_send_line_push_message_non_string_creds_and_bool_timeout(self) -> None:
        res_bad_cred = line_notifier.send_line_push_message(
            "hello",
            channel_access_token=12345,
            user_id=None,
        )
        self.assertFalse(res_bad_cred["ok"])
        self.assertTrue(res_bad_cred["skipped"])
        self.assertEqual(res_bad_cred["reason"], "LINE_NOT_CONFIGURED")

        captured = {}

        def _fake_urlopen(req, timeout=None):
            captured["timeout"] = timeout
            return _FakeResp()

        with (
            patch.object(line_notifier, "is_no_token_reply_only", return_value=False),
            patch.object(line_notifier.urllib.request, "urlopen", side_effect=_fake_urlopen),
            patch.object(line_notifier, "_record_line_push_health", return_value=None),
        ):
            res_ok = line_notifier.send_line_push_message(
                "ping",
                channel_access_token="tok_abc",
                user_id="U123456",
                timeout=True,
                purpose="biometrics_4h_reminder",
            )
        self.assertTrue(res_ok["ok"])
        self.assertEqual(captured["timeout"], 10.0)


if __name__ == "__main__":
    unittest.main()
