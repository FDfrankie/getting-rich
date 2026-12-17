from __future__ import annotations

from pathlib import Path

from model_governance.governance import ArtifactRegistry, ModelManifest
from notifications.alert_manager import AlertManager, AlertSeverity, _coerce_severity


def test_p389_governance_sanitizes_metrics_and_handles_empty_artifact_path(tmp_path: Path) -> None:
    manifest = ModelManifest.from_dict(
        {
            "model_name": "crypto_lgbm",
            "version": "1.0.0",
            "weights_sha256": "abc123",
            "weights_only": True,
            "metrics": {
                "sharpe": 1.85,
                "bad_nan": float("nan"),
                "bad_bool": True,
                "bad_str": "not_a_float",
            },
        }
    )
    assert manifest.metrics == {"sharpe": 1.85}

    reg = ArtifactRegistry(str(tmp_path))
    ok, reason = reg.verify_and_quarantine_if_untrusted("")
    assert ok is False
    assert reason == "ARTIFACT_NOT_FOUND"


def test_p389_alert_manager_coerces_string_severity_and_records_event() -> None:
    events = []
    mgr = AlertManager(cooldown_seconds=60.0, sink=events.append)
    assert _coerce_severity("critical") is AlertSeverity.CRITICAL
    assert _coerce_severity("unknown") is AlertSeverity.WARNING
    assert mgr.emit("reconciliation", "drift detected", severity="critical") is True
    assert len(events) == 1
    assert events[0].severity is AlertSeverity.CRITICAL
    assert mgr.can_emit("reconciliation", severity="CRITICAL") is False
