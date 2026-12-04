"""Deduplicated, rate-limited AlertManager for risk halts, reconciliation drift, and BRAIN events."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class AlertEvent:
    category: str
    severity: AlertSeverity
    message: str
    timestamp: float
    details: dict[str, Any]


class AlertManager:
    """Prevents log/webhook flooding via per-category cooldowns while keeping recent alert history."""

    def __init__(
        self,
        *,
        cooldown_seconds: float = 60.0,
        max_history: int = 200,
        sink: Callable[[AlertEvent], None] | None = None,
    ) -> None:
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._history: deque[AlertEvent] = deque(maxlen=max(10, int(max_history)))
        self._last_sent: dict[str, float] = {}
        self._sink = sink

    def emit(
        self,
        category: str,
        message: str,
        *,
        severity: AlertSeverity = AlertSeverity.WARNING,
        details: dict[str, Any] | None = None,
        now: float | None = None,
        force: bool = False,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        key = f"{severity.value}:{category}"
        last = self._last_sent.get(key)
        if not force and last is not None and (ts - last) < self.cooldown_seconds:
            return False

        ev = AlertEvent(
            category=category,
            severity=severity,
            message=message,
            timestamp=ts,
            details=dict(details or {}),
        )
        self._last_sent[key] = ts
        self._history.append(ev)
        if self._sink is not None:
            self._sink(ev)
        return True

    def recent_alerts(self, limit: int = 50) -> list[AlertEvent]:
        items = list(self._history)
        return items[-max(1, int(limit)) :]


def send_webhook_notification(
    webhook_url: str,
    title: str,
    content: str,
    *,
    timeout: float = 10.0,
) -> bool:
    """Send Discord/Slack-compatible JSON webhook notification with safe failure handling."""
    if not webhook_url or not str(webhook_url).strip():
        return False
    import requests

    text = f"**{title}**\n{content}"[:1900]
    payload = {"content": text, "text": text}
    resp = requests.post(webhook_url.strip(), json=payload, timeout=timeout)
    return 200 <= resp.status_code < 300


_DEFAULT_ALERT_MANAGER = AlertManager(cooldown_seconds=300.0)


def notify_alert(
    category: str,
    message: str,
    *,
    severity: AlertSeverity = AlertSeverity.WARNING,
    details: dict[str, Any] | None = None,
    webhook_url: str | None = None,
    cooldown_seconds: float | None = None,
    force: bool = False,
) -> bool:
    """Emit a deduplicated alert to ALERT_WEBHOOK_URL; safe no-op when webhook URL is unset."""
    import os

    url = (webhook_url if webhook_url is not None else os.getenv("ALERT_WEBHOOK_URL", "")).strip()
    if not url:
        return False
    if cooldown_seconds is not None:
        _DEFAULT_ALERT_MANAGER.cooldown_seconds = max(0.0, float(cooldown_seconds))
    emitted = _DEFAULT_ALERT_MANAGER.emit(
        category,
        message,
        severity=severity,
        details=details,
        force=force,
    )
    if not emitted:
        return False
    try:
        return bool(send_webhook_notification(url, f"[{severity.value}] {category}", message))
    except Exception:
        return False
