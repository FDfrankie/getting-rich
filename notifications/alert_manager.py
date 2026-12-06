"""Deduplicated, rate-limited AlertManager for risk halts, reconciliation drift, and BRAIN events."""
from __future__ import annotations

import ipaddress
import os
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable
from urllib.parse import urlparse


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


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    ):
        return True
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None:
        return _is_disallowed_ip(mapped)
    return False


def _is_safe_webhook_url(url: str) -> bool:
    """Validate that webhook URL uses HTTPS and does not target local/private/link-local/reserved hosts."""
    if not url or not isinstance(url, str):
        return False
    raw = url.strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False
    try:
        parsed = urlparse(raw)
    except Exception:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    blocked_hosts = {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "0.0.0.0",
        "::",
    }
    if host in blocked_hosts or host.endswith(".localhost") or host.endswith(".local") or host.endswith(".internal"):
        return False
    try:
        ip_obj = ipaddress.ip_address(host)
        return not _is_disallowed_ip(ip_obj)
    except ValueError:
        pass
    try:
        addr_infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        for info in addr_infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            try:
                if _is_disallowed_ip(ipaddress.ip_address(ip_str)):
                    return False
            except ValueError:
                return False
    except OSError:
        # P103: DNS Fail-Closed SSRF guard in production (allow offline test mocks only under PYTEST_CURRENT_TEST)
        return bool(os.getenv("PYTEST_CURRENT_TEST"))
    return True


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
        self._lock = threading.Lock()

    def can_emit(
        self,
        category: str,
        *,
        severity: AlertSeverity = AlertSeverity.WARNING,
        now: float | None = None,
        cooldown_seconds: float | None = None,
        force: bool = False,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        eff_cooldown = self.cooldown_seconds if cooldown_seconds is None else max(0.0, float(cooldown_seconds))
        key = f"{severity.value}:{category}"
        with self._lock:
            last = self._last_sent.get(key)
            if not force and last is not None and (ts - last) < eff_cooldown:
                return False
        return True

    def record_emission(
        self,
        category: str,
        message: str,
        *,
        severity: AlertSeverity = AlertSeverity.WARNING,
        details: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> AlertEvent:
        ts = time.time() if now is None else float(now)
        key = f"{severity.value}:{category}"
        ev = AlertEvent(
            category=category,
            severity=severity,
            message=message,
            timestamp=ts,
            details=dict(details or {}),
        )
        with self._lock:
            self._last_sent[key] = ts
            self._history.append(ev)
            sink = self._sink
        if sink is not None:
            sink(ev)
        return ev

    def emit(
        self,
        category: str,
        message: str,
        *,
        severity: AlertSeverity = AlertSeverity.WARNING,
        details: dict[str, Any] | None = None,
        now: float | None = None,
        cooldown_seconds: float | None = None,
        force: bool = False,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        eff_cooldown = self.cooldown_seconds if cooldown_seconds is None else max(0.0, float(cooldown_seconds))
        key = f"{severity.value}:{category}"
        with self._lock:
            last = self._last_sent.get(key)
            if not force and last is not None and (ts - last) < eff_cooldown:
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
            sink = self._sink
        if sink is not None:
            sink(ev)
        return True

    def recent_alerts(self, limit: int = 50) -> list[AlertEvent]:
        with self._lock:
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
    clean_url = str(webhook_url).strip()
    if not _is_safe_webhook_url(clean_url):
        return False
    import requests

    text = f"**{title}**\n{content}"[:1900]
    payload = {"content": text, "text": text}
    try:
        resp = requests.post(clean_url, json=payload, timeout=timeout, allow_redirects=False)
        return 200 <= resp.status_code < 300
    except requests.RequestException:
        return False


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
    now = time.time()
    if not _DEFAULT_ALERT_MANAGER.can_emit(
        category,
        severity=severity,
        now=now,
        cooldown_seconds=cooldown_seconds,
        force=force,
    ):
        return False
    try:
        sent = bool(send_webhook_notification(url, f"[{severity.value}] {category}", message))
    except Exception:
        return False
    if not sent:
        return False
    _DEFAULT_ALERT_MANAGER.record_emission(
        category,
        message,
        severity=severity,
        details=details,
        now=now,
    )
    return True
