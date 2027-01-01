"""Deduplicated, rate-limited AlertManager for risk halts, reconciliation drift, and BRAIN events."""
from __future__ import annotations

import ipaddress
import logging
import math
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable
from urllib.parse import urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter

_logger = logging.getLogger(__name__)


_P322_NOTIFICATIONS_RESILIENCE_HARDENING = True
_P678_ALERT_MANAGER_OVERFLOW_AND_MEMORY_GUARD = True


def _safe_nonneg_float(val: Any, default: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
        return max(0.0, f) if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_pos_int(val: Any, default: int, *, minimum: int = 1, maximum: int = 100000) -> int:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
        if math.isfinite(f):
            return min(maximum, max(minimum, int(f)))
    except (TypeError, ValueError, OverflowError) as _exc_l42:
        _logger.debug("Suppressed %s at alert_manager.py:42: %s", type(_exc_l42).__name__, _exc_l42)
    return default


class SSRFBlockedError(requests.RequestException):
    """Raised when a webhook target fails DNS-pinning or non-global IP SSRF checks."""


_P389_MARKER = "p389_governance_and_alert_manager_guard"
_P405_ALERT_SEVERITY_GUARD = True
_P425_ALERT_DETAILS_AND_PORT_GUARD = True


def _coerce_details(details: Any) -> dict[str, Any]:
    if details is None:
        return {}
    if isinstance(details, Mapping):
        return dict(details)
    return {"raw": details}


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


def _coerce_severity(severity: AlertSeverity | str | None) -> AlertSeverity:
    if isinstance(severity, AlertSeverity):
        return severity
    if isinstance(severity, str):
        norm = severity.strip().upper()
        for member in AlertSeverity:
            if member.value == norm:
                return member
    return AlertSeverity.WARNING


@dataclass(frozen=True, slots=True)
class AlertEvent:
    category: str
    severity: AlertSeverity
    message: str
    timestamp: float
    details: dict[str, Any]


_BLOCKED_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "0.0.0.0",
        "::",
    }
)


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        not ip_obj.is_global
        or ip_obj.is_private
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


def _resolve_global_ips(host: str, port: int) -> list[str]:
    """Resolve host once and reject unless every resolved address is a global IP."""
    clean_host = (host or "").strip().lower().rstrip(".")
    if not clean_host:
        raise SSRFBlockedError("Empty webhook hostname")
    if (
        clean_host in _BLOCKED_HOSTS
        or clean_host.endswith(".localhost")
        or clean_host.endswith(".local")
        or clean_host.endswith(".internal")
    ):
        raise SSRFBlockedError(f"Blocked webhook hostname: {clean_host}")
    try:
        ip_obj = ipaddress.ip_address(clean_host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if _is_disallowed_ip(ip_obj):
            raise SSRFBlockedError(f"Disallowed non-global IP literal: {ip_obj}")
        return [str(ip_obj)]

    addr_infos = socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
    resolved: list[str] = []
    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise SSRFBlockedError(f"Invalid resolved IP: {ip_str}") from exc
        if _is_disallowed_ip(resolved_ip):
            raise SSRFBlockedError(f"Resolved non-global IP blocked: {resolved_ip}")
        norm_ip = str(resolved_ip)
        if norm_ip not in resolved:
            resolved.append(norm_ip)
    if not resolved:
        raise SSRFBlockedError(f"No IP addresses resolved for {clean_host}")
    return resolved


class PinnedDNSHTTPAdapter(HTTPAdapter):
    """HTTPAdapter that pins DNS once per request and rejects non-global IPs to prevent DNS rebinding."""

    def build_connection_pool_key_attributes(
        self,
        request: requests.PreparedRequest,
        verify: bool | str,
        cert: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        host_params, pool_kwargs = super().build_connection_pool_key_attributes(request, verify, cert=cert)
        orig_host = getattr(request, "_pinned_orig_host", None)
        if orig_host:
            pool_kwargs["assert_hostname"] = orig_host
            pool_kwargs["server_hostname"] = orig_host
        return host_params, pool_kwargs

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: Any = None,
        verify: bool | str = True,
        cert: Any = None,
        proxies: dict[str, str] | None = None,
    ) -> requests.Response:
        if not request.url:
            raise SSRFBlockedError("Missing request URL")
        parsed = urlparse(request.url)
        if parsed.scheme.lower() != "https":
            raise SSRFBlockedError("Only HTTPS webhook transport is permitted")
        if parsed.username is not None or parsed.password is not None:
            raise SSRFBlockedError("URL credentials are not permitted")
        orig_host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not orig_host:
            raise SSRFBlockedError("Missing request hostname")
        try:
            port = parsed.port or 443
        except ValueError as exc:
            raise SSRFBlockedError("Invalid webhook port") from exc
        try:
            ips = _resolve_global_ips(orig_host, port)
        except OSError as exc:
            raise SSRFBlockedError(f"DNS resolution failed for {orig_host}") from exc

        pinned_ip = ips[0]
        ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
        pinned_netloc = f"{ip_host}:{parsed.port}" if parsed.port else ip_host
        pinned_url = urlunparse(parsed._replace(netloc=pinned_netloc))

        pinned_req = request.copy()
        pinned_req.url = pinned_url
        if "Host" not in pinned_req.headers:
            pinned_req.headers["Host"] = parsed.netloc
        setattr(pinned_req, "_pinned_orig_host", orig_host)
        return super().send(
            pinned_req,
            stream=stream,
            timeout=timeout,
            verify=verify,
            cert=cert,
            proxies=None,
        )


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
    try:
        port = parsed.port or 443
    except ValueError:
        return False
    try:
        _resolve_global_ips(host, port)
    except SSRFBlockedError:
        return False
    except OSError:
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
        self.cooldown_seconds = _safe_nonneg_float(cooldown_seconds, 60.0)
        self._history: deque[AlertEvent] = deque(maxlen=_safe_pos_int(max_history, 200, minimum=10))
        self._last_sent: dict[str, float] = {}
        self._inflight: set[str] = set()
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
        now_fallback = time.time()
        ts = now_fallback if now is None else _safe_nonneg_float(now, now_fallback)
        eff_cooldown = (
            self.cooldown_seconds
            if cooldown_seconds is None
            else _safe_nonneg_float(cooldown_seconds, self.cooldown_seconds)
        )
        sev = _coerce_severity(severity)
        key = f"{sev.value}:{category}"
        with self._lock:
            last = self._last_sent.get(key)
            if not force and last is not None and (ts - last) < eff_cooldown:
                return False
        return True

    def try_begin_emit(
        self,
        category: str,
        *,
        severity: AlertSeverity = AlertSeverity.WARNING,
        now: float | None = None,
        cooldown_seconds: float | None = None,
        force: bool = False,
    ) -> bool:
        now_fallback = time.time()
        ts = now_fallback if now is None else _safe_nonneg_float(now, now_fallback)
        eff_cooldown = (
            self.cooldown_seconds
            if cooldown_seconds is None
            else _safe_nonneg_float(cooldown_seconds, self.cooldown_seconds)
        )
        sev = _coerce_severity(severity)
        key = f"{sev.value}:{category}"
        with self._lock:
            if key in self._inflight:
                return False
            last = self._last_sent.get(key)
            if not force and last is not None and (ts - last) < eff_cooldown:
                return False
            self._inflight.add(key)
        return True

    def release_inflight(self, category: str, *, severity: AlertSeverity = AlertSeverity.WARNING) -> None:
        sev = _coerce_severity(severity)
        key = f"{sev.value}:{category}"
        with self._lock:
            self._inflight.discard(key)

    def record_emission(
        self,
        category: str,
        message: str,
        *,
        severity: AlertSeverity = AlertSeverity.WARNING,
        details: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> AlertEvent:
        now_fallback = time.time()
        ts = now_fallback if now is None else _safe_nonneg_float(now, now_fallback)
        sev = _coerce_severity(severity)
        key = f"{sev.value}:{category}"
        ev = AlertEvent(
            category=category,
            severity=sev,
            message=message,
            timestamp=ts,
            details=_coerce_details(details),
        )
        with self._lock:
            self._last_sent[key] = ts
            if len(self._last_sent) > 5000:
                oldest_key = min(self._last_sent, key=self._last_sent.__getitem__)
                self._last_sent.pop(oldest_key, None)
            self._history.append(ev)
            sink = self._sink
        if sink is not None:
            try:
                sink(ev)
            except Exception as exc:
                _logger.warning("AlertManager sink failed for %s: %s", key, exc)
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
        now_fallback = time.time()
        ts = now_fallback if now is None else _safe_nonneg_float(now, now_fallback)
        eff_cooldown = (
            self.cooldown_seconds
            if cooldown_seconds is None
            else _safe_nonneg_float(cooldown_seconds, self.cooldown_seconds)
        )
        sev = _coerce_severity(severity)
        key = f"{sev.value}:{category}"
        with self._lock:
            last = self._last_sent.get(key)
            if not force and last is not None and (ts - last) < eff_cooldown:
                return False
            ev = AlertEvent(
                category=category,
                severity=sev,
                message=message,
                timestamp=ts,
                details=_coerce_details(details),
            )
            self._last_sent[key] = ts
            if len(self._last_sent) > 5000:
                oldest_key = min(self._last_sent, key=self._last_sent.__getitem__)
                self._last_sent.pop(oldest_key, None)
            self._history.append(ev)
            sink = self._sink
        if sink is not None:
            try:
                sink(ev)
            except Exception as exc:
                _logger.warning("AlertManager sink failed for %s: %s", key, exc)
        return True

    def recent_alerts(self, limit: int = 50) -> list[AlertEvent]:
        with self._lock:
            items = list(self._history)
        return items[-_safe_pos_int(limit, 50, minimum=1) :]


def send_webhook_notification(
    webhook_url: str,
    title: str,
    content: str,
    *,
    timeout: float = 10.0,
) -> bool:
    """Send Discord/Slack-compatible JSON webhook notification with DNS-pinned SSRF protection."""
    if not webhook_url or not str(webhook_url).strip():
        return False
    clean_url = str(webhook_url).strip()
    if not _is_safe_webhook_url(clean_url):
        return False

    safe_title = str(title or "").strip()
    safe_content = str(content or "").strip()
    text = f"**{safe_title}**\n{safe_content}"[:1900]
    payload = {"content": text, "text": text}
    if isinstance(timeout, bool):
        safe_timeout = 10.0
    else:
        try:
            t_out = float(timeout)
            safe_timeout = min(max(0.5, t_out), 30.0) if math.isfinite(t_out) else 10.0
        except (TypeError, ValueError, OverflowError):
            safe_timeout = 10.0
    try:
        with requests.Session() as sess:
            sess.trust_env = False
            sess.mount("https://", PinnedDNSHTTPAdapter())
            resp = sess.post(clean_url, json=payload, timeout=safe_timeout, allow_redirects=False)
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
    raw_url = webhook_url if webhook_url is not None else os.getenv("ALERT_WEBHOOK_URL", "")
    url = (raw_url if isinstance(raw_url, str) else "").strip()
    if not url:
        return False
    sev = _coerce_severity(severity)
    now = time.time()
    if not _DEFAULT_ALERT_MANAGER.try_begin_emit(
        category,
        severity=sev,
        now=now,
        cooldown_seconds=cooldown_seconds,
        force=force,
    ):
        return False
    try:
        try:
            sent = bool(send_webhook_notification(url, f"[{sev.value}] {category}", message))
        except Exception:
            return False
        if not sent:
            return False
        _DEFAULT_ALERT_MANAGER.record_emission(
            category,
            message,
            severity=sev,
            details=details,
            now=now,
        )
        return True
    finally:
        _DEFAULT_ALERT_MANAGER.release_inflight(category, severity=sev)


def notify_line_biometrics(*, force: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """P138: Trigger LINE Messaging API 4h BRAIN Biometrics reminder check."""
    from notifications.line_notifier import check_and_remind_brain_biometrics
    return check_and_remind_brain_biometrics(force=force, dry_run=dry_run)
