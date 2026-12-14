"""Thread-safe standard-library SSEHub for Web UI War Room (P103, hardened P226)."""
from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from collections import deque
from typing import Any

_logger = logging.getLogger(__name__)


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {
            (k if isinstance(k, (str, int, bool)) or k is None else str(k)): _sanitize_for_json(v)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


class SSEHub:
    def __init__(self, *, ring_size: int = 100, max_clients: int = 32) -> None:
        self.ring_size = max(10, int(ring_size))
        self.max_clients = max(1, int(max_clients))
        self._lock = threading.Lock()
        self._ring: deque[tuple[int, str]] = deque(maxlen=self.ring_size)
        self._clients: list[queue.Queue[str]] = []
        self._seq: int = 0

    def publish(self, event: str, payload: dict[str, Any]) -> int:
        safe_event = str(event or "message").replace("\r", "").replace("\n", "").strip() or "message"
        clean_payload = _sanitize_for_json(payload)
        serialized = json.dumps(clean_payload, ensure_ascii=False, allow_nan=False, default=str)
        with self._lock:
            self._seq += 1
            seq = self._seq
            msg = f"id: {seq}\nevent: {safe_event}\ndata: {serialized}\n\n"
            self._ring.append((seq, msg))
            dead: list[queue.Queue[str]] = []
            for q in self._clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(msg)
                    except Exception:
                        dead.append(q)
            for d in dead:
                if d in self._clients:
                    self._clients.remove(d)
            return seq

    def subscribe(self, last_event_id: int | str | None = 0) -> queue.Queue[str]:
        if isinstance(last_event_id, bool):
            since_id = 0
        else:
            try:
                since_id = max(0, int(last_event_id or 0))
            except (TypeError, ValueError, OverflowError):
                since_id = 0
        q: queue.Queue[str] = queue.Queue(maxsize=self.ring_size)
        with self._lock:
            if len(self._clients) >= self.max_clients:
                evicted = self._clients.pop(0)
                try:
                    evicted.put_nowait(None)
                except queue.Full:
                    try:
                        evicted.get_nowait()
                        evicted.put_nowait(None)
                    except Exception as _evict_q_exc:
                        _logger.debug("SSEHub evicted client queue flush skipped: %s", _evict_q_exc)
                except Exception as _evict_exc:
                    _logger.debug("SSEHub client eviction sentinel skipped: %s", _evict_exc)
            for seq, msg in self._ring:
                if seq > since_id:
                    try:
                        q.put_nowait(msg)
                    except queue.Full:
                        break
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    @staticmethod
    def keepalive_frame() -> str:
        return f": keepalive {int(time.time())}\n\n"
