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


_P680_SSE_HUB_RACE_AND_BOUND_GUARD = True


def _safe_pos_int(val: Any, default: int, minimum: int, *, maximum: int = 10000) -> int:
    hi = max(minimum, maximum)
    if isinstance(val, bool):
        return min(hi, max(minimum, default))
    try:
        fv = float(val)
        if math.isfinite(fv):
            return min(hi, max(minimum, int(fv)))
    except (TypeError, ValueError, OverflowError) as _exc_l23:
        _logger.debug("Suppressed %s at sse_hub.py:23: %s", type(_exc_l23).__name__, _exc_l23)
    return min(hi, max(minimum, default))


def _sanitize_for_json(obj: Any, _seen: set[int] | None = None) -> Any:
    _p342_marker = "P342_SSE_HUB_NDARRAY_JSON_GUARD"
    if type(obj).__module__ == "numpy":
        if hasattr(obj, "item") and getattr(obj, "ndim", 0) == 0:
            obj = obj.item()
        elif hasattr(obj, "tolist"):
            return _sanitize_for_json(obj.tolist(), _seen)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (dict, list, tuple, set, frozenset)):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            return "<circular>"
        seen.add(oid)
        try:
            if isinstance(obj, dict):
                return {
                    (k if isinstance(k, (str, int, bool)) or k is None else str(k)): _sanitize_for_json(v, seen)
                    for k, v in obj.items()
                }
            return [_sanitize_for_json(v, seen) for v in obj]
        finally:
            seen.discard(oid)
    return obj


class SSEHub:
    def __init__(self, *, ring_size: int = 100, max_clients: int = 32) -> None:
        self.ring_size = _safe_pos_int(ring_size, 100, 10, maximum=10000)
        self.max_clients = _safe_pos_int(max_clients, 32, 1, maximum=1000)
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
                    except queue.Empty:
                        pass
                    try:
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
            if since_id > self._seq:
                since_id = 0
            if len(self._clients) >= self.max_clients:
                evicted = self._clients.pop(0)
                try:
                    evicted.put_nowait(None)
                except queue.Full:
                    try:
                        evicted.get_nowait()
                    except queue.Empty:
                        pass
                    try:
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

    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    @staticmethod
    def keepalive_frame() -> str:
        return f": keepalive {int(time.time())}\n\n"
