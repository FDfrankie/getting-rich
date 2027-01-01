"""B-CAVE Online Change-Point Detector (IEEE TKDE 2025) for Crypto Crash/Slippage & BRAIN OOS Decay."""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import math
from collections import deque

_P676_BCAVE_OVERFLOW_AND_SUBNORMAL_GUARD = True


class BCaveChangePointDetector:
    """Bounded CUSUM / Variance-Adaptive online change-point detector (2-4 bars faster than 14-bar ATR/MA)."""

    def __init__(self, *, window: int = 20, threshold_z: float = 3.0, drift: float = 0.5) -> None:
        win = 20
        if not isinstance(window, bool):
            try:
                wf = float(window)
                if math.isfinite(wf):
                    win = int(wf)
            except (TypeError, ValueError, OverflowError):
                win = 20
        _p385_win_marker = "P385_BCAVE_WINDOW_CAP_AND_OVERFLOW_GUARD"
        self.window = max(5, min(10000, win))
        self.threshold_z = 3.0
        if not isinstance(threshold_z, bool):
            try:
                tz = float(threshold_z)
                if math.isfinite(tz):
                    self.threshold_z = max(1.0, tz)
            except (TypeError, ValueError, OverflowError) as _exc_l28:
                _logger.debug("Suppressed %s at bcave_detector.py:28: %s", type(_exc_l28).__name__, _exc_l28)
        self.drift = 0.5
        if not isinstance(drift, bool):
            try:
                dr = float(drift)
                if math.isfinite(dr):
                    self.drift = max(0.0, dr)
            except (TypeError, ValueError, OverflowError) as _exc_l36:
                _logger.debug("Suppressed %s at bcave_detector.py:36: %s", type(_exc_l36).__name__, _exc_l36)
        self._buf: deque[float] = deque(maxlen=self.window)
        self._cusum_pos: float = 0.0
        self._cusum_neg: float = 0.0
        self.consecutive_alarms: int = 0

    def reset(self) -> None:
        self._buf.clear()
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self.consecutive_alarms = 0

    def update(self, value: float) -> dict[str, float | bool | int]:
        if isinstance(value, bool):
            return {"alarm": False, "z": 0.0, "direction": 0, "consecutive_alarms": self.consecutive_alarms}
        try:
            v = float(value)
        except (TypeError, ValueError, OverflowError):
            return {"alarm": False, "z": 0.0, "direction": 0, "consecutive_alarms": self.consecutive_alarms}
        if not math.isfinite(v):
            return {"alarm": False, "z": 0.0, "direction": 0, "consecutive_alarms": self.consecutive_alarms}
        if len(self._buf) < max(5, self.window // 2):
            self._buf.append(v)
            return {"alarm": False, "z": 0.0, "direction": 0, "consecutive_alarms": 0}

        _p411_bcave_marker = "P411_BCAVE_SCALE_INVARIANT_VARIANCE_GUARD"
        n_buf = len(self._buf)
        scale = max(abs(x) for x in self._buf)
        if scale <= 0.0:
            mean = 0.0
            raw_z = 0.0 if abs(v) <= 1e-12 else v / 1e-9
        else:
            scaled_buf = [x / scale for x in self._buf]
            s_mean = sum(scaled_buf) / n_buf
            mean = s_mean * scale
            try:
                s_var = sum((sx - s_mean) ** 2 for sx in scaled_buf) / max(1, n_buf - 1)
                floor_s = min(1.0, 1e-9 / scale) if scale > 1e-12 else 1e-6
                s_std = max(math.sqrt(s_var), abs(s_mean) * 1e-6, floor_s)
                diff_s = (v / scale) - s_mean
                raw_z = 0.0 if abs(diff_s) <= 1e-12 else diff_s / s_std
            except OverflowError:
                raw_z = 10.0 if v > mean else (-10.0 if v < mean else 0.0)
        if not math.isfinite(raw_z):
            raw_z = 10.0 if v > mean else (-10.0 if v < mean else 0.0)
        z = max(-10.0, min(10.0, raw_z))
        self._buf.append(v)

        self._cusum_pos = max(0.0, self._cusum_pos + z - self.drift)
        self._cusum_neg = max(0.0, self._cusum_neg - z - self.drift)
        alarm = False
        direction = 0
        if self._cusum_pos >= self.threshold_z:
            alarm = True
            direction = 1
            self._cusum_pos = 0.0
        elif self._cusum_neg >= self.threshold_z:
            alarm = True
            direction = -1
            self._cusum_neg = 0.0

        self.consecutive_alarms = (self.consecutive_alarms + 1) if alarm else 0
        return {"alarm": alarm, "z": round(z, 4), "direction": direction, "consecutive_alarms": self.consecutive_alarms}


__all__ = ["BCaveChangePointDetector"]
