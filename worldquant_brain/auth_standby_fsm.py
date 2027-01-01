from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

_P618_AUTH_STANDBY_FSM = True


@dataclass(frozen=True)
class StandbyDecision:
    should_sleep: bool
    reason: str
    wake_after_utc: str | None


def parse_utc_iso(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_rate_limit_backoff(streak: int, *, concurrent_limit: bool = False) -> float:
    safe_s = max(1, int(streak)) if (not isinstance(streak, bool) and isinstance(streak, (int, float)) and math.isfinite(float(streak))) else 1
    if concurrent_limit:
        return float(min(180, 15 * (2 ** min(safe_s - 1, 4))))
    return float(min(300, 20 * (2 ** min(safe_s - 1, 4))))


def evaluate_auth_standby(
    auth_state: dict[str, Any] | None,
    *,
    now_utc: datetime | None = None,
) -> StandbyDecision:
    st = auth_state if isinstance(auth_state, dict) else {}
    now = now_utc or datetime.now(timezone.utc)
    if bool(st.get("biometrics_required", False)):
        return StandbyDecision(True, "BIOMETRICS_REQUIRED", st.get("auth_429_blocked_until_utc"))
    blocked_until = parse_utc_iso(st.get("auth_429_blocked_until_utc"))
    if blocked_until is not None and blocked_until > now:
        return StandbyDecision(True, "AUTH_429_COOLDOWN", blocked_until.isoformat())
    return StandbyDecision(False, "READY", None)
