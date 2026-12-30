from __future__ import annotations

from typing import Any, Mapping


def resolve_regular_count(today_sub: Mapping[str, Any] | None) -> int:
    if not isinstance(today_sub, Mapping):
        return 0
    raw = today_sub.get("regular_count")
    if raw is None:
        raw = today_sub.get("count", 0)
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def format_quota_summary(
    today_sub: Mapping[str, Any] | None,
    *,
    regular_limit: int = 1,
    pp_limit: int = 2,
    sa_limit: int = 1,
) -> str:
    data = today_sub if isinstance(today_sub, Mapping) else {}
    reg = resolve_regular_count(data)
    pp = max(0, int(data.get("power_pool_count") or data.get("pp_count") or 0))
    sa = max(0, int(data.get("super_alpha_count") or data.get("sa_count") or 0))
    return f"Regular {reg}/{int(regular_limit)} | PP {pp}/{int(pp_limit)} | SA {sa}/{int(sa_limit)}"


def format_today_submissions_lines(today_sub: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(today_sub, Mapping):
        return []
    cnt = resolve_regular_count(today_sub)
    ids = list(today_sub.get("alpha_ids") or [])
    items = today_sub.get("items") if isinstance(today_sub.get("items"), list) else []
    cap = today_sub.get("daily_cap")
    exhausted = bool(today_sub.get("quota_exhausted", False))
    if cnt <= 0 and not ids and not items:
        if exhausted:
            return ["  - 今日尚未紀錄，但伺服器配額已鎖定"]
        if cap is not None:
            return [f"  - 今日尚未提交（剩餘配額 {max(0, int(cap) - cnt)} 支）"]
        return ["• 今日已交：0"]
    id_str = " / ".join(str(x) for x in ids[:5])
    if id_str:
        return [f"• 今日已交：{cnt}（{id_str}）"]
    return [f"• 今日已交：{cnt}"]
