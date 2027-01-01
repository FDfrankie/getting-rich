from __future__ import annotations

import math
from typing import Any, Mapping

_P666_LINE_V2_FORMATTERS_HARDENING = True


def _coerce_nonneg_int(raw: Any, default: int = 0) -> int:
    if raw is None or isinstance(raw, bool):
        return max(0, int(default))
    try:
        fv = float(raw)
    except (TypeError, ValueError, OverflowError):
        return max(0, int(default))
    if not math.isfinite(fv):
        return max(0, int(default))
    return max(0, int(fv))


def _parse_bool_flag(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        return raw != 0
    txt = str(raw).strip().lower()
    if txt in ("1", "true", "yes", "on"):
        return True
    if txt in ("0", "false", "no", "off", ""):
        return False
    return default


def resolve_regular_count(today_sub: Mapping[str, Any] | None) -> int:
    if not isinstance(today_sub, Mapping):
        return 0
    raw = today_sub.get("regular_count")
    if raw is None:
        raw = today_sub.get("count", 0)
    return _coerce_nonneg_int(raw, 0)


def _safe_nonneg_int(data: Mapping[str, Any], primary_key: str, fallback_key: str | None = None) -> int:
    raw = data.get(primary_key)
    if raw is None and fallback_key is not None:
        raw = data.get(fallback_key)
    return _coerce_nonneg_int(raw, 0)


def format_quota_summary(
    today_sub: Mapping[str, Any] | None,
    *,
    regular_limit: int = 1,
    pp_limit: int = 2,
    sa_limit: int = 1,
) -> str:
    data = today_sub if isinstance(today_sub, Mapping) else {}
    reg = resolve_regular_count(data)
    pp = _safe_nonneg_int(data, "power_pool_count", "pp_count")
    sa = _safe_nonneg_int(data, "super_alpha_count", "sa_count")
    reg_lim = _coerce_nonneg_int(regular_limit, 1)
    pp_lim = _coerce_nonneg_int(pp_limit, 2)
    sa_lim = _coerce_nonneg_int(sa_limit, 1)
    return f"Regular {reg}/{reg_lim} | PP {pp}/{pp_lim} | SA {sa}/{sa_lim}"


def format_today_submissions_lines(today_sub: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(today_sub, Mapping):
        return []
    cnt = resolve_regular_count(today_sub)
    raw_ids = today_sub.get("alpha_ids")
    ids = [str(x).strip() for x in raw_ids if x is not None and str(x).strip()] if isinstance(raw_ids, (list, tuple)) else []
    items = today_sub.get("items") if isinstance(today_sub.get("items"), list) else []
    cap = today_sub.get("daily_cap")
    exhausted = _parse_bool_flag(today_sub.get("quota_exhausted", False), False)
    if cnt <= 0 and not ids and not items:
        if exhausted:
            return ["  - 今日尚未紀錄，但伺服器配額已鎖定"]
        if cap is not None:
            cap_i = _coerce_nonneg_int(cap, 0)
            return [f"  - 今日尚未提交（剩餘配額 {max(0, cap_i - cnt)} 支）"]
        return ["• 今日已交：0"]
    shown_cnt = cnt if cnt > 0 else (len(ids) or len(items))
    id_str = " / ".join(ids[:5])
    if id_str:
        return [f"• 今日已交：{shown_cnt}（{id_str}）"]
    return [f"• 今日已交：{shown_cnt}"]
