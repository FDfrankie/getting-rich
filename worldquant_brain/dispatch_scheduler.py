from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping


@dataclass(frozen=True)
class DispatchPriority:
    scope: str
    region: str
    delay: int
    weight: float
    reason: str


def _safe_nonneg_int(raw_val: Any, default: int = 0) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return max(0, int(default))
    try:
        fv = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return max(0, int(default))
    if not math.isfinite(fv):
        return max(0, int(default))
    return max(0, int(fv))


def _canon_scope_key(scope: Any) -> str:
    sk = str(scope or "").strip().upper()
    return sk.replace("|D", "_D")


DEFAULT_OSMOSIS_LOCK_UTC = datetime(2027, 1, 4, 4, 59, 59, tzinfo=timezone.utc)


def compute_scope_dispatch_weights(
    *,
    osmosis_gaps: Mapping[str, int] | None = None,
    pyramid_deficits: Mapping[str, int] | None = None,
    now_utc: datetime | None = None,
    osmosis_lock_utc: datetime = DEFAULT_OSMOSIS_LOCK_UTC,
) -> list[DispatchPriority]:
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    lock_utc = osmosis_lock_utc if isinstance(osmosis_lock_utc, datetime) else DEFAULT_OSMOSIS_LOCK_UTC
    if lock_utc.tzinfo is None:
        lock_utc = lock_utc.replace(tzinfo=timezone.utc)
    days_left = max(0.0, (lock_utc - ref).total_seconds() / 86400.0)
    urgency = 2.0 if days_left <= 3.0 else (1.5 if days_left <= 7.0 else 1.15)

    weights: dict[str, tuple[float, str]] = {}
    display_scopes: dict[str, str] = {}
    osm_map = osmosis_gaps if isinstance(osmosis_gaps, Mapping) else {}
    for scope, gap in osm_map.items():
        g = _safe_nonneg_int(gap, 0)
        if g <= 0:
            continue
        raw_sk = str(scope or "").strip().upper()
        ck = _canon_scope_key(raw_sk)
        if not ck:
            continue
        display_scopes.setdefault(ck, raw_sk)
        small_gap_bonus = 1.0 / (1.0 + 0.15 * max(0, g - 1))
        w = round(urgency * (1.2 + small_gap_bonus), 4)
        prev_entry = weights.get(ck)
        if prev_entry is None or w > prev_entry[0]:
            weights[ck] = (w, f"OSMOSIS_GAP={g}(d={days_left:.1f})")

    pyr_map = pyramid_deficits if isinstance(pyramid_deficits, Mapping) else {}
    dedup_pyr: dict[str, int] = {}
    for scope, deficit in pyr_map.items():
        d = _safe_nonneg_int(deficit, 0)
        if d <= 0:
            continue
        raw_sk = str(scope or "").strip().upper()
        ck = _canon_scope_key(raw_sk)
        if not ck:
            continue
        display_scopes.setdefault(ck, raw_sk)
        if d > dedup_pyr.get(ck, 0):
            dedup_pyr[ck] = d

    for ck, d in dedup_pyr.items():
        cur_w, cur_r = weights.get(ck, (0.0, ""))
        add_w = round(min(1.5, 0.25 + 0.08 * d), 4)
        reason = f"{cur_r}+PYRAMID_DEFICIT={d}" if cur_r else f"PYRAMID_DEFICIT={d}"
        weights[ck] = (round(cur_w + add_w, 4), reason)

    out: list[DispatchPriority] = []
    for ck, (w, r) in sorted(weights.items(), key=lambda kv: (-kv[1][0], kv[0])):
        sk = display_scopes.get(ck, ck)
        parts = ck.split("_D") if "_D" in ck else ck.split("|D")
        reg = parts[0] if parts else ck
        dly = 1
        if len(parts) > 1:
            m_dly = re.match(r"^(\d+)", parts[1].strip())
            if m_dly:
                dly = int(m_dly.group(1))
        out.append(DispatchPriority(scope=sk, region=reg, delay=dly, weight=w, reason=r))
    return out


def extract_osmosis_gaps(plan_payload: Mapping[str, Any] | None) -> dict[str, int]:
    if not isinstance(plan_payload, Mapping):
        return {}
    scopes = plan_payload.get("scopes")
    if not isinstance(scopes, Mapping):
        return {}
    gaps: dict[str, int] = {}
    for sk, blk in scopes.items():
        if not isinstance(blk, Mapping):
            continue
        g = _safe_nonneg_int(blk.get("gap_ic_clean"), 0)
        norm_sk = str(sk or "").strip().upper()
        if g > 0 and norm_sk:
            gaps[norm_sk] = max(gaps.get(norm_sk, 0), g)
    return gaps
