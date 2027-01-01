from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

_P618_BATCH_PACKER = True
_P694_BATCH_PACKER_ORDER_AND_FINITE_GUARD = True


def _safe_int(raw_val: Any, default: int) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return int(default)
    try:
        fv = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return int(default)
    if not math.isfinite(fv):
        return int(default)
    return int(fv)


def _item_scope_key(item: Mapping[str, Any]) -> tuple[str, int]:
    sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
    reg = str(item.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
    raw_dly = item.get("delay") if item.get("delay") is not None else sett.get("delay")
    dly = _safe_int(raw_dly, 1)
    return (reg, dly)


def pack_full_batches(
    primary_items: Sequence[Mapping[str, Any]] | None,
    filler_items: Sequence[Mapping[str, Any]] | None = (),
    *,
    target_batch_size: int = 10,
    max_batches: int = 8,
    priority_scopes: Sequence[tuple[str, int]] | None = (("EUR", 1), ("USA", 0)),
) -> list[list[dict[str, Any]]]:
    bsz = max(1, min(10, _safe_int(target_batch_size, 10)))
    mb = max(1, _safe_int(max_batches, 8))
    prio_rank: dict[tuple[str, int], int] = {}
    for idx, entry in enumerate(priority_scopes or ()):
        if not isinstance(entry, (tuple, list)) or len(entry) < 2:
            continue
        pr_reg = str(entry[0] or "").strip().upper()
        if not pr_reg:
            continue
        pr_key = (pr_reg, _safe_int(entry[1], 1))
        prio_rank.setdefault(pr_key, idx)

    def _dedup_key(it: Mapping[str, Any]) -> str:
        expr = str(it.get("expression") or it.get("regular") or "").strip()
        reg, dly = _item_scope_key(it)
        return f"{reg}|{dly}|{expr}"

    seen: set[str] = set()
    ordered: list[dict[str, Any]] = []
    for pool in (primary_items or (), filler_items or ()):
        prio_bucket: list[dict[str, Any]] = []
        rest_bucket: list[dict[str, Any]] = []
        for raw in pool:
            if not isinstance(raw, Mapping):
                continue
            expr = str(raw.get("expression") or raw.get("regular") or "").strip()
            if not expr:
                continue
            dk = _dedup_key(raw)
            if not dk or dk in seen:
                continue
            seen.add(dk)
            if _item_scope_key(raw) in prio_rank:
                prio_bucket.append(dict(raw))
            else:
                rest_bucket.append(dict(raw))
        ordered.extend(prio_bucket)
        ordered.extend(rest_bucket)

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in ordered:
        grouped.setdefault(_item_scope_key(item), []).append(item)

    batches: list[list[dict[str, Any]]] = []
    for scope in sorted(grouped.keys(), key=lambda s: (0 if s in prio_rank else 1, prio_rank.get(s, 999999), s[0], s[1])):
        bucket = grouped[scope]
        for idx in range(0, len(bucket), bsz):
            if len(batches) >= mb:
                break
            batches.append(bucket[idx : idx + bsz])
        if len(batches) >= mb:
            break
    return batches
