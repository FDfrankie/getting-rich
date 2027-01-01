from __future__ import annotations

from typing import Any, Mapping, Sequence

_P618_BATCH_PACKER = True


def _item_scope_key(item: Mapping[str, Any]) -> tuple[str, int]:
    sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
    reg = str(item.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
    raw_dly = item.get("delay") if item.get("delay") is not None else sett.get("delay")
    try:
        dly = int(raw_dly) if raw_dly is not None and not isinstance(raw_dly, bool) else 1
    except (TypeError, ValueError):
        dly = 1
    return (reg, dly)


def pack_full_batches(
    primary_items: Sequence[Mapping[str, Any]],
    filler_items: Sequence[Mapping[str, Any]] = (),
    *,
    target_batch_size: int = 10,
    max_batches: int = 8,
    priority_scopes: Sequence[tuple[str, int]] = (("EUR", 1), ("USA", 0)),
) -> list[list[dict[str, Any]]]:
    bsz = max(1, min(10, int(target_batch_size)))
    mb = max(1, int(max_batches))
    prio_set = {(str(r).upper(), int(d)) for r, d in priority_scopes}

    def _dedup_key(it: Mapping[str, Any]) -> str:
        expr = str(it.get("expression") or it.get("regular") or "").strip()
        reg, dly = _item_scope_key(it)
        return f"{reg}|{dly}|{expr}"

    seen: set[str] = set()
    ordered: list[dict[str, Any]] = []
    for pool in (primary_items, filler_items):
        prio_bucket: list[dict[str, Any]] = []
        rest_bucket: list[dict[str, Any]] = []
        for raw in pool:
            if not isinstance(raw, Mapping):
                continue
            dk = _dedup_key(raw)
            if not dk or dk in seen or not str(raw.get("expression") or raw.get("regular") or "").strip():
                continue
            seen.add(dk)
            if _item_scope_key(raw) in prio_set:
                prio_bucket.append(dict(raw))
            else:
                rest_bucket.append(dict(raw))
        ordered.extend(prio_bucket)
        ordered.extend(rest_bucket)

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in ordered:
        grouped.setdefault(_item_scope_key(item), []).append(item)

    batches: list[list[dict[str, Any]]] = []
    for scope in sorted(grouped.keys(), key=lambda s: (0 if s in prio_set else 1, s[0], s[1])):
        bucket = grouped[scope]
        for idx in range(0, len(bucket), bsz):
            if len(batches) >= mb:
                break
            batches.append(bucket[idx : idx + bsz])
        if len(batches) >= mb:
            break
    return batches
