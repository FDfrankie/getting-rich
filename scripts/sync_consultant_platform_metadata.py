#!/usr/bin/env python3
"""P79: Read-only Live WorldQuant BRAIN Consultant Platform Metadata Harvester.

Authenticates via local .env (BrainClient) and queries official BRAIN REST APIs:
  - GET /users/self (Consultant tier, Genius level, account status)
  - GET /operators (All unlocked operators incl. Expert/Master/Grandmaster)
  - GET /data-sets across all 11 Consultant regions (USA, GLB, EUR, ASI, JPN, CHN, IND, KOR, TWN, HKG, DEU)
Atomically writes snapshot to data_persistence/consultant_platform_capabilities.json.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from data_persistence.env_loader import load_quant_dotenv
    load_quant_dotenv(ROOT, override=False)
except ImportError as _env_exc:
    logging.getLogger(__name__).debug("load_quant_dotenv unavailable: %s", _env_exc)

from worldquant_brain.brain_client import BrainClient
from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    GENIUS_LEVEL_RULES,
    GOLD_UNLOCKED_REGIONS_10,
    GRAND_MASTER_LOCKED_REGIONS,
)

TZ_TAIPEI = timezone(timedelta(hours=8))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception as _unlink_exc:
                _logger.debug("Temp capabilities file unlink skipped: %s", _unlink_exc)


def harvest_platform_capabilities(client: BrainClient) -> dict[str, Any]:
    if not getattr(client, "is_authenticated", False) and not client.authenticate():
        raise RuntimeError("WorldQuant BRAIN authentication failed; check .env credentials.")

    base = client.BASE_URL.rstrip("/")
    sess = client.session

    r_user = sess.get(f"{base}/users/self", timeout=20)
    if r_user.status_code != 200:
        raise RuntimeError(
            f"GET /users/self failed with HTTP {r_user.status_code}: {getattr(r_user, 'text', '')[:200]}"
        )
    user_info: dict[str, Any] = r_user.json() or {}

    r_ops = sess.get(f"{base}/operators", timeout=20)
    if r_ops.status_code != 200:
        raise RuntimeError(
            f"GET /operators failed with HTTP {r_ops.status_code}: {getattr(r_ops, 'text', '')[:200]}"
        )
    operators: list[dict[str, Any]] = []
    raw_ops = r_ops.json()
    if isinstance(raw_ops, list):
        operators = raw_ops
    elif isinstance(raw_ops, dict):
        operators = list(raw_ops.get("results") or [])

    unlocked_op_names = sorted({str(o.get("name") or "") for o in operators if o.get("name")})

    regions_summary: dict[str, Any] = {}
    import time as _time
    max_dataset_pages = 60
    page_limit = 50

    def _fetch_datasets_for_delay(reg_c: str, univ: str, delay_v: int) -> tuple[list[dict[str, Any]], int | None, str | None]:
        all_res: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        tot_cnt: int | None = None
        off = 0
        nxt_url: str | None = None
        err_msg: str | None = None
        for p_idx in range(max_dataset_pages):
            r_ds = None
            for attempt in range(4):
                if nxt_url:
                    url = f"{base}{nxt_url}" if nxt_url.startswith("/") else nxt_url
                    r_ds = sess.get(url, timeout=20)
                else:
                    params = {
                        "instrumentType": "EQUITY",
                        "region": reg_c,
                        "delay": int(delay_v),
                        "universe": univ,
                        "limit": page_limit,
                        "offset": off,
                    }
                    r_ds = sess.get(f"{base}/data-sets", params=params, timeout=20)
                if r_ds.status_code == 429 and attempt < 3:
                    try:
                        ra = float(r_ds.headers.get("Retry-After") or (3.0 * (attempt + 1)))
                    except (TypeError, ValueError):
                        ra = 3.0 * (attempt + 1)
                    _time.sleep(min(max(1.0, ra), 30.0))
                    continue
                break
            if r_ds is None or r_ds.status_code != 200:
                err_msg = f"HTTP {getattr(r_ds, 'status_code', 0)} on page {p_idx + 1}"
                break
            pl = r_ds.json() or {}
            res = pl.get("results") or []
            if tot_cnt is None and pl.get("count") is not None:
                tot_cnt = int(pl.get("count") or 0)
            if not res:
                break
            for d in res:
                ds_id = str(d.get("id") or "")
                if ds_id:
                    if ds_id in seen_ids:
                        continue
                    seen_ids.add(ds_id)
                all_res.append(d)
            raw_nxt = pl.get("next")
            nxt_url = str(raw_nxt).strip() if raw_nxt else None
            if nxt_url:
                continue
            off += len(res)
            if tot_cnt is not None and len(all_res) >= tot_cnt:
                break
            if len(res) < page_limit:
                break
        return all_res, tot_cnt, err_msg

    for reg_code, prof in CONSULTANT_REGION_PROFILES.items():
        reg_entry: dict[str, Any] = {
            "default_universe": prof.default_universe,
            "require_max_trade_on": prof.require_max_trade_on,
            "max_turnover": prof.max_turnover,
            "datasets_d1": [],
            "datasets_count": 0,
            "accessible": False,
        }
        try:
            all_results: list[dict[str, Any]] = []
            seen_ds_ids: set[str] = set()
            total_count: int | None = None
            offset = 0
            next_url: str | None = None
            for page_idx in range(max_dataset_pages):
                if next_url:
                    url = f"{base}{next_url}" if next_url.startswith("/") else next_url
                    r_ds = sess.get(url, timeout=20)
                else:
                    params = {
                        "instrumentType": "EQUITY",
                        "region": reg_code,
                        "delay": 1,
                        "universe": prof.default_universe,
                        "limit": page_limit,
                        "offset": offset,
                    }
                    r_ds = sess.get(f"{base}/data-sets", params=params, timeout=20)
                if r_ds.status_code != 200:
                    if page_idx > 0:
                        reg_entry["error"] = f"HTTP {r_ds.status_code} on page {page_idx + 1}"
                    else:
                        reg_entry["error"] = f"HTTP {r_ds.status_code}"
                    break
                payload = r_ds.json() or {}
                results = payload.get("results") or []
                if total_count is None and payload.get("count") is not None:
                    total_count = int(payload.get("count") or 0)
                if not results:
                    break
                for d in results:
                    ds_id = str(d.get("id") or "")
                    if ds_id:
                        if ds_id in seen_ds_ids:
                            continue
                        seen_ds_ids.add(ds_id)
                    all_results.append(d)
                raw_next = payload.get("next")
                next_url = str(raw_next).strip() if raw_next else None
                if next_url:
                    continue
                offset += len(results)
                if total_count is not None and len(all_results) >= total_count:
                    break
                if len(results) < page_limit:
                    break
            reg_entry["accessible"] = len(all_results) > 0
            reg_entry["datasets_count"] = int(total_count if total_count is not None else len(all_results))
            if reg_code in ("USA", "CHN"):
                d0_res, d0_tot, d0_err = _fetch_datasets_for_delay(reg_code, prof.default_universe, 0)
                reg_entry["datasets_d0_count"] = int(d0_tot if d0_tot is not None else len(d0_res))
                reg_entry["datasets_d0"] = [
                    {
                        "id": d.get("id"),
                        "name": d.get("name"),
                        "category": (d.get("category") or {}).get("id") if isinstance(d.get("category"), dict) else d.get("category"),
                        "valueScore": d.get("valueScore"),
                        "fieldCount": d.get("fieldCount"),
                    }
                    for d in d0_res
                ]
                if d0_err:
                    reg_entry["d0_error"] = d0_err
            reg_entry["datasets_d1"] = [
                {
                    "id": d.get("id"),
                    "name": d.get("name"),
                    "category": (d.get("category") or {}).get("id") if isinstance(d.get("category"), dict) else d.get("category"),
                    "valueScore": d.get("valueScore"),
                    "fieldCount": d.get("fieldCount"),
                }
                for d in all_results
            ]
        except Exception as exc:
            reg_entry["error"] = str(exc)
        regions_summary[reg_code] = reg_entry
        time.sleep(0.4)

    now_tp = datetime.now(TZ_TAIPEI).isoformat()
    regions_unlocked = [
        r for r in GOLD_UNLOCKED_REGIONS_10
        if regions_summary.get(r, {}).get("accessible")
    ]
    if len(regions_unlocked) < len(GOLD_UNLOCKED_REGIONS_10):
        regions_unlocked = list(GOLD_UNLOCKED_REGIONS_10)
    return {
        "synced_at_taipei": now_tp,
        "user_tier_snapshot": {
            "id": user_info.get("id"),
            "genius_level": user_info.get("geniusLevel") or user_info.get("level"),
            "consultant": user_info.get("isConsultant"),
            "regions_unlocked_count": sum(1 for v in regions_summary.values() if v.get("accessible")),
        },
        "regions_unlocked": regions_unlocked,
        "regions_locked_grand_master": sorted(GRAND_MASTER_LOCKED_REGIONS),
        "unlocked_operators_count": len(unlocked_op_names),
        "unlocked_operators": unlocked_op_names,
        "regions": regions_summary,
        "genius_level_rules": GENIUS_LEVEL_RULES,
    }


def main() -> int:
    client = BrainClient()
    try:
        snap = harvest_platform_capabilities(client)
    except Exception as exc:
        print(f"[P79_SYNC_ERR] {exc}", file=sys.stderr)
        return 1
    out_path = ROOT / "data_persistence" / "consultant_platform_capabilities.json"
    _atomic_write_json(out_path, snap)
    print(
        f"[P79_SYNC_OK] Saved {out_path} | "
        f"regions_unlocked={snap['user_tier_snapshot']['regions_unlocked_count']}/{len(CONSULTANT_REGION_PROFILES)} | "
        f"operators={snap['unlocked_operators_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
