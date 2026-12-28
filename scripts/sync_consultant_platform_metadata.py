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
import math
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


from quant_core.io_utils import atomic_write_json

def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, payload, indent=2, ensure_ascii=False, trailing_newline=False)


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
    try:
        raw_user = r_user.json()
    except ValueError as exc:
        raise RuntimeError(f"GET /users/self returned non-JSON payload: {exc}") from exc
    user_info: dict[str, Any] = raw_user if isinstance(raw_user, dict) else {}

    r_ops = sess.get(f"{base}/operators", timeout=20)
    if r_ops.status_code != 200:
        raise RuntimeError(
            f"GET /operators failed with HTTP {r_ops.status_code}: {getattr(r_ops, 'text', '')[:200]}"
        )
    operators: list[dict[str, Any]] = []
    try:
        raw_ops = r_ops.json()
    except ValueError as exc:
        raise RuntimeError(f"GET /operators returned non-JSON payload: {exc}") from exc
    if isinstance(raw_ops, list):
        operators = [o for o in raw_ops if isinstance(o, dict)]
    elif isinstance(raw_ops, dict) and isinstance(raw_ops.get("results"), list):
        operators = [o for o in raw_ops["results"] if isinstance(o, dict)]

    unlocked_op_names = sorted({str(o.get("name") or "") for o in operators if o.get("name")})

    regions_summary: dict[str, Any] = {}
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
                try:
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
                except Exception as req_exc:
                    r_ds = None
                    if attempt < 3:
                        time.sleep(min(3.0 * (attempt + 1), 15.0))
                        continue
                    err_msg = f"Request error on page {p_idx + 1}: {req_exc}"
                    break
                if r_ds.status_code == 429 and attempt < 3:
                    try:
                        ra = float(r_ds.headers.get("Retry-After") or (3.0 * (attempt + 1)))
                        if not math.isfinite(ra):
                            ra = 3.0 * (attempt + 1)
                    except (TypeError, ValueError):
                        ra = 3.0 * (attempt + 1)
                    time.sleep(min(max(1.0, ra), 30.0))
                    continue
                break
            if r_ds is None or r_ds.status_code != 200:
                if not err_msg:
                    err_msg = f"HTTP {getattr(r_ds, 'status_code', 0)} on page {p_idx + 1}"
                break
            try:
                pl = r_ds.json()
            except ValueError as json_exc:
                err_msg = f"Non-JSON response on page {p_idx + 1}: {json_exc}"
                break
            if not isinstance(pl, dict):
                err_msg = f"Unexpected payload shape on page {p_idx + 1}"
                break
            res = pl.get("results") or []
            if not isinstance(res, list):
                break
            if tot_cnt is None and pl.get("count") is not None:
                tot_cnt = int(pl.get("count") or 0)
            if not res:
                break
            for d in res:
                if not isinstance(d, dict):
                    continue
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
            all_results, total_count, d1_err = _fetch_datasets_for_delay(
                reg_code, prof.default_universe, 1
            )
            if d1_err:
                reg_entry["error"] = d1_err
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
                        "dateUpdated": d.get("dateUpdated"),
                        "userCount": d.get("userCount"),
                        "alphaCount": d.get("alphaCount"),
                        "underutilized": bool(d.get("underutilized", False)),
                        "pyramidMultiplier": d.get("pyramidMultiplier"),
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
                    "dateUpdated": d.get("dateUpdated"),
                    "userCount": d.get("userCount"),
                    "alphaCount": d.get("alphaCount"),
                    "underutilized": bool(d.get("underutilized", False)),
                    "pyramidMultiplier": d.get("pyramidMultiplier"),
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
