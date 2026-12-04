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
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass

from worldquant_brain.brain_client import BrainClient
from worldquant_brain.consultant_rules import CONSULTANT_REGION_PROFILES, GENIUS_LEVEL_RULES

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
            except Exception:
                pass


def harvest_platform_capabilities(client: BrainClient) -> dict[str, Any]:
    if not getattr(client, "is_authenticated", False) and not client.authenticate():
        raise RuntimeError("WorldQuant BRAIN authentication failed; check .env credentials.")

    base = client.BASE_URL.rstrip("/")
    sess = client.session

    user_info: dict[str, Any] = {}
    r_user = sess.get(f"{base}/users/self", timeout=20)
    if r_user.status_code == 200:
        user_info = r_user.json() or {}

    operators: list[dict[str, Any]] = []
    r_ops = sess.get(f"{base}/operators", timeout=20)
    if r_ops.status_code == 200:
        raw_ops = r_ops.json()
        if isinstance(raw_ops, list):
            operators = raw_ops
        elif isinstance(raw_ops, dict):
            operators = list(raw_ops.get("results") or [])

    unlocked_op_names = sorted({str(o.get("name") or "") for o in operators if o.get("name")})

    regions_summary: dict[str, Any] = {}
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
            params = {
                "instrumentType": "EQUITY",
                "region": reg_code,
                "delay": 1,
                "universe": prof.default_universe,
                "limit": 50,
                "offset": 0,
            }
            r_ds = sess.get(f"{base}/data-sets", params=params, timeout=20)
            if r_ds.status_code == 200:
                payload = r_ds.json() or {}
                results = payload.get("results") or []
                reg_entry["accessible"] = len(results) > 0
                reg_entry["datasets_count"] = int(payload.get("count") or len(results))
                reg_entry["datasets_d1"] = [
                    {
                        "id": d.get("id"),
                        "name": d.get("name"),
                        "category": (d.get("category") or {}).get("id") if isinstance(d.get("category"), dict) else d.get("category"),
                        "valueScore": d.get("valueScore"),
                        "fieldCount": d.get("fieldCount"),
                    }
                    for d in results
                ]
        except Exception as exc:
            reg_entry["error"] = str(exc)
        regions_summary[reg_code] = reg_entry
        time.sleep(0.4)

    now_tp = datetime.now(TZ_TAIPEI).isoformat()
    return {
        "synced_at_taipei": now_tp,
        "user_tier_snapshot": {
            "id": user_info.get("id"),
            "genius_level": user_info.get("geniusLevel") or user_info.get("level"),
            "consultant": user_info.get("isConsultant"),
            "regions_unlocked_count": sum(1 for v in regions_summary.values() if v.get("accessible")),
        },
        "unlocked_operators_count": len(unlocked_op_names),
        "unlocked_operators": unlocked_op_names,
        "regions": regions_summary,
        "genius_level_rules": GENIUS_LEVEL_RULES,
    }


def main() -> int:
    client = BrainClient()
    snap = harvest_platform_capabilities(client)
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
