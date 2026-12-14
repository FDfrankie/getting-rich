#!/usr/bin/env python3
"""Programmatic full authenticated BRAIN catalog dumper (uses existing session cookie; 0 extra logins).

Collects bulk structured data that is inefficient to browse manually:
1. Full /operators catalog (name, category, scope, definition, description, level).
2. Full /data-sets catalog across all unlocked regions (USA, GLB, EUR, ASI, CHN, JPN, AMR, IND, DEU, GBR + KOR/HKG/TWN probe) for Delay 1 & Delay 0.
3. Top high-Value-Score & Alphas=0 (unlimited free simulation!) data fields per region.
4. Live /users/self/activities/pyramid-multipliers and /users/self/activities/pyramid-alphas.
Outputs gzipped JSON to data/brain_full_authenticated_catalog.json.gz.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from data_persistence.env_loader import load_quant_dotenv
    load_quant_dotenv(ROOT, override=False)
except ImportError:
    def load_quant_dotenv(*_args: Any, **_kwargs: Any) -> dict[str, str]:
        return {}

from worldquant_brain.brain_client import BrainClient

REGIONS_UNIVERSE: list[tuple[str, str, list[int]]] = [
    ("USA", "TOP3000", [1, 0]),
    ("JPN", "TOP1600", [1, 0]),
    ("AMR", "TOP600", [1, 0]),
    ("GBR", "TOP700", [1, 0]),
    ("EUR", "TOP2500", [1, 0]),
    ("DEU", "TOP500", [1, 0]),
    ("ASI", "MINVOL1M", [1]),
    ("IND", "TOP500", [1]),
    ("GLB", "TOP3000", [1]),
    ("CHN", "TOP2000U", [1, 0]),
    ("KOR", "TOP600", [1]),
    ("HKG", "TOP500", [1]),
    ("TWN", "TOP500", [1]),
]


def _get_json(client: BrainClient, url: str, params: dict[str, Any] | None = None, timeout: float = 25.0) -> Any:
    for attempt in range(4):
        try:
            resp = client.session.get(url, params=params, timeout=timeout)
        except Exception:
            if attempt < 3:
                time.sleep(min(2.0 * (attempt + 1), 15.0))
                continue
            return None
        if resp.status_code == 200 and resp.content:
            try:
                return resp.json()
            except ValueError:
                return None
        if resp.status_code == 429:
            try:
                ra = float(resp.headers.get("Retry-After") or (2.0 * (attempt + 1)))
                if not math.isfinite(ra):
                    ra = 2.0 * (attempt + 1)
            except (TypeError, ValueError):
                ra = 2.0 * (attempt + 1)
            time.sleep(min(15.0, max(1.0, ra)))
            continue
        return None
    return None


def main() -> int:
    load_quant_dotenv(ROOT, override=False)
    client = BrainClient()
    t_val = str(os.getenv("BRAIN_T_COOKIE", "") or os.getenv("BRAIN_COOKIE", "")).strip()
    if t_val:
        cookies = {"t": t_val} if "=" not in t_val else dict(pt.strip().split("=", 1) for pt in t_val.split(";") if "=" in pt)
        client.session.cookies.update(cookies)
    try:
        chk = client.session.get(f"{client.BASE_URL.rstrip('/')}/users/self", timeout=15)
        chk_ok = chk.status_code == 200
    except Exception:
        chk_ok = False
    if not chk_ok:
        if not client.authenticate():
            print("AUTH_FAILED:", getattr(client, "last_auth_error", ""))
            return 1

    base = client.BASE_URL.rstrip("/")
    taipei_now = datetime.now(timezone(timedelta(hours=8))).isoformat()
    out: dict[str, Any] = {
        "generated_at_taipei": taipei_now,
        "operators": [],
        "pyramid_multipliers": None,
        "pyramid_summary": None,
        "regions": {},
        "unused_zero_alpha_fields_sample": {},
    }

    ops = _get_json(client, f"{base}/operators")
    if isinstance(ops, list):
        out["operators"] = ops
    elif isinstance(ops, dict) and isinstance(ops.get("results"), list):
        out["operators"] = ops["results"]

    out["pyramid_multipliers"] = _get_json(client, f"{base}/users/self/activities/pyramid-multipliers")
    out["pyramid_summary"] = _get_json(client, f"{base}/users/self/activities/pyramid-alphas")

    total_ds = 0
    total_zero_fields = 0
    for reg, univ, delays in REGIONS_UNIVERSE:
        reg_entry: dict[str, Any] = {"universe": univ, "delays": {}}
        for dly in delays:
            ds_list: list[dict[str, Any]] = []
            seen_ds_ids: set[str] = set()
            offset = 0
            for _page_idx in range(80):
                page = _get_json(
                    client,
                    f"{base}/data-sets",
                    params={
                        "instrumentType": "EQUITY",
                        "region": reg,
                        "delay": dly,
                        "universe": univ,
                        "limit": 50,
                        "offset": offset,
                    },
                )
                if not isinstance(page, dict):
                    break
                results = page.get("results") or []
                if not isinstance(results, list) or not results:
                    break
                added_on_page = 0
                for d in results:
                    if not isinstance(d, dict):
                        continue
                    ds_id = str(d.get("id") or "")
                    if ds_id and ds_id in seen_ds_ids:
                        continue
                    if ds_id:
                        seen_ds_ids.add(ds_id)
                    ds_list.append(d)
                    added_on_page += 1
                offset += len(results)
                if added_on_page == 0 or offset >= int(page.get("count") or 0) or len(results) < 50:
                    break
                time.sleep(0.25)
            if ds_list:
                reg_entry["delays"][str(dly)] = {
                    "count": len(ds_list),
                    "datasets": ds_list,
                }
                total_ds += len(ds_list)
        if reg_entry["delays"]:
            out["regions"][reg] = reg_entry
            zf = _get_json(
                client,
                f"{base}/data-fields",
                params={
                    "instrumentType": "EQUITY",
                    "region": reg,
                    "delay": 1,
                    "universe": univ,
                    "alphaCount": 0,
                    "limit": 50,
                    "offset": 0,
                },
            )
            if isinstance(zf, dict) and zf.get("results"):
                out["unused_zero_alpha_fields_sample"][reg] = {
                    "total_zero_alpha_fields": int(zf.get("count") or len(zf["results"])),
                    "sample": [
                        {
                            "id": f.get("id"),
                            "dataset": (f.get("dataset") or {}).get("id") if isinstance(f.get("dataset"), dict) else f.get("dataset"),
                            "type": f.get("type"),
                            "coverage": f.get("coverage"),
                            "userCount": f.get("userCount"),
                            "alphaCount": f.get("alphaCount"),
                        }
                        for f in zf["results"]
                    ],
                }
                total_zero_fields += int(zf.get("count") or 0)

    out_path = ROOT / "data" / "brain_full_authenticated_catalog.json.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    print(
        f"CATALOG_DUMP_OK regions={len(out['regions'])} datasets={total_ds} "
        f"ops={len(out['operators'])} zero_alpha_fields_total={total_zero_fields} "
        f"bytes={out_path.stat().st_size} file={out_path.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
