"""Programmatic 100% complete authenticated BRAIN catalog dumper (uses existing session cookie; 0 extra logins).

Collects bulk structured data across all unlocked regions and both Delay 1 and Delay 0:
1. Full /operators catalog (name, category, scope, definition, description, level).
2. Full /data-sets catalog across all unlocked regions for Delay 1 and Delay 0.
3. Complete dataset-by-dataset /data-fields crawl across all D1 and D0 datasets (bypassing the 10,000-row API window cap) with incremental checkpoint/resume.
4. Live /users/self/activities/pyramid-multipliers and /users/self/activities/pyramid-alphas.
Outputs gzipped JSON to data/brain_full_authenticated_catalog.json.gz.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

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

CATALOG_SCHEMA_VERSION = 2
FIELD_TYPES_PARTITION: tuple[str, ...] = ("MATRIX", "VECTOR", "GROUP", "UNIVERSE")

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
    for attempt in range(5):
        try:
            resp = client.session.get(url, params=params, timeout=timeout)
        except Exception:
            if attempt < 4:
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
            time.sleep(min(20.0, max(1.0, ra)))
            continue
        if resp.status_code in (500, 502, 503, 504) and attempt < 4:
            time.sleep(min(15.0, 2.0 * (attempt + 1)))
            continue
        return None
    return None


def _normalize_field_record(f: Mapping[str, Any], default_dataset_id: str = "", default_category: str = "") -> dict[str, Any] | None:
    fid = str(f.get("id") or "").strip()
    if not fid:
        return None
    ds_obj = f.get("dataset")
    ds_id = str(ds_obj.get("id") if isinstance(ds_obj, dict) else (ds_obj or default_dataset_id)).strip()
    cat_obj = f.get("category")
    cat_id = str(cat_obj.get("id") if isinstance(cat_obj, dict) else (cat_obj or default_category)).strip().lower()
    return {
        "id": fid,
        "dataset": ds_id,
        "category": cat_id,
        "type": str(f.get("type") or "MATRIX").upper(),
        "coverage": f.get("coverage"),
        "dateCoverage": f.get("dateCoverage"),
        "dateCreated": f.get("dateCreated"),
        "underutilized": bool(f.get("underutilized", False)),
        "pyramidMultiplier": f.get("pyramidMultiplier"),
        "userCount": f.get("userCount"),
        "alphaCount": f.get("alphaCount"),
    }


def _sort_fields_blue_ocean(collected: list[dict[str, Any]]) -> None:
    collected.sort(
        key=lambda r: (
            0 if int(r.get("alphaCount") or 0) == 0 else 1,
            int(r.get("alphaCount") if r.get("alphaCount") is not None else 999999),
            -float(r.get("coverage") if r.get("coverage") is not None else 0.0),
            str(r.get("id") or ""),
        )
    )


def _paginate_data_fields_query(
    client: BrainClient,
    base: str,
    *,
    base_params: dict[str, Any],
    max_fields: int,
    sleep_sec: float,
    default_dataset_id: str = "",
    default_category: str = "",
) -> tuple[list[dict[str, Any]], int, bool]:
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    offset = 0
    total_reported = 0
    page_limit = 50
    max_pages = max(1, (max(50, int(max_fields)) + page_limit - 1) // page_limit)
    had_error = False
    for _page_idx in range(max_pages):
        params = dict(base_params)
        params["limit"] = page_limit
        params["offset"] = offset
        page = _get_json(client, f"{base}/data-fields", params=params)
        if not isinstance(page, dict):
            had_error = True
            break
        if total_reported == 0:
            total_reported = int(page.get("count") or 0)
        results = page.get("results") or []
        if not isinstance(results, list) or not results:
            break
        added = 0
        for raw_f in results:
            if not isinstance(raw_f, Mapping):
                continue
            rec = _normalize_field_record(raw_f, default_dataset_id=default_dataset_id, default_category=default_category)
            if rec is None or rec["id"] in seen_ids:
                continue
            seen_ids.add(rec["id"])
            collected.append(rec)
            added += 1
            if len(collected) >= max_fields:
                break
        offset += len(results)
        if (
            added == 0
            or len(collected) >= max_fields
            or len(results) < page_limit
            or (total_reported > 0 and offset >= total_reported)
        ):
            break
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
    return collected, max(total_reported, len(collected)), had_error


def crawl_dataset_all_fields(
    client: BrainClient,
    base: str,
    *,
    region: str,
    universe: str,
    delay: int,
    dataset_id: str,
    default_category: str = "",
    expected_count: int = 0,
    sleep_sec: float = 0.08,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Crawl every field in a single dataset.id, falling back to type-partitioning if >= 9,950 rows."""
    q_params: dict[str, Any] = {
        "instrumentType": "EQUITY",
        "region": region,
        "delay": int(delay),
        "universe": universe,
        "dataset.id": dataset_id,
    }
    cap = max(12000, int(expected_count or 0) + 500)
    rows, reported, had_err = _paginate_data_fields_query(
        client,
        base,
        base_params=q_params,
        max_fields=cap,
        sleep_sec=sleep_sec,
        default_dataset_id=dataset_id,
        default_category=default_category,
    )
    if reported >= 9950 and (expected_count <= 0 or len(rows) < expected_count):
        merged: dict[str, dict[str, Any]] = {r["id"]: r for r in rows}
        for ftype in FIELD_TYPES_PARTITION:
            part_params = dict(q_params)
            part_params["type"] = ftype
            part_rows, _part_rep, part_err = _paginate_data_fields_query(
                client,
                base,
                base_params=part_params,
                max_fields=cap,
                sleep_sec=sleep_sec,
                default_dataset_id=dataset_id,
                default_category=default_category,
            )
            if part_err:
                had_err = True
            for pr in part_rows:
                merged[pr["id"]] = pr
        rows = list(merged.values())
    return rows, max(int(expected_count or 0), reported, len(rows)), had_err


def crawl_region_all_fields(
    client: BrainClient,
    base: str,
    *,
    region: str,
    universe: str,
    delay: int = 1,
    max_fields: int = 250000,
    sleep_sec: float = 0.08,
    datasets: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Crawl all fields for a region/universe/delay. When datasets are supplied, crawls dataset-by-dataset to bypass the 10k API cap."""
    if datasets is None:
        collected, reported, _err = _paginate_data_fields_query(
            client,
            base,
            base_params={
                "instrumentType": "EQUITY",
                "region": region,
                "delay": int(delay),
                "universe": universe,
            },
            max_fields=max_fields,
            sleep_sec=sleep_sec,
        )
        _sort_fields_blue_ocean(collected)
        return collected, max(reported, len(collected))

    merged: dict[str, dict[str, Any]] = {}
    expected_sum = 0
    for ds in datasets:
        if not isinstance(ds, Mapping):
            continue
        ds_id = str(ds.get("id") or "").strip()
        if not ds_id:
            continue
        cat_obj = ds.get("category")
        cat_id = str(cat_obj.get("id") if isinstance(cat_obj, dict) else (cat_obj or "")).strip().lower()
        exp_fc = int(ds.get("fieldCount") or 0)
        expected_sum += exp_fc
        ds_rows, _ds_tot, _ds_err = crawl_dataset_all_fields(
            client,
            base,
            region=region,
            universe=universe,
            delay=delay,
            dataset_id=ds_id,
            default_category=cat_id,
            expected_count=exp_fc,
            sleep_sec=sleep_sec,
        )
        for rec in ds_rows:
            merged[rec["id"]] = rec
            if len(merged) >= max_fields:
                break
        if len(merged) >= max_fields:
            break
    collected = list(merged.values())
    _sort_fields_blue_ocean(collected)
    return collected, max(expected_sum, len(collected))


def _atomic_write_gzip_json(out_path: Path, payload: Mapping[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_existing_catalog(out_path: Path) -> dict[str, Any]:
    if not out_path.is_file():
        return {}
    try:
        with gzip.open(out_path, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _is_region_delay_entry_complete(entry: Any, ds_list: Sequence[Mapping[str, Any]]) -> bool:
    if not isinstance(entry, Mapping):
        return False
    if not bool(entry.get("complete")):
        return False
    fields = entry.get("fields")
    if not isinstance(fields, list) or not fields:
        return False
    expected_ds = len(ds_list)
    expected_fc = sum(int(d.get("fieldCount") or 0) for d in ds_list if isinstance(d, Mapping))
    crawled_ds = int(entry.get("datasets_crawled") or 0)
    if expected_ds > 0 and crawled_ds < expected_ds:
        return False
    if expected_fc > 0 and len(fields) < int(expected_fc * 0.95):
        return False
    return True


def _compute_crawl_completeness(out: Mapping[str, Any]) -> dict[str, Any]:
    regions = out.get("regions") if isinstance(out.get("regions"), Mapping) else {}
    by_rd = out.get("all_fields_by_region_delay") if isinstance(out.get("all_fields_by_region_delay"), Mapping) else {}
    d1_ds_tot = 0
    d1_ds_ok = 0
    d0_ds_tot = 0
    d0_ds_ok = 0
    exp_fields_tot = 0
    crawled_fields_tot = 0
    incomplete_scopes: list[str] = []
    for reg, rv in sorted(regions.items()):
        delays = rv.get("delays") if isinstance(rv, Mapping) else {}
        if not isinstance(delays, Mapping):
            continue
        for dk, dv in sorted(delays.items()):
            ds_list = dv.get("datasets") if isinstance(dv, Mapping) else []
            if not isinstance(ds_list, list) or not ds_list:
                continue
            scope_k = f"{reg}|D{dk}"
            entry = by_rd.get(scope_k) if isinstance(by_rd, Mapping) else None
            exp_fc = sum(int(d.get("fieldCount") or 0) for d in ds_list if isinstance(d, Mapping))
            exp_fields_tot += exp_fc
            crawled_n = len(entry.get("fields") or []) if isinstance(entry, Mapping) else 0
            crawled_fields_tot += crawled_n
            ds_ok = int(entry.get("datasets_crawled") or 0) if isinstance(entry, Mapping) else 0
            if str(dk) == "1":
                d1_ds_tot += len(ds_list)
                d1_ds_ok += min(len(ds_list), ds_ok)
            else:
                d0_ds_tot += len(ds_list)
                d0_ds_ok += min(len(ds_list), ds_ok)
            if not _is_region_delay_entry_complete(entry, ds_list):
                incomplete_scopes.append(scope_k)
    return {
        "d1_datasets_crawled": d1_ds_ok,
        "d1_datasets_total": d1_ds_tot,
        "d0_datasets_crawled": d0_ds_ok,
        "d0_datasets_total": d0_ds_tot,
        "total_fields_crawled": crawled_fields_tot,
        "total_fields_expected": exp_fields_tot,
        "coverage_ratio": round(crawled_fields_tot / exp_fields_tot, 4) if exp_fields_tot > 0 else 1.0,
        "incomplete_scopes": incomplete_scopes,
        "complete": (len(incomplete_scopes) == 0 and (d1_ds_tot + d0_ds_tot) > 0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="100% complete authenticated BRAIN catalog & D1+D0 dataset-by-dataset data-fields crawler.")
    parser.add_argument("--max-fields-per-region", type=int, default=int(os.getenv("BRAIN_CATALOG_MAX_FIELDS_PER_REGION", "250000")))
    parser.add_argument("--skip-full-fields", action="store_true")
    parser.add_argument("--regions", type=str, default="", help="Optional comma-separated region filter")
    parser.add_argument("--sleep-sec", type=float, default=float(os.getenv("BRAIN_CATALOG_SLEEP_SEC", "0.08")))
    parser.add_argument("--no-resume", action="store_true", help="Force re-crawl of already complete region/delay scopes")
    args = parser.parse_args(argv)
    allowed_regs = {r.strip().upper() for r in str(args.regions or "").split(",") if r.strip()}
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
    out_path = ROOT / "data" / "brain_full_authenticated_catalog.json.gz"
    existing = {} if args.no_resume else _load_existing_catalog(out_path)
    prev_by_rd = existing.get("all_fields_by_region_delay") if isinstance(existing.get("all_fields_by_region_delay"), dict) else {}

    taipei_now = datetime.now(timezone(timedelta(hours=8))).isoformat()
    out: dict[str, Any] = {
        "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        "generated_at_taipei": taipei_now,
        "operators": existing.get("operators") if isinstance(existing.get("operators"), list) else [],
        "pyramid_multipliers": existing.get("pyramid_multipliers"),
        "pyramid_summary": existing.get("pyramid_summary"),
        "regions": dict(existing.get("regions")) if (allowed_regs and isinstance(existing.get("regions"), dict)) else {},
        "unused_zero_alpha_fields_sample": dict(existing.get("unused_zero_alpha_fields_sample")) if (allowed_regs and isinstance(existing.get("unused_zero_alpha_fields_sample"), dict)) else {},
        "all_fields_by_region": dict(existing.get("all_fields_by_region")) if (allowed_regs and isinstance(existing.get("all_fields_by_region"), dict)) else {},
        "all_fields_by_region_delay": dict(prev_by_rd) if (allowed_regs and isinstance(prev_by_rd, dict)) else {},
    }

    ops = _get_json(client, f"{base}/operators")
    if isinstance(ops, list):
        out["operators"] = ops
    elif isinstance(ops, dict) and isinstance(ops.get("results"), list):
        out["operators"] = ops["results"]

    pm = _get_json(client, f"{base}/users/self/activities/pyramid-multipliers")
    if pm is not None:
        out["pyramid_multipliers"] = pm
    ps = _get_json(client, f"{base}/users/self/activities/pyramid-alphas")
    if ps is not None:
        out["pyramid_summary"] = ps

    total_ds = 0
    total_zero_fields = 0
    for reg, univ, delays in REGIONS_UNIVERSE:
        if allowed_regs and reg not in allowed_regs:
            continue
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
                time.sleep(0.15)
            if ds_list:
                reg_entry["delays"][str(dly)] = {
                    "count": len(ds_list),
                    "datasets": ds_list,
                }
                total_ds += len(ds_list)
        if not reg_entry["delays"]:
            continue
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

        if args.skip_full_fields:
            continue

        for dly_str, dly_info in sorted(reg_entry["delays"].items()):
            dly_int = int(dly_str)
            ds_list = dly_info.get("datasets") or []
            scope_k = f"{reg}|D{dly_int}"
            prev_entry = prev_by_rd.get(scope_k)
            if (not args.no_resume) and _is_region_delay_entry_complete(prev_entry, ds_list):
                out["all_fields_by_region_delay"][scope_k] = prev_entry
                if dly_int == 1:
                    out["all_fields_by_region"][reg] = prev_entry
                print(
                    f"[CATALOG_RESUME_SKIP] {scope_k} already complete "
                    f"({len(prev_entry.get('fields') or [])} fields / {len(ds_list)} datasets)",
                    flush=True,
                )
                continue

            merged_fields: dict[str, dict[str, Any]] = {}
            ds_ok = 0
            ds_fail = 0
            expected_fields_sum = 0
            for ds in ds_list:
                ds_id = str(ds.get("id") or "").strip()
                if not ds_id:
                    continue
                cat_obj = ds.get("category")
                cat_id = str(cat_obj.get("id") if isinstance(cat_obj, dict) else (cat_obj or "")).strip().lower()
                exp_fc = int(ds.get("fieldCount") or 0)
                expected_fields_sum += exp_fc
                ds_rows, _ds_tot, ds_err = crawl_dataset_all_fields(
                    client,
                    base,
                    region=reg,
                    universe=univ,
                    delay=dly_int,
                    dataset_id=ds_id,
                    default_category=cat_id,
                    expected_count=exp_fc,
                    sleep_sec=max(0.0, float(args.sleep_sec)),
                )
                if ds_err and not ds_rows and exp_fc > 0:
                    ds_fail += 1
                else:
                    ds_ok += 1
                for rec in ds_rows:
                    merged_fields[rec["id"]] = rec
            full_rows = list(merged_fields.values())
            _sort_fields_blue_ocean(full_rows)
            scope_complete = (
                ds_fail == 0
                and ds_ok >= len(ds_list)
                and (expected_fields_sum == 0 or len(full_rows) >= int(expected_fields_sum * 0.95))
            )
            scope_payload = {
                "region": reg,
                "universe": univ,
                "delay": dly_int,
                "datasets_total": len(ds_list),
                "datasets_crawled": ds_ok,
                "datasets_failed": ds_fail,
                "total_fields": max(expected_fields_sum, len(full_rows)),
                "expected_fields": expected_fields_sum,
                "crawled_fields": len(full_rows),
                "complete": scope_complete,
                "fields": full_rows,
            }
            out["all_fields_by_region_delay"][scope_k] = scope_payload
            if dly_int == 1:
                out["all_fields_by_region"][reg] = scope_payload
            out["generated_at_taipei"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
            out["crawl_completeness"] = _compute_crawl_completeness(out)
            _atomic_write_gzip_json(out_path, out)
            print(
                f"[CATALOG_CHECKPOINT] {scope_k} datasets={ds_ok}/{len(ds_list)} "
                f"fields={len(full_rows)}/{expected_fields_sum} complete={scope_complete}",
                flush=True,
            )

    out["generated_at_taipei"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    out["crawl_completeness"] = _compute_crawl_completeness(out)
    _atomic_write_gzip_json(out_path, out)

    cc = out["crawl_completeness"]
    print(
        f"CATALOG_DUMP_OK schema=v{CATALOG_SCHEMA_VERSION} regions={len(out['regions'])} datasets={total_ds} "
        f"ops={len(out['operators'])} all_fields_crawled={cc['total_fields_crawled']}/{cc['total_fields_expected']} "
        f"d1_ds={cc['d1_datasets_crawled']}/{cc['d1_datasets_total']} d0_ds={cc['d0_datasets_crawled']}/{cc['d0_datasets_total']} "
        f"complete={cc['complete']} zero_alpha_fields_total={total_zero_fields} "
        f"bytes={out_path.stat().st_size} file={out_path.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
