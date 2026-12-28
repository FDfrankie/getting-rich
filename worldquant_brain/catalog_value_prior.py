from __future__ import annotations

import gzip
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_CATALOG_GZ_PATH = _ROOT / "data" / "brain_full_authenticated_catalog.json.gz"
_RECENT_FIELDS_PATH = _ROOT / "data_persistence" / "brain_recent_fields_catalog.json"

_CACHE_STATE: dict[str, Any] = {
    "cat_mtime_ns": -1,
    "rec_mtime_ns": -1,
    "ds_meta": {},
    "field_created": {},
    "ds_latest_created": {},
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _parse_iso_days_ago(raw_date: Any, now_dt: datetime | None = None) -> float | None:
    if not raw_date:
        return None
    s = str(raw_date).strip()
    if not s:
        return None
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            dt = datetime.fromisoformat(s + "T00:00:00+00:00")
        else:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        ref = now_dt or datetime.now(timezone.utc)
        return max(0.0, (ref - dt).total_seconds() / 86400.0)
    except ValueError:
        return None


def _is_univ_dataset(dataset_id: str) -> bool:
    ds_l = str(dataset_id or "").strip().lower()
    return ds_l.startswith("univ") or "_univ" in ds_l


def _load_caches() -> None:
    cat_m = _CATALOG_GZ_PATH.stat().st_mtime_ns if _CATALOG_GZ_PATH.is_file() else -2
    rec_m = _RECENT_FIELDS_PATH.stat().st_mtime_ns if _RECENT_FIELDS_PATH.is_file() else -2
    if cat_m == _CACHE_STATE["cat_mtime_ns"] and rec_m == _CACHE_STATE["rec_mtime_ns"]:
        return

    ds_meta: dict[tuple[str, int, str], dict[str, Any]] = {}
    if _CATALOG_GZ_PATH.is_file():
        try:
            with gzip.open(_CATALOG_GZ_PATH, "rt", encoding="utf-8") as fh:
                raw = json.load(fh)
            entries = raw.get("datasets") if isinstance(raw, dict) else None
            if isinstance(entries, list):
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    reg = str(item.get("region") or "").strip().upper()
                    dly = int(_safe_float(item.get("delay"), 1.0))
                    ds_id = str(item.get("id") or item.get("dataset_id") or "").strip().lower()
                    if not reg or not ds_id:
                        continue
                    fc = max(1.0, _safe_float(item.get("fieldCount"), 1.0))
                    ac = max(0.0, _safe_float(item.get("alphaCount"), 0.0))
                    ds_meta[(reg, dly, ds_id)] = {
                        "region": reg,
                        "delay": dly,
                        "id": ds_id,
                        "category": str((item.get("category") or {}).get("id") if isinstance(item.get("category"), dict) else (item.get("category") or "")).strip().lower(),
                        "value_score": _safe_float(item.get("valueScore"), 0.0),
                        "alpha_count": ac,
                        "user_count": max(0.0, _safe_float(item.get("userCount"), 0.0)),
                        "field_count": fc,
                        "alphas_per_field": ac / fc,
                        "date_updated": str(item.get("dateUpdated") or ""),
                        "coverage": _safe_float(item.get("coverage"), 0.0),
                        "pyramid_multiplier": _safe_float(item.get("pyramidMultiplier"), 1.0),
                        "underutilized": bool(item.get("underutilized", False)),
                    }
            elif isinstance(raw, dict) and isinstance(raw.get("regions"), dict):
                for reg_k, reg_obj in raw["regions"].items():
                    if not isinstance(reg_obj, dict):
                        continue
                    reg_u = str(reg_k).strip().upper()
                    delays_obj = reg_obj.get("delays")
                    if isinstance(delays_obj, dict):
                        for dly_k, dly_obj in delays_obj.items():
                            if not isinstance(dly_obj, dict):
                                continue
                            d_list = dly_obj.get("datasets")
                            if not isinstance(d_list, list):
                                continue
                            dly_i = int(_safe_float(dly_k, 1.0))
                            for item in d_list:
                                if not isinstance(item, dict):
                                    continue
                                ds_id = str(item.get("id") or item.get("dataset_id") or "").strip().lower()
                                if not ds_id:
                                    continue
                                fc = max(1.0, _safe_float(item.get("fieldCount"), 1.0))
                                ac = max(0.0, _safe_float(item.get("alphaCount"), 0.0))
                                ds_meta[(reg_u, dly_i, ds_id)] = {
                                    "region": reg_u,
                                    "delay": dly_i,
                                    "id": ds_id,
                                    "category": str((item.get("category") or {}).get("id") if isinstance(item.get("category"), dict) else (item.get("category") or "")).strip().lower(),
                                    "value_score": _safe_float(item.get("valueScore"), 0.0),
                                    "alpha_count": ac,
                                    "user_count": max(0.0, _safe_float(item.get("userCount"), 0.0)),
                                    "field_count": fc,
                                    "alphas_per_field": ac / fc,
                                    "date_updated": str(item.get("dateUpdated") or ""),
                                    "coverage": _safe_float(item.get("coverage"), 0.0),
                                    "pyramid_multiplier": _safe_float(item.get("pyramidMultiplier"), 1.0),
                                    "underutilized": bool(item.get("underutilized", False)),
                                }
                    for dly_key in ("datasets_d0", "datasets_d1", "datasets"):
                        d_list = reg_obj.get(dly_key)
                        if not isinstance(d_list, list):
                            continue
                        dly_i = 0 if dly_key.endswith("d0") else 1
                        for item in d_list:
                            if not isinstance(item, dict):
                                continue
                            ds_id = str(item.get("id") or item.get("dataset_id") or "").strip().lower()
                            if not ds_id:
                                continue
                            fc = max(1.0, _safe_float(item.get("fieldCount"), 1.0))
                            ac = max(0.0, _safe_float(item.get("alphaCount"), 0.0))
                            ds_meta[(reg_u, dly_i, ds_id)] = {
                                "region": reg_u,
                                "delay": dly_i,
                                "id": ds_id,
                                "category": str((item.get("category") or {}).get("id") if isinstance(item.get("category"), dict) else (item.get("category") or "")).strip().lower(),
                                "value_score": _safe_float(item.get("valueScore"), 0.0),
                                "alpha_count": ac,
                                "user_count": max(0.0, _safe_float(item.get("userCount"), 0.0)),
                                "field_count": fc,
                                "alphas_per_field": ac / fc,
                                "date_updated": str(item.get("dateUpdated") or ""),
                                "coverage": _safe_float(item.get("coverage"), 0.0),
                                "pyramid_multiplier": _safe_float(item.get("pyramidMultiplier"), 1.0),
                                "underutilized": bool(item.get("underutilized", False)),
                            }
        except Exception as exc:
            _logger.debug("catalog_value_prior catalog load skipped: %s", exc)

    field_created: dict[tuple[str, int, str], str] = {}
    ds_latest_created: dict[tuple[str, int, str], str] = {}
    if _RECENT_FIELDS_PATH.is_file():
        try:
            rec_raw = json.loads(_RECENT_FIELDS_PATH.read_text(encoding="utf-8"))
            scopes = rec_raw.get("scopes") if isinstance(rec_raw, dict) else None
            if isinstance(scopes, dict):
                for sk, sobj in scopes.items():
                    if not isinstance(sobj, dict):
                        continue
                    parts = str(sk).split("_D")
                    if len(parts) != 2:
                        continue
                    reg_u = parts[0].strip().upper()
                    dly_i = int(_safe_float(parts[1], 1.0))
                    for fld in (sobj.get("fields") or []):
                        if not isinstance(fld, dict):
                            continue
                        fid = str(fld.get("id") or "").strip().lower()
                        dc = str(fld.get("dateCreated") or "").strip()
                        ds_id = str(fld.get("dataset") or "").strip().lower()
                        if fid and dc:
                            field_created[(reg_u, dly_i, fid)] = dc
                        if ds_id and dc:
                            prev = ds_latest_created.get((reg_u, dly_i, ds_id), "")
                            if dc > prev:
                                ds_latest_created[(reg_u, dly_i, ds_id)] = dc
        except Exception as exc:
            _logger.debug("catalog_value_prior recent fields load skipped: %s", exc)

    _CACHE_STATE["cat_mtime_ns"] = cat_m
    _CACHE_STATE["rec_mtime_ns"] = rec_m
    _CACHE_STATE["ds_meta"] = ds_meta
    _CACHE_STATE["field_created"] = field_created
    _CACHE_STATE["ds_latest_created"] = ds_latest_created


def get_dataset_value_meta(region: str, delay: int, dataset_id: str) -> dict[str, Any] | None:
    _load_caches()
    reg_u = str(region or "USA").strip().upper()
    dly_i = int(delay if delay is not None else 1)
    ds_l = str(dataset_id or "").strip().lower()
    if not ds_l:
        return None
    meta = _CACHE_STATE["ds_meta"].get((reg_u, dly_i, ds_l))
    if meta is None:
        return None
    out = dict(meta)
    dc = _CACHE_STATE["ds_latest_created"].get((reg_u, dly_i, ds_l))
    if dc:
        out["latest_date_created"] = dc
    return out


def compute_catalog_value_multiplier(
    region: str,
    delay: int,
    dataset_id: str,
    expr: str = "",
    *,
    min_mult: float = 0.80,
    max_mult: float = 1.35,
    exempt_usa_d0_penalty: bool = False,
) -> float:
    _load_caches()
    reg_u = str(region or "USA").strip().upper()
    dly_i = int(delay if delay is not None else 1)
    ds_l = str(dataset_id or "").strip().lower()
    if _is_univ_dataset(ds_l):
        return float(min_mult)

    meta = _CACHE_STATE["ds_meta"].get((reg_u, dly_i, ds_l))
    if meta is None:
        return 1.0

    vs = float(meta.get("value_score") or 0.0)
    apf = float(meta.get("alphas_per_field") or 0.0)
    mult = 1.0
    if vs >= 4.0 and apf < 10.0:
        mult += 0.22 + min(0.10, (vs - 4.0) * 0.03)
    elif vs >= 4.0:
        mult += 0.14
    elif vs >= 3.0 and apf < 25.0:
        mult += 0.08
    elif vs <= 2.0 and apf > 50.0:
        if not (exempt_usa_d0_penalty and reg_u == "USA" and dly_i == 0):
            mult -= 0.18
    elif vs <= 2.0 and apf > 20.0:
        if not (exempt_usa_d0_penalty and reg_u == "USA" and dly_i == 0):
            mult -= 0.08

    if bool(meta.get("underutilized")):
        mult += 0.06

    dc = _CACHE_STATE["ds_latest_created"].get((reg_u, dly_i, ds_l), "")
    if dc:
        days_ago = _parse_iso_days_ago(dc)
        if days_ago is not None:
            if days_ago <= 180.0:
                mult += 0.10
            elif days_ago <= 365.0:
                mult += 0.06
            elif days_ago <= 540.0:
                mult += 0.03

    return round(max(float(min_mult), min(float(max_mult), mult)), 4)


def get_high_value_blue_ocean_datasets(
    region: str,
    delay: int,
    *,
    min_vs: float = 4.0,
    max_apf: float = 10.0,
    limit: int = 30,
) -> list[dict[str, Any]]:
    _load_caches()
    reg_u = str(region or "USA").strip().upper()
    dly_i = int(delay if delay is not None else 1)
    hits: list[dict[str, Any]] = []
    for (r, d, ds_l), meta in _CACHE_STATE["ds_meta"].items():
        if r != reg_u or d != dly_i or _is_univ_dataset(ds_l):
            continue
        if float(meta.get("value_score") or 0.0) >= float(min_vs) and float(meta.get("alphas_per_field") or 0.0) < float(max_apf):
            row = dict(meta)
            dc = _CACHE_STATE["ds_latest_created"].get((r, d, ds_l))
            if dc:
                row["latest_date_created"] = dc
            hits.append(row)
    hits.sort(key=lambda x: (-float(x.get("value_score") or 0.0), float(x.get("alphas_per_field") or 0.0), str(x.get("id") or "")))
    return hits[:max(1, int(limit))]


_OSMOSIS_CACHE: dict[str, Any] = {"mtime_ns": -1, "boost_scopes": {}}
_OSMOSIS_PLAN_PATH = _ROOT / "data_persistence" / "osmosis_allocation_plan.json"


def get_osmosis_scope_boost(region: str, delay: int, *, boost_mult: float = 1.45) -> float:
    m_ns = _OSMOSIS_PLAN_PATH.stat().st_mtime_ns if _OSMOSIS_PLAN_PATH.is_file() else -2
    if m_ns != _OSMOSIS_CACHE["mtime_ns"]:
        boosts: dict[str, float] = {}
        if _OSMOSIS_PLAN_PATH.is_file():
            try:
                plan = json.loads(_OSMOSIS_PLAN_PATH.read_text(encoding="utf-8"))
                if isinstance(plan, dict):
                    elig = int(plan.get("eligible_scope_count") or 0)
                    req = int(plan.get("required_scopes") or 3)
                    scopes = plan.get("scopes") if isinstance(plan.get("scopes"), dict) else {}
                    if elig < req:
                        eur = scopes.get("EUR_D1") if isinstance(scopes.get("EUR_D1"), dict) else {}
                        if int(eur.get("gap_ic_clean") or 0) > 0:
                            boosts["EUR_D1"] = float(boost_mult)
                        gbr = scopes.get("GBR_D1") if isinstance(scopes.get("GBR_D1"), dict) else {}
                        if int(gbr.get("gap_ic_clean") or 0) > 0 and "EUR_D1" not in boosts:
                            boosts["GBR_D1"] = min(float(boost_mult), 1.30)
            except Exception as exc:
                _logger.debug("osmosis scope boost load skipped: %s", exc)
        _OSMOSIS_CACHE["mtime_ns"] = m_ns
        _OSMOSIS_CACHE["boost_scopes"] = boosts
    reg_u = str(region or "USA").strip().upper()
    dly_i = int(delay if delay is not None else 1)
    return float(_OSMOSIS_CACHE["boost_scopes"].get(f"{reg_u}_D{dly_i}", 1.0))
