"""Standalone High-Throughput Multi-Simulation WorldQuant BRAIN Alpha Miner.

Closed-loop workflow:
  1. Generate & batch-simulate via Multi-Simulation API using experience-guided
     TwoStageAlphaFunnel (learns from past PASSED / REJECTED / SUBMIT_FAILED).
  2. Three-way verdict per simulated alpha (no pre-filtering on self-correlation):
       - PASSED -> Saved to AlphaVault (app list) and staged in daily Pending pool
         waiting for end-of-day (22:00 Taipei) submission.
       - NEAR_MISS -> Promoted for Stage 2 fine-tuning (sign-flip, neut/decay/trunc, smoothing).
       - REJECTED -> Recorded in funnel_reference_db with explicit reason.
  3. End-of-day flush (`flush_daily_candidates`):
       - Submits highest-scoring pending alphas.
       - If submission fails (including self-correlation), records SUBMIT_FAILED + reason
         in funnel_reference_db and removes the alpha from AlphaVault (app list).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import sqlite3
import sys
import threading
import time
from quant_core.db import managed_connection
from quant_core.multiple_testing import stepwise_cauchy_fwer
from quant_core.settings import get_bool_env, get_float_env, get_int_env, is_auto_submit_enabled
from worldquant_brain.auth_standby_fsm import (
    compute_rate_limit_backoff as _asf_compute_backoff,
    evaluate_auth_standby as _asf_eval_standby,
)
from worldquant_brain.dispatch_scheduler import compute_scope_dispatch_weights as _ds_compute_weights, extract_osmosis_gaps as _ds_extract_osmosis_gaps
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_logger = logging.getLogger("HeadlessBrainMiner")

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception as _exc:
            _logger.debug('Suppressed non-fatal exception: %s', _exc)
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from quant_core.settings import load_quant_dotenv
    load_quant_dotenv(BASE_DIR, override=False)
except ImportError as _dotenv_exc:
    _logger.debug("quant_core.settings.load_quant_dotenv skipped: %s", _dotenv_exc)

from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.auth_session import next_est_midnight_plus_5m
from worldquant_brain.brain_client import AuthDailyLimitError, BrainClient, _parse_utc_iso, next_utc_midnight_plus_5m
from worldquant_brain.multi_sim_client import (
    apply_consultant_quick_mode,
    fetch_available_datasets,
    fetch_dataset_fields,
    is_consultant_mode,
    is_non_numeric_metadata_field,
    simulate_multi_alpha,
)
from worldquant_brain.local_cs_screener import LocalCrossSectionalScreener, is_price_volume_only
from worldquant_brain.shared_constants import (
    normalize_margin_ratio,
    normalize_turnover_ratio,
    passes_archive_backfill_row,
)
from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel, classify_verdict

_logger = logging.getLogger("HeadlessBrainMiner")

DEFAULT_DATASETS: tuple[str, ...] = (
    "univ1",
    "model16",
    "socialmedia8",
    "model51",
    "news18",
    "socialmedia12",
    "option9",
    "fundamental2",
    "pv13",
    "news12",
    "option8",
    "analyst4",
    "fundamental6",
)


_FULL_CATALOG_CRAWL_SPAWNED: bool = False
_FULL_CATALOG_CRAWL_LOCK = threading.Lock()


def _catalog_needs_full_fields_crawl(cat_path: Path, max_age_days: float = 7.0) -> bool:
    """Return True if catalog is missing, older than max_age_days, lacks all_fields_by_region, or is truncated/missing D0."""
    if not cat_path.exists():
        return True
    try:
        age_sec = time.time() - cat_path.stat().st_mtime
        if age_sec > float(max_age_days) * 86400.0:
            return True
    except OSError:
        return True
    try:
        import gzip as _gz_chk
        import json as _js_chk

        with _gz_chk.open(cat_path, "rt", encoding="utf-8") as _fh_chk:
            _raw_chk = _js_chk.load(_fh_chk)
        if not isinstance(_raw_chk, dict):
            return True
        _cc = _raw_chk.get("crawl_completeness")
        if isinstance(_cc, dict) and (not bool(_cc.get("complete"))):
            return True
        _afr = _raw_chk.get("all_fields_by_region")
        if not (isinstance(_afr, dict) and len(_afr) > 0):
            return True
        _regs_meta = _raw_chk.get("regions")
        if isinstance(_regs_meta, dict) and len(_regs_meta) > 0:
            _afr_d = _raw_chk.get("all_fields_by_region_delay")
            if not (isinstance(_afr_d, dict) and len(_afr_d) > 0):
                return True
            for _rk, _rv in _regs_meta.items():
                if not isinstance(_rv, dict):
                    continue
                _dlys = _rv.get("delays") if isinstance(_rv.get("delays"), dict) else {}
                for _dk, _dv in _dlys.items():
                    _ds_list = _dv.get("datasets") if isinstance(_dv, dict) else None
                    if not isinstance(_ds_list, list) or not _ds_list:
                        continue
                    _scope_e = _afr_d.get(f"{_rk}|D{_dk}")
                    if not isinstance(_scope_e, dict):
                        return True
                    _exp_fc = sum(int(_d.get("fieldCount") or 0) for _d in _ds_list if isinstance(_d, dict))
                    _got_fc = len(_scope_e.get("fields") or [])
                    if _exp_fc > 0 and _got_fc < int(_exp_fc * 0.90):
                        return True
        return False
    except Exception:
        return True


_LIVE_CATALOG_MEM_CACHE: dict[str, tuple[tuple[int, int], dict[str, list[str]]]] = {}
_FULL_CATALOG_MEM_CACHE: dict[str, tuple[tuple[int, int], dict[str, dict[str, list[str]]]]] = {}


def _maybe_spawn_full_catalog_crawl(root_dir: Path | None = None) -> bool:
    """Spawn scripts/crawl_brain_full_authenticated_catalog.py detached once per process when catalog is stale."""
    global _FULL_CATALOG_CRAWL_SPAWNED
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    if str(os.getenv("BRAIN_AUTO_CRAWL_CATALOG", "1")).strip().lower() in ("0", "false", "no", "off"):
        return False
    base_dir = Path(root_dir) if root_dir is not None else BASE_DIR
    live_cat_p = resolve_region_fields_cache_path().parent / "brain_live_catalog_full.json.gz"
    try:
        if live_cat_p.is_file() and (time.time() - live_cat_p.stat().st_mtime) < 7.0 * 86400.0 and live_cat_p.stat().st_size > 100000:
            return False
    except OSError as _lc_stat_exc:
        _logger.debug("live catalog stat check skipped: %s", _lc_stat_exc)
    crawler = base_dir / "scripts" / "crawl_brain_full_authenticated_catalog.py"
    if not crawler.exists():
        return False
    cat_path = base_dir / "data" / "brain_full_authenticated_catalog.json.gz"
    try:
        if cat_path.is_file() and (time.time() - cat_path.stat().st_mtime) < 7.0 * 86400.0 and cat_path.stat().st_size > 1_000_000:
            return False
    except OSError as _fc_stat_exc:
        _logger.debug("full catalog stat check skipped: %s", _fc_stat_exc)
    if not _catalog_needs_full_fields_crawl(cat_path):
        return False
    with _FULL_CATALOG_CRAWL_LOCK:
        if _FULL_CATALOG_CRAWL_SPAWNED:
            return False
        _FULL_CATALOG_CRAWL_SPAWNED = True
    try:
        import subprocess as _subp

        runtime_dir = Path(os.getenv("QUANT_LOCAL_RUNTIME_DIR") or (r"C:\quant_envs\runtime" if os.name == "nt" else str(base_dir / "data")))
        runtime_dir.mkdir(parents=True, exist_ok=True)
        with open(runtime_dir / "catalog_crawl.log", "a", encoding="utf-8") as log_f:
            kw: dict[str, Any] = {
                "cwd": str(base_dir),
                "stdout": log_f,
                "stderr": _subp.STDOUT,
                "close_fds": True,
            }
            if os.name == "nt":
                kw["creationflags"] = getattr(_subp, "DETACHED_PROCESS", 0x00000008) | getattr(_subp, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            else:
                kw["start_new_session"] = True
            _subp.Popen([sys.executable, "-B", str(crawler)], **kw)
        _logger.info("[P551_AUTO_CRAWL] Spawned detached full /data-fields crawler -> %s", runtime_dir / "catalog_crawl.log")
        return True
    except Exception as _sp_exc:
        _logger.debug("[P551_AUTO_CRAWL] Spawn skipped: %s", _sp_exc)
        return False


def hydrate_region_datasets_from_catalog(region_code: str, delay: int | None = None) -> dict[str, list[str]]:
    """Build offline region datasets->fields mapping strictly from region-verified catalogs + universal PV."""
    hydrated: dict[str, list[str]] = {
        "pv1": ["close", "open", "high", "low", "volume", "vwap", "returns", "cap", "adv20", "sharesout"],
    }
    hydrated_sets: dict[str, set[str]] = {k: set(v) for k, v in hydrated.items()}
    reg_u = str(region_code or "USA").strip().upper() or "USA"
    import gzip as _gz
    import json as _js

    _d_int: int | None = None
    if delay is not None and not isinstance(delay, bool):
        try:
            _d_int = int(delay)
        except (TypeError, ValueError):
            _d_int = None
    live_cat_path = resolve_region_fields_cache_path().parent / "brain_live_catalog_full.json.gz"
    if _d_int != 0 and live_cat_path.exists():
        try:
            _lst = live_cat_path.stat()
            _lsig = (int(_lst.st_size), int(_lst.st_mtime_ns))
            _lk = str(live_cat_path.resolve())
            _lhit = _LIVE_CATALOG_MEM_CACHE.get(_lk)
            if _lhit is None or _lhit[0] != _lsig:
                with _gz.open(live_cat_path, "rt", encoding="utf-8") as _lfh:
                    _lcat = _js.load(_lfh)
                _parsed_live: dict[str, dict[str, list[str]]] = {}
                _parsed_live_sets: dict[str, dict[str, set[str]]] = {}
                _fbd = _lcat.get("fields_by_dataset") or {}
                if isinstance(_fbd, dict):
                    for _ds_k, _items in _fbd.items():
                        _ds_s = str(_ds_k)
                        for _it in (_items if isinstance(_items, list) else []):
                            if not isinstance(_it, dict):
                                continue
                            _ir = str(_it.get("region") or "").strip().upper()
                            if not _ir:
                                continue
                            _fid = str(_it.get("id") or "").strip()
                            if not _fid or is_non_numeric_metadata_field(_fid):
                                continue
                            if str(_it.get("type") or "").upper() == "VECTOR":
                                _fid = f"VEC:{_fid}"
                            _rm_s = _parsed_live_sets.setdefault(_ir, {})
                            _fs = _rm_s.setdefault(_ds_s, set())
                            if _fid not in _fs:
                                _fs.add(_fid)
                                _parsed_live.setdefault(_ir, {}).setdefault(_ds_s, []).append(_fid)
                _LIVE_CATALOG_MEM_CACHE[_lk] = (_lsig, _parsed_live)
                _lhit = _LIVE_CATALOG_MEM_CACHE[_lk]
            for _ds_k, _fl in (_lhit[1].get(reg_u) or {}).items():
                _ds_s = str(_ds_k)
                _tgt = hydrated.setdefault(_ds_s, [])
                _ts = hydrated_sets.setdefault(_ds_s, set(_tgt))
                for _fid in _fl:
                    if _fid not in _ts:
                        _ts.add(_fid)
                        _tgt.append(_fid)
        except Exception as _lcat_exc:
            _logger.debug("Live catalog hydration skipped for %s: %s", reg_u, _lcat_exc)
    _maybe_spawn_full_catalog_crawl(BASE_DIR)
    cat_path = BASE_DIR / "data" / "brain_full_authenticated_catalog.json.gz"
    if cat_path.exists():
        try:
            _fst = cat_path.stat()
            _fsig = (int(_fst.st_size), int(_fst.st_mtime_ns))
            _fk = str(cat_path.resolve())
            _fhit = _FULL_CATALOG_MEM_CACHE.get(_fk)
            if _fhit is None or _fhit[0] != _fsig:
                with _gz.open(cat_path, "rt", encoding="utf-8") as _fh:
                    cat = _js.load(_fh)
                _parsed_full: dict[str, dict[str, list[str]]] = {}
                _parsed_full_sets: dict[str, dict[str, set[str]]] = {}

                def _ingest_full_items(_bucket: str, _items: Any) -> None:
                    if not isinstance(_items, list):
                        return
                    _bm = _parsed_full.setdefault(_bucket, {})
                    _bms = _parsed_full_sets.setdefault(_bucket, {})
                    for _it in _items:
                        if not isinstance(_it, dict):
                            continue
                        _dsk = str(_it.get("dataset") or "").strip()
                        _fid = str(_it.get("id") or "").strip()
                        if not _dsk or not _fid or is_non_numeric_metadata_field(_fid):
                            continue
                        if str(_it.get("type") or "").upper() not in ("", "MATRIX", "VECTOR"):
                            continue
                        _cov_r = _it.get("coverage")
                        if _cov_r is not None:
                            try:
                                if float(_cov_r) <= 0.05:
                                    continue
                            except (TypeError, ValueError):
                                continue
                        if str(_it.get("type") or "").upper() == "VECTOR":
                            _fid = f"VEC:{_fid}"
                        _fs = _bms.setdefault(_dsk, set())
                        if _fid not in _fs:
                            _fs.add(_fid)
                            _bm.setdefault(_dsk, []).append(_fid)

                for _rk_d, _rv_d in (cat.get("all_fields_by_region_delay") or {}).items():
                    if isinstance(_rv_d, dict):
                        _ingest_full_items(str(_rk_d).upper(), _rv_d.get("fields", []))
                for _rk_r, _rv_r in (cat.get("all_fields_by_region") or {}).items():
                    if isinstance(_rv_r, dict):
                        _ingest_full_items(f"{str(_rk_r).upper()}|LEGACY", _rv_r.get("fields", []))
                for _rk_u, _rv_u in (cat.get("unused_zero_alpha_fields_sample") or {}).items():
                    _smp = _rv_u.get("sample", _rv_u) if isinstance(_rv_u, dict) else _rv_u
                    _ingest_full_items(f"{str(_rk_u).upper()}|UZ", _smp)
                _FULL_CATALOG_MEM_CACHE[_fk] = (_fsig, _parsed_full)
                _fhit = _FULL_CATALOG_MEM_CACHE[_fk]
            _pf = _fhit[1]
            if _d_int is not None:
                _primary = _pf.get(f"{reg_u}|D{_d_int}") or ({} if _d_int == 0 else (_pf.get(f"{reg_u}|LEGACY") or {}))
            else:
                _primary = _pf.get(f"{reg_u}|D1") or (_pf.get(f"{reg_u}|LEGACY") or {})
            for _ds_k, _fl in _primary.items():
                _ds_s = str(_ds_k)
                _tgt = hydrated.setdefault(_ds_s, [])
                _ts = hydrated_sets.setdefault(_ds_s, set(_tgt))
                for _fid in _fl:
                    if _fid not in _ts:
                        _ts.add(_fid)
                        _tgt.append(_fid)
            if delay is None or int(delay) != 0:
                for _ds_k, _fl in (_pf.get(f"{reg_u}|UZ") or {}).items():
                    _ds_s = str(_ds_k)
                    _tgt = hydrated.setdefault(_ds_s, [])
                    _ts = hydrated_sets.setdefault(_ds_s, set(_tgt))
                    _front: list[str] = []
                    for _fid in _fl:
                        if _fid not in _ts:
                            _ts.add(_fid)
                            _front.append(_fid)
                    if _front:
                        hydrated[_ds_s] = _front + _tgt
        except Exception as _cat_exc:
            _logger.debug("Catalog region hydration skipped for %s: %s", reg_u, _cat_exc)
    return hydrated



def _backfill_archived_elites_into_pending(
    vault_db_path: str | Path | None,
    *,
    max_promote: int = 12,
    min_eligible_pending: int = 3,
) -> int:
    """P368_ARCHIVE_ELITE_BACKFILL: Promote qualified unsubmitted FULL archive elites into PENDING when eligible PENDING < min_eligible_pending."""
    if not vault_db_path:
        return 0
    db_p = Path(vault_db_path)
    if not db_p.is_file():
        return 0
    import json as _p370_json
    import sqlite3 as _sq
    _p370_m = "P370_FIX_JSON_IMPORT_BACKFILL"
    _ = _p370_m
    promoted = 0
    conn = None
    try:
        conn = _sq.connect(str(db_p), timeout=8.0)
        tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "qualified_alpha_archive" not in tbls or "brain_candidate_pool" not in tbls:
            return 0
        q_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()}
        b_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()}
        if "alpha_id" not in q_cols or "alpha_id" not in b_cols:
            return 0
        elig_row = conn.execute(
            "SELECT COUNT(*) FROM brain_candidate_pool "
            "WHERE UPPER(COALESCE(status, '')) = 'PENDING' AND COALESCE(sharpe, 0) >= 1.58 AND COALESCE(fitness, 0) >= 1.0"
        ).fetchone()
        if elig_row and int(elig_row[0] or 0) >= max(1, int(min_eligible_pending)):
            return 0
        blocked_ids = {
            str(r[0])
            for r in conn.execute(
                "SELECT alpha_id FROM brain_candidate_pool "
                "WHERE UPPER(COALESCE(status, '')) IN ('SUBMITTED', 'FAILED_CORR', 'FAILED_CHECKS', 'FAILED_SUBMIT', 'REJECTED', 'DELETED', 'PENDING')"
            ).fetchall()
            if r and r[0]
        }
        if "brain_daily_submissions" in tbls:
            for r in conn.execute("SELECT alpha_id FROM brain_daily_submissions").fetchall():
                if r and r[0]:
                    blocked_ids.add(str(r[0]))
        sel_cols = [
            "alpha_id",
            "expression" if "expression" in q_cols else "'' AS expression",
            "sharpe" if "sharpe" in q_cols else "0.0 AS sharpe",
            "fitness" if "fitness" in q_cols else "0.0 AS fitness",
            "turnover" if "turnover" in q_cols else "0.0 AS turnover",
            "margin" if "margin" in q_cols else "0.0 AS margin",
            "settings_json" if "settings_json" in q_cols else "'' AS settings_json",
            "submit_status" if "submit_status" in q_cols else "'' AS submit_status",
            "archived_at" if "archived_at" in q_cols else "'' AS archived_at",
        ]
        where_st = "UPPER(COALESCE(submit_status, '')) IN ('ARCHIVED', 'CONSULTANT_RESERVE')" if "submit_status" in q_cols else "1=1"
        order_expr = "CASE WHEN COALESCE(archived_at, '') >= date('now', '-6 days') THEN 0 ELSE 1 END, COALESCE(sharpe, 0) DESC, COALESCE(fitness, 0) DESC" if "archived_at" in q_cols else "COALESCE(sharpe, 0) DESC, COALESCE(fitness, 0) DESC"
        fresh_guard = "AND datetime(COALESCE(archived_at, datetime('now'))) >= datetime('now', '-6 days') " if "archived_at" in q_cols else ""
        q_rows = conn.execute(
            f"SELECT {', '.join(sel_cols)} FROM qualified_alpha_archive "
            f"WHERE {where_st} {fresh_guard}AND COALESCE(sharpe, 0) >= 1.58 AND COALESCE(fitness, 0) >= 1.0 "
            f"  AND COALESCE(turnover, 0) >= 0.01 AND COALESCE(turnover, 0) <= 0.70 "
            f"ORDER BY {order_expr} LIMIT 120"
        ).fetchall()
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            from zoneinfo import ZoneInfo as _ZI
            today_str = datetime.now(_ZI("America/New_York")).strftime("%Y-%m-%d")
        except Exception:
            today_str = datetime.now(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")
        blue_regs = {"EUR", "IND", "GBR", "ASI", "GLB", "JPN", "CHN", "DEU"}
        cands = []
        for row in q_rows:
            aid = str(row[0] or "").strip()
            if not aid or aid in blocked_ids:
                continue
            sett_raw = str(row[6] or "").strip()
            sh = float(row[2] or 0.0)
            fit = float(row[3] or 0.0)
            ok_row, reg, _sett = passes_archive_backfill_row(sh, fit, row[4], sett_raw)
            if not ok_row:
                continue
            is_recent = 1 if str(row[8] or "")[:10] >= (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d") else 0
            is_blue = 1 if reg in blue_regs else 0
            cands.append((is_recent, is_blue, sh, fit, reg, aid, row, sett_raw))
        cands.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
        for _, _, sh, fit, reg, aid, row, sett_raw in cands:
            if promoted >= max(1, int(max_promote)):
                break
            val_map = {
                "alpha_id": aid,
                "expression": str(row[1] or ""),
                "sharpe": sh,
                "fitness": fit,
                "turnover": float(row[4] or 0.0),
                "margin": float(row[5] or 0.0),
                "status": "PENDING",
                "region": reg,
                "settings_json": sett_raw,
                "score": round(sh * 0.6 + fit * 0.4, 4),
                "candidate_date": today_str,
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            cols_ins = [k for k in val_map.keys() if k in b_cols]
            placeholders = ", ".join("?" for _ in cols_ins)
            upd_cols = [k for k in cols_ins if k != "alpha_id"]
            upd_sql = ", ".join(f"{k} = excluded.{k}" for k in upd_cols)
            conn.execute(
                f"INSERT INTO brain_candidate_pool ({', '.join(cols_ins)}) VALUES ({placeholders}) "
                f"ON CONFLICT(alpha_id) DO UPDATE SET {upd_sql}",
                [val_map[k] for k in cols_ins],
            )
            blocked_ids.add(aid)
            promoted += 1
        if promoted > 0:
            conn.commit()
    except Exception as _exc:
        _logger.debug("P368 archive backfill skipped: %s", _exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at miner_service.py:278: %s", type(_silent_exc).__name__, _silent_exc)
    return promoted


def _is_rate_or_auth_cooldown(text: str) -> bool:
    low = (text or "").lower()
    return "429" in low or "rate limit" in low or "rate_limit" in low or "rate_limited" in low or "too many requests" in low or "captcha" in low or "authentication" in low


def _extract_daily_sim_remaining(text: str) -> int | None:
    m = re.search(r"(\d+)\s+simulations?\s+away\s+from\s+breaching\s+the\s+daily\s+simulation\s+limit", str(text or ""), re.IGNORECASE)
    return int(m.group(1)) if m else None


def _next_est_sim_reset_utc_iso() -> str:
    """Return next 00:05 America/New_York (EST/EDT) reset timestamp as UTC ISO string."""
    from datetime import datetime, timedelta, timezone

    try:
        from zoneinfo import ZoneInfo

        ny_tz = ZoneInfo("America/New_York")
    except Exception:
        ny_tz = timezone(timedelta(hours=-5))
    now_ny = datetime.now(timezone.utc).astimezone(ny_tz)
    next_reset_ny = (now_ny + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return next_reset_ny.astimezone(timezone.utc).isoformat()


def compute_rate_limit_backoff_sec(
    consecutive_429_batches: int,
    *,
    base_sec: float = 60.0,
    max_sec: float = 900.0,
    concurrent_limit: bool = False,
) -> float:
    """Exponential backoff (25s->120s for concurrent slot busy, 60s->900s for auth/API 429 throttles)."""
    streak = max(1, int(consecutive_429_batches))
    if concurrent_limit:
        return float(min(120.0, 25.0 * (2 ** min(2, streak - 1))))
    return float(min(float(max_sec), float(base_sec) * (2 ** (streak - 1))))


def update_aimd_concurrency(
    current_cap: int,
    clean_streak: int,
    *,
    hit_rate_limit: bool,
    max_cap: int = 10,
) -> tuple[int, int]:
    """Real AIMD concurrency control: -1 on 429, +1 after 2 clean batches up to max_cap (10x10)."""
    upper = max(1, min(10, int(max_cap)))
    cur = max(1, min(upper, int(current_cap)))
    if hit_rate_limit:
        return max(2 if upper >= 4 else 1, cur - 1), 0
    streak = max(0, int(clean_streak)) + 1
    if streak >= 2:
        return min(upper, cur + 1), 0
    return cur, streak


def apply_stepwise_cauchy_fwer_gate(
    results: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    n_obs: int = 1260,
) -> list[dict[str, Any]]:
    """Apply Stepwise Cauchy Combination FWER control (quant_core.multiple_testing) to simulation results."""
    out: list[dict[str, Any]] = [dict(r) for r in results]
    indexed_pvals: list[tuple[int, float]] = []
    scale = math.sqrt(max(1.0, float(n_obs)) / 252.0) / math.sqrt(2.0)
    for idx, r in enumerate(out):
        if not r.get("success") or r.get("sharpe") is None or isinstance(r.get("sharpe"), bool):
            continue
        try:
            sh = abs(float(r["sharpe"]))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(sh):
            continue
        z = sh * scale
        pval = max(1e-15, min(1.0 - 1e-3, 0.5 * math.erfc(z)))
        indexed_pvals.append((idx, pval))
    if not indexed_pvals:
        return out
    accepted_local = set(stepwise_cauchy_fwer([p for _, p in indexed_pvals], alpha=alpha))
    for local_i, (orig_i, pval) in enumerate(indexed_pvals):
        out[orig_i]["fwer_pvalue"] = round(pval, 8)
        out[orig_i]["fwer_passed"] = local_i in accepted_local
    return out


def _load_blocked_region_skeletons(vault_db_path: str | Path) -> set[tuple[str, str]]:
    '''Load (region, canonical_skeleton) pairs that already SUBMITTED or FAILED_CORR.'''
    import json as _j
    from worldquant_brain.canonical_ast import parse_fastexpr

    blocked: set[tuple[str, str]] = set()
    _sk_mem: dict[str, str] = {}
    db_s = str(vault_db_path)
    if db_s == ":memory:" or not Path(db_s).exists():
        return blocked
    try:
        with managed_connection(db_s, timeout=5.0, readonly=True) as conn:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "funnel_reference_db" in tbls:
                for expr, skel, sjson in conn.execute(
                    "SELECT expression, skeleton, settings_json FROM funnel_reference_db "
                    "WHERE outcome IN ('SUBMITTED', 'FAILED_CORR', 'SUBMIT_FAILED') "
                    "ORDER BY rowid DESC LIMIT 1500"
                ).fetchall():
                    reg = "USA"
                    try:
                        reg = str((_j.loads(sjson or "{}") or {}).get("region") or "USA").strip().upper() or "USA"
                    except Exception:
                        reg = "USA"
                    sk = str(skel or "").strip()
                    if not sk and expr:
                        e_key = str(expr).strip()
                        sk = _sk_mem.get(e_key, "")
                        if not sk:
                            try:
                                sk = parse_fastexpr(e_key).structural_expression
                            except Exception:
                                sk = e_key
                            _sk_mem[e_key] = sk
                    if sk:
                        blocked.add((reg, sk))
            if "brain_candidate_pool" in tbls:
                has_q = "qualified_alpha_archive" in tbls
                has_a = "alphas" in tbls
                joins = []
                reg_parts = []
                sett_parts = []
                if has_q:
                    joins.append("LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id")
                    sett_parts.append("q.settings_json")
                if has_a:
                    joins.append("LEFT JOIN alphas a ON COALESCE(a.brain_alpha_id, a.alpha_id) = p.alpha_id")
                    reg_parts.append("a.region")
                reg_sql = f"COALESCE({', '.join(reg_parts)}, '')" if reg_parts else "''"
                sett_sql = f"COALESCE({', '.join(sett_parts)}, '')" if sett_parts else "''"
                pool_rows = conn.execute(
                    f"SELECT p.expression, {reg_sql}, {sett_sql} FROM brain_candidate_pool p {' '.join(joins)} "
                    "WHERE UPPER(p.status) IN ('SUBMITTED', 'FAILED_CORR') "
                    "ORDER BY p.rowid DESC LIMIT 600"
                ).fetchall()
                for expr, a_reg, sjson in pool_rows:
                    if expr:
                        reg = str(a_reg or "").strip().upper()
                        if not reg and sjson:
                            try:
                                reg = str((_j.loads(sjson) or {}).get("region") or "").strip().upper()
                            except Exception:
                                reg = ""
                        if not reg:
                            reg = "ANY"
                        e_key = str(expr).strip()
                        sk_parsed = _sk_mem.get(e_key)
                        if sk_parsed is None:
                            try:
                                sk_parsed = parse_fastexpr(e_key).structural_expression
                            except Exception as _sk_exc:
                                _logger.debug("Failed parsing skeleton for blocked pool row: %s", _sk_exc)
                                sk_parsed = ""
                            _sk_mem[e_key] = sk_parsed
                        if sk_parsed:
                            blocked.add((reg, sk_parsed))
    except Exception as _blk_exc:
        _logger.debug("Blocked region skeletons load skipped: %s", _blk_exc)
    return blocked


def dedup_and_filter_dispatch_batch(
    batch: Sequence[Mapping[str, Any]],
    *,
    seen_exact_keys: set[tuple[Any, ...]],
    blocked_region_skeletons: set[tuple[str, str]],
    recent_canon_window: dict[tuple[str, str, str], float] | None = None,
    canon_cooldown_sec: float = 1800.0,
    corr_immune: Any = None,
    quarantined_fields: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    '''P110+P245 Unified Pre-Dispatch Gate: drop nested turnover wrappers, quarantined fields, short-window canon repeats, exact duplicates, and same-region CORR clones.'''
    from worldquant_brain.canonical_ast import parse_fastexpr
    from worldquant_brain.corr_immune import core_signal_signature, extract_data_fields
    from worldquant_brain.fastexpr_linter import has_nested_turnover_wrapper
    from worldquant_brain.throughput_and_prescreen import PreFlightAlphaScreener, get_feedback_circuit_breaker

    _p312_cb = get_feedback_circuit_breaker()
    _q_fields = set(quarantined_fields or ())
    if not _q_fields and corr_immune is not None and getattr(corr_immune, "db_path", None):
        try:
            with managed_connection(str(corr_immune.db_path), timeout=2.0) as _qconn:
                _qt = {r[0] for r in _qconn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "afv2_quarantine" in _qt:
                    for _qr in _qconn.execute("SELECT field_name FROM afv2_quarantine WHERE field_name IS NOT NULL").fetchall():
                        _raw_qf = str(_qr[0] or "").strip()
                        if _raw_qf.startswith("fld:"):
                            _parts = _raw_qf.split(":", 2)
                            if len(_parts) == 3 and _parts[2]:
                                _q_fields.add((_parts[1].upper(), _parts[2].lower()))
                        elif _raw_qf and ":" not in _raw_qf:
                            _q_fields.add(("ALL", _raw_qf.lower()))
        except Exception as _q_load_exc:
            _logger.debug("Quarantined fields load skipped: %s", _q_load_exc)
    kept: list[dict[str, Any]] = []
    dropped = 0
    now_wall = time.time()
    seen_region_mode_skeletons: set[tuple[str, str, str]] = set()
    seen_region_core_counts: dict[tuple[str, str, str], int] = {}
    for item in batch:
        if not isinstance(item, Mapping):
            continue
        expr = str(item.get("expression") or "").strip()
        if not expr or has_nested_turnover_wrapper(expr):
            dropped += 1
            continue
        if re.search(r"\bts_(?!regression\b)[a-z0-9_]+\([^;]+,\s*(?:[1-9]\d{3,}|[6-9]\d\d)\s*(?:,|\))", expr, re.I):
            dropped += 1
            continue
        _pf_ok, _, _ = PreFlightAlphaScreener.check_expression(expr, require_power_pool=False)
        if not _pf_ok:
            dropped += 1
            continue
        sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
        reg = str(sett.get("region") or "USA").strip().upper() or "USA"
        if _q_fields:
            _expr_flds = {f.lower() for f in extract_data_fields(expr)}
            if any((reg, ef) in _q_fields or ("ALL", ef) in _q_fields for ef in _expr_flds):
                dropped += 1
                continue
        univ = str(sett.get("universe") or "TOP3000").strip().upper() or "TOP3000"
        dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
        neut = str(sett.get("neutralization") or "SUBINDUSTRY").strip().upper() or "SUBINDUSTRY"
        dec = int(sett.get("decay") if sett.get("decay") is not None else 4)
        mode = str(sett.get("simulationMode") or "FULL").strip().upper() or "FULL"
        try:
            ast_obj = parse_fastexpr(expr)
            canon_expr = ast_obj.canonical_expression
            skel = ast_obj.structural_expression
        except Exception:
            canon_expr = " ".join(expr.split())
            skel = canon_expr

        exact_key = (canon_expr, reg, univ, dly, neut, dec, mode)
        legacy_key = (canon_expr, reg, univ, dly, neut, mode)
        if exact_key in seen_exact_keys or legacy_key in seen_exact_keys:
            dropped += 1
            continue

        stage_u = str(item.get("stage") or "STAGE1").strip().upper()
        canon_win_key = (canon_expr, reg, mode)
        if recent_canon_window is not None and stage_u not in ("AI_TUNED_RESCUE", "AI_TUNED_QUICK"):
            prev_ts = recent_canon_window.get(canon_win_key)
            if prev_ts is not None and (now_wall - prev_ts) < max(0.0, float(canon_cooldown_sec)):
                dropped += 1
                continue

        is_rescue = stage_u in ("STAGE2_FULL_PROMOTE", "NEAR_MISS_RESCUE", "AI_TUNED_RESCUE", "AI_TUNED_QUICK", "KB_EV_PRIORITY_QUEUE") or bool(item.get("job_id"))
        if not is_rescue:
            _item_ds = str(item.get("dataset_id") or "").strip()
            if _item_ds:
                _cb_blocked, _ = _p312_cb.is_blocked(reg, _item_ds)
                if _cb_blocked:
                    dropped += 1
                    continue
        if corr_immune is not None:
            _ci_blocked, _ = corr_immune.should_block_candidate(
                reg,
                expr,
                is_rescue=is_rescue,
                neutralization=neut,
            )
            if _ci_blocked:
                dropped += 1
                continue
        if (not is_rescue) and skel:
            if (reg, skel) in blocked_region_skeletons or ("ANY", skel) in blocked_region_skeletons or (reg, skel, mode) in seen_region_mode_skeletons:
                dropped += 1
                continue
            seen_region_mode_skeletons.add((reg, skel, mode))
        csig = core_signal_signature(expr)
        if csig:
            _core_k = (reg, csig, mode)
            if seen_region_core_counts.get(_core_k, 0) >= 2:
                dropped += 1
                continue
            seen_region_core_counts[_core_k] = seen_region_core_counts.get(_core_k, 0) + 1

        seen_exact_keys.add(exact_key)
        if recent_canon_window is not None:
            recent_canon_window[canon_win_key] = now_wall
        kept.append(dict(item))
    return kept, dropped


def maybe_run_daily_super_alpha(
    client: Any,
    vault_db_path: str | Path,
    *,
    day_str: str | None = None,
    max_daily_attempts: int = 3,
    ready_baskets_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate, validate, archive, and auto-submit up to 1 SuperAlpha per day in Consultant mode."""
    if not is_consultant_mode():
        return {"ran": False, "reason": "NOT_CONSULTANT_MODE"}
    _sa_env_on = get_bool_env("BRAIN_SUPERALPHA_ENABLED", False)
    if not _sa_env_on:
        _sa_acct_lvl = ""
        try:
            _tel_p_sa = Path(__file__).resolve().parents[1] / "data_persistence" / "brain_account_telemetry.json"
            if _tel_p_sa.is_file():
                _tel_obj_sa = json.loads(_tel_p_sa.read_text(encoding="utf-8-sig"))
                if isinstance(_tel_obj_sa, dict):
                    _sa_acct_lvl = str(_tel_obj_sa.get("level") or "").strip().upper()
        except Exception as _sa_lvl_exc:
            _logger.debug("superalpha level telemetry read skipped: %s", _sa_lvl_exc)
        if _sa_acct_lvl not in ("EXPERT", "MASTER", "GRANDMASTER"):
            return {"ran": False, "reason": "SUPERALPHA_DISABLED_UNTIL_EXPERT_PERMISSIONED", "account_level": _sa_acct_lvl or "GOLD"}
    if getattr(client, "offline_mode", True) or not hasattr(client, "simulate_super_alpha"):
        return {"ran": False, "reason": "OFFLINE_OR_UNSUPPORTED"}
    if day_str:
        day = day_str
    else:
        try:
            from zoneinfo import ZoneInfo as _ZI_SA
            day = datetime.now(_ZI_SA("America/New_York")).strftime("%Y-%m-%d")
        except Exception:
            day = datetime.now(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")
    db_s = str(vault_db_path)
    prior_attempts = 0
    submitted_pool_count = 0
    try:
        with managed_connection(db_s, immediate_write=True) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS superalpha_daily_runs ("
                "run_date TEXT PRIMARY KEY, alpha_id TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(superalpha_daily_runs)").fetchall()}
            if "attempts" not in cols:
                conn.execute("ALTER TABLE superalpha_daily_runs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
            already = conn.execute(
                "SELECT status, COALESCE(attempts, 1) FROM superalpha_daily_runs WHERE run_date = ?",
                (day,),
            ).fetchone()
            if already is not None:
                st_prev = str(already[0] or "").upper()
                prior_attempts = int(already[1] or 0)
                if st_prev in ("SUBMITTED", "NOT_PERMISSIONED"):
                    return {"ran": False, "reason": "ALREADY_SUBMITTED_TODAY" if st_prev == "SUBMITTED" else "NOT_PERMISSIONED", "status": st_prev}
                if prior_attempts >= max(1, int(max_daily_attempts)):
                    return {"ran": False, "reason": "MAX_ATTEMPTS_REACHED_TODAY", "status": st_prev, "attempts": prior_attempts}
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_daily_submissions" in tbls:
                submitted_pool_count = int(conn.execute("SELECT COUNT(*) FROM brain_daily_submissions").fetchone()[0] or 0)
    except Exception as _db_exc:
        _logger.debug("maybe_run_daily_super_alpha DB check failed: %s", _db_exc)
        return {"ran": False, "reason": f"DB_ERROR:{type(_db_exc).__name__}"}

    from worldquant_brain.superalpha_optimizer import assemble_and_precheck_superalpha_candidates

    ready_path = Path(ready_baskets_path) if ready_baskets_path is not None else (Path(__file__).resolve().parents[1] / "data_persistence" / "superalpha_ready_baskets.json")
    ready_payload: dict[str, Any] = {}
    if ready_path.is_file():
        try:
            loaded_rp = json.loads(ready_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded_rp, dict) and loaded_rp.get("ok"):
                ready_payload = loaded_rp
        except Exception as _rp_exc:
            _logger.debug("superalpha_ready_baskets load skipped: %s", _rp_exc)
    if not ready_payload:
        try:
            ready_payload = assemble_and_precheck_superalpha_candidates(vault_db_path=db_s, output_path=None)
        except Exception as _sa_exc:
            _logger.debug("assemble_and_precheck_superalpha_candidates failed: %s", _sa_exc)
            ready_payload = {}

    live_baskets = list(ready_payload.get("live_submitted_baskets") or [])
    if not live_baskets:
        return {"ran": False, "reason": "NO_LIVE_SUBMITTED_BASKETS", "submitted_count": submitted_pool_count}

    tried_hashes: set[str] = set()
    try:
        with managed_connection(db_s, immediate_write=True) as conn:
            cols_sa = {r[1] for r in conn.execute("PRAGMA table_info(superalpha_daily_runs)").fetchall()}
            if "basket_hash" not in cols_sa:
                conn.execute("ALTER TABLE superalpha_daily_runs ADD COLUMN basket_hash TEXT")
            for hr in conn.execute(
                "SELECT basket_hash FROM superalpha_daily_runs WHERE basket_hash IS NOT NULL AND (status IN ('SUBMITTED', 'NOT_PERMISSIONED', 'RESERVE_ARCHIVED') OR run_date != ?)",
                (day,),
            ).fetchall():
                if hr[0]:
                    tried_hashes.add(str(hr[0]))
    except Exception as _bh_exc:
        _logger.debug("superalpha basket_hash check skipped: %s", _bh_exc)

    chosen_basket = None
    chosen_hash = ""
    for b_cand in sorted(live_baskets, key=lambda x: float(x.get("consultant_payout_multiplier_lift") or 0.0), reverse=True):
        m_ids_c = sorted(str(m) for m in (b_cand.get("member_ids") or []) if m)
        if not m_ids_c or b_cand.get("unlock_requires_regular_alphas"):
            continue
        if float(b_cand.get("max_pairwise_corr") or 0.0) >= 0.70 or float(b_cand.get("portfolio_turnover") or 0.0) > 0.40:
            continue
        bh = hashlib.sha256(f"{'|'.join(m_ids_c)}:{b_cand.get('combo_expression') or ''}".encode("utf-8")).hexdigest()[:16]
        if bh in tried_hashes:
            continue
        chosen_basket = b_cand
        chosen_hash = bh
        break
    if chosen_basket is None:
        return {"ran": False, "reason": "ALL_LIVE_BASKETS_ALREADY_TRIED", "live_baskets_count": len(live_baskets)}

    chosen_mode = str(chosen_basket.get("recommended_weighting") or "risk_parity")
    combo_expr = str(chosen_basket.get("combo_expression") or "scale(combo_a(alpha, nlength=255, mode='algo2'))")
    member_filter = " || ".join(f"(id == '{mid}')" for mid in (chosen_basket.get("member_ids") or []))
    sel_expr = (
        f"own && ({member_filter}) && (self_correlation < 0.70) && (turnover <= 0.40) ? (sharpe * fitness) : 0"
        if member_filter
        else "own && (self_correlation < 0.30) && (prod_correlation < 0.70) && (turnover >= 0.02) && (turnover <= 0.40) ? (sharpe * fitness) : 0"
    )
    first_reg = str(((chosen_basket.get("members") or [{}])[0]).get("region") or "USA").strip().upper() or "USA"
    plan_region = first_reg
    sa_settings = {
        "instrumentType": "EQUITY",
        "region": plan_region,
        "universe": "TOP3000" if plan_region == "USA" else "TOP2500",
        "delay": 1,
        "decay": 0,
        "neutralization": "SUBINDUSTRY",
        "truncation": 0.08,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "ON",
        "language": "FASTEXPR",
        "visualization": False,
    }
    res = client.simulate_super_alpha(
        combo=combo_expr,
        selection=sel_expr,
        settings=sa_settings,
    )
    aid = str(res.get("alpha_id") or "")
    ok = bool(res.get("success")) and bool(aid)
    now_iso = datetime.now(timezone.utc).isoformat()
    _sa_err_s = str(res.get("error") or res.get("status") or "").lower()
    final_status = "NOT_PERMISSIONED" if ("not permissioned" in _sa_err_s or "permission" in _sa_err_s) else str(res.get("status") or "FAILED")
    submit_res: dict[str, Any] | None = None

    if ok:
        final_status = "RESERVE_ARCHIVED"
        if hasattr(client, "archive_qualified_alpha"):
            client.archive_qualified_alpha(
                aid,
                f"SUPER:{combo_expr}",
                float(res.get("sharpe") or 0.0),
                float(res.get("fitness") or 0.0),
                float(res.get("turnover") or 0.15),
                float(res.get("margin") or 0.0),
                settings=sa_settings,
                submit_status="CONSULTANT_RESERVE",
                source="DAILY_SUPERALPHA",
            )
        if is_auto_submit_enabled() and hasattr(client, "submit_daily_superalpha"):
            try:
                submit_res = client.submit_daily_superalpha(aid, region=plan_region, day_str=day)
                if isinstance(submit_res, dict) and (submit_res.get("success") or str(submit_res.get("status") or "").upper() == "SUPERALPHA_DAILY_QUOTA_REACHED"):
                    final_status = "SUBMITTED"
                    print(f"[DAILY_SUPERALPHA] SuperAlpha {aid} finalized ({submit_res.get('status')}, region={plan_region}, combo={chosen_mode}, basket={chosen_hash})", flush=True)
                else:
                    print(f"[DAILY_SUPERALPHA] Simulated {aid} (region={plan_region}, combo={chosen_mode}) but submit skipped/failed: {submit_res}", flush=True)
            except Exception as _sub_exc:
                _logger.debug("submit_daily_superalpha error: %s", _sub_exc)
                submit_res = {"success": False, "error": str(_sub_exc)}

    new_attempts = prior_attempts + 1
    try:
        with managed_connection(db_s, immediate_write=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO superalpha_daily_runs (run_date, alpha_id, status, created_at, attempts, basket_hash) VALUES (?, ?, ?, ?, ?, ?)",
                (day, aid, final_status, now_iso, new_attempts, chosen_hash),
            )
    except Exception as _ins_exc:
        _logger.debug("superalpha_daily_runs write failed: %s", _ins_exc)
    return {
        "ran": True,
        "success": ok,
        "submitted": final_status == "SUBMITTED",
        "alpha_id": aid,
        "region": plan_region,
        "combo_mode": chosen_mode,
        "basket_hash": chosen_hash,
        "attempts": new_attempts,
        "result": res,
        "submit_result": submit_res,
    }


def run_region_agnostic_probe(
    client: Any,
    expression: str | None = None,
    *,
    quick_mode: bool = True,
) -> dict[str, Any]:
    return {"ran": False, "reason": "REGION_ALL_UNSUPPORTED_FOR_REGULAR"}

    """Dispatch a single-object Region-Agnostic (region='ALL') Parent Alpha simulation."""
    from worldquant_brain.alpha_template_expander import _REGION_AGNOSTIC_FAMILIES
    from worldquant_brain.consultant_rules import build_region_agnostic_payload

    expr = str(expression or _REGION_AGNOSTIC_FAMILIES[0]).strip()
    payload = build_region_agnostic_payload(expr, quick_mode=quick_mode)
    if getattr(client, "offline_mode", True) or not hasattr(client, "submit_and_poll_simulation"):
        return {"success": False, "status": "OFFLINE", "payload": payload}
    return client.submit_and_poll_simulation(payload)


def _can_clear_auth_block(
    client: Any,
    *,
    now_utc: datetime | None = None,
    standby_target_utc: str | None = None,
) -> bool:
    cur = now_utc or datetime.now(timezone.utc)
    if cur.tzinfo is None:
        cur = cur.replace(tzinfo=timezone.utc)
    try:
        if standby_target_utc and not hasattr(client, "_load_auth_state"):
            tgt = _parse_utc_iso(standby_target_utc)
            if tgt is not None and cur >= tgt:
                return True
        if hasattr(client, "get_auth_blocked_until_utc"):
            rem = client.get_auth_blocked_until_utc(now_utc=cur)
            if rem:
                return False
        if hasattr(client, "_load_auth_state"):
            st = client._load_auth_state()
            if isinstance(st, dict) and bool(st.get("biometrics_required")):
                return False
            blk = _parse_utc_iso(str((st or {}).get("auth_429_blocked_until_utc") or "")) if isinstance(st, dict) else None
            if blk is not None and blk > cur:
                return False
    except Exception:
        return False
    return True


def _try_auth_standby_hot_wakeup(
    client: Any,
    *,
    require_live_probe: bool = False,
) -> bool:
    if client is None or getattr(client, "offline_mode", True) or getattr(client, "_fixed_session", None) is not None:
        if require_live_probe:
            return False
        _reset_msc_auth_fail_ts(client)
        return True
    try:
        if hasattr(client, "_load_persisted_cookies"):
            client._load_persisted_cookies()
        _base = str(getattr(client, "BASE_URL", "https://api.worldquantbrain.com") or "https://api.worldquantbrain.com").rstrip("/")
        _tout = min(float(getattr(client, "timeout", 15.0) or 15.0), 15.0)
        _sess = getattr(client, "session", None)
        if _sess is None or not hasattr(_sess, "get"):
            if require_live_probe:
                return False
            _reset_msc_auth_fail_ts(client)
            return True
        _pr = _sess.get(f"{_base}/users/self", timeout=_tout)
        if int(getattr(_pr, "status_code", 0) or 0) == 200:
            if hasattr(client, "_clear_auth_429_block"):
                client._clear_auth_429_block()
            client.authenticated = True
            _reset_msc_auth_fail_ts(client)
            return True
        return False
    except Exception as _hw_exc:
        _logger.debug("auth standby hot wakeup probe skipped: %s", _hw_exc)
        return False


def wait_in_auth_standby(
    blocked_until_utc: str | None,
    *,
    heartbeat_sec: float = 1800.0,
    sleep_fn: Any = time.sleep,
    now_fn: Any = None,
    max_sleep_cycles: int | None = None,
    standby_prescreen_fn: Callable[[], Any] | None = None,
    standby_status_sync_fn: Callable[[], Any] | None = None,
    status_sync_interval_sec: float = 300.0,
    reason: str | None = None,
    client: Any = None,
) -> bool:
    """Sleep in Watchdog-safe standby until blocked_until_utc without spawning new /authentication storms."""
    get_now = now_fn or (lambda: datetime.now(timezone.utc))
    _entry_cur = get_now()
    if _entry_cur.tzinfo is None:
        _entry_cur = _entry_cur.replace(tzinfo=timezone.utc)
    target_dt = _parse_utc_iso(blocked_until_utc) or _parse_utc_iso(next_est_midnight_plus_5m(_entry_cur))
    _est_boundary_dt = _parse_utc_iso(next_est_midnight_plus_5m(_entry_cur))
    cycles = 0
    _reason_lbl = str(reason or "Auth 429 circuit breaker").strip() or "Auth 429 circuit breaker"
    _ck_path = (
        Path(client._effective_cookie_file())
        if client is not None and hasattr(client, "_effective_cookie_file") and client._effective_cookie_file()
        else Path(os.getenv("BRAIN_SESSION_COOKIES_PATH", r"C:\quant_envs\state\brain_session_cookies.json"))
    )
    _ck_mtime = float(_ck_path.stat().st_mtime) if _ck_path.exists() else 0.0
    _last_sync_mono = 0.0
    _last_sync_cur: datetime | None = None
    _last_probe_mono = 0.0
    _last_probe_cur: datetime | None = None

    def _check_cookie_wakeup_now(msg: str) -> bool:
        nonlocal _ck_mtime
        _woke, _ck_mtime = check_cookie_hot_wakeup(_ck_path, _ck_mtime)
        if not _woke:
            return False
        if _try_auth_standby_hot_wakeup(client, require_live_probe=False):
            print(msg, flush=True)
            _logger.info(msg)
            return True
        return False

    if _ck_path.exists() and target_dt is not None:
        if _check_cookie_wakeup_now("[AUTH_STANDBY_HOT_WAKEUP] Fresh brain_session_cookies.json detected before standby; resuming immediately!"):
            return True

    def _run_standby_sync_and_probe(cur_dt: datetime) -> bool:
        nonlocal _last_sync_mono, _last_sync_cur, _last_probe_mono, _last_probe_cur
        _sync_iv = max(30.0, float(status_sync_interval_sec))
        if callable(standby_status_sync_fn):
            _cur_due = _last_sync_cur is None or (cur_dt - _last_sync_cur).total_seconds() >= _sync_iv
            _mono_due = (time.monotonic() - _last_sync_mono) >= _sync_iv
            if _cur_due or _mono_due:
                _last_sync_cur = cur_dt
                _last_sync_mono = time.monotonic()
                try:
                    standby_status_sync_fn()
                except Exception as _sync_exc:
                    _logger.debug("standby_status_sync_fn skipped: %s", _sync_exc)
        if (
            client is not None
            and not getattr(client, "offline_mode", True)
            and getattr(client, "_fixed_session", None) is None
            and _ck_path is not None
            and _ck_path.exists()
        ):
            _probe_iv = 300.0
            _p_cur_due = _last_probe_cur is None or (cur_dt - _last_probe_cur).total_seconds() >= _probe_iv
            _p_mono_due = (time.monotonic() - _last_probe_mono) >= _probe_iv
            if _p_cur_due or _p_mono_due:
                _last_probe_cur = cur_dt
                _last_probe_mono = time.monotonic()
                if _try_auth_standby_hot_wakeup(client, require_live_probe=True):
                    _pr_msg = "[AUTH_STANDBY_SESSION_PROBE_OK] Persisted session validated via GET /users/self == 200; resuming immediately!"
                    print(_pr_msg, flush=True)
                    _logger.info(_pr_msg)
                    return True
        return False

    while True:
        cur = _entry_cur if cycles == 0 else get_now()
        if cur.tzinfo is None:
            cur = cur.replace(tzinfo=timezone.utc)
        remaining = (target_dt - cur).total_seconds()
        if remaining <= 0:
            _res_msg = f"[AUTH_429_STANDBY_RESUME] Reset window {target_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} reached; resuming auth."
            print(_res_msg, flush=True)
            _logger.info(_res_msg)
            return True
        if _est_boundary_dt is not None and cur >= _est_boundary_dt:
            _excess_target = (target_dt - _est_boundary_dt) > timedelta(hours=6)
            _client_cleared = (
                client is not None
                and hasattr(client, "get_auth_blocked_until_utc")
                and not client.get_auth_blocked_until_utc(now_utc=cur)
            )
            if _excess_target or _client_cleared:
                _est_msg = f"[AUTH_STANDBY_EST_RESET_WAKEUP] EST 00:05 reset boundary {_est_boundary_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} reached; resuming auth."
                print(_est_msg, flush=True)
                _logger.info(_est_msg)
                return True
        if max_sleep_cycles is not None and cycles >= max_sleep_cycles:
            return False
        if _run_standby_sync_and_probe(cur):
            return True
        if callable(standby_prescreen_fn):
            if _check_cookie_wakeup_now("[AUTH_STANDBY_HOT_WAKEUP] Fresh brain_session_cookies.json detected; resuming simulation immediately!"):
                return True
            try:
                standby_prescreen_fn()
            except Exception as _ps_exc:
                _logger.debug("standby_prescreen_fn skipped: %s", _ps_exc)
            if _check_cookie_wakeup_now("[AUTH_STANDBY_HOT_WAKEUP] Fresh brain_session_cookies.json detected; resuming simulation immediately!"):
                return True
        step = min(max(1.0, float(heartbeat_sec)), remaining)
        _sb_msg = (
            f"[AUTH_429_STANDBY] {_reason_lbl} active until {target_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} "
            f"(remaining={int(remaining)}s); heartbeat sleep {int(step)}s (0 /authentication calls)."
        )
        print(_sb_msg, flush=True)
        if cycles == 0:
            _logger.warning(_sb_msg)
        if sleep_fn is time.sleep and step > 2.0:
            _slept = 0.0
            while _slept < step:
                _chunk = min(2.0, step - _slept)
                sleep_fn(_chunk)
                _slept += _chunk
                if _check_cookie_wakeup_now("[AUTH_STANDBY_HOT_WAKEUP] Fresh brain_session_cookies.json detected; resuming simulation immediately!"):
                    return True
        else:
            sleep_fn(step)
            if _check_cookie_wakeup_now("[AUTH_STANDBY_HOT_WAKEUP] Fresh brain_session_cookies.json detected; resuming simulation immediately!"):
                return True
        cycles += 1


def _reset_msc_auth_fail_ts(client: Any) -> None:
    try:
        import worldquant_brain.multi_sim_client as _msc_rst
        _msc_rst._LAST_AUTH_FAIL_TS = 0.0
        _msc_rst._LAST_AUTH_FAIL_WALL_TS = 0.0
    except Exception as _rst_exc:
        _logger.debug("reset multi_sim_client auth fail ts skipped: %s", _rst_exc)
    if client is not None:
        try:
            setattr(client, "_multi_sim_last_auth_fail_ts", 0.0)
        except Exception as _clr_exc:
            _logger.debug("reset client auth fail ts skipped: %s", _clr_exc)


def _wait_in_auth_standby_noop_marker() -> None:
    return None


def _maybe_sync_consultant_capabilities(client: Any, *, cap_path: Path | None = None) -> bool:
    """One-shot post-auth metadata harvest reusing the already-authenticated BrainClient (0 extra auth calls)."""
    if not is_consultant_mode() or getattr(client, "offline_mode", True) or not getattr(client, "is_authenticated", False):
        return False
    target = cap_path or (BASE_DIR / "data_persistence" / "consultant_platform_capabilities.json")
    needs_sync = not target.exists()
    if not needs_sync:
        try:
            age_sec = time.time() - target.stat().st_mtime
            if age_sec > 86400.0:
                needs_sync = True
            else:
                import json as _jcap
                data = _jcap.loads(target.read_text(encoding="utf-8"))
                if "OFFLINE_FALLBACK" in str(data.get("source") or ""):
                    needs_sync = True
        except Exception:
            needs_sync = True
    if not needs_sync:
        return False
    try:
        from scripts.sync_consultant_platform_metadata import _atomic_write_json, harvest_platform_capabilities
        snap = harvest_platform_capabilities(client)
        _atomic_write_json(target, snap)
        print(f"[P79_AUTO_CAP_SYNC] Synced {target.name} reusing miner session (0 extra /authentication calls).", flush=True)
        return True
    except Exception as exc:
        print(f"[P79_AUTO_CAP_SYNC_WARN] Post-auth metadata sync skipped: {exc}", flush=True)
        return False


def authenticate_with_backoff(
    client: Any,
    *,
    backoff_schedule: Sequence[float] = (900.0, 1800.0, 3600.0),
    sleep_fn: Any = time.sleep,
    standby_on_daily_limit: bool = False,
    standby_heartbeat_sec: float = 1800.0,
    now_fn: Any = None,
    max_standby_cycles: int | None = None,
    standby_prescreen_fn: Callable[[], Any] | None = None,
    standby_status_sync_fn: Callable[[], Any] | None = None,
) -> bool:
    """Authenticate BRAIN client with persisted-cookie reuse, EST-midnight standby, and 429 backoff."""
    if getattr(client, "is_authenticated", False):
        return True
    standby_cycles_left = max_standby_cycles
    idx = 0
    while idx <= len(backoff_schedule):
        if hasattr(client, "get_auth_blocked_until_utc"):
            cur_dt = now_fn() if callable(now_fn) else None
            blocked_until = client.get_auth_blocked_until_utc(now_utc=cur_dt)
            _has_persisted_ck = False
            if blocked_until and hasattr(client, "_effective_cookie_file"):
                try:
                    _ckf = client._effective_cookie_file()
                    if _ckf is not None and Path(_ckf).exists() and Path(_ckf).stat().st_size > 10:
                        _has_persisted_ck = True
                except Exception:
                    _has_persisted_ck = False
            if blocked_until and not _has_persisted_ck:
                if not standby_on_daily_limit:
                    print(f"[AUTH_429_BLOCKED] Auth blocked until {blocked_until}; skipping login.", flush=True)
                    return False
                ok = wait_in_auth_standby(
                    blocked_until,
                    heartbeat_sec=standby_heartbeat_sec,
                    sleep_fn=sleep_fn,
                    now_fn=now_fn,
                    max_sleep_cycles=standby_cycles_left,
                    standby_prescreen_fn=standby_prescreen_fn,
                    standby_status_sync_fn=standby_status_sync_fn,
                    client=client,
                )
                if not ok:
                    return False
                _cur_after_sb = now_fn() if callable(now_fn) else None
                if hasattr(client, "_clear_auth_429_block") and _can_clear_auth_block(
                    client,
                    now_utc=_cur_after_sb,
                    standby_target_utc=blocked_until,
                ):
                    client._clear_auth_429_block()
                idx = 0
                continue
        try:
            if bool(client.authenticate()):
                return True
            last_err = str(getattr(client, "last_auth_error", "") or "")
            low = last_err.lower()
            is_throttle = "429" in low or "biometrics_throttled" in low or "too many requests" in low or "rate" in low
            if not is_throttle:
                return False
            err_text = last_err or "auth_throttled"
        except AuthDailyLimitError as dle:
            if not standby_on_daily_limit:
                _blk_msg = f"[AUTH_429_BLOCKED] {dle}"
                print(_blk_msg, flush=True)
                _logger.warning(_blk_msg)
                return False
            ok = wait_in_auth_standby(
                dle.blocked_until_utc,
                heartbeat_sec=standby_heartbeat_sec,
                sleep_fn=sleep_fn,
                now_fn=now_fn,
                max_sleep_cycles=standby_cycles_left,
                standby_prescreen_fn=standby_prescreen_fn,
                standby_status_sync_fn=standby_status_sync_fn,
                reason=getattr(dle, "reason", None),
                client=client,
            )
            if not ok:
                return False
            _cur_after_dle = now_fn() if callable(now_fn) else None
            if hasattr(client, "_clear_auth_429_block") and _can_clear_auth_block(
                client,
                now_utc=_cur_after_dle,
                standby_target_utc=dle.blocked_until_utc,
            ):
                client._clear_auth_429_block()
            idx = 0
            continue
        except Exception as exc:
            err_text = str(exc)
            low = err_text.lower()
            is_throttle = "429" in low or "biometrics_throttled" in low or "too many requests" in low or "rate" in low
            if not is_throttle:
                print(f"[ERROR] WorldQuant BRAIN authentication error: {exc}", flush=True)
                return False
        if idx >= len(backoff_schedule):
            print(f"[AUTH_THROTTLED_GIVEUP] Exhausted auth backoff ({err_text}); exiting cleanly.", flush=True)
            return False
        wait_sec = float(backoff_schedule[idx])
        print(
            f"[AUTH_429_BACKOFF] BRAIN auth throttled ({err_text}); sleeping {int(wait_sec)}s (attempt {idx + 1}/{len(backoff_schedule)})",
            flush=True,
        )
        sleep_fn(wait_sec)
        idx += 1
    return False


def _parse_ts_utc(raw_ts: Any) -> datetime | None:
    txt = str(raw_ts or "").strip()
    if not txt:
        return None
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError as _silent_exc:
        _logger.debug("Suppressed %s at miner_service.py:921: %s", type(_silent_exc).__name__, _silent_exc)
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(txt[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


_SUBMITTED_VAULT_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def _load_submitted_vault_alphas(db_path: Path, *, ttl_sec: float = 0.0) -> list[dict[str, Any]]:
    import json

    key = str(db_path)
    now_m = time.monotonic()
    if ttl_sec > 0.0:
        hit = _SUBMITTED_VAULT_CACHE.get(key)
        eff_ttl = max(ttl_sec, 600.0)
        if hit is not None and (now_m - hit[0]) < eff_ttl:
            return list(hit[1])
    rows: list[dict[str, Any]] = []
    if db_path.exists():
        try:
            with managed_connection(str(db_path), timeout=5.0, readonly=True) as conn:
                tbls = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "qualified_alpha_archive" in tbls:
                    q_cols = {
                        r[1]
                        for r in conn.execute(
                            "PRAGMA table_info(qualified_alpha_archive)"
                        ).fetchall()
                    }
                    q_ds_expr = "dataset_id" if "dataset_id" in q_cols else "''"
                    q_sett_expr = "settings_json" if "settings_json" in q_cols else "'{}'"
                    q_expr_col = "expression" if "expression" in q_cols else "''"
                    q_id_col = "alpha_id" if "alpha_id" in q_cols else "''"
                    seen_sub_ids: set[str] = set()
                    for s_id, s_ds, s_json, s_expr in conn.execute(
                        f"SELECT {q_id_col}, {q_ds_expr}, {q_sett_expr}, {q_expr_col} FROM qualified_alpha_archive WHERE UPPER(COALESCE(submit_status, '')) = 'SUBMITTED'"
                    ).fetchall():
                        try:
                            s_sett = json.loads(s_json or "{}") if s_json else {}
                        except Exception:
                            s_sett = {}
                        if not isinstance(s_sett, dict):
                            s_sett = {}
                        sid = str(s_id or "").strip()
                        if sid:
                            seen_sub_ids.add(sid)
                        rows.append(
                            {
                                "alpha_id": sid,
                                "region": str(s_sett.get("region") or "USA").strip().upper() or "USA",
                                "delay": s_sett.get("delay", 1),
                                "dataset_id": str(s_ds or ""),
                                "expression": str(s_expr or ""),
                                "settings": s_sett,
                            }
                        )
                else:
                    seen_sub_ids = set()
                if "brain_candidate_pool" in tbls:
                    cols = {
                        r[1]
                        for r in conn.execute(
                            "PRAGMA table_info(brain_candidate_pool)"
                        ).fetchall()
                    }
                    ds_expr = "dataset_id" if "dataset_id" in cols else "''"
                    sett_expr = "settings_json" if "settings_json" in cols else "'{}'"
                    expr_col = "expression" if "expression" in cols else ("regular" if "regular" in cols else "''")
                    id_col = "alpha_id" if "alpha_id" in cols else "''"
                    for s_id, s_ds, s_json, s_expr in conn.execute(
                        f"SELECT {id_col}, {ds_expr}, {sett_expr}, {expr_col} FROM brain_candidate_pool WHERE UPPER(COALESCE(status, '')) = 'SUBMITTED'"
                    ).fetchall():
                        sid = str(s_id or "").strip()
                        if sid and sid in seen_sub_ids:
                            continue
                        try:
                            s_sett = json.loads(s_json or "{}") if s_json else {}
                        except Exception:
                            s_sett = {}
                        if not isinstance(s_sett, dict):
                            s_sett = {}
                        rows.append(
                            {
                                "alpha_id": sid,
                                "region": str(s_sett.get("region") or "USA").strip().upper() or "USA",
                                "delay": s_sett.get("delay", 1),
                                "dataset_id": str(s_ds or ""),
                                "expression": str(s_expr or ""),
                                "settings": s_sett,
                            }
                        )
        except Exception as exc:
            _logger.debug("P456 submitted vault query skipped: %s", exc)
    _SUBMITTED_VAULT_CACHE[key] = (now_m, list(rows))
    return rows


def sync_vault_snapshot_to_drive(
    vault_db_path: str | Path,
    *,
    mirror_dir: str | Path | None = None,
    status_json_path: str | Path | None = None,
    miner_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Safely mirror local SQLite vault to Google Drive via sqlite3.backup() and write atomic pending status JSON."""
    import json
    import sqlite3
    from datetime import datetime, timezone, timedelta

    src = Path(vault_db_path)
    out: dict[str, Any] = {"db_mirrored": False, "status_written": False, "pending_count": 0}
    if str(vault_db_path) == ":memory:" or not src.exists():
        return out

    target_dir = Path(mirror_dir) if mirror_dir is not None else (BASE_DIR / "worldquant_brain")
    target_db = target_dir / "alpha_vault.db"
    try:
        _allow_db_mirror = get_bool_env("BRAIN_MIRROR_SQLITE_TO_DRIVE", default=False)
        if _allow_db_mirror and src.resolve() != target_db.resolve():
            from data_persistence.state_paths import backup_sqlite_to_drive
            mirrored = backup_sqlite_to_drive(src, target_dir, filename="alpha_vault.db")
            out["db_mirrored"] = bool(mirrored)
    except Exception as exc:
        print(f"[DRIVE_SYNC_WARN] SQLite mirror failed: {exc}")

    counts: dict[str, int] = {}
    pending_alphas: list[dict[str, Any]] = []
    historical_tried_total = 0
    historical_ref_counts: dict[str, int] = {}
    try:
        with managed_connection(str(src), timeout=5.0, readonly=True) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "funnel_tried" in tables:
                historical_tried_total = int(conn.execute("SELECT COUNT(*) FROM funnel_tried").fetchone()[0] or 0)
            elif "brain_tried_expressions" in tables:
                historical_tried_total = int(conn.execute("SELECT COUNT(*) FROM brain_tried_expressions").fetchone()[0] or 0)
            if "funnel_reference_db" in tables:
                for oc, cnt in conn.execute("SELECT outcome, COUNT(*) FROM funnel_reference_db GROUP BY outcome").fetchall():
                    historical_ref_counts[str(oc)] = int(cnt)
            if "brain_candidate_pool" in tables:
                for st, cnt in conn.execute(
                    "SELECT status, COUNT(*) FROM brain_candidate_pool GROUP BY status"
                ).fetchall():
                    counts[str(st)] = int(cnt)
                _cons_active = is_consultant_mode()
                _default_order = "cluster_ladder" if _cons_active else "worst_first"
                _order_mode = os.getenv("BRAIN_SUBMIT_ORDER", _default_order).strip().lower() or _default_order
                _order_sql = "ORDER BY b.fitness ASC, b.sharpe ASC, b.score ASC" if _order_mode == "worst_first" else "ORDER BY b.score DESC, b.sharpe DESC"
                _b_cols = {str(c[1]) for c in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()}
                _sel_cols = [
                    "b.alpha_id",
                    "b.sharpe",
                    "b.fitness",
                    "b.turnover",
                    "b.margin",
                    "b.score",
                    "b.candidate_date",
                    "b.created_at",
                ]
                _col_keys = [
                    "alpha_id",
                    "sharpe",
                    "fitness",
                    "turnover",
                    "margin",
                    "score",
                    "candidate_date",
                    "created_at",
                ]
                for _bc in ("region", "delay", "dataset_id", "category", "settings_json"):
                    if _bc in _b_cols:
                        _sel_cols.append(f"b.{_bc}")
                        _col_keys.append(f"b_{_bc}")
                _joins: list[str] = []
                if "qualified_alpha_archive" in tables:
                    _q_cols = {str(c[1]) for c in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()}
                    if "alpha_id" in _q_cols:
                        _joins.append("LEFT JOIN qualified_alpha_archive q ON q.alpha_id = b.alpha_id")
                        for _qc in ("settings_json", "region", "delay", "dataset_id"):
                            if _qc in _q_cols:
                                _sel_cols.append(f"q.{_qc}")
                                _col_keys.append(f"q_{_qc}")
                if "funnel_reference_db" in tables:
                    _f_cols = {str(c[1]) for c in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()}
                    if "alpha_id" in _f_cols:
                        _joins.append("LEFT JOIN funnel_reference_db f ON f.alpha_id = b.alpha_id")
                        for _fc in ("settings_json", "dataset_id"):
                            if _fc in _f_cols:
                                _sel_cols.append(f"f.{_fc}")
                                _col_keys.append(f"f_{_fc}")
                if "alphas" in tables:
                    _a_cols = {str(c[1]) for c in conn.execute("PRAGMA table_info(alphas)").fetchall()}
                    if "alpha_id" in _a_cols:
                        _joins.append("LEFT JOIN alphas a ON a.alpha_id = b.alpha_id")
                        for _ac in ("region", "delay", "dataset_id", "category"):
                            if _ac in _a_cols:
                                _sel_cols.append(f"a.{_ac}")
                                _col_keys.append(f"a_{_ac}")
                    elif "brain_alpha_id" in _a_cols:
                        _joins.append("LEFT JOIN alphas a ON a.brain_alpha_id = b.alpha_id")
                        for _ac in ("region", "delay", "dataset_id", "category"):
                            if _ac in _a_cols:
                                _sel_cols.append(f"a.{_ac}")
                                _col_keys.append(f"a_{_ac}")
                rows = conn.execute(
                    f"SELECT {', '.join(_sel_cols)} "
                    f"FROM brain_candidate_pool b {' '.join(_joins)} "
                    f"WHERE UPPER(b.status)='PENDING' {_order_sql}"
                ).fetchall()
                try:
                    from worldquant_brain.consultant_rules import _infer_pyramid_category
                except Exception:
                    _infer_pyramid_category = None
                for r in rows:
                    row_map = {k: r[idx] for idx, k in enumerate(_col_keys)}
                    _sett_obj: dict[str, Any] = {}
                    for _s_key in ("b_settings_json", "q_settings_json", "f_settings_json"):
                        _raw_s = row_map.get(_s_key)
                        if isinstance(_raw_s, str) and _raw_s.strip():
                            try:
                                _parsed_s = json.loads(_raw_s)
                                if isinstance(_parsed_s, dict) and _parsed_s:
                                    _sett_obj = _parsed_s
                                    break
                            except Exception as _silent_exc:
                                _logger.debug("Suppressed %s at miner_service.py:1058: %s", type(_silent_exc).__name__, _silent_exc)
                    _reg_val = str(
                        row_map.get("b_region")
                        or row_map.get("q_region")
                        or _sett_obj.get("region")
                        or row_map.get("a_region")
                        or "USA"
                    ).strip().upper() or "USA"
                    _raw_delay = (
                        row_map.get("b_delay")
                        if row_map.get("b_delay") is not None
                        else (
                            row_map.get("q_delay")
                            if row_map.get("q_delay") is not None
                            else (_sett_obj.get("delay") if _sett_obj.get("delay") is not None else row_map.get("a_delay"))
                        )
                    )
                    try:
                        _delay_val = int(_raw_delay) if _raw_delay is not None else 1
                    except (TypeError, ValueError):
                        _delay_val = 1
                    _ds_val = str(
                        row_map.get("b_dataset_id")
                        or row_map.get("q_dataset_id")
                        or row_map.get("f_dataset_id")
                        or row_map.get("a_dataset_id")
                        or _sett_obj.get("dataset_id")
                        or ""
                    ).strip()
                    _cat_raw = str(row_map.get("b_category") or row_map.get("a_category") or _sett_obj.get("category") or "").strip()
                    if _infer_pyramid_category is not None:
                        _cat_val = _infer_pyramid_category({"category": _cat_raw, "dataset_id": _ds_val})
                    else:
                        _cat_val = _cat_raw.lower() or "other"
                    _pc_val = None
                    _lsc_val = None
                    if "brain_alpha_corr_cache" in tables:
                        try:
                            _cc_row = conn.execute(
                                "SELECT prod_corr, local_self_corr FROM brain_alpha_corr_cache WHERE alpha_id = ?",
                                (str(row_map["alpha_id"]),),
                            ).fetchone()
                            if _cc_row:
                                _pc_val = _cc_row[0]
                                _lsc_val = _cc_row[1]
                        except Exception as _silent_exc:
                            _logger.debug("Suppressed %s at miner_service.py:1104: %s", type(_silent_exc).__name__, _silent_exc)
                    _corr_blk = (
                        (_pc_val is not None and abs(float(_pc_val)) >= 0.68)
                        or (_lsc_val is not None and abs(float(_lsc_val)) >= 0.68)
                    )
                    pending_alphas.append({
                        "alpha_id": row_map["alpha_id"],
                        "sharpe": row_map["sharpe"],
                        "fitness": row_map["fitness"],
                        "turnover": row_map["turnover"],
                        "margin": row_map["margin"],
                        "score": row_map["score"],
                        "candidate_date": row_map["candidate_date"],
                        "created_at": row_map["created_at"],
                        "region": _reg_val,
                        "delay": _delay_val,
                        "pyramid_category": _cat_val,
                        "pyramid": f"{_reg_val}|D{_delay_val}|{_cat_val}",
                        "prod_correlation": _pc_val,
                        "local_self_correlation": _lsc_val,
                        "corr_blocked": _corr_blk,
                    })
    except Exception as exc:
        print(f"[DRIVE_SYNC_WARN] Status query failed: {exc}")

    now_utc = datetime.now(timezone.utc)
    now_tpe = now_utc.astimezone(timezone(timedelta(hours=8)))
    archived_formulas_total = 0
    consultant_reserve_count = int(counts.get("CONSULTANT_RESERVE", 0))
    try:
        from worldquant_brain.brain_client import WorldQuantBrainClient
        _exp_client = WorldQuantBrainClient()
        _orig_quota_db = _exp_client._quota_db
        try:
            _exp_client._quota_db_override = str(src)
            vault_json_path = (
                (Path(status_json_path).parent / "qualified_alpha_formulas_vault.json")
                if status_json_path is not None
                else (BASE_DIR / "data_persistence" / "qualified_alpha_formulas_vault.json")
            )
            _exp_client._quota_db = lambda: str(src)
            _vault_exp = _exp_client.export_qualified_formula_vault(output_path=vault_json_path)
            archived_formulas_total = int((_vault_exp.get("summary") or {}).get("total_archived", 0))
            consultant_reserve_count = max(
                consultant_reserve_count,
                int((_vault_exp.get("summary") or {}).get("consultant_reserve_count", 0)),
            )
            out["formula_vault_written"] = True
            xlsx_out = (
                (Path(status_json_path).parent / "worldquant_brain_qualified_alphas_latest.xlsx")
                if status_json_path is not None
                else (BASE_DIR / "BRAIN_官方知識庫與研究紀錄" / "worldquant_brain_qualified_alphas_latest.xlsx")
            )
            try:
                from scripts.backfill_brain_passed_alphas import export_vault_to_xlsx
                export_vault_to_xlsx(_vault_exp, xlsx_out)
                out["xlsx_written"] = True
            except Exception as _xexc:
                print(f"[DRIVE_SYNC_WARN] Backup XLSX export failed: {_xexc}")
        finally:
            _exp_client._quota_db = _orig_quota_db
            try:
                _sess = getattr(_exp_client, "session", None)
                if _sess is not None and hasattr(_sess, "close"):
                    _sess.close()
            except Exception as _exc:
                _logger.debug('Suppressed non-fatal exception: %s', _exc)
    except Exception as _vexc:
        print(f"[DRIVE_SYNC_WARN] Formula vault JSON export failed: {_vexc}")

    _cons_active = is_consultant_mode()
    _default_order = "cluster_ladder" if _cons_active else "worst_first"
    _effective_order = os.getenv("BRAIN_SUBMIT_ORDER", _default_order).strip().lower() or _default_order
    _GM_LOCKED_REGIONS = {"KOR", "TWN", "HKG"}
    _CONSULTANT_10_REGIONS = ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"]
    try:
        from worldquant_brain.consultant_rules import parse_enabled_regions
        _parsed_regs = [r for r in list(parse_enabled_regions()) if str(r).upper() not in _GM_LOCKED_REGIONS]
        _regions_unlocked = (_parsed_regs or _CONSULTANT_10_REGIONS) if _cons_active else ["USA"]
    except Exception:
        _regions_unlocked = list(_CONSULTANT_10_REGIONS) if _cons_active else ["USA"]

    status_path = Path(status_json_path) if status_json_path is not None else (BASE_DIR / "data_persistence" / "brain_pending_status.json")
    _pyramid_cov: dict[str, Any] = {}
    _superalpha_ready_count = 0
    _superalpha_basket_count = 0
    _dynamic_slot_allocation: dict[str, Any] = {}
    _pyramid_plan_file = status_path.parent / "consultant_pyramid_and_superalpha_plan.json"
    if not _pyramid_plan_file.exists():
        _pyramid_plan_file = BASE_DIR / "data_persistence" / "consultant_pyramid_and_superalpha_plan.json"
    if _pyramid_plan_file.exists():
        try:
            _plan_obj = json.loads(_pyramid_plan_file.read_text(encoding="utf-8"))
            if isinstance(_plan_obj, dict):
                _pyramid_cov = dict(_plan_obj.get("pyramid_coverage") or {})
                if isinstance(_pyramid_cov.get("missing_targets"), list):
                    _pyramid_cov["missing_targets"] = [
                        t for t in _pyramid_cov["missing_targets"]
                        if not any(gm in str(t).upper() for gm in _GM_LOCKED_REGIONS)
                    ]
                _superalpha_ready_count = int((_plan_obj.get("superalpha_plan") or {}).get("selected_count", 0) or 0)
                _dynamic_slot_allocation = dict(_plan_obj.get("dynamic_slot_allocation") or {})
        except Exception as _exc:
            _logger.debug('Suppressed non-fatal exception: %s', _exc)
    _basket_plan_file = status_path.parent / "superalpha_basket_plan.json"
    if not _basket_plan_file.exists():
        _basket_plan_file = BASE_DIR / "data_persistence" / "superalpha_basket_plan.json"
    _sa_cand_file = status_path.parent / "superalpha_basket_candidates.json"
    if not _sa_cand_file.exists():
        _sa_cand_file = BASE_DIR / "data_persistence" / "superalpha_basket_candidates.json"
    if _sa_cand_file.exists():
        try:
            _sa_obj = json.loads(_sa_cand_file.read_text(encoding="utf-8"))
            if isinstance(_sa_obj, dict) and int(_sa_obj.get("schema_version") or 1) >= 2:
                _superalpha_basket_count = len(_sa_obj.get("baskets") or [])
                _superalpha_ready_count = int(_sa_obj.get("ready_cohort_count") or 0)
        except Exception as _sa_exc:
            _logger.debug("superalpha_basket_candidates read skipped: %s", _sa_exc)
    elif _basket_plan_file.exists():
        try:
            _b_obj = json.loads(_basket_plan_file.read_text(encoding="utf-8"))
            if isinstance(_b_obj, dict):
                _superalpha_basket_count = int(_b_obj.get("selected_count", 0) or 0)
        except Exception as _exc:
            _logger.debug('Suppressed non-fatal exception: %s', _exc)
    if _cons_active:
        try:
            _p361_tag = "P361_LIVE_DYNAMIC_SLOT_ALLOCATION"
            _ = _p361_tag
            from worldquant_brain.consultant_rules import (
                compute_dynamic_slot_allocation,
                compute_pyramid_coverage,
            )
            _submitted_vault_alphas = _load_submitted_vault_alphas(src)
            _live_cov = compute_pyramid_coverage(_submitted_vault_alphas)
            if isinstance(_live_cov, dict):
                _live_cov_copy = dict(_live_cov)
                if isinstance(_live_cov_copy.get("missing_targets"), list):
                    _live_cov_copy["missing_targets"] = [
                        t
                        for t in _live_cov_copy["missing_targets"]
                        if not any(gm in str(t).upper() for gm in _GM_LOCKED_REGIONS)
                    ]
                _pyramid_cov = _live_cov_copy
            _live_alloc = compute_dynamic_slot_allocation(
                _submitted_vault_alphas,
                unlocked_regions=_regions_unlocked,
                total_slots=8,
            )
            if isinstance(_live_alloc, dict) and _live_alloc.get("exploration_slots"):
                try:
                    _osm_p = Path(__file__).resolve().parents[1] / "data_persistence" / "osmosis_allocation_plan.json"
                    _osm_raw = json.loads(_osm_p.read_text(encoding="utf-8")) if _osm_p.is_file() else {}
                    _osm_gaps = _ds_extract_osmosis_gaps(_osm_raw)
                    _ds_pyr_deficits: dict[str, int] = {}
                    if isinstance(_pyramid_cov, Mapping):
                        for _pk, _pv in _pyramid_cov.items():
                            if isinstance(_pv, Mapping):
                                _pneed = max(0, int(_pv.get("target") or 1) - int(_pv.get("count") or 0))
                                if _pneed > 0:
                                    _ds_pyr_deficits[str(_pk)] = _pneed
                    _ds_prios = _ds_compute_weights(
                        osmosis_gaps=_osm_gaps,
                        pyramid_deficits=_ds_pyr_deficits or None,
                        now_utc=now_utc,
                    )
                    _live_alloc["dispatch_priorities"] = [
                        {"scope": p.scope, "region": p.region, "delay": p.delay, "weight": p.weight, "reason": p.reason}
                        for p in _ds_prios[:8]
                    ]
                except Exception as _ds_exc:
                    _logger.debug("dispatch_scheduler enrichment skipped: %s", _ds_exc)
                _dynamic_slot_allocation = _live_alloc
        except Exception as _exc:
            _logger.debug('Suppressed non-fatal exception: %s', _exc)
    _p219_cum_stats: dict[str, Any] = {}
    try:
        from notifications.line_bot_handler import _update_and_load_cumulative_miner_stats as _p219_upd_cum
        _p219_cum_stats = _p219_upd_cum(
            src.parent,
            dict(miner_stats or {}),
            updated_at_taipei=now_tpe.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        )
    except Exception as _p219_exc:
        _logger.debug("P219 cumulative stats sync skipped: %s", _p219_exc)
    _platform_pyr_cov: dict[str, Any] = {}
    _osm_plan_elig = 0
    _osm_eur_gap_ic = 0
    try:
        _acc_p = BASE_DIR / "data_persistence" / "brain_account_telemetry.json"
        if _acc_p.is_file():
            _acc_obj = json.loads(_acc_p.read_text(encoding="utf-8"))
            if isinstance(_acc_obj, dict):
                _platform_pyr_cov = {
                    "filled_pyramids": int(_acc_obj.get("pyramid_filled") or 0),
                    "total_pyramids": int(_acc_obj.get("pyramid_total") or 211),
                }
        _osm_p2 = BASE_DIR / "data_persistence" / "osmosis_allocation_plan.json"
        if _osm_p2.is_file():
            _osm_obj2 = json.loads(_osm_p2.read_text(encoding="utf-8"))
            if isinstance(_osm_obj2, dict):
                _osm_plan_elig = int(_osm_obj2.get("eligible_scope_count") or 0)
                _eur_b = ((_osm_obj2.get("scopes") or {}).get("EUR_D1") or {})
                if isinstance(_eur_b, dict):
                    _osm_eur_gap_ic = int(_eur_b.get("gap_ic_clean") or 0)
    except Exception as _par_exc:
        _logger.debug("3-way telemetry parity enrichment skipped: %s", _par_exc)
    from worldquant_brain.submission_ledger import classify_pending_candidate as _sl_classify_pending
    _viable_pending_count = sum(
        1
        for _pa in pending_alphas
        if isinstance(_pa, Mapping) and bool(_sl_classify_pending(_pa).get("eligible"))
    )
    payload = {
        "updated_at_utc": now_utc.isoformat(),
        "updated_at_taipei": now_tpe.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "source_db": str(src),
        "consultant_mode": _cons_active,
        "submit_order": _effective_order,
        "regions_unlocked": _regions_unlocked,
        "pyramid_coverage": _pyramid_cov,
        "platform_pyramid_coverage": _platform_pyr_cov,
        "osmosis_eligible_scopes": _osm_plan_elig,
        "osmosis_eur_d1_gap_ic_clean": _osm_eur_gap_ic,
        "superalpha_ready_count": _superalpha_ready_count,
        "superalpha_basket_count": _superalpha_basket_count,
        "dynamic_slot_allocation": _dynamic_slot_allocation,
        "pending_count": len(pending_alphas),
        "viable_pending_count": _viable_pending_count,
        "consultant_reserve_count": consultant_reserve_count,
        "archived_formulas_total": archived_formulas_total,
        "candidate_pool_counts": counts,
        "historical_tried_total": historical_tried_total,
        "historical_reference_counts": historical_ref_counts,
        "pending_alphas": pending_alphas,
        "miner_stats": dict(miner_stats or {}),
        "miner_stats_cumulative": _p219_cum_stats,
    }
    try:
        from quant_core.io_utils import atomic_write_bytes as _atomic_wb

        _payload_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if status_json_path is None and not os.getenv("PYTEST_CURRENT_TEST"):
            try:
                _local_sd = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
                _local_sp = _local_sd / "brain_pending_status.json"
                _atomic_wb(_local_sp, _payload_bytes, max_retries=8)
            except Exception as _lsw_exc:
                _logger.debug("local brain_pending_status write skipped: %s", _lsw_exc)
        _atomic_wb(status_path, _payload_bytes, max_retries=8)
        out["status_written"] = True
        out["pending_count"] = len(pending_alphas)
        try:
            from worldquant_brain.failed_checks_exporter import export_failed_checks_feedback
            fb_res = export_failed_checks_feedback(src, status_path.parent / "failed_checks_feedback.json")
            out["failed_checks_feedback_written"] = True
            stale_ids = [str(_s.get("alpha_id") or "").strip() for _s in (fb_res.get("stale_pending_alphas") or []) if isinstance(_s, dict) and str(_s.get("alpha_id") or "").strip()]
            if stale_ids:
                with managed_connection(src, immediate_write=True) as _st_conn:
                    _ph = ",".join("?" for _ in stale_ids)
                    _st_conn.execute(
                        f"UPDATE qualified_alphas SET submit_status = 'STALE_PENDING_REVIEW' WHERE alpha_id IN ({_ph}) AND UPPER(COALESCE(submit_status, 'PENDING')) = 'PENDING'",
                        stale_ids,
                    )
                    _st_conn.commit()
            out["stale_pending_count"] = len(stale_ids)
            out["recent_failed_count"] = len(fb_res.get("recent_failures") or [])
        except Exception as _fc_exc:
            out["failed_checks_feedback_written"] = False
            _logger.debug("Failed checks feedback export skipped: %s", _fc_exc)
    except Exception as exc:
        print(f"[DRIVE_SYNC_WARN] Status JSON write failed: {exc}")
    return out


def _pop_kb_ev_priority_batch(
    limit: int = 8,
    *,
    state_dir: str | Path | None = None,
    max_per_region: int = 3,
    homogeneous_region: bool = False,
    exclude_regions: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    env_dir = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip()
    if state_dir is not None:
        sdir = Path(state_dir)
    elif env_dir:
        sdir = Path(env_dir)
    elif os.getenv("PYTEST_CURRENT_TEST"):
        return []
    else:
        sdir = Path(r"C:\quant_envs\state") if os.name == "nt" else (Path.home() / ".antigravity_quant_state")
    qdb = sdir / "ev_priority_queue.db"
    if not qdb.is_file():
        return []
    from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue

    q = SQLiteEVPriorityQueue(qdb)
    try:
        rows = q.pop_top_slots(
            n_slots=max(1, min(int(limit), 10)),
            max_per_region=max_per_region,
            homogeneous_region=homogeneous_region,
            exclude_regions=exclude_regions,
        )
    except TypeError:
        rows = q.pop_top_slots(
            n_slots=max(1, min(int(limit), 10)),
            max_per_region=max_per_region,
            homogeneous_region=homogeneous_region,
        )
    finally:
        q.close()
    batch: list[dict[str, Any]] = []
    for r in rows:
        saved_sett = dict(r.get("settings") or {}) if isinstance(r.get("settings"), Mapping) else {}
        reg = str(r.get("region") or saved_sett.get("region") or "USA").strip().upper() or "USA"
        dly = int(r.get("delay") if r.get("delay") is not None else (saved_sett.get("delay") if saved_sett.get("delay") is not None else 1))
        univ = str(r.get("universe") or saved_sett.get("universe") or ("TOP3000" if reg == "USA" else "TOP500")).strip()
        src_tag = str(r.get("source") or "KB_HYPOTHESIS_FACTORY")
        is_full_item = (
            str(saved_sett.get("simulationMode") or "").strip().upper() == "FULL"
            or "FIX_OLD_SIM_REFRESH" in src_tag.upper()
        )
        sett_out: dict[str, Any] = {
            "instrumentType": "EQUITY",
            "region": reg,
            "universe": univ,
            "delay": dly,
            "decay": int(r.get("decay") if r.get("decay") is not None else (saved_sett.get("decay") if saved_sett.get("decay") is not None else 4)),
            "neutralization": str(r.get("neutralization") or saved_sett.get("neutralization") or "SUBINDUSTRY").upper(),
            "truncation": float(r.get("truncation") if r.get("truncation") is not None else (saved_sett.get("truncation") if saved_sett.get("truncation") is not None else 0.04)),
            "pasteurization": str(saved_sett.get("pasteurization") or "ON"),
            "unitHandling": str(saved_sett.get("unitHandling") or "VERIFY"),
            "nanHandling": str(saved_sett.get("nanHandling") or "ON"),
            "language": "FASTEXPR",
            "maxTrade": "ON" if reg in ("ASI", "JPN", "CHN", "KOR", "TWN", "HKG") else str(saved_sett.get("maxTrade") or "OFF"),
            "simulationMode": "FULL" if is_full_item else "QUICK",
        }
        if is_full_item:
            sett_out["testPeriod"] = "P0Y0M"
        batch.append({
            "expression": str(r.get("expression") or "").strip(),
            "dataset_id": str(r.get("dataset_id") or "kb_unified"),
            "stage": "POST_MORTEM_FULL_REFRESH" if is_full_item else "KB_EV_PRIORITY_QUEUE",
            "source": src_tag,
            "job_id": str(r.get("queue_id") or ""),
            "settings": sett_out,
        })
    return [b for b in batch if b["expression"]]


_SUBMODULE_BREAKER_SINGLETON: Any | None = None


def _get_miner_submodule_breaker() -> Any | None:
    global _SUBMODULE_BREAKER_SINGLETON
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    if _SUBMODULE_BREAKER_SINGLETON is not None:
        return _SUBMODULE_BREAKER_SINGLETON
    try:
        from worldquant_brain.crash_guard import SubmoduleCircuitBreaker

        _SUBMODULE_BREAKER_SINGLETON = SubmoduleCircuitBreaker(trip_threshold=3, cooldown_sec=1800.0)
        return _SUBMODULE_BREAKER_SINGLETON
    except Exception as _cb_exc:
        _logger.debug("SubmoduleCircuitBreaker init skipped: %s", _cb_exc)
        return None


def resolve_p570_dispatch_policy(
    *,
    datasets_override: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    src = env if env is not None else os.environ
    raw_mode = str(src.get("BRAIN_LOCAL_FREE_ONLY_AND_AI_DRAIN", "1") or "1").strip().lower()
    local_free_only = (not datasets_override) and (raw_mode not in ("0", "false", "no", "off"))
    raw_fresh = str(src.get("BRAIN_AI_POOL_FRESH_ONLY", "1" if local_free_only else "0") or ("1" if local_free_only else "0")).strip().lower()
    ai_fresh_only = local_free_only and (raw_fresh not in ("0", "false", "no", "off"))
    return {
        "local_free_only": local_free_only,
        "allow_paid_local_stage1": not local_free_only,
        "free_track_cadence_mod": 3,
        "free_track_turn_rem": 2 if local_free_only else None,
        "prefer_ai_on_even_turn": local_free_only,
        "drain_oldest_ai": not ai_fresh_only,
    }


def resolve_p583_free_track_cadence(
    dispatched_turn: int,
    *,
    conserve_mode: bool,
    effective_sims_done: int,
    daily_quota_soft_cap: int = 25000,
    local_free_only: bool = True,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    src = env if env is not None else os.environ
    cap = max(1, int(daily_quota_soft_cap or 25000))
    quota_ratio = float(max(0, int(effective_sims_done or 0))) / float(cap)
    if conserve_mode or quota_ratio >= 0.85:
        return {
            "full_free_turn": True,
            "cadence_mod": 1,
            "quota_ratio": round(quota_ratio, 4),
            "regime": "CONSERVE",
            "tail_padding_enabled": True,
        }
    if quota_ratio >= 0.60:
        cadence_mod = 3 if local_free_only else 2
        return {
            "full_free_turn": (int(dispatched_turn) % cadence_mod) == (cadence_mod - 1),
            "cadence_mod": cadence_mod,
            "quota_ratio": round(quota_ratio, 4),
            "regime": "TIGHTENING",
            "tail_padding_enabled": True,
        }
    try:
        raw_abundant = int(str(src.get("BRAIN_P583_ABUNDANT_FREE_MOD", "10") or "10").strip())
    except ValueError:
        raw_abundant = 10
    cadence_mod = max(3, raw_abundant)
    return {
        "full_free_turn": (int(dispatched_turn) % cadence_mod) == (cadence_mod - 1),
        "cadence_mod": cadence_mod,
        "quota_ratio": round(quota_ratio, 4),
        "regime": "ABUNDANT",
        "tail_padding_enabled": True,
    }


def resolve_p599_dual_track_budget(
    dispatched_turn: int,
    *,
    base_sims_today: int,
    extra_sims_today: int,
    conserve_mode: bool = False,
    target_base: int | None = None,
    target_extra: int | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    src = env if env is not None else os.environ
    t_base = max(1, int(target_base if target_base is not None else (str(src.get("BRAIN_DAILY_TARGET_BASE_SIMS", "5500") or "5500").strip())))
    t_extra = max(1, int(target_extra if target_extra is not None else (str(src.get("BRAIN_DAILY_TARGET_EXTRA_SIMS", "2400") or "2400").strip())))
    b_done = max(0, int(base_sims_today or 0))
    e_done = max(0, int(extra_sims_today or 0))
    base_need = max(0.0, float(t_base - b_done) / float(t_base))
    extra_need = max(0.0, float(t_extra - e_done) / float(t_extra))
    if conserve_mode:
        track = "EXTRA"
        reason = "CONSERVE_MODE"
    elif b_done >= t_base and e_done < t_extra:
        track = "EXTRA"
        reason = "BASE_MET_FINISH_EXTRA"
    elif e_done >= t_extra and b_done < t_base:
        track = "BASE"
        reason = "EXTRA_MET_FINISH_BASE"
    elif b_done < t_base or e_done < t_extra:
        if extra_need > base_need or (int(dispatched_turn) % 10) in (2, 5, 8):
            track = "EXTRA"
            reason = "EXTRA_BEHIND_PACE" if extra_need > base_need else "GUARANTEED_30PCT_EXTRA_CADENCE"
        else:
            track = "BASE"
            reason = "BASE_BEHIND_PACE"
    else:
        track = "EXTRA" if (int(dispatched_turn) % 10) in (2, 5, 8) else "BASE"
        reason = "BOTH_TARGETS_MET_STEADY_70_30"
    return {
        "target_track": track,
        "full_free_turn": track == "EXTRA",
        "prefer_ai_pool": track == "BASE",
        "reason": reason,
        "base_sims_today": b_done,
        "extra_sims_today": e_done,
        "target_base": t_base,
        "target_extra": t_extra,
        "base_need": round(base_need, 4),
        "extra_need": round(extra_need, 4),
    }


def _apply_underutilized_tail_padding(
    batch: list[dict[str, Any]],
    *,
    target_size: int,
    underutil_producer: Any,
    exclude_regions: tuple[str, ...] | set[str] | list[str] = (),
) -> tuple[list[dict[str, Any]], int]:
    if not batch or underutil_producer is None:
        return batch, 0
    lim = max(1, min(10, int(target_size or 10)))
    if len(batch) >= lim:
        return batch, 0
    if not hasattr(underutil_producer, "has_available_catalog") or not underutil_producer.has_available_catalog():
        return batch, 0
    if not hasattr(underutil_producer, "next_padding_items"):
        return batch, 0
    anchor = dict(batch[0].get("settings") or {})
    reg = str(anchor.get("region") or "").strip().upper()
    univ = str(anchor.get("universe") or "").strip().upper()
    raw_dly = anchor.get("delay")
    try:
        dly = int(raw_dly) if raw_dly is not None else 1
    except (TypeError, ValueError):
        return batch, 0
    sim_mode = str(anchor.get("simulationMode") or "QUICK").strip().upper() or "QUICK"
    if not reg or not univ or dly not in (0, 1):
        return batch, 0
    excl_exprs = {str(it.get("expression") or "").strip() for it in batch if isinstance(it, Mapping)}
    pad_items = underutil_producer.next_padding_items(
        region=reg,
        delay=dly,
        universe=univ,
        simulation_mode=sim_mode,
        needed=lim - len(batch),
        exclude_expressions=excl_exprs,
        exclude_regions=exclude_regions,
    )
    if not pad_items:
        return batch, 0
    return list(batch) + list(pad_items), len(pad_items)


def run_headless_miner(
    *,
    duration_minutes: float = 38.0,
    target_queue_depth: int = 6,
    num_workers: int = 1,
    batch_size: int = 5,
    datasets: Sequence[str] | None = None,
    seed_sharpe_threshold: float = 1.15,
    brain_client: BrainClient | None = None,
    vault_db_path: str | Path | None = None,
) -> dict[str, int]:
    """Run standalone Multi-Simulation Two-Stage Alpha Miner.

    Pass duration_minutes=0 for continuous 24/7 daemon mode.
    """
    print(
        f"[MINER_BOOT] pid={os.getpid()} started_utc={datetime.now(timezone.utc).isoformat()} "
        f"workers={num_workers} batch_size={batch_size} duration_min={duration_minutes}",
        flush=True,
    )
    vault = AlphaVault(str(vault_db_path)) if vault_db_path else AlphaVault()
    client = brain_client or BrainClient()
    stats = {
        "mined": 0,
        "batches": 0,
        "completed": 0,
        "seeds_promoted": 0,
        "accepted": 0,
        "rejected": 0,
        "submitted": 0,
        "submit_failed_deleted": 0,
        "refined": 0,
        "failed": 0,
        "genuine_sim_failed": 0,
        "auth_failed": 0,
        "auth_failed_items": 0,
        "parent_failed_batches": 0,
        "rate_limited_failed": 0,
        "quota_free_sims": 0,
        "tail_padded_sims": 0,
        "base_sims_today": 0,
        "extra_sims_today": 0,
        "ai_tuned_sims_today": 0,
        "sims_per_hour_live": 0.0,
        "projected_24h_base": 0,
        "projected_24h_extra": 0,
        "projected_24h_total": 0,
        "consec_zero_batches": 0,
        "last_batch_error": "",
    }
    _session_start_mono = time.monotonic()
    _cum_seed_base = 0
    _cum_seed_extra = 0
    try:
        _cum_p = resolve_region_fields_cache_path().parent / "brain_miner_cumulative_stats.json"
        if _cum_p.is_file():
            _cum_d = json.loads(_cum_p.read_text(encoding="utf-8-sig"))
            _est_today_s = datetime.now(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")
            if str(_cum_d.get("active_day") or "") == _est_today_s:
                _tot_c = _cum_d.get("totals") or {}
                _qf_c = max(0, int(_tot_c.get("quota_free_sims") or 0))
                _comp_c = max(0, int(_tot_c.get("completed") or 0))
                _fail_c = max(0, int(_tot_c.get("failed") or 0))
                _cum_seed_extra = _qf_c
                _cum_seed_base = max(0, _comp_c + _fail_c - _qf_c)
                stats["base_sims_today"] = _cum_seed_base
                stats["extra_sims_today"] = _cum_seed_extra
    except Exception as _cum_exc:
        _logger.debug("cumulative stats seed skipped: %s", _cum_exc)

    if getattr(client, "offline_mode", True):
        print("[ERROR] BRAIN_EMAIL / BRAIN_PASSWORD not configured (offline_mode=True). Exiting.")
        return stats

    _offline_search_cursor = {"idx": int(time.time()) % 100000, "last_ts": 0.0}
    _CALIBRATED_PRESCREEN_REGIONS = ("EUR", "USA", "IND", "DEU", "GLB", "JPN", "CHN")

    def _count_pending_calibrated_prescreened() -> int:
        try:
            with managed_connection(str(vault.db_path), timeout=2.0, readonly=True) as _pc_conn:
                _row = _pc_conn.execute(
                    "SELECT COUNT(*) FROM local_prescreened_alphas "
                    "WHERE status = 'PENDING_API_UNLOCK'"
                ).fetchone()
                return int(_row[0]) if _row else 0
        except Exception:
            return 0

    def _standby_prescreen(max_pending_cap: int = 0) -> int:
        if not get_bool_env("BRAIN_LOCAL_PV_SCREENING", default=True):
            return 0
        if max_pending_cap > 0 and _count_pending_calibrated_prescreened() >= max_pending_cap:
            return 0
        try:
            from worldquant_brain.near_miss_rescuer import run_offline_cooldown_prescreen_cycle
            cur_i = _offline_search_cursor["idx"]
            _offline_search_cursor["idx"] = cur_i + 1
            slice_regs = tuple(
                _CALIBRATED_PRESCREEN_REGIONS[(cur_i * 3 + k) % len(_CALIBRATED_PRESCREEN_REGIONS)]
                for k in range(3)
            )
            res = run_offline_cooldown_prescreen_cycle(
                vault.db_path,
                regions=slice_regs,
                seed_offset=cur_i * 37,
                max_candidates=96,
            )
            enq = int(res.get("enqueued", 0) or 0)
            acc = int(res.get("accepted", 0) or 0)
            if enq > 0 or acc > 0:
                print(
                    f"[OFFLINE_LOCAL_MINER] regions={slice_regs} accepted={acc} enqueued={enq} (ready for next T cookie)",
                    flush=True,
                )
            return enq
        except Exception as _sp_exc:
            _logger.debug("_standby_prescreen skipped: %s", _sp_exc)
            return 0

    if not getattr(client, "is_authenticated", False):
        _is_daemon = float(duration_minutes) <= 0.0
        _auth_sched = (2.0, 4.0) if not _is_daemon else (900.0, 1800.0, 3600.0)
        if not authenticate_with_backoff(
            client,
            backoff_schedule=_auth_sched,
            standby_on_daily_limit=_is_daemon,
            standby_prescreen_fn=_standby_prescreen,
        ):
            print("[ERROR] WorldQuant BRAIN authentication returned False.")
            return stats
    _maybe_sync_consultant_capabilities(client)

    _disc_reg = str(os.getenv("BRAIN_REGION", "USA")).strip().upper() or "USA"
    _disc_univ = str(os.getenv("BRAIN_UNIVERSE", "") or ("TOP3000" if _disc_reg in ("USA", "GLB") else "TOP1200")).strip().upper()
    _cached_reg_fields = load_region_fields_cache(ttl_seconds=86400) if (datasets is None and vault_db_path is None) else {}
    datasets_fields: dict[str, list[str]] = {}
    if isinstance(_cached_reg_fields.get(_disc_reg), dict) and len(_cached_reg_fields[_disc_reg]) >= 3:
        datasets_fields = {
            str(k): [str(f) for f in (v or []) if not is_non_numeric_metadata_field(str(f))]
            for k, v in _cached_reg_fields[_disc_reg].items()
            if v
        }
        datasets_fields = {k: v for k, v in datasets_fields.items() if v}
        if datasets_fields:
            print(f"[CACHE_DATASETS] Reused {len(datasets_fields)} cached dataset(s) for region={_disc_reg} (0 startup /data-fields calls)")

    funnel = TwoStageAlphaFunnel(
        vault.db_path,
        seed_sharpe_threshold=seed_sharpe_threshold,
        max_stage2_variants_per_seed=get_int_env("BRAIN_MAX_STAGE2_VARIANTS", 4),
        stage1_to_stage2_ratio=get_int_env("BRAIN_STAGE1_PER_STAGE2", 2),
    )
    if not datasets_fields:
        if datasets:
            ds_list = list(datasets)
        else:
            try:
                discovered = fetch_available_datasets(client, region=_disc_reg, universe=_disc_univ)
            except TypeError:
                discovered = fetch_available_datasets(client)
            if discovered:
                ds_list = [d["id"] for d in discovered]
                print("[AUTO_DATASETS] Discovered from BRAIN /data-sets (by valueScore & uncrowdedness):", ", ".join(f"{d['id']}(vs={d['value_score']:g},alphas={d['alpha_count']})" for d in discovered[:10]))
            else:
                ds_list = list(DEFAULT_DATASETS)

        for ds_id in ds_list:
            try:
                fields = fetch_dataset_fields(client, ds_id, region=_disc_reg, universe=_disc_univ, limit=80)
            except TypeError:
                fields = fetch_dataset_fields(client, ds_id, limit=80)
            if fields:
                datasets_fields[ds_id] = [str(f) for f in fields if not is_non_numeric_metadata_field(str(f))]
                if datasets_fields[ds_id]:
                    print(f"[DISCOVERY] Dataset {ds_id}: loaded {len(datasets_fields[ds_id])} candidate fields")
                else:
                    datasets_fields.pop(ds_id, None)

        if not _cached_reg_fields:
            _cached_reg_fields = load_region_fields_cache(ttl_seconds=86400)
        if datasets_fields:
            _cached_reg_fields[_disc_reg] = {str(k): list(v) for k, v in datasets_fields.items()}
            save_region_fields_cache(_cached_reg_fields)
        elif _cached_reg_fields and isinstance(_cached_reg_fields.get(_disc_reg), dict):
            datasets_fields = _cached_reg_fields[_disc_reg]
    if not datasets_fields:
        print("[WARN] No dataset fields available to screen. Exiting.")
        return stats

    eff_workers = max(1, int(num_workers))
    _safe_sim_cap = max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or "10")))
    eff_batch = max(2, min(_safe_sim_cap, int(batch_size)))
    infinite = float(duration_minutes) <= 0.0
    deadline = float("inf") if infinite else (time.monotonic() + max(0.05, float(duration_minutes)) * 60.0)
    auto_submit = is_auto_submit_enabled()
    submit_immediately = get_bool_env("BRAIN_SUBMIT_IMMEDIATELY", default=False)
    flush_hour = get_int_env("BRAIN_DAILY_FLUSH_HOUR", 22)
    from worldquant_brain.pre_submission_gate import resolve_effective_daily_submission_cap, verify_four_gate_overfit_probe
    max_daily = resolve_effective_daily_submission_cap()
    enable_local_pv = get_bool_env("BRAIN_LOCAL_PV_SCREENING", default=True)
    allow_pv_dl = get_bool_env("BRAIN_LOCAL_PV_AUTO_DOWNLOAD", default=False)
    local_screener = LocalCrossSectionalScreener() if enable_local_pv else None
    pv_panel_ready = bool(local_screener and local_screener.has_panel())
    if local_screener and not pv_panel_ready and allow_pv_dl:
        pv_panel_ready = local_screener.load_or_fetch_panel(allow_download=True) is not None
    print(
        f"[MINER_CONFIG] vault_db={vault.db_path} auto_submit={auto_submit} "
        f"submit_immediately={submit_immediately} flush_hour={flush_hour} max_daily={max_daily} "
        f"local_pv_screener={enable_local_pv} pv_panel_ready={pv_panel_ready}"
    )
    _last_flush_wait_hour: dict[str, int | None] = {"hour": None}
    _sync_interval = max(30.0, get_float_env("BRAIN_DRIVE_SYNC_INTERVAL_SEC", 180.0))
    _sync_enabled = os.getenv("BRAIN_DRIVE_SYNC_ENABLED", "true").lower() == "true" and vault_db_path is None
    _last_drive_sync: dict[str, float] = {"ts": 0.0}
    _drive_sync_state: dict[str, bool] = {"running": False}

    def _maybe_sync_to_drive(force: bool = False) -> None:
        if not _sync_enabled:
            return
        now_ts = time.monotonic()
        if not force and ((now_ts - _last_drive_sync["ts"]) < _sync_interval or _drive_sync_state["running"]):
            return
        _last_drive_sync["ts"] = now_ts
        if force:
            res = sync_vault_snapshot_to_drive(vault.db_path, miner_stats=stats)
            if res.get("status_written"):
                print(f"[DRIVE_SYNC] Mirrored vault={res.get('db_mirrored')} pending={res.get('pending_count')}")
            return
        _drive_sync_state["running"] = True
        _stats_snap = dict(stats)
        _p444_tel_sess = getattr(client, "session", None)

        def _bg_drive_sync() -> None:
            try:
                res = sync_vault_snapshot_to_drive(vault.db_path, miner_stats=_stats_snap)
                if res.get("status_written"):
                    print(f"[DRIVE_SYNC] Mirrored vault={res.get('db_mirrored')} pending={res.get('pending_count')}", flush=True)
                try:
                    from worldquant_brain.account_telemetry import refresh_brain_account_telemetry
                    from notifications.line_notifier import resolve_local_state_dir
                    refresh_brain_account_telemetry(
                        root=BASE_DIR,
                        state_dir=resolve_local_state_dir(),
                        session=_p444_tel_sess,
                        allow_network=(_p444_tel_sess is not None and not os.getenv("PYTEST_CURRENT_TEST")),
                        ttl_sec=1800.0,
                    )
                except Exception as _tel_exc:
                    _logger.debug("Background account telemetry refresh skipped: %s", _tel_exc)
                _now_hyg = time.monotonic()
                if (_now_hyg - float(_drive_sync_state.get("last_survey_hyg_ts", 0.0))) >= 3600.0:
                    _drive_sync_state["last_survey_hyg_ts"] = _now_hyg
                    try:
                        from worldquant_brain.survey_sync import consolidate_drive_survey_duplicates
                        consolidate_drive_survey_duplicates(BASE_DIR / "BRAIN_官方知識庫與研究紀錄")
                    except Exception as _sh_exc:
                        _logger.debug("Background survey duplicate consolidation skipped: %s", _sh_exc)
            except Exception as _ds_exc:
                _logger.debug("Background drive sync skipped: %s", _ds_exc)
            finally:
                _drive_sync_state["running"] = False

        threading.Thread(target=_bg_drive_sync, name="brain-drive-sync-bg", daemon=True).start()

    _maybe_sync_to_drive(force=True)

    def _remove_from_app_list(alpha_id: str) -> None:
        for a in vault.list_alphas():
            if a.get("brain_alpha_id") == alpha_id or a.get("name") == f"BRAIN_{alpha_id}":
                vault.delete_alpha(int(a["id"]))

    _p392_q_tag = "P392_PERSISTENT_FIELD_QUARANTINE"
    _ = _p392_q_tag
    _quarantined_fields: set[tuple[str, str]] = {
        (_r, "bonus_share_rate")
        for _r in ("USA", "GLB", "EUR", "ASI", "JPN", "GBR", "IND", "DEU", "AMR")
    }
    try:
        with managed_connection(str(vault.db_path), timeout=3.0, readonly=True) as _qinit_conn:
            _qtbls_init = {
                r[0]
                for r in _qinit_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "afv2_quarantine" in _qtbls_init:
                _qcols_init = [str(r[1]) for r in _qinit_conn.execute("PRAGMA table_info(afv2_quarantine)").fetchall() if len(r) > 1]
                _qcol_init = next((c for c in ("field_name", "key", "quarantine_key") if c in _qcols_init), None)
                if _qcol_init:
                    for (_qkey,) in _qinit_conn.execute(
                        f"SELECT {_qcol_init} FROM afv2_quarantine WHERE {_qcol_init} LIKE 'fld:%'"
                    ).fetchall():
                        _parts = str(_qkey or "").split(":", 2)
                        if len(_parts) == 3 and _parts[1].strip() and _parts[2].strip():
                            _quarantined_fields.add((_parts[1].strip().upper(), _parts[2].strip().lower()))
    except Exception as _silent_exc:
        _logger.debug("Suppressed %s at miner_service.py:1559: %s", type(_silent_exc).__name__, _silent_exc)
    _field_missing_counts: dict[str, int] = {}

    def _quarantine_bad_field(tok: str, reason_tag: str, region: str = "ALL") -> None:
        tok_l = str(tok or "").strip().lower()
        reg_u = str(region or "ALL").strip().upper() or "ALL"
        if not tok_l or (reg_u, tok_l) in _quarantined_fields:
            return
        _quarantined_fields.add((reg_u, tok_l))
        _cur_reg = str(funnel.base_settings.get("region") or "USA").strip().upper()
        if reg_u in ("ALL", _cur_reg):
            for _ds_k in list(datasets_fields.keys()):
                _flist = datasets_fields.get(_ds_k) or []
                _kept = [
                    f for f in _flist
                    if str(f).removeprefix("VEC:").strip().lower() != tok_l
                ]
                if len(_kept) != len(_flist):
                    datasets_fields[_ds_k] = _kept
        try:
            with managed_connection(str(vault.db_path), timeout=3.0, immediate_write=True) as _qconn:
                _qconn.execute(
                    "CREATE TABLE IF NOT EXISTS afv2_quarantine (field_name TEXT PRIMARY KEY, reason TEXT, created_at TEXT)"
                )
                _qconn.execute(
                    "INSERT OR IGNORE INTO afv2_quarantine VALUES (?, ?, ?)",
                    (f"fld:{reg_u}:{tok_l}", str(reason_tag or "quarantined"), datetime.now(timezone.utc).isoformat()),
                )
                _qconn.commit()
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at miner_service.py:1589: %s", type(_silent_exc).__name__, _silent_exc)
        print(f"[FIELD_QUARANTINED] Removed '{tok_l}' for region={reg_u} ({reason_tag})", flush=True)

    _afv2_holder: dict[str, Any] = {"engine": None, "catalog": {}, "catalog_loading": False, "tel_last_batch": -5}
    def _handle_batch_results(results: list[dict[str, Any]]) -> bool:
        hit_cooldown = False
        _afv2_ingested_ok = False
        fwer_results = apply_stepwise_cauchy_fwer_gate(results)
        ing: dict[str, Any] = {}
        _ing_delays = (0.3, 0.7, 1.4)
        for _ing_att in range(len(_ing_delays) + 1):
            try:
                ing = funnel.ingest_results(fwer_results)
                break
            except Exception as _ing_exc:
                _ing_msg = str(_ing_exc).lower()
                if ("database is locked" in _ing_msg or "table is locked" in _ing_msg) and _ing_att < len(_ing_delays):
                    _logger.debug("funnel.ingest_results retry %d after sqlite lock: %s", _ing_att + 1, _ing_exc)
                    time.sleep(_ing_delays[_ing_att])
                    continue
                raise
        if "_alpha_factory_v2" in locals() or _afv2_holder.get("engine") is not None:
            _afv2_eng = _afv2_holder.get("engine")
            if _afv2_eng is not None:
                try:
                    _af_ing = _afv2_eng.ingest_results(fwer_results)
                    _afv2_ingested_ok = True
                    stats["seeds_promoted"] += int(_af_ing.get("stage2_enqueued", 0)) + int(_af_ing.get("pairwise_enqueued", 0))
                    if (int(stats["batches"]) - int(_afv2_holder.get("tel_last_batch", -5))) >= 5:
                        _afv2_holder["tel_last_batch"] = int(stats["batches"])
                        _tel = _afv2_eng.telemetry()
                        _tel_msg = (
                            f"[AFV2_TELEMETRY] usable={_tel['usable_alphas']} ({_tel['usable_yield_pct']}%) "
                            f"proj/day={_tel['projected_usable_per_day']} fill={_tel['avg_batch_fill']}/10 "
                            f"mode={_tel['mode']} full_prom={_tel['full_promoted']} s2={_tel['stage2_enqueued']} "
                            f"pw={_tel['pairwise_enqueued']} ds_q={_tel.get('datasets_quarantined', 0)} r429={_tel.get('rate_limited_released', 0)}"
                        )
                        print(_tel_msg, flush=True)
                        _logger.info(_tel_msg)
                except Exception as _af_ing_exc:
                    _logger.debug("P169 AFV2 ingest warning: %s", _af_ing_exc)
        stats["seeds_promoted"] += ing["promoted"]
        stats["rejected"] += ing["rejected"]
        if ing["promoted"] > 0:
            print(f"[NEAR_MISS_PROMOTE] Promoted {ing['promoted']} near-miss seed(s) for fine-tuning")

        batch_completed = 0
        batch_failed = 0
        _batch_hit_rl = False
        _batch_parent_failed = False
        sample_error = ""
        for r in fwer_results:
            if reserve_retest_engine is not None and r.get("job_id"):
                try:
                    _rre_st = "COMPLETED"
                    if not r.get("success"):
                        _rre_err_u = str(r.get("error") or r.get("status") or "").upper()
                        _rre_transient = (
                            str(r.get("status") or "").upper() in ("RATE_LIMITED", "TIMEOUT", "AUTH_FAILED", "DAILY_LIMIT")
                            or any(
                                _tok in _rre_err_u
                                for _tok in (
                                    "429",
                                    "CONCURRENT_SIMULATION",
                                    "TOO MANY REQUESTS",
                                    "MULTI_SIM_TIMEOUT",
                                    "TIMEOUT",
                                    "DAILY_SIM_LIMIT",
                                    "SIMULATION_LIMIT_EXCEEDED",
                                    "DAILY_LIMIT",
                                    "401",
                                    "UNAUTHORIZED",
                                    "AUTH",
                                )
                            )
                        )
                        _rre_st = "PENDING" if _rre_transient else "FAILED"
                    reserve_retest_engine.mark_job_done(str(r.get("job_id")), status=_rre_st)
                except Exception as _rre_done_exc:
                    _logger.debug("reserve_retest_engine.mark_job_done failed: %s", _rre_done_exc)
            if not r.get("success"):
                stats["failed"] += 1
                batch_failed += 1
                err_s = str(r.get("error") or r.get("status") or "").strip()
                _warn_s = str(r.get("sim_warning") or "").strip()
                for _lim_txt in (err_s, _warn_s):
                    _rem_sim = _extract_daily_sim_remaining(_lim_txt)
                    if _rem_sim is not None:
                        _daily_sim_guard["remaining"] = _rem_sim
                        if _rem_sim <= get_int_env("BRAIN_DAILY_SIM_CONSERVE_AT", 60) and not _daily_sim_guard["conserve_mode"]:
                            _daily_sim_guard["conserve_mode"] = True
                            print(f"[DAILY_SIM_CONSERVE] BRAIN remaining daily sims={_rem_sim} <= 300; pausing blind STAGE1 exploration for today EST", flush=True)
                _r_reg = str((r.get("settings") or {}).get("region") or funnel.base_settings.get("region") or "USA").strip().upper()
                _m_unk = re.search(r'unknown variable\s+"([A-Za-z_][A-Za-z0-9_]*)"', err_s, re.IGNORECASE)
                if _m_unk:
                    _quarantine_bad_field(_m_unk.group(1), "unknown_variable", region=_r_reg)
                elif "does not support event inputs" in err_s.lower():
                    _ex_txt = str(r.get("expression") or "")
                    _bf_m = re.search(r"ts_backfill\(\s*(?:vec_[a-z]+\(\s*)?([A-Za-z_][A-Za-z0-9_]*)", _ex_txt, re.IGNORECASE)
                    if _bf_m:
                        _quarantine_bad_field(_bf_m.group(1), "event_input_field", region=_r_reg)
                elif "missing_metrics" in err_s.lower() or "missing sharpe or fitness" in err_s.lower():
                    _ex_txt = str(r.get("expression") or "")
                    _bf_m = re.search(r"ts_backfill\(\s*(?:vec_[a-z]+\(\s*)?([A-Za-z_][A-Za-z0-9_]*)", _ex_txt, re.IGNORECASE)
                    if _bf_m:
                        _fk = _bf_m.group(1).lower()
                        _field_missing_counts[f"{_r_reg}:{_fk}"] = _field_missing_counts.get(f"{_r_reg}:{_fk}", 0) + 1
                        if _field_missing_counts[f"{_r_reg}:{_fk}"] >= 2:
                            _quarantine_bad_field(_fk, "repeated_missing_metrics", region=_r_reg)
                if err_s and not sample_error:
                    sample_error = err_s[:140]
                _st_u = str(r.get("status") or "").strip().upper()
                _err_u = err_s.upper()
                if _st_u == "AUTH_STANDBY":
                    stats["auth_standby"] = int(stats.get("auth_standby", 0)) + 1
                    stats["auth_failed_items"] = int(stats.get("auth_failed_items", 0)) + 1
                    hit_cooldown = True
                elif _st_u in ("AUTH_FAILED", "AUTH_REQUIRED", "UNAUTHENTICATED") or "BIOMETRICS_PERSONA_REQUIRED" in _err_u or "PERSONA_BIOMETRICS_REQUIRED" in _err_u:
                    stats["auth_failed"] = int(stats.get("auth_failed", 0)) + 1
                    stats["auth_failed_items"] = int(stats.get("auth_failed_items", 0)) + 1
                    hit_cooldown = True
                elif _is_rate_or_auth_cooldown(err_s) or _st_u in ("RATE_LIMITED", "OFFLINE"):
                    stats["rate_limited_failed"] = int(stats.get("rate_limited_failed", 0)) + 1
                    stats["rate_limited_items"] = int(stats.get("rate_limited_items", 0)) + 1
                    _batch_hit_rl = True
                    hit_cooldown = True
                elif _st_u == "PARENT_FAILED" or "PARENT_FAILED" in _err_u or "MULTI_SIM_PARENT" in _err_u or "MULTI_SIM_TIMEOUT" in _err_u:
                    _batch_parent_failed = True
                else:
                    stats["genuine_sim_failed"] = int(stats.get("genuine_sim_failed", 0)) + 1
                continue
            stats["completed"] += 1
            batch_completed += 1
            _daily_sim_guard["conc_429_streak"] = 0
            _warn_ok = str(r.get("sim_warning") or "").strip()
            _rem_ok = _extract_daily_sim_remaining(_warn_ok)
            if _rem_ok is not None:
                _daily_sim_guard["remaining"] = _rem_ok
                if _rem_ok <= get_int_env("BRAIN_DAILY_SIM_CONSERVE_AT", 60) and not _daily_sim_guard["conserve_mode"]:
                    _daily_sim_guard["conserve_mode"] = True
                    print(f"[DAILY_SIM_CONSERVE] BRAIN remaining daily sims={_rem_ok} <= 300; pausing blind STAGE1 exploration for today EST", flush=True)
            _r_stage_u = str(r.get("stage") or "").upper()
            if _r_stage_u and any(_kw in _r_stage_u for _kw in ("STAGE2", "REFIN", "RESCUE", "PROMOTE")):
                stats["refined"] += 1
            try:
                from worldquant_brain.shadow_writeback import record_simulation_shadow
                record_simulation_shadow(
                    vault.db_path,
                    expression=str(r.get("expression") or ""),
                    settings=r.get("settings") if isinstance(r.get("settings"), dict) else None,
                    metrics={
                        "sharpe": r.get("sharpe"),
                        "fitness": r.get("fitness"),
                        "turnover": r.get("turnover"),
                        "margin": r.get("margin"),
                        "checks_passed": r.get("checks_passed"),
                    },
                    alpha_id=str(r.get("alpha_id") or "") or None,
                    dataset_id=str(r.get("dataset_id") or ""),
                )
            except Exception as _exc:
                _logger.debug('Suppressed non-fatal exception: %s', _exc)
            alpha_id = r.get("alpha_id")
            sharpe = r.get("sharpe")
            fitness = r.get("fitness")
            turnover = r.get("turnover") if r.get("turnover") is not None else 0.25
            margin = r.get("margin")
            if not alpha_id or sharpe is None or fitness is None:
                continue

            verdict, _reason = classify_verdict(r, near_miss_sharpe=seed_sharpe_threshold)
            norm_margin = normalize_margin_ratio(margin)
            min_margin = get_float_env("BRAIN_MIN_MARGIN", 0.0005)
            fwer_ok = bool(r.get("fwer_passed", True))
            qualified = (
                verdict == "PASSED"
                and fwer_ok
                and (norm_margin is None or norm_margin >= min_margin)
                and vault.passes_qualification(float(sharpe), float(fitness), float(turnover))
            )
            _is_pure_pp_lane = False
            _pp_sett_dly = int((r.get("settings") or {}).get("delay", 1) if (r.get("settings") or {}).get("delay") is not None else 1)
            _pp_lane_min_fit = 0.25 if _pp_sett_dly == 0 else 0.50
            if not qualified and is_consultant_mode():
                try:
                    _pp_to = normalize_turnover_ratio(turnover)
                    _pp_expr = str(r.get("expression") or "").strip()
                    _pp_sett = r.get("settings") or {}
                    _pp_reg = str(_pp_sett.get("region") or "USA").strip().upper() or "USA"
                    _pp_dly = int(_pp_sett.get("delay", 1) if _pp_sett.get("delay") is not None else 1)
                    if _pp_expr and float(sharpe) >= 1.0 and float(fitness) >= _pp_lane_min_fit and (0.01 <= _pp_to <= 0.70):
                        from worldquant_brain.consultant_rules import ACTIVE_POWER_POOL_THEMES, tag_special_alpha_programs
                        _pp_theme_ok = (_pp_reg, _pp_dly) in ACTIVE_POWER_POOL_THEMES
                        if _pp_theme_ok:
                            _pp_lane_tag = tag_special_alpha_programs(_pp_expr, sharpe=float(sharpe), region=_pp_reg)
                            if _pp_lane_tag.get("power_pool_eligible"):
                                _is_pure_pp_lane = True
                except Exception as _pp_lane_exc:
                    _logger.debug("Power Pool mining lane check skipped: %s", _pp_lane_exc)
            if not qualified and not _is_pure_pp_lane:
                continue
            if float(fitness) < (_pp_lane_min_fit if _is_pure_pp_lane else 0.50):
                continue
            _rec_failed_checks = r.get("failed_checks") or []
            from worldquant_brain.throughput_and_prescreen import PreFlightAlphaScreener as _MinerP246Screener
            _has_fatal_is = _MinerP246Screener.has_fatal_quick_check(
                _rec_failed_checks,
                track=("POWER_POOL_PURE" if _is_pure_pp_lane else "REGULAR"),
            )
            if _has_fatal_is:
                print(
                    f"[PRE_SCREEN_FATAL_CHECK] Filtered {alpha_id} (failed_checks={_rec_failed_checks})",
                    flush=True,
                )
                continue

            stats["accepted"] += 1
            _rec_settings = r.get("settings") if isinstance(r.get("settings"), dict) else {}
            vault.save_alpha(
                name=f"BRAIN_{alpha_id}",
                expression=str(r.get("expression") or ""),
                sharpe=float(sharpe),
                fitness=float(fitness),
                turnover=float(turnover),
                margin=float(margin or 0.0),
                region=str(_rec_settings.get("region") or "USA").strip().upper() or "USA",
                universe=str(_rec_settings.get("universe") or "TOP3000").strip().upper() or "TOP3000",
                delay=int(_rec_settings.get("delay", 1) if _rec_settings.get("delay") is not None else 1),
                decay=int(_rec_settings.get("decay", 4) if _rec_settings.get("decay") is not None else 4),
                category=("POWER_POOL_CANDIDATE" if _is_pure_pp_lane else "BRAIN_COMPLETE"),
                notes=f"alpha_id={alpha_id} ({r.get('stage')}/{r.get('dataset_id')}){' [POWER_POOL_PURE]' if _is_pure_pp_lane else ''}",
                status_override="BRAIN_COMPLETE",
                brain_alpha_id=str(alpha_id),
                is_check_status="PASS",
            )
            from worldquant_brain.pre_submission_gate import is_quick_simulation as _is_quick_sim
            _is_quick_pass = _is_quick_sim({"settings": _rec_settings, "simulationMode": r.get("simulationMode")}) or (
                str(r.get("stage") or "").upper() == "STAGE1" and is_consultant_mode()
            )
            if _is_quick_pass:
                _q_reg = str(_rec_settings.get("region") or "USA").strip().upper() or "USA"
                _q_sh = float(sharpe or 0.0)
                _q_fit = float(fitness or 0.0)
                _q_to_raw = float(turnover or 0.0)
                _q_to = _q_to_raw / 100.0 if 2.0 < _q_to_raw <= 100.0 else _q_to_raw
                if _is_pure_pp_lane:
                    if _q_sh < 1.10 or _q_fit < _pp_lane_min_fit or not (0.01 <= _q_to <= 0.70):
                        print(f"[STAGE2_PP_QUICK_FILTERED] Skipped {alpha_id} (Sharpe={_q_sh:.2f}, Fit={_q_fit:.2f}, TO={_q_to:.4f})", flush=True)
                        continue
                elif _q_sh < float(os.getenv("BRAIN_QUICK_PROMOTE_SHARPE", "1.50") or "1.50") or _q_fit < float(os.getenv("BRAIN_QUICK_PROMOTE_FITNESS", "0.90") or "0.90") or not (0.01 <= _q_to <= (0.40 if str(_q_reg).upper() == "IND" else 0.55)):
                    if _q_sh >= 1.35 and _q_fit >= 0.80 and (0.01 <= _q_to <= 0.70) and hasattr(funnel, "enqueue_stage2_variants"):
                        try:
                            _enq_nm = funnel.enqueue_stage2_variants(r)
                            if _enq_nm > 0:
                                stats["seeds_promoted"] += _enq_nm
                                print(f"[STAGE2_QUICK_RESCUE] Routed borderline {alpha_id} (Sh={_q_sh:.2f}, Fit={_q_fit:.2f}) -> {_enq_nm} Stage2 rescue variant(s)", flush=True)
                                continue
                        except Exception as _qr_exc:
                            _logger.debug("Quick borderline rescue skipped: %s", _qr_exc)
                    print(f"[STAGE2_QUICK_FILTERED_LOW_RETENTION] Skipped {alpha_id} (Sharpe={_q_sh:.2f}, Fitness={_q_fit:.2f}, TO={_q_to:.4f})", flush=True)
                    continue
                _full_sett = dict(_rec_settings)
                _full_sett["simulationMode"] = "FULL"
                _full_sett["testPeriod"] = "P0Y0M"
                _full_sett.pop("test_period", None)
                if _afv2_ingested_ok:
                    continue
                _persisted_promote = False
                if reserve_retest_engine is not None and hasattr(reserve_retest_engine, "enqueue_job"):
                    try:
                        reserve_retest_engine.enqueue_job(
                            expression=str(r.get("expression") or ""),
                            settings=_full_sett,
                            job_type="STAGE2_FULL_PROMOTE",
                            priority=99.0,
                            source_alpha_id=str(alpha_id),
                        )
                        _persisted_promote = True
                    except Exception as _enq_exc:
                        _logger.debug("reserve_retest_engine.enqueue_job failed: %s", _enq_exc)
                if not _persisted_promote:
                    stage2_full_promote_queue.append(
                        {
                            "expression": str(r.get("expression") or ""),
                            "settings": _full_sett,
                            "stage": "STAGE2_FULL_PROMOTE",
                            "dataset_id": str(r.get("dataset_id") or "quick_promote"),
                            "source_quick_alpha_id": str(alpha_id),
                        }
                    )
                print(
                    f"[STAGE2_FULL_PROMOTE_QUEUED] Quick alpha {alpha_id} (Sharpe={sharpe:.2f}, Fitness={fitness:.2f}) "
                    "queued for mandatory FULL 10Y IS simulation (blocked from direct reserve/submit)",
                    flush=True,
                )
                continue
            if auto_submit:
                _skip_local_corr = False
                _skip_local_reason = ""
                if not getattr(client, "offline_mode", True) and (hasattr(client, "check_local_corr_firewall") or hasattr(client, "check_local_active_self_correlation")):
                    try:
                        _reg = str((r.get("settings") or {}).get("region") or "USA").upper()
                        _dly_chk = int((r.get("settings") or {}).get("delay", 1) if (r.get("settings") or {}).get("delay") is not None else 1)
                        _sc_thresh = 0.70
                        if is_consultant_mode():
                            try:
                                from worldquant_brain.consultant_rules import tag_special_alpha_programs
                                _ptag = tag_special_alpha_programs(
                                    str(r.get("expression") or ""),
                                    sharpe=float(sharpe or 0.0),
                                    region=_reg,
                                )
                                if _ptag.get("power_pool_eligible"):
                                    _sc_thresh = 0.50
                            except Exception as _exc:
                                _logger.debug('Suppressed non-fatal exception: %s', _exc)
                        if hasattr(client, "check_local_corr_firewall"):
                            _lcf = client.check_local_corr_firewall(
                                str(alpha_id),
                                region=_reg,
                                delay=_dly_chk,
                                self_threshold=_sc_thresh,
                                prod_cluster_threshold=0.78,
                            )
                            if isinstance(_lcf, dict) and _lcf.get("blocked"):
                                _skip_local_corr = True
                                _skip_local_reason = str(_lcf.get("block_reason") or "LOCAL_CORR_FIREWALL")
                        else:
                            _lsc = client.check_local_active_self_correlation(str(alpha_id), region=_reg, threshold=_sc_thresh)
                            if isinstance(_lsc, dict) and _lsc.get("blocked"):
                                _skip_local_corr = True
                                _skip_local_reason = f"local_corr={_lsc.get('max_corr')} vs {_lsc.get('matched_alpha_id')}"
                        if _skip_local_corr:
                            print(
                                f"[LOCAL_CORR_FIREWALL_SKIP] Alpha {alpha_id} skipped staging: {_skip_local_reason}",
                                flush=True,
                            )
                            if hasattr(funnel, "enqueue_decorrelation_rescue"):
                                _dc_n = funnel.enqueue_decorrelation_rescue(
                                    expression=str(r.get("expression") or ""),
                                    settings=r.get("settings") if isinstance(r.get("settings"), dict) else None,
                                    dataset_id=str(r.get("dataset_id") or ""),
                                    probe=str(r.get("probe") or ""),
                                    priority_sharpe=abs(float(sharpe)),
                                )
                                if _dc_n > 0:
                                    print(f"[DECORR_RESCUE_QUEUED] Enqueued {_dc_n} de-correlation variant(s) for {alpha_id}")
                    except Exception as _exc:
                        _logger.debug('Suppressed non-fatal exception: %s', _exc)
                if _skip_local_corr:
                    if hasattr(client, "archive_qualified_alpha"):
                        client.archive_qualified_alpha(
                            str(alpha_id),
                            str(r.get("expression") or ""),
                            float(sharpe),
                            float(fitness),
                            float(turnover),
                            float(margin or 0.0),
                            settings=r.get("settings") if isinstance(r.get("settings"), dict) else None,
                            returns=float(r.get("returns") or 0.0),
                            drawdown=float(r.get("drawdown") or 0.0),
                            submit_status="LOCAL_CORR_ARCHIVED",
                            source="MINER_LOCAL_CORR",
                        )
                else:
                    _st_res = client.stage_candidate_for_daily_selection(
                        str(alpha_id),
                        str(r.get("expression") or ""),
                        float(sharpe),
                        float(fitness),
                        float(turnover),
                        float(margin or 0.0),
                        settings=r.get("settings") if isinstance(r.get("settings"), dict) else None,
                        returns=float(r.get("returns") or 0.0),
                        drawdown=float(r.get("drawdown") or 0.0),
                        source="MINER",
                        failed_checks=_rec_failed_checks,
                    )
                    if _st_res == "CONSULTANT_RESERVE":
                        print(f"[CONSULTANT_RESERVE_SAVED] Alpha {alpha_id} ({r.get('stage')}) Sharpe={sharpe:.2f} Fitness={fitness:.2f} protected for Consultant")
                    else:
                        print(f"[PENDING_STAGED] Alpha {alpha_id} ({r.get('stage')}) Sharpe={sharpe:.2f} Fitness={fitness:.2f}")
            else:
                if hasattr(client, "archive_qualified_alpha"):
                    _arch_res = client.archive_qualified_alpha(
                        str(alpha_id),
                        str(r.get("expression") or ""),
                        float(sharpe),
                        float(fitness),
                        float(turnover),
                        float(margin or 0.0),
                        settings=r.get("settings") if isinstance(r.get("settings"), dict) else None,
                        returns=float(r.get("returns") or 0.0),
                        drawdown=float(r.get("drawdown") or 0.0),
                        source="MINER_AUTO_SUBMIT_OFF",
                    )
                    if _arch_res == "CONSULTANT_RESERVE":
                        print(f"[CONSULTANT_RESERVE_ARCHIVED] Alpha {alpha_id} ({r.get('stage')}) Sharpe={sharpe:.2f} Fitness={fitness:.2f} archived (auto_submit=false)")
                    else:
                        print(f"[QUALIFIED_ARCHIVED] Alpha {alpha_id} ({r.get('stage')}) Sharpe={sharpe:.2f} Fitness={fitness:.2f} tier={_arch_res} archived (auto_submit=false)")

        err_suffix = f" | sample_err={sample_error}" if (batch_failed > 0 and sample_error) else ""
        _transient_status_set = ("RATE_LIMITED", "TIMEOUT", "AUTH_FAILED", "OFFLINE", "AUTH_REQUIRED", "UNAUTHENTICATED", "DAILY_LIMIT")
        _transient_err_toks = (
            "429",
            "concurrent_simulation",
            "too many requests",
            "multi_sim_timeout",
            "timeout",
            "daily_sim_limit",
            "simulation_limit_exceeded",
            "daily_limit",
            "401",
            "unauthorized",
            "auth",
        )
        _ait_release_hashes: list[str] = []
        _evq_release_ids: list[str] = []
        for _tr in results:
            if not isinstance(_tr, Mapping) or _tr.get("success"):
                continue
            _tr_st = str(_tr.get("status") or "").upper()
            _tr_err = str(_tr.get("error") or "").lower()
            _is_tr_fail = (_tr_st in _transient_status_set) or any(_tok in _tr_err for _tok in _transient_err_toks)
            if not _is_tr_fail:
                continue
            _thash = str(_tr.get("ai_tuned_hash") or "").strip()
            if _thash:
                _ait_release_hashes.append(_thash)
            _tjid = str(_tr.get("job_id") or "").strip()
            if _tjid and str(_tr.get("stage") or "").upper() in ("KB_EV_PRIORITY_QUEUE", "POST_MORTEM_FULL_REFRESH"):
                _evq_release_ids.append(_tjid)
        if _ait_release_hashes:
            try:
                from worldquant_brain.ai_tuned_pool_loader import release_unsimulated_ai_tuned
                _ait_rel = release_unsimulated_ai_tuned(vault.db_path, _ait_release_hashes)
                if _ait_rel > 0:
                    _logger.info("[AI_TUNED_POOL] Released %d transiently failed candidate(s) for retry", _ait_rel)
            except Exception as _ait_rel_exc:
                _logger.debug("release_unsimulated_ai_tuned skipped: %s", _ait_rel_exc)
        if _evq_release_ids:
            try:
                _evq_rel_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
                _evq_rel_db = _evq_rel_dir / "ev_priority_queue.db"
                if _evq_rel_db.is_file():
                    from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue as _RelEvq
                    _rel_evq_obj = _RelEvq(_evq_rel_db)
                    try:
                        _evq_rel_n = _rel_evq_obj.requeue_ids(_evq_release_ids)
                        if _evq_rel_n > 0:
                            _logger.info("[KB_EV_PRIORITY_QUEUE] Requeued %d transiently failed candidate(s) for retry", _evq_rel_n)
                    finally:
                        _rel_evq_obj.close()
            except Exception as _evq_rel_exc:
                _logger.debug("EVQ transient requeue skipped: %s", _evq_rel_exc)
        try:
            from worldquant_brain.underutilized_free_track import (
                count_verified_quota_free_items as _cnt_qf_items,
                is_verified_quota_free_batch as _is_qf_b_res,
            )
            _qf_added = 0
            if fwer_results:
                _qf_n = _cnt_qf_items(results, exclude_rate_limited=True)
                if _qf_n > 0:
                    _qf_added = int(_qf_n)
                    stats["quota_free_sims"] = int(stats.get("quota_free_sims", 0)) + _qf_added
                elif _is_qf_b_res(fwer_results):
                    _qf_added = int(batch_completed) + int(batch_failed)
                    stats["quota_free_sims"] = int(stats.get("quota_free_sims", 0)) + _qf_added
            from worldquant_brain.pipeline_v2.ai_pool_scheduler import count_ai_tuned_completions as _p619_count_ai
            _ai_added = _p619_count_ai(results)
            stats["ai_tuned_sims_today"] = int(stats.get("ai_tuned_sims_today", 0)) + int(_ai_added)
            _tot_sess_eff = max(0, int(stats["completed"]) + int(stats["failed"]) - int(stats.get("rate_limited_failed", 0)) - int(stats.get("auth_failed_items", 0)))
            _qf_sess = max(0, int(stats.get("quota_free_sims", 0)))
            _base_sess = max(0, _tot_sess_eff - _qf_sess)
            stats["extra_sims_today"] = int(_cum_seed_extra) + _qf_sess
            stats["base_sims_today"] = int(_cum_seed_base) + _base_sess
            _elapsed_h = max(1.0 / 360.0, (time.monotonic() - _session_start_mono) / 3600.0)
            stats["sims_per_hour_live"] = round(_tot_sess_eff / _elapsed_h, 1)
            stats["projected_24h_base"] = int(round((_base_sess / _elapsed_h) * 24.0))
            stats["projected_24h_extra"] = int(round((_qf_sess / _elapsed_h) * 24.0))
            stats["projected_24h_total"] = int(round((_tot_sess_eff / _elapsed_h) * 24.0))
        except Exception as _qf_cnt_exc:
            _logger.debug("quota_free_sims counter update skipped: %s", _qf_cnt_exc)
        if _batch_parent_failed:
            stats["parent_failed_batches"] = int(stats.get("parent_failed_batches", 0)) + 1
        _batch_msg = (
            f"[BATCH_RESULT] batch_size={len(results)} (ok={batch_completed}, fail={batch_failed}) | totals: mined={stats['mined']} "
            f"completed={stats['completed']} failed={stats['failed']} genuine_fail={int(stats.get('genuine_sim_failed', 0))} "
            f"auth_fail_items={int(stats.get('auth_failed_items', 0))} parent_fail_b={int(stats.get('parent_failed_batches', 0))} "
            f"qf={int(stats.get('quota_free_sims', 0))} accepted={stats['accepted']} submitted={stats['submitted']}{err_suffix}"
        )
        if _batch_hit_rl:
            stats["rate_limited_batches"] = int(stats.get("rate_limited_batches", 0)) + 1
        print(_batch_msg)
        _logger.info(_batch_msg)
        all_rate_limited = (
            batch_completed == 0
            and batch_failed > 0
            and all(
                str(r.get("status") or "").upper() == "RATE_LIMITED"
                or "429" in str(r.get("error") or "").lower()
                or "too many requests" in str(r.get("error") or "").lower()
                or "concurrent_simulation" in str(r.get("error") or "").lower()
                for r in results
                if not r.get("success")
            )
        )
        _timeout_cnt_all = sum(
            1
            for r in results
            if (not r.get("success"))
            and "MULTI_SIM_TIMEOUT" in str(r.get("error") or r.get("status") or "").upper()
        )
        _batch_res_regs = {
            str(((r.get("settings") or {}).get("region") if isinstance(r.get("settings"), Mapping) else r.get("region")) or "").strip().upper()
            for r in results
            if isinstance(r, Mapping)
        } - {""}
        _majority_timeout_all = batch_failed > 0 and _timeout_cnt_all >= max(1, (len(results) + 1) // 2)
        if _majority_timeout_all:
            _timeout_backoff["remaining"] = 2
            _timeout_backoff["cap"] = max(4, min(int(_timeout_backoff.get("cap", 6)), max(4, len(results) - 2)))
            _timeout_backoff_regions.update(_batch_res_regs)
        elif batch_completed > 0 and _timeout_backoff["remaining"] > 0:
            if (not _timeout_backoff_regions) or bool(_batch_res_regs & _timeout_backoff_regions):
                _timeout_backoff["remaining"] = max(0, int(_timeout_backoff["remaining"]) - 1)
                if batch_completed >= 4:
                    _timeout_backoff["cap"] = min(8, int(_timeout_backoff.get("cap", 6)) + 2)
                if _timeout_backoff["remaining"] == 0:
                    _timeout_backoff["cap"] = max(6, min(8, eff_batch))
                    _timeout_backoff_regions.clear()
        if _underutil_producer is not None and results and hasattr(_underutil_producer, "quarantine_dataset"):
            _uf_ds_stats: dict[tuple[str, int, str], list[int]] = {}
            for _ur in results:
                if not isinstance(_ur, Mapping):
                    continue
                _u_stg = str(_ur.get("stage") or "").upper()
                if not _u_stg.startswith("UNDERUTILIZED_FREE"):
                    continue
                _u_s = _ur.get("settings") if isinstance(_ur.get("settings"), Mapping) else {}
                _u_reg = str(_u_s.get("region") or _ur.get("region") or "").strip().upper()
                try:
                    _u_dly = int(_u_s.get("delay") if _u_s.get("delay") is not None else 1)
                except (TypeError, ValueError):
                    _u_dly = 1
                _u_ds = str(_ur.get("dataset_id") or "").strip().lower()
                if not _u_reg or not _u_ds:
                    continue
                _rec = _uf_ds_stats.setdefault((_u_reg, _u_dly, _u_ds), [0, 0])
                _rec[0] += 1
                _u_err = str(_ur.get("error") or _ur.get("status") or "").upper()
                if (not _ur.get("success")) and ("TOO MUCH RESOURCE" in _u_err or "MULTI_SIM_TIMEOUT" in _u_err):
                    _rec[1] += 1
            for (_q_reg, _q_dly, _q_ds), (_q_tot, _q_bad) in _uf_ds_stats.items():
                if _q_tot >= 2 and _q_bad * 2 >= _q_tot:
                    _underutil_producer.quarantine_dataset(_q_reg, _q_dly, _q_ds)
                    _logger.warning("[P601_UF_QUARANTINE] Quarantined (%s, D%d, %s) bad=%d/%d", _q_reg, _q_dly, _q_ds, _q_bad, _q_tot)
        if batch_completed == 0 and batch_failed > 0:
            if all_rate_limited:
                _consec_429["count"] += 1
                hit_cooldown = True
                _aimd["cap"], _aimd["clean_streak"] = update_aimd_concurrency(
                    _aimd["cap"], _aimd["clean_streak"], hit_rate_limit=True, max_cap=eff_workers
                )
            else:
                _consec_zero["count"] += 1
                _consec_zero["last_err"] = sample_error
                stats["consec_zero_batches"] = int(_consec_zero["count"])
                if sample_error:
                    stats["last_batch_error"] = str(sample_error)[:240]
        elif batch_completed > 0:
            _timeout_cnt_p = sum(
                1
                for r in results
                if (not r.get("success"))
                and "MULTI_SIM_TIMEOUT" in str(r.get("error") or r.get("status") or "").upper()
            )
            _majority_timeout = _timeout_cnt_p >= max(1, (len(results) + 1) // 2)
            _any_429 = batch_failed > 0 and any(
                str(r.get("status") or "").upper() == "RATE_LIMITED"
                or "429" in str(r.get("error") or "").lower()
                or "concurrent_simulation" in str(r.get("error") or "").lower()
                or "too many requests" in str(r.get("error") or "").lower()
                for r in results
                if not r.get("success")
            )
            _consec_zero["count"] = 0
            _consec_zero["reauth_attempts"] = 0
            _consec_zero["non_auth_recoveries"] = 0
            stats["consec_zero_batches"] = 0
            stats["last_batch_error"] = ""
            if _any_429:
                _consec_429["count"] += 1
                hit_cooldown = True
            else:
                _consec_429["count"] = 0
            _aimd["cap"], _aimd["clean_streak"] = update_aimd_concurrency(
                _aimd["cap"],
                _aimd["clean_streak"],
                hit_rate_limit=bool(_any_429),
                max_cap=eff_workers,
            )
        return hit_cooldown

    _last_harvest_ts: dict[str, float] = {"ts": 0.0}

    def _flush_pending_if_due() -> None:
        if not auto_submit:
            stats["last_flush_summary"] = {"at_utc": datetime.now(timezone.utc).isoformat(), "note": "AUTO_SUBMIT_OFF", "submitted": 0}
            return
        taipei_now = datetime.now(timezone(timedelta(hours=8)))
        _p315_today_cnt = client.get_daily_submission_count()
        if _p315_today_cnt >= max_daily:
            _p595_pp_cap = 2
            _p595_pp_today = 0
            try:
                from worldquant_brain.pre_submission_gate import resolve_effective_power_pool_daily_quota as _res_pp_q
                _p595_pp_cap = _res_pp_q()
                if hasattr(client, "get_daily_submission_breakdown"):
                    _p595_bd = client.get_daily_submission_breakdown()
                    _p595_pp_today = int(_p595_bd.get("power_pool_pure") or 0)
            except Exception as _ppq_exc:
                _logger.debug("PP daily quota check fallback: %s", _ppq_exc)
            if _p595_pp_today >= _p595_pp_cap:
                _prev_fs = stats.get("last_flush_summary") if isinstance(stats.get("last_flush_summary"), dict) else {}
                _now_utc = datetime.now(timezone.utc)
                _prev_at = str(_prev_fs.get("at_utc") or "")
                _keep_at = (
                    _prev_at
                    if str(_prev_fs.get("note") or "") == "DAILY_QUOTA_FULL" and _prev_at[:10] == _now_utc.strftime("%Y-%m-%d")
                    else _now_utc.isoformat()
                )
                stats["last_flush_summary"] = {
                    "at_utc": _keep_at,
                    "note": "DAILY_QUOTA_FULL",
                    "submitted_today": _p315_today_cnt,
                    "max_daily": max_daily,
                    "power_pool_pure_today": _p595_pp_today,
                    "power_pool_pure_cap": _p595_pp_cap,
                }
                return
        if not submit_immediately and flush_hour >= 0 and taipei_now.hour < flush_hour:
            stats["last_flush_summary"] = {"at_utc": datetime.now(timezone.utc).isoformat(), "note": f"FLUSH_WAITING_HOUR<{flush_hour}", "submitted_today": _p315_today_cnt, "max_daily": max_daily}
            if _last_flush_wait_hour["hour"] != taipei_now.hour:
                _last_flush_wait_hour["hour"] = taipei_now.hour
                print(
                    f"[FLUSH_WAITING] Taipei time {taipei_now.strftime('%H:%M')} < "
                    f"BRAIN_DAILY_FLUSH_HOUR={flush_hour}; staged alphas remain in candidate pool "
                    f"(set BRAIN_SUBMIT_IMMEDIATELY=true or BRAIN_DAILY_FLUSH_HOUR=-1 to submit right away)"
                )
            return
        if hasattr(client, "harvest_unsubmitted_candidates") and (time.monotonic() - _last_harvest_ts["ts"] >= 900.0):
            _last_harvest_ts["ts"] = time.monotonic()
            try:
                harvested = client.harvest_unsubmitted_candidates(limit=50)
                if harvested > 0:
                    print(f"[BACKLOG_HARVESTED] Staged {harvested} qualified UNSUBMITTED alpha(s) from BRAIN for auto-submit")
            except Exception as _hexc:
                print(f"[BACKLOG_HARVEST_WARN] {_hexc}")
        _pending_full_retests = 0
        if reserve_retest_engine is not None and getattr(reserve_retest_engine, "db_path", None):
            try:
                import sqlite3 as _p120_sq
                with _p120_sq.connect(str(reserve_retest_engine.db_path), timeout=5.0) as _p120_c:
                    _p120_row = _p120_c.execute(
                        "SELECT COUNT(*) FROM reserve_retest_queue WHERE status = 'PENDING' AND job_type = 'STAGE2_FULL_PROMOTE'"
                    ).fetchone()
                    _pending_full_retests = int(_p120_row[0]) if _p120_row else 0
            except Exception as _p120_exc:
                _logger.debug("pending STAGE2_FULL_PROMOTE count query skipped: %s", _p120_exc)
                _pending_full_retests = 0
        _allow_flush_during_retest = os.getenv("BRAIN_ALLOW_FLUSH_DURING_RETEST", "true").strip().lower() in ("1", "true", "yes")
        if _pending_full_retests > 0 and not _allow_flush_during_retest:
            print(
                f"[FLUSH_DEFERRED_FOR_FULL_SIM] Holding daily submit until {_pending_full_retests} pending FULL 10Y retest job(s) complete.",
                flush=True,
            )
            flushed = []
        else:
            if _pending_full_retests > 0:
                print(
                    f"[P137_FLUSH_UNBLOCKED] Proceeding with daily submit alongside {_pending_full_retests} pending STAGE2 retest(s).",
                    flush=True,
                )
            _p368_db = (
                getattr(client, "vault_db_path", None)
                or getattr(client, "db_path", None)
                or (getattr(reserve_retest_engine, "db_path", None) if reserve_retest_engine is not None else None)
            )
            if not _p368_db:
                _p368_sdir = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip()
                _p368_db = (Path(_p368_sdir) / "alpha_vault.db") if _p368_sdir else (BASE_DIR / "data_persistence" / "alpha_vault.db")
            _p368_n = _backfill_archived_elites_into_pending(_p368_db, max_promote=12)
            if _p368_n > 0:
                print(f"[P368_ARCHIVE_BACKFILL] Promoted {_p368_n} qualified FULL archive elite(s) into PENDING", flush=True)
            flushed = client.flush_daily_candidates(max_daily_submissions=max_daily)
        _p315_f_sub = 0
        _p315_f_tr = 0
        _p315_f_qb = 0
        _p315_f_rej = 0
        _p315_f_reasons: list[str] = []
        for sr in (flushed or []):
            if sr.get("success"):
                _p315_f_sub += 1
            else:
                _p315_st = str(sr.get("status") or "SUBMIT_ERROR")
                if _p315_st == "CONSULTANT_POOL_QUOTA_BLOCKED":
                    _p315_f_qb += 1
                elif _p315_st in ("SUBMIT_TRANSIENT_ERROR", "AUTH_FAILED", "OFFLINE", "DAILY_QUOTA_REACHED"):
                    _p315_f_tr += 1
                else:
                    _p315_f_rej += 1
                _p315_rsn = f"{_p315_st}:{str(sr.get('error') or '')[:90]}"
                if _p315_rsn not in _p315_f_reasons and len(_p315_f_reasons) < 3:
                    _p315_f_reasons.append(_p315_rsn)
        _p318_flush_dbg = getattr(client, "_last_flush_debug", None)
        _p593_dbg_d = _p318_flush_dbg if isinstance(_p318_flush_dbg, dict) else {}
        stats["last_flush_summary"] = {
            "at_utc": datetime.now(timezone.utc).isoformat(),
            "attempted": len(flushed or []),
            "submitted": _p315_f_sub,
            "rejected": _p315_f_rej,
            "transient": _p315_f_tr,
            "quota_blocked": _p315_f_qb,
            "power_pool_pure_today": int(_p593_dbg_d.get("power_pool_pure_today") or 0),
            "superalpha_today": int(_p593_dbg_d.get("superalpha_today") or 0),
            "total_submitted_today": int(_p593_dbg_d.get("total_submitted_today") or _p593_dbg_d.get("already_today") or 0),
            "top_reasons": _p315_f_reasons,
            "debug": _p318_flush_dbg if isinstance(_p318_flush_dbg, dict) else {},
            "note": (
                "OK"
                if _p315_f_sub > 0
                else (
                    "SUBMIT_PACING_COOLDOWN"
                    if (not flushed and isinstance(_p318_flush_dbg, dict) and _p318_flush_dbg.get("stage") == "SUBMIT_PACING_COOLDOWN")
                    else (
                        "ALL_ELIGIBLE_FILTERED"
                        if (not flushed and isinstance(_p318_flush_dbg, dict) and int(_p318_flush_dbg.get("eligible_count") or 0) > 0)
                        else ("EMPTY_ELIGIBLE" if not flushed else "ZERO_SUBMITTED")
                    )
                )
            ),
        }
        for sr in (flushed or []):
            aid = str(sr.get("alpha_id") or "")
            if sr.get("success"):
                stats["submitted"] += 1
                funnel.mark_submitted(alpha_id=aid)
                _remove_from_app_list(aid)
                if hasattr(client, "cache_submitted_alpha_pnl"):
                    try:
                        client.cache_submitted_alpha_pnl(
                            aid,
                            region=str(sr.get("region") or "USA"),
                            delay=int(sr.get("delay") if sr.get("delay") is not None else 1),
                            is_power_pool=str(sr.get("submission_type") or "").upper().startswith("POWER_POOL"),
                        )
                    except Exception as _exc:
                        _logger.debug('Suppressed non-fatal exception: %s', _exc)
                print(f"[FLUSH_SUBMITTED] Alpha {aid} submitted & removed from pending list")
            else:
                st = str(sr.get("status") or "SUBMIT_ERROR")
                reason = str(sr.get("error") or ", ".join(sr.get("failed_checks") or []) or st)
                permanent_fail = (st in ("SUBMIT_REJECTED", "SUBMISSION_CHECK_FAILED")) and not bool(sr.get("retryable"))
                if not permanent_fail:
                    print(f"[FLUSH_TRANSIENT_KEEP] Alpha {aid} kept PENDING ({st}: {reason})")
                    if (
                        st in ("DAILY_QUOTA_REACHED", "OFFLINE", "AUTH_FAILED")
                        or bool(sr.get("server_quota_exhausted"))
                        or "regular_submission" in reason.lower()
                    ):
                        break
                    continue
                _reason_u = reason.upper()
                if "OLD_SIMULATION" in _reason_u or "CLUSTER_TEST=ERROR" in _reason_u:
                    _remove_from_app_list(aid)
                    print(f"[FLUSH_EXPIRED_REMOVED] Alpha {aid} retired without poisoning RL ({reason})")
                    continue
                funnel.mark_submit_failed(alpha_id=aid, reason=f"{st}:{reason}")
                _remove_from_app_list(aid)
                stats["submit_failed_deleted"] += 1
                print(f"[FLUSH_FAILED_REMOVED] Alpha {aid} permanently rejected ({reason})")

    _consec_zero: dict[str, Any] = {"count": 0, "last_err": "", "reauth_attempts": 0}
    _consec_429: dict[str, int] = {"count": 0}
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz
    _est_tz = _tz(_td(hours=-5))
    def _current_est_date() -> str:
        return _dt.now(_tz.utc).astimezone(_est_tz).strftime("%Y-%m-%d")
    _daily_sim_guard: dict[str, Any] = {
        "est_date": _current_est_date(),
        "remaining": None,
        "conserve_mode": False,
        "conc_429_streak": 0,
    }
    _known_bad_exact: set[tuple[str, str]] = set()
    try:
        import json as _kbad_json
        with managed_connection(str(vault.db_path), timeout=3.0, readonly=True) as _kbad_conn:
            _kbad_tbls = {r[0] for r in _kbad_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "funnel_reference_db" in _kbad_tbls:
                for _ke, _ks in _kbad_conn.execute(
                    "SELECT expression, settings_json FROM funnel_reference_db WHERE outcome='REJECTED' AND sharpe IS NOT NULL AND sharpe < 0.35 ORDER BY rowid DESC LIMIT 4000"
                ).fetchall():
                    try:
                        _kr = str((_kbad_json.loads(_ks or "{}") or {}).get("region") or "USA").strip().upper() or "USA"
                    except Exception:
                        _kr = "USA"
                    _ke_n = " ".join(str(_ke or "").strip().split())
                    if _ke_n:
                        _known_bad_exact.add((_kr, _ke_n))
    except Exception as _kbad_exc:
        _logger.debug("known_bad_exact preload skipped: %s", _kbad_exc)
    _p406_tag = "P406_5K_THROUGHPUT_PACK10_AIMD8"
    _ = _p406_tag
    _max_ms_cap = max(2, min(8, int(os.getenv("BRAIN_MAX_CONCURRENT_MULTISIMS", "8") or "8")))
    _init_cap = _max_ms_cap
    _env_aimd_init = int(os.getenv("BRAIN_AIMD_INIT_CAP", "0") or "0")
    if _env_aimd_init > 0:
        _init_cap = max(4, min(_max_ms_cap, eff_workers, _env_aimd_init))
    if get_bool_env("BRAIN_ALPHA_FACTORY_V2", default=True) and not os.getenv("PYTEST_CURRENT_TEST"):
        try:
            from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, get_active_regions as _afv2_active_regs
            _afv2_holder["engine"] = AlphaFactoryV2(vault.db_path, batch_size=eff_batch, target_usable_per_day=1000)
            _afv2_cat = load_region_fields_cache(ttl_seconds=86400 * 7) or {}
            _need_sync_hydrate = len(_afv2_cat) < 8
            if _need_sync_hydrate:
                for _rg0 in _afv2_active_regs():
                    _hyd = hydrate_region_datasets_from_catalog(_rg0)
                    if _hyd:
                        _rmap0 = _afv2_cat.setdefault(_rg0, {})
                        for _hds, _hflds in _hyd.items():
                            _cur_fl0 = _rmap0.setdefault(_hds, [])
                            _cur_set0 = set(_cur_fl0)
                            for _hf in _hflds:
                                if _hf not in _cur_set0:
                                    _cur_set0.add(_hf)
                                    _cur_fl0.append(_hf)
                _cur_reg0 = str(funnel.base_settings.get("region") or "USA").strip().upper() or "USA"
                if datasets_fields:
                    _afv2_cat.setdefault(_cur_reg0, {}).update(dict(datasets_fields))
                save_region_fields_cache(_afv2_cat)
            _afv2_holder["catalog"] = _afv2_cat
            _boot_msg = f"[AFV2_BOOT] AlphaFactoryV2 P169_r3 active (batch={eff_batch}, cached_regions={len(_afv2_cat)}, fast_start_deferred=True, bg_hydrate={not _need_sync_hydrate})"
            print(_boot_msg, flush=True)
            _logger.info(_boot_msg)

            def _afv2_bg_warm_regions() -> None:
                if _afv2_holder.get("catalog_loading") or getattr(client, "offline_mode", True):
                    return
                _afv2_holder["catalog_loading"] = True
                try:
                    if not _need_sync_hydrate:
                        try:
                            for _rg0 in _afv2_active_regs():
                                _hyd = hydrate_region_datasets_from_catalog(_rg0)
                                if _hyd:
                                    _rmap0 = _afv2_holder["catalog"].setdefault(_rg0, {})
                                    for _hds, _hflds in _hyd.items():
                                        _cur_fl0 = _rmap0.setdefault(_hds, [])
                                        _cur_set0 = set(_cur_fl0)
                                        for _hf in _hflds:
                                            if _hf not in _cur_set0:
                                                _cur_set0.add(_hf)
                                                _cur_fl0.append(_hf)
                            save_region_fields_cache(_afv2_holder["catalog"])
                        except Exception as _bg_h_exc:
                            _logger.debug("bg catalog hydration skipped: %s", _bg_h_exc)
                    try:
                        _afv2_holder["engine"].seed_daily_fast_start()
                    except Exception as _sd_exc:
                        _logger.debug("deferred seed_daily_fast_start skipped: %s", _sd_exc)
                    from worldquant_brain.multi_sim_client import fetch_available_datasets, fetch_dataset_fields
                    from worldquant_brain.alpha_factory_v2 import REGION_CONFIGS as _AFV2_RCFG, is_usa_d0_priority_window as _afv2_d0_win
                    _priority_order = ["USA", "EUR", "GBR", "IND", "ASI", "GLB", "JPN", "DEU", "CHN", "AMR"] if _afv2_d0_win() else ["EUR", "GBR", "IND", "ASI", "GLB", "JPN", "DEU", "CHN", "USA", "AMR"]
                    _ordered_regs = [r for r in _priority_order if r in _afv2_active_regs()] + [
                        r for r in _afv2_active_regs() if r not in _priority_order
                    ]
                    _preferred_cats = ("fundamental", "analyst", "model", "risk", "earnings", "option", "other", "news", "pv")
                    for _rg in _ordered_regs:
                        _cur_rmap = _afv2_holder["catalog"].get(_rg) or {}
                        _non_pv_ds = sum(
                            1 for _dk, _dv in _cur_rmap.items()
                            if _dk not in ("pv1", "fundamental_core", "analyst_consensus") and len(_dv or []) >= 5
                        )
                        if _non_pv_ds >= 22:
                            continue
                        _univ = _AFV2_RCFG.get(_rg, _AFV2_RCFG["USA"])["universe"]
                        try:
                            _dss = fetch_available_datasets(client, region=_rg, universe=_univ, delay=1, min_coverage=0.45, max_datasets=60) or []
                            _by_cat: dict[str, list[dict[str, Any]]] = {}
                            for _d in _dss:
                                _cat_v = str(_d.get("category") or "").strip().lower() or "other"
                                _by_cat.setdefault(_cat_v, []).append(_d)
                            for _ck_l in _by_cat.values():
                                _ck_l.sort(
                                    key=lambda d: (
                                        -float(d.get("pyramidMultiplier") or 1.0),
                                        int(d.get("alpha_count") or d.get("alphaCount") or 0),
                                        -float(d.get("value_score") or d.get("valueScore") or 0.0),
                                    )
                                )
                            _dss_balanced: list[dict[str, Any]] = []
                            _cat_keys = [c for c in _preferred_cats if c in _by_cat] + [
                                c for c in _by_cat.keys() if c not in _preferred_cats
                            ]
                            while len(_dss_balanced) < 28 and any(_by_cat.values()):
                                for _ck in _cat_keys:
                                    if _by_cat.get(_ck) and len(_dss_balanced) < 28:
                                        _dss_balanced.append(_by_cat[_ck].pop(0))
                            _rmap = _afv2_holder["catalog"].setdefault(_rg, {})
                            _newly_hydrated = 0
                            for _d in _dss_balanced:
                                _did = str(_d.get("id") or "").strip()
                                if not _did or len(_rmap.get(_did) or []) >= 10:
                                    continue
                                _flds = fetch_dataset_fields(client, _did, region=_rg, universe=_univ, delay=1, limit=30) or []
                                if _flds:
                                    _rmap[_did] = list(_flds)
                                    _newly_hydrated += 1
                            save_region_fields_cache(_afv2_holder["catalog"])
                            if _newly_hydrated > 0:
                                _warm_msg = f"[AFV2_CATALOG_WARMED] region={_rg} +{int(_newly_hydrated)} datasets (total={len(_rmap)})"
                                print(_warm_msg, flush=True)
                                _logger.info(_warm_msg)
                        except Exception as _warm_exc:
                            _logger.debug("_afv2_bg_warm_regions(%s) skipped: %s", _rg, _warm_exc)
                            continue
                finally:
                    _afv2_holder["catalog_loading"] = False

            threading.Thread(target=_afv2_bg_warm_regions, name="afv2-region-catalog", daemon=True).start()
        except Exception as _af_boot_exc:
            print(f"[AFV2_BOOT_WARN] Falling back to legacy funnel: {_af_boot_exc}", flush=True)
    _aimd: dict[str, int] = {"cap": max(1, min(_init_cap, eff_workers, _max_ms_cap)), "clean_streak": 0}
    _timeout_backoff: dict[str, int] = {"remaining": 0, "cap": max(6, min(8, eff_batch))}
    _timeout_backoff_regions: set[str] = set()
    _overflow_batches: list[list[dict[str, Any]]] = []
    _underutil_producer = None
    try:
        from worldquant_brain.underutilized_free_track import UnderutilizedFreeTrackProducer as _UFTProd
        _underutil_producer = _UFTProd(vault_db_path=vault.db_path)
    except Exception as _uft_exc:
        _logger.debug("UnderutilizedFreeTrackProducer init skipped: %s", _uft_exc)
    _p246_pacer = None
    try:
        from worldquant_brain.throughput_and_prescreen import DailySimBudgetPacer as _P246Pacer
        _p246_pacer = _P246Pacer()
    except Exception:
        _p246_pacer = None
    _ra_probe_state: dict[str, float] = {"last_ts": 0.0, "idx": 0}
    _bg_prescreen_state: dict[str, Any] = {"running": False, "last_ts": time.monotonic()}
    in_flight: list[Future[list[dict[str, Any]]]] = []
    in_flight_modes: dict[Future[list[dict[str, Any]]], str] = {}
    in_flight_started: dict[Future[list[dict[str, Any]]], float] = {}
    cooldown_until = 0.0
    auth_blocked = False
    _cookie_watch_path = (
        Path(client._effective_cookie_file())
        if hasattr(client, "_effective_cookie_file") and client._effective_cookie_file()
        else Path(os.getenv("BRAIN_SESSION_COOKIES_PATH", r"C:\quant_envs\state\brain_session_cookies.json"))
    )
    _last_session_keepalive_ts: float = time.monotonic()
    _cookie_watch_state: dict[str, float] = {
        "mtime": float(_cookie_watch_path.stat().st_mtime) if _cookie_watch_path.exists() else 0.0
    }

    def _check_and_apply_hot_cookie_wakeup() -> bool:
        nonlocal cooldown_until, auth_blocked
        woke, new_mt = check_cookie_hot_wakeup(_cookie_watch_path, _cookie_watch_state["mtime"])
        if not woke:
            return False
        _cookie_watch_state["mtime"] = new_mt
        try:
            import worldquant_brain.multi_sim_client as _msc_hw
            _msc_hw._LAST_AUTH_FAIL_TS = 0.0
            setattr(client, "_multi_sim_last_auth_fail_ts", 0.0)
            if hasattr(client, "_clear_auth_429_block"):
                client._clear_auth_429_block()
            if hasattr(client, "_load_persisted_cookies"):
                client._load_persisted_cookies()
            client.authenticated = True
        except Exception as _hw_exc:
            _logger.debug("Hot cookie reload skipped: %s", _hw_exc)
        cooldown_until = 0.0
        auth_blocked = False
        _consec_429["count"] = 0
        _consec_zero["count"] = 0
        _consec_zero["reauth_attempts"] = 0
        _consec_zero["non_auth_recoveries"] = 0
        try:
            with _flush_state["lock"]:
                _flush_state["last_ts"] = 0.0
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at miner_service.py:2326: %s", type(_silent_exc).__name__, _silent_exc)
        print("[HOT_COOKIE_WAKEUP] Fresh t cookie detected on disk; cleared cooldown/locks and resuming simulations immediately!", flush=True)
        try:
            _trigger_async_flush_if_due()
        except Exception as _hwf_exc:
            _logger.debug("Hot cookie wakeup flush skipped: %s", _hwf_exc)

        def _bg_hw_superalpha() -> None:
            try:
                _sa_hw = maybe_run_daily_super_alpha(client, vault.db_path)
                if isinstance(_sa_hw, dict):
                    stats["superalpha_status"] = {
                        "at_utc": datetime.now(timezone.utc).isoformat(),
                        "ran": bool(_sa_hw.get("ran")),
                        "reason": str(_sa_hw.get("reason") or _sa_hw.get("status") or ""),
                        "account_level": str(_sa_hw.get("account_level") or ""),
                    }
            except Exception as _hwsa_exc:
                _logger.debug("Hot cookie wakeup superalpha check skipped: %s", _hwsa_exc)

        threading.Thread(target=_bg_hw_superalpha, name="brain-hw-sa-bg", daemon=True).start()
        return True
    if hasattr(client, "sweep_consultant_reserve"):
        try:
            _swept = int(client.sweep_consultant_reserve() or 0)
            if _swept > 0:
                print(f"[CONSULTANT_RESERVE_STARTUP_SWEEP] Protected & archived {_swept} high-scoring PENDING alpha(s)")
                _maybe_sync_to_drive(force=True)
        except Exception as _sw_exc:
            print(f"[CONSULTANT_RESERVE_SWEEP_WARN] {_sw_exc}")
    if hasattr(client, "sweep_duplicate_pending_clones"):
        try:
            _dup_res = client.sweep_duplicate_pending_clones() or {}
            _n_dup = int(_dup_res.get("dedup_skipped", 0) or 0)
            _n_inv = int(_dup_res.get("invalid_removed", 0) or 0)
            if _n_dup > 0 or _n_inv > 0:
                print(f"[PENDING_DEDUP_STARTUP_SWEEP] Cleaned {_n_dup} structural clone(s) & {_n_inv} invalid metadata alpha(s)")
                _maybe_sync_to_drive(force=True)
        except Exception as _dup_exc:
            print(f"[PENDING_DEDUP_SWEEP_WARN] {_dup_exc}")
    if hasattr(funnel, "purge_false_failures"):
        try:
            _pf_res = funnel.purge_false_failures()
            if int(_pf_res.get("deleted_tried", 0) or 0) > 0:
                print(f"[FUNNEL_PURGE] Released {_pf_res['deleted_tried']} unsimulated funnel_tried row(s)", flush=True)
        except Exception as _pf_exc:
            _logger.debug("Startup purge_false_failures skipped: %s", _pf_exc)
    consultant_port_queue: list[list[dict[str, Any]]] = []
    stage2_full_promote_queue: list[dict[str, Any]] = []
    reserve_retest_engine = None
    if is_consultant_mode():
        try:
            from worldquant_brain.reserve_retest_engine import ReserveRetestEngine
            reserve_retest_engine = ReserveRetestEngine(vault.db_path)
            if os.getenv("BRAIN_SYNC_RESERVE_SEED_ON_BOOT", "0").strip().lower() in ("1", "true", "yes"):
                _res_pool = reserve_retest_engine.load_reserve_pool()
                if _res_pool:
                    _seeded_n = reserve_retest_engine.seed_jobs(_res_pool, max_full_retest=None)
                    if _seeded_n > 0:
                        print(f"[RESERVE_RETEST_ENGINE] Seeded {_seeded_n} new persistent retest/10-region/ortho jobs from {len(_res_pool)} reserve alphas", flush=True)
            else:
                def _bg_seed_reserve() -> None:
                    try:
                        _rp_bg = reserve_retest_engine.load_reserve_pool()
                        if _rp_bg:
                            _sn_bg = reserve_retest_engine.seed_jobs(_rp_bg, max_full_retest=None)
                            if _sn_bg > 0:
                                print(f"[RESERVE_RETEST_ENGINE] Background seeded {_sn_bg} jobs from {len(_rp_bg)} reserve alphas", flush=True)
                    except Exception as _bg_rre_exc:
                        _logger.debug("bg reserve seed skipped: %s", _bg_rre_exc)
                threading.Thread(target=_bg_seed_reserve, name="brain-reserve-seed-bg", daemon=True).start()
        except Exception as _rre_exc:
            print(f"[RESERVE_RETEST_ENGINE_WARN] {_rre_exc}")
    if is_consultant_mode():
        _port_plan_path = BASE_DIR / "data_persistence" / "consultant_reserve_port_plan.json"
        if _port_plan_path.exists():
            try:
                import json as _json_plan
                _rplan = _json_plan.loads(_port_plan_path.read_text(encoding="utf-8"))
                if isinstance(_rplan, dict):
                    if auto_submit and hasattr(client, "stage_candidate_for_daily_selection"):
                        _staged_res = 0
                        for _cand in (_rplan.get("submission_ladder") or _rplan.get("activation_candidates") or []):
                            if _staged_res >= max_daily:
                                break
                            _aid = str(_cand.get("alpha_id") or "").strip()
                            _expr = str(_cand.get("expression") or "").strip()
                            if not _aid or not _expr or int(_cand.get("fail_count") or 0) > 0:
                                continue
                            _probe_ok, _ = verify_four_gate_overfit_probe(_cand)
                            if not _probe_ok:
                                continue
                            _st = client.stage_candidate_for_daily_selection(
                                _aid,
                                _expr,
                                float(_cand.get("sharpe") or 0.0),
                                float(_cand.get("fitness") or 0.0),
                                float(_cand.get("turnover") or 0.0),
                                float(_cand.get("margin") or 0.0),
                                settings=_cand.get("settings") if isinstance(_cand.get("settings"), dict) else None,
                                source="CONSULTANT_RESERVE_LADDER",
                            )
                            if _st == "PENDING":
                                _staged_res += 1
                        if _staged_res > 0:
                            print(f"[CONSULTANT_RESERVE_STAGED] Staged {_staged_res} top cluster_ladder reserve gem(s) for submit", flush=True)
                    from worldquant_brain.consultant_rules import load_live_gold_catalog
                    from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
                    _cat_filter = load_live_gold_catalog()
                    _unavail_regs = {str(x).strip().upper() for x in (_cat_filter.get("regions_unavailable") or ())}
                    _raw_jobs = list(_rplan.get("cross_region_port_jobs") or [])[: max(eff_batch, eff_batch * 2)]
                    _port_items = [
                        {
                            "expression": str(_jb.get("expression") or ""),
                            "settings": apply_consultant_quick_mode(_jb.get("settings") or {}, quick_mode=True),
                            "stage": "STAGE1",
                            "dataset_id": f"port_{str(_jb.get('target_region') or 'GLB').lower()}",
                        }
                        for _jb in _raw_jobs
                        if str(_jb.get("expression") or "").strip()
                        and str(_jb.get("target_region") or (_jb.get("settings") or {}).get("region") or "").strip().upper() not in _unavail_regs
                        and is_pure_pv_fastexpr(str(_jb.get("expression") or ""))
                    ]
                    for _i in range(0, len(_port_items), eff_batch):
                        consultant_port_queue.append(_port_items[_i : _i + eff_batch])
                    if consultant_port_queue:
                        print(f"[CONSULTANT_CROSS_REGION_PORT] Queued {len(_port_items)} QUICK cross-region port jobs across {len(consultant_port_queue)} batch(es)", flush=True)
            except Exception as _rp_exc:
                print(f"[CONSULTANT_PLAN_LOAD_WARN] {_rp_exc}")

    _flush_state: dict[str, Any] = {"running": False, "last_ts": 0.0, "lock": threading.Lock()}

    def _trigger_async_flush_if_due() -> None:
        if not auto_submit:
            return
        _p315_last_sum = stats.get("last_flush_summary") if isinstance(stats.get("last_flush_summary"), dict) else {}
        _p315_fast_retry = _p315_last_sum.get("note") == "ZERO_SUBMITTED"
        _p315_cooldown = float(os.getenv("BRAIN_FLUSH_RETRY_SEC", "60.0") or "60.0") if _p315_fast_retry else 180.0
        with _flush_state["lock"]:
            if _flush_state["running"] or (time.monotonic() - float(_flush_state["last_ts"])) < _p315_cooldown:
                return
            _flush_state["running"] = True
            _flush_state["last_ts"] = time.monotonic()

        def _run_flush_with_retry() -> None:
            _delays = (0.4, 0.8, 1.5)
            for _att in range(len(_delays) + 1):
                try:
                    _flush_pending_if_due()
                    return
                except Exception as _r_exc:
                    _msg = str(_r_exc).lower()
                    if ("database is locked" in _msg or "table is locked" in _msg or "sqlite" in type(_r_exc).__module__.lower()) and _att < len(_delays):
                        _logger.debug("flush retry %d after sqlite lock: %s", _att + 1, _r_exc)
                        time.sleep(_delays[_att])
                        continue
                    raise

        def _bg_flush_worker() -> None:
            try:
                _run_flush_with_retry()
            except Exception as _bg_fl_exc:
                print(f"[FLUSH_ERROR] {_bg_fl_exc}")
            finally:
                with _flush_state["lock"]:
                    _flush_state["running"] = False

        threading.Thread(target=_bg_flush_worker, name="brain-flush-bg", daemon=True).start()

    if not infinite:
        try:
            _flush_pending_if_due()
        except Exception as _fexc:
            print(f"[FLUSH_STARTUP_ERROR] {_fexc}")
            time.sleep(1.0)
    elif auto_submit:
        _trigger_async_flush_if_due()
    _dispatch_seen_exact: set[tuple[Any, ...]] = set()
    _dispatch_recent_canon: dict[tuple[str, str, str], float] = {}
    _canon_mem: dict[str, str] = {}
    try:
        import json as _seen_j
        from worldquant_brain.canonical_ast import parse_fastexpr as _parse_seen_fe
        _now_wall_init = time.time()
        with managed_connection(str(vault.db_path), timeout=3.0, readonly=True) as _seen_conn:
            _seen_tbls = {r[0] for r in _seen_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "alphas" in _seen_tbls:
                for _se, _sr, _su, _sd, _sdec, _sn in _seen_conn.execute(
                    "SELECT expression, COALESCE(UPPER(region),'USA'), COALESCE(UPPER(universe),'TOP3000'), COALESCE(delay,1), COALESCE(decay,4), COALESCE(tags,'') FROM alphas ORDER BY rowid DESC LIMIT 600"
                ).fetchall():
                    _se_raw = str(_se or "").strip()
                    if not _se_raw:
                        continue
                    _se_c = _canon_mem.get(_se_raw)
                    if _se_c is None:
                        try:
                            _se_c = _parse_seen_fe(_se_raw).canonical_expression
                        except Exception:
                            _se_c = " ".join(_se_raw.split())
                        _canon_mem[_se_raw] = _se_c
                    for _sm in ("QUICK", "FULL"):
                        _dispatch_seen_exact.add((_se_c, str(_sr or "USA"), str(_su or "TOP3000"), int(_sd if _sd is not None else 1), "SUBINDUSTRY", int(_sdec if _sdec is not None else 4), _sm))
            if "funnel_reference_db" in _seen_tbls:
                for _fe, _fsj, _fupd in _seen_conn.execute(
                    "SELECT expression, settings_json, updated_at FROM funnel_reference_db ORDER BY rowid DESC LIMIT 1200"
                ).fetchall():
                    _fe_raw = str(_fe or "").strip()
                    if not _fe_raw:
                        continue
                    _fe_c = _canon_mem.get(_fe_raw)
                    if _fe_c is None:
                        try:
                            _fe_c = _parse_seen_fe(_fe_raw).canonical_expression
                        except Exception:
                            _fe_c = " ".join(_fe_raw.split())
                        _canon_mem[_fe_raw] = _fe_c
                    _fsett: dict[str, Any] = {}
                    if _fsj:
                        try:
                            _fp = _seen_j.loads(str(_fsj))
                            if isinstance(_fp, dict):
                                _fsett = _fp
                        except Exception:
                            _fsett = {}
                    _fr = str(_fsett.get("region") or "USA").strip().upper() or "USA"
                    _fu = str(_fsett.get("universe") or "TOP3000").strip().upper() or "TOP3000"
                    _fd = int(_fsett.get("delay") if _fsett.get("delay") is not None else 1)
                    _fn = str(_fsett.get("neutralization") or "SUBINDUSTRY").strip().upper() or "SUBINDUSTRY"
                    _fdec = int(_fsett.get("decay") if _fsett.get("decay") is not None else 4)
                    _fm = str(_fsett.get("simulationMode") or "FULL").strip().upper() or "FULL"
                    _dispatch_seen_exact.add((_fe_c, _fr, _fu, _fd, _fn, _fdec, _fm))
                    _fdt = _parse_ts_utc(_fupd)
                    if _fdt is not None and (_now_wall_init - _fdt.timestamp()) < 7200.0:
                        _dispatch_recent_canon[(_fe_c, _fr, _fm)] = max(_dispatch_recent_canon.get((_fe_c, _fr, _fm), 0.0), _fdt.timestamp())
            if "brain_candidate_pool" in _seen_tbls:
                for _be, _bcrt in _seen_conn.execute(
                    "SELECT expression, created_at FROM brain_candidate_pool ORDER BY rowid DESC LIMIT 300"
                ).fetchall():
                    _be_raw = str(_be or "").strip()
                    if not _be_raw:
                        continue
                    _bdt = _parse_ts_utc(_bcrt)
                    if _bdt is None or (_now_wall_init - _bdt.timestamp()) >= 7200.0:
                        continue
                    _be_c = _canon_mem.get(_be_raw)
                    if _be_c is None:
                        try:
                            _be_c = _parse_seen_fe(_be_raw).canonical_expression
                        except Exception:
                            _be_c = " ".join(_be_raw.split())
                        _canon_mem[_be_raw] = _be_c
                    for _breg_k in ("USA", "EUR", "ASI", "CHN", "JPN", "IND", "GBR", "DEU", "GLB", "AMR"):
                        for _bm in ("QUICK", "FULL"):
                            _ck = (_be_c, _breg_k, _bm)
                            if _ck not in _dispatch_recent_canon:
                                _dispatch_recent_canon[_ck] = _bdt.timestamp()
    except Exception as _silent_exc:
        _logger.debug("Suppressed %s at miner_service.py:2538: %s", type(_silent_exc).__name__, _silent_exc)
    _dispatch_blocked_skels = _load_blocked_region_skeletons(vault.db_path)
    from worldquant_brain.corr_immune import CorrImmuneTracker as _MinerCorrImmune
    _dispatch_corr_immune = _MinerCorrImmune(vault.db_path)
    _producer_rr: dict[str, int] = {"ai_streak": 0, "dispatched_batches": 0}
    if not getattr(client, "offline_mode", True) and hasattr(client, "sync_corr_pnl_caches"):
        def _bg_sync_corr_caches() -> None:
            try:
                _sync_res = client.sync_corr_pnl_caches(max_active_fetch=20, max_failed_fetch=25)
                _logger.info("[CORR_PNL_SYNC] %s", _sync_res)
            except Exception as _sync_exc:
                _logger.debug("[CORR_PNL_SYNC] skipped: %s", _sync_exc)
        import threading as _corr_sync_thr
        _corr_sync_thr.Thread(target=_bg_sync_corr_caches, name="brain-corr-pnl-sync", daemon=True).start()
    _infinite_region_cursor: dict[str, int] = {"idx": 0}
    _initial_datasets_fields: dict[str, list[str]] = {str(k): list(v) for k, v in datasets_fields.items()}

    _hydrate_region_datasets_from_catalog = hydrate_region_datasets_from_catalog

    def _rotate_infinite_exploration_space(*, force_region: str | None = None) -> None:
        """Rotate region/datasets and reset exhausted funnel cursors so infinite daemon never terminates."""
        _reg_cache = load_region_fields_cache(ttl_seconds=86400 * 7) if (datasets is None and vault_db_path is None) else {}
        _unavail: set[str] = set()
        _regs_avail = [str(k).upper() for k, v in (_reg_cache or {}).items() if isinstance(v, dict) and v and str(k).upper() not in _unavail]
        if datasets is None and vault_db_path is None:
            try:
                from worldquant_brain.consultant_rules import load_live_gold_catalog
                _lgc = load_live_gold_catalog()
                _unavail |= {str(x).strip().upper() for x in (_lgc.get("regions_unavailable") or ())}
                for _ur in (_lgc.get("regions_accessible") or _lgc.get("regions_unlocked") or []):
                    _u_up = str(_ur or "").strip().upper()
                    if _u_up and _u_up not in _unavail and _u_up not in _regs_avail:
                        _regs_avail.append(_u_up)
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at miner_service.py:2572: %s", type(_silent_exc).__name__, _silent_exc)
        _P328_LOW_CORR_REGS = ("KOR", "TWN", "HKG", "EUR", "GLB", "IND")
        if _regs_avail:
            _pri_head = [r for r in _P328_LOW_CORR_REGS if r in _regs_avail]
            _pri_tail = [r for r in _regs_avail if r not in _pri_head]
            _regs_avail = _pri_head + _pri_tail
        try:
            from worldquant_brain.consultant_rules import is_cac_2026_active
            if is_cac_2026_active() and "CHN" in _regs_avail:
                _regs_avail = ["CHN"] + [r for r in _regs_avail if r != "CHN"]
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at miner_service.py:2583: %s", type(_silent_exc).__name__, _silent_exc)
        _CAMPAIGN_REGION_DEFAULTS: dict[str, tuple[str, str, bool]] = {
            "KOR": ("TOP600", "SUBINDUSTRY", True),
            "TWN": ("TOP500", "SUBINDUSTRY", True),
            "HKG": ("TOP800", "SUBINDUSTRY", True),
        }
        _next_reg = str(force_region or funnel.base_settings.get("region") or "USA").strip().upper() or "USA"
        if force_region and _next_reg not in _unavail:
            _next_reg = force_region.strip().upper()
        elif _regs_avail:
            _next_reg = _regs_avail[_infinite_region_cursor["idx"] % len(_regs_avail)]
            _infinite_region_cursor["idx"] += 1
        if _next_reg in _unavail:
            _next_reg = "USA"
        _raw_map = (_reg_cache or {}).get(_next_reg)
        if (
            (not isinstance(_raw_map, dict) or len(_raw_map) <= 2)
            and (datasets is None and vault_db_path is None)
            and not getattr(client, "offline_mode", True)
            and getattr(client, "is_authenticated", False)
        ):
            try:
                from worldquant_brain.consultant_rules import CONSULTANT_REGION_PROFILES
                _rp_rot = CONSULTANT_REGION_PROFILES.get(_next_reg)
                _camp_rot = _CAMPAIGN_REGION_DEFAULTS.get(_next_reg)
                _rot_univ = (
                    _rp_rot.default_universe
                    if _rp_rot is not None
                    else (_camp_rot[0] if _camp_rot is not None else "TOP1200")
                )
                _disc_rot = fetch_available_datasets(client, region=_next_reg, universe=_rot_univ, max_datasets=32)
                _by_cat: dict[str, list[dict[str, Any]]] = {}
                for _dr in (_disc_rot or []):
                    _cat_k = str(_dr.get("category") or re.sub(r"\d+$", "", str(_dr.get("id") or ""))).lower()
                    _by_cat.setdefault(_cat_k, []).append(_dr)
                _balanced_ds: list[dict[str, Any]] = []
                while len(_balanced_ds) < 18 and any(_by_cat.values()):
                    for _ck in list(_by_cat.keys()):
                        if _by_cat[_ck] and len(_balanced_ds) < 18:
                            _balanced_ds.append(_by_cat[_ck].pop(0))
                _live_reg_map: dict[str, list[str]] = {}
                for _drow in _balanced_ds:
                    _did = str(_drow.get("id") or "").strip()
                    if not _did:
                        continue
                    try:
                        _dflds = fetch_dataset_fields(client, _did, region=_next_reg, universe=_rot_univ, limit=60)
                    except TypeError:
                        _dflds = fetch_dataset_fields(client, _did, limit=60)
                    _kept_f = [str(f) for f in (_dflds or []) if not is_non_numeric_metadata_field(str(f))]
                    if _kept_f:
                        _live_reg_map[_did] = _kept_f
                if _live_reg_map:
                    _raw_map = _live_reg_map
                    _reg_cache[_next_reg] = _live_reg_map
                    save_region_fields_cache(_reg_cache)
                    print(f"[REGION_DATASETS_HYDRATED] Live-discovered {len(_live_reg_map)} dataset(s) for region={_next_reg} (cached 24h)", flush=True)
            except Exception as _rot_disc_exc:
                _logger.debug("Live regional dataset discovery skipped for %s: %s", _next_reg, _rot_disc_exc)
        if isinstance(_raw_map, dict) and _raw_map:
            _new_df = {
                str(k): [str(f) for f in (v or []) if not is_non_numeric_metadata_field(str(f))]
                for k, v in _raw_map.items()
                if v
            }
            try:
                for _ck, _cflist in _hydrate_region_datasets_from_catalog(_next_reg).items():
                    if _ck == "pv1" or not _cflist:
                        continue
                    _cur_fl = _new_df.setdefault(str(_ck), [])
                    for _cf in reversed(_cflist[:12]):
                        if _cf not in _cur_fl:
                            _cur_fl.insert(0, _cf)
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at miner_service.py:2657: %s", type(_silent_exc).__name__, _silent_exc)
        else:
            _new_df = _hydrate_region_datasets_from_catalog(_next_reg)
        _new_df = {k: v for k, v in _new_df.items() if v}
        _P328_CROWDED_DS = frozenset({"model240", "model176", "model53"})
        if _next_reg == "USA" and len(_new_df) > 3:
            _uncrowded_df = {k: v for k, v in _new_df.items() if str(k).lower() not in _P328_CROWDED_DS}
            if len(_uncrowded_df) >= 3:
                _new_df = _uncrowded_df
        if _new_df:
            datasets_fields.clear()
            datasets_fields.update(_new_df)
        elif _initial_datasets_fields:
            datasets_fields.clear()
            datasets_fields.update({k: list(v) for k, v in _initial_datasets_fields.items()})
        try:
            from worldquant_brain.consultant_rules import CONSULTANT_REGION_PROFILES, sanitize_regional_sim_settings
            _prof = CONSULTANT_REGION_PROFILES.get(_next_reg)
            _camp = _CAMPAIGN_REGION_DEFAULTS.get(_next_reg)
            if _prof is not None or _camp is not None:
                _target_univ = _prof.default_universe if _prof is not None else _camp[0]
                _target_neut = _prof.preferred_neutralizations[0] if _prof is not None else _camp[1]
                _target_mt = _prof.require_max_trade_on if _prof is not None else _camp[2]
                funnel.base_settings.update(
                    sanitize_regional_sim_settings(
                        {
                            "region": _next_reg,
                            "universe": _target_univ,
                            "neutralization": _target_neut,
                            "maxTrade": "ON" if _target_mt else "OFF",
                        },
                        consultant_mode=is_consultant_mode(),
                        quick_mode=is_consultant_mode(),
                    )
                )
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at miner_service.py:2693: %s", type(_silent_exc).__name__, _silent_exc)
        funnel._exhausted_arms.clear()
        _rot_msg = f"[INFINITE_ROTATE_EXPANSION] Rotated continuous discovery to region={_next_reg} (datasets={len(datasets_fields)})"
        print(_rot_msg, flush=True)
        _logger.info(_rot_msg)

    import queue as _ra_queue_mod
    _ra_result_queue: _ra_queue_mod.Queue[dict[str, Any]] = _ra_queue_mod.Queue()
    _dyn_alloc_cache: dict[str, Any] = {"ts": 0.0, "cap": 0, "alloc": {}, "targets": [], "port_budget": 1}
    with ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="brain-multisim") as pool:
        try:
            while time.monotonic() < deadline and not auth_blocked:
                while not _ra_result_queue.empty():
                    try:
                        _ra_item_q = _ra_result_queue.get_nowait()
                        _handle_batch_results([_ra_item_q])
                    except _ra_queue_mod.Empty:
                        break
                    except Exception as _ra_dr_exc:
                        _logger.debug("drain _ra_result_queue skipped: %s", _ra_dr_exc)
                _check_and_apply_hot_cookie_wakeup()
                still_running: list[Future[list[dict[str, Any]]]] = []
                for fut in in_flight:
                    _fut_mode = in_flight_modes.get(fut, "QUICK")
                    _fut_start = float(in_flight_started.get(fut, time.monotonic()))
                    _split_rescue_on = os.getenv("BRAIN_MULTI_SIM_SPLIT_RESCUE", "1").strip().lower() not in ("0", "false", "no", "off")
                    _wall_buf = 360.0 if _split_rescue_on else 240.0
                    _fut_wall_cap = float(get_int_env("BRAIN_SIM_TIMEOUT_SEC", 360) if _fut_mode == "FULL" else get_int_env("BRAIN_QUICK_SIM_TIMEOUT_SEC", 300)) + _wall_buf
                    if (not fut.done()) and ((time.monotonic() - _fut_start) > _fut_wall_cap):
                        in_flight_modes.pop(fut, None)
                        in_flight_started.pop(fut, None)
                        fut.cancel()
                        stats["failed"] += 1
                        _consec_zero["count"] = int(_consec_zero.get("count", 0)) + 1
                        _consec_zero["last_err"] = f"IN_FLIGHT_WALL_TIMEOUT_{int(_fut_wall_cap)}s"
                        stats["consec_zero_batches"] = int(_consec_zero["count"])
                        stats["last_batch_error"] = _consec_zero["last_err"]
                        _logger.warning("[IN_FLIGHT_WALL_TIMEOUT] Reclaimed hung %s future after %.0fs", _fut_mode, time.monotonic() - _fut_start)
                        exhausted = True
                        continue
                    if fut.done():
                        in_flight_modes.pop(fut, None)
                        in_flight_started.pop(fut, None)
                        try:
                            batch_res = fut.result()
                            if any(
                                str(r.get("status") or "").upper() in ("AUTH_FAILED", "AUTH_STANDBY")
                                or "captcha" in str(r.get("error") or "").lower()
                                for r in (batch_res or [])
                            ):
                                for _hb_try in range(3):
                                    try:
                                        _handle_batch_results(batch_res)
                                        break
                                    except sqlite3.OperationalError as _db_lck:
                                        if "locked" not in str(_db_lck).lower() or _hb_try == 2:
                                            raise
                                        time.sleep(0.4 * (_hb_try + 1))
                                auth_blocked = True
                            else:
                                _had_429_res = False
                                for _hb_try in range(3):
                                    try:
                                        _had_429_res = _handle_batch_results(batch_res)
                                        break
                                    except sqlite3.OperationalError as _db_lck:
                                        if "locked" not in str(_db_lck).lower() or _hb_try == 2:
                                            raise
                                        time.sleep(0.4 * (_hb_try + 1))
                                if _had_429_res:
                                    _rl_cnt = sum(1 for r in (batch_res or []) if str(r.get("status") or "").upper() == "RATE_LIMITED" or "429" in str(r.get("error") or "") or "concurrent_simulation" in str(r.get("error") or "").lower())
                                    _whole_batch_429 = bool(batch_res) and _rl_cnt >= len(batch_res)
                                    _is_conc = any("CONCURRENT_SIMULATION" in str(r.get("error") or "").upper() for r in (batch_res or []))
                                    if _is_conc and _whole_batch_429:
                                        _daily_sim_guard["conc_429_streak"] = int(_daily_sim_guard.get("conc_429_streak", 0)) + 1
                                    if _whole_batch_429:
                                        wait_s = compute_rate_limit_backoff_sec(max(1, _consec_429["count"]), concurrent_limit=_is_conc)
                                        cooldown_until = max(cooldown_until, time.monotonic() + wait_s)
                                        print(f"[COOLDOWN] Hit BRAIN 429/{'concurrent' if _is_conc else 'auth'} throttle (streak={_consec_429['count']}); pausing new dispatches for {int(wait_s)}s")
                                    else:
                                        _logger.info("[PARTIAL_429_SKIP_GLOBAL_COOLDOWN] %d/%d items rate-limited; keeping other lanes active", _rl_cnt, len(batch_res or []))
                                    _rem_g = _daily_sim_guard.get("remaining")
                                    if infinite and _rem_g is not None and int(_rem_g) <= 60 and _daily_sim_guard["conc_429_streak"] >= 2:
                                        print(f"[DAILY_SIM_LIMIT_REACHED] Remaining~{_rem_g} & 429 limit hit; switching to offline local mining until EST midnight reset.", flush=True)
                                        stats["last_batch_error"] = f"DAILY_SIM_LIMIT_STANDBY(rem={_rem_g})"
                                        _maybe_sync_to_drive(force=True)
                                        wait_in_auth_standby(_next_est_sim_reset_utc_iso(), heartbeat_sec=45.0, standby_prescreen_fn=_standby_prescreen, standby_status_sync_fn=lambda: _maybe_sync_to_drive(force=True), client=client)
                                        stats["last_batch_error"] = ""
                                        _daily_sim_guard.update({"est_date": _current_est_date(), "remaining": None, "conserve_mode": False, "conc_429_streak": 0})
                                elif batch_res and all(not bool(r.get("success")) for r in batch_res) and any("cancel" in str(r.get("error") or "").lower() for r in batch_res):
                                    _aimd["cap"] = max(2, int(_aimd.get("cap", 4)) - 1)
                                    _aimd["clean_streak"] = 0
                        except Exception as exc:
                            stats["failed"] += 1
                            _consec_zero["count"] = int(_consec_zero.get("count", 0)) + 1
                            _consec_zero["last_err"] = str(exc)[:240]
                            stats["consec_zero_batches"] = int(_consec_zero["count"])
                            stats["last_batch_error"] = str(exc)[:240]
                            print(f"[BATCH_ERROR] {exc}")
                            if "captcha" in str(exc).lower():
                                auth_blocked = True
                            elif "LOCAL_SIGNIN_COOLDOWN" in str(exc).upper() or getattr(exc, "reason", "") == "LOCAL_SIGNIN_COOLDOWN":
                                _m_cd = re.search(r"(\d+)\s*s", str(exc))
                                _cd_wait = min(int(_m_cd.group(1)) + 2, 900) if _m_cd else 120
                                cooldown_until = max(cooldown_until, time.monotonic() + float(_cd_wait))
                                print(f"[LOCAL_SIGNIN_COOLDOWN_WAIT] Pausing new dispatches for {_cd_wait}s without midnight standby", flush=True)
                            elif _is_rate_or_auth_cooldown(str(exc)):
                                stats["rate_limited_failed"] = int(stats.get("rate_limited_failed", 0)) + 1
                                _consec_429["count"] += 1
                                _aimd["cap"], _aimd["clean_streak"] = update_aimd_concurrency(
                                    _aimd["cap"], _aimd["clean_streak"], hit_rate_limit=True, max_cap=eff_workers
                                )
                                _is_conc_exc = "CONCURRENT_SIMULATION" in str(exc).upper()
                                if _is_conc_exc:
                                    _daily_sim_guard["conc_429_streak"] = int(_daily_sim_guard.get("conc_429_streak", 0)) + 1
                                wait_s = compute_rate_limit_backoff_sec(_consec_429["count"], concurrent_limit=_is_conc_exc)
                                wait_s = max(float(wait_s), float(_asf_compute_backoff(_consec_429["count"], concurrent_limit=_is_conc_exc)))
                                cooldown_until = max(cooldown_until, time.monotonic() + wait_s)
                                print(f"[COOLDOWN] Hit BRAIN 429/{'concurrent' if _is_conc_exc else 'auth'} exception (streak={_consec_429['count']}); pausing new dispatches for {int(wait_s)}s")
                                _rem_g = _daily_sim_guard.get("remaining")
                                if infinite and _rem_g is not None and int(_rem_g) <= 60 and _daily_sim_guard["conc_429_streak"] >= 2:
                                    print(f"[DAILY_SIM_LIMIT_REACHED] Remaining~{_rem_g} & 429 exception hit; switching to offline local mining until EST midnight reset.", flush=True)
                                    stats["last_batch_error"] = f"DAILY_SIM_LIMIT_STANDBY(rem={_rem_g})"
                                    _maybe_sync_to_drive(force=True)
                                    wait_in_auth_standby(_next_est_sim_reset_utc_iso(), heartbeat_sec=45.0, standby_prescreen_fn=_standby_prescreen, standby_status_sync_fn=lambda: _maybe_sync_to_drive(force=True), client=client)
                                    stats["last_batch_error"] = ""
                                    _daily_sim_guard.update({"est_date": _current_est_date(), "remaining": None, "conserve_mode": False, "conc_429_streak": 0})
                    else:
                        still_running.append(fut)
                in_flight = still_running

                if auth_blocked:
                    print("[AUTH_COOLDOWN] Authentication rate-limited or CAPTCHA required by WorldQuant BRAIN; stopping headless miner to protect account.")
                    if not infinite:
                        break
                    auth_blocked = False
                    _consec_zero["count"] = 0
                    _consec_zero["reauth_attempts"] = 0
                    _consec_zero["last_err"] = ""
                    stats["consec_zero_batches"] = 0
                    stats["last_batch_error"] = "AUTH_STANDBY_WAITING_RESET"
                    _maybe_sync_to_drive(force=True)
                    _blocked_until_arg = (
                        client.get_auth_blocked_until_utc()
                        if hasattr(client, "get_auth_blocked_until_utc")
                        else None
                    ) or _next_est_sim_reset_utc_iso()
                    _woke_auth = wait_in_auth_standby(
                        _blocked_until_arg,
                        heartbeat_sec=45.0,
                        standby_prescreen_fn=_standby_prescreen,
                        standby_status_sync_fn=lambda: _maybe_sync_to_drive(force=True),
                        client=client,
                    )
                    stats["last_batch_error"] = ""
                    if _woke_auth:
                        cooldown_until = 0.0
                        _empty_dispatch_streak = 0
                        _timeout_backoff["remaining"] = 0
                        _timeout_backoff_regions.clear()
                        _consec_zero["count"] = 0
                        _last_session_keepalive_ts = time.monotonic()
                    if not _check_and_apply_hot_cookie_wakeup() and not getattr(client, "is_authenticated", False):
                        if hasattr(client, "_clear_auth_429_block") and _can_clear_auth_block(client):
                            client._clear_auth_429_block()
                        if hasattr(client, "_load_persisted_cookies"):
                            client._load_persisted_cookies()
                        client.authenticated = False
                        authenticate_with_backoff(
                            client,
                            backoff_schedule=(300.0, 900.0, 1800.0),
                            standby_on_daily_limit=True,
                            standby_heartbeat_sec=45.0,
                            standby_prescreen_fn=_standby_prescreen,
                            standby_status_sync_fn=lambda: _maybe_sync_to_drive(force=True),
                        )
                    continue

                if _consec_zero["count"] >= 3:
                    _err_zero_low = str(_consec_zero.get("last_err") or "").lower()
                    _is_transient_err = any(
                        tok in _err_zero_low
                        for tok in ("multi_sim_timeout", "timed out", "timeout", "429", "too many requests", "502", "503", "504", "connection")
                    )
                    _session_alive = False
                    _confirmed_auth_expired = any(
                        tok in _err_zero_low
                        for tok in ("401", "403", "unauthorized", "unauthenticated", "auth_failed", "session expired")
                    )
                    _probe_status = 0
                    if getattr(client, "session", None) is not None and not getattr(client, "offline_mode", False):
                        for _pa in range(2):
                            try:
                                _probe_self = client.session.get(
                                    f"{getattr(client, 'BASE_URL', 'https://api.worldquantbrain.com')}/users/self",
                                    timeout=12.0,
                                )
                                _probe_status = int(getattr(_probe_self, "status_code", 0) or 0)
                                if _probe_status == 200:
                                    _session_alive = True
                                    _confirmed_auth_expired = False
                                    break
                                if _probe_status in (401, 403):
                                    _confirmed_auth_expired = True
                                    break
                            except Exception as _probe_exc:
                                _logger.debug("CONSEC_FAIL_RECOVERY /users/self probe #%d failed: %s", _pa + 1, _probe_exc)
                            if _pa == 0:
                                time.sleep(1.5)
                    if _session_alive or (not _confirmed_auth_expired and (_is_transient_err or _probe_status not in (401, 403))):
                        _non_auth_streak = int(_consec_zero.get("non_auth_recoveries", 0)) + 1
                        _consec_zero["non_auth_recoveries"] = _non_auth_streak
                        _consec_zero["count"] = 0
                        stats["consec_zero_batches"] = 0
                        print(
                            f"[CONSEC_FAIL_RECOVERY] 3+ consecutive zero-success batches (transient/non-auth, probe={_probe_status}, "
                            f"streak #{_non_auth_streak}, err={_consec_zero['last_err']}); preserving cookies & daily sign-in quota (cooldown 60s)"
                        )
                        if _non_auth_streak >= 10:
                            print("[CIRCUIT_BREAKER] Repeated non-auth consecutive zero-success batches (streak>=10); rotating exploration space.")
                            if not infinite:
                                auth_blocked = True
                                break
                            _consec_zero["non_auth_recoveries"] = 0
                            _rotate_infinite_exploration_space()
                        cooldown_until = max(cooldown_until, time.monotonic() + 60.0)
                    else:
                        _consec_zero["reauth_attempts"] += 1
                        print(
                            f"[CONSEC_FAIL_RECOVERY] {_consec_zero['count']} consecutive zero-success batches with confirmed auth expiry "
                            f"(probe={_probe_status}, attempt #{_consec_zero['reauth_attempts']}, err={_consec_zero['last_err']}); "
                            f"checking hot cookies before re-authenticating"
                        )
                        _consec_zero["count"] = 0
                        stats["consec_zero_batches"] = 0
                        if _check_and_apply_hot_cookie_wakeup():
                            re_ok = True
                        else:
                            try:
                                if hasattr(client, "_clear_session_cookies"):
                                    client._clear_session_cookies()
                                client.authenticated = False
                                _maybe_sync_to_drive(force=True)
                                re_ok = bool(
                                    authenticate_with_backoff(
                                        client,
                                        backoff_schedule=(2.0,) if not infinite else (30.0, 120.0, 300.0),
                                        standby_on_daily_limit=infinite,
                                        standby_prescreen_fn=_standby_prescreen,
                                    )
                                )
                            except Exception as _re_exc:
                                _logger.debug("Re-auth recovery error: %s", _re_exc)
                                re_ok = False
                        if not re_ok:
                            _cb_msg = "[CIRCUIT_BREAKER] Re-authentication failed or repeated consecutive zero-success batches; stopping safely without burning search space."
                            print(_cb_msg, flush=True)
                            _logger.warning(_cb_msg)
                            if not infinite:
                                auth_blocked = True
                                break
                            _consec_zero["reauth_attempts"] = 0
                            stats["last_batch_error"] = "AUTH_STANDBY_WAITING_RESET"
                            _maybe_sync_to_drive(force=True)
                            _reauth_blocked_until = (
                                client.get_auth_blocked_until_utc()
                                if hasattr(client, "get_auth_blocked_until_utc")
                                else None
                            ) or _next_est_sim_reset_utc_iso()
                            _woke_reauth = wait_in_auth_standby(
                                _reauth_blocked_until,
                                heartbeat_sec=45.0,
                                standby_prescreen_fn=_standby_prescreen,
                                standby_status_sync_fn=lambda: _maybe_sync_to_drive(force=True),
                                reason="REAUTH_EXHAUSTED_OR_DAILY_CAP",
                                client=client,
                            )
                            stats["last_batch_error"] = ""
                            if _woke_reauth:
                                cooldown_until = 0.0
                                _empty_dispatch_streak = 0
                                _timeout_backoff["remaining"] = 0
                                _timeout_backoff_regions.clear()
                                _consec_zero["count"] = 0
                                _last_session_keepalive_ts = time.monotonic()
                        if not _check_and_apply_hot_cookie_wakeup() and not getattr(client, "is_authenticated", False):
                            cooldown_until = max(cooldown_until, time.monotonic() + 120.0)

                _ka_interval = max(120.0, float(os.getenv("BRAIN_SESSION_KEEPALIVE_SEC", "900") or "900"))
                if (
                    infinite
                    and not auth_blocked
                    and getattr(client, "authenticated", False)
                    and getattr(client, "session", None) is not None
                    and not getattr(client, "offline_mode", False)
                    and (time.monotonic() - _last_session_keepalive_ts) >= _ka_interval
                ):
                    _last_session_keepalive_ts = time.monotonic()
                    try:
                        _ka_url = f"{str(getattr(client, 'BASE_URL', 'https://api.worldquantbrain.com')).rstrip('/')}/users/self"
                        _ka_resp = client.session.get(_ka_url, timeout=10.0)
                        _ka_code = int(getattr(_ka_resp, "status_code", 0) or 0)
                        if _ka_code == 200:
                            _logger.debug("[SESSION_KEEPALIVE] /users/self HTTP 200")
                        elif _ka_code == 401:
                            _logger.warning("[SESSION_KEEPALIVE] /users/self returned 401; marking for refresh")
                            client.authenticated = False
                    except Exception as _ka_exc:
                        _logger.debug("[SESSION_KEEPALIVE] skipped: %s", _ka_exc)

                exhausted = False
                if (
                    infinite
                    and is_consultant_mode()
                    and not ((vault_db_path is not None) or (datasets is not None))
                    and not os.getenv("PYTEST_CURRENT_TEST")
                    and get_bool_env("BRAIN_CONTINUOUS_LOCAL_PRESCREEN", default=True)
                    and not _bg_prescreen_state.get("running")
                    and len(in_flight) < max(2, eff_workers // 2)
                    and (time.monotonic() - float(_bg_prescreen_state.get("last_ts", 0.0))) >= max(15.0, float(os.getenv("BRAIN_LOCAL_PRESCREEN_INTERVAL_SEC", "1800.0") or "1800.0"))
                ):
                    _bg_prescreen_state["running"] = True
                    _bg_prescreen_state["last_ts"] = time.monotonic()
                    def _bg_local_prescreen() -> None:
                        try:
                            _standby_prescreen(max_pending_cap=0)
                        except Exception as _lp_exc:
                            _logger.debug("_bg_local_prescreen skipped: %s", _lp_exc)
                        finally:
                            _bg_prescreen_state["running"] = False
                    threading.Thread(target=_bg_local_prescreen, name="brain-local-prescreen-bg", daemon=True).start()
                if time.monotonic() >= cooldown_until:
                    dispatch_cap = max(1, min(eff_workers, _aimd["cap"], _max_ms_cap))
                    if is_consultant_mode():
                        if not _ra_probe_state.get("sa_running") and (time.monotonic() - float(_ra_probe_state.get("sa_last_ts", 0.0))) >= 3600.0:
                            _ra_probe_state["sa_running"] = True
                            _ra_probe_state["sa_last_ts"] = time.monotonic()
                            def _bg_super_alpha() -> None:
                                try:
                                    _sa_loop = maybe_run_daily_super_alpha(client, vault.db_path)
                                    if isinstance(_sa_loop, dict):
                                        stats["superalpha_status"] = {
                                            "at_utc": datetime.now(timezone.utc).isoformat(),
                                            "ran": bool(_sa_loop.get("ran")),
                                            "reason": str(_sa_loop.get("reason") or _sa_loop.get("status") or ""),
                                            "account_level": str(_sa_loop.get("account_level") or ""),
                                        }
                                except Exception as _sa_exc:
                                    _logger.debug("maybe_run_daily_super_alpha skipped: %s", _sa_exc)
                                finally:
                                    _ra_probe_state["sa_running"] = False
                            threading.Thread(target=_bg_super_alpha, name="brain-superalpha-bg", daemon=True).start()
                        if (not _ra_probe_state.get("ra_disabled")) and (not _ra_probe_state.get("ra_running")) and (time.monotonic() - float(_ra_probe_state.get("last_ts", 0.0))) >= 3600.0:
                            _ra_probe_state["ra_running"] = True
                            _ra_probe_state["last_ts"] = time.monotonic()
                            def _bg_ra_probe() -> None:
                                try:
                                    from worldquant_brain.alpha_template_expander import _REGION_AGNOSTIC_FAMILIES
                                    _ra_idx = int(_ra_probe_state.get("idx", 0)) % len(_REGION_AGNOSTIC_FAMILIES)
                                    _ra_probe_state["idx"] = _ra_idx + 1
                                    _ra_res = run_region_agnostic_probe(client, _REGION_AGNOSTIC_FAMILIES[_ra_idx], quick_mode=True)
                                    if isinstance(_ra_res, dict) and "not available" in str(_ra_res.get("error") or "").lower():
                                        _ra_probe_state["ra_disabled"] = True
                                    if isinstance(_ra_res, dict) and _ra_res.get("alpha_id"):
                                        _ra_res.setdefault("stage", "STAGE1")
                                        _ra_res.setdefault("dataset_id", "region_agnostic_pv")
                                        _ra_result_queue.put(_ra_res)
                                except Exception as _ra_exc:
                                    _logger.debug("run_region_agnostic_probe skipped: %s", _ra_exc)
                                finally:
                                    _ra_probe_state["ra_running"] = False
                            threading.Thread(target=_bg_ra_probe, name="brain-ra-probe-bg", daemon=True).start()
                    _dyn_alloc: dict[str, Any] = {}
                    _explore_targets: list[dict[str, Any]] = []
                    _port_budget = dispatch_cap
                    if is_consultant_mode() and len(in_flight) < dispatch_cap:
                        _now_da = time.monotonic()
                        if _dyn_alloc_cache["ts"] > 0.0 and (_now_da - float(_dyn_alloc_cache["ts"])) < 120.0 and int(_dyn_alloc_cache["cap"]) == dispatch_cap:
                            _dyn_alloc = dict(_dyn_alloc_cache["alloc"])
                            _explore_targets = list(_dyn_alloc_cache["targets"])
                            _port_budget = int(_dyn_alloc_cache["port_budget"])
                        else:
                            try:
                                from worldquant_brain.consultant_rules import compute_dynamic_slot_allocation, load_live_gold_catalog, sanitize_regional_sim_settings
                                _cat_live = load_live_gold_catalog()
                                _unavail_live = {str(x).strip().upper() for x in (_cat_live.get("regions_unavailable") or ())}
                                _live_regs = [
                                    str(x).strip().upper()
                                    for x in (_cat_live.get("regions_accessible") or _cat_live.get("regions_unlocked") or [])
                                    if str(x).strip().upper() not in _unavail_live
                                ] or ["USA", "JPN", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN", "AMR"]
                                _submitted_rows = _load_submitted_vault_alphas(Path(vault.db_path), ttl_sec=60.0)
                                _dyn_alloc = compute_dynamic_slot_allocation(_submitted_rows, unlocked_regions=list(_live_regs), total_slots=max(2, dispatch_cap))
                                _explore_targets = list(_dyn_alloc.get("exploration_slots") or [])
                                try:
                                    _osm_p_live = Path(__file__).resolve().parents[1] / "data_persistence" / "osmosis_allocation_plan.json"
                                    _osm_raw_live = json.loads(_osm_p_live.read_text(encoding="utf-8")) if _osm_p_live.is_file() else {}
                                    _osm_gaps_live = _ds_extract_osmosis_gaps(_osm_raw_live)
                                    _ds_prios_live = _ds_compute_weights(
                                        osmosis_gaps=_osm_gaps_live,
                                        pyramid_deficits=None,
                                        now_utc=datetime.now(timezone.utc),
                                    )
                                    _ds_w_map = {
                                        (str(p.region).upper(), int(p.delay)): float(p.weight)
                                        for p in _ds_prios_live
                                    }
                                    if _ds_w_map and _explore_targets:
                                        _explore_targets = sorted(
                                            _explore_targets,
                                            key=lambda _t: -_ds_w_map.get(
                                                (str(_t.get("region") or "").upper(), int(_t.get("delay") if _t.get("delay") is not None else 1)),
                                                0.0,
                                            ),
                                        )
                                        if ("EUR", 1) in _ds_w_map and not any(
                                            str(_t.get("region") or "").upper() == "EUR" and int(_t.get("delay") if _t.get("delay") is not None else 1) == 1
                                            for _t in _explore_targets
                                        ):
                                            _explore_targets.insert(0, {"region": "EUR", "delay": 1, "universe": "TOP2500", "neutralization": "SUBINDUSTRY", "maxTrade": "ON", "reason": "OSMOSIS_EUR_D1_GAP"})
                                except Exception as _ds_steer_exc:
                                    _logger.debug("dispatch_scheduler live steering skipped: %s", _ds_steer_exc)
                                try:
                                    from worldquant_brain.consultant_rules import is_cac_2026_active
                                    if is_cac_2026_active() and "CHN" in _live_regs:
                                        _chn_slots = [t for t in _explore_targets if str(t.get("region") or "").upper() == "CHN"]
                                        _other_slots = [t for t in _explore_targets if str(t.get("region") or "").upper() != "CHN"]
                                        if not _chn_slots:
                                            _chn_slots = [{"region": "CHN", "universe": "TOP2000U", "neutralization": "SUBINDUSTRY", "maxTrade": "ON"}]
                                        _explore_targets = _chn_slots + _other_slots
                                except Exception as _cac_exc:
                                    _logger.debug("CAC CHN slot prioritization skipped: %s", _cac_exc)
                                _port_budget = max(1, int(_dyn_alloc.get("refinement_and_port_slot_count", 1) or 1))
                                _dyn_alloc_cache.update({
                                    "ts": _now_da,
                                    "cap": dispatch_cap,
                                    "alloc": dict(_dyn_alloc),
                                    "targets": list(_explore_targets),
                                    "port_budget": _port_budget,
                                })
                            except Exception as _exc:
                                _logger.debug('Suppressed non-fatal exception: %s', _exc)
                    _port_dispatched_cycle = 0
                    _empty_dispatch_streak = 0
                    while len(in_flight) < dispatch_cap and time.monotonic() < deadline:
                        _now_est_d = _current_est_date()
                        if _daily_sim_guard["est_date"] != _now_est_d:
                            _daily_sim_guard.update({"est_date": _now_est_d, "remaining": None, "conserve_mode": False, "conc_429_streak": 0})
                        elif (not _daily_sim_guard["conserve_mode"]) and (stats["completed"] + stats["failed"]) >= get_int_env("BRAIN_POST_QUOTA_STAGE1_SOFT_CAP", 25000):
                            try:
                                with managed_connection(str(vault.db_path), timeout=2.0, readonly=True) as _qchk:
                                    _q_cnt = int((_qchk.execute("SELECT COUNT(*) FROM brain_daily_submissions WHERE submitted_date = ? AND COALESCE(UPPER(submission_type), 'REGULAR') NOT IN ('POWER_POOL_PURE', 'SUPERALPHA')", (_now_est_d,)).fetchone() or [0])[0])
                                    if _q_cnt >= max_daily:
                                        _daily_sim_guard["conserve_mode"] = True
                                        print(f"[DAILY_SIM_CONSERVE] Daily submission quota ({_q_cnt}/{max_daily}) filled for {_now_est_d}; conserving Stage-1 sims", flush=True)
                            except Exception as _qchk_exc:
                                _logger.debug("daily submission quota conserve check skipped: %s", _qchk_exc)
                        batch: list[dict[str, Any]] = []
                        if _overflow_batches:
                            _ready_idx = next((_oi for _oi, _ob in enumerate(_overflow_batches) if len(_ob) >= 8), None)
                            if _ready_idx is not None:
                                batch = _overflow_batches.pop(_ready_idx)
                            elif len(_overflow_batches) >= 2:
                                _head_ov = _overflow_batches.pop(0)
                                _hs0 = dict(_head_ov[0].get("settings") or {})
                                _hkey = (
                                    str(_hs0.get("region") or "USA").upper(),
                                    str(_hs0.get("universe") or "TOP3000").upper(),
                                    int(_hs0.get("delay") if _hs0.get("delay") is not None else 1),
                                    str(_hs0.get("simulationMode") or "QUICK").upper(),
                                )
                                for _mi in range(len(_overflow_batches) - 1, -1, -1):
                                    _cand_ov = _overflow_batches[_mi]
                                    if not _cand_ov:
                                        _overflow_batches.pop(_mi)
                                        continue
                                    _cs0 = dict(_cand_ov[0].get("settings") or {})
                                    _ckey = (
                                        str(_cs0.get("region") or "USA").upper(),
                                        str(_cs0.get("universe") or "TOP3000").upper(),
                                        int(_cs0.get("delay") if _cs0.get("delay") is not None else 1),
                                        str(_cs0.get("simulationMode") or "QUICK").upper(),
                                    )
                                    if _ckey == _hkey and len(_head_ov) + len(_cand_ov) <= 10:
                                        _head_ov.extend(_overflow_batches.pop(_mi))
                                if len(_head_ov) >= 8:
                                    batch = _head_ov
                                else:
                                    _overflow_batches.append(_head_ov)
                            elif exhausted or (not in_flight and len(_overflow_batches[0]) > 0):
                                batch = _overflow_batches.pop(0)
                        _batch_is_qf_underutil = False
                        if batch:
                            try:
                                from worldquant_brain.consultant_rules import is_quota_free_underutilized_alpha, load_cached_underutilized_fields
                                _qf_ok = True
                                for _bi in batch:
                                    _bs = _bi.get("settings") if isinstance(_bi.get("settings"), Mapping) else {}
                                    _br = str(_bs.get("region") or _bi.get("region") or "USA").strip().upper()
                                    _bd = int(_bs.get("delay") if _bs.get("delay") is not None else (_bi.get("delay") if _bi.get("delay") is not None else 1))
                                    _uf = load_cached_underutilized_fields(_br, _bd)
                                    if not is_quota_free_underutilized_alpha(str(_bi.get("expression") or ""), _uf):
                                        _qf_ok = False
                                        break
                                _batch_is_qf_underutil = _qf_ok
                            except Exception:
                                _batch_is_qf_underutil = False
                        if _p246_pacer is not None and (not _daily_sim_guard["conserve_mode"]):
                            _effective_sims_done = max(
                                0,
                                int(stats["completed"]) + int(stats["failed"]) - int(stats.get("rate_limited_failed", 0)) - int(stats.get("quota_free_sims", 0)),
                            )
                            _p246_dec = _p246_pacer.evaluate(
                                est_date=_now_est_d,
                                daily_sims_done=_effective_sims_done,
                                is_high_priority=_batch_is_qf_underutil,
                            )
                            if (not _p246_dec.get("allow_stage1", True)) and (not _batch_is_qf_underutil):
                                _daily_sim_guard["conserve_mode"] = True
                                print(f"[P246_PACER] {_p246_dec.get('reason')}; pausing blind Stage-1 (rescues stay active)", flush=True)
                            elif (not _batch_is_qf_underutil) and float(_p246_dec.get("sleep_sec") or 0.0) > 0.0 and not in_flight:
                                time.sleep(min(5.0, float(_p246_dec["sleep_sec"])))
                        _dispatched_turn = int(_producer_rr.get("dispatched_batches", 0))
                        _active_full_count = sum(1 for _mf in in_flight if in_flight_modes.get(_mf) == "FULL")
                        _max_full_inflight = max(2, min(3, dispatch_cap // 3)) if dispatch_cap >= 4 else max(1, dispatch_cap - 1)
                        _afv2_eng_ref = _afv2_holder.get("engine")
                        _has_pending_full_promo = bool(
                            _afv2_eng_ref is not None
                            and hasattr(_afv2_eng_ref, "has_pending_full_promote")
                            and _afv2_eng_ref.has_pending_full_promote()
                        )
                        _ai_pool_dir = BASE_DIR / "ai_tuned_alphas"
                        _now_ai_chk = time.monotonic()
                        _fresh_cache_ts = float(_ra_probe_state.get("ai_fresh_ts", 0.0) or 0.0)
                        if (_now_ai_chk - _fresh_cache_ts) < 30.0 and "ai_fresh_val" in _ra_probe_state:
                            _has_fresh_ai_batch = bool(_ra_probe_state["ai_fresh_val"])
                        else:
                            try:
                                _master_apf = _ai_pool_dir / "ai_tuned_batch_master.json"
                                _newest_apfs = ([_master_apf] if _master_apf.is_file() else []) + (sorted(_ai_pool_dir.glob("ai_tuned_batch_*.json"), key=lambda p: p.name, reverse=True)[:25] if _ai_pool_dir.exists() else [])
                                _has_fresh_ai_batch = any((time.time() - _apf.stat().st_mtime) < 43200.0 for _apf in _newest_apfs)
                            except OSError:
                                _has_fresh_ai_batch = False
                            _ra_probe_state["ai_fresh_ts"] = _now_ai_chk
                            _ra_probe_state["ai_fresh_val"] = _has_fresh_ai_batch
                        _p426_miner_tag = "P426_MINER_UNLOCK_QUICK_SLOTS_AND_FIFO_DRAIN"
                        _ = _p426_miner_tag
                        _P434_MINER_AI_POOL_FAST_DRAIN = True
                        _p434_fast_drain = False
                        try:
                            from worldquant_brain.ai_tuned_pool_loader import is_ai_tuned_pool_fast_drain_active
                            _p434_fast_drain = is_ai_tuned_pool_fast_drain_active(_ai_pool_dir)
                        except Exception as _fd_exc:
                            _logger.debug("ai_tuned_pool fast_drain check skipped: %s", _fd_exc)
                            _p434_fast_drain = False
                        _p443_ai_priority_only = str(os.getenv("BRAIN_AI_POOL_PRIORITY_ONLY", "0") or "0").strip().lower() not in ("0", "false", "no", "off")
                        _p443_tag = "P443_AI_POOL_PRIORITY_AND_STAGE2_PROMOTE_FIRST"
                        _ = _p443_tag
                        if not batch and stage2_full_promote_queue and ((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"]):
                            _safe_cap_p443 = max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or "10")))
                            _head_s = dict(stage2_full_promote_queue[0].get("settings") or {})
                            _anchor_p443 = (
                                str(_head_s.get("region") or "USA").strip().upper(),
                                str(_head_s.get("universe") or "TOP3000").strip().upper(),
                                int(_head_s.get("delay") if _head_s.get("delay") is not None else 1),
                            )
                            _promo_lim_p443 = min(eff_batch, _safe_cap_p443)
                            _promo_batch_p443: list[dict[str, Any]] = []
                            _rem_promo_p443: list[dict[str, Any]] = []
                            for _qi in stage2_full_promote_queue:
                                _qs = dict(_qi.get("settings") or {})
                                _qkey = (
                                    str(_qs.get("region") or "USA").strip().upper(),
                                    str(_qs.get("universe") or "TOP3000").strip().upper(),
                                    int(_qs.get("delay") if _qs.get("delay") is not None else 1),
                                )
                                if len(_promo_batch_p443) < _promo_lim_p443 and _qkey == _anchor_p443:
                                    _qs["simulationMode"] = "FULL"
                                    _qs["testPeriod"] = "P0Y0M"
                                    _qs.pop("test_period", None)
                                    _qi["settings"] = _qs
                                    _promo_batch_p443.append(_qi)
                                else:
                                    _rem_promo_p443.append(_qi)
                            stage2_full_promote_queue[:] = _rem_promo_p443
                            if _promo_batch_p443:
                                batch = _promo_batch_p443
                                print(
                                    f"[STAGE2_FULL_PROMOTE] Dispatched {len(batch)} promoted FULL alpha(s) ({_anchor_p443[0]}/{_anchor_p443[1]}/D{_anchor_p443[2]})",
                                    flush=True,
                                )
                        _ai_cooled_regs: set[str] = set()
                        _ai_cooled_rd: set[tuple[str, int]] = set()
                        try:
                            from worldquant_brain.reserve_retest_engine import _load_cooled_down_region_delays as _load_crd_ms
                            _ai_cooled_rd = set(_load_crd_ms(vault.db_path) or ())
                        except Exception as _crd_exc:
                            _logger.debug("miner_service cooled region_delay load skipped: %s", _crd_exc)
                        try:
                            _cf_ms_p = Path(__file__).resolve().parents[1] / "data_persistence" / "continuous_feedback_state.json"
                            if _cf_ms_p.is_file():
                                _cf_br_ms = (json.loads(_cf_ms_p.read_text(encoding="utf-8-sig")).get("brain") or {})
                                for _cr_s in (_cf_br_ms.get("cooled_down_regions") or []):
                                    _cr_u = str(_cr_s or "").strip().upper()
                                    if _cr_u:
                                        _ai_cooled_regs.add(_cr_u)
                                for _crd_s in (_cf_br_ms.get("cooled_down_region_delays") or []):
                                    _crd_u = str(_crd_s or "").strip().upper()
                                    if "|D" in _crd_u:
                                        _rp_c, _dp_c = _crd_u.split("|D", 1)
                                        if _rp_c and _dp_c.isdigit():
                                            _ai_cooled_rd.add((_rp_c.strip(), int(_dp_c)))
                        except Exception as _cf_ms_exc:
                            _logger.debug("miner_service continuous_feedback cooldown load skipped: %s", _cf_ms_exc)
                        if not batch and reserve_retest_engine is not None and ((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"]):
                            try:
                                _db_s2_b = reserve_retest_engine.pop_next_batch(batch_size=eff_batch, job_types=("STAGE2_FULL_PROMOTE",))
                                if _db_s2_b:
                                    batch = _db_s2_b
                            except Exception as _s2_p443_exc:
                                _logger.debug("P443 DB STAGE2_FULL_PROMOTE pop skipped: %s", _s2_p443_exc)
                        _p426_env_streak = int(os.getenv("BRAIN_AI_STREAK_CAP", "6") or "6")
                        _p420_ai_streak_cap = max(3, min(8, _p426_env_streak)) if _p434_fast_drain else max(2, min(6, _p426_env_streak))
                        _p420_boost_tag = "P553_AI_STREAK_BOOST_8X10"
                        _ = _p420_boost_tag
                        _p570_pol = resolve_p570_dispatch_policy(datasets_override=(datasets is not None))
                        _p570_local_free_only = bool(_p570_pol["local_free_only"])
                        _p426_full_slots_busy = (_active_full_count >= _max_full_inflight) and (not _daily_sim_guard["conserve_mode"])
                        _p434_drain_old_enabled = str(os.getenv("BRAIN_AI_POOL_DRAIN_OLD", "1") or "1").strip().lower() not in ("0", "false", "no", "off")
                        _p426_drain_old_turn = ((_dispatched_turn % 2 == 1) if _p434_fast_drain else (_dispatched_turn % 3 == 2)) and _p434_drain_old_enabled and bool(_p570_pol["drain_oldest_ai"])
                        if not batch and (not _daily_sim_guard["conserve_mode"]) and _afv2_holder.get("engine") is not None and _has_pending_full_promo:
                            try:
                                _af_cat_p = _afv2_holder.get("catalog") or {}
                                _cur_freg_p = str(funnel.base_settings.get("region") or "USA").strip().upper() or "USA"
                                if datasets_fields and not _af_cat_p.get(_cur_freg_p):
                                    _af_cat_p[_cur_freg_p] = dict(datasets_fields)
                                _af_promo_b = _afv2_holder["engine"].next_batch(
                                    _af_cat_p,
                                    batch_size=eff_batch,
                                    flush_partial_full=True,
                                    allow_full=True,
                                )
                                if _af_promo_b:
                                    batch = _af_promo_b
                                    _producer_rr["ai_streak"] = 0
                            except Exception as _af_promo_exc:
                                _logger.debug("P499 AFV2 priority FULL_PROMOTE pop skipped: %s", _af_promo_exc)
                        _p599_dual = resolve_p599_dual_track_budget(
                            _dispatched_turn,
                            base_sims_today=int(stats.get("base_sims_today", 0)),
                            extra_sims_today=int(stats.get("extra_sims_today", 0)),
                            conserve_mode=bool(_daily_sim_guard["conserve_mode"]),
                        )
                        _uf_turn_active = bool(_p599_dual["full_free_turn"])
                        _p599_prefer_ai = bool(_p599_dual["prefer_ai_pool"])
                        from worldquant_brain.pipeline_v2.ai_pool_scheduler import AIPoolSlotScheduler as _P619AIScheduler
                        _p619_ai_sched = _P619AIScheduler()
                        _p619_ai_dec = _p619_ai_sched.resolve_ai_pool_turn(
                            _dispatched_turn,
                            ai_sims_today=int(stats.get("ai_tuned_sims_today", 0)),
                            total_sims_today=max(0, int(stats.get("completed", 0)) + int(stats.get("failed", 0))),
                            tier_a_available=True,
                            has_gap_themes=True,
                            conserve_mode=bool(_daily_sim_guard["conserve_mode"]),
                            datasets_override=(datasets is not None),
                        )
                        _allow_ai_tuned_turn = (
                            (datasets is None)
                            if (_p443_ai_priority_only or _p599_prefer_ai or _p619_ai_dec.allocate_ai)
                            else (
                                (datasets is None) and (not _has_pending_full_promo)
                                if _p570_local_free_only
                                else (
                                    (datasets is None)
                                    and (not _has_pending_full_promo)
                                    and (_producer_rr["ai_streak"] < _p420_ai_streak_cap)
                                    and ((_dispatched_turn % 2 == 0) or _has_fresh_ai_batch or _p426_full_slots_busy or _p434_fast_drain or _daily_sim_guard["conserve_mode"])
                                )
                            )
                        )
                        if not batch and (not _p570_local_free_only) and (not _daily_sim_guard["conserve_mode"]) and (not _uf_turn_active) and (_dispatched_turn % 5 == 0):
                            _kb_ev_prio_breaker = _get_miner_submodule_breaker()
                            if _kb_ev_prio_breaker is None or not _kb_ev_prio_breaker.is_open("kb_ev_priority_queue"):
                                try:
                                    _evq_excl_prio: list[str] = []
                                    _af_ep = _afv2_holder.get("engine")
                                    if _af_ep is not None and hasattr(_af_ep, "_adaptive_scheduler"):
                                        _ep_snap = _af_ep._adaptive_scheduler.refresh()
                                        _evq_excl_prio = [
                                            str(_r).strip().upper()
                                            for _r, _m in (_ep_snap.get("region_scores") or {}).items()
                                            if bool((_m or {}).get("cooled_down")) and not bool((_m or {}).get("d0_exempt_from_cooldown"))
                                        ]
                                    try:
                                        _fb_evq_p = BASE_DIR / "data_persistence" / "continuous_feedback_state.json"
                                        if _fb_evq_p.is_file():
                                            _fb_evq_raw = json.loads(_fb_evq_p.read_text(encoding="utf-8-sig"))
                                            for _cr_ev in ((_fb_evq_raw.get("brain") or {}).get("cooled_down_regions") or []):
                                                _cr_ev_u = str(_cr_ev).strip().upper()
                                                if _cr_ev_u and _cr_ev_u not in _evq_excl_prio:
                                                    _evq_excl_prio.append(_cr_ev_u)
                                    except Exception as _fb_evq_exc:
                                        _logger.debug("EVQ feedback cooldown merge skipped: %s", _fb_evq_exc)
                                    _kb_ev_prio_b = _pop_kb_ev_priority_batch(limit=eff_batch, homogeneous_region=True, exclude_regions=_evq_excl_prio)
                                    if _kb_ev_prio_b:
                                        batch = _kb_ev_prio_b
                                        print(f"[KB_EV_PRIORITY_QUEUE] Priority turn dispatched {len(batch)} alpha(s)", flush=True)
                                    if _kb_ev_prio_breaker is not None:
                                        _kb_ev_prio_breaker.record_success("kb_ev_priority_queue")
                                except Exception as _kbe_prio_exc:
                                    if _kb_ev_prio_breaker is not None:
                                        _kb_ev_prio_breaker.record_failure("kb_ev_priority_queue", exc=_kbe_prio_exc, reason=str(_kbe_prio_exc))
                                    _logger.debug("kb_ev_priority_queue priority pop skipped: %s", _kbe_prio_exc)
                        _p583_eff_done = max(
                            0,
                            int(stats["completed"]) + int(stats["failed"]) - int(stats.get("rate_limited_failed", 0)) - int(stats.get("quota_free_sims", 0)),
                        )
                        _p583_cadence = resolve_p583_free_track_cadence(
                            _dispatched_turn,
                            conserve_mode=bool(_daily_sim_guard["conserve_mode"]),
                            effective_sims_done=_p583_eff_done,
                            daily_quota_soft_cap=get_int_env("BRAIN_POST_QUOTA_STAGE1_SOFT_CAP", 25000),
                            local_free_only=_p570_local_free_only,
                        )
                        if not batch and _underutil_producer is not None and _underutil_producer.has_available_catalog() and (datasets is None) and _uf_turn_active:
                            try:
                                _uf_excl = tuple(sorted(set(("KOR", "TWN", "HKG", "DEU", "GBR")) if str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() not in ("1", "true", "yes") else {"DEU", "GBR"}))
                                _uf_b = _underutil_producer.next_batch(batch_size=min(10, eff_batch), exclude_regions=_uf_excl)
                                if _uf_b:
                                    batch = _uf_b
                                    _batch_is_qf_underutil = True
                                    _uf_stage = str(batch[0].get("stage") or "UNDERUTILIZED_FREE_D1")
                                    _uf_dly = int((batch[0].get("settings") or {}).get("delay", 1))
                                    print(f"[{_uf_stage}] Dispatched {len(batch)} quota-free single-dataset alpha(s) ({batch[0]['settings']['region']}/D{_uf_dly}/{batch[0]['dataset_id']})", flush=True)
                            except Exception as _uf_exc:
                                _logger.debug("UnderutilizedFreeTrackProducer dispatch skipped: %s", _uf_exc)
                        if not batch and _allow_ai_tuned_turn:
                            _ai_breaker = _get_miner_submodule_breaker()
                            if _ai_breaker is not None and _ai_breaker.is_open("ai_tuned_pool_loader"):
                                _logger.warning("[CIRCUIT_BREAKER] Skipping ai_tuned_pool_loader (OPEN)")
                            else:
                              try:
                                from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
                                _cold_ai_regs: list[str] = []
                                _cold_ai_reg_delays: list[str] = []
                                _ai_glob_cold = False
                                if (not _daily_sim_guard["conserve_mode"]) and (not _p443_ai_priority_only):
                                    try:
                                        with managed_connection(str(vault.db_path), timeout=2.0, readonly=True) as _aic_conn:
                                            _g_ai = _aic_conn.execute(
                                                "SELECT COUNT(*), "
                                                "SUM(CASE WHEN outcome IN ('PASSED', 'SUBMITTED') THEN 1 ELSE 0 END), "
                                                "SUM(CASE WHEN outcome = 'NEAR_MISS' THEN 1 ELSE 0 END) "
                                                "FROM funnel_reference_db "
                                                "WHERE stage IN ('AI_TUNED_RESCUE', 'AI_TUNED_QUICK') AND datetime(updated_at) >= datetime('now', '-7 days')"
                                            ).fetchone()
                                            _g_cnt = int((_g_ai[0] if _g_ai else 0) or 0)
                                            _g_pass = int((_g_ai[1] if _g_ai else 0) or 0)
                                            _g_nm = int((_g_ai[2] if _g_ai else 0) or 0)
                                            if (_g_cnt >= 50 and _g_pass == 0 and (_g_nm / float(max(1, _g_cnt))) < 0.03) or (_g_cnt >= 200 and (_g_pass / float(max(1, _g_cnt))) < 0.002):
                                                _ai_glob_cold = True
                                            for _cr_row in _aic_conn.execute(
                                                "SELECT COALESCE(UPPER(json_extract(settings_json, '$.region')), 'USA') AS reg, "
                                                "COALESCE(CAST(json_extract(settings_json, '$.delay') AS INTEGER), 1) AS dly, "
                                                "COUNT(*) AS cnt, "
                                                "SUM(CASE WHEN outcome IN ('PASSED', 'SUBMITTED') THEN 1 ELSE 0 END) AS passes, "
                                                "SUM(CASE WHEN outcome = 'NEAR_MISS' THEN 1 ELSE 0 END) AS nms "
                                                "FROM funnel_reference_db "
                                                "WHERE stage IN ('AI_TUNED_RESCUE', 'AI_TUNED_QUICK') AND datetime(updated_at) >= datetime('now', '-7 days') "
                                                "GROUP BY reg, dly"
                                            ).fetchall():
                                                _cr_r = str(_cr_row[0] or "").strip().upper()
                                                _cr_d = int(_cr_row[1] if _cr_row[1] is not None else 1)
                                                _cr_cnt = int(_cr_row[2] or 0)
                                                _cr_pass = int(_cr_row[3] or 0)
                                                _cr_nm = int(_cr_row[4] or 0)
                                                if _cr_cnt >= 40 and _cr_pass == 0 and (_cr_nm / float(max(1, _cr_cnt))) < 0.02:
                                                    _cold_ai_reg_delays.append(f"{_cr_r}|D{_cr_d}")
                                                    if _cr_d == 1 and _cr_r != "USA":
                                                        _cold_ai_regs.append(_cr_r)
                                    except Exception as _cr_exc:
                                        _logger.debug("AI cold-region SQLite check warning: %s", _cr_exc)
                                        _cold_ai_regs = []
                                        _cold_ai_reg_delays = []
                                _adaptive_cooled_regs: list[str] = []
                                _adaptive_cooled_rd: list[str] = []
                                _usa_d0_exempt_ai = False
                                try:
                                    _af_eng = _afv2_holder.get("engine")
                                    if _af_eng is not None and hasattr(_af_eng, "_adaptive_scheduler"):
                                        _ad_snap = _af_eng._adaptive_scheduler.refresh()
                                        _reg_scores_ad = _ad_snap.get("region_scores") or {}
                                        _usa_d0_exempt_ai = bool((_reg_scores_ad.get("USA") or {}).get("d0_exempt_from_cooldown"))
                                        for _ad_reg, _ad_meta in _reg_scores_ad.items():
                                            if bool((_ad_meta or {}).get("cooled_down")) and not bool((_ad_meta or {}).get("d0_exempt_from_cooldown")):
                                                _ad_reg_u = str(_ad_reg).strip().upper()
                                                if _ad_reg_u and _ad_reg_u not in _adaptive_cooled_regs:
                                                    _adaptive_cooled_regs.append(_ad_reg_u)
                                                if _ad_reg_u and _ad_reg_u not in _cold_ai_regs:
                                                    _cold_ai_regs.append(_ad_reg_u)
                                        for _rd_s in (_ad_snap.get("cooled_down_region_delays") or []):
                                            _rd_u = str(_rd_s or "").strip().upper()
                                            if _rd_u and _rd_u not in _adaptive_cooled_rd:
                                                _adaptive_cooled_rd.append(_rd_u)
                                except Exception as _ad_exc:
                                    _logger.debug("Adaptive cold-region merge warning: %s", _ad_exc)
                                if _usa_d0_exempt_ai:
                                    _cold_ai_reg_delays = [x for x in _cold_ai_reg_delays if x != "USA|D0"]
                                    _adaptive_cooled_rd = [x for x in _adaptive_cooled_rd if x != "USA|D0"]
                                _eff_ai_excl_rd = list(dict.fromkeys(list(_adaptive_cooled_rd) + list(_cold_ai_reg_delays)))
                                if _ai_glob_cold and (not _p443_ai_priority_only) and (not _p599_prefer_ai):
                                    _p420_ai_streak_cap = 2 if _p434_fast_drain else 1
                                _ai_safe_cap = max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or "10")))
                                _ai_batch_cap = min(eff_batch, _ai_safe_cap)
                                _ai_probe_turn = (
                                    _p443_ai_priority_only
                                    or _p599_prefer_ai
                                    or _p570_local_free_only
                                    or _p619_ai_dec.bypass_global_cold
                                    or (not _ai_glob_cold)
                                    or (_p434_fast_drain and (_dispatched_turn % 3 == 0))
                                    or (_dispatched_turn % 12 == 10)
                                )
                                if _ai_probe_turn:
                                    if _p443_ai_priority_only or _p599_prefer_ai or _p619_ai_dec.bypass_global_cold:
                                        _eff_ai_excl: list[str] = []
                                        _eff_rd_arg: list[str] = []
                                    elif _dispatched_turn % 12 == 10:
                                        _eff_ai_excl = list(_cold_ai_regs)
                                        _eff_rd_arg = list(_eff_ai_excl_rd)
                                    elif _p434_fast_drain or _p426_drain_old_turn:
                                        _eff_ai_excl = list(dict.fromkeys(list(_adaptive_cooled_regs) + list(_cold_ai_regs)))
                                        _eff_rd_arg = list(_eff_ai_excl_rd)
                                    else:
                                        _eff_ai_excl = list(_cold_ai_regs)
                                        _eff_rd_arg = list(_eff_ai_excl_rd)
                                    _ai_tuned_b = load_ai_tuned_pool_batch(
                                        vault.db_path,
                                        limit=_ai_batch_cap,
                                        exclude_regions=_eff_ai_excl,
                                        exclude_region_delays=_eff_rd_arg,
                                        drain_oldest=_p426_drain_old_turn,
                                        prefer_quick_only=_p426_full_slots_busy,
                                        force_quick_d1=(_p434_fast_drain or _p443_ai_priority_only or _p599_prefer_ai),
                                    )
                                else:
                                    _ai_tuned_b = []
                                if _ai_tuned_b:
                                    _p619_packed = _p619_ai_sched.pack_ai_batches(
                                        _ai_tuned_b,
                                        (),
                                        target_batch_size=_ai_batch_cap,
                                        max_batches=1,
                                    )
                                    batch = _p619_packed[0] if _p619_packed else _ai_tuned_b
                                    _producer_rr["ai_streak"] += 1
                                    _ai_pad_cap = min(eff_batch, 10)
                                    _ai_pad_cap = max(_ai_pad_cap, _ai_batch_cap)
                                    _p423_ai_mode = str((batch[0].get("settings") or {}).get("simulationMode") or "FULL").strip().upper() or "FULL"
                                    if (not _p443_ai_priority_only) and _afv2_holder.get("engine") is not None:
                                        _p249_cat = _afv2_holder.get("catalog") or {}
                                        _p249_reg = str((batch[0].get("settings") or {}).get("region") or "USA").strip().upper()
                                        if datasets_fields and not _p249_cat.get(_p249_reg) and _p249_reg == str(funnel.base_settings.get("region") or "USA").strip().upper():
                                            _p249_cat[_p249_reg] = dict(datasets_fields)
                                        if _p423_ai_mode == "FULL" and hasattr(_afv2_holder["engine"], "_top_up_full_batch"):
                                            _full_pad_cap = min(_ai_pad_cap, max(4, min(10, int(os.getenv("BRAIN_FULL_SIM_SAFE_BATCH_SIZE", "10") or "10"))))
                                            if len(batch) < _full_pad_cap:
                                                try:
                                                    _orig_n = len(batch)
                                                    batch = _afv2_holder["engine"]._top_up_full_batch(batch, _p249_cat, _full_pad_cap)
                                                    if len(batch) > _orig_n:
                                                        print(f"[AI_TUNED_POOL] P249 padded {_orig_n} -> {len(batch)}/{_full_pad_cap} homogeneous FULL alphas ({_p249_reg})", flush=True)
                                                except Exception as _p249_exc:
                                                    _logger.debug("P249 AI_TUNED FULL pad skipped: %s", _p249_exc)
                                        elif _p423_ai_mode == "QUICK" and hasattr(_afv2_holder["engine"], "_top_up_quick_batch"):
                                            _q_pad_cap = _ai_pad_cap
                                            if _p249_reg in ("GLB", "JPN", "ASI", "EUR"):
                                                _h_lim = max(4, min(10, int(os.getenv("BRAIN_HEAVY_REGION_BATCH_SIZE", "10") or "10")))
                                                if _p249_reg == "GLB":
                                                    _h_lim = min(_h_lim, max(4, min(10, int(os.getenv("BRAIN_GLB_BATCH_SIZE", "8") or "8"))))
                                                _q_pad_cap = min(_q_pad_cap, _h_lim)
                                            if _p249_reg in ("ASI", "JPN", "GLB") and str(batch[0].get("source") or "") == "AI_TUNED_TRIAGE_TURBO_P599":
                                                _q_pad_cap = min(_q_pad_cap, 5)
                                            if len(batch) < _q_pad_cap:
                                                try:
                                                    _orig_n = len(batch)
                                                    batch = _afv2_holder["engine"]._top_up_quick_batch(batch, _p249_cat, _q_pad_cap)
                                                    if len(batch) > _orig_n:
                                                        print(f"[AI_TUNED_POOL] P516 padded {_orig_n} -> {len(batch)}/{_q_pad_cap} homogeneous QUICK alphas ({_p249_reg})", flush=True)
                                                except Exception as _p516_exc:
                                                    _logger.debug("P516 AI_TUNED QUICK pad skipped: %s", _p516_exc)
                                    print(
                                        f"[AI_TUNED_POOL] Dispatched {len(batch)} tuned {_p423_ai_mode}-sim alpha(s) "
                                        f"({batch[0]['settings'].get('region')}/{batch[0]['settings'].get('universe')})",
                                        flush=True,
                                    )
                                if _ai_breaker is not None:
                                    _ai_breaker.record_success("ai_tuned_pool_loader")
                              except Exception as _ait_exc:
                                if _ai_breaker is not None:
                                    _ai_breaker.record_failure("ai_tuned_pool_loader", exc=_ait_exc, reason=str(_ait_exc))
                                _logger.debug("load_ai_tuned_pool_batch skipped: %s", _ait_exc)
                        if (
                            not batch
                            and reserve_retest_engine is not None
                            and not _has_pending_full_promo
                            and (datasets is None or not os.getenv("PYTEST_CURRENT_TEST"))
                            and ((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"])
                            and (_dispatched_turn % 3 == 1)
                        ):
                            _rre_breaker = _get_miner_submodule_breaker()
                            if _rre_breaker is not None and _rre_breaker.is_open("reserve_retest_engine"):
                                _logger.warning("[CIRCUIT_BREAKER] Skipping reserve_retest_engine (OPEN)")
                            else:
                                try:
                                    _rre_b = reserve_retest_engine.pop_next_batch(
                                        batch_size=eff_batch,
                                        job_types=("RESERVE_FULL_RETEST", "RESERVE_ORTHO_EVOLVE"),
                                    )
                                    if _rre_b:
                                        batch = _rre_b
                                        print(
                                            f"[RESERVE_RETEST_CADENCE] Dispatched {len(batch)} proven-reserve FULL elite job(s) "
                                            f"({batch[0]['settings'].get('region')})",
                                            flush=True,
                                        )
                                    if _rre_breaker is not None:
                                        _rre_breaker.record_success("reserve_retest_engine")
                                except Exception as _rre_cad_exc:
                                    if _rre_breaker is not None:
                                        _rre_breaker.record_failure("reserve_retest_engine", exc=_rre_cad_exc, reason=str(_rre_cad_exc))
                                    _logger.debug("Reserve retest cadence pop skipped: %s", _rre_cad_exc)
                        if (
                            not batch
                            and not _has_pending_full_promo
                            and (datasets is None or not os.getenv("PYTEST_CURRENT_TEST"))
                            and ((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"])
                            and (_dispatched_turn % 2 == 1)
                        ):
                            _nm_breaker = _get_miner_submodule_breaker()
                            if _nm_breaker is not None and _nm_breaker.is_open("near_miss_rescuer"):
                                _logger.warning("[CIRCUIT_BREAKER] Skipping near_miss_rescuer (OPEN)")
                            else:
                                try:
                                    from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch
                                    _nm_pre = load_near_miss_rescue_batch(
                                        vault.db_path,
                                        limit=eff_batch,
                                        min_sharpe=1.40,
                                        min_fitness=0.80,
                                        homogeneous_region=True,
                                    )
                                    if _nm_pre:
                                        batch = _nm_pre
                                        print(
                                            f"[NEAR_MISS_CADENCE] Dispatched {len(batch)} near-miss FULL rescue job(s) "
                                            f"({batch[0]['settings'].get('region')})",
                                            flush=True,
                                        )
                                    if _nm_breaker is not None:
                                        _nm_breaker.record_success("near_miss_rescuer")
                                except Exception as _nm_pre_exc:
                                    if _nm_breaker is not None:
                                        _nm_breaker.record_failure("near_miss_rescuer", exc=_nm_pre_exc, reason=str(_nm_pre_exc))
                                    _logger.debug("Near-miss cadence pop skipped: %s", _nm_pre_exc)
                        if not batch and (not _p570_local_free_only) and not _daily_sim_guard["conserve_mode"] and _afv2_holder.get("engine") is not None:
                            try:
                                _af_cat = _afv2_holder.get("catalog") or {}
                                _cur_freg = str(funnel.base_settings.get("region") or "USA").strip().upper() or "USA"
                                if datasets_fields and not _af_cat.get(_cur_freg):
                                    _af_cat[_cur_freg] = dict(datasets_fields)
                                _af_b = _afv2_holder["engine"].next_batch(
                                    _af_cat,
                                    batch_size=eff_batch,
                                    flush_partial_full=bool(_has_pending_full_promo),
                                    allow_full=((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"]),
                                )
                                if _af_b:
                                    batch = _af_b
                                    _producer_rr["ai_streak"] = 0
                            except Exception as _af_disp_exc:
                                _logger.debug("P169 AFV2 next_batch skipped: %s", _af_disp_exc)
                        if not batch and stage2_full_promote_queue and ((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"]):
                            _safe_cap = max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or "10")))
                            _promo_lim = min(eff_batch, _safe_cap)
                            _promo_batch = [stage2_full_promote_queue.pop(0) for _ in range(min(_promo_lim, len(stage2_full_promote_queue)))]
                            for _pi in _promo_batch:
                                _ps = dict(_pi.get("settings") or {})
                                _ps["simulationMode"] = "FULL"
                                _ps["testPeriod"] = "P0Y0M"
                                _ps.pop("test_period", None)
                                _pi["settings"] = _ps
                            batch = _promo_batch
                            if len(batch) < _promo_lim and _afv2_holder.get("engine") is not None and hasattr(_afv2_holder["engine"], "_top_up_full_batch"):
                                try:
                                    batch = _afv2_holder["engine"]._top_up_full_batch(batch, _afv2_holder.get("catalog") or {}, _promo_lim)
                                except Exception as _silent_exc:
                                    _logger.debug("Suppressed %s at miner_service.py:3241: %s", type(_silent_exc).__name__, _silent_exc)
                        _ai_cooled_regs: set[str] = set()
                        _ai_cooled_rd: set[tuple[str, int]] = set()
                        try:
                            from worldquant_brain.reserve_retest_engine import _load_cooled_down_region_delays as _load_crd_ms
                            _ai_cooled_rd = set(_load_crd_ms(vault.db_path) or ())
                        except Exception as _crd_exc:
                            _logger.debug("miner_service cooled region_delay load skipped: %s", _crd_exc)
                        try:
                            _cf_ms_p = Path(__file__).resolve().parents[1] / "data_persistence" / "continuous_feedback_state.json"
                            if _cf_ms_p.is_file():
                                _cf_br_ms = (json.loads(_cf_ms_p.read_text(encoding="utf-8-sig")).get("brain") or {})
                                for _cr_s in (_cf_br_ms.get("cooled_down_regions") or []):
                                    _cr_u = str(_cr_s or "").strip().upper()
                                    if _cr_u:
                                        _ai_cooled_regs.add(_cr_u)
                                for _crd_s in (_cf_br_ms.get("cooled_down_region_delays") or []):
                                    _crd_u = str(_crd_s or "").strip().upper()
                                    if "|D" in _crd_u:
                                        _rp_c, _dp_c = _crd_u.split("|D", 1)
                                        if _rp_c and _dp_c.isdigit():
                                            _ai_cooled_rd.add((_rp_c.strip(), int(_dp_c)))
                        except Exception as _cf_ms_exc:
                            _logger.debug("miner_service continuous_feedback cooldown load skipped: %s", _cf_ms_exc)
                        if not batch and reserve_retest_engine is not None and ((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"]):
                            try:
                                batch = reserve_retest_engine.pop_next_batch(batch_size=eff_batch, job_types=("STAGE2_FULL_PROMOTE",))
                            except Exception as _s2_exc:
                                _logger.debug("DB STAGE2_FULL_PROMOTE pop skipped: %s", _s2_exc)
                        if not batch and not _daily_sim_guard["conserve_mode"] and stats["batches"] > 0 and (stats["batches"] % 4 == 3):
                            try:
                                from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch
                                _nm_cad = load_near_miss_rescue_batch(
                                    vault.db_path,
                                    limit=eff_batch,
                                    min_sharpe=1.35,
                                    min_fitness=0.75,
                                    homogeneous_region=True,
                                )
                                if _nm_cad:
                                    _nm_cad_clean = [
                                        _ni for _ni in _nm_cad
                                        if not (
                                            str((_ni.get("settings") or {}).get("region") or "").upper() in _ai_cooled_regs
                                            and not (
                                                str((_ni.get("settings") or {}).get("region") or "").upper() == "USA"
                                                and int((_ni.get("settings") or {}).get("delay") if (_ni.get("settings") or {}).get("delay") is not None else 1) == 0
                                            )
                                        )
                                        and (
                                            str((_ni.get("settings") or {}).get("region") or "").upper(),
                                            int((_ni.get("settings") or {}).get("delay") if (_ni.get("settings") or {}).get("delay") is not None else 1),
                                        ) not in _ai_cooled_rd
                                    ]
                                    batch = _nm_cad_clean
                            except Exception as _nmc_exc:
                                _logger.debug("Cadence load_near_miss_rescue_batch skipped: %s", _nmc_exc)
                        if not batch and (not _p570_local_free_only) and pv_panel_ready and _daily_sim_guard["conserve_mode"]:
                            try:
                                from worldquant_brain.local_alpha_prescreener import pop_prescreened_batch
                                _excl_locked_fb = () if str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() in ("1", "true", "yes") else ("KOR", "TWN", "HKG")
                                _pre_b = pop_prescreened_batch(
                                    vault.db_path,
                                    batch_size=eff_batch,
                                    min_sharpe=1.40,
                                    min_fitness=1.05,
                                    exclude_regions=_excl_locked_fb,
                                )
                                if _pre_b:
                                    batch = _pre_b
                            except Exception as _pre_exc:
                                _logger.debug("pop_prescreened_batch skipped: %s", _pre_exc)
                        _ran_local_prescreen = False
                        if not batch and (not _p570_local_free_only) and not _daily_sim_guard["conserve_mode"]:
                            if infinite and is_consultant_mode() and stats["batches"] > 0 and (stats["batches"] % 6 == 0):
                                try:
                                    from worldquant_brain.consultant_rules import is_cac_2026_active
                                    if not ((vault_db_path is not None) or (datasets is not None)):
                                        _unlock_gm = str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() in ("1", "true", "yes")
                                        if _unlock_gm:
                                            _campaign_cycle = (
                                                ("CHN", "ASI", "KOR", "TWN", "HKG", "USA", "EUR", "JPN", "IND", "GBR", "DEU", "GLB")
                                                if is_cac_2026_active()
                                                else ("KOR", "TWN", "HKG", "EUR", "GBR", "GLB", "IND", "USA", "DEU", "ASI", "JPN", "CHN")
                                            )
                                        else:
                                            _skip_amr_cyc = str(os.getenv("BRAIN_SKIP_AMR_400", "true") or "").strip().lower() in ("1", "true", "yes")
                                            _base_cyc = (
                                                ("EUR", "GBR", "GLB", "IND", "USA", "CHN", "ASI", "JPN", "DEU", "AMR")
                                                if is_cac_2026_active()
                                                else ("EUR", "GBR", "GLB", "IND", "USA", "DEU", "ASI", "JPN", "CHN", "AMR")
                                            )
                                            _campaign_cycle = tuple(r for r in _base_cyc if not (_skip_amr_cyc and r == "AMR"))
                                        _target_reg = _campaign_cycle[(stats["batches"] // 6) % len(_campaign_cycle)]
                                        _cur_funnel_reg = str(funnel.base_settings.get("region") or "USA").strip().upper()
                                        if _cur_funnel_reg != _target_reg:
                                            _rotate_infinite_exploration_space(force_region=_target_reg)
                                except Exception as _silent_exc:
                                    _logger.debug("Suppressed %s at miner_service.py:3299: %s", type(_silent_exc).__name__, _silent_exc)
                            _has_pv_ds = any(str(dk).lower().startswith("pv") for dk in (datasets_fields or {}).keys())
                            raw_size = (eff_batch * 2) if (local_screener and pv_panel_ready and _has_pv_ds) else eff_batch
                            try:
                                batch = funnel.next_batch(datasets_fields, batch_size=raw_size)
                            except Exception as _nb_exc:
                                print(f"[FUNNEL_NEXT_BATCH_ERROR] {_nb_exc}")
                                time.sleep(1.0)
                                break
                            if batch and _known_bad_exact:
                                _kept_kb: list[dict[str, Any]] = []
                                _dropped_kb: list[dict[str, Any]] = []
                                for _bi in batch:
                                    if (
                                        str(_bi.get("stage") or "STAGE1").upper() != "STAGE1"
                                        or (
                                            str((_bi.get("settings") or {}).get("region") or "USA").strip().upper() or "USA",
                                            " ".join(str(_bi.get("expression") or "").strip().split()),
                                        ) not in _known_bad_exact
                                    ):
                                        _kept_kb.append(_bi)
                                    else:
                                        _dropped_kb.append(_bi)
                                if _dropped_kb and hasattr(funnel, "release_unsimulated_items"):
                                    funnel.release_unsimulated_items(_dropped_kb)
                                batch = _kept_kb
                            if pv_panel_ready and batch:
                                _has_prot_pre = any(
                                    bool(x.get("job_id")) or str(x.get("stage") or "").upper() in ("STAGE2_FULL_PROMOTE", "AI_TUNED_RESCUE")
                                    for x in batch
                                    if isinstance(x, Mapping)
                                )
                                if not _has_prot_pre:
                                    _ran_local_prescreen = True
                                    try:
                                        _batch_reg = str((batch[0].get("settings") or {}).get("region") or "USA").strip().upper() or "USA"
                                        from worldquant_brain.local_cs_screener import load_panel_for_region
                                        _pv_panel = load_panel_for_region(_batch_reg, allow_download=False)
                                        if _pv_panel is None and local_screener is not None:
                                            _pv_panel = getattr(local_screener, "_panel", None) or local_screener.load_or_fetch_panel(allow_download=False)
                                        if _pv_panel:
                                            _pre_len = len(batch)
                                            batch = prescreen_pure_pv_batch_if_ready(batch, _pv_panel, db_path=vault.db_path)
                                            if len(batch) < _pre_len:
                                                _ps_msg = f"[P99_LOCAL_PRESCREEN] Region={_batch_reg} filtered {_pre_len} -> {len(batch)} (pure-PV screened, non-PV bypassed)"
                                                print(_ps_msg, flush=True)
                                                _logger.info(_ps_msg)
                                    except Exception as _sc_exc:
                                        print(f"[P99_LOCAL_PRESCREEN_WARN] {_sc_exc}")
                        if not batch and (not _p570_local_free_only) and pv_panel_ready:
                            try:
                                from worldquant_brain.local_alpha_prescreener import pop_prescreened_batch
                                _excl_locked_fb2 = () if str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() in ("1", "true", "yes") else ("KOR", "TWN", "HKG")
                                _pre_b_fb = pop_prescreened_batch(
                                    vault.db_path,
                                    batch_size=eff_batch,
                                    min_sharpe=1.35,
                                    min_fitness=1.00,
                                    exclude_regions=_excl_locked_fb2,
                                )
                                if _pre_b_fb:
                                    batch = _pre_b_fb
                            except Exception as _silent_exc:
                                _logger.debug("Suppressed %s at miner_service.py:3362: %s", type(_silent_exc).__name__, _silent_exc)
                            if len(batch) < min(4, eff_batch) and _afv2_holder.get("engine") is not None and not _daily_sim_guard["conserve_mode"]:
                                try:
                                    _af_cat_fb = _afv2_holder.get("catalog") or {}
                                    _af_fb_b = _afv2_holder["engine"].next_batch(
                                        _af_cat_fb,
                                        batch_size=eff_batch,
                                        allow_full=(_active_full_count < _max_full_inflight),
                                    )
                                    if _af_fb_b and len(_af_fb_b) >= len(batch):
                                        batch = _af_fb_b
                                except Exception as _silent_exc:
                                    _logger.debug("Suppressed %s at miner_service.py:3374: %s", type(_silent_exc).__name__, _silent_exc)
                        if not batch and reserve_retest_engine is not None and reserve_retest_engine.pending_count() > 0 and ((_active_full_count < _max_full_inflight) or _daily_sim_guard["conserve_mode"]):
                            batch = reserve_retest_engine.pop_next_batch(batch_size=eff_batch)
                            if batch:
                                _port_dispatched_cycle += 1
                        if not batch and consultant_port_queue and _port_dispatched_cycle < _port_budget:
                            batch = consultant_port_queue.pop(0)
                            if batch:
                                _port_dispatched_cycle += 1
                        if not batch:
                            try:
                                from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch
                                _nm_b = load_near_miss_rescue_batch(
                                    vault.db_path,
                                    limit=eff_batch,
                                    min_sharpe=1.35,
                                    min_fitness=0.75,
                                    homogeneous_region=True,
                                )
                                if _nm_b:
                                    batch = _nm_b
                            except Exception as _nm_exc:
                                _logger.debug("load_near_miss_rescue_batch skipped: %s", _nm_exc)
                        if not batch and not _allow_ai_tuned_turn and (_dispatched_turn % 20 == 19):
                            try:
                                from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
                                _fb_excl: list[str] = []
                                _fb_excl_rd: list[str] = []
                                _af_eng_fb = _afv2_holder.get("engine")
                                if _af_eng_fb is not None and hasattr(_af_eng_fb, "_adaptive_scheduler"):
                                    _fb_snap = _af_eng_fb._adaptive_scheduler.refresh()
                                    _fb_excl = [str(r).strip().upper() for r, m in (_fb_snap.get("region_scores") or {}).items() if bool((m or {}).get("cooled_down")) and not bool((m or {}).get("d0_exempt_from_cooldown"))]
                                    _fb_excl_rd = [str(x).strip().upper() for x in (_fb_snap.get("cooled_down_region_delays") or []) if str(x).strip()]
                                _ai_fb_b = load_ai_tuned_pool_batch(vault.db_path, limit=eff_batch, exclude_regions=_fb_excl, exclude_region_delays=_fb_excl_rd)
                                if _ai_fb_b:
                                    batch = _ai_fb_b
                            except Exception as _silent_exc:
                                _logger.debug("Suppressed %s at miner_service.py:3404: %s", type(_silent_exc).__name__, _silent_exc)
                            if len(batch) < min(4, eff_batch) and _afv2_holder.get("engine") is not None and not _daily_sim_guard["conserve_mode"]:
                                try:
                                    _af_cat_fb = _afv2_holder.get("catalog") or {}
                                    _af_fb_b = _afv2_holder["engine"].next_batch(
                                        _af_cat_fb,
                                        batch_size=eff_batch,
                                        allow_full=(_active_full_count < _max_full_inflight),
                                    )
                                    if _af_fb_b and len(_af_fb_b) >= len(batch):
                                        batch = _af_fb_b
                                except Exception as _silent_exc:
                                    _logger.debug("Suppressed %s at miner_service.py:3416: %s", type(_silent_exc).__name__, _silent_exc)
                        if not batch and not _daily_sim_guard["conserve_mode"]:
                            _kb_ev_breaker = _get_miner_submodule_breaker()
                            if _kb_ev_breaker is None or not _kb_ev_breaker.is_open("kb_ev_priority_queue"):
                                try:
                                    _evq_excl_fb: list[str] = []
                                    _af_ef = _afv2_holder.get("engine")
                                    if _af_ef is not None and hasattr(_af_ef, "_adaptive_scheduler"):
                                        _ef_snap = _af_ef._adaptive_scheduler.refresh()
                                        _evq_excl_fb = [
                                            str(_r).strip().upper()
                                            for _r, _m in (_ef_snap.get("region_scores") or {}).items()
                                            if bool((_m or {}).get("cooled_down")) and not bool((_m or {}).get("d0_exempt_from_cooldown"))
                                        ]
                                    _kb_ev_b = _pop_kb_ev_priority_batch(limit=eff_batch, homogeneous_region=True, exclude_regions=_evq_excl_fb)
                                    if _kb_ev_b:
                                        batch = _kb_ev_b
                                        print(f"[KB_EV_PRIORITY_QUEUE] Dispatched {len(batch)} verified KB alpha(s)", flush=True)
                                    if _kb_ev_breaker is not None:
                                        _kb_ev_breaker.record_success("kb_ev_priority_queue")
                                except Exception as _kbe_exc:
                                    if _kb_ev_breaker is not None:
                                        _kb_ev_breaker.record_failure("kb_ev_priority_queue", exc=_kbe_exc, reason=str(_kbe_exc))
                                    _logger.debug("kb_ev_priority_queue pop skipped: %s", _kbe_exc)
                        if not batch:
                            exhausted = True
                            break
                        _has_protected_job = any(
                            bool(x.get("job_id")) or str(x.get("stage") or "").upper() in ("STAGE2_FULL_PROMOTE", "AI_TUNED_RESCUE", "AI_TUNED_QUICK", "KB_EV_PRIORITY_QUEUE") or str(x.get("_afv2_queue_type") or "").upper() in ("FULL_PROMOTE", "HEALER")
                            for x in batch
                            if isinstance(x, Mapping)
                        )
                        _is_afv2_managed = bool(batch) and all(
                            bool(x.get("_afv2_managed"))
                            for x in batch
                            if isinstance(x, Mapping)
                        )
                        _all_pre_popped = bool(batch) and all(
                            str(x.get("dataset_id") or "").startswith("local_prescreened_pv_")
                            for x in batch
                            if isinstance(x, Mapping)
                        )
                        if pv_panel_ready and batch and not _has_protected_job and not _ran_local_prescreen and not _all_pre_popped and not _is_afv2_managed:
                            try:
                                _batch_reg = str((batch[0].get("settings") or {}).get("region") or "USA").strip().upper() or "USA"
                                from worldquant_brain.local_cs_screener import load_panel_for_region
                                _pv_panel = load_panel_for_region(_batch_reg, allow_download=False)
                                if _batch_reg == "USA" and _pv_panel is None and local_screener is not None:
                                    _pv_panel = getattr(local_screener, "_panel", None) or local_screener.load_or_fetch_panel(allow_download=False)
                                if _pv_panel:
                                    _pre_len = len(batch)
                                    batch = prescreen_pure_pv_batch_if_ready(batch, _pv_panel, db_path=vault.db_path)
                                    if len(batch) < _pre_len:
                                        _ps_msg = f"[P99_LOCAL_PRESCREEN] Region={_batch_reg} filtered {_pre_len} -> {len(batch)} (pure-PV screened, non-PV bypassed)"
                                        print(_ps_msg, flush=True)
                                        _logger.info(_ps_msg)
                                elif local_screener is not None and any(is_price_volume_only(str(x.get("expression") or "")) for x in batch):
                                    _sc = local_screener.screen_batch(batch, top_k=eff_batch, allow_download=False)
                                    if _sc:
                                        batch = _sc
                            except Exception as _sc_exc:
                                print(f"[P99_LOCAL_PRESCREEN_WARN] {_sc_exc}")
                            if len(batch) > eff_batch:
                                if hasattr(funnel, "release_unsimulated_items"):
                                    funnel.release_unsimulated_items(batch[eff_batch:])
                                batch = batch[:eff_batch]
                        elif len(batch) > eff_batch:
                            if hasattr(funnel, "release_unsimulated_items"):
                                funnel.release_unsimulated_items(batch[eff_batch:])
                            batch = batch[:eff_batch]
                        if is_consultant_mode() and batch and not all(bool(x.get("_afv2_managed")) for x in batch if isinstance(x, Mapping)):
                            _all_pv_stage1 = bool(_explore_targets) and all(
                                str(_bi.get("stage") or "STAGE1").strip().upper() == "STAGE1"
                                and not str(_bi.get("dataset_id") or "").startswith(("port_", "reserve_"))
                                and not str(_bi.get("dataset_id") or "").startswith("local_prescreened_")
                                and str((_bi.get("settings") or {}).get("region") or "").strip().upper() in ("", "USA")
                                and is_price_volume_only(str(_bi.get("expression") or ""))
                                for _bi in batch
                            )
                            _batch_tgt = _explore_targets[stats["batches"] % len(_explore_targets)] if _all_pv_stage1 else None
                            for _bi in batch:
                                _b_stage = str(_bi.get("stage") or "STAGE1").strip().upper()
                                _b_sett = dict(_bi.get("settings") or {})
                                if _batch_tgt is not None and _b_stage == "STAGE1":
                                    _cur_reg = str(_b_sett.get("region") or "").strip().upper()
                                    if _cur_reg == "" or _batch_tgt["region"] != "USA":
                                        _b_sett["region"] = _batch_tgt["region"]
                                        _b_sett["universe"] = _batch_tgt["universe"]
                                        _b_sett["neutralization"] = _batch_tgt["neutralization"]
                                        _b_sett["maxTrade"] = _batch_tgt["maxTrade"]
                                if str(_b_sett.get("region") or "").strip().upper() == "CHN" and _b_stage == "STAGE1" and str(_b_sett.get("neutralization") or "").strip().upper() in ("", "SUBINDUSTRY"):
                                    _b_sett["neutralization"] = "SECTOR"
                                _b_is_quick = (_b_stage == "STAGE1") or (str(_b_sett.get("simulationMode") or "").strip().upper() == "QUICK")
                                try:
                                    _b_sett = sanitize_regional_sim_settings(_b_sett, consultant_mode=True, quick_mode=_b_is_quick)
                                except Exception as _exc:
                                    _logger.debug('Suppressed non-fatal exception: %s', _exc)
                                _bi["settings"] = apply_consultant_quick_mode(
                                    _b_sett,
                                    quick_mode=_b_is_quick,
                                )
                        if batch:
                            from worldquant_brain.fastexpr_linter import lint_fastexpr
                            from worldquant_brain.two_stage_funnel import contains_locked_above_gold_operator
                            _cons_flag = is_consultant_mode()
                            _clean_batch: list[dict[str, Any]] = []
                            _anchor_sig: tuple[str, str, int, str] | None = None
                            for _bi in batch:
                                _bexpr = str(_bi.get("expression") or "").strip()
                                _bs = dict(_bi.get("settings") or {})
                                _bjid = _bi.get("job_id")
                                if _quarantined_fields:
                                    _breg = str(_bs.get("region") or "USA").strip().upper()
                                    _toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", _bexpr)}
                                    if any((_breg, t) in _quarantined_fields or ("ALL", t) in _quarantined_fields for t in _toks):
                                        if reserve_retest_engine is not None and _bjid:
                                            reserve_retest_engine.mark_job_done(str(_bjid), status="FAILED")
                                        continue
                                if _cons_flag and contains_locked_above_gold_operator(_bexpr):
                                    if reserve_retest_engine is not None and _bjid:
                                        reserve_retest_engine.mark_job_done(str(_bjid), status="FAILED")
                                    continue
                                if not lint_fastexpr(_bexpr, _bs, consultant_mode=_cons_flag).get("ok", False):
                                    if reserve_retest_engine is not None and _bjid:
                                        reserve_retest_engine.mark_job_done(str(_bjid), status="FAILED")
                                    continue
                                _sig = (
                                    str(_bs.get("region") or "USA").upper(),
                                    str(_bs.get("universe") or "").upper(),
                                    int(_bs.get("delay", 1) if _bs.get("delay") is not None else 1),
                                    str(_bs.get("simulationMode") or "").upper(),
                                )
                                if _anchor_sig is None:
                                    _anchor_sig = _sig
                                elif _sig != _anchor_sig:
                                    if str(_bi.get("stage") or "").upper() == "KB_EV_PRIORITY_QUEUE" and _bjid:
                                        try:
                                            _evq_rdir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
                                            _evq_rdb = _evq_rdir / "ev_priority_queue.db"
                                            if _evq_rdb.is_file():
                                                from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue as _RQEvq
                                                _rq_obj = _RQEvq(_evq_rdb)
                                                try:
                                                    _rq_obj.requeue_ids([str(_bjid)])
                                                finally:
                                                    _rq_obj.close()
                                        except Exception as _rq_exc:
                                            _logger.debug("EVQ requeue skipped for %s: %s", _bjid, _rq_exc)
                                    elif reserve_retest_engine is not None and _bjid:
                                        reserve_retest_engine.mark_job_done(str(_bjid), status="PENDING")
                                    continue
                                _clean_batch.append(_bi)
                            batch = _clean_batch
                        _pre_dedup_evq_ids = {
                            str(_di.get("job_id") or "")
                            for _di in batch
                            if isinstance(_di, Mapping) and str(_di.get("stage") or "").upper() == "KB_EV_PRIORITY_QUEUE" and _di.get("job_id")
                        }
                        batch, _dedup_dropped = dedup_and_filter_dispatch_batch(
                            batch,
                            seen_exact_keys=_dispatch_seen_exact,
                            blocked_region_skeletons=_dispatch_blocked_skels,
                            recent_canon_window=_dispatch_recent_canon,
                            corr_immune=_dispatch_corr_immune,
                        )
                        if _pre_dedup_evq_ids and _dedup_dropped > 0:
                            _kept_evq_ids = {
                                str(_ki.get("job_id") or "")
                                for _ki in batch
                                if isinstance(_ki, Mapping) and str(_ki.get("stage") or "").upper() == "KB_EV_PRIORITY_QUEUE" and _ki.get("job_id")
                            }
                            _dropped_evq_ids = sorted(_pre_dedup_evq_ids - _kept_evq_ids)
                            if _dropped_evq_ids:
                                _logger.info("[KB_EV_PRIORITY_QUEUE] dedup/filter dropped %d item(s): %s", len(_dropped_evq_ids), ",".join(_dropped_evq_ids[:10]))
                        if _all_pre_popped and _dedup_dropped > 0 and len(batch) < eff_batch:
                            try:
                                from worldquant_brain.local_alpha_prescreener import pop_prescreened_batch
                                _topup_excl = () if str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() in ("1", "true", "yes") else ("KOR", "TWN", "HKG")
                                _topup_excl_all = tuple(sorted(set(_topup_excl) | set(_ai_cooled_regs or ())))
                                _topup = pop_prescreened_batch(
                                    vault.db_path,
                                    batch_size=max(1, eff_batch - len(batch)),
                                    min_sharpe=1.25 if _daily_sim_guard["conserve_mode"] else 1.15,
                                    min_fitness=0.80 if _daily_sim_guard["conserve_mode"] else 0.75,
                                    exclude_regions=_topup_excl_all,
                                )
                                if _topup:
                                    if is_consultant_mode():
                                        for _ti in _topup:
                                            _ts = sanitize_regional_sim_settings(dict(_ti.get("settings") or {}), consultant_mode=True, quick_mode=True)
                                            _ti["settings"] = apply_consultant_quick_mode(_ts, quick_mode=True)
                                    _topup_clean, _extra_drop = dedup_and_filter_dispatch_batch(
                                        _topup,
                                        seen_exact_keys=_dispatch_seen_exact,
                                        blocked_region_skeletons=_dispatch_blocked_skels,
                                        recent_canon_window=_dispatch_recent_canon,
                                    )
                                    _dedup_dropped += _extra_drop
                                    _b_sig = (
                                        str(((batch[0].get("settings") or {}).get("region")) or "").upper() if batch else "",
                                        str(((batch[0].get("settings") or {}).get("universe")) or "").upper() if batch else "",
                                        int(((batch[0].get("settings") or {}).get("delay")) if ((batch[0].get("settings") or {}).get("delay")) is not None else 1) if batch else 1,
                                        str(((batch[0].get("settings") or {}).get("simulationMode")) or "QUICK").upper() if batch else "QUICK",
                                    )
                                    for _ti in _topup_clean:
                                        _ts_cur = _ti.get("settings") or {}
                                        _t_sig = (
                                            str(_ts_cur.get("region") or "").upper(),
                                            str(_ts_cur.get("universe") or "").upper(),
                                            int(_ts_cur.get("delay") if _ts_cur.get("delay") is not None else 1),
                                            str(_ts_cur.get("simulationMode") or "QUICK").upper(),
                                        )
                                        if not batch or _t_sig == _b_sig:
                                            batch.append(_ti)
                            except Exception as _silent_exc:
                                _logger.debug("Suppressed %s at miner_service.py:3576: %s", type(_silent_exc).__name__, _silent_exc)
                            if len(batch) < eff_batch and _afv2_holder.get("engine") is not None and not _daily_sim_guard["conserve_mode"]:
                                try:
                                    _af_cat_fb = _afv2_holder.get("catalog") or {}
                                    _af_fb_b = _afv2_holder["engine"].next_batch(
                                        _af_cat_fb,
                                        batch_size=eff_batch,
                                        allow_full=(_active_full_count < _max_full_inflight),
                                    )
                                    if _af_fb_b:
                                        _cons_fb = is_consultant_mode()
                                        _clean_fb: list[dict[str, Any]] = []
                                        for _fi_fb in _af_fb_b:
                                            _fs_fb = dict(_fi_fb.get("settings") or {})
                                            if _cons_fb:
                                                _fi_fb_q = (str(_fi_fb.get("stage") or "STAGE1").upper() == "STAGE1") or (str(_fs_fb.get("simulationMode") or "").strip().upper() == "QUICK")
                                                try:
                                                    _fs_fb = sanitize_regional_sim_settings(_fs_fb, consultant_mode=True, quick_mode=_fi_fb_q)
                                                except Exception as _fb_san_exc:
                                                    _logger.debug("P392 topup sanitize skipped: %s", _fb_san_exc)
                                                _fs_fb = apply_consultant_quick_mode(_fs_fb, quick_mode=_fi_fb_q)
                                                _fi_fb = dict(_fi_fb)
                                                _fi_fb["settings"] = _fs_fb
                                            if lint_fastexpr(str(_fi_fb.get("expression") or ""), _fs_fb, consultant_mode=_cons_fb).get("ok", False):
                                                _clean_fb.append(_fi_fb)
                                        _fb_dedup, _fb_drop = dedup_and_filter_dispatch_batch(
                                            _clean_fb,
                                            seen_exact_keys=_dispatch_seen_exact,
                                            blocked_region_skeletons=_dispatch_blocked_skels,
                                            recent_canon_window=_dispatch_recent_canon,
                                            corr_immune=_dispatch_corr_immune,
                                        )
                                        _dedup_dropped += _fb_drop
                                        if not batch:
                                            batch = _fb_dedup[:eff_batch]
                                        else:
                                            _b_sig_fb = (
                                                str(((batch[0].get("settings") or {}).get("region")) or "").upper(),
                                                str(((batch[0].get("settings") or {}).get("universe")) or "").upper(),
                                                int(((batch[0].get("settings") or {}).get("delay")) if ((batch[0].get("settings") or {}).get("delay")) is not None else 1),
                                                str(((batch[0].get("settings") or {}).get("simulationMode")) or "QUICK").upper(),
                                            )
                                            for _fi_d in _fb_dedup:
                                                if len(batch) >= eff_batch:
                                                    break
                                                _fs_d = _fi_d.get("settings") or {}
                                                _d_sig_fb = (
                                                    str(_fs_d.get("region") or "").upper(),
                                                    str(_fs_d.get("universe") or "").upper(),
                                                    int(_fs_d.get("delay") if _fs_d.get("delay") is not None else 1),
                                                    str(_fs_d.get("simulationMode") or "QUICK").upper(),
                                                )
                                                if _d_sig_fb == _b_sig_fb:
                                                    batch.append(_fi_d)
                                except Exception as _silent_exc:
                                    _logger.debug("Suppressed %s at miner_service.py:3588: %s", type(_silent_exc).__name__, _silent_exc)
                        elif _is_afv2_managed and batch and len(batch) < eff_batch and _afv2_holder.get("engine") is not None and not _daily_sim_guard["conserve_mode"]:
                            try:
                                _b0_s = batch[0].get("settings") or {}
                                _b0_reg = str(_b0_s.get("region") or "USA").strip().upper()
                                _b0_mode = str(_b0_s.get("simulationMode") or "QUICK").strip().upper()
                                _safe_cap = max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or "10")))
                                _target_lim = min(eff_batch, _safe_cap)
                                if _b0_reg in ("GLB", "JPN", "ASI") and _b0_mode == "QUICK":
                                    _p356_tu = "P356_GLB_TOPUP_TIMEOUT_CAP"
                                    _heavy_lim = max(2, min(10, int(os.getenv("BRAIN_HEAVY_REGION_BATCH_SIZE", "10") or "10")))
                                    if _b0_reg == "GLB":
                                        _heavy_lim = min(_heavy_lim, max(2, min(10, int(os.getenv("BRAIN_GLB_BATCH_SIZE", "8") or "8"))))
                                    _target_lim = min(_target_lim, _heavy_lim)
                                    _ = _p356_tu
                                if len(batch) < _target_lim:
                                    _af_eng_tu = _afv2_holder["engine"]
                                    _af_cat_tu = _afv2_holder.get("catalog") or {}
                                    _before_n = len(batch)
                                    if _b0_mode == "FULL" and hasattr(_af_eng_tu, "_top_up_full_batch"):
                                        _padded = _af_eng_tu._top_up_full_batch(list(batch), _af_cat_tu, _target_lim)
                                    elif hasattr(_af_eng_tu, "_top_up_quick_batch"):
                                        _padded = _af_eng_tu._top_up_quick_batch(list(batch), _af_cat_tu, _target_lim)
                                    else:
                                        _padded = list(batch)
                                    if len(_padded) > _before_n:
                                        _extra_tu, _ = dedup_and_filter_dispatch_batch(
                                            _padded[_before_n:],
                                            seen_exact_keys=_dispatch_seen_exact,
                                            blocked_region_skeletons=_dispatch_blocked_skels,
                                            recent_canon_window=_dispatch_recent_canon,
                                            corr_immune=_dispatch_corr_immune,
                                        )
                                        for _ei in _extra_tu:
                                            if len(batch) >= _target_lim:
                                                break
                                            batch.append(_ei)
                            except Exception as _silent_exc:
                                _logger.debug("Suppressed %s at miner_service.py:3626: %s", type(_silent_exc).__name__, _silent_exc)
                        if (
                            not _has_protected_job
                            and len(batch) < eff_batch
                            and _afv2_holder.get("engine") is not None
                            and not _daily_sim_guard["conserve_mode"]
                        ):
                            _p392_tu_tag = "P392_POST_FILTER_AFV2_TOPUP"
                            _ = _p392_tu_tag
                            try:
                                _af_cat_p392 = _afv2_holder.get("catalog") or {}
                                _af_p392_b = _afv2_holder["engine"].next_batch(
                                    _af_cat_p392,
                                    batch_size=eff_batch,
                                    allow_full=(_active_full_count < _max_full_inflight),
                                )
                                if _af_p392_b:
                                    _cons_p392 = is_consultant_mode()
                                    _clean_p392: list[dict[str, Any]] = []
                                    for _fi_p in _af_p392_b:
                                        _fs_p = dict(_fi_p.get("settings") or {})
                                        if _cons_p392:
                                            _fi_p_q = (str(_fi_p.get("stage") or "STAGE1").upper() == "STAGE1") or (str(_fs_p.get("simulationMode") or "").strip().upper() == "QUICK")
                                            try:
                                                _fs_p = sanitize_regional_sim_settings(_fs_p, consultant_mode=True, quick_mode=_fi_p_q)
                                            except Exception as _p392_san_exc:
                                                _logger.debug("P392 sanitize skipped: %s", _p392_san_exc)
                                            _fs_p = apply_consultant_quick_mode(_fs_p, quick_mode=_fi_p_q)
                                            _fi_p = dict(_fi_p)
                                            _fi_p["settings"] = _fs_p
                                        if lint_fastexpr(str(_fi_p.get("expression") or ""), _fs_p, consultant_mode=_cons_p392).get("ok", False):
                                            _clean_p392.append(_fi_p)
                                    _p392_dedup, _p392_drop = dedup_and_filter_dispatch_batch(
                                        _clean_p392,
                                        seen_exact_keys=_dispatch_seen_exact,
                                        blocked_region_skeletons=_dispatch_blocked_skels,
                                        recent_canon_window=_dispatch_recent_canon,
                                        corr_immune=_dispatch_corr_immune,
                                    )
                                    _dedup_dropped += _p392_drop
                                    if not batch:
                                        batch = _p392_dedup[:eff_batch]
                                    else:
                                        _b_sig_p = (
                                            str(((batch[0].get("settings") or {}).get("region")) or "").upper(),
                                            str(((batch[0].get("settings") or {}).get("universe")) or "").upper(),
                                            int(((batch[0].get("settings") or {}).get("delay")) if ((batch[0].get("settings") or {}).get("delay")) is not None else 1),
                                            str(((batch[0].get("settings") or {}).get("simulationMode")) or "QUICK").upper(),
                                        )
                                        for _fi_pd in _p392_dedup:
                                            if len(batch) >= eff_batch:
                                                break
                                            _fs_pd = _fi_pd.get("settings") or {}
                                            _pd_sig = (
                                                str(_fs_pd.get("region") or "").upper(),
                                                str(_fs_pd.get("universe") or "").upper(),
                                                int(_fs_pd.get("delay") if _fs_pd.get("delay") is not None else 1),
                                                str(_fs_pd.get("simulationMode") or "QUICK").upper(),
                                            )
                                            if _pd_sig == _b_sig_p:
                                                batch.append(_fi_pd)
                            except Exception as _silent_exc:
                                _logger.debug("Suppressed %s at miner_service.py:3645: %s", type(_silent_exc).__name__, _silent_exc)
                        elif not _all_pre_popped and not _is_afv2_managed and not _has_protected_job and len(batch) < eff_batch and not _daily_sim_guard["conserve_mode"]:
                            for _top_round in range(2):
                                if len(batch) >= eff_batch:
                                    break
                                try:
                                    _need_n = max(1, eff_batch - len(batch))
                                    _f_topup = funnel.next_batch(datasets_fields, batch_size=_need_n)
                                except Exception:
                                    break
                                if not _f_topup:
                                    break
                                _cons_t = is_consultant_mode()
                                _clean_ft: list[dict[str, Any]] = []
                                for _fi in _f_topup:
                                    _fs = dict(_fi.get("settings") or {})
                                    if _cons_t:
                                        _fi_is_quick = (str(_fi.get("stage") or "STAGE1").upper() == "STAGE1") or (str(_fs.get("simulationMode") or "").strip().upper() == "QUICK")
                                        try:
                                            _fs = sanitize_regional_sim_settings(_fs, consultant_mode=True, quick_mode=_fi_is_quick)
                                        except Exception as _silent_exc:
                                            _logger.debug("Suppressed %s at miner_service.py:3666: %s", type(_silent_exc).__name__, _silent_exc)
                                        _fs = apply_consultant_quick_mode(_fs, quick_mode=_fi_is_quick)
                                        _fi["settings"] = _fs
                                    if lint_fastexpr(str(_fi.get("expression") or ""), _fs, consultant_mode=_cons_t).get("ok", False):
                                        _clean_ft.append(_fi)
                                _ft_dedup, _ft_drop = dedup_and_filter_dispatch_batch(
                                    _clean_ft,
                                    seen_exact_keys=_dispatch_seen_exact,
                                    blocked_region_skeletons=_dispatch_blocked_skels,
                                    recent_canon_window=_dispatch_recent_canon,
                                )
                                _dedup_dropped += _ft_drop
                                _anchor_tu = (
                                    str(((batch[0].get("settings") or {}).get("region")) or "USA").upper(),
                                    str(((batch[0].get("settings") or {}).get("universe")) or "").upper(),
                                    int(((batch[0].get("settings") or {}).get("delay", 1)) if ((batch[0].get("settings") or {}).get("delay") is not None) else 1),
                                ) if batch else None
                                for _fi in _ft_dedup:
                                    if len(batch) >= eff_batch:
                                        break
                                    _fs = _fi.get("settings") or {}
                                    _f_sig = (
                                        str(_fs.get("region") or "USA").upper(),
                                        str(_fs.get("universe") or "").upper(),
                                        int(_fs.get("delay", 1) if _fs.get("delay") is not None else 1),
                                    )
                                    if _anchor_tu is None or _f_sig == _anchor_tu:
                                        batch.append(_fi)
                                        if _anchor_tu is None:
                                            _anchor_tu = _f_sig
                                    elif hasattr(funnel, "release_unsimulated_items"):
                                        funnel.release_unsimulated_items([_fi])
                        if not batch and _underutil_producer is not None and _underutil_producer.has_available_catalog() and (datasets is None):
                            try:
                                _uf_excl_fb = tuple(sorted(set(("KOR", "TWN", "HKG", "DEU", "GBR")) if str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() not in ("1", "true", "yes") else {"DEU", "GBR"}))
                                _uf_fb = _underutil_producer.next_batch(batch_size=min(10, eff_batch), exclude_regions=_uf_excl_fb)
                                if _uf_fb:
                                    batch = _uf_fb
                                    _batch_is_qf_underutil = True
                                    print(f"[UNDERUTILIZED_FREE_D1] Fallback dispatched {len(batch)} quota-free alpha(s) ({batch[0]['settings']['region']}/{batch[0]['dataset_id']})", flush=True)
                            except Exception as _uf_fb_exc:
                                _logger.debug("UnderutilizedFreeTrackProducer fallback skipped: %s", _uf_fb_exc)
                        if _dedup_dropped > 0:
                            print(f"[PRE_DISPATCH_DEDUP] Dropped {_dedup_dropped} duplicate/high-corr clone(s) before simulation", flush=True)
                        if (
                            batch
                            and datasets is None
                            and _underutil_producer is not None
                            and _underutil_producer.has_available_catalog()
                        ):
                            _pad_cap = min(10, eff_batch)
                            _b0_pad_s = dict(batch[0].get("settings") or {})
                            _b0_pad_reg = str(_b0_pad_s.get("region") or "").strip().upper()
                            _b0_pad_mode = str(_b0_pad_s.get("simulationMode") or "QUICK").strip().upper()
                            if _timeout_backoff["remaining"] > 0 and _b0_pad_reg in _timeout_backoff_regions:
                                _pad_cap = min(_pad_cap, int(_timeout_backoff["cap"]))
                            if _b0_pad_mode == "FULL" and _b0_pad_reg in ("ASI", "JPN", "GLB"):
                                _pad_cap = min(_pad_cap, max(4, min(10, int(os.getenv("BRAIN_FULL_SIM_SAFE_BATCH_SIZE", "10") or "10"))))
                            _b0_stage_u = str(batch[0].get("stage") or "").upper()
                            if _b0_pad_reg in ("IND", "ASI", "JPN") and (_b0_pad_mode == "FULL" or "RESERVE" in _b0_stage_u or "STAGE2" in _b0_stage_u):
                                _heavy_cap = max(4, min(8, int(os.getenv("BRAIN_HEAVY_FULL_BATCH_CAP", "6") or "6")))
                                _pad_cap = min(_pad_cap, _heavy_cap)
                            if _b0_pad_reg in ("ASI", "JPN", "GLB") and str(batch[0].get("source") or "") == "AI_TUNED_TRIAGE_TURBO_P599":
                                _pad_cap = min(_pad_cap, 5)
                            if len(batch) < _pad_cap:
                                try:
                                    _uf_pad_excl = tuple(sorted(set(("KOR", "TWN", "HKG", "DEU", "GBR")) if str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() not in ("1", "true", "yes") else {"DEU", "GBR"}))
                                    _orig_pad_n = len(batch)
                                    batch, _pad_added = _apply_underutilized_tail_padding(
                                        batch,
                                        target_size=_pad_cap,
                                        underutil_producer=_underutil_producer,
                                        exclude_regions=_uf_pad_excl,
                                    )
                                    if _pad_added > 0:
                                        stats["tail_padded_sims"] = int(stats.get("tail_padded_sims", 0)) + int(_pad_added)
                                        print(
                                            f"[P583_TAIL_PAD] Padded {_orig_pad_n} -> {len(batch)}/{_pad_cap} with {_pad_added} quota-free alpha(s) ({_b0_pad_reg}/{_b0_pad_mode})",
                                            flush=True,
                                        )
                                except Exception as _pad_exc:
                                    _logger.debug("P583 tail padding skipped: %s", _pad_exc)
                        if batch and (not _batch_is_qf_underutil):
                            try:
                                from worldquant_brain.underutilized_free_track import is_verified_quota_free_batch as _is_qf_sel
                                _batch_is_qf_underutil = _is_qf_sel(batch)
                            except Exception:
                                _batch_is_qf_underutil = False
                        if not batch:
                            _empty_dispatch_streak += 1
                            if _empty_dispatch_streak >= 3:
                                exhausted = True
                                break
                            continue
                        _empty_dispatch_streak = 0
                        _heavy_full_cap = max(4, min(8, int(os.getenv("BRAIN_HEAVY_FULL_BATCH_CAP", "6") or "6")))
                        _pre_b0_s = dict(batch[0].get("settings") or {})
                        _pre_b0_reg = str(_pre_b0_s.get("region") or "").strip().upper()
                        _pre_b0_mode = str(_pre_b0_s.get("simulationMode") or "").strip().upper()
                        _pre_b0_stg = str(batch[0].get("stage") or "").upper()
                        _eff_disp_cap = _timeout_backoff["cap"] if (_timeout_backoff["remaining"] > 0 and _pre_b0_reg in _timeout_backoff_regions) else 10
                        if _pre_b0_reg in ("IND", "ASI", "JPN") and (_pre_b0_mode == "FULL" or "RESERVE" in _pre_b0_stg or "STAGE2" in _pre_b0_stg):
                            _eff_disp_cap = min(_eff_disp_cap, _heavy_full_cap)
                        if len(batch) > _eff_disp_cap:
                            _cap_n = int(_eff_disp_cap)
                            _rem_ov = list(batch[_cap_n:])
                            batch = batch[:_cap_n]
                            if _rem_ov:
                                _ov_s0 = dict(_rem_ov[0].get("settings") or {})
                                _ov_key = (
                                    str(_ov_s0.get("region") or "USA").upper(),
                                    str(_ov_s0.get("universe") or "TOP3000").upper(),
                                    int(_ov_s0.get("delay") if _ov_s0.get("delay") is not None else 1),
                                    str(_ov_s0.get("simulationMode") or "QUICK").upper(),
                                )
                                _merged_ov = False
                                for _ob in _overflow_batches:
                                    if _ob and len(_ob) + len(_rem_ov) <= 10:
                                        _os0 = dict(_ob[0].get("settings") or {})
                                        _okey = (
                                            str(_os0.get("region") or "USA").upper(),
                                            str(_os0.get("universe") or "TOP3000").upper(),
                                            int(_os0.get("delay") if _os0.get("delay") is not None else 1),
                                            str(_os0.get("simulationMode") or "QUICK").upper(),
                                        )
                                        if _okey == _ov_key:
                                            _ob.extend(_rem_ov)
                                            _merged_ov = True
                                            break
                                if not _merged_ov:
                                    _overflow_batches.append(_rem_ov)
                            print(
                                f"[TIMEOUT_BACKOFF] Capped batch size to {len(batch)} (buffered {len(_rem_ov)} overflow alpha(s), remaining={_timeout_backoff['remaining']})",
                                flush=True,
                            )
                        stats["mined"] += len(batch)
                        stats["batches"] += 1
                        _producer_rr["dispatched_batches"] = int(_producer_rr.get("dispatched_batches", 0)) + 1
                        stage_tag = batch[0].get("stage", "STAGE1")
                        ds_tag = batch[0].get("dataset_id", "")
                        _b_reg = str((batch[0].get("settings") or {}).get("region") or "USA")
                        _b_sim_mode = str((batch[0].get("settings") or {}).get("simulationMode") or ("FULL" if "FULL" in str(stage_tag).upper() or "RESCUE" in str(stage_tag).upper() else "QUICK")).upper()
                        _disp_msg = f"[MULTI_SIM] Dispatching {stage_tag} batch #{stats['batches']} ({len(batch)} alphas, region={_b_reg}, ds={ds_tag})"
                        print(_disp_msg, flush=True)
                        _logger.info(_disp_msg)
                        _submitted_fut = pool.submit(simulate_multi_alpha, client, batch)
                        in_flight.append(_submitted_fut)
                        in_flight_modes[_submitted_fut] = _b_sim_mode
                        in_flight_started[_submitted_fut] = time.monotonic()

                else:
                    if _check_and_apply_hot_cookie_wakeup():
                        continue
                    if pv_panel_ready and (not in_flight) and (cooldown_until - time.monotonic()) >= 180.0 and (time.monotonic() - float(_offline_search_cursor.get("last_ts", 0.0))) >= 15.0:
                        _offline_search_cursor["last_ts"] = time.monotonic()
                        _standby_prescreen()
                prev_sub = stats["submitted"]
                if infinite:
                    _trigger_async_flush_if_due()
                else:
                    try:
                        _delays_s = (0.4, 0.8, 1.5)
                        for _att_s in range(len(_delays_s) + 1):
                            try:
                                _flush_pending_if_due()
                                break
                            except Exception as _r_exc_s:
                                _msg_s = str(_r_exc_s).lower()
                                if ("database is locked" in _msg_s or "table is locked" in _msg_s) and _att_s < len(_delays_s):
                                    _logger.debug("sync flush retry %d after sqlite lock: %s", _att_s + 1, _r_exc_s)
                                    time.sleep(_delays_s[_att_s])
                                    continue
                                raise
                    except Exception as _fl_exc:
                        print(f"[FLUSH_ERROR] {_fl_exc}")
                        time.sleep(1.0)
                _maybe_sync_to_drive(force=(stats["submitted"] != prev_sub))

                if exhausted and not in_flight:
                    if not infinite:
                        print("[DONE] All configured dataset fields and seeds exhausted.")
                        break
                    _rotate_infinite_exploration_space()
                    exhausted = False
                    time.sleep(0.15)
                _eff_cap = max(1, min(eff_workers, int(_aimd.get("cap", eff_workers)), _max_ms_cap))
                _fast_loop = (len(in_flight) < _eff_cap) and (not exhausted) and (time.monotonic() >= cooldown_until)
                time.sleep(0.05 if _fast_loop else 0.25)
        finally:
            for fut in in_flight:
                if auth_blocked:
                    fut.cancel()
                if fut.cancelled():
                    continue
                try:
                    _handle_batch_results(fut.result(timeout=5.0 if auth_blocked else 15.0))
                except Exception as _exc:
                    _logger.debug('Suppressed non-fatal exception: %s', _exc)
            if not auth_blocked:
                try:
                    _flush_pending_if_due()
                except Exception as _fl_exc:
                    print(f"[FLUSH_FINAL_ERROR] {_fl_exc}")
            _maybe_sync_to_drive(force=True)

    print(f"[SUMMARY] {stats} | funnel={funnel.summary()}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Multi-Simulation WorldQuant BRAIN Alpha Miner")
    parser.add_argument("--duration-minutes", type=float, default=0.0, help="0 = run 24/7 continuously")
    _single_mode = get_bool_env("BRAIN_DISABLE_MULTI_SIM", default=False)
    _default_workers = "3" if _single_mode else ("8" if is_consultant_mode() else "2")
    _default_batch = "2" if _single_mode else ("10" if is_consultant_mode() else "5")
    parser.add_argument("--workers", type=int, default=int((os.getenv("BRAIN_MULTI_SIM_WORKERS") or _default_workers).strip() or _default_workers))
    parser.add_argument("--batch-size", type=int, default=int((os.getenv("BRAIN_MULTI_SIM_BATCH_SIZE") or _default_batch).strip() or _default_batch))
    parser.add_argument("--datasets", type=str, default="")
    parser.add_argument("--seed-sharpe", type=float, default=float((os.getenv("BRAIN_SEED_SHARPE_THRESHOLD") or "1.15").strip() or "1.15"))
    args = parser.parse_args()
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()] or None
    run_headless_miner(
        duration_minutes=args.duration_minutes,
        num_workers=args.workers,
        batch_size=args.batch_size,
        datasets=ds_list,
        seed_sharpe_threshold=args.seed_sharpe,
    )
    return 0


def resolve_region_fields_cache_path() -> Path:
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR", r"C:\quant_envs\state"))
    return state_dir / "region_fields_cache.json"


def load_region_fields_cache(ttl_seconds: int = 86400) -> dict[str, dict[str, list[str]]]:
    """Load cached per-region native datasets->fields mapping if within 24h TTL."""
    import json as _json
    import time as _time

    fp = resolve_region_fields_cache_path()
    if not fp.exists():
        return {}
    try:
        obj = _json.loads(fp.read_text(encoding="utf-8"))
        ts = float(obj.get("updated_at_epoch", 0.0) or 0.0)
        if (_time.time() - ts) > float(ttl_seconds):
            return {}
        data = obj.get("regions")
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_region_fields_cache(region_datasets_fields: dict[str, dict[str, list[str]]]) -> None:
    """Atomically persist per-region native fields cache outside Google Drive."""
    import json as _json
    import time as _time

    fp = resolve_region_fields_cache_path()
    try:
        from quant_core.io_utils import atomic_write_json

        atomic_write_json(
            fp,
            {"updated_at_epoch": _time.time(), "regions": region_datasets_fields},
            indent=None,
            ensure_ascii=False,
            max_retries=8,
        )
    except Exception as _cache_exc:
        _logger.debug("save_region_fields_cache skipped: %s", _cache_exc)


def prescreen_pure_pv_batch_if_ready(
    batch: list[dict[str, Any]],
    panel: Mapping[str, Any] | None = None,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Filter weak pure-PV expressions locally via region-matched panel while bypassing non-PV expressions."""
    if not batch:
        return batch
    try:
        from worldquant_brain.local_alpha_prescreener import enqueue_prescreened_candidates, is_pure_pv_fastexpr, prescreen_candidates
        from worldquant_brain.local_cs_screener import attach_panel_groups, load_panel_for_region
    except Exception:
        return batch

    pv_items: list[dict[str, Any]] = []
    non_pv_items: list[dict[str, Any]] = []
    for b in batch:
        expr_s = str(b.get("expression") or "")
        if is_pure_pv_fastexpr(expr_s):
            pv_items.append(b)
        else:
            non_pv_items.append(b)
    if not pv_items:
        return batch

    by_reg: dict[str, list[dict[str, Any]]] = {}
    for b in pv_items:
        reg_u = str((b.get("settings") or {}).get("region") or "USA").strip().upper() or "USA"
        by_reg.setdefault(reg_u, []).append(b)

    def _screen_one_reg(args: tuple[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[Any]]:
        reg_u, reg_items = args
        eff_panel = panel if reg_u == "USA" else load_panel_for_region(reg_u, allow_download=False)
        if reg_u == "USA" and eff_panel is None:
            eff_panel = load_panel_for_region("USA", allow_download=False)
        if not eff_panel:
            _logger.warning("[P209_PRESCREEN_NO_PANEL] Region=%s missing local panel; skipping cross-region USA fallback", reg_u)
            return list(reg_items), []
        eff_panel = attach_panel_groups(eff_panel)
        from worldquant_brain.local_alpha_prescreener import LOW_CALIBRATION_PV_REGIONS

        _batch_neut = str((reg_items[0].get("settings") or {}).get("neutralization") or "SUBINDUSTRY").strip().upper()
        _is_uncal = reg_u in LOW_CALIBRATION_PV_REGIONS
        if reg_u == "CHN":
            _min_sh_gate = 1.55
            _min_fit_gate = 1.00
        elif _is_uncal:
            _min_sh_gate = 1.90
            _min_fit_gate = 1.25
        else:
            _min_sh_gate = 1.15
            _min_fit_gate = 0.70
        res_list = prescreen_candidates(
            [str(b.get("expression") or "") for b in reg_items],
            eff_panel,
            min_sharpe=_min_sh_gate,
            min_fitness=_min_fit_gate,
            min_turnover=0.02,
            max_turnover=0.60,
            max_self_corr=0.50,
            bypass_non_pv=True,
            require_half_split_consistency=True,
            cost_bps=1.5,
            region=reg_u,
            neutralization=_batch_neut,
            auto_flip_strong_negative=True,
        )
        passed_map: dict[str, Any] = {r.expression: r for r in res_list if r.passed and not r.bypassed_non_pv}
        strong: list[Any] = []
        if db_path is not None:
            _enq_min_sh = 1.55 if reg_u == "CHN" else 1.20
            _enq_min_fit = 1.00 if reg_u == "CHN" else 0.75
            strong = [
                r for r in res_list
                if r.passed and not r.bypassed_non_pv and r.reason != "PASS_AUTO_SIGN_FLIP"
                and r.local_sharpe >= _enq_min_sh and r.local_fitness >= _enq_min_fit
            ]
        reg_kept: list[dict[str, Any]] = []
        for b in reg_items:
            norm_e = " ".join(str(b.get("expression") or "").strip().split())
            flipped_e = norm_e[2:-1].strip() if (norm_e.startswith("-(") and norm_e.endswith(")")) else (norm_e[1:].strip() if norm_e.startswith("-") else f"-({norm_e})")
            if norm_e in passed_map:
                reg_kept.append(b)
            elif flipped_e in passed_map:
                nb = dict(b)
                nb["expression"] = flipped_e
                nb["probe"] = f"{b.get('probe') or 'pv'}_local_flip"
                reg_kept.append(nb)
        return reg_kept, strong

    kept_pv: list[dict[str, Any]] = []
    if len(by_reg) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(by_reg)), thread_name_prefix="pv-batch-reg") as _reg_pool:
            reg_outputs = list(_reg_pool.map(_screen_one_reg, list(by_reg.items())))
    else:
        reg_outputs = [_screen_one_reg(item) for item in by_reg.items()]

    for (reg_u, _), (reg_kept, strong) in zip(by_reg.items(), reg_outputs):
        kept_pv.extend(reg_kept)
        if db_path is not None and strong:
            try:
                enqueue_prescreened_candidates(db_path, strong, region=reg_u)
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at miner_service.py:3937: %s", type(_silent_exc).__name__, _silent_exc)
    return non_pv_items + kept_pv


def run_offline_prescreen_during_cooldown(
    db_path: str | Path,
    expressions: list[str],
    panel: Mapping[str, Any] | None,
    *,
    region: str = "USA",
) -> int:
    """Mine pure-PV candidates offline into local_prescreened_alphas during BRAIN 429 cooldown windows."""
    if not expressions or not panel:
        return 0
    try:
        from worldquant_brain.local_alpha_prescreener import enqueue_prescreened_candidates, prescreen_candidates
        from worldquant_brain.local_cs_screener import attach_panel_groups
        reg_u = str(region or "USA").strip().upper() or "USA"
        eff_panel = attach_panel_groups(panel)
        res = prescreen_candidates(
            expressions,
            eff_panel,
            min_sharpe=1.05 if reg_u == "CHN" else 0.80,
            min_fitness=0.60 if reg_u == "CHN" else 0.50,
            min_turnover=0.02,
            max_turnover=0.62,
            max_self_corr=0.55,
            bypass_non_pv=False,
            require_half_split_consistency=True,
            cost_bps=1.5,
            region=reg_u,
            auto_flip_strong_negative=True,
        )
        return enqueue_prescreened_candidates(db_path, res, region=reg_u)
    except Exception:
        return 0


def check_cookie_hot_wakeup(cookies_path: str | Path, last_mtime: float) -> tuple[bool, float]:
    """Return (woke_up, new_mtime) when brain_session_cookies.json is refreshed during standby."""
    fp = Path(cookies_path)
    if not fp.exists():
        return False, float(last_mtime)
    try:
        mt = float(fp.stat().st_mtime)
        if mt > float(last_mtime) + 0.001:
            return True, mt
    except OSError as _stat_exc:
        _logger.debug("check_cookie_hot_wakeup stat skipped: %s", _stat_exc)
    return False, float(last_mtime)


def pack_homogeneous_multi_sim_batches(
    candidates: Sequence[Mapping[str, Any]],
    *,
    target_size: int = 10,
    min_flush_size: int = 8,
    top_up_fn: Callable[[tuple[str, str, int, str], list[dict[str, Any]], int], list[dict[str, Any]]] | None = None,
) -> list[list[dict[str, Any]]]:
    eff_target = max(1, min(10, int(target_size or 10)))
    eff_min = max(1, min(eff_target, int(min_flush_size or eff_target)))
    buckets: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for cand in candidates:
        if not isinstance(cand, Mapping):
            continue
        item = dict(cand)
        sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
        reg = str(sett.get("region") or item.get("region") or "USA").strip().upper() or "USA"
        univ = str(sett.get("universe") or item.get("universe") or "TOP3000").strip().upper() or "TOP3000"
        dly_raw = sett.get("delay") if sett.get("delay") is not None else item.get("delay")
        try:
            dly = int(dly_raw) if dly_raw is not None else 1
        except (TypeError, ValueError):
            dly = 1
        mode = str(sett.get("simulationMode") or item.get("simulationMode") or "FULL").strip().upper() or "FULL"
        bkey = (reg, univ, dly, mode)
        buckets.setdefault(bkey, []).append(item)
    packed: list[list[dict[str, Any]]] = []
    for bkey, items in sorted(buckets.items(), key=lambda kv: (-int(kv[0][0] == "USA" and kv[0][2] == 0), -len(kv[1]), kv[0])):
        ordered = sorted(
            items,
            key=lambda x: (
                float(x.get("ev_score") or x.get("ev_per_sec") or 0.0),
                float(x.get("surrogate_pass_prob") or x.get("pass_prob") or 0.5),
                -float(x.get("surrogate_corr_risk") or x.get("corr_risk_prob") or 0.0),
            ),
            reverse=True,
        )
        pos = 0
        while pos < len(ordered):
            chunk = ordered[pos:pos + eff_target]
            pos += eff_target
            if len(chunk) < eff_target and callable(top_up_fn):
                need = eff_target - len(chunk)
                try:
                    extra = top_up_fn(bkey, list(chunk), need) or []
                    for ex in extra:
                        if isinstance(ex, Mapping) and len(chunk) < eff_target:
                            chunk.append(dict(ex))
                except Exception as _tu_exc:
                    _logger.debug("pack_homogeneous_multi_sim_batches top_up skipped for %s: %s", bkey, _tu_exc)
            if len(chunk) >= max(2, eff_min) or not packed:
                packed.append(chunk)
            elif len(chunk) > 0:
                _prev_c = packed[-1]
                _p0s = _prev_c[0].get("settings") if isinstance(_prev_c[0].get("settings"), Mapping) else {}
                _c0s = chunk[0].get("settings") if isinstance(chunk[0].get("settings"), Mapping) else {}
                if (
                    len(_prev_c) + len(chunk) <= 10
                    and str(_p0s.get("region") or "").upper() == str(_c0s.get("region") or "").upper()
                    and str(_p0s.get("universe") or "").upper() == str(_c0s.get("universe") or "").upper()
                    and int(_p0s.get("delay") if _p0s.get("delay") is not None else 1) == int(_c0s.get("delay") if _c0s.get("delay") is not None else 1)
                    and str(_p0s.get("simulationMode") or "FULL").upper() == str(_c0s.get("simulationMode") or "FULL").upper()
                ):
                    _prev_c.extend(chunk)
                else:
                    packed.append(chunk)
    return packed


def run_p109_cooldown_and_rescue_hook(vault_db_path: str | Path, *, in_auth_cooldown: bool = False) -> dict[str, Any]:
    """P109 hook: run offline 10-region prescreen during AUTH_COOLDOWN & pull NEAR_MISS rescue jobs."""
    from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch, run_offline_cooldown_prescreen_cycle

    out: dict[str, Any] = {"cooldown_prescreen": None, "near_miss_rescue_jobs": []}
    if in_auth_cooldown:
        out["cooldown_prescreen"] = run_offline_cooldown_prescreen_cycle(vault_db_path)
    out["near_miss_rescue_jobs"] = load_near_miss_rescue_batch(vault_db_path, limit=15)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
