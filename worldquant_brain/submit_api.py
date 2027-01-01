"""WorldQuant BRAIN submission, Reserve vault archive, backfill, and correlation API mixin."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from quant_core.db import managed_connection, open_managed_connection
from quant_core.settings import (
    get_env,
    get_float_env,
    is_auto_submit_enabled,
    is_consultant_mode_enabled,
    is_reserve_protect_enabled,
)
from worldquant_brain.auth_session import BrainBiometricRequired, _parse_retry_after, mask_sensitive_data
from worldquant_brain.consultant_rules import safe_float, safe_int
from worldquant_brain.submission_ledger import read_quota_snapshot as _sl_read_quota_snapshot, summarize_submission_breakdown as _sl_summarize_breakdown
from worldquant_brain.shared_constants import meets_regular_metric_floor, parse_settings_json
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

logger = logging.getLogger("BrainClient")


def _infer_submission_category(item: Mapping[str, Any]) -> str:
    explicit = str(item.get("category") or item.get("pyramid_category") or "").strip().lower()
    if explicit:
        return explicit
    ds_l = str(item.get("dataset_id") or "").strip().lower()
    if ds_l:
        if ds_l.startswith("pv") or "_pv" in ds_l:
            return "pv"
        if ds_l.startswith(("fnd", "fund")):
            return "fundamental"
        if ds_l.startswith(("anl", "analyst")):
            return "analyst"
        if ds_l.startswith(("mdl", "model")):
            return "model"
        if ds_l.startswith("opt"):
            return "option"
        if ds_l.startswith(("nws", "news", "snt")):
            return "news"
        if ds_l.startswith(("rsk", "risk")):
            return "risk"
        if ds_l.startswith(("mac", "macro", "eco")):
            return "macro"
        if ds_l.startswith(("oth", "other", "shortinterest", "imbalance", "ins", "inst", "soc")):
            return "other"
    expr_l = str(item.get("expression") or "").lower()
    if any(
        tok in expr_l
        for tok in (
            "sales", "assets", "equity", "debt", "ebitda", "cashflow",
            "capex", "operating_income", "net_income", "revenue",
            "fnd6_", "fnd2_", "fnd17_", "bookvalue", "cogs", "working_capital",
        )
    ):
        return "fundamental"
    if any(tok in expr_l for tok in ("close", "open", "high", "low", "vwap", "volume", "returns", "adv20")):
        return "pv"
    return ""


def _should_hold_expert_final_slot(
    telemetry: Mapping[str, Any] | None,
    viable_candidates: list[dict[str, Any]],
    *,
    now_utc: datetime | None = None,
    hold_hours: float | None = None,
) -> tuple[bool, dict[str, Any]]:
    if not is_consultant_mode_enabled():
        return False, {"reason": "not_consultant"}
    if hold_hours is None:
        _default_h = "0" if os.getenv("PYTEST_CURRENT_TEST") else "18"
        _raw_h = os.getenv("BRAIN_EXPERT_FINAL_SLOT_HOLD_HOURS", _default_h)
        try:
            eff_hold = max(0.0, min(23.5, float(_raw_h)))
        except (TypeError, ValueError):
            eff_hold = 0.0
    else:
        eff_hold = max(0.0, min(23.5, float(hold_hours)))
    if eff_hold <= 0.0:
        return False, {"reason": "hold_disabled"}
    tel = telemetry if isinstance(telemetry, Mapping) else {}
    alpha_cnt = safe_int(tel.get("alpha_count", tel.get("submitted_alpha_count", 0)), 0)
    if alpha_cnt != 39:
        return False, {"reason": "not_slot_40", "alpha_count": alpha_cnt}
    next_goal = tel.get("next_goal") if isinstance(tel.get("next_goal"), Mapping) else {}
    if str(next_goal.get("next_target") or "").strip().lower() != "expert":
        return False, {"reason": "not_expert_target"}
    pyr_blk = tel.get("pyramids") if isinstance(tel.get("pyramids"), Mapping) else {}
    missing_list = [str(m).upper() for m in (pyr_blk.get("missing_themes") or tel.get("missing_themes") or [])]
    has_usa_d0_gap = any("USA" in m and "D0" in m and ("PV" in m or "FUNDAMENTAL" in m) for m in missing_list)
    if not has_usa_d0_gap:
        return False, {"reason": "no_usa_d0_gap"}
    for cand in viable_candidates:
        _cs = cand.get("settings") if isinstance(cand.get("settings"), Mapping) else {}
        _cr = str(cand.get("region") or _cs.get("region") or "").strip().upper()
        _cd = safe_int(cand.get("delay") if cand.get("delay") is not None else _cs.get("delay"), 1)
        _cc = _infer_submission_category(cand)
        if _cr == "USA" and _cd == 0 and (_cc in ("pv", "fundamental") or not _cc):
            return False, {"reason": "usa_d0_candidate_ready"}
    cur_utc = now_utc or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        _ny = cur_utc.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        _ny = cur_utc.astimezone(timezone(timedelta(hours=-5)))
    elapsed_hours = float(_ny.hour) + float(_ny.minute) / 60.0 + float(_ny.second) / 3600.0
    if elapsed_hours < eff_hold:
        return True, {
            "reason": "holding_for_usa_d0_expert_gap",
            "alpha_count": alpha_cnt,
            "elapsed_ny_hours": round(elapsed_hours, 2),
            "hold_hours": eff_hold,
        }
    return False, {"reason": "hold_window_expired", "elapsed_ny_hours": round(elapsed_hours, 2), "hold_hours": eff_hold}


class BrainSubmitAPIMixin:
    """Daily submission quota tracking, qualified vault export, reserve protection, and submission gate."""

    def _get_cached_submitted(self, key: str) -> dict[str, Any] | None:
        with self._submitted_lock:
            entry = self._submitted.get(key)
            if entry is None:
                return None
            try:
                self._submitted.move_to_end(key)
            except Exception as _cache_exc:
                logger.debug("_get_cached_submitted LRU touch skipped: %s", _cache_exc)
            return dict(entry)

    def _cache_submitted(self, key: str, result: dict[str, Any]) -> None:
        with self._submitted_lock:
            self._submitted[key] = result
            try:
                self._submitted.move_to_end(key)
                while len(self._submitted) > self._submitted_max_size:
                    self._submitted.popitem(last=False)
            except Exception as _cache_exc:
                logger.debug("_cache_submitted LRU trim skipped: %s", _cache_exc)

    @staticmethod
    def _default_quota_db_path() -> str:
        try:
            from worldquant_brain.alpha_vault import AlphaVault
            return str(AlphaVault.DEFAULT_DB_PATH)
        except Exception:
            return os.path.join(os.path.dirname(__file__), "alpha_vault.db")

    def _quota_db(self) -> str:
        for attr in ("_quota_db_override", "_db_path", "quota_db_path", "db_path"):
            custom = self.__dict__.get(attr) if attr == "_db_path" else getattr(self, attr, None)
            if custom:
                return str(custom)
        return self._default_quota_db_path()

    def get_active_pnl_cache(self):
        """Return ActivePnlCache backed by the local alpha_vault SQLite DB."""
        from worldquant_brain.active_pnl_cache import ActivePnlCache

        return ActivePnlCache(self._quota_db())

    def check_local_active_self_correlation(
        self,
        alpha_id: str,
        *,
        region: str = "USA",
        delay: int | None = None,
        threshold: float = 0.70,
        candidate_pnl: list[float] | None = None,
    ) -> dict[str, Any]:
        """Pre-check candidate alpha daily PnL against cached ACTIVE alphas to save submission quota."""
        try:
            cache = self.get_active_pnl_cache()
            pnl = list(candidate_pnl) if candidate_pnl is not None else self.fetch_alpha_pnl(alpha_id)
            if len(pnl) < 30:
                return {"checked": False, "blocked": False, "max_corr": 0.0, "matched_alpha_id": None}
            max_corr, worst_id = cache.max_local_self_correlation(pnl, region=region, delay=delay)
            blocked = bool(worst_id is not None and max_corr >= float(threshold))
            return {
                "checked": True,
                "blocked": blocked,
                "max_corr": max_corr,
                "matched_alpha_id": worst_id,
            }
        except Exception as exc:
            logger.debug("check_local_active_self_correlation failed: %s", exc)
            return {"checked": False, "blocked": False, "max_corr": 0.0, "matched_alpha_id": None}

    def check_local_corr_firewall(
        self,
        alpha_id: str,
        *,
        region: str = "USA",
        delay: int = 1,
        self_threshold: float = 0.70,
        prod_cluster_threshold: float = 0.78,
        candidate_pnl: list[float] | None = None,
    ) -> dict[str, Any]:
        """Screen candidate alpha PnL against BOTH ACTIVE alphas and cached FAILED_CORR PnL clusters."""
        try:
            cache = self.get_active_pnl_cache()
            pnl = list(candidate_pnl) if candidate_pnl is not None else self.fetch_alpha_pnl(alpha_id)
            if len(pnl) < 30:
                return {
                    "checked": False,
                    "blocked": False,
                    "block_reason": "",
                    "active_max_corr": 0.0,
                    "active_alpha_id": None,
                    "prod_cluster_max_corr": 0.0,
                    "prod_cluster_alpha_id": None,
                }
            risk = cache.max_local_corr_risk(pnl, region=region, delay=delay)
            act_c = float(risk.get("active_max_corr") or 0.0)
            prd_c = float(risk.get("prod_cluster_max_corr") or 0.0)
            block_reason = ""
            if risk.get("active_alpha_id") and act_c >= float(self_threshold):
                block_reason = f"LOCAL_ACTIVE_SELF_CORR={act_c:.4f}>={float(self_threshold):.2f} (vs {risk['active_alpha_id']})"
            elif risk.get("prod_cluster_alpha_id") and prd_c >= float(prod_cluster_threshold):
                block_reason = f"LOCAL_PROD_CLUSTER_CORR={prd_c:.4f}>={float(prod_cluster_threshold):.2f} (vs {risk['prod_cluster_alpha_id']})"
            return {
                "checked": True,
                "blocked": bool(block_reason),
                "block_reason": block_reason,
                **risk,
            }
        except Exception as exc:
            logger.debug("check_local_corr_firewall failed: %s", exc)
            return {
                "checked": False,
                "blocked": False,
                "block_reason": "",
                "active_max_corr": 0.0,
                "active_alpha_id": None,
                "prod_cluster_max_corr": 0.0,
                "prod_cluster_alpha_id": None,
            }

    def cache_submitted_alpha_pnl(
        self,
        alpha_id: str,
        *,
        region: str = "USA",
        delay: int = 1,
        is_power_pool: bool = False,
        cum_pnl: list[float] | None = None,
    ) -> bool:
        """Persist a newly submitted ACTIVE alpha's cumulative PnL into ActivePnlCache."""
        try:
            pnl = list(cum_pnl) if cum_pnl is not None else self.fetch_alpha_pnl(alpha_id)
            if len(pnl) < 30:
                return False
            self.get_active_pnl_cache().upsert_cumulative_pnl(
                str(alpha_id),
                str(region).upper(),
                pnl,
                delay=int(delay),
                is_power_pool=bool(is_power_pool),
            )
            return True
        except Exception as exc:
            logger.debug("cache_submitted_alpha_pnl failed: %s", exc)
            return False

    def cache_failed_corr_alpha_pnl(
        self,
        alpha_id: str,
        *,
        region: str = "USA",
        delay: int = 1,
        fail_kind: str = "PROD_CORRELATION",
        max_corr_seen: float = 0.70,
        expression: str = "",
        cum_pnl: list[float] | None = None,
    ) -> bool:
        """Persist a FAILED_CORR alpha's cumulative PnL into failed_corr_pnl_cache."""
        try:
            pnl = list(cum_pnl) if cum_pnl is not None else self.fetch_alpha_pnl(alpha_id)
            if len(pnl) < 30:
                return False
            self.get_active_pnl_cache().upsert_failed_corr_pnl(
                str(alpha_id),
                str(region or "USA").upper(),
                pnl,
                delay=int(delay),
                fail_kind=fail_kind,
                max_corr_seen=float(max_corr_seen or 0.70),
                expression=str(expression or ""),
            )
            return True
        except Exception as exc:
            logger.debug("cache_failed_corr_alpha_pnl failed: %s", exc)
            return False

    def sync_corr_pnl_caches(self, *, max_active_fetch: int = 20, max_failed_fetch: int = 25) -> dict[str, int]:
        """Repair drifted active regions and backfill uncached SUBMITTED and FAILED_CORR alpha PnLs."""
        cache = self.get_active_pnl_cache()
        repaired = cache.repair_regions_from_submissions()
        out = {"repaired": repaired, "active_cached": 0, "failed_cached": 0}
        if getattr(self, "offline_mode", True) or not hasattr(self, "fetch_alpha_pnl"):
            return out
        db_p = self._quota_db()
        if not db_p or not os.path.exists(db_p):
            return out
        active_targets: list[tuple[str, str, int, bool]] = []
        failed_targets: list[tuple[str, str, int, str]] = []
        conn = open_managed_connection(db_p, timeout=5.0, readonly=True)
        try:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_daily_submissions" in tbls:
                for aid, reg, dly, stype in conn.execute(
                    """
                    SELECT s.alpha_id, UPPER(COALESCE(s.region,'USA')), COALESCE(s.delay,1), COALESCE(s.submission_type,'REGULAR')
                    FROM brain_daily_submissions s
                    WHERE NOT EXISTS (SELECT 1 FROM active_alpha_pnl_cache c WHERE c.alpha_id = s.alpha_id)
                    ORDER BY s.created_at DESC
                    LIMIT ?
                    """,
                    (int(max_active_fetch),),
                ).fetchall():
                    active_targets.append((str(aid), str(reg or "USA"), safe_int(dly, 1), str(stype or "").upper().startswith("POWER_POOL")))
            if "brain_candidate_pool" in tbls and "failed_corr_pnl_cache" in tbls:
                has_q = "qualified_alpha_archive" in tbls
                has_a = "alphas" in tbls
                reg_sel = "COALESCE(" + (
                    "NULLIF(UPPER(json_extract(q.settings_json,'$.region')), ''), " if has_q else ""
                ) + ("NULLIF(UPPER(a.region), ''), " if has_a else "") + "'USA')"
                dly_sel = ("COALESCE(json_extract(q.settings_json,'$.delay'), 1)" if has_q else "1")
                joins = ""
                if has_q:
                    joins += " LEFT JOIN qualified_alpha_archive q ON q.alpha_id = p.alpha_id"
                if has_a:
                    joins += " LEFT JOIN alphas a ON COALESCE(a.brain_alpha_id, a.alpha_id) = p.alpha_id"
                for aid, reg, dly, expr in conn.execute(
                    f"""
                    SELECT p.alpha_id, {reg_sel}, {dly_sel}, p.expression
                    FROM brain_candidate_pool p {joins}
                    WHERE UPPER(p.status) = 'FAILED_CORR'
                      AND NOT EXISTS (SELECT 1 FROM failed_corr_pnl_cache fc WHERE fc.alpha_id = p.alpha_id)
                    ORDER BY p.created_at DESC
                    LIMIT ?
                    """,
                    (int(max_failed_fetch),),
                ).fetchall():
                    failed_targets.append((str(aid), str(reg or "USA"), safe_int(dly, 1), str(expr or "")))
        finally:
            conn.close()

        if hasattr(self, "session") and getattr(self, "is_authenticated", False) and not os.getenv("PYTEST_CURRENT_TEST"):
            try:
                _act_resp = self.session.get(
                    f"{self.BASE_URL}/users/self/alphas",
                    params={"status": "ACTIVE", "limit": 100, "offset": 0},
                    timeout=10.0,
                )
                if getattr(_act_resp, "status_code", 0) == 200:
                    _act_rows = (_act_resp.json() or {}).get("results") or []
                    _seen_active = {a[0] for a in active_targets}
                    _cached_ids: set[str] = set()
                    try:
                        with open_managed_connection(db_p, timeout=3.0, readonly=True) as _cc_conn:
                            _cached_ids = {str(r[0]) for r in _cc_conn.execute("SELECT alpha_id FROM active_alpha_pnl_cache").fetchall()}
                    except Exception:
                        _cached_ids = set()
                    for _ar in _act_rows:
                        if not isinstance(_ar, dict):
                            continue
                        _aid_a = str(_ar.get("id") or "").strip()
                        if not _aid_a or _aid_a in _seen_active or _aid_a in _cached_ids:
                            continue
                        _as = _ar.get("settings") if isinstance(_ar.get("settings"), dict) else {}
                        _areg = str(_as.get("region") or "USA").strip().upper() or "USA"
                        _adly = safe_int(_as.get("delay"), 1)
                        _atags = [str(t) for t in (_ar.get("tags") or [])]
                        _ais_pp = any("powerpool" in t.lower() for t in _atags)
                        active_targets.append((_aid_a, _areg, _adly, _ais_pp))
                        _seen_active.add(_aid_a)
                        if len(active_targets) >= max(int(max_active_fetch), 40):
                            break
            except Exception as _act_exc:
                logger.debug("ACTIVE alpha PnL backfill skipped: %s", _act_exc)

        for aid, reg, dly, is_pp in active_targets:
            if self.cache_submitted_alpha_pnl(aid, region=reg, delay=dly, is_power_pool=is_pp):
                out["active_cached"] += 1
        for aid, reg, dly, expr in failed_targets:
            if self.cache_failed_corr_alpha_pnl(aid, region=reg, delay=dly, expression=expr):
                out["failed_cached"] += 1
        return out

    def _today_brain_quota_day(self) -> str:
        from datetime import datetime, timedelta, timezone
        try:
            from zoneinfo import ZoneInfo
            return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
        except Exception:
            return datetime.now(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")

    def _today_taipei(self) -> str:
        return self._today_brain_quota_day()

    def _ensure_daily_quota_state_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_daily_quota_state ("
            "quota_day TEXT PRIMARY KEY, "
            "exhausted_regular INTEGER NOT NULL DEFAULT 0, "
            "exhausted_power_pool INTEGER NOT NULL DEFAULT 0, "
            "updated_at TEXT NOT NULL)"
        )
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(brain_daily_quota_state)").fetchall()}
        if "exhausted_power_pool" not in cols:
            conn.execute(
                "ALTER TABLE brain_daily_quota_state ADD COLUMN exhausted_power_pool INTEGER NOT NULL DEFAULT 0"
            )

    def _record_server_quota_exhausted(self, day_str: str | None = None) -> None:
        from datetime import datetime, timezone
        day = day_str or self._today_taipei()
        now_iso = datetime.now(timezone.utc).isoformat()
        db_p = self._quota_db()
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            with conn:
                self._ensure_daily_quota_state_table(conn)
                conn.execute(
                    "INSERT INTO brain_daily_quota_state (quota_day, exhausted_regular, updated_at) "
                    "VALUES (?, 1, ?) "
                    "ON CONFLICT(quota_day) DO UPDATE SET exhausted_regular = 1, updated_at = excluded.updated_at",
                    (day, now_iso),
                )
        finally:
            conn.close()

    def _is_server_quota_exhausted(self, day_str: str | None = None) -> bool:
        day = day_str or self._today_taipei()
        db_p = self._quota_db()
        if not os.path.exists(db_p):
            return False
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            self._ensure_daily_quota_state_table(conn)
            row = conn.execute(
                "SELECT exhausted_regular FROM brain_daily_quota_state WHERE quota_day = ?",
                (day,),
            ).fetchone()
            return bool(row and int(row[0] or 0) > 0)
        finally:
            conn.close()

    def _record_server_pp_quota_exhausted(self, day_str: str | None = None) -> None:
        from datetime import datetime, timezone
        day = day_str or self._today_taipei()
        now_iso = datetime.now(timezone.utc).isoformat()
        db_p = self._quota_db()
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            with conn:
                self._ensure_daily_quota_state_table(conn)
                conn.execute(
                    "INSERT INTO brain_daily_quota_state (quota_day, exhausted_power_pool, updated_at) "
                    "VALUES (?, 1, ?) "
                    "ON CONFLICT(quota_day) DO UPDATE SET exhausted_power_pool = 1, updated_at = excluded.updated_at",
                    (day, now_iso),
                )
        finally:
            conn.close()

    def _is_server_pp_quota_exhausted(self, day_str: str | None = None) -> bool:
        day = day_str or self._today_taipei()
        db_p = self._quota_db()
        if not os.path.exists(db_p):
            return False
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            self._ensure_daily_quota_state_table(conn)
            row = conn.execute(
                "SELECT exhausted_power_pool FROM brain_daily_quota_state WHERE quota_day = ?",
                (day,),
            ).fetchone()
            return bool(row and int(row[0] or 0) > 0)
        finally:
            conn.close()

    def get_daily_submission_breakdown(self, day_str: str | None = None) -> dict[str, int]:
        day = day_str or self._today_taipei()
        db_p = self._quota_db()
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            ensure_schema_from_ddl(conn, 'CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)')
            self._ensure_daily_submission_pool_columns(conn)
        finally:
            conn.close()
        snap = _sl_read_quota_snapshot(db_p, day_est=day)
        bd = _sl_summarize_breakdown({
            "regular_count": snap.regular_submitted,
            "power_pool_count": snap.power_pool_submitted,
            "super_alpha_count": snap.super_alpha_submitted,
        })
        reg_c = int(bd["regular"])
        pp_c = int(bd["power_pool"])
        sa_c = int(bd["super_alpha"])
        return {
            "regular_combined": reg_c,
            "power_pool_pure": pp_c,
            "superalpha": sa_c,
            "total": reg_c + pp_c + sa_c,
        }

    def get_daily_submission_count(self, day_str: str | None = None) -> int:
        return int(self.get_daily_submission_breakdown(day_str=day_str).get("regular_combined", 0))

    def _record_daily_submission(
        self,
        alpha_id: str,
        day_str: str | None = None,
        *,
        submission_type: str = "REGULAR",
        region: str = "USA",
        delay: int = 1,
        pyramid_category: str = "",
        preserve_existing_type: bool = False,
    ) -> None:
        from datetime import datetime, timezone
        day = day_str or self._today_taipei()
        now_iso = datetime.now(timezone.utc).isoformat()
        sub_type = str(submission_type or "REGULAR").strip().upper() or "REGULAR"
        reg_u = str(region or "USA").strip().upper() or "USA"
        dly_i = safe_int(delay, 1)
        pyr_cat = str(pyramid_category or "").strip().lower()
        db_p = self._quota_db()
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)"
                )
                ensure_schema_from_ddl(conn, 'CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)')
                self._ensure_daily_submission_pool_columns(conn)
                if preserve_existing_type:
                    _existing_type_sql = (
                        "CASE "
                        "WHEN UPPER(COALESCE(brain_daily_submissions.submission_type, '')) IN ('REGULAR', 'POWER_POOL_COMBINED', 'SUPERALPHA', 'SUPER') "
                        "AND UPPER(COALESCE(excluded.submission_type, '')) IN ('POWER_POOL_PURE', 'POWER_POOL', 'PP_PURE') "
                        "THEN brain_daily_submissions.submission_type "
                        "WHEN TRIM(COALESCE(brain_daily_submissions.submission_type, '')) <> '' "
                        "AND UPPER(COALESCE(excluded.submission_type, '')) = 'REGULAR' "
                        "AND UPPER(COALESCE(brain_daily_submissions.submission_type, '')) IN ('POWER_POOL_COMBINED', 'SUPERALPHA', 'SUPER') "
                        "THEN brain_daily_submissions.submission_type "
                        "ELSE excluded.submission_type END"
                    )
                    _pyr_cat_sql = (
                        "CASE WHEN TRIM(COALESCE(excluded.pyramid_category, '')) <> '' "
                        "THEN excluded.pyramid_category ELSE brain_daily_submissions.pyramid_category END"
                    )
                else:
                    _existing_type_sql = "excluded.submission_type"
                    _pyr_cat_sql = "excluded.pyramid_category"
                conn.execute(
                    "INSERT INTO brain_daily_submissions (alpha_id, submitted_date, created_at, submission_type, region, delay, pyramid_category) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(alpha_id) DO UPDATE SET "
                    f"submission_type = {_existing_type_sql}, region = excluded.region, "
                    f"delay = excluded.delay, pyramid_category = {_pyr_cat_sql}",
                    (str(alpha_id), day, now_iso, sub_type, reg_u, dly_i, pyr_cat),
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
                )
                ensure_schema_from_ddl(conn, "CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)")
                conn.execute("UPDATE brain_candidate_pool SET status = 'SUBMITTED' WHERE alpha_id = ?", (str(alpha_id),))
                _tbls_rds = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if r and r[0]}
                if "brain_alpha_corr_cache" in _tbls_rds:
                    _cc_cols = {str(r[1]).lower() for r in conn.execute("PRAGMA table_info(brain_alpha_corr_cache)").fetchall() if len(r) > 1}
                    if "local_self_corr" in _cc_cols:
                        if "region" in _cc_cols and "delay" in _cc_cols:
                            conn.execute(
                                "UPDATE brain_alpha_corr_cache SET local_self_corr = NULL WHERE (UPPER(COALESCE(region,'')) = ? AND COALESCE(delay,1) = ?) OR local_self_corr = 0.0",
                                (reg_u, dly_i),
                            )
                        else:
                            conn.execute("UPDATE brain_alpha_corr_cache SET local_self_corr = NULL")
        finally:
            conn.close()

    def _check_consultant_pool_quotas(
        self,
        *,
        region: str = "USA",
        delay: int = 1,
        pyramid_category: str = "",
        submission_type: str = "REGULAR",
        power_pool_scope: str = "",
        is_consultant_reserve: bool = False,
        record: dict[str, Any] | None = None,
        day_str: str | None = None,
    ) -> tuple[bool, str]:
        """Enforce Consultant D0 5/month, Pure/Combined Power Pool 1/day & 10/month/Scope, Pyramid <=30%, & Reserve 4-Gate."""
        day = day_str or self._today_taipei()
        month_prefix = day[:7]
        reg_u = str(region or "USA").strip().upper() or "USA"
        dly_i = safe_int(delay, 1)
        sub_type_u = str(submission_type or "REGULAR").strip().upper() or "REGULAR"
        scope_u = str(power_pool_scope or "").strip().upper()
        if not scope_u and sub_type_u.startswith("POWER_POOL_"):
            scope_u = sub_type_u.split("POWER_POOL_", 1)[1]
        cat_l = str(pyramid_category or "").strip().lower()

        from quant_core.settings import get_bool_env, is_reserve_protect_enabled
        _enforce_4gate = is_reserve_protect_enabled() or get_bool_env("BRAIN_ENFORCE_LOCAL_4GATE", default=False)
        if _enforce_4gate and (is_consultant_reserve or (
            isinstance(record, dict)
            and (
                bool(record.get("is_consultant_reserve"))
                or str(record.get("source") or "").strip().upper() == "CONSULTANT_RESERVE_LADDER"
            )
        )):
            from worldquant_brain.pre_submission_gate import verify_four_gate_overfit_probe
            probe_ok, missing = verify_four_gate_overfit_probe(record or {})
            if not probe_ok:
                return False, f"RESERVE_4GATE_NOT_PASSED:{','.join(missing)}"

        db_p = self._quota_db()
        if not os.path.exists(db_p):
            return True, "OK"
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            self._ensure_daily_submission_pool_columns(conn)

            if dly_i == 0:
                d0_cnt = safe_int(
                    conn.execute(
                        "SELECT COUNT(*) FROM brain_daily_submissions WHERE submitted_date LIKE ? AND delay = 0 AND COALESCE(UPPER(submission_type), 'REGULAR') NOT IN ('SUPERALPHA', 'SUPER')",
                        (f"{month_prefix}%",),
                    ).fetchone()[0],
                    0,
                )
                if d0_cnt >= 5:
                    return False, f"D0_MONTHLY_QUOTA_REACHED ({d0_cnt}/5)"

            if (sub_type_u in ("POWER_POOL", "POWER_POOL_PURE") or scope_u == "PURE") and sub_type_u != "POWER_POOL_COMBINED" and scope_u != "COMBINED":
                eff_scope = "PURE"
                target_type = "POWER_POOL_PURE"
                type_aliases = ("POWER_POOL_PURE", "POWER_POOL", "PP_PURE")
                placeholders = ",".join("?" for _ in type_aliases)
                pp_day = safe_int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM brain_daily_submissions WHERE submitted_date = ? AND UPPER(submission_type) IN ({placeholders})",
                        (day, *type_aliases),
                    ).fetchone()[0],
                    0,
                )
                from worldquant_brain.pre_submission_gate import resolve_effective_power_pool_daily_quota as _res_pp_cap_q
                _pp_daily_cap_q = _res_pp_cap_q()
                if pp_day >= _pp_daily_cap_q:
                    return False, f"POWER_POOL_{eff_scope}_DAILY_QUOTA_REACHED ({pp_day}/{_pp_daily_cap_q})"
                pp_month = safe_int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM brain_daily_submissions WHERE submitted_date LIKE ? AND UPPER(submission_type) IN ({placeholders})",
                        (f"{month_prefix}%", *type_aliases),
                    ).fetchone()[0],
                    0,
                )
                if pp_month >= 10:
                    return False, f"POWER_POOL_{eff_scope}_MONTHLY_QUOTA_REACHED ({pp_month}/10)"

            if cat_l:
                try:
                    _yr = int(day[:4])
                    _mo = max(1, min(12, int(day[5:7])))
                except (TypeError, ValueError):
                    _fb_day = self._today_taipei()
                    _yr = int(_fb_day[:4])
                    _mo = int(_fb_day[5:7])
                _q_start = f"{_yr:04d}-{(((_mo - 1) // 3) * 3 + 1):02d}-01"
                total_subs = safe_int(
                    conn.execute(
                        "SELECT COUNT(*) FROM brain_daily_submissions WHERE submitted_date >= ? AND COALESCE(UPPER(submission_type), 'REGULAR') NOT IN ('SUPERALPHA', 'SUPER')",
                        (_q_start,),
                    ).fetchone()[0],
                    0,
                )
                bucket_cnt = safe_int(
                    conn.execute(
                        "SELECT COUNT(*) FROM brain_daily_submissions WHERE submitted_date >= ? AND UPPER(region) = ? AND delay = ? AND LOWER(pyramid_category) = ?",
                        (_q_start, reg_u, dly_i, cat_l),
                    ).fetchone()[0],
                    0,
                )
                _is_cac_chn_exempt = (reg_u == "CHN" and bucket_cnt < 10)
                if (not _is_cac_chn_exempt) and total_subs >= 3 and ((bucket_cnt + 1) / (total_subs + 1)) > 0.30:
                    return False, f"PYRAMID_CONCENTRATION_CAP_EXCEEDED ({reg_u},D{dly_i},{cat_l}: {bucket_cnt + 1}/{total_subs + 1} > 30%)"
        finally:
            conn.close()
        return True, "OK"

    @staticmethod
    def _submit_order_mode() -> str:
        """Return 'cluster_ladder' (Consultant default), 'best_first', or 'worst_first' (Bronze default)."""
        valid = ("worst_first", "best_first", "cluster_ladder")
        if os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in ("1", "true", "yes"):
            mode = os.getenv("BRAIN_SUBMIT_ORDER", "cluster_ladder").strip().lower() or "cluster_ladder"
            return mode if mode in valid else "cluster_ladder"
        mode = os.getenv("BRAIN_SUBMIT_ORDER", "worst_first").strip().lower()
        return mode if mode in valid else "worst_first"

    @staticmethod
    def _consultant_reserve_thresholds() -> tuple[bool, float, float]:
        """Return (enabled, min_sharpe, min_fitness) for Consultant Reserve protection."""
        from quant_core.settings import (
            get_float_env,
            is_auto_submit_enabled,
            is_consultant_mode_enabled,
            is_reserve_protect_enabled,
        )

        auto_submit = is_auto_submit_enabled()
        consultant_mode = is_consultant_mode_enabled()
        reserve_protect = is_reserve_protect_enabled()
        if consultant_mode and auto_submit and not reserve_protect:
            return False, 0.0, 0.0
        min_sh = get_float_env("BRAIN_RESERVE_MIN_SHARPE", 1.50)
        min_fit = get_float_env("BRAIN_RESERVE_MIN_FITNESS", 1.20)
        if not auto_submit or reserve_protect:
            if min_sh <= 0.0 and min_fit <= 0.0:
                min_sh, min_fit = 1.50, 1.20
            return True, min_sh, min_fit
        enabled = (min_sh > 0.0) or (min_fit > 0.0)
        return enabled, min_sh, min_fit

    @classmethod
    def _is_consultant_reserve(cls, sharpe: float, fitness: float) -> bool:
        """Protect high-scoring alphas from being wasted during unpaid Bronze/Challenge submissions."""
        enabled, min_sh, min_fit = cls._consultant_reserve_thresholds()
        if not enabled:
            return False
        if min_sh > 0.0 and float(sharpe) >= min_sh:
            return True
        if min_fit > 0.0 and float(fitness) >= min_fit:
            return True
        return False

    @staticmethod
    def _ensure_qualified_archive_table(conn: Any) -> None:
        ddl = (
            "CREATE TABLE IF NOT EXISTS qualified_alpha_archive ("
            "alpha_id TEXT PRIMARY KEY, "
            "expression TEXT NOT NULL, "
            "settings_json TEXT NOT NULL DEFAULT '{}', "
            "sharpe REAL NOT NULL, "
            "fitness REAL NOT NULL, "
            "turnover REAL NOT NULL, "
            "margin REAL NOT NULL DEFAULT 0.0, "
            "returns REAL NOT NULL DEFAULT 0.0, "
            "drawdown REAL NOT NULL DEFAULT 0.0, "
            "sub_universe_sharpe REAL, "
            "tier TEXT NOT NULL DEFAULT 'BRONZE_SUBMITTABLE', "
            "submit_status TEXT NOT NULL DEFAULT 'ARCHIVED', "
            "source TEXT NOT NULL DEFAULT 'MINER', "
            "archived_at TEXT NOT NULL, "
            "updated_at TEXT NOT NULL)"
        )
        conn.execute(ddl)
        ensure_schema_from_ddl(conn, ddl)

    @staticmethod
    def _ensure_rejected_alphas_table(conn: Any) -> None:
        ddl = (
            "CREATE TABLE IF NOT EXISTS brain_rejected_alphas ("
            "alpha_id TEXT PRIMARY KEY, "
            "status TEXT NOT NULL DEFAULT 'FAILED_CHECKS', "
            "reason TEXT NOT NULL DEFAULT '', "
            "rejected_at TEXT NOT NULL)"
        )
        conn.execute(ddl)
        ensure_schema_from_ddl(conn, ddl)

    @classmethod
    def _get_rejected_alpha_ids(cls, conn: Any) -> set[str]:
        rejected: set[str] = set()
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "brain_rejected_alphas" in tables:
            for r in conn.execute("SELECT alpha_id FROM brain_rejected_alphas").fetchall():
                if r and r[0]:
                    rejected.add(str(r[0]))
        if "brain_candidate_pool" in tables:
            for r in conn.execute(
                "SELECT alpha_id FROM brain_candidate_pool "
                "WHERE UPPER(status) IN ('FAILED_CORR', 'FAILED_CHECKS', 'SUBMIT_REJECTED')"
            ).fetchall():
                if r and r[0]:
                    rejected.add(str(r[0]))
        return rejected

    def _record_submit_rejection_and_prune(self, alpha_id: str, status: str, reason: str = "") -> None:
        """P43: Persist submit rejection and permanently prune alpha_id from qualified_alpha_archive & alphas."""
        from datetime import datetime, timezone

        aid = str(alpha_id or "").strip()
        if not aid:
            return
        db_p = self._quota_db()
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            with conn:
                self._ensure_rejected_alphas_table(conn)
                self._ensure_qualified_archive_table(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO brain_rejected_alphas (alpha_id, status, reason, rejected_at) "
                    "VALUES (?, ?, ?, ?)",
                    (aid, str(status or "FAILED_CHECKS"), str(reason or "")[:500], now_iso),
                )
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                _rsn_u = str(reason or "").upper()
                _no_corr_fail = ("PROD_CORRELATION" not in _rsn_u) and ("SELF_CORRELATION" not in _rsn_u)
                _is_pp_inelig = ("POWER_POOL_STRUCTURE_INELIGIBLE" in _rsn_u) and _no_corr_fail
                _is_margin_only = ("MARGIN " in _rsn_u or "LOW_MARGIN" in _rsn_u) and _no_corr_fail
                _is_ladder_only = (
                    (
                        any(k in _rsn_u for k in ("IS_LADDER_SHARPE", "LOW_2Y_SHARPE", "LOW_SUB_UNIVERSE_SHARPE"))
                        or _is_margin_only
                    )
                    and _no_corr_fail
                )
                _preserve_row = _is_ladder_only or _is_pp_inelig
                if "brain_candidate_pool" in tables:
                    if _is_pp_inelig:
                        _next_pool_st = "LOW_VF_STANDBY"
                    elif _is_ladder_only:
                        _next_pool_st = "NEEDS_REPAIR"
                    else:
                        _next_pool_st = str(status)
                    conn.execute("UPDATE brain_candidate_pool SET status = ? WHERE alpha_id = ?", (_next_pool_st, aid))
                    if _is_ladder_only:
                        logger.info("[P594_NEEDS_REPAIR] Routed corr-clean %s (%s) to NEEDS_REPAIR for post_mortem_repair", aid, _rsn_u[:120])
                    elif _is_pp_inelig:
                        logger.info("[P603_PP_STANDBY] Parked corr-clean %s (%s) -> LOW_VF_STANDBY", aid, _rsn_u[:120])
                if _preserve_row:
                    conn.execute(
                        "UPDATE qualified_alpha_archive SET submit_status = ? WHERE alpha_id = ?",
                        ("LOW_VF_STANDBY" if _is_pp_inelig else "NEEDS_REPAIR", aid),
                    )
                else:
                    conn.execute("DELETE FROM qualified_alpha_archive WHERE alpha_id = ?", (aid,))
                    if "alphas" in tables:
                        conn.execute(
                            "DELETE FROM alphas WHERE brain_alpha_id = ? OR name = ?",
                            (aid, f"BRAIN_{aid}"),
                        )
        finally:
            conn.close()

    def _sync_vault_exports(self) -> None:
        """P43: Auto-regenerate JSON vaults and unsubmitted backup .xlsx after submit/reject mutations."""
        from pathlib import Path as _Path

        db_p = self._quota_db()
        explicit_xlsx = getattr(self, "vault_xlsx_path", None)
        explicit_jsons = getattr(self, "vault_json_paths", None)

        is_default_db = False
        try:
            from worldquant_brain.alpha_vault import AlphaVault
            is_default_db = _Path(db_p).resolve() == _Path(AlphaVault.DEFAULT_DB_PATH).resolve()
        except Exception:
            is_default_db = False

        if not is_default_db and explicit_xlsx is None and not explicit_jsons:
            return

        root_dir = _Path(__file__).resolve().parent.parent
        env_data_dir = os.getenv("DATA_DIR", "").strip()
        data_dir = _Path(env_data_dir) if env_data_dir else (root_dir / "data_persistence")
        json_targets: list[_Path] = []
        if explicit_jsons:
            json_targets = [_Path(p) for p in explicit_jsons]
        elif is_default_db:
            json_targets = [
                data_dir / "qualified_alpha_formulas_vault.json",
            ]

        xlsx_target: _Path | None = None
        if explicit_xlsx is not None:
            xlsx_target = _Path(explicit_xlsx)
        elif is_default_db:
            if env_data_dir:
                xlsx_target = data_dir / "worldquant_brain_qualified_alphas_latest.xlsx"
            else:
                xlsx_target = root_dir / "BRAIN_官方知識庫與研究紀錄" / "worldquant_brain_qualified_alphas_latest.xlsx"

        payload: dict[str, Any] | None = None
        for jp in json_targets:
            try:
                payload = self.export_qualified_formula_vault(output_path=jp)
            except Exception as exc:
                logger.debug("P43 _sync_vault_exports JSON write failed (%s): %s", jp, exc)
        if payload is None:
            try:
                payload = self.export_qualified_formula_vault()
            except Exception as exc:
                logger.debug("P43 _sync_vault_exports payload build failed: %s", exc)
                return

        if xlsx_target is not None:
            try:
                from scripts.backfill_brain_passed_alphas import export_vault_to_xlsx
                export_vault_to_xlsx(payload, xlsx_target)
            except Exception as exc:
                logger.debug("P43 _sync_vault_exports XLSX write failed (%s): %s", xlsx_target, exc)

    def archive_qualified_alpha(
        self,
        alpha_id: str,
        expression: str,
        sharpe: float,
        fitness: float,
        turnover: float,
        margin: float = 0.0,
        *,
        settings: dict[str, Any] | None = None,
        returns: float = 0.0,
        drawdown: float = 0.0,
        sub_universe_sharpe: float | None = None,
        submit_status: str | None = None,
        source: str = "MINER",
    ) -> str:
        """Permanently save every passing alpha's full FastExpr formula, settings, and metrics."""
        import json as _json
        from datetime import datetime, timezone

        import math
        if not alpha_id or not str(expression or "").strip():
            return "SKIPPED"
        if isinstance(sharpe, bool) or isinstance(fitness, bool) or isinstance(turnover, bool):
            return "SKIPPED"
        try:
            _sh_f = float(sharpe)
            _fit_f = float(fitness)
            _to_f = float(turnover)
        except (TypeError, ValueError):
            return "SKIPPED"
        if not (math.isfinite(_sh_f) and math.isfinite(_fit_f) and math.isfinite(_to_f)):
            return "SKIPPED"
        tier = "CONSULTANT_RESERVE" if self._is_consultant_reserve(_sh_f, _fit_f) else "BRONZE_SUBMITTABLE"
        st_val = str(submit_status or ("CONSULTANT_RESERVE" if tier == "CONSULTANT_RESERVE" else "ARCHIVED"))
        now_iso = datetime.now(timezone.utc).isoformat()
        sett_json = _json.dumps(settings or {}, ensure_ascii=False, sort_keys=True)
        db_p = self._quota_db()
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            with conn:
                self._ensure_qualified_archive_table(conn)
                if st_val.upper() != "SUBMITTED":
                    rejected_ids = self._get_rejected_alpha_ids(conn)
                    if str(alpha_id) in rejected_ids:
                        return "REJECTED_SKIPPED"
                existing = conn.execute(
                    "SELECT archived_at, submit_status, settings_json, sub_universe_sharpe FROM qualified_alpha_archive WHERE alpha_id = ?",
                    (str(alpha_id),),
                ).fetchone()
                archived_at = str(existing[0]) if existing and existing[0] else now_iso
                if existing and not submit_status and str(existing[1] or "") == "SUBMITTED":
                    st_val = "SUBMITTED"
                if existing and (not settings) and existing[2] and existing[2] != "{}":
                    sett_json = str(existing[2])
                _eff_sub_u = sub_universe_sharpe
                if _eff_sub_u is None and existing and len(existing) > 3 and existing[3] is not None:
                    _eff_sub_u = existing[3]
                conn.execute(
                    "INSERT OR REPLACE INTO qualified_alpha_archive "
                    "(alpha_id, expression, settings_json, sharpe, fitness, turnover, margin, returns, drawdown, "
                    "sub_universe_sharpe, tier, submit_status, source, archived_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        str(alpha_id),
                        str(expression).strip(),
                        sett_json,
                        float(sharpe),
                        float(fitness),
                        float(turnover),
                        float(margin or 0.0),
                        float(returns or 0.0),
                        float(drawdown or 0.0),
                        float(_eff_sub_u) if _eff_sub_u is not None else None,
                        tier,
                        st_val,
                        str(source or "MINER"),
                        archived_at,
                        now_iso,
                    ),
                )
        finally:
            conn.close()
        return tier

    def export_qualified_formula_vault(self, output_path: str | Path | None = None) -> dict[str, Any]:
        """Atomically export all permanently archived passing alpha formulas to JSON."""
        import json as _json
        from datetime import datetime, timezone, timedelta
        from pathlib import Path as _Path

        db_p = self._quota_db()
        rows: list[dict[str, Any]] = []
        rejected_ids: set[str] = set()
        if os.path.exists(db_p):
            conn = open_managed_connection(db_p, timeout=10.0)
            conn.row_factory = sqlite3.Row
            try:
                rejected_ids = self._get_rejected_alpha_ids(conn)
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "qualified_alpha_archive" in tables:
                    for r in conn.execute(
                        "SELECT * FROM qualified_alpha_archive ORDER BY sharpe DESC, fitness DESC"
                    ).fetchall():
                        d = dict(r)
                        try:
                            d["settings"] = _json.loads(d.pop("settings_json", "{}") or "{}")
                        except Exception:
                            d["settings"] = {}
                        rows.append(d)
            finally:
                conn.close()

        excluded_unsub = {"SUBMITTED", "FAILED_CORR", "FAILED_CHECKS", "SUBMIT_REJECTED"}
        reserve = [
            r for r in rows
            if r.get("tier") == "CONSULTANT_RESERVE"
            and str(r.get("submit_status") or "").upper() not in excluded_unsub
            and str(r.get("alpha_id") or "") not in rejected_ids
        ]
        submittable = sorted(
            [
                r for r in rows
                if r.get("tier") != "CONSULTANT_RESERVE"
                and str(r.get("submit_status") or "").upper() not in excluded_unsub
                and str(r.get("alpha_id") or "") not in rejected_ids
            ],
            key=lambda x: (safe_float(x.get("fitness"), 0.0), safe_float(x.get("sharpe"), 0.0)),
        )
        submitted = [r for r in rows if str(r.get("submit_status") or "").upper() == "SUBMITTED"]

        enabled, min_sh, min_fit = self._consultant_reserve_thresholds()
        now_utc = datetime.now(timezone.utc)
        now_tpe = now_utc.astimezone(timezone(timedelta(hours=8)))
        payload = {
            "updated_at_utc": now_utc.isoformat(),
            "updated_at_taipei": now_tpe.strftime("%Y-%m-%d %H:%M:%S+08:00"),
            "policy": {
                "submit_order": self._submit_order_mode(),
                "consultant_reserve_enabled": enabled,
                "reserve_min_sharpe": min_sh,
                "reserve_min_fitness": min_fit,
            },
            "summary": {
                "total_archived": len(rows),
                "consultant_reserve_count": len(reserve),
                "bronze_submittable_count": len(submittable),
                "submitted_count": len(submitted),
                "rejected_or_excluded_count": max(0, len(rows) - len(reserve) - len(submittable) - len(submitted)),
            },
            "consultant_reserve": reserve,
            "bronze_submittable_worst_first": submittable,
            "submitted": submitted,
        }
        if output_path is not None:
            from quant_core.io_utils import atomic_write_json

            atomic_write_json(output_path, payload, indent=2, ensure_ascii=False, trailing_newline=False, max_retries=8)
        return payload

    def backfill_all_passed_alphas(
        self,
        *,
        max_pages: int = 20,
        page_size: int = 100,
        vault_json_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """P42: Full-history paginated sync of ALL passed Alphas from live BRAIN API.

        Paginates BOTH status=ACTIVE (Submitted) and status=UNSUBMITTED (is.sharpe>=1.25,
        is.fitness>=1.0), verifies 0 FAIL on IS checks, archives every qualifying formula
        into SQLite qualified_alpha_archive (with zero margin-drop bias), and exports JSON.
        """
        if self.offline_mode:
            return {"ok": False, "reason": "offline_mode", "submitted_archived": 0, "unsubmitted_archived": 0, "total_archived": 0}
        if not self.is_authenticated and not self.authenticate():
            return {"ok": False, "reason": "auth_failed", "submitted_archived": 0, "unsubmitted_archived": 0, "total_archived": 0}

        url = f"{self.BASE_URL}/users/self/alphas"
        limit = int(max(1, min(100, page_size)))
        submitted_archived = 0
        unsubmitted_archived = 0
        skipped_failed_checks = 0
        skipped_rejected = 0
        pages_scanned = 0
        rejected_ids: set[str] = set()
        db_p = self._quota_db()
        if os.path.exists(db_p):
            try:
                _rc = open_managed_connection(db_p, timeout=10.0)
                try:
                    rejected_ids = self._get_rejected_alpha_ids(_rc)
                finally:
                    _rc.close()
            except Exception:
                rejected_ids = set()

        scan_specs = [
            ("ACTIVE", {"status": "ACTIVE", "order": "-dateSubmitted"}),
            ("UNSUBMITTED", {"status": "UNSUBMITTED", "order": "-is.sharpe", "is.sharpe>": 1.2499, "is.fitness>": 0.9999}),
        ]

        for status_tag, base_params in scan_specs:
            offset = 0
            for _ in range(int(max(1, max_pages))):
                params = dict(base_params)
                params["limit"] = limit
                params["offset"] = offset
                try:
                    resp = self.session.get(url, params=params, timeout=min(self.timeout, 25.0))
                    if resp.status_code == 401:
                        self.authenticated = False
                        if self.authenticate():
                            resp = self.session.get(url, params=params, timeout=min(self.timeout, 25.0))
                    if resp.status_code != 200 or not resp.content:
                        break
                    payload = resp.json()
                except Exception as exc:
                    logger.debug("backfill_all_passed_alphas (%s offset=%s) failed: %s", status_tag, offset, exc)
                    break

                pages_scanned += 1
                items = payload.get("results") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
                if not isinstance(items, list) or not items:
                    break

                for item in items:
                    if not isinstance(item, dict):
                        continue
                    aid = str(item.get("id") or "").strip()
                    if not aid:
                        continue
                    is_blk = item.get("is") if isinstance(item.get("is"), dict) else {}
                    sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
                    reg = item.get("regular") if isinstance(item.get("regular"), dict) else {}
                    expr = str(reg.get("code") or item.get("expression") or "").strip()
                    if not expr:
                        continue
                    sh = self._number(is_blk, "sharpe")
                    fit = self._number(is_blk, "fitness")
                    to = self._number(is_blk, "turnover")
                    mg = self._number(is_blk, "margin") or 0.0
                    ret = self._number(is_blk, "returns") or 0.0
                    dd = self._number(is_blk, "drawdown") or 0.0
                    if sh is None or fit is None or to is None:
                        continue
                    norm_to = to / 100.0 if 1.0 <= to <= 100.0 else to
                    checks = is_blk.get("checks") if isinstance(is_blk.get("checks"), list) else []
                    sub_u_sh = None
                    has_fail = False
                    for ch in checks:
                        if not isinstance(ch, dict):
                            continue
                        if str(ch.get("name") or "").upper() == "LOW_SUB_UNIVERSE_SHARPE":
                            val = ch.get("value")
                            if isinstance(val, (int, float)):
                                sub_u_sh = float(val)
                        if str(ch.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR"):
                            has_fail = True
                    if status_tag == "UNSUBMITTED" and aid in rejected_ids:
                        skipped_rejected += 1
                        continue
                    if status_tag == "UNSUBMITTED" and has_fail:
                        skipped_failed_checks += 1
                        continue
                    arch_res = self.archive_qualified_alpha(
                        aid,
                        expr,
                        float(sh),
                        float(fit),
                        float(norm_to),
                        float(mg),
                        settings=sett,
                        returns=float(ret),
                        drawdown=float(dd),
                        sub_universe_sharpe=sub_u_sh,
                        submit_status="SUBMITTED" if status_tag == "ACTIVE" else None,
                        source="P42_FULL_BACKFILL_ACTIVE" if status_tag == "ACTIVE" else "P42_FULL_BACKFILL_UNSUBMITTED",
                    )
                    if arch_res == "REJECTED_SKIPPED":
                        skipped_rejected += 1
                        continue
                    if status_tag == "ACTIVE":
                        submitted_archived += 1
                    else:
                        unsubmitted_archived += 1

                if len(items) < limit:
                    break
                offset += limit

        exported = self.export_qualified_formula_vault(output_path=vault_json_path)
        summary = exported.get("summary") or {}
        return {
            "ok": True,
            "pages_scanned": pages_scanned,
            "submitted_archived": submitted_archived,
            "unsubmitted_archived": unsubmitted_archived,
            "skipped_failed_checks": skipped_failed_checks,
            "total_archived": safe_int(summary.get("total_archived"), 0),
            "consultant_reserve_count": safe_int(summary.get("consultant_reserve_count"), 0),
            "bronze_submittable_count": safe_int(summary.get("bronze_submittable_count"), 0),
            "submitted_count": safe_int(summary.get("submitted_count"), 0),
        }

    def stage_candidate_for_daily_selection(
        self,
        alpha_id: str,
        expression: str,
        sharpe: float,
        fitness: float,
        turnover: float,
        margin: float = 0.0,
        day_str: str | None = None,
        self_correlation: float | None = None,
        *,
        settings: dict[str, Any] | None = None,
        returns: float = 0.0,
        drawdown: float = 0.0,
        sub_universe_sharpe: float | None = None,
        source: str = "MINER",
        failed_checks: Sequence[str] | None = None,
    ) -> str:
        from datetime import datetime, timezone
        day = day_str or self._today_taipei()
        import math
        from worldquant_brain.pre_submission_gate import is_quick_simulation

        if isinstance(settings, dict) and is_quick_simulation({"settings": settings}):
            self.archive_qualified_alpha(
                alpha_id=str(alpha_id),
                expression=str(expression),
                sharpe=float(sharpe),
                fitness=float(fitness),
                turnover=float(turnover),
                margin=float(margin or 0.0),
                settings=settings,
                returns=float(returns or 0.0),
                drawdown=float(drawdown or 0.0),
                sub_universe_sharpe=sub_universe_sharpe,
                submit_status="QUICK_SIM_ONLY",
                source=source,
            )
            return "QUICK_SIM_ONLY"

        tier = self.archive_qualified_alpha(
            alpha_id=str(alpha_id),
            expression=str(expression),
            sharpe=float(sharpe),
            fitness=float(fitness),
            turnover=float(turnover),
            margin=float(margin or 0.0),
            settings=settings,
            returns=float(returns or 0.0),
            drawdown=float(drawdown or 0.0),
            sub_universe_sharpe=sub_universe_sharpe,
            source=source,
        )

        norm_m = float(margin) / 10000.0 if float(margin) > 0.5 else float(margin)
        m_bps = norm_m * 10000.0
        s_score = max(0.0, min(1.0, (float(sharpe) - 1.0) / 1.5))
        f_score = max(0.0, min(1.0, (float(fitness) - 0.7) / 1.3))
        m_score = max(0.0, min(1.0, (m_bps - 5.0) / 20.0)) if m_bps > 0 else 0.30
        t_val = max(0.005, min(1.0, float(turnover) / 100.0 if float(turnover) > 2.0 else float(turnover)))
        t_bell = math.exp(-((math.log(t_val) - math.log(0.18)) ** 2) / (2.0 * (0.55 ** 2)))
        if t_val <= 0.30:
            t_bell = min(1.0, t_bell + 0.08)
        _expr_low = str(expression).lower()
        _is_high_yield_domain = any(
            k in _expr_low
            for k in (
                "fnd6_", "anl4_", "opt8_", "opt6_", "mdl16_", "nws12_", "snt1_", "scl12_",
                "est_eps", "ebitda", "cashflow_op", "operating_income",
            )
        )
        e_bonus = 0.85 if _is_high_yield_domain else (0.55 if "ts_regression" in _expr_low else 0.30)
        corr_bonus = max(0.0, min(1.0, (0.70 - abs(float(self_correlation))) / 0.70)) * 5.0 if self_correlation is not None else 0.0
        score = round(100.0 * (0.35 * s_score + 0.25 * f_score + 0.15 * m_score + 0.15 * t_bell + 0.10 * e_bonus) + float(sharpe) * 0.01 + corr_bonus, 4)
        now_iso = datetime.now(timezone.utc).isoformat()
        db_p = self._quota_db()
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        conn = open_managed_connection(db_p, timeout=10.0)
        pool_status = "CONSULTANT_RESERVE" if tier == "CONSULTANT_RESERVE" else "PENDING"
        if pool_status == "PENDING" and is_consultant_mode_enabled():
            try:
                from worldquant_brain.consultant_rules import (
                    classify_alpha_submission_track as _cls_trk_p593,
                    get_delay_submission_thresholds as _get_dly_thr_p593,
                )
                _stg_reg = str((settings or {}).get("region") or "USA").strip().upper()
                _stg_dly = int((settings or {}).get("delay") if isinstance(settings, dict) and settings.get("delay") is not None else 1)
                _req_sh_stg, _req_ft_stg = _get_dly_thr_p593(_stg_reg, _stg_dly)
                _sh_f = safe_float(sharpe, 0.0)
                _ft_f = safe_float(fitness, 0.0)
                _trk_stg = _cls_trk_p593(
                    expression,
                    sharpe=_sh_f,
                    fitness=_ft_f,
                    turnover=safe_float(turnover, 0.0),
                    margin=safe_float(margin, 0.0),
                    region=_stg_reg,
                    delay=_stg_dly,
                    self_correlation=self_correlation,
                )
                _is_pp_stg = str(_trk_stg.get("track") or "") == "POWER_POOL_PURE"
                if (not _is_pp_stg) and failed_checks:
                    _fc_up = {str(x or "").strip().upper() for x in failed_checks}
                    if _fc_up & {"IS_LADDER_SHARPE", "LOW_2Y_SHARPE", "LOW_SUB_UNIVERSE_SHARPE"}:
                        pool_status = "NEEDS_REPAIR"
                if pool_status == "PENDING" and (_sh_f < _req_sh_stg or _ft_f < _req_ft_stg) and (not _is_pp_stg):
                    pool_status = "LOW_VF_STANDBY"
            except Exception as _stg_exc:
                logger.debug("P593 stage threshold gate skipped: %s", _stg_exc)
        try:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
                )
                ensure_schema_from_ddl(conn, "CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)")
                self.ensure_novelty_survey_tables(conn)
                from worldquant_brain.alpha_novelty import fingerprint as _fp_fn
                _pub_fp = _fp_fn(expression)
                _pub_hit = conn.execute(
                    "SELECT 1 FROM public_expression_denylist WHERE exact_hash = ? OR normalized_hash = ? LIMIT 1",
                    (_pub_fp.exact_hash, _pub_fp.normalized_hash),
                ).fetchone()
                if _pub_hit is not None:
                    return "PUBLIC_FORMULA_BLOCKED"
                _cur_row = conn.execute(
                    "SELECT status FROM brain_candidate_pool WHERE alpha_id = ?",
                    (str(alpha_id),),
                ).fetchone()
                if _cur_row is not None and str(_cur_row[0] or "").upper() == "SUBMITTED":
                    return "SUBMITTED"
                if pool_status == "CONSULTANT_RESERVE":
                    conn.execute(
                        "INSERT OR REPLACE INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'CONSULTANT_RESERVE', ?)",
                        (str(alpha_id), str(expression), float(sharpe), float(fitness), float(turnover), float(margin), score, day, now_iso),
                    )
                    logger.info(
                        "[CONSULTANT_RESERVE_PROTECTED] Alpha %s (Sharpe=%.2f, Fitness=%.2f) archived & protected from Bronze submit",
                        alpha_id, float(sharpe), float(fitness),
                    )
                    return "CONSULTANT_RESERVE"
                if pool_status in ("LOW_VF_STANDBY", "NEEDS_REPAIR"):
                    conn.execute(
                        "INSERT OR REPLACE INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (str(alpha_id), str(expression), safe_float(sharpe, 0.0), safe_float(fitness, 0.0), safe_float(turnover, 0.0), safe_float(margin, 0.0), score, day, pool_status, now_iso),
                    )
                    return pool_status
                worst_first = self._submit_order_mode() == "worst_first"
                if worst_first:
                    _sub_rows = conn.execute(
                        "SELECT alpha_id, expression FROM brain_candidate_pool WHERE UPPER(status) = 'SUBMITTED'"
                    ).fetchall()
                    from worldquant_brain.alpha_novelty import fingerprint as _fp_fn
                    _new_fp = _fp_fn(expression)
                    for sr in _sub_rows:
                        if str(sr[0]) != str(alpha_id) and _fp_fn(str(sr[1])).exact_hash == _new_fp.exact_hash:
                            return "DUPLICATE_ARCHIVED"
                    conn.execute(
                        "INSERT OR REPLACE INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)",
                        (str(alpha_id), str(expression), float(sharpe), float(fitness), float(turnover), float(margin), score, day, now_iso),
                    )
                else:
                    if "ts_decay_linear(ts_decay_linear(" in str(expression or "").lower():
                        return "DEDUP_SKIPPED"
                    _all_submitted = conn.execute(
                        "SELECT alpha_id, expression FROM brain_candidate_pool WHERE UPPER(status) = 'SUBMITTED'"
                    ).fetchall()
                    _submitted_exprs = [{"alpha_id": str(r[0]), "expression": str(r[1])} for r in _all_submitted if str(r[0]) != str(alpha_id)]
                    from worldquant_brain.alpha_novelty import find_duplicate
                    dup_chk = find_duplicate(expression, _submitted_exprs)
                    if dup_chk.blocked:
                        return "DUPLICATE_ARCHIVED"
                    from worldquant_brain.alpha_miner import extract_expression_skeleton
                    new_skel = extract_expression_skeleton(expression)
                    existing_rows = conn.execute("SELECT alpha_id, expression, score FROM brain_candidate_pool WHERE status = 'PENDING'").fetchall()
                    skip_clone = False
                    for er in existing_rows:
                        if extract_expression_skeleton(er[1]) == new_skel and er[0] != str(alpha_id):
                            if safe_float(er[2], 0.0) >= safe_float(score, 0.0):
                                skip_clone = True
                                break
                            else:
                                conn.execute("UPDATE brain_candidate_pool SET status = 'DEDUP_SKIPPED' WHERE alpha_id = ?", (er[0],))
                    if not skip_clone:
                        conn.execute(
                            "INSERT OR REPLACE INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)",
                            (str(alpha_id), str(expression), safe_float(sharpe, 0.0), safe_float(fitness, 0.0), safe_float(turnover, 0.0), safe_float(margin, 0.0), score, day, now_iso),
                        )
        finally:
            conn.close()
        return pool_status

    def harvest_unsubmitted_candidates(
        self,
        *,
        limit: int = 50,
        day_str: str | None = None,
    ) -> int:
        """Scan BRAIN /users/self/alphas?status=UNSUBMITTED:
        - In Bronze worst_first mode: harvest lowest-fitness qualifying alphas (is.fitness ASC) for submission,
          AND run a second pass (-is.fitness DESC) to permanently archive top gems as CONSULTANT_RESERVE.
        - In Consultant best_first mode: harvest highest-fitness qualifying alphas (-is.fitness DESC).
        """
        if self.offline_mode:
            return 0
        if not self.is_authenticated and not self.authenticate():
            return 0
        is_cons = os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in ("1", "true", "yes")
        min_margin = float(os.getenv("BRAIN_MIN_MARGIN", "0.0005") or "0.0005")
        if is_cons:
            min_margin = max(0.0005, min_margin)
        url = f"{self.BASE_URL}/users/self/alphas"
        worst_first = self._submit_order_mode() == "worst_first"
        pass_orders = [
            ("is.fitness", True),
            ("-is.fitness", False),
        ] if worst_first else [("-is.fitness", True)]

        existing_ids: set[str] = set()
        rejected_ids: set[str] = set()
        db_p = self._quota_db()
        if os.path.exists(db_p):
            try:
                c = open_managed_connection(db_p, timeout=10.0)
                c.execute(
                    "CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
                )
                existing_ids = {str(r[0]) for r in c.execute("SELECT alpha_id FROM brain_candidate_pool").fetchall()}
                rejected_ids = self._get_rejected_alpha_ids(c)
                c.close()
            except Exception as _pool_exc:
                logger.debug("Preload existing/rejected candidate pool skipped: %s", _pool_exc)

        staged = 0
        try:
            act_resp = self.session.get(url, params={"status": "ACTIVE", "limit": 100, "offset": 0, "order": "-dateSubmitted"}, timeout=min(self.timeout, 15.0))
            if act_resp.status_code == 200 and act_resp.content:
                act_payload = act_resp.json()
                act_items = act_payload.get("results") if isinstance(act_payload, dict) else []
                for a_it in (act_items or []):
                    if not isinstance(a_it, dict):
                        continue
                    a_id = str(a_it.get("id") or "").strip()
                    a_is = a_it.get("is") if isinstance(a_it.get("is"), dict) else {}
                    a_reg = a_it.get("regular") if isinstance(a_it.get("regular"), dict) else {}
                    a_expr = str(a_reg.get("code") or a_it.get("expression") or "").strip()
                    a_sh = self._number(a_is, "sharpe")
                    a_fit = self._number(a_is, "fitness")
                    a_to = self._number(a_is, "turnover")
                    if a_id and a_expr and a_sh is not None and a_fit is not None and a_to is not None:
                        a_norm_to = a_to / 100.0 if 1.0 <= a_to <= 100.0 else a_to
                        a_sett = a_it.get("settings") if isinstance(a_it.get("settings"), dict) else {}
                        self.archive_qualified_alpha(
                            a_id, a_expr, float(a_sh), float(a_fit), float(a_norm_to),
                            float(self._number(a_is, "margin") or 0.0),
                            settings=a_sett,
                            returns=float(self._number(a_is, "returns") or 0.0),
                            drawdown=float(self._number(a_is, "drawdown") or 0.0),
                            submit_status="SUBMITTED",
                            source="ACTIVE_SYNC",
                        )
                        try:
                            _ds_raw = str(a_it.get("dateSubmitted") or "").strip()
                            if _ds_raw:
                                from datetime import datetime as _as_dt, timedelta as _as_td, timezone as _as_tz
                                _as_t = _as_dt.fromisoformat(_ds_raw.replace("Z", "+00:00"))
                                _as_day = _as_t.astimezone(_as_tz(_as_td(hours=-5))).strftime("%Y-%m-%d")
                                _a_type = str(a_it.get("type") or "").strip().upper()
                                _a_tags = [str(t or "").strip().lower() for t in (a_it.get("tags") or [])]
                                _a_is_combined = any("combined" in t for t in _a_tags)
                                _a_is_pp_tag = any(("powerpool" in t or "power_pool" in t) for t in _a_tags)
                                if _a_type == "SUPER":
                                    _a_sub_t = "SUPERALPHA"
                                elif _a_is_pp_tag and _a_is_combined:
                                    _a_sub_t = "POWER_POOL_COMBINED"
                                elif _a_is_pp_tag:
                                    _a_sub_t = "POWER_POOL_PURE"
                                else:
                                    _a_sub_t = "REGULAR"
                                self._record_daily_submission(
                                    a_id,
                                    day_str=_as_day,
                                    submission_type=_a_sub_t,
                                    region=str(a_sett.get("region") or "USA"),
                                    delay=safe_int(a_sett.get("delay"), 1),
                                    preserve_existing_type=True,
                                )
                        except Exception as _as_rds_exc:
                            logger.debug("ACTIVE_SYNC daily submission reconcile skipped for %s: %s", a_id, _as_rds_exc)
        except Exception as _act_exc:
            logger.debug("ACTIVE submitted alpha sync skipped: %s", _act_exc)

        for order_val, allow_pending_stage in pass_orders:
            params: dict[str, Any] = {
                "status": "UNSUBMITTED",
                "limit": int(max(10, min(100, limit))),
                "offset": 0,
                "order": order_val,
                "is.sharpe>": 1.5799 if is_cons else 1.2499,
                "is.fitness>": 0.9999,
            }
            try:
                resp = self.session.get(url, params=params, timeout=min(self.timeout, 20.0))
                if resp.status_code == 401:
                    self.authenticated = False
                    if self.authenticate():
                        resp = self.session.get(url, params=params, timeout=min(self.timeout, 20.0))
                if resp.status_code != 200 or not resp.content:
                    continue
                payload = resp.json()
            except Exception as exc:
                logger.debug("harvest_unsubmitted_candidates (%s) fetch failed: %s", order_val, exc)
                continue

            items = payload.get("results") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
            if not isinstance(items, list) or not items:
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue
                aid = str(item.get("id") or "").strip()
                if not aid or aid in rejected_ids:
                    continue
                is_blk = item.get("is") if isinstance(item.get("is"), dict) else {}
                sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
                sh = self._number(is_blk, "sharpe")
                fit = self._number(is_blk, "fitness")
                to = self._number(is_blk, "turnover")
                mg = self._number(is_blk, "margin")
                ret = self._number(is_blk, "returns") or 0.0
                dd = self._number(is_blk, "drawdown") or 0.0
                if sh is None or fit is None or to is None:
                    continue
                _raw_delay = sett.get("delay")
                try:
                    delay = 1 if _raw_delay is None or _raw_delay == "" else int(_raw_delay)
                except (TypeError, ValueError):
                    delay = 1
                alpha_reg = str(sett.get("region") or "USA").strip().upper() or "USA"
                min_sh = 2.00 if delay == 0 else (1.58 if is_cons else 1.25)
                min_fit = 1.30 if delay == 0 else 1.00
                max_to = 0.70
                if is_cons and delay != 0:
                    try:
                        from worldquant_brain.consultant_rules import CONSULTANT_REGION_PROFILES, get_region_profile
                        _all_profs = {**CONSULTANT_REGION_PROFILES, **getattr(__import__("worldquant_brain.consultant_rules", fromlist=["GRAND_MASTER_REGION_PROFILES"]), "GRAND_MASTER_REGION_PROFILES", {})}
                        if alpha_reg not in _all_profs:
                            continue
                        max_to = float(get_region_profile(alpha_reg).max_turnover)
                    except Exception:
                        max_to = 0.40 if alpha_reg == "IND" else 0.30
                norm_to = to / 100.0 if 1.0 <= to <= 70.0 else to
                if sh < min_sh or fit < min_fit or not (0.01 <= norm_to <= max_to):
                    continue
                if mg is not None:
                    norm_mg = mg / 10000.0 if mg > 0.5 else mg
                    if norm_mg < min_margin:
                        continue
                checks = is_blk.get("checks") if isinstance(is_blk.get("checks"), list) else []
                if any(
                    isinstance(ch, dict) and str(ch.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR")
                    for ch in checks
                ):
                    continue
                reg = item.get("regular") if isinstance(item.get("regular"), dict) else {}
                expr = str(reg.get("code") or item.get("expression") or "").strip()
                if not expr:
                    continue
                from worldquant_brain.pre_submission_gate import is_quick_simulation as _harv_is_quick
                if _harv_is_quick(item):
                    self.archive_qualified_alpha(
                        aid, expr, float(sh), float(fit), float(norm_to), float(mg or 0.0),
                        settings=sett, returns=float(ret), drawdown=float(dd),
                        submit_status="QUICK_SIM_ONLY", source="BACKLOG_QUICK_ARCHIVE",
                    )
                    continue

                if not allow_pending_stage:
                    self.archive_qualified_alpha(
                        aid, expr, float(sh), float(fit), float(norm_to), float(mg or 0.0),
                        settings=sett, returns=float(ret), drawdown=float(dd), source="BACKLOG_ARCHIVE",
                    )
                    continue

                if aid in existing_ids:
                    self.archive_qualified_alpha(
                        aid, expr, float(sh), float(fit), float(norm_to), float(mg or 0.0),
                        settings=sett, returns=float(ret), drawdown=float(dd), source="BACKLOG_SYNC",
                    )
                    continue

                res_status = self.stage_candidate_for_daily_selection(
                    aid,
                    expr,
                    float(sh),
                    float(fit),
                    float(norm_to),
                    float(mg or 0.0),
                    day_str=day_str,
                    settings=sett,
                    returns=float(ret),
                    drawdown=float(dd),
                    source="BACKLOG_HARVEST",
                )
                existing_ids.add(aid)
                if res_status == "PENDING":
                    staged += 1
        return staged

    def sweep_consultant_reserve(self, day_str: str | None = None) -> int:
        """P38: Immediately move any PENDING gems (>=1.50 Sharpe or >=1.20 Fitness) to CONSULTANT_RESERVE
        and permanently archive their formulas — even BEFORE flush_hour=22!"""
        db_p = self._quota_db()
        if not os.path.exists(db_p):
            return 0
        enabled, _, _ = self._consultant_reserve_thresholds()
        if not enabled:
            return 0
        day = day_str or self._today_taipei()
        moved = 0
        conn = open_managed_connection(db_p, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_candidate_pool" not in tables:
                return 0
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            self._ensure_qualified_archive_table(conn)
            pending_rows = conn.execute(
                "SELECT alpha_id, expression, sharpe, fitness, turnover, margin "
                "FROM brain_candidate_pool WHERE status = 'PENDING'"
            ).fetchall()
        finally:
            conn.close()

        for row in pending_rows:
            _aid = str(row["alpha_id"])
            _expr = str(row["expression"] or "")
            _sh = safe_float(row["sharpe"], 0.0)
            _fit = safe_float(row["fitness"], 0.0)
            _to = safe_float(row["turnover"], 0.0)
            _mg = safe_float(row["margin"], 0.0)
            if self._is_consultant_reserve(_sh, _fit):
                self.archive_qualified_alpha(
                    _aid, _expr, _sh, _fit, _to, _mg,
                    submit_status="CONSULTANT_RESERVE", source="STARTUP_RESERVE_SWEEP",
                )
                c_res = open_managed_connection(db_p, timeout=10.0)
                try:
                    c_res.execute("UPDATE brain_candidate_pool SET status = 'CONSULTANT_RESERVE' WHERE alpha_id = ?", (_aid,))
                    c_res.commit()
                finally:
                    c_res.close()
                moved += 1
                logger.info(
                    "[CONSULTANT_RESERVE_SWEPT] Alpha %s (Sharpe=%.2f, Fitness=%.2f) moved from PENDING to CONSULTANT_RESERVE",
                    _aid, _sh, _fit,
                )
        return moved

    @staticmethod
    def _strip_outer_decay_wrappers(expression: str) -> str:
        """P60: Strip repeated outer ts_decay_linear(...) wrappers to expose clone base signals."""
        import re as _re
        s = str(expression or "").strip()
        for _ in range(12):
            m = _re.match(r"^ts_decay_linear\((.+),\s*\d+(?:\.\d+)?\s*\)$", s, flags=_re.IGNORECASE | _re.DOTALL)
            if not m:
                break
            s = m.group(1).strip()
        return _re.sub(r"\s+", " ", s.lower())

    def sweep_duplicate_pending_clones(self) -> dict[str, int]:
        """P60: Collapse nested ts_decay_linear clones & metadata-field junk in PENDING before submission."""
        from worldquant_brain.alpha_miner import validate_candidate_expression

        db_p = self._quota_db()
        if not os.path.exists(db_p):
            return {"dedup_skipped": 0, "invalid_removed": 0}
        conn = open_managed_connection(db_p, timeout=10.0)
        conn.row_factory = sqlite3.Row
        dedup_skipped = 0
        invalid_removed = 0
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_candidate_pool" not in tables:
                return {"dedup_skipped": 0, "invalid_removed": 0}
            submitted_bases = {
                self._strip_outer_decay_wrappers(str(r["expression"] or ""))
                for r in conn.execute(
                    "SELECT expression FROM brain_candidate_pool WHERE UPPER(status) IN ('SUBMITTED', 'CONSULTANT_RESERVE')"
                ).fetchall()
                if r["expression"]
            }
            pending_rows = conn.execute(
                "SELECT alpha_id, expression, sharpe, fitness FROM brain_candidate_pool "
                "WHERE status = 'PENDING' ORDER BY fitness ASC, sharpe ASC"
            ).fetchall()
            from worldquant_brain.multi_sim_client import is_non_numeric_metadata_field
            seen_bases: set[str] = set(submitted_bases)
            for row in pending_rows:
                aid = str(row["alpha_id"])
                expr = str(row["expression"] or "")
                fit_r = safe_float(row["fitness"], 0.0)
                if fit_r < 0.50:
                    conn.execute("UPDATE brain_candidate_pool SET status = 'EXPIRED_LEGACY' WHERE alpha_id = ?", (aid,))
                    invalid_removed += 1
                    continue
                _toks = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)
                if any(is_non_numeric_metadata_field(_t) for _t in _toks):
                    conn.execute("UPDATE brain_candidate_pool SET status = 'FAILED_CHECKS' WHERE alpha_id = ?", (aid,))
                    if "qualified_alpha_archive" in tables:
                        conn.execute("UPDATE qualified_alpha_archive SET submit_status = 'FAILED_CHECKS' WHERE alpha_id = ?", (aid,))
                    invalid_removed += 1
                    continue
                ok, reason = validate_candidate_expression(expr)
                if not ok and ("NESTED_DECAY" in reason or "METADATA_FIELD" in reason or "INVALID_FIELD" in reason):
                    new_st = "DEDUP_SKIPPED" if "NESTED_DECAY" in reason else "FAILED_CHECKS"
                    conn.execute("UPDATE brain_candidate_pool SET status = ? WHERE alpha_id = ?", (new_st, aid))
                    if new_st == "DEDUP_SKIPPED":
                        dedup_skipped += 1
                    else:
                        invalid_removed += 1
                    continue
                base = self._strip_outer_decay_wrappers(expr)
                if base and base in seen_bases:
                    conn.execute("UPDATE brain_candidate_pool SET status = 'DEDUP_SKIPPED' WHERE alpha_id = ?", (aid,))
                    dedup_skipped += 1
                    continue
                if base:
                    seen_bases.add(base)
            conn.commit()
        finally:
            conn.close()
        return {"dedup_skipped": dedup_skipped, "invalid_removed": invalid_removed}

    @staticmethod
    def dedup_candidates_by_metric_signature(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """P122_METRIC_SIGNATURE_DEDUP: Collapse identical (region, sharpe@2dp, fitness@2dp, turnover@4dp) twins."""
        seen_sigs: set[tuple[str, float, float, float]] = set()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r) if not isinstance(r, dict) else r
            sett = d.get("settings") if isinstance(d.get("settings"), dict) else {}
            reg = str(d.get("region") or sett.get("region") or "USA").strip().upper()
            sig = (
                reg,
                round(safe_float(d.get("sharpe"), 0.0), 2),
                round(safe_float(d.get("fitness"), 0.0), 2),
                round(safe_float(d.get("turnover"), 0.0), 4),
            )
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            out.append(r)
        return out

    def flush_daily_candidates(self, day_str: str | None = None, max_daily_submissions: int | None = None) -> list[dict[str, Any]]:
        """Submit pending candidates up to the remaining daily quota.
        P37: Defaults to reverse order ('worst_first': fitness ASC, sharpe ASC, score ASC)
        and enforces defense-in-depth Consultant Reserve protection (Sharpe >= 1.50 or Fitness >= 1.20).
        """
        if not is_auto_submit_enabled():
            logger.info("flush_daily_candidates skipped: BRAIN_AUTO_SUBMIT_ENABLED=false (submission frozen).")
            return []
        from datetime import datetime, timezone
        day = day_str or self._today_taipei()
        self._last_flush_debug = {"day": day, "stage": "INIT"}
        from worldquant_brain.pre_submission_gate import (
            resolve_effective_daily_submission_cap,
            resolve_effective_power_pool_daily_quota,
        )
        limit = resolve_effective_daily_submission_cap(max_daily_submissions)
        _pp_daily_cap = resolve_effective_power_pool_daily_quota() if is_consultant_mode_enabled() else 0
        _server_reg_exhausted = self._is_server_quota_exhausted(day)
        _server_pp_exhausted = self._is_server_pp_quota_exhausted(day)
        _p595_bd_init = self.get_daily_submission_breakdown(day_str=day) if hasattr(self, "get_daily_submission_breakdown") else {}
        _p173_already_today = safe_int(_p595_bd_init.get("regular_combined"), self.get_daily_submission_count(day))
        _pp_today_init = safe_int(_p595_bd_init.get("power_pool_pure"), 0)
        if is_consultant_mode_enabled():
            _p173_elite_base = max(1, int(os.getenv("BRAIN_ELITE_DAILY_BASE", "1") or "1"))
            _p173_elite_max = min(limit, max(_p173_elite_base, int(os.getenv("BRAIN_ELITE_DAILY_MAX", "4") or "4")))
            reg_remaining = 0 if _server_reg_exhausted else max(0, _p173_elite_max - _p173_already_today)
            pp_remaining = 0 if _server_pp_exhausted else max(0, _pp_daily_cap - _pp_today_init)
            remaining = reg_remaining + pp_remaining
        else:
            _p173_elite_base = limit
            _p173_elite_max = limit
            reg_remaining = 0 if _server_reg_exhausted else max(0, limit - _p173_already_today)
            pp_remaining = 0
            remaining = reg_remaining
        if _server_reg_exhausted and pp_remaining == 0:
            self._last_flush_debug = {"day": day, "stage": "SERVER_QUOTA_EXHAUSTED", "limit": limit, "pp_today": _pp_today_init, "pp_cap": _pp_daily_cap}
            return []
        if remaining == 0:
            self._last_flush_debug = {
                "day": day,
                "stage": "REMAINING_ZERO",
                "already_today": _p173_already_today,
                "limit": limit,
                "elite_max": _p173_elite_max,
                "pp_today": _pp_today_init,
                "pp_cap": _pp_daily_cap,
            }
            return []
        db_p = self._quota_db()
        if not os.path.exists(db_p):
            self._last_flush_debug = {"day": day, "stage": "NO_QUOTA_DB"}
            return []
        order_mode = self._submit_order_mode()
        order_sql = "ORDER BY p.fitness ASC, p.sharpe ASC, p.score ASC" if order_mode == "worst_first" else "ORDER BY p.score DESC, p.sharpe DESC"
        _min_submit_gap = max(
            0.0,
            safe_float(
                os.getenv("BRAIN_MIN_SUBMIT_INTERVAL_SEC", "0" if os.getenv("PYTEST_CURRENT_TEST") else "180"),
                0.0,
            ),
        )
        with managed_connection(db_p, timeout=20.0, immediate_write=True, max_retries=6, row_factory=sqlite3.Row) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
            )
            ensure_schema_from_ddl(conn, "CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            self._ensure_daily_submission_pool_columns(conn)
            if _min_submit_gap > 0.0:
                _last_sub_row = conn.execute(
                    "SELECT created_at FROM brain_daily_submissions WHERE submitted_date = ? AND COALESCE(UPPER(submission_type), 'REGULAR') != 'SUPERALPHA' ORDER BY created_at DESC LIMIT 1",
                    (day,),
                ).fetchone()
                if _last_sub_row and _last_sub_row[0]:
                    try:
                        _raw_ls = str(_last_sub_row[0]).strip()
                        if _raw_ls.endswith("Z"):
                            _raw_ls = _raw_ls[:-1] + "+00:00"
                        _ls_dt = datetime.fromisoformat(_raw_ls)
                        if _ls_dt.tzinfo is None:
                            _ls_dt = _ls_dt.replace(tzinfo=timezone.utc)
                        _elapsed_sub = (datetime.now(timezone.utc) - _ls_dt.astimezone(timezone.utc)).total_seconds()
                        if 0.0 <= _elapsed_sub < _min_submit_gap:
                            _wait_rem = round(_min_submit_gap - _elapsed_sub, 1)
                            self._last_flush_debug = {
                                "day": day,
                                "stage": "SUBMIT_PACING_COOLDOWN",
                                "wait_sec": _wait_rem,
                                "min_interval_sec": _min_submit_gap,
                                "already_today": _p173_already_today,
                                "limit": limit,
                            }
                            return []
                    except Exception as _pace_exc:
                        logger.debug("Submit spacing parse skipped: %s", _pace_exc)
            self._ensure_qualified_archive_table(conn)
            _has_cc_tbl = bool(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='brain_alpha_corr_cache'").fetchone()
            )
            _cc_guard_sql = (
                "AND alpha_id NOT IN ("
                "SELECT alpha_id FROM brain_alpha_corr_cache "
                "WHERE ABS(COALESCE(prod_corr, 0.0)) >= 0.70 OR ABS(COALESCE(local_self_corr, 0.0)) >= 0.70"
                ")"
                if _has_cc_tbl
                else ""
            )
            if is_consultant_mode_enabled():
                conn.execute(
                    """
                    UPDATE brain_candidate_pool
                    SET status = 'LOW_VF_STANDBY'
                    WHERE status = 'PENDING'
                      AND (COALESCE(sharpe, 0.0) < 1.58 OR COALESCE(fitness, 0.0) < 1.00)
                      AND datetime(created_at) < datetime('now', '-2 days')
                    """
                )
            if _has_cc_tbl:
                conn.execute(
                    """
                    UPDATE brain_candidate_pool
                    SET status = 'FAILED_CORR'
                    WHERE status = 'LOW_VF_STANDBY'
                      AND sharpe >= 1.58
                      AND fitness >= 1.00
                      AND alpha_id IN (
                          SELECT alpha_id FROM brain_alpha_corr_cache
                          WHERE ABS(COALESCE(prod_corr, 0.0)) >= 0.70 OR ABS(COALESCE(local_self_corr, 0.0)) >= 0.70
                      )
                    """
                )
            if is_consultant_mode_enabled():
                from worldquant_brain.consultant_rules import (
                    classify_alpha_submission_track as _cls_trk_fl_p593,
                    get_delay_submission_thresholds as _get_dly_thr_fl_p593,
                )
                _lv_rows = conn.execute(
                    f"""
                    SELECT p.alpha_id, p.expression, p.sharpe, p.fitness, p.turnover, p.margin, q.settings_json
                    FROM brain_candidate_pool p
                    LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id
                    WHERE p.status = 'LOW_VF_STANDBY'
                      AND p.turnover BETWEEN 0.01 AND 0.70
                      AND datetime(p.created_at) >= datetime('now', '-25 days')
                      AND p.alpha_id NOT IN (SELECT alpha_id FROM brain_daily_submissions)
                      {_cc_guard_sql.replace('alpha_id', 'p.alpha_id')}
                    """
                ).fetchall()
                _repromote_ids: list[str] = []
                for _lv_r in _lv_rows:
                    _lv_sett: dict[str, Any] = {}
                    try:
                        _lv_sett = json.loads(_lv_r[6]) if _lv_r[6] else {}
                    except (TypeError, ValueError):
                        _lv_sett = {}
                    _lv_reg = str(_lv_sett.get("region") or "USA").strip().upper()
                    _lv_dly = int(_lv_sett.get("delay") if _lv_sett.get("delay") is not None else 1)
                    _lv_req_sh, _lv_req_ft = _get_dly_thr_fl_p593(_lv_reg, _lv_dly)
                    _lv_sh = safe_float(_lv_r[2], 0.0)
                    _lv_ft = safe_float(_lv_r[3], 0.0)
                    if _lv_sh >= _lv_req_sh and _lv_ft >= _lv_req_ft:
                        _repromote_ids.append(str(_lv_r[0]))
                if _repromote_ids:
                    _ph_rp = ",".join("?" for _ in _repromote_ids)
                    conn.execute(
                        f"UPDATE brain_candidate_pool SET status = 'PENDING', candidate_date = ? WHERE alpha_id IN ({_ph_rp})",
                        (day, *_repromote_ids),
                    )
                _arch_rows = conn.execute(
                    """
                    SELECT q.alpha_id, q.expression, COALESCE(q.sharpe, 0.0), COALESCE(q.fitness, 0.0),
                           COALESCE(q.turnover, 0.0), COALESCE(q.margin, 0.0),
                           COALESCE(q.archived_at, datetime('now')), q.settings_json
                    FROM qualified_alpha_archive q
                    WHERE UPPER(COALESCE(q.submit_status, '')) IN ('ARCHIVED', 'CONSULTANT_RESERVE', 'CHECK_REVIEW', 'PENDING')
                      AND UPPER(COALESCE(q.settings_json, '')) NOT LIKE '%QUICK%'
                      AND UPPER(COALESCE(q.settings_json, '')) NOT LIKE '%STAGE1%'
                      AND COALESCE(q.turnover, 1.0) BETWEEN 0.01 AND 0.70
                      AND datetime(COALESCE(q.archived_at, datetime('now'))) >= datetime('now', '-6 days')
                      AND q.alpha_id NOT IN (SELECT alpha_id FROM brain_daily_submissions)
                    """
                ).fetchall()
                for _ar_p593 in _arch_rows:
                    _ar_sett: dict[str, Any] = {}
                    try:
                        _ar_sett = json.loads(_ar_p593[7]) if _ar_p593[7] else {}
                    except (TypeError, ValueError):
                        _ar_sett = {}
                    _ar_reg = str(_ar_sett.get("region") or "USA").strip().upper()
                    _ar_dly = int(_ar_sett.get("delay") if _ar_sett.get("delay") is not None else 1)
                    _ar_req_sh, _ar_req_ft = _get_dly_thr_fl_p593(_ar_reg, _ar_dly)
                    _ar_sh = safe_float(_ar_p593[2], 0.0)
                    _ar_ft = safe_float(_ar_p593[3], 0.0)
                    _ar_ok = _ar_sh >= _ar_req_sh and _ar_ft >= _ar_req_ft
                    if _ar_ok:
                        conn.execute(
                            "INSERT OR IGNORE INTO brain_candidate_pool "
                            "(alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)",
                            (
                                str(_ar_p593[0]),
                                str(_ar_p593[1] or ""),
                                _ar_sh,
                                _ar_ft,
                                safe_float(_ar_p593[4], 0.0),
                                safe_float(_ar_p593[5], 0.0),
                                _ar_ft * 1.5 + _ar_sh,
                                day,
                                str(_ar_p593[6]),
                            ),
                        )
            else:
                conn.execute(
                    f"""
                    UPDATE brain_candidate_pool
                    SET status = 'PENDING', candidate_date = ?
                    WHERE status = 'LOW_VF_STANDBY'
                      AND sharpe >= 1.58
                      AND fitness >= 1.00
                      AND turnover BETWEEN 0.01 AND 0.70
                      AND datetime(created_at) >= datetime('now', '-25 days')
                      AND alpha_id NOT IN (SELECT alpha_id FROM brain_daily_submissions)
                      {_cc_guard_sql}
                    """,
                    (day,),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO brain_candidate_pool
                        (alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at)
                    SELECT q.alpha_id, q.expression, COALESCE(q.sharpe, 0.0), COALESCE(q.fitness, 0.0),
                           COALESCE(q.turnover, 0.0), COALESCE(q.margin, 0.0),
                           (COALESCE(q.fitness, 0.0) * 1.5 + COALESCE(q.sharpe, 0.0)),
                           ?, 'PENDING', COALESCE(q.archived_at, datetime('now'))
                    FROM qualified_alpha_archive q
                    WHERE UPPER(COALESCE(q.submit_status, '')) IN ('ARCHIVED', 'CONSULTANT_RESERVE', 'CHECK_REVIEW', 'PENDING')
                      AND UPPER(COALESCE(q.settings_json, '')) NOT LIKE '%QUICK%'
                      AND UPPER(COALESCE(q.settings_json, '')) NOT LIKE '%STAGE1%'
                      AND COALESCE(q.sharpe, 0.0) >= 1.58
                      AND COALESCE(q.fitness, 0.0) >= 1.00
                      AND COALESCE(q.turnover, 1.0) BETWEEN 0.01 AND 0.70
                      AND datetime(COALESCE(q.archived_at, datetime('now'))) >= datetime('now', '-6 days')
                      AND q.alpha_id NOT IN (SELECT alpha_id FROM brain_daily_submissions)
                    """,
                    (day,),
                )
            conn.execute(
                "UPDATE brain_candidate_pool SET candidate_date = ? "
                "WHERE status IN ('PENDING', 'CONSULTANT_RESERVE') "
                "AND candidate_date > ? "
                "AND datetime(created_at) <= datetime('now', '+5 minutes')",
                (day, day),
            )
            all_pending = conn.execute(
                f"SELECT p.alpha_id, p.expression, p.score, p.sharpe, p.fitness, p.turnover, p.margin, "
                f"p.status, q.source, q.settings_json, q.sub_universe_sharpe "
                f"FROM brain_candidate_pool p "
                f"LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id "
                + (
                    f"WHERE p.candidate_date <= ? AND p.status IN ('PENDING', 'CONSULTANT_RESERVE') {order_sql}"
                    if is_consultant_mode_enabled()
                    else f"WHERE p.candidate_date <= ? AND p.status = 'PENDING' {order_sql}"
                ),
                (day,),
            ).fetchall()
            _ref_rows: list[tuple[str, str, float, float, str]] = []
            for rr in conn.execute(
                "SELECT alpha_id, expression, sharpe, score, status FROM brain_candidate_pool "
                "WHERE UPPER(status) IN ('PENDING', 'SUBMITTED', 'CONSULTANT_RESERVE')"
            ).fetchall():
                _ref_rows.append((str(rr[0]), str(rr[1] or ""), float(rr[2] or 0.0), float(rr[3] or 0.0), str(rr[4] or "").upper()))
            _seen_ref_ids = {x[0] for x in _ref_rows}
            for ar in conn.execute(
                "SELECT alpha_id, expression, sharpe, submit_status FROM qualified_alpha_archive"
            ).fetchall():
                _a_id = str(ar[0])
                if _a_id not in _seen_ref_ids:
                    _ref_rows.append((_a_id, str(ar[1] or ""), float(ar[2] or 0.0), 0.0, str(ar[3] or "").upper()))
                    _seen_ref_ids.add(_a_id)
            from worldquant_brain.alpha_miner import extract_expression_skeleton
            rows = list(all_pending)

        _slot2_min_buffer = max(
            0,
            safe_int(
                os.getenv("BRAIN_SLOT2_MIN_BUFFER", "0" if os.getenv("PYTEST_CURRENT_TEST") else "2"),
                2,
            ),
        )
        if is_consultant_mode_enabled() and _slot2_min_buffer > 0:
            _row_elite_ids = {
                str(r["alpha_id"])
                for r in rows
                if safe_float(r["sharpe"], 0.0) >= 1.80 and safe_float(r["fitness"], 0.0) >= 1.20
            }
            _archive_elite_ids: set[str] = set()
            try:
                _cb = open_managed_connection(db_p, timeout=5.0)
                try:
                    for _ar_row in _cb.execute(
                        "SELECT alpha_id FROM qualified_alpha_archive "
                        "WHERE UPPER(COALESCE(submit_status,'')) = 'CONSULTANT_RESERVE' "
                        "AND COALESCE(sharpe, 0.0) >= 1.80 AND COALESCE(fitness, 0.0) >= 1.20 "
                        "AND alpha_id NOT IN (SELECT alpha_id FROM brain_daily_submissions)"
                    ).fetchall():
                        _archive_elite_ids.add(str(_ar_row[0]))
                finally:
                    _cb.close()
            except Exception as _ab_exc:
                logger.debug("Slot2 reserve buffer query skipped: %s", _ab_exc)
            _elite_buf_cnt = len(_row_elite_ids | _archive_elite_ids)
            if _elite_buf_cnt < _slot2_min_buffer:
                _p173_elite_max = min(_p173_elite_max, _p173_elite_base)
                reg_remaining = 0 if _server_reg_exhausted else max(0, _p173_elite_max - _p173_already_today)
                remaining = reg_remaining + pp_remaining
                if remaining == 0:
                    self._last_flush_debug = {
                        "day": day,
                        "stage": "SLOT2_BUFFER_REMAINING_ZERO",
                        "already_today": _p173_already_today,
                        "elite_buf_cnt": _elite_buf_cnt,
                        "slot2_min_buffer": _slot2_min_buffer,
                        "pp_remaining": pp_remaining,
                    }
                    return []

        _bronze_reserve_sweep = (not is_consultant_mode_enabled()) and (order_mode == "worst_first")
        eligible_rows = []
        for row in rows:
            _aid = str(row["alpha_id"])
            _expr = str(row["expression"] or "")
            _sh = safe_float(row["sharpe"], 0.0)
            _fit = safe_float(row["fitness"], 0.0)
            _to = safe_float(row["turnover"], 0.0)
            _mg = safe_float(row["margin"], 0.0)
            if _bronze_reserve_sweep and self._is_consultant_reserve(_sh, _fit):
                self.archive_qualified_alpha(
                    _aid, _expr, _sh, _fit, _to, _mg,
                    submit_status="CONSULTANT_RESERVE", source="FLUSH_RESERVE_SWEEP",
                )
                try:
                    c_res = open_managed_connection(db_p, timeout=10.0)
                    c_res.execute("UPDATE brain_candidate_pool SET status = 'CONSULTANT_RESERVE' WHERE alpha_id = ?", (_aid,))
                    c_res.commit()
                    c_res.close()
                except Exception as _res_exc:
                    logger.debug("Could not move %s to CONSULTANT_RESERVE: %s", _aid, _res_exc)
                logger.info(
                    "[CONSULTANT_RESERVE_BLOCKED_SUBMIT] Protected Alpha %s (Sharpe=%.2f, Fitness=%.2f) from Bronze submit",
                    _aid, _sh, _fit,
                )
            else:
                eligible_rows.append(row)

        if eligible_rows:
            eligible_rows = self.dedup_candidates_by_metric_signature(eligible_rows)
        def _run_reserve_backfill_p594() -> list[dict[str, Any]]:
            promoted_out: list[dict[str, Any]] = []
            try:
                from worldquant_brain.consultant_rules import get_delay_submission_thresholds as _get_bf_thr
                _c_bf = open_managed_connection(db_p, timeout=10.0, row_factory=sqlite3.Row)
                try:
                    _c_bf.execute("PRAGMA busy_timeout=10000")
                    _bf_tables = {
                        str(r[0]) for r in _c_bf.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    }
                    _has_cc = "brain_alpha_corr_cache" in _bf_tables
                    _cc_join = "LEFT JOIN brain_alpha_corr_cache c ON p.alpha_id = c.alpha_id" if _has_cc else ""
                    _cc_sel = (
                        ", c.prod_corr AS prod_correlation, c.local_self_corr AS local_self_correlation, c.power_pool_corr AS power_pool_correlation"
                        if _has_cc
                        else ", NULL AS prod_correlation, NULL AS local_self_correlation, NULL AS power_pool_correlation"
                    )
                    _cc_filter = (
                        "AND COALESCE(ABS(c.prod_corr), 0.0) < 0.68 "
                        "AND COALESCE(ABS(c.local_self_corr), 0.0) < 0.68 "
                        if _has_cc
                        else ""
                    )
                    _pcp_cols = {
                        str(r[1]).lower()
                        for r in _c_bf.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()
                        if len(r) > 1
                    }
                    _self_corr_clause = "AND COALESCE(ABS(p.self_correlation), 0.0) < 0.68 " if "self_correlation" in _pcp_cols else ""
                    _bf_rows = _c_bf.execute(
                        f"""
                        SELECT p.alpha_id, p.sharpe, p.fitness, p.turnover, p.margin, p.score,
                               COALESCE(p.expression, '') AS expression,
                               COALESCE(q.settings_json, '') AS settings_json,
                               COALESCE(q.source, 'P594_BACKFILL') AS source,
                               q.sub_universe_sharpe
                               {_cc_sel}
                        FROM brain_candidate_pool p
                        LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id
                        {_cc_join}
                        WHERE p.status IN ('CONSULTANT_RESERVE', 'THEME_STANDBY')
                          AND COALESCE(p.sharpe, 0.0) >= 1.58
                          AND COALESCE(p.fitness, 0.0) >= 1.0
                          AND COALESCE(p.turnover, 0.0) BETWEEN 0.01 AND 0.70
                          {_self_corr_clause}
                          AND LOWER(COALESCE(p.expression, '')) NOT LIKE '%fnd110_%'
                          AND LOWER(COALESCE(p.expression, '')) NOT LIKE '%fundamental110%'
                          {_cc_filter}
                          AND p.alpha_id NOT IN (SELECT alpha_id FROM brain_daily_submissions)
                        ORDER BY p.sharpe DESC, p.fitness DESC
                        LIMIT 40
                        """
                    ).fetchall()
                    for _br in _bf_rows:
                        _b_aid = str(_br["alpha_id"] or "")
                        _b_sh = safe_float(_br["sharpe"], 0.0)
                        _b_fit = safe_float(_br["fitness"], 0.0)
                        _b_sett = parse_settings_json(_br["settings_json"])
                        _b_reg = str(_b_sett.get("region") or "USA").strip().upper()
                        _b_dly = safe_int(_b_sett.get("delay"), 1)
                        _req_sh_bf, _req_fit_bf = _get_bf_thr(_b_reg, _b_dly)
                        if _b_sh < _req_sh_bf or _b_fit < _req_fit_bf:
                            continue
                        if _b_aid:
                            _c_bf.execute(
                                "UPDATE brain_candidate_pool SET status = 'PENDING', candidate_date = ? WHERE alpha_id = ? AND status IN ('CONSULTANT_RESERVE', 'THEME_STANDBY')",
                                (day, _b_aid),
                            )
                            _d_br = dict(_br)
                            _d_br["settings"] = _b_sett
                            _d_br["region"] = _b_reg
                            _d_br["delay"] = _b_dly
                            _d_br["status"] = "PENDING"
                            _d_br["_p221_tier"] = 1
                            promoted_out.append(_d_br)
                            if len(promoted_out) >= 2:
                                break
                    if promoted_out:
                        _c_bf.commit()
                        logger.info("[P591_RESERVE_BACKFILL][P594] Promoted %d delay/corr-verified standby elite(s) -> PENDING & active flush for EST day %s", len(promoted_out), day)
                finally:
                    _c_bf.close()
            except Exception as _bf_exc:
                logger.warning("P594 reserve backfill failed: %s", _bf_exc)
            return promoted_out

        def _run_pp_pure_backfill_p595(pp_slots: int) -> list[dict[str, Any]]:
            promoted_pp: list[dict[str, Any]] = []
            if pp_slots <= 0 or (not is_consultant_mode_enabled()):
                return promoted_pp
            import time as _t_ppbf
            _ppbf_delays = (0.3, 0.8, 1.5)
            for _ppbf_attempt in range(len(_ppbf_delays) + 1):
                try:
                    from worldquant_brain.consultant_rules import classify_alpha_submission_track as _cls_pp_bf
                    _c_pp = open_managed_connection(db_p, timeout=10.0, row_factory=sqlite3.Row)
                    try:
                        _c_pp.execute("PRAGMA busy_timeout=10000")
                        _pp_tables = {str(r[0]) for r in _c_pp.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                        _has_cc = "brain_alpha_corr_cache" in _pp_tables
                        _cc_join = "LEFT JOIN brain_alpha_corr_cache c ON p.alpha_id = c.alpha_id" if _has_cc else ""
                        _cc_sel = (
                            ", c.prod_corr AS prod_correlation, c.local_self_corr AS local_self_correlation, c.power_pool_corr AS power_pool_correlation"
                            if _has_cc
                            else ", NULL AS prod_correlation, NULL AS local_self_correlation, NULL AS power_pool_correlation"
                        )
                        _pp_filter = "AND (c.power_pool_corr IS NULL OR ABS(c.power_pool_corr) < 0.50) " if _has_cc else ""
                        _pp_rows = _c_pp.execute(
                            f"""
                            SELECT p.alpha_id, p.sharpe, p.fitness, p.turnover, p.margin, p.score,
                                   COALESCE(p.expression, '') AS expression,
                                   COALESCE(q.settings_json, '') AS settings_json,
                                   COALESCE(q.source, 'P595_PP_BACKFILL') AS source,
                                   q.sub_universe_sharpe
                                   {_cc_sel}
                            FROM brain_candidate_pool p
                            LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id
                            {_cc_join}
                            WHERE p.status IN ('THEME_STANDBY', 'LOW_VF_STANDBY', 'CONSULTANT_RESERVE')
                              AND COALESCE(p.sharpe, 0.0) >= 1.25
                              AND COALESCE(p.fitness, 0.0) >= 0.50
                              AND COALESCE(p.turnover, 0.0) BETWEEN 0.01 AND 0.70
                              AND LOWER(COALESCE(p.expression, '')) NOT LIKE '%fnd110_%'
                              AND LOWER(COALESCE(p.expression, '')) NOT LIKE '%fundamental110%'
                              {_pp_filter}
                              AND p.alpha_id NOT IN (SELECT alpha_id FROM brain_daily_submissions)
                            ORDER BY p.created_at DESC, p.fitness DESC, p.sharpe DESC
                            LIMIT 120
                            """
                        ).fetchall()
                        _ranked_pp: list[tuple[tuple[int, int, float, float], dict[str, Any]]] = []
                        for _pr in _pp_rows:
                            _p_aid = str(_pr["alpha_id"] or "")
                            _p_expr = str(_pr["expression"] or "")
                            _p_sh = safe_float(_pr["sharpe"], 0.0)
                            _p_fit = safe_float(_pr["fitness"], 0.0)
                            _p_to = safe_float(_pr["turnover"], 0.0)
                            _p_sett = parse_settings_json(_pr["settings_json"])
                            _p_reg = str(_p_sett.get("region") or "USA").strip().upper()
                            _p_dly = safe_int(_p_sett.get("delay"), 1)
                            if _p_reg == "USA" and _p_dly == 0 and ("fnd110_" in _p_expr.lower() or "fundamental110" in _p_expr.lower()):
                                continue
                            _p_ppc = _pr["power_pool_correlation"]
                            _trk_p = _cls_pp_bf(
                                _p_expr,
                                sharpe=_p_sh,
                                fitness=_p_fit,
                                turnover=_p_to,
                                margin=_pr["margin"],
                                region=_p_reg,
                                delay=_p_dly,
                                self_correlation=_pr["local_self_correlation"],
                                prod_correlation=_pr["prod_correlation"],
                                power_pool_correlation=_p_ppc,
                            )
                            if str(_trk_p.get("track") or "") != "POWER_POOL_PURE":
                                continue
                            _eur_boost = 1 if (_p_reg == "EUR" and _p_dly == 1) else 0
                            _ppc_ok = 1 if (_p_ppc is not None and abs(safe_float(_p_ppc, 1.0)) < 0.50) else 0
                            _d_pr = dict(_pr)
                            _d_pr["settings"] = _p_sett
                            _d_pr["region"] = _p_reg
                            _d_pr["delay"] = _p_dly
                            _d_pr["status"] = "PENDING"
                            _d_pr["_p210_active_pp_pure"] = True
                            _d_pr["_p221_tier"] = 1
                            _ranked_pp.append(((_eur_boost, _ppc_ok, _p_fit, _p_sh), _d_pr))
                        _ranked_pp.sort(key=lambda t: t[0], reverse=True)
                        _cap_pp_bf = max(2, int(pp_slots) * 2)
                        _cand_pp_batch = _ranked_pp[:_cap_pp_bf]
                        for _k_pp, _d_pr in _cand_pp_batch:
                            _c_pp.execute(
                                "UPDATE brain_candidate_pool SET status = 'PENDING', candidate_date = ? WHERE alpha_id = ? AND status IN ('THEME_STANDBY', 'LOW_VF_STANDBY', 'CONSULTANT_RESERVE')",
                                (day, str(_d_pr["alpha_id"])),
                            )
                            promoted_pp.append(_d_pr)
                        if promoted_pp:
                            _c_pp.commit()
                            logger.info("[P595_PP_PURE_BACKFILL] Promoted %d PP-Pure candidate(s) (EUR-first) -> PENDING for EST day %s (pp_slots=%d)", len(promoted_pp), day, pp_slots)
                    finally:
                        _c_pp.close()
                    return promoted_pp
                except sqlite3.OperationalError as _ppbf_oe:
                    promoted_pp.clear()
                    if "locked" in str(_ppbf_oe).lower() and _ppbf_attempt < len(_ppbf_delays):
                        _t_ppbf.sleep(_ppbf_delays[_ppbf_attempt])
                        continue
                    logger.warning("P595 PP pure backfill failed: %s", _ppbf_oe)
                    return promoted_pp
                except Exception as _ppbf_exc:
                    promoted_pp.clear()
                    logger.warning("P595 PP pure backfill failed: %s", _ppbf_exc)
                    return promoted_pp
            return promoted_pp

        if not eligible_rows and is_consultant_mode_enabled():
            if reg_remaining > 0:
                _bf_direct = _run_reserve_backfill_p594()
                if _bf_direct:
                    eligible_rows = list(_bf_direct)
            if pp_remaining > 0:
                _pp_bf_direct = _run_pp_pure_backfill_p595(pp_remaining)
                if _pp_bf_direct:
                    _seen_eids = {str(x["alpha_id"]) for x in eligible_rows}
                    eligible_rows.extend([x for x in _pp_bf_direct if str(x["alpha_id"]) not in _seen_eids])

        if order_mode == "cluster_ladder" and eligible_rows:
            try:
                from worldquant_brain.consultant_rules import order_candidates_cluster_ladder
                _as_dicts: list[dict[str, Any]] = []
                for r in eligible_rows:
                    d = dict(r)
                    if "settings" not in d:
                        d["settings"] = parse_settings_json(d.get("settings_json"))
                    _as_dicts.append(d)
                from worldquant_brain.consultant_rules import LIVE_Q4_2026_PYRAMID_MULTIPLIERS
                _live_pyr_map: dict[tuple[str, int, str], float] = dict(LIVE_Q4_2026_PYRAMID_MULTIPLIERS)
                if not getattr(self, "offline_mode", True) and hasattr(self, "fetch_pyramid_live_state"):
                    try:
                        _ps = self.fetch_pyramid_live_state(timeout=10.0)
                        _mults = _ps.get("multipliers") if isinstance(_ps, dict) else []
                        if isinstance(_mults, dict):
                            _mults = _mults.get("pyramids") or _mults.get("results") or []
                        for _pm_item in (_mults or []):
                            if isinstance(_pm_item, dict):
                                _pr = str(_pm_item.get("region") or "USA").strip().upper()
                                _pd = safe_int(_pm_item.get("delay"), 1)
                                _pc_raw = _pm_item.get("category")
                                _pc = str(_pc_raw.get("id") if isinstance(_pc_raw, dict) else (_pc_raw or "other")).strip().lower()
                                _mv = safe_float(_pm_item.get("multiplier"), 1.0)
                                if _mv > 0.0:
                                    _live_pyr_map[(_pr, _pd, _pc)] = _mv
                    except Exception as _pyr_exc:
                        logger.debug("P114 live pyramid fetch skipped: %s", _pyr_exc)
                _corr_cache = self._load_alpha_corr_cache_map(Path(db_p), [str(x.get("alpha_id") or "") for x in _as_dicts]) if hasattr(self, "_load_alpha_corr_cache_map") else {}
                _enriched_dicts: list[dict[str, Any]] = []
                _p329_pre_ge70: list[str] = []
                for _d in _as_dicts:
                    _aid_d = str(_d.get("alpha_id") or "")
                    _cc = _corr_cache.get(_aid_d) or {}
                    if _cc.get("prod_corr") is not None:
                        _d["prod_correlation"] = _cc["prod_corr"]
                        try:
                            _pc_abs = abs(float(_cc["prod_corr"]))
                        except (TypeError, ValueError):
                            _pc_abs = 0.0
                        if math.isfinite(_pc_abs) and _pc_abs >= 0.68:
                            if _aid_d:
                                _p329_pre_ge70.append(_aid_d)
                            continue
                    if _cc.get("power_pool_corr") is not None:
                        _d["power_pool_correlation"] = _cc["power_pool_corr"]
                    if _cc.get("local_self_corr") is not None:
                        _d["local_self_correlation"] = _cc["local_self_corr"]
                        try:
                            _sc_abs = abs(float(_cc["local_self_corr"]))
                        except (TypeError, ValueError):
                            _sc_abs = 0.0
                        if math.isfinite(_sc_abs) and _sc_abs >= 0.68:
                            if _aid_d:
                                _p329_pre_ge70.append(_aid_d)
                            continue
                    _enriched_dicts.append(_d)
                if _p329_pre_ge70:
                    try:
                        _c_p329_pre = open_managed_connection(db_p, timeout=10.0)
                        try:
                            for _aid_pre in _p329_pre_ge70:
                                _c_p329_pre.execute(
                                    "UPDATE brain_candidate_pool SET status = 'FAILED_CORR' WHERE alpha_id = ? AND status = 'PENDING'",
                                    (_aid_pre,),
                                )
                            _c_p329_pre.commit()
                            logger.info("[P329_PRE_CORR_PARK] Parked %d cached >=0.70 corr alphas -> FAILED_CORR", len(_p329_pre_ge70))
                        finally:
                            _c_p329_pre.close()
                    except Exception as _p329_exc:
                        logger.debug("[P329_PRE_CORR_PARK] skipped: %s", _p329_exc)
                if is_consultant_mode_enabled():
                    from worldquant_brain.consultant_rules import ACTIVE_POWER_POOL_THEMES as _P210_PP_THEMES
                    from worldquant_brain.consultant_rules import classify_alpha_submission_track as _p210_classify_track
                    from worldquant_brain.pipeline_v2.submission_gate import (
                        classify_and_gate_submission as _p619_gate_sub,
                        load_failed_corr_fingerprints as _p619_load_corr_fps,
                        load_failed_expr_hashes as _p619_load_fail_hashes,
                    )
                    _p619_corr_fps = _p619_load_corr_fps(db_p, limit=900)
                    _p619_fail_hashes = _p619_load_fail_hashes(db_p, limit=2000)
                    _p210_themes = set(_P210_PP_THEMES)
                    for _tok in (os.getenv("BRAIN_EXTRA_POWER_POOL_THEMES", "") or "").split(","):
                        _tok = _tok.strip()
                        if ":" in _tok:
                            _tr, _td = _tok.split(":", 1)
                            if _tr.strip():
                                _p210_themes.add((_tr.strip().upper(), safe_int(_td.strip(), 1)))
                    _p214_min_fit = safe_float(os.getenv("BRAIN_ELITE_MIN_FITNESS", "1.20"), 1.20)
                    _p214_max_sc = safe_float(os.getenv("BRAIN_ELITE_MAX_SELF_CORR", "0.50"), 0.50)
                    _p214_max_pc = safe_float(os.getenv("BRAIN_ELITE_MAX_PROD_CORR", "0.55"), 0.55)
                    _p221_fallback_fit = safe_float(os.getenv("BRAIN_CONSULTANT_FALLBACK_FITNESS", "1.00"), 1.00)
                    _p221_fallback_corr = safe_float(os.getenv("BRAIN_CONSULTANT_FALLBACK_MAX_CORR", "0.68"), 0.68)
                    _p214_pp_min_sh = safe_float(os.getenv("BRAIN_PP_ELITE_MIN_SHARPE", "1.25"), 1.25)
                    _p214_pp_max_sc = safe_float(os.getenv("BRAIN_PP_ELITE_MAX_SELF_CORR", "0.50"), 0.50)
                    _viable_dicts = []
                    _p221_park_corr: list[str] = []
                    _p221_park_reserve: list[str] = []
                    _p320_drop_counts: dict[str, int] = {
                        "corr_ge_70": 0,
                        "corr_68_70": 0,
                        "low_sharpe": 0,
                        "chn_low_sharpe": 0,
                        "low_fitness": 0,
                        "low_metric_floor": 0,
                    }
                    for _d in _enriched_dicts:
                        _aid_p = str(_d.get("alpha_id") or "")
                        _sett_d = _d.get("settings") if isinstance(_d.get("settings"), dict) else {}
                        _reg_d = str(_d.get("region") or _sett_d.get("region") or "USA").strip().upper()
                        _dly_d = safe_int(_d.get("delay") if _d.get("delay") is not None else _sett_d.get("delay"), 1)
                        _p619_dec = _p619_gate_sub(
                            _d,
                            failed_corr_fingerprints=_p619_corr_fps,
                            failed_expr_hashes=_p619_fail_hashes,
                        )
                        if (not _p619_dec.allowed) and _p619_dec.reroute_to_pmr and _p619_dec.reason in (
                            "OLD_SIMULATION_BLOCKED",
                            "PRE_SUBMIT_CORR_AST_CROWDED",
                            "PRE_SUBMIT_CORR_PROXY_HIGH",
                        ):
                            _p320_drop_counts["corr_ge_70"] += 1
                            if _aid_p:
                                try:
                                    _c_pmr = open_managed_connection(db_p, timeout=5.0)
                                    try:
                                        _c_pmr.execute(
                                            "UPDATE brain_candidate_pool SET status = 'NEEDS_REPAIR' WHERE alpha_id = ? AND status = 'PENDING'",
                                            (_aid_p,),
                                        )
                                        _c_pmr.commit()
                                    finally:
                                        _c_pmr.close()
                                except Exception as _pmr_exc:
                                    logger.debug("P619 PMR reroute skipped for %s: %s", _aid_p, _pmr_exc)
                            continue
                        _sh_d = safe_float(_d.get("sharpe"), 0.0)
                        _fit_d = safe_float(_d.get("fitness"), 0.0)
                        _to_d = safe_float(_d.get("turnover"), 0.0)
                        _pc_d = _d.get("prod_correlation")
                        _sc_d = _d.get("self_correlation") if _d.get("self_correlation") is not None else _d.get("local_self_correlation")
                        _ppc_d = _d.get("power_pool_correlation") if _d.get("power_pool_correlation") is not None else _sc_d
                        _pc_abs = abs(safe_float(_pc_d, 0.0)) if _pc_d is not None else None
                        _sc_abs = abs(safe_float(_sc_d, 0.0)) if _sc_d is not None else None
                        if (_pc_abs is not None and _pc_abs >= 0.70) or (_sc_abs is not None and _sc_abs >= 0.70):
                            _p320_drop_counts["corr_ge_70"] += 1
                            if _aid_p:
                                _p221_park_corr.append(_aid_p)
                            continue
                        if meets_regular_metric_floor(
                            _sh_d,
                            _fit_d,
                            max(0.01, _to_d),
                            region=_reg_d,
                            delay=_dly_d,
                            consultant_mode=True,
                            min_fitness=_p221_fallback_fit,
                        ) or (_reg_d != "CHN" and _dly_d != 0 and _sh_d >= 1.58 and _fit_d >= _p221_fallback_fit):
                            _tier_a_ok = (
                                _fit_d >= _p214_min_fit
                                and (_pc_abs is None or _pc_abs < _p214_max_pc)
                                and (_sc_abs is None or _sc_abs < _p214_max_sc)
                            )
                            _tier_b_ok = (
                                (_pc_abs is None or _pc_abs < _p221_fallback_corr)
                                and (_sc_abs is None or _sc_abs < _p221_fallback_corr)
                            )
                            if _tier_a_ok:
                                _d["_p221_tier"] = 0
                                _viable_dicts.append(_d)
                                continue
                            if _tier_b_ok:
                                _d["_p221_tier"] = 1
                                _viable_dicts.append(_d)
                                continue
                            _p320_drop_counts["corr_68_70"] += 1
                            if _aid_p:
                                _p221_park_corr.append(_aid_p)
                            continue
                        if _reg_d == "CHN" and _sh_d < 2.08:
                            _p320_drop_counts["chn_low_sharpe"] += 1
                        elif _sh_d < 1.58:
                            _p320_drop_counts["low_sharpe"] += 1
                        elif _fit_d < _p221_fallback_fit:
                            _p320_drop_counts["low_fitness"] += 1
                        else:
                            _p320_drop_counts["low_metric_floor"] += 1
                        _admitted_pp = False
                        if (
                            (_reg_d, _dly_d) in _p210_themes
                            and _sh_d >= _p214_pp_min_sh
                            and _fit_d >= 0.50
                            and (0.01 <= _to_d <= 0.70)
                            and (_ppc_d is None or abs(safe_float(_ppc_d, 0.0)) < _p214_pp_max_sc)
                        ):
                            _trk_d = _p210_classify_track(
                                str(_d.get("expression") or ""),
                                sharpe=_sh_d,
                                fitness=_fit_d,
                                turnover=_to_d,
                                margin=_d.get("margin"),
                                region=_reg_d,
                                delay=_dly_d,
                                self_correlation=_sc_d,
                                prod_correlation=_pc_d,
                                power_pool_correlation=_ppc_d,
                            )
                            if str(_trk_d.get("track") or "") == "POWER_POOL_PURE":
                                _d["_p210_active_pp_pure"] = True
                                _d["_p221_tier"] = 0
                                _viable_dicts.append(_d)
                                _admitted_pp = True
                        from worldquant_brain.consultant_rules import get_delay_submission_thresholds as _get_dly_thr_p591
                        _req_sh_p591, _req_fit_p591 = _get_dly_thr_p591(_reg_d, _dly_d)
                        if (not _admitted_pp) and _aid_p and (_fit_d < max(_p221_fallback_fit, _req_fit_p591) or _sh_d < _req_sh_p591):
                            _p221_park_reserve.append(_aid_p)
                    if _p221_park_corr or _p221_park_reserve:
                        try:
                            _c_p221 = open_managed_connection(db_p, timeout=5.0)
                            try:
                                for _pid in _p221_park_corr:
                                    _c_p221.execute(
                                        "UPDATE brain_candidate_pool SET status = 'FAILED_CORR' WHERE alpha_id = ? AND status = 'PENDING'",
                                        (_pid,),
                                    )
                                for _rid in _p221_park_reserve:
                                    _c_p221.execute(
                                        "UPDATE brain_candidate_pool SET status = 'LOW_VF_STANDBY' WHERE alpha_id = ? AND status IN ('PENDING', 'CONSULTANT_RESERVE')",
                                        (_rid,),
                                    )
                                _c_p221.commit()
                                logger.info(
                                    "[P334_PENDING_HYGIENE] Parked %d hard-corr (>=0.70) -> FAILED_CORR, %d sub-1.00 non-PP -> LOW_VF_STANDBY",
                                    len(_p221_park_corr),
                                    len(_p221_park_reserve),
                                )
                            finally:
                                _c_p221.close()
                        except Exception as _p221_exc:
                            logger.debug("P221 pending hygiene update skipped: %s", _p221_exc)
                else:
                    _viable_dicts = [
                        d for d in _enriched_dicts
                        if safe_float(d.get("fitness"), 0.0) >= 0.50 or safe_float(d.get("sharpe"), 0.0) >= 1.25
                    ]
                _pyr_counts: dict[tuple[str, int, str], int] = {}
                _reg_counts: dict[tuple[str, int], int] = {}
                _reg_total_counts: dict[str, int] = {}
                _today_submitted_regions: set[str] = set()
                try:
                    _cs = open_managed_connection(db_p, timeout=3.0)
                    try:
                        for _pr, _pd, _pc, _pday in _cs.execute(
                            "SELECT UPPER(COALESCE(region,'USA')), COALESCE(delay,1), LOWER(COALESCE(pyramid_category,'')), COALESCE(submitted_date,'') FROM brain_daily_submissions"
                        ).fetchall():
                            _pr_u = str(_pr)
                            _k_rd = (_pr_u, int(_pd))
                            _reg_counts[_k_rd] = _reg_counts.get(_k_rd, 0) + 1
                            _reg_total_counts[_pr_u] = _reg_total_counts.get(_pr_u, 0) + 1
                            if str(_pday) == str(day):
                                _today_submitted_regions.add(_pr_u)
                            if _pc:
                                _pyr_counts[(_pr_u, int(_pd), str(_pc))] = _pyr_counts.get((_pr_u, int(_pd), str(_pc)), 0) + 1
                    finally:
                        _cs.close()
                except Exception as _pyr_exc:
                    logger.debug("Pyramid counts preload skipped: %s", _pyr_exc)
                _p296_tel_snap: dict[str, Any] = {}
                _p296_tel_bonus_fn = None
                _p310_eff_fn = None
                _p310_interleave_fn = None
                try:
                    from worldquant_brain.account_telemetry import (
                        compute_marginal_efficacy_priority as _p310_eff_fn,
                        compute_telemetry_submission_bonus as _p296_tel_bonus_fn,
                        interleave_candidates_by_region as _p310_interleave_fn,
                        load_cached_brain_account_telemetry,
                    )
                    _p296_tel_snap = load_cached_brain_account_telemetry()
                except Exception:
                    _p296_tel_snap = {}
                    _p296_tel_bonus_fn = None
                    _p310_eff_fn = None
                    _p310_interleave_fn = None

                def _pre_shortlist_key(x: dict[str, Any]) -> tuple[int, int, float]:
                    _xsett = x.get("settings") if isinstance(x.get("settings"), dict) else {}
                    _xr = str(x.get("region") or _xsett.get("region") or "").strip().upper()
                    _xd = safe_int(x.get("delay") if x.get("delay") is not None else _xsett.get("delay"), 1)
                    _xcat = _infer_submission_category(x)
                    _xmg_raw = safe_float(x.get("margin"), 0.0)
                    _xmg_bps = (_xmg_raw * 10000.0) if abs(_xmg_raw) < 0.5 else _xmg_raw
                    _xbase = safe_float(x.get("fitness"), 0.0) * 1.5 + safe_float(x.get("sharpe"), 0.0)
                    _pyr_have = _pyr_counts.get((_xr, _xd, _xcat), 0) if _xcat else 0
                    if _pyr_have == 2:
                        _xbase += 0.60
                    elif _pyr_have == 1:
                        _xbase += 0.30
                    if _xr in ("EUR", "GBR", "IND", "ASI", "GLB", "USA") and _reg_counts.get((_xr, _xd), 0) < 10:
                        _xbase += 0.25
                    if callable(_p296_tel_bonus_fn):
                        _p296_sb = _p296_tel_bonus_fn(
                            region=_xr,
                            delay=_xd,
                            category=_xcat,
                            telemetry=_p296_tel_snap,
                            live_pyr_map=_live_pyr_map,
                            reg_submitted_count=_reg_counts.get((_xr, _xd), 0),
                            bw5_active=("2026-12-08" <= day <= "2026-12-22"),
                        )
                        _xbase += float(_p296_sb.get("shortlist_bonus", 0.0) or 0.0)
                    if callable(_p310_eff_fn):
                        _p310_sb = _p310_eff_fn(
                            region=_xr,
                            delay=_xd,
                            category=_xcat,
                            sharpe=safe_float(x.get("sharpe"), 0.0),
                            fitness=safe_float(x.get("fitness"), 0.0),
                            turnover=safe_float(x.get("turnover"), 0.25),
                            margin=_xmg_raw,
                            pyr_submitted_count=_pyr_have,
                            reg_submitted_count=_reg_total_counts.get(_xr, 0),
                            today_regions=_today_submitted_regions,
                            live_pyr_mult=safe_float(_live_pyr_map.get((_xr, _xd, _xcat)), 1.0),
                        )
                        _xbase += float(_p310_sb.get("shortlist_bonus", 0.0) or 0.0)
                    _tier_prio = 1 if int(x.get("_p221_tier", 0) or 0) == 0 else 0
                    _bw5_now = "2026-12-08" <= day <= "2026-12-22"
                    _pyr_gap_hit = bool(_p296_sb.get("pyramid_gap_hit")) if callable(_p296_tel_bonus_fn) else False
                    if day <= "2027-01-03" and _xr == "EUR" and _xd == 1 and _reg_counts.get(("EUR", 1), 0) < 10:
                        return (5, _tier_prio, _xbase)
                    if _xr == "USA" and _xd == 0 and _pyr_gap_hit:
                        return (4, _tier_prio, _xbase)
                    if _xr == "USA" and _xd == 0 and _xcat in ("pv", "fundamental"):
                        return (4, _tier_prio, _xbase)
                    if _bw5_now and _xr == "CHN":
                        return (3 if _xmg_bps >= 20.0 else 2, _tier_prio, _xbase)
                    if _bw5_now and _xr == "ASI" and _xmg_bps >= 16.0:
                        return (3, _tier_prio, _xbase)
                    if x.get("_p210_active_pp_pure"):
                        return (2, _tier_prio, _xbase)
                    if _pyr_gap_hit:
                        return (2, _tier_prio, _xbase)
                    if _xr in ("CHN", "KOR", "TWN", "HKG"):
                        return (1, _tier_prio, _xbase)
                    return (0, _tier_prio, _xbase)

                if _viable_dicts == [] and reg_remaining > 0 and is_consultant_mode_enabled():
                    _bf_inmem = _run_reserve_backfill_p594()
                    if _bf_inmem:
                        _viable_dicts.extend(_bf_inmem)
                if pp_remaining > 0 and is_consultant_mode_enabled():
                    _pp_in_v = sum(1 for _vd in _viable_dicts if bool(_vd.get("_p210_active_pp_pure")))
                    if _pp_in_v < pp_remaining:
                        _pp_bf_inmem = _run_pp_pure_backfill_p595(pp_remaining - _pp_in_v)
                        if _pp_bf_inmem:
                            _seen_vids = {str(_vd.get("alpha_id") or "") for _vd in _viable_dicts}
                            _viable_dicts.extend([_x for _x in _pp_bf_inmem if str(_x.get("alpha_id") or "") not in _seen_vids])
                _viable_dicts.sort(key=_pre_shortlist_key, reverse=True)
                _shortlist_cap = max(4, min(8, int(max_daily_submissions or 2) * 3))
                if hasattr(self, "check_local_active_self_correlation"):
                    _p523_lsc_blocked: set[str] = set()
                    for _d in _viable_dicts[:_shortlist_cap]:
                        _aid_d = str(_d.get("alpha_id") or "")
                        if _aid_d and _d.get("local_self_correlation") is None:
                            try:
                                time.sleep(0.35)
                                _sett_lsc = _d.get("settings") if isinstance(_d.get("settings"), dict) else {}
                                _reg_d = str(_d.get("region") or _sett_lsc.get("region") or "USA").strip().upper()
                                _dly_d = safe_int(_d.get("delay") if _d.get("delay") is not None else _sett_lsc.get("delay"), 1)
                                try:
                                    _lsc = self.check_local_active_self_correlation(_aid_d, region=_reg_d, delay=_dly_d, threshold=0.70)
                                except TypeError:
                                    _lsc = self.check_local_active_self_correlation(_aid_d, region=_reg_d, threshold=0.70)
                                if isinstance(_lsc, dict) and _lsc.get("checked", True) and _lsc.get("max_corr") is not None:
                                    _mc_val = float(_lsc["max_corr"])
                                    _d["local_self_correlation"] = _mc_val
                                    if hasattr(self, "_upsert_alpha_corr_cache"):
                                        self._upsert_alpha_corr_cache(Path(db_p), _aid_d, local_self_corr=_mc_val)
                                    if bool(_lsc.get("blocked")) or abs(_mc_val) >= 0.70:
                                        _p523_lsc_blocked.add(_aid_d)
                            except Exception as _lsc_exc:
                                logger.debug("check_local_active_self_correlation skipped for %s: %s", _aid_d, _lsc_exc)
                    if _p523_lsc_blocked:
                        _viable_dicts = [
                            _d for _d in _viable_dicts
                            if str(_d.get("alpha_id") or "") not in _p523_lsc_blocked
                        ]
                        try:
                            with managed_connection(db_p, timeout=10.0) as _c_lsc_blk:
                                for _aid_blk in _p523_lsc_blocked:
                                    _c_lsc_blk.execute(
                                        "UPDATE brain_candidate_pool SET status = 'FAILED_CORR' WHERE alpha_id = ? AND status = 'PENDING'",
                                        (_aid_blk,),
                                    )
                                _c_lsc_blk.commit()
                            logger.info("[P523_LSC_SHORTLIST_BLOCK] Parked %d shortlist >=0.70 local self-corr alphas -> FAILED_CORR", len(_p523_lsc_blocked))
                        except Exception as _lsc_blk_exc:
                            logger.debug("[P523_LSC_SHORTLIST_BLOCK] park skipped: %s", _lsc_blk_exc)
                _ordered = order_candidates_cluster_ladder(
                    _viable_dicts,
                    skeleton_fn=extract_expression_skeleton,
                    sharpe_step_ratio=1.10,
                    require_value_factor=False,
                    interleave_families=True,
                    live_pyramid_multipliers=(_live_pyr_map or None),
                    prioritize_value_factor=True,
                    telemetry=(_p296_tel_snap or None),
                )
                if _ordered:
                    try:
                        from worldquant_brain.consultant_rules import (
                            classify_alpha_submission_track,
                            is_cac_2026_active,
                            score_cac_2026_ac_priority,
                        )
                        _cac_live = is_cac_2026_active()
                        _chn_submitted = 0
                        if _cac_live:
                            try:
                                _c_chn = open_managed_connection(db_p, timeout=5.0)
                                try:
                                    _chn_submitted = safe_int(
                                        _c_chn.execute(
                                            "SELECT COUNT(*) FROM brain_daily_submissions WHERE UPPER(COALESCE(region,'')) = 'CHN' AND submitted_date >= '2026-12-07'"
                                        ).fetchone()[0],
                                        0,
                                    )
                                finally:
                                    _c_chn.close()
                            except Exception:
                                _chn_submitted = 0

                        _bw5_active = "2026-12-08" <= day <= "2026-12-22"
                        _asi_bw_submitted = 0
                        if _bw5_active:
                            try:
                                _c_asi = open_managed_connection(db_p, timeout=5.0)
                                try:
                                    _asi_bw_submitted = safe_int(
                                        _c_asi.execute(
                                            "SELECT COUNT(*) FROM brain_daily_submissions WHERE UPPER(COALESCE(region,'')) = 'ASI' AND submitted_date >= '2026-12-08'"
                                        ).fetchone()[0],
                                        0,
                                    )
                                finally:
                                    _c_asi.close()
                            except Exception:
                                _asi_bw_submitted = 0

                        _pp_pure_ok = True
                        _pp_pure_reason = ""
                        try:
                            if is_consultant_mode_enabled():
                                _pp_pure_ok, _pp_pure_reason = self._check_consultant_pool_quotas(
                                    submission_type="POWER_POOL_PURE",
                                    power_pool_scope="PURE",
                                    day_str=day,
                                )
                        except Exception:
                            _pp_pure_ok = True

                        def _track_tier_rank(item: dict[str, Any]) -> tuple[int, float]:
                            _sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
                            _reg = str(item.get("region") or _sett.get("region") or "USA").strip().upper()
                            _dly = safe_int(item.get("delay") if item.get("delay") is not None else _sett.get("delay"), 1)
                            _mg_raw = safe_float(item.get("margin"), 0.0)
                            _mg_bps = (_mg_raw * 10000.0) if abs(_mg_raw) < 0.5 else _mg_raw
                            _trk = classify_alpha_submission_track(
                                str(item.get("expression") or ""),
                                sharpe=safe_float(item.get("sharpe"), 0.0),
                                fitness=safe_float(item.get("fitness"), 0.0),
                                turnover=safe_float(item.get("turnover"), 0.0),
                                margin=item.get("margin"),
                                region=_reg,
                                delay=_dly,
                                self_correlation=item.get("self_correlation") or item.get("local_self_correlation"),
                                prod_correlation=item.get("prod_correlation"),
                                power_pool_correlation=item.get("power_pool_correlation"),
                            )
                            _tname = str(_trk.get("track") or "REGULAR")
                            if (not _pp_pure_ok) and _tname == "POWER_POOL_PURE":
                                _pp_ret_sc = abs(safe_float(item.get("returns"), 0.0)) * 2.0 + safe_float(item.get("sharpe"), 0.0)
                                return (9, -_pp_ret_sc)
                            _item_cat_l = _infer_submission_category(item)
                            _p296_tb = (
                                _p296_tel_bonus_fn(
                                    region=_reg,
                                    delay=_dly,
                                    category=_item_cat_l,
                                    telemetry=_p296_tel_snap,
                                    live_pyr_map=_live_pyr_map,
                                    reg_submitted_count=_reg_counts.get((_reg, _dly), 0),
                                    bw5_active=_bw5_active,
                                )
                                if callable(_p296_tel_bonus_fn)
                                else {}
                            )
                            if _reg == "USA" and _dly == 0 and (
                                bool(_p296_tb.get("pyramid_gap_hit"))
                                or _item_cat_l in ("pv", "fundamental")
                            ):
                                _usa_d0_sc = 100.0 + safe_float(item.get("fitness"), 0.0) * 10.0 + safe_float(item.get("sharpe"), 0.0)
                                return (-1, -_usa_d0_sc)
                            if _cac_live and _reg == "CHN":
                                _cac_sc = score_cac_2026_ac_priority({**item, "region": "CHN", "delay": _dly})
                                _bw_bonus = (50.0 + _mg_bps) if (_bw5_active and _mg_bps > 20.0) else 0.0
                                _non_pure_bonus = 5.0 if _tname != "POWER_POOL_PURE" else 0.0
                                if (_chn_submitted < 10 or _bw_bonus > 0.0) and (_cac_sc > 0.0 or _bw_bonus > 0.0):
                                    return (0, -(_cac_sc + _bw_bonus + _non_pure_bonus))
                            if _bw5_active and _asi_bw_submitted < 8 and _reg == "ASI" and _mg_bps > 16.0:
                                _asi_non_pure = 5.0 if _tname != "POWER_POOL_PURE" else 0.0
                                return (0, -(30.0 + _mg_bps + _asi_non_pure))
                            if (not _bw5_active) and _p296_tb.get("promote_tier0") and _tname != "POWER_POOL_PURE":
                                return (0, -(20.0 + float(_p296_tb.get("track_bonus", 0.0) or 0.0)))
                            if _tname in ("POWER_POOL_COMBINED", "REGULAR_ATOM", "REGULAR"):
                                _p310_cat = str(item.get("category") or item.get("pyramid_category") or "").strip().lower()
                                _p310_tb = (
                                    _p310_eff_fn(
                                        region=_reg,
                                        delay=_dly,
                                        category=_p310_cat,
                                        sharpe=safe_float(item.get("sharpe"), 0.0),
                                        fitness=safe_float(item.get("fitness"), 0.0),
                                        turnover=safe_float(item.get("turnover"), 0.25),
                                        margin=_mg_raw,
                                        pyr_submitted_count=_pyr_counts.get((_reg, _dly, _p310_cat), 0) if _p310_cat else 0,
                                        reg_submitted_count=_reg_total_counts.get(_reg, 0),
                                        today_regions=_today_submitted_regions,
                                        live_pyr_mult=safe_float(_live_pyr_map.get((_reg, _dly, _p310_cat)), 1.0),
                                    )
                                    if callable(_p310_eff_fn)
                                    else {}
                                )
                                if _p310_tb.get("slot2_efficacy_ok"):
                                    item["_p310_efficacy_slot2_ok"] = True
                                _p296_t1_adj = (
                                    float(_p296_tb.get("track_bonus", 0.0) or 0.0)
                                    + float(_p310_tb.get("track_bonus", 0.0) or 0.0)
                                    + (1.0 if _reg in ("KOR", "TWN", "HKG") else 0.0)
                                )
                                return (1, -_p296_t1_adj)
                            if _tname == "POWER_POOL_PURE":
                                _pp_ret_sc = abs(safe_float(item.get("returns"), 0.0)) * 2.0 + safe_float(item.get("sharpe"), 0.0)
                                return (2 if _trk.get("pp_theme_match") else 3, -_pp_ret_sc)
                            return (4, 0.0)

                        _ordered = sorted(_ordered, key=_track_tier_rank)
                        if callable(_p310_interleave_fn) and len(_ordered) > 1:
                            _tier_groups: dict[int, list[dict[str, Any]]] = {}
                            for _it in _ordered:
                                _tg = _track_tier_rank(_it)[0]
                                _tier_groups.setdefault(_tg, []).append(_it)
                            _rebuilt: list[dict[str, Any]] = []
                            for _tg_key in sorted(_tier_groups.keys()):
                                _rebuilt.extend(
                                    _p310_interleave_fn(
                                        _tier_groups[_tg_key],
                                        today_regions=_today_submitted_regions,
                                    )
                                )
                            _ordered = _rebuilt
                    except Exception as _trk_sort_exc:
                        logger.debug("Track/CAC prioritization skipped: %s", _trk_sort_exc)
                _hold_final, _hold_meta = _should_hold_expert_final_slot(_p296_tel_snap, _ordered)
                if _hold_final:
                    logger.info("[EXPERT_FINAL_SLOT_SOFT_HOLD] %s", _hold_meta)
                    self._last_flush_debug = {
                        "day": day,
                        "stage": "EXPERT_FINAL_SLOT_SOFT_HOLD",
                        **_hold_meta,
                    }
                    return []
                _p315_deferred_prefetch_rows = list(_ordered)
                eligible_rows = list(_ordered)
                if not _viable_dicts:
                    self._last_flush_debug = {
                        "day": day,
                        "stage": "VIABLE_EMPTY",
                        "sql_rows": len(rows),
                        "eligible_rows_pre": len(eligible_rows),
                        "enriched_rows": len(_enriched_dicts),
                        "drop_reasons": locals().get("_p320_drop_counts", {}),
                    }
            except Exception as _cl_exc:
                logger.warning("cluster_ladder ordering fallback triggered: %s", _cl_exc)
                _p318_fb = list(locals().get("_viable_dicts") or locals().get("_enriched_dicts") or [])
                eligible_rows = sorted(
                    _p318_fb,
                    key=lambda x: (safe_float(x.get("score"), 0.0), safe_float(x.get("sharpe"), 0.0)),
                    reverse=True,
                )
                self._last_flush_debug = {
                    "day": day,
                    "stage": "CLUSTER_LADDER_FALLBACK",
                    "error": f"{type(_cl_exc).__name__}:{str(_cl_exc)[:120]}",
                    "fallback_count": len(eligible_rows),
                }

        if order_mode == "worst_first" and len(eligible_rows) > 1:
            from worldquant_brain.alpha_novelty import fingerprint as _fp_fn, near_duplicate_score as _sim_fn

            skel_counts: dict[str, int] = {}
            ref_fps: list[tuple[str, Any, float, float, str]] = []
            for r_id, r_expr, r_sh, r_sc, r_st in _ref_rows:
                sk = extract_expression_skeleton(r_expr)
                if sk:
                    skel_counts[sk] = skel_counts.get(sk, 0) + 1
                try:
                    ref_fps.append((r_id, _fp_fn(r_expr), r_sh, r_sc, r_st))
                except Exception as _fp_exc:
                    logger.debug("Reference fingerprint parse skipped for %s: %s", r_id, _fp_exc)

            def _bronze_sort_key(row_item: Any) -> tuple[int, float, float, float]:
                aid_k = str(row_item["alpha_id"])
                expr_k = str(row_item["expression"] or "")
                fit_k = float(row_item["fitness"] or 0.0)
                sh_k = float(row_item["sharpe"] or 0.0)
                sc_k = float(row_item["score"] or 0.0)
                sk_k = extract_expression_skeleton(expr_k)
                dup_prio = 1 if (sk_k and skel_counts.get(sk_k, 0) >= 2) else 0
                if dup_prio == 0:
                    try:
                        fp_k = _fp_fn(expr_k)
                        for r_id, r_fp, r_sh, r_sc, r_st in ref_fps:
                            if r_id == aid_k:
                                continue
                            is_sub_or_higher = (r_st == "SUBMITTED") or (r_sh > sh_k) or (r_sc > sc_k)
                            if is_sub_or_higher and _sim_fn(fp_k, r_fp) >= 0.70:
                                dup_prio = 1
                                break
                    except Exception as _sim_exc:
                        logger.debug("Bronze duplicate similarity sort fallback for %s: %s", aid_k, _sim_exc)
                return (-dup_prio, fit_k, sh_k, sc_k)

            eligible_rows.sort(key=_bronze_sort_key)

        results: list[dict[str, Any]] = []
        submitted_count = 0
        submitted_skels: set[str] = set()
        failed_corr_skels: dict[str, float] = {}
        _blocked_pure_pp = False
        try:
            if is_consultant_mode_enabled():
                _pp_chk_ok, _ = self._check_consultant_pool_quotas(
                    submission_type="POWER_POOL_PURE",
                    power_pool_scope="PURE",
                    day_str=day,
                )
                _blocked_pure_pp = not _pp_chk_ok
        except Exception:
            _blocked_pure_pp = False
        _p171_attempts = 0
        _p171_max_attempts = max(12, int(os.getenv("BRAIN_MAX_SUBMIT_ATTEMPTS_PER_FLUSH", "15") or "15"))
        _p315_consec_transient = 0
        _p315_max_consec_transient = max(1, int(os.getenv("BRAIN_MAX_CONSEC_SUBMIT_TRANSIENT", "3") or "3"))
        _p315_blocked_reserve_4gate = False
        _p315_blocked_pyramids: set[tuple[str, int, str]] = set()
        _p315_hard_stop_status = ""
        _skip_reasons: dict[str, int] = {}

        def _inc_skip(rk: str) -> None:
            _skip_reasons[rk] = int(_skip_reasons.get(rk, 0)) + 1

        mutated = False
        reg_submitted = 0
        pp_submitted = 0
        _blocked_regular_today = _server_reg_exhausted or (reg_remaining <= 0)
        for row in eligible_rows:
            _loop_reg_open = (not _blocked_regular_today) and (reg_submitted < reg_remaining)
            _loop_pp_open = (not _blocked_pure_pp) and (pp_submitted < pp_remaining)
            if (not (_loop_reg_open or _loop_pp_open)) or _p171_attempts >= _p171_max_attempts:
                break
            _p315_r_status = str(row["status"] if hasattr(row, "keys") and "status" in row.keys() else (row.get("status") if isinstance(row, dict) else "")).strip().upper()
            _p315_r_source = str(row["source"] if hasattr(row, "keys") and "source" in row.keys() else (row.get("source") if isinstance(row, dict) else "")).strip().upper()
            _p315_r_is_res = (_p315_r_status == "CONSULTANT_RESERVE") or (_p315_r_source == "CONSULTANT_RESERVE_LADDER")
            if _p315_blocked_reserve_4gate and _p315_r_is_res:
                _inc_skip("BLOCKED_RESERVE_4GATE")
                continue
            _p315_r_sett = row.get("settings") if isinstance(row, dict) and isinstance(row.get("settings"), dict) else {}
            _p315_r_reg = str((row.get("region") if isinstance(row, dict) else "") or _p315_r_sett.get("region") or "USA").strip().upper() or "USA"
            _p315_r_dly = safe_int((row.get("delay") if isinstance(row, dict) and row.get("delay") is not None else _p315_r_sett.get("delay")), 1)
            _p315_r_cat = str((row.get("pyramid_category") if isinstance(row, dict) else "") or (row.get("category") if isinstance(row, dict) else "") or "").strip().lower()
            if _p315_r_cat and (_p315_r_reg, _p315_r_dly, _p315_r_cat) in _p315_blocked_pyramids:
                _inc_skip("BLOCKED_PYRAMID")
                continue
            aid = str(row["alpha_id"])
            expr = str(row["expression"] or "")
            sh_val = safe_float(row["sharpe"], 0.0)
            fit_val = safe_float(row["fitness"], 0.0)
            to_val = safe_float(row["turnover"], 0.0)
            mg_val = safe_float(row["margin"], 0.0)

            _row_is_pp_hint = bool(isinstance(row, dict) and row.get("_p210_active_pp_pure"))
            _row_sub_u = row.get("sub_universe_sharpe") if isinstance(row, dict) else (row["sub_universe_sharpe"] if hasattr(row, "keys") and "sub_universe_sharpe" in row.keys() else None)
            if _row_sub_u is not None and (not isinstance(_row_sub_u, bool)):
                _sub_u_f = safe_float(_row_sub_u, 999.0)
                if _sub_u_f < 0.0:
                    try:
                        _c_su = open_managed_connection(db_p, timeout=10.0)
                        try:
                            _c_su.execute("UPDATE brain_candidate_pool SET status = 'NEEDS_REPAIR' WHERE alpha_id = ?", (aid,))
                            _c_su.commit()
                        finally:
                            _c_su.close()
                    except Exception as _su_exc:
                        logger.debug("sub_universe_sharpe NEEDS_REPAIR update skipped for %s: %s", aid, _su_exc)
                    _inc_skip("LOW_SUB_UNIVERSE_SHARPE_PREFILTER")
                    continue
            _p116_sub_type = ""
            _p116_pp_scope = ""
            _is_this_pure_pp = False
            try:
                from worldquant_brain.consultant_rules import classify_alpha_submission_track
                _r_dict = dict(row) if not isinstance(row, dict) else row
                _r_sett = _r_dict.get("settings") if isinstance(_r_dict.get("settings"), dict) else {}
                _track = classify_alpha_submission_track(
                    str(_r_dict.get("expression") or ""),
                    sharpe=safe_float(_r_dict.get("sharpe"), 0.0),
                    fitness=safe_float(_r_dict.get("fitness"), 0.0),
                    turnover=safe_float(_r_dict.get("turnover"), 0.0),
                    margin=_r_dict.get("margin"),
                    region=str(_r_sett.get("region") or "USA"),
                    delay=safe_int(_r_sett.get("delay"), 1),
                    self_correlation=_r_dict.get("self_correlation") or _r_dict.get("local_self_correlation"),
                    prod_correlation=_r_dict.get("prod_correlation"),
                    power_pool_correlation=_r_dict.get("power_pool_correlation"),
                )
                if _track.get("track") in ("POWER_POOL_COMBINED", "POWER_POOL_PURE"):
                    _p116_sub_type = str(_track.get("submission_type") or "")
                    _p116_pp_scope = str(_track.get("power_pool_scope") or "")
                if _blocked_pure_pp and str(_track.get("track") or "") == "POWER_POOL_PURE":
                    _inc_skip("BLOCKED_PURE_PP")
                    continue
                _is_this_pure_pp = bool(is_consultant_mode_enabled() and str(_track.get("track") or "") == "POWER_POOL_PURE")
                if _is_this_pure_pp and pp_submitted >= pp_remaining:
                    _inc_skip("PP_DAILY_CAP_REACHED")
                    continue
                if (not _is_this_pure_pp) and (_blocked_regular_today or reg_submitted >= reg_remaining):
                    _inc_skip("REGULAR_DAILY_CAP_REACHED")
                    continue
            except Exception as _trk_exc:
                _is_this_pure_pp = False
                logger.debug("P116 track classification fallback: %s", _trk_exc)
            _loop_reg_open = (not _blocked_regular_today) and (reg_submitted < reg_remaining)
            if is_consultant_mode_enabled() and (not _is_this_pure_pp) and _loop_reg_open and (_p173_already_today + reg_submitted) >= _p173_elite_base:
                _p173_sett = row.get("settings") if isinstance(row, dict) and isinstance(row.get("settings"), dict) else {}
                _p173_reg = str(_p173_sett.get("region") or (row.get("region") if isinstance(row, dict) else "") or "USA").strip().upper()
                _p173_dly = safe_int(_p173_sett.get("delay") if _p173_sett.get("delay") is not None else (row.get("delay") if isinstance(row, dict) else 1), 1)
                _p173_mg_bps = (mg_val * 10000.0) if abs(mg_val) < 0.5 else mg_val
                _p173_quality_ok = (sh_val >= 1.80) and (fit_val >= 1.20) and (0.01 <= to_val <= 0.25)
                _p173_comp_gem = (_p173_reg == "CHN" and _p173_mg_bps >= 20.0) or (_p173_reg == "ASI" and _p173_mg_bps >= 16.0)
                _p173_blue_ocean = _p173_reg in ("CHN", "ASI", "JPN", "GLB", "EUR", "IND", "AMR", "GBR", "DEU")
                _p310_efficacy_slot2_ok = bool(isinstance(row, dict) and row.get("_p310_efficacy_slot2_ok"))
                _p394_usa_elite_slot2 = (_p173_reg == "USA") and _p173_quality_ok
                _p602_eur_osmo_slot2 = (day <= "2027-01-03") and (_p173_reg == "EUR") and (_p173_dly == 1) and (sh_val >= 1.25) and (fit_val >= 0.50)
                if not ((_p173_quality_ok and (_p173_comp_gem or _p173_blue_ocean)) or _p310_efficacy_slot2_ok or _p394_usa_elite_slot2 or _p602_eur_osmo_slot2):
                    _inc_skip("SLOT2_QUALITY_GATE")
                    continue

            if _bronze_reserve_sweep and self._is_consultant_reserve(sh_val, fit_val):
                self.archive_qualified_alpha(
                    aid, expr, sh_val, fit_val, to_val, mg_val,
                    submit_status="CONSULTANT_RESERVE", source="FLUSH_PROTECTED",
                )
                try:
                    c_res = open_managed_connection(db_p, timeout=10.0)
                    c_res.execute("UPDATE brain_candidate_pool SET status = 'CONSULTANT_RESERVE' WHERE alpha_id = ?", (aid,))
                    c_res.commit()
                    c_res.close()
                except Exception as _res_exc:
                    logger.debug("Could not move %s to CONSULTANT_RESERVE: %s", aid, _res_exc)
                logger.info(
                    "[CONSULTANT_RESERVE_BLOCKED_SUBMIT] Protected Alpha %s (Sharpe=%.2f, Fitness=%.2f) from Bronze submit",
                    aid, sh_val, fit_val,
                )
                _inc_skip("BRONZE_RESERVE_SWEEP")
                continue

            skel = extract_expression_skeleton(expr)
            if order_mode != "cluster_ladder" and skel in submitted_skels:
                _inc_skip("SUBMITTED_SKELETON_DUP")
                continue
            if skel and skel in failed_corr_skels:
                _failed_sh = safe_float(failed_corr_skels.get(skel), 0.0)
                if order_mode == "cluster_ladder" and _failed_sh > 0.0 and sh_val >= _failed_sh * 1.10:
                    pass
                elif order_mode == "cluster_ladder":
                    _inc_skip("FAILED_CORR_SKELETON")
                    continue
                else:
                    try:
                        self._record_submit_rejection_and_prune(aid, "FAILED_CORR", "SKELETON_SELF_CORR_CLONE")
                        mutated = True
                    except Exception as _skip_exc:
                        logger.debug("Could not mark clone FAILED_CORR for %s: %s", aid, _skip_exc)
                    _inc_skip("FAILED_CORR_SKELETON_PRUNED")
                    continue

            self.archive_qualified_alpha(aid, expr, sh_val, fit_val, to_val, mg_val, source="PRE_SUBMIT")

            _row_status = str(row["status"] if hasattr(row, "keys") and "status" in row.keys() else (row.get("status") if isinstance(row, dict) else "")).strip().upper()
            _row_source = str(row["source"] if hasattr(row, "keys") and "source" in row.keys() else (row.get("source") if isinstance(row, dict) else "")).strip().upper()
            _row_probes = row.get("overfit_probes") if isinstance(row, dict) else None
            _is_res_row = (
                (_row_source == "CONSULTANT_RESERVE_LADDER")
                or (
                    _row_status == "CONSULTANT_RESERVE"
                    and (not is_consultant_mode_enabled() or _row_probes is not None)
                )
            )
            if _p171_attempts > 0:
                time.sleep(1.0)
            _p171_attempts += 1
            res = self.submit_alpha(
                aid,
                max_daily_submissions=limit,
                enforce_checks=True,
                day_str=day,
                submission_type=_p116_sub_type,
                power_pool_scope=_p116_pp_scope,
                is_consultant_reserve=_is_res_row,
                overfit_probes=_row_probes,
                _bypass_regular_daily_cap=bool(_is_this_pure_pp and is_consultant_mode_enabled()),
            )
            results.append(res)
            status_val = str(res.get("status") or "")
            now_iso = datetime.now(timezone.utc).isoformat()
            if res.get("success"):
                _p315_consec_transient = 0
                submitted_count += 1
                if _is_this_pure_pp:
                    pp_submitted += 1
                else:
                    reg_submitted += 1
                submitted_skels.add(skel)
                mutated = True
                try:
                    c_ok = open_managed_connection(db_p, timeout=10.0)
                    c_ok.execute("UPDATE brain_candidate_pool SET status = 'SUBMITTED' WHERE alpha_id = ?", (aid,))
                    c_ok.execute(
                        "UPDATE qualified_alpha_archive SET submit_status = 'SUBMITTED', updated_at = ? WHERE alpha_id = ?",
                        (now_iso, aid),
                    )
                    c_ok.commit()
                    c_ok.close()
                except Exception as _ok_exc:
                    logger.debug("Could not mark candidate SUBMITTED for %s: %s", aid, _ok_exc)
                _more_slots = ((not _blocked_regular_today) and reg_submitted < reg_remaining) or ((not _blocked_pure_pp) and pp_submitted < pp_remaining)
                if _min_submit_gap > 0.0 and _more_slots:
                    if isinstance(getattr(self, "_last_flush_debug", None), dict):
                        self._last_flush_debug["paced_next_sec"] = _min_submit_gap
                    break
            elif status_val in ("DAILY_QUOTA_REACHED", "AUTH_FAILED", "OFFLINE"):
                _p315_hard_stop_status = status_val
                break
            elif status_val == "SUBMIT_TRANSIENT_ERROR":
                _p315_consec_transient += 1
                if _p315_consec_transient >= _p315_max_consec_transient:
                    _p315_hard_stop_status = status_val
                    break
                if not os.getenv("PYTEST_CURRENT_TEST"):
                    time.sleep(min(3.0 * _p315_consec_transient, 9.0))
                continue
            elif status_val == "CONSULTANT_POOL_QUOTA_BLOCKED":
                _p315_consec_transient = 0
                _p171_attempts = max(0, _p171_attempts - 1)
                _p315_qerr = str(res.get("error") or "").upper()
                if "POWER_POOL_PURE" in _p315_qerr:
                    _blocked_pure_pp = True
                if "RESERVE_4GATE_NOT_PASSED" in _p315_qerr:
                    _p315_blocked_reserve_4gate = True
                if "PYRAMID_CONCENTRATION_CAP_EXCEEDED" in _p315_qerr and _p315_r_cat:
                    _p315_blocked_pyramids.add((_p315_r_reg, _p315_r_dly, _p315_r_cat))
            elif status_val in ("NEEDS_FULL_SIMULATE", "OLD_SIMULATION") or "OLD_SIMULATION" in str(res.get("error") or "").upper() or "CLUSTER_TEST=ERROR" in str(res.get("error") or "").upper() or "BLOCKED_QUICK_SIM_ONLY" in str(res.get("error") or "").upper():
                mutated = True
                _p471_err_u = str(res.get("error") or "").upper()
                _p471_has_corr_fail = (
                    bool(res.get("corr_rejected"))
                    or ("PROD_CORRELATION" in _p471_err_u)
                    or ("SELF_CORRELATION" in _p471_err_u)
                    or ("CLUSTER_TEST=FAIL" in _p471_err_u)
                )
                if _p471_has_corr_fail:
                    if skel:
                        failed_corr_skels[skel] = max(safe_float(failed_corr_skels.get(skel), 0.0), sh_val)
                    if not getattr(self, "offline_mode", True) and hasattr(self, "cache_failed_corr_alpha_pnl"):
                        try:
                            self.cache_failed_corr_alpha_pnl(
                                aid,
                                region=_p315_r_reg,
                                delay=_p315_r_dly,
                                fail_kind="SELF_CORRELATION" if "SELF" in _p471_err_u else "PROD_CORRELATION",
                                expression=expr,
                            )
                        except Exception as _p471_pnl_exc:
                            logger.debug("[P471_OLD_SIM_CORR_SKIP] failed caching corr PnL for %s: %s", aid, _p471_pnl_exc)
                    logger.info("[P471_OLD_SIM_CORR_SKIP] Skipped auto-resim for expired %s due to concurrent correlation failure", aid)
                elif sh_val >= 1.58 and fit_val >= 1.00 and expr:
                    try:
                        from worldquant_brain.reserve_retest_engine import ReserveRetestEngine as _P394RRE
                        _P394RRE(db_p).seed_jobs(
                            [
                                {
                                    "alpha_id": str(aid),
                                    "expression": str(expr),
                                    "sharpe": float(sh_val),
                                    "fitness": float(fit_val),
                                    "turnover": float(safe_float(row.get("turnover") if isinstance(row, dict) else 0.0, 0.0)),
                                    "region": str(_p315_r_reg or "USA"),
                                    "settings": dict(_p315_r_sett) if isinstance(_p315_r_sett, dict) else {},
                                    "preserve_expression": True,
                                }
                            ],
                            max_full_retest=1,
                            max_port_sources=0,
                            max_ortho_pairs=0,
                        )
                        logger.info("[P394_OLD_SIM_AUTO_RESIM] Re-queued expired elite %s (Sharpe=%.2f) for fresh FULL sim", aid, sh_val)
                    except Exception as _p394_rre_exc:
                        logger.debug("[P394_OLD_SIM_AUTO_RESIM] requeue skipped for %s: %s", aid, _p394_rre_exc)
                try:
                    with managed_connection(db_p, timeout=10.0) as c_exp:
                        c_exp.execute("UPDATE brain_candidate_pool SET status = 'EXPIRED_LEGACY' WHERE alpha_id = ?", (aid,))
                        c_exp.execute("UPDATE qualified_alpha_archive SET submit_status = 'EXPIRED_LEGACY' WHERE alpha_id = ?", (aid,))
                except Exception as _exp_exc:
                    logger.debug("Could not retire stale candidate %s: %s", aid, _exp_exc)
            elif status_val in ("SUBMISSION_CHECK_FAILED", "SUBMIT_REJECTED"):
                err_txt = str(res.get("error") or "").upper()
                if "ALREADY_SUBMITTED" in err_txt or "ALREADY SUBMITTED" in err_txt:
                    mutated = True
                    try:
                        c_ok = open_managed_connection(db_p, timeout=10.0)
                        c_ok.execute("UPDATE brain_candidate_pool SET status = 'SUBMITTED' WHERE alpha_id = ?", (aid,))
                        c_ok.execute(
                            "UPDATE qualified_alpha_archive SET submit_status = 'SUBMITTED', updated_at = ? WHERE alpha_id = ?",
                            (now_iso, aid),
                        )
                        c_ok.commit()
                        c_ok.close()
                    except Exception as _as_exc:
                        logger.debug("Could not mark already-submitted candidate %s: %s", aid, _as_exc)
                    continue
                is_corr = (
                    bool(res.get("corr_rejected"))
                    or ("CORRELATION" in err_txt)
                    or ("PROD_CORR" in err_txt)
                    or ("SELF_CORR" in err_txt)
                    or ("POWER_POOL_CORR" in err_txt)
                    or ("CLUSTER_TEST=FAIL" in err_txt)
                )
                new_status = "FAILED_CORR" if is_corr else "FAILED_CHECKS"
                _err_low = str(res.get("error") or status_val or "").lower()
                _err_no_metric_limit = re.sub(r"\([^)]*\b(?:value|limit)\s*=[^)]*\)", "", _err_low)
                _quota_tokens = (
                    "regular_submission",
                    "power_pool_submission",
                    "daily_submission",
                    "submission_limit",
                    "daily limit",
                    "submission limit",
                    "monthly limit",
                    "rate limit",
                    "rate-limit",
                    "limit exceeded",
                    "limit reached",
                    "quota",
                    "maximum submission",
                    "maximum alpha",
                    "per day",
                    "per month",
                    "too many",
                    "biometric",
                    "persona",
                )
                _quota_or_bio = any(k in _err_no_metric_limit for k in _quota_tokens) or bool(
                    re.search(r"(?:http[_\s]*429|\b429\b)", _err_no_metric_limit)
                )
                if is_corr and (not _quota_or_bio) and skel:
                    failed_corr_skels[skel] = max(safe_float(failed_corr_skels.get(skel), 0.0), sh_val)
                if is_corr and (not _quota_or_bio) and not getattr(self, "offline_mode", True) and hasattr(self, "cache_failed_corr_alpha_pnl"):
                    try:
                        self.cache_failed_corr_alpha_pnl(
                            aid,
                            region=_p315_r_reg,
                            delay=_p315_r_dly,
                            fail_kind="SELF_CORRELATION" if "SELF" in err_txt else "PROD_CORRELATION",
                            expression=expr,
                        )
                    except Exception as _pnl_cache_exc:
                        logger.debug("Failed caching failed corr alpha PnL for %s: %s", aid, _pnl_cache_exc)
                try:
                    _is_per_alpha_transient = any(
                        k in _err_low
                        for k in ("unavailable", "fetch_error", "timeout", "http_5", "verify_", "needs_full_simulate", "non_json", "non_dict", "connection", "reset")
                    )
                    if _quota_or_bio or _is_per_alpha_transient:
                        res["retryable"] = True
                    else:
                        self._record_submit_rejection_and_prune(aid, new_status, str(res.get("error") or status_val))
                        mutated = True
                except Exception as _silent_exc:
                    logger.debug("worldquant_brain/submit_api.py suppressed exception: %s", _silent_exc)
                if _quota_or_bio:
                    if "power_pool_submission" in _err_no_metric_limit and ("regular_submission" not in _err_no_metric_limit):
                        try:
                            self._record_server_pp_quota_exhausted(day)
                            res["server_pp_quota_exhausted"] = True
                        except Exception as _pp_q_exc:
                            logger.debug("Failed persisting server power pool quota state: %s", _pp_q_exc)
                        _blocked_pure_pp = True
                        if (not _blocked_regular_today) and reg_submitted < reg_remaining:
                            continue
                    elif ("regular_submission" in _err_no_metric_limit) or (
                        "daily_submission" in _err_no_metric_limit
                        and "power_pool" not in _err_no_metric_limit
                        and not _is_this_pure_pp
                    ):
                        try:
                            self._record_server_quota_exhausted(day)
                            res["server_quota_exhausted"] = True
                            _blocked_regular_today = True
                        except Exception as _q_exc:
                            logger.debug("Failed persisting server quota state: %s", _q_exc)
                        if (not _blocked_pure_pp) and pp_submitted < pp_remaining:
                            continue
                    break
        _p593_sub_bd = self.get_daily_submission_breakdown(day_str=day)
        _p318_dbg = getattr(self, "_last_flush_debug", None)
        if not isinstance(_p318_dbg, dict) or _p318_dbg.get("stage") == "INIT":
            self._last_flush_debug = {
                "day": day,
                "stage": "DONE" if results else ("SQL_PENDING_EMPTY" if not rows else "NO_SUBMISSION_ATTEMPTED"),
                "sql_rows": len(rows),
                "eligible_count": len(eligible_rows),
                "attempted": _p171_attempts,
                "submitted": submitted_count,
                "remaining": remaining,
                "already_today": int(_p593_sub_bd.get("regular", _p173_already_today)),
                "power_pool_pure_today": int(_p593_sub_bd.get("power_pool_pure", 0)),
                "superalpha_today": int(_p593_sub_bd.get("superalpha", 0)),
                "total_submitted_today": int(_p593_sub_bd.get("total", 0)),
                "skip_reasons": dict(_skip_reasons),
            }
        else:
            _p318_dbg.update(
                {
                    "sql_rows": len(rows),
                    "eligible_count": len(eligible_rows),
                    "attempted": _p171_attempts,
                    "submitted": submitted_count,
                    "remaining": remaining,
                    "already_today": int(_p593_sub_bd.get("regular", _p173_already_today)),
                    "power_pool_pure_today": int(_p593_sub_bd.get("power_pool_pure", 0)),
                    "superalpha_today": int(_p593_sub_bd.get("superalpha", 0)),
                    "total_submitted_today": int(_p593_sub_bd.get("total", 0)),
                    "skip_reasons": dict(_skip_reasons),
                }
            )
        if mutated:
            self._sync_vault_exports()
        _p315_deferred_rows = locals().get("_p315_deferred_prefetch_rows") or []
        _p296_prefetch_on = (
            os.getenv("BRAIN_PREFETCH_PROD_CORR_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
            and not os.getenv("PYTEST_CURRENT_TEST")
        )
        if (
            _p296_prefetch_on
            and _p315_deferred_rows
            and submitted_count < remaining
            and _p315_hard_stop_status not in ("AUTH_FAILED", "OFFLINE", "DAILY_QUOTA_REACHED")
            and hasattr(self, "prefetch_top_candidates_prod_corr_async")
        ):
            _p296_prefetch_cap = max(2, min(10, int(os.getenv("BRAIN_PREFETCH_PROD_CORR_TOP_N", "6") or "6")))
            self.prefetch_top_candidates_prod_corr_async(_p315_deferred_rows, max_items=_p296_prefetch_cap)
        return results

    def fetch_self_correlation(
        self,
        alpha_id: str,
        max_polls: int = 5,
        _skip_verify: bool = False,
        is_power_pool: bool | None = None,
    ) -> dict[str, Any]:
        """Query /alphas/{alpha_id}/correlations/self (polling Retry-After & parsing records/max) and /alphas/{alpha_id}/check."""
        if self.offline_mode or not alpha_id:
            return {"checked": False, "passed": None, "self_correlation": None, "prod_correlation": None, "reason": "OFFLINE_OR_EMPTY"}
        if not self.is_authenticated and not self.authenticate():
            return {"checked": False, "passed": None, "self_correlation": None, "prod_correlation": None, "reason": "AUTH_FAILED"}
        self_corr = None
        prod_corr = None
        passed = True
        reasons: list[str] = []
        parsed_any_payload = False

        try:
            url_corr = f"{self.BASE_URL}/alphas/{alpha_id}/correlations/self"
            for _ in range(max(1, int(max_polls))):
                r_corr = self.session.get(url_corr, timeout=min(self.timeout, 15.0))
                retry_hdr = r_corr.headers.get("Retry-After") if hasattr(r_corr, "headers") and r_corr.headers else None
                if r_corr.status_code == 200 and getattr(r_corr, "content", None):
                    try:
                        cdata = r_corr.json() or {}
                    except Exception:
                        cdata = {}
                    if isinstance(cdata, dict):
                        val = cdata.get("max") if cdata.get("max") is not None else cdata.get("value")
                        if val is not None:
                            try:
                                self_corr = float(val)
                                parsed_any_payload = True
                            except (TypeError, ValueError) as _cv_exc:
                                logger.debug("Invalid self_correlation value %r: %s", val, _cv_exc)
                        elif isinstance(cdata.get("records"), list):
                            if cdata["records"]:
                                vals = []
                                for row in cdata["records"]:
                                    if isinstance(row, (list, tuple)) and len(row) >= 2:
                                        try:
                                            vals.append(float(row[1]))
                                        except (TypeError, ValueError) as _rv_exc:
                                            logger.debug("Invalid corr record tuple value %r: %s", row[1], _rv_exc)
                                    elif isinstance(row, dict) and row.get("correlation") is not None:
                                        try:
                                            vals.append(float(row["correlation"]))
                                        except (TypeError, ValueError) as _dv_exc:
                                            logger.debug("Invalid corr record dict value %r: %s", row.get("correlation"), _dv_exc)
                                if vals:
                                    self_corr = max(vals)
                                    parsed_any_payload = True
                            else:
                                parsed_any_payload = True
                        if self_corr is not None or not retry_hdr:
                            break
                if retry_hdr:
                    try:
                        time.sleep(min(float(retry_hdr), 3.0))
                    except Exception:
                        time.sleep(1.0)
                else:
                    break
        except Exception as _silent_exc:
            logger.debug("worldquant_brain/brain_client.py:L616 suppressed exception: %s", _silent_exc)

        try:
            url_chk = f"{self.BASE_URL}/alphas/{alpha_id}/check"
            for _ in range(max(1, int(max_polls))):
                r_chk = self.session.get(url_chk, timeout=min(self.timeout, 15.0))
                retry_hdr = r_chk.headers.get("Retry-After") if hasattr(r_chk, "headers") and r_chk.headers else None
                if r_chk.status_code == 200 and getattr(r_chk, "content", None):
                    try:
                        j = r_chk.json() or {}
                    except Exception:
                        j = {}
                    is_blk = j.get("is") if isinstance(j, dict) and isinstance(j.get("is"), dict) else j
                    checks = is_blk.get("checks") if isinstance(is_blk, dict) else None
                    if isinstance(checks, list):
                        for chk_item in checks:
                            if not isinstance(chk_item, dict):
                                continue
                            cname = str(chk_item.get("name") or "").upper()
                            cres = str(chk_item.get("result") or "").upper()
                            cval = chk_item.get("value")
                            if "SELF_CORRELATION" in cname and cval is not None and self_corr is None:
                                try:
                                    self_corr = float(cval)
                                    parsed_any_payload = True
                                except (TypeError, ValueError) as _sc_exc:
                                    logger.debug("Invalid SELF_CORRELATION check value %r: %s", cval, _sc_exc)
                            if "PROD_CORRELATION" in cname and cval is not None:
                                try:
                                    prod_corr = float(cval)
                                    parsed_any_payload = True
                                except (TypeError, ValueError) as _pc_exc:
                                    logger.debug("Invalid PROD_CORRELATION check value %r: %s", cval, _pc_exc)
                            if "CORRELATION" in cname and cres in ("PASS", "PASSED"):
                                parsed_any_payload = True
                            if "CORRELATION" in cname and cres in ("FAIL", "FAILED", "ERROR"):
                                parsed_any_payload = True
                                passed = False
                                reasons.append(f"{cname}={cres} (value={cval})")
                        if checks:
                            parsed_any_payload = True
                        break
                if retry_hdr:
                    try:
                        time.sleep(min(float(retry_hdr), 3.0))
                    except Exception:
                        time.sleep(1.0)
                else:
                    break
        except Exception as _silent_exc:
            logger.debug("worldquant_brain/brain_client.py:L657 suppressed exception: %s", _silent_exc)

        if not _skip_verify:
            chk = self.verify_alpha_for_submission(alpha_id, _skip_verify=True)
            for r in chk.get("reasons", []):
                if "CORRELATION" in str(r).upper() and str(r) not in reasons:
                    passed = False
                    reasons.append(str(r))

        if not parsed_any_payload and self_corr is None and prod_corr is None:
            return {
                "checked": False,
                "alpha_id": alpha_id,
                "passed": False,
                "self_correlation": None,
                "prod_correlation": None,
                "reasons": reasons or ["SELF_CORRELATION_UNAVAILABLE"],
            }

        _eff_pp_corr = getattr(self, "power_pool_mode", False) if is_power_pool is None else bool(is_power_pool)
        corr_limit = 0.50 if _eff_pp_corr else 0.70
        if self_corr is not None and self_corr >= corr_limit:
            passed = False
            msg = f"SELF_CORRELATION={self_corr:.4f} >= {corr_limit:.2f}"
            if msg not in reasons:
                reasons.append(msg)
        if prod_corr is not None and prod_corr >= 0.70:
            passed = False
            msg = f"PROD_CORRELATION={prod_corr:.4f} >= 0.70"
            if msg not in reasons:
                reasons.append(msg)
        return {
            "checked": True,
            "alpha_id": alpha_id,
            "passed": passed,
            "self_correlation": self_corr,
            "prod_correlation": prod_corr,
            "reasons": reasons,
        }

    def verify_alpha_for_submission(
        self,
        alpha_id: str,
        _skip_verify: bool = False,
        is_power_pool: bool = False,
    ) -> dict[str, Any]:
        """Verify official /alphas/{alpha_id} and /alphas/{alpha_id}/check IS-checks (0 FAILs) before calling /submit."""
        resp = None
        _p211_backoffs = (1.5, 3.0, 5.0, 8.0)
        _p315_reauth_tried = False
        for _p211_try in range(len(_p211_backoffs) + 1):
            _p315_auth_gen = int(getattr(self, "_auth_generation", 0) or 0)
            try:
                resp = self.session.get(f"{self.BASE_URL}/alphas/{alpha_id}", timeout=self.timeout)
            except Exception as e:
                if _p211_try < len(_p211_backoffs):
                    time.sleep(_p211_backoffs[_p211_try])
                    continue
                return {"passed": False, "status": "CHECK_FETCH_ERROR", "reasons": [mask_sensitive_data(str(e))]}
            _p211_sc = getattr(resp, "status_code", None)
            if _p211_sc == 401 and not _p315_reauth_tried:
                _p315_reauth_tried = True
                _reauth_ok = (
                    self.reauthenticate_if_stale(_p315_auth_gen)
                    if hasattr(self, "reauthenticate_if_stale")
                    else bool(self.authenticate())
                )
                if _reauth_ok:
                    continue
            _p211_retryable = (_p211_sc == 429) or (isinstance(_p211_sc, int) and _p211_sc >= 500)
            if _p211_retryable and _p211_try < len(_p211_backoffs):
                _ra_raw = resp.headers.get("Retry-After") if hasattr(resp, "headers") and resp.headers else None
                try:
                    _sleep_s = min(max(float(_ra_raw), 1.0), 15.0) if _ra_raw else _p211_backoffs[_p211_try]
                except Exception:
                    _sleep_s = _p211_backoffs[_p211_try]
                time.sleep(_sleep_s)
                continue
            break

        check_reasons: list[str] = []
        has_side_effect = getattr(getattr(self.session, "get", None), "side_effect", None) is not None

        if not isinstance(getattr(resp, "status_code", None), int) or resp.status_code != 200 or not getattr(resp, "content", None):
            _sc_err = getattr(resp, "status_code", None)
            _is_transient_http = (_sc_err is None) or (_sc_err in (401, 403, 408, 429)) or (isinstance(_sc_err, int) and _sc_err >= 500) or (_sc_err == 200 and not getattr(resp, "content", None))
            return {
                "passed": False,
                "status": "SUBMIT_TRANSIENT_ERROR" if _is_transient_http else "SUBMISSION_CHECK_FAILED",
                "retryable": bool(_is_transient_http),
                "reasons": check_reasons or [f"ALPHA_DETAIL_UNAVAILABLE_HTTP_{_sc_err if _sc_err is not None else 'ERR'}"],
            }

        try:
            data = resp.json()
        except Exception:
            return {
                "passed": False,
                "status": "SUBMISSION_CHECK_FAILED",
                "reasons": check_reasons or ["ALPHA_DETAIL_NON_JSON"],
            }

        if not isinstance(data, dict):
            return {
                "passed": False,
                "status": "SUBMISSION_CHECK_FAILED",
                "reasons": check_reasons or ["ALPHA_DETAIL_NON_DICT"],
            }

        if str(data.get("status") or "").strip().upper() in ("ACTIVE", "SUBMITTED"):
            return {
                "passed": False,
                "status": "SUBMISSION_CHECK_FAILED",
                "reasons": ["ALREADY_SUBMITTED=FAIL (status=" + str(data.get("status") or "") + ")"],
            }

        is_block = data.get("is") if isinstance(data.get("is"), dict) else data
        reasons: list[str] = []
        try:
            from worldquant_brain.pre_submission_gate import is_quick_simulation
            _quick_msg_hit = "quick simulate" in str(data.get("is", {})).lower()
            if is_quick_simulation(data) or _quick_msg_hit:
                if "BLOCKED_QUICK_SIM_ONLY" not in reasons:
                    reasons.append("BLOCKED_QUICK_SIM_ONLY")
        except Exception as _silent_exc:
            logger.debug("is_quick_simulation check failed: %s", _silent_exc)

        checks = is_block.get("checks") if isinstance(is_block, dict) else None
        has_pending_self_corr = False
        if isinstance(checks, list):
            failed_checks = []
            for chk in checks:
                if isinstance(chk, dict):
                    res_str = str(chk.get("result") or "").upper()
                    name_str = str(chk.get("name") or "UNKNOWN_CHECK")
                    if res_str in ("FAIL", "FAILED", "ERROR"):
                        _pp_exempt_is = ("LOW_FITNESS", "FITNESS", "CONCENTRATED_WEIGHT", "PROD_CORRELATION", "SELF_CORRELATION", "IS_LADDER_SHARPE", "IS_LADDER")
                        if is_power_pool and (name_str.upper() in _pp_exempt_is or (name_str.upper() == "LOW_SHARPE" and safe_float(chk.get("value"), 0.0) >= 1.0)):
                            continue
                        val_info = f" (value={chk.get('value')}, limit={chk.get('limit')})" if "value" in chk else ""
                        failed_checks.append(f"{name_str}={res_str}{val_info}")
                    elif name_str == "SELF_CORRELATION" and res_str == "PENDING":
                        has_pending_self_corr = True
            if failed_checks:
                reasons.append("Official IS-Check failed: " + ", ".join(failed_checks))

        _cached_local_sc: dict[tuple[str, int, float], dict[str, Any]] = {}
        if (not reasons or has_side_effect) and not _skip_verify:
            _pre_sc_sett = data.get("settings") if isinstance(data.get("settings"), dict) else {}
            _pre_sc_reg = str(_pre_sc_sett.get("region") or "USA").strip().upper() or "USA"
            _pre_sc_dly = safe_int(_pre_sc_sett.get("delay"), 1)
            if not has_side_effect and not self.offline_mode and hasattr(self, "check_local_active_self_correlation"):
                try:
                    _pre_sc_thr = 0.50 if is_power_pool else 0.70
                    try:
                        _pre_lsc = self.check_local_active_self_correlation(alpha_id, region=_pre_sc_reg, delay=_pre_sc_dly, threshold=_pre_sc_thr)
                    except TypeError:
                        _pre_lsc = self.check_local_active_self_correlation(alpha_id, region=_pre_sc_reg, threshold=_pre_sc_thr)
                    if isinstance(_pre_lsc, dict):
                        _cached_local_sc[(_pre_sc_reg, _pre_sc_dly, _pre_sc_thr)] = _pre_lsc
                    if isinstance(_pre_lsc, dict) and _pre_lsc.get("blocked"):
                        reasons.append(
                            f"LOCAL_ACTIVE_SELF_CORRELATION={_pre_lsc['max_corr']:.4f} >= {_pre_sc_thr:.2f} (vs {_pre_lsc['matched_alpha_id']})"
                        )
                except Exception as _pre_sc_exc:
                    logger.debug("pre-/check local self-corr skipped for %s: %s", alpha_id, _pre_sc_exc)
        if (not reasons or has_side_effect) and not _skip_verify:
            try:
                for _poll_chk in range(8):
                    r_chk = self.session.get(f"{self.BASE_URL}/alphas/{alpha_id}/check", timeout=min(self.timeout, 15.0))
                    retry_hdr = r_chk.headers.get("Retry-After") if hasattr(r_chk, "headers") and r_chk.headers else None
                    if isinstance(getattr(r_chk, "status_code", None), int) and r_chk.status_code == 200 and getattr(r_chk, "content", None):
                        cj = r_chk.json() or {}
                        c_is = cj.get("is") if isinstance(cj.get("is"), dict) else cj
                        c_list = c_is.get("checks") if isinstance(c_is, dict) else None
                        if isinstance(c_list, list):
                            for chk in c_list:
                                if isinstance(chk, dict) and str(chk.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR"):
                                    cname = str(chk.get("name") or "UNKNOWN_CHECK").upper()
                                    cval = chk.get("value")
                                    _pp_exempt_names = ("LOW_FITNESS", "FITNESS", "CONCENTRATED_WEIGHT", "PROD_CORRELATION", "SELF_CORRELATION", "IS_LADDER_SHARPE", "IS_LADDER")
                                    if is_power_pool and (cname in _pp_exempt_names or (cname == "LOW_SHARPE" and safe_float(cval, 0.0) >= 1.0)):
                                        continue
                                    check_reasons.append(f"{cname}={chk.get('result')} (value={cval})")
                            break
                        if not retry_hdr:
                            break
                    if retry_hdr:
                        try:
                            time.sleep(min(float(retry_hdr), 3.0))
                        except Exception:
                            time.sleep(1.0)
                    elif isinstance(getattr(r_chk, "status_code", None), int) and r_chk.status_code == 200 and not getattr(r_chk, "content", None) and not has_side_effect:
                        time.sleep(1.0)
                    elif isinstance(getattr(r_chk, "status_code", None), int) and (r_chk.status_code == 429 or r_chk.status_code >= 500) and not has_side_effect:
                        time.sleep(min(2.0 * (_poll_chk + 1), 10.0))
                    else:
                        break
            except Exception as _silent_exc:
                logger.debug("worldquant_brain/brain_client.py:L716 suppressed exception: %s", _silent_exc)
        if check_reasons:
            reasons = list(check_reasons) + [r for r in reasons if r not in check_reasons]
        if "BLOCKED_QUICK_SIM_ONLY" not in reasons and "quick simulate" in str(check_reasons).lower():
            reasons.append("BLOCKED_QUICK_SIM_ONLY")
        if has_pending_self_corr and not check_reasons and not reasons and not has_side_effect and not _skip_verify:
            try:
                corr_res = self.fetch_self_correlation(alpha_id, max_polls=6, _skip_verify=True, is_power_pool=is_power_pool)
            except TypeError:
                corr_res = self.fetch_self_correlation(alpha_id, max_polls=6, _skip_verify=True)
            if corr_res.get("checked") and corr_res.get("passed") is False:
                for cr in corr_res.get("reasons", []):
                    if cr not in reasons:
                        reasons.append(cr)

        sharpe = self._number(is_block, "sharpe")
        fitness = self._number(is_block, "fitness")
        turnover = self._number(is_block, "turnover")
        margin = self._number(is_block, "margin")

        settings_blk = data.get("settings") if isinstance(data.get("settings"), dict) else {}
        delay_val = safe_int(settings_blk.get("delay"), 1)
        is_cons = os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in ("1", "true", "yes")
        region_val = str(settings_blk.get("region") or "USA").strip().upper() or "USA"
        max_to = 0.70
        min_sharpe = 2.69 if delay_val == 0 else (1.58 if is_cons else 1.25)
        min_fitness = 1.50 if delay_val == 0 else 1.00
        if is_cons:
            try:
                from worldquant_brain.consultant_rules import get_region_profile
                _rp = get_region_profile(region_val)
                min_sharpe = float(_rp.min_sharpe_d0 if delay_val == 0 else _rp.min_sharpe_d1)
                min_fitness = float(getattr(_rp, "min_fitness_d0", 1.30) if delay_val == 0 else getattr(_rp, "min_fitness_d1", 1.00))
            except Exception:
                if region_val == "CHN":
                    min_sharpe = 3.50 if delay_val == 0 else 2.08
        if is_power_pool:
            min_sharpe = 1.00
            max_to = 0.70
        if sharpe is not None and sharpe < min_sharpe:
            reasons.append(f"Sharpe {sharpe:.2f} < {min_sharpe:.2f} (delay={delay_val})")
        if (not is_power_pool) and fitness is not None and fitness < min_fitness:
            reasons.append(f"Fitness {fitness:.2f} < {min_fitness:.2f} (delay={delay_val})")
        neut_val = str(settings_blk.get("neutralization") or "").strip().upper()
        reg_expr = str((data.get("regular") or {}).get("code") or data.get("expression") or "").lower()
        if (not is_power_pool) and neut_val == "NONE" and "group_neutralize(" not in reg_expr and "group_normalize(" not in reg_expr:
            reasons.append("NEUTRALIZATION_NONE_WITHOUT_GROUP_NEUTRALIZE (Official BRAIN KB 13306223024151)")
        if is_power_pool and reg_expr:
            try:
                from worldquant_brain.consultant_rules import tag_special_alpha_programs
                _pp_chk_tag = tag_special_alpha_programs(reg_expr, sharpe=safe_float(sharpe, 0.0), region=region_val)
                if not _pp_chk_tag.get("power_pool_eligible"):
                    reasons.append(
                        f"POWER_POOL_STRUCTURE_INELIGIBLE (ops={_pp_chk_tag.get('operator_count')}, fields={_pp_chk_tag.get('unique_field_count')})"
                    )
            except Exception as _pp_exc:
                logger.debug("Power Pool structure check skipped: %s", _pp_exc)
        if turnover is not None:
            norm_to = turnover / 100.0 if 2.0 < turnover <= 100.0 else turnover
            if not (0.01 <= norm_to <= max_to):
                reasons.append(f"Turnover {norm_to:.4f} outside [0.01, {max_to:.2f}]")
        if margin is not None and not is_power_pool:
            min_margin = float(os.getenv("BRAIN_MIN_MARGIN", "0.0005") or "0.0005")
            if region_val == "TWN":
                min_margin = max(0.0010, min_margin)
            elif is_cons:
                min_margin = max(0.0005, min_margin)
            norm_margin = margin / 10000.0 if margin > 0.5 else margin
            if norm_margin < min_margin:
                reasons.append(f"Margin {norm_margin:.5f} < {min_margin:.4f} ({min_margin * 10000:.1f} bps)")

        if len(reasons) == 0 and not has_side_effect and not self.offline_mode:
            sc_thresh = 0.70
            _sub_mode = str(os.getenv("BRAIN_SUBMISSION_MODE", "REGULAR") or "REGULAR").strip().upper()
            if is_power_pool or (is_cons and _sub_mode == "POWER_POOL"):
                sc_thresh = 0.50
            local_sc = _cached_local_sc.get((region_val, delay_val, sc_thresh))
            if local_sc is None:
                try:
                    local_sc = self.check_local_active_self_correlation(alpha_id, region=region_val, delay=delay_val, threshold=sc_thresh)
                except TypeError:
                    local_sc = self.check_local_active_self_correlation(alpha_id, region=region_val, threshold=sc_thresh)
            if local_sc.get("blocked"):
                reasons.append(
                    f"LOCAL_ACTIVE_SELF_CORRELATION={local_sc['max_corr']:.4f} >= {sc_thresh:.2f} (vs {local_sc['matched_alpha_id']})"
                )

        return {
            "passed": len(reasons) == 0,
            "status": "PASSED" if len(reasons) == 0 else "SUBMISSION_CHECK_FAILED",
            "reasons": reasons,
            "metrics": {"sharpe": sharpe, "fitness": fitness, "turnover": turnover, "margin": margin},
            "expression": str((data.get("regular") or {}).get("code") or data.get("expression") or ""),
            "region": region_val,
            "settings": dict(settings_blk),
            "sharpe": sharpe,
            "fitness": fitness,
        }

    def submit_alpha(
        self,
        alpha_id: str,
        max_wait_seconds: float = 60.0,
        max_daily_submissions: int | None = None,
        enforce_checks: bool = True,
        day_str: str | None = None,
        *,
        _bypass_regular_daily_cap: bool = False,
        submission_type: str | None = None,
        power_pool_scope: str = "",
        pyramid_category: str = "",
        description: str | None = None,
        is_consultant_reserve: bool = False,
        overfit_probes: Any = None,
    ) -> dict[str, Any]:
        """Submit a simulated alpha to WorldQuant BRAIN (/alphas/{alpha_id}/submit) with strict IS-check gate and daily quota cap."""
        from quant_core.settings import is_auto_submit_enabled

        if not is_auto_submit_enabled():
            return {
                "success": False,
                "status": "SUBMISSION_FROZEN",
                "alpha_id": alpha_id,
                "error": "BRAIN_AUTO_SUBMIT_ENABLED != true (SUBMISSION_FROZEN)",
            }
        if not alpha_id or not str(alpha_id).strip():
            return {"success": False, "status": "INVALID_ALPHA_ID", "error": "alpha_id is required"}

        from worldquant_brain.pre_submission_gate import resolve_effective_daily_submission_cap
        limit = resolve_effective_daily_submission_cap(max_daily_submissions)
        if not _bypass_regular_daily_cap:
            today_cnt = self.get_daily_submission_count(day_str)
            if today_cnt >= limit:
                return {
                    "success": False,
                    "status": "DAILY_QUOTA_REACHED",
                    "alpha_id": alpha_id,
                    "daily_limit": limit,
                    "submitted_today": today_cnt,
                    "error": f"已達每日提交上限 ({today_cnt}/{limit})，今日不再送出",
                }

        if self.offline_mode:
            return {
                "success": False,
                "status": "OFFLINE",
                "alpha_id": alpha_id,
                "error": "BRAIN_EMAIL/BRAIN_PASSWORD 未設定，未送出任何網路請求。",
            }
        if not self.is_authenticated and not self.authenticate():
            return {"success": False, "status": "AUTH_FAILED", "alpha_id": alpha_id, "error": "BRAIN 登入失敗"}

        _pre_sub_type = str(submission_type or os.getenv("BRAIN_SUBMISSION_MODE", "REGULAR") or "REGULAR").strip().upper()
        _pre_pp_scope = str(power_pool_scope or "").strip().upper()
        _is_pure_pp_verify = (_pre_sub_type in ("POWER_POOL", "POWER_POOL_PURE") or _pre_pp_scope == "PURE") and _pre_pp_scope != "COMBINED" and _pre_sub_type != "POWER_POOL_COMBINED"
        if _is_pure_pp_verify and is_consultant_mode_enabled():
            _pp_ok, _pp_reason = self._check_consultant_pool_quotas(
                submission_type=_pre_sub_type or "POWER_POOL_PURE",
                power_pool_scope=_pre_pp_scope or "PURE",
                day_str=day_str,
            )
            if not _pp_ok and "POWER_POOL_" in str(_pp_reason):
                return {
                    "success": False,
                    "status": "CONSULTANT_POOL_QUOTA_BLOCKED",
                    "alpha_id": alpha_id,
                    "error": _pp_reason,
                }
        if is_consultant_mode_enabled() and is_consultant_reserve and not _bypass_regular_daily_cap:
            _p315_res_ok, _p315_res_reason = self._check_consultant_pool_quotas(
                is_consultant_reserve=True,
                record={"is_consultant_reserve": True, "overfit_probes": overfit_probes},
                day_str=day_str,
            )
            if not _p315_res_ok and "RESERVE_4GATE_NOT_PASSED" in str(_p315_res_reason):
                return {
                    "success": False,
                    "status": "CONSULTANT_POOL_QUOTA_BLOCKED",
                    "alpha_id": alpha_id,
                    "error": _p315_res_reason,
                }
        chk: dict[str, Any] = {}
        if enforce_checks:
            chk = self.verify_alpha_for_submission(str(alpha_id).strip(), is_power_pool=_is_pure_pp_verify)
            if not chk.get("passed", True):
                _chk_reasons = list(chk.get("reasons") or [])
                _chk_status = str(chk.get("status") or "").upper()
                _chk_blob = " ".join(str(x) for x in _chk_reasons).lower()
                _is_transient_chk = (
                    _chk_status in ("CHECK_FETCH_ERROR", "SUBMIT_TRANSIENT_ERROR")
                    or bool(chk.get("retryable"))
                    or any(tok in _chk_blob for tok in ("http_429", "http_5", "http_401", "http_403", "verify_", "timeout", "unavailable_http_429", "unavailable_http_5", "unavailable_http_401", "unavailable_http_403"))
                )
                if _is_transient_chk:
                    return {
                        "success": False,
                        "status": "SUBMIT_TRANSIENT_ERROR",
                        "retryable": True,
                        "alpha_id": alpha_id,
                        "reasons": _chk_reasons,
                        "error": "提交前檢核暫時性錯誤，保留候選: " + "; ".join(_chk_reasons),
                    }
                _is_quick_only = "BLOCKED_QUICK_SIM_ONLY" in _chk_reasons or any("quick simulate" in str(x).lower() for x in _chk_reasons)
                if _is_quick_only:
                    try:
                        from worldquant_brain.reserve_retest_engine import ReserveRetestEngine
                        _rre_db = self._quota_db() or os.getenv("ALPHA_VAULT_DB_PATH") or r"C:\quant_envs\state\alpha_vault.db"
                        _expr_txt = str(chk.get("expression") or "").strip()
                        if _expr_txt:
                            _qk_sett = dict(chk.get("settings") or {}) if isinstance(chk.get("settings"), dict) else {}
                            ReserveRetestEngine(_rre_db).seed_jobs(
                                [
                                    {
                                        "alpha_id": str(alpha_id),
                                        "expression": _expr_txt,
                                        "sharpe": safe_float(chk.get("sharpe"), 1.6),
                                        "fitness": safe_float(chk.get("fitness"), 1.2),
                                        "turnover": safe_float(chk.get("turnover"), 0.0),
                                        "region": str(chk.get("region") or _qk_sett.get("region") or "USA"),
                                        "settings": _qk_sett,
                                        "preserve_expression": True,
                                    }
                                ],
                                max_full_retest=1,
                                max_port_sources=0,
                                max_ortho_pairs=0,
                            )
                    except Exception as _silent_exc:
                        logger.debug("ReserveRetestEngine quick-requeue failed: %s", _silent_exc)
                _reasons_u = " ".join(str(x) for x in (chk.get("reasons") or [])).upper()
                _is_old_sim = ("OLD_SIMULATION" in _reasons_u) or ("CLUSTER_TEST=ERROR" in _reasons_u)
                _fail_status = "OLD_SIMULATION" if _is_old_sim else ("NEEDS_FULL_SIMULATE" if _is_quick_only else "SUBMISSION_CHECK_FAILED")
                return {
                    "success": False,
                    "status": _fail_status,
                    "retryable": False,
                    "needs_full_simulate": _is_quick_only,
                    "alpha_id": alpha_id,
                    "reasons": chk.get("reasons", []),
                    "error": "未通過 WorldQuant BRAIN 提交前檢核: " + "; ".join(chk.get("reasons", [])),
                }

        _chk_sett = chk.get("settings") if isinstance(chk.get("settings"), dict) else {}
        _eff_region = str(chk.get("region") or _chk_sett.get("region") or "USA").strip().upper() or "USA"
        _eff_delay = safe_int(_chk_sett.get("delay"), 1)
        _eff_expr = str(chk.get("expression") or "").strip()
        _eff_sub_type = str(submission_type or os.getenv("BRAIN_SUBMISSION_MODE", "REGULAR") or "REGULAR").strip().upper()
        _eff_pp_scope = str(power_pool_scope or "").strip().upper()
        if not _eff_pp_scope and _eff_sub_type.startswith("POWER_POOL_"):
            _eff_pp_scope = _eff_sub_type.split("POWER_POOL_", 1)[1]
        if _eff_sub_type.startswith("POWER_POOL") or _eff_pp_scope in ("PURE", "COMBINED"):
            _eff_pp_scope = _eff_pp_scope if _eff_pp_scope in ("PURE", "COMBINED") else "PURE"
            _eff_sub_type = f"POWER_POOL_{_eff_pp_scope}" 
        _eff_cat = str(pyramid_category or "").strip().lower()
        if not _eff_cat and _eff_expr:
            try:
                from worldquant_brain.consultant_rules import _infer_pyramid_category
                _eff_cat = _infer_pyramid_category({"expression": _eff_expr, "settings": _chk_sett})
            except Exception as _cat_exc:
                logger.debug("Pyramid category inference skipped: %s", _cat_exc)

        if is_consultant_mode_enabled() and not _bypass_regular_daily_cap:
            _probe_rec = {"is_consultant_reserve": is_consultant_reserve, "overfit_probes": overfit_probes}
            _q_ok, _q_reason = self._check_consultant_pool_quotas(
                region=_eff_region,
                delay=_eff_delay,
                pyramid_category=_eff_cat,
                submission_type=_eff_sub_type,
                power_pool_scope=power_pool_scope,
                is_consultant_reserve=is_consultant_reserve,
                record=_probe_rec if overfit_probes is not None or is_consultant_reserve else None,
                day_str=day_str,
            )
            if not _q_ok:
                return {
                    "success": False,
                    "status": "CONSULTANT_POOL_QUOTA_BLOCKED",
                    "alpha_id": alpha_id,
                    "error": _q_reason,
                }

        _desc_text = str(description or "").strip()
        if not _desc_text and (is_consultant_mode_enabled() or _eff_sub_type.startswith("POWER_POOL")):
            _rat = None
            if _eff_expr:
                try:
                    from worldquant_brain.consultant_rules import tag_special_alpha_programs
                    _tag = tag_special_alpha_programs(
                        _eff_expr,
                        sharpe=safe_float(chk.get("sharpe"), 1.6),
                        region=_eff_region,
                    )
                    _rat = _tag.get("power_pool_rationales")
                except Exception as _tag_exc:
                    logger.debug("tag_special_alpha_programs failed: %s", _tag_exc)
            if _eff_expr:
                try:
                    from worldquant_brain.consultant_rules import generate_alpha_description_with_gemini_fallback
                    _desc_text = generate_alpha_description_with_gemini_fallback(
                        _eff_expr,
                        region=_eff_region,
                        delay=_eff_delay,
                        category=_eff_cat,
                        track=_eff_sub_type,
                        db_path=(self._quota_db() if hasattr(self, '_quota_db') else None),
                    )
                except Exception as _fdesc_exc:
                    logger.debug("build_formula_aware_description fallback: %s", _fdesc_exc)
            if not _desc_text and isinstance(_rat, dict):
                _desc_text = self.format_official_alpha_description(
                    _rat.get("idea", ""),
                    _rat.get("data_rationale", ""),
                    _rat.get("operator_rationale", ""),
                )
        _pp_tags = ["PowerPoolSelected"] if _eff_sub_type.startswith("POWER_POOL") else None
        if _desc_text and len(_desc_text) >= 100 and (description is not None or _eff_sub_type.startswith("POWER_POOL") or _eff_expr):
            try:
                _patch_res = self.patch_alpha_description(str(alpha_id).strip(), _desc_text, tags=_pp_tags)
                if _eff_sub_type.startswith("POWER_POOL") and isinstance(_patch_res, dict) and not _patch_res.get("success"):
                    logger.warning("Power Pool description/tag patch failed for %s: %s", alpha_id, _patch_res)
                    return {"success": False, "status": "POWER_POOL_TAG_PATCH_FAILED", "alpha_id": alpha_id, "detail": _patch_res}
            except Exception as _patch_exc:
                logger.warning("Pre-submit patch_alpha_description failed for %s: %s", alpha_id, _patch_exc)

        url = f"{self.BASE_URL}/alphas/{alpha_id}/submit"
        deadline = time.monotonic() + float(max(max_wait_seconds, 90.0))
        _p315_post_gen = int(getattr(self, "_auth_generation", 0) or 0)
        resp = self.session.post(url, timeout=self.timeout)

        if resp.status_code == 401 or (
            resp.status_code == 403
            and any(tok in (resp.text or "").lower() for tok in ("authentication", "credentials", "unauthorized"))
        ):
            _p315_post_reauth = (
                self.reauthenticate_if_stale(_p315_post_gen)
                if hasattr(self, "reauthenticate_if_stale")
                else (setattr(self, "authenticated", False) or bool(self.authenticate()))
            )
            if _p315_post_reauth:
                resp = self.session.post(url, timeout=self.timeout)

        for _p315_429_try in range(2):
            if resp.status_code != 429:
                break
            time.sleep(_parse_retry_after(resp.headers.get("Retry-After"), default=self.poll_interval, cap=15.0))
            resp = self.session.post(url, timeout=self.timeout)

        def _safe_json(r: Any) -> Any:
            try:
                return r.json() if getattr(r, "content", None) and hasattr(r, "json") else {}
            except Exception:
                return {}

        def _is_incomplete_progress(payload: Any) -> bool:
            if not isinstance(payload, dict):
                return False
            prog = payload.get("progress")
            if prog is None:
                return False
            try:
                return float(prog) < 1.0
            except (TypeError, ValueError):
                return False

        def _extract_failed_checks(payload: Any) -> list[str]:
            if not isinstance(payload, dict):
                return []
            checks: list[Any] = []
            is_blk = payload.get("is")
            if isinstance(is_blk, dict) and isinstance(is_blk.get("checks"), list):
                checks.extend(is_blk["checks"])
            if isinstance(payload.get("checks"), list):
                checks.extend(payload["checks"])
            failed: list[str] = []
            for chk in checks:
                if isinstance(chk, dict) and str(chk.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR"):
                    failed.append(str(chk.get("name") or chk.get("message") or "CHECK_FAILED"))
            return failed

        def _verify_not_unsubmitted() -> tuple[bool, str, dict[str, Any]]:
            try:
                g = self.session.get(f"{self.BASE_URL}/alphas/{alpha_id}", timeout=min(self.timeout, 15.0))
                if g.status_code == 200 and getattr(g, "content", None):
                    rdata = _safe_json(g)
                    if isinstance(rdata, dict) and rdata.get("status"):
                        rst = str(rdata.get("status") or "").upper()
                        if rst in ("UNSUBMITTED", "REJECTED", "FAIL", "FAILED"):
                            return False, rst, rdata
                        return True, rst, rdata
                return False, f"VERIFY_HTTP_{getattr(g, 'status_code', 0)}", {}
            except Exception as _silent_exc:
                logger.warning("verify_not_unsubmitted failed (fail-closed): %s", _silent_exc)
                return False, "VERIFY_NETWORK_ERROR", {}

        _IN_PROGRESS_STATES = {"PENDING", "RUNNING", "IN_PROGRESS", "PROCESSING", "QUEUED", "COMPUTING", "WAITING"}

        if resp.status_code in (400, 403):
            err_data = _safe_json(resp)
            failed_checks = _extract_failed_checks(err_data)
            detail_msg = str(err_data.get("detail") or "") if isinstance(err_data, dict) else ""
            if not failed_checks and not detail_msg:
                return {
                    "success": False,
                    "status": "SUBMIT_TRANSIENT_ERROR",
                    "alpha_id": alpha_id,
                    "http_status": resp.status_code,
                    "error": f"BRAIN 提交回應 HTTP {resp.status_code} 無規則內容，視為暫時性錯誤，保留候選",
                }
            corr_rej = any("CORR" in c.upper() for c in failed_checks) or ("CORR" in detail_msg.upper())
            return {
                "success": False,
                "status": "SUBMIT_REJECTED",
                "alpha_id": alpha_id,
                "http_status": resp.status_code,
                "failed_checks": failed_checks,
                "corr_rejected": corr_rej,
                "error": "BRAIN 提交被拒: " + (", ".join(failed_checks) if failed_checks else (detail_msg or f"HTTP {resp.status_code}")),
                "raw": err_data,
            }

        if resp.status_code >= 500:
            return {
                "success": False,
                "status": "SUBMIT_TRANSIENT_ERROR",
                "alpha_id": alpha_id,
                "http_status": resp.status_code,
                "error": f"BRAIN 提交伺服器暫時性錯誤 HTTP {resp.status_code}，保留候選",
            }

        location = resp.headers.get("Location") or resp.headers.get("location")
        init_retry = resp.headers.get("Retry-After") if hasattr(resp, "headers") and resp.headers else None
        init_data = _safe_json(resp) if resp.status_code in (200, 201, 202) else {}
        init_st = str((init_data.get("status") or init_data.get("state") or "") if isinstance(init_data, dict) else "").upper()
        needs_poll = (
            (resp.status_code in (200, 201, 202) and bool(location))
            or resp.status_code == 202
            or (
                resp.status_code in (200, 201)
                and (
                    bool(init_retry)
                    or init_st in _IN_PROGRESS_STATES
                    or _is_incomplete_progress(init_data)
                    or (resp.status_code == 201 and not getattr(resp, "content", None))
                )
            )
        )

        if needs_poll:
            poll_url = (f"{self.BASE_URL}{location}" if location and location.startswith("/") else (location or url))
            if init_retry:
                time.sleep(_parse_retry_after(init_retry, default=self.poll_interval, cap=10.0))
            poll_5xx_retries = 0
            while time.monotonic() < deadline:
                poll = self.session.get(poll_url, timeout=self.timeout)
                if poll.status_code == 401:
                    self.authenticated = False
                    if self.authenticate():
                        continue
                    return {"success": False, "status": "AUTH_FAILED", "alpha_id": alpha_id, "error": "輪詢期間登入失效"}
                if poll.status_code == 429:
                    time.sleep(_parse_retry_after(poll.headers.get("Retry-After"), default=self.poll_interval, cap=15.0))
                    continue
                if poll.status_code in (200, 201, 202):
                    retry_hdr = poll.headers.get("Retry-After") if hasattr(poll, "headers") and poll.headers else None
                    if retry_hdr and (not getattr(poll, "content", None) or poll.status_code in (201, 202)):
                        time.sleep(_parse_retry_after(retry_hdr, default=self.poll_interval, cap=10.0))
                        continue
                    data = _safe_json(poll)
                    if isinstance(data, dict) and data.get("detail") and not data.get("status") and not data.get("state"):
                        detail_msg = str(data.get("detail") or "")
                        return {
                            "success": False,
                            "status": "SUBMIT_REJECTED",
                            "alpha_id": alpha_id,
                            "failed_checks": [],
                            "corr_rejected": ("CORR" in detail_msg.upper()),
                            "error": f"BRAIN 提交被拒: {detail_msg}",
                            "raw": data,
                        }
                    failed_checks = _extract_failed_checks(data)
                    st = str(
                        (data.get("status") or data.get("state") or ("PENDING" if poll.status_code in (201, 202) else ""))
                        if isinstance(data, dict)
                        else ""
                    ).upper()
                    if failed_checks or st in ("FAIL", "FAILED", "ERROR"):
                        corr_rej = any("CORR" in c.upper() for c in failed_checks) or ("CORR" in str(data).upper() and bool(failed_checks))
                        return {
                            "success": False,
                            "status": "SUBMIT_REJECTED",
                            "alpha_id": alpha_id,
                            "failed_checks": failed_checks,
                            "corr_rejected": corr_rej,
                            "error": "BRAIN 提交被拒: " + (", ".join(failed_checks) if failed_checks else st),
                            "raw": data,
                        }
                    if st in _IN_PROGRESS_STATES or _is_incomplete_progress(data) or (retry_hdr and st not in ("COMPLETE", "COMPLETED", "SUBMITTED", "PASS", "ACTIVE")):
                        sleep_s = _parse_retry_after(retry_hdr, default=min(self.poll_interval, 5.0), cap=10.0) if retry_hdr else min(self.poll_interval, 5.0)
                        time.sleep(sleep_s)
                        continue
                    if st in ("COMPLETE", "COMPLETED", "SUBMITTED", "PASS", "ACTIVE") or (
                        poll.status_code == 200
                        and not retry_hdr
                        and st not in _IN_PROGRESS_STATES
                        and not _is_incomplete_progress(data)
                        and (not isinstance(data, dict) or bool(data))
                    ):
                        ok_remote, remote_st, remote_raw = _verify_not_unsubmitted()
                        if not ok_remote:
                            if str(remote_st or "").upper().startswith("VERIFY_"):
                                return {
                                    "success": False,
                                    "status": "SUBMIT_TRANSIENT_ERROR",
                                    "alpha_id": alpha_id,
                                    "error": f"官網狀態驗證暫時失敗 ({remote_st})，保留候選不刪除",
                                    "raw": remote_raw or data,
                                }
                            r_failed = _extract_failed_checks(remote_raw)
                            return {
                                "success": False,
                                "status": "SUBMIT_REJECTED",
                                "alpha_id": alpha_id,
                                "failed_checks": r_failed or [f"REMOTE_STATUS_{remote_st}"],
                                "corr_rejected": any("CORR" in c.upper() for c in r_failed),
                                "error": f"官網狀態仍為 {remote_st}，未正式送出",
                                "raw": remote_raw or data,
                            }
                        self._record_daily_submission(
                            alpha_id,
                            day_str=day_str,
                            submission_type=_eff_sub_type,
                            region=_eff_region,
                            delay=_eff_delay,
                            pyramid_category=_eff_cat,
                        )
                        return {
                            "success": True,
                            "status": "SUBMITTED",
                            "alpha_id": alpha_id,
                            "region": _eff_region,
                            "delay": _eff_delay,
                            "submission_type": _eff_sub_type,
                            "pyramid_category": _eff_cat,
                            "raw": data,
                        }
                elif poll.status_code >= 500:
                    poll_5xx_retries += 1
                    if poll_5xx_retries <= 2 and time.monotonic() < deadline:
                        time.sleep(min(self.poll_interval, 2.0))
                        continue
                    return {
                        "success": False,
                        "status": "SUBMIT_TRANSIENT_ERROR",
                        "alpha_id": alpha_id,
                        "http_status": poll.status_code,
                        "error": f"BRAIN 提交輪詢暫時性錯誤 HTTP {poll.status_code}，保留候選",
                    }
                elif poll.status_code >= 400:
                    err_data = _safe_json(poll)
                    failed_checks = _extract_failed_checks(err_data)
                    detail_msg = str(err_data.get("detail") or "") if isinstance(err_data, dict) else ""
                    if poll.status_code in (400, 403) and not failed_checks and not detail_msg:
                        return {
                            "success": False,
                            "status": "SUBMIT_TRANSIENT_ERROR",
                            "alpha_id": alpha_id,
                            "http_status": poll.status_code,
                            "error": f"BRAIN 提交輪詢回應 HTTP {poll.status_code} 無規則內容，視為暫時性錯誤，保留候選",
                        }
                    corr_rej = any("CORR" in c.upper() for c in failed_checks) or ("CORR" in detail_msg.upper())
                    is_rejected = bool(failed_checks) or (poll.status_code in (400, 403) and bool(detail_msg))
                    return {
                        "success": False,
                        "status": "SUBMIT_REJECTED" if is_rejected else "SUBMIT_TRANSIENT_ERROR",
                        "alpha_id": alpha_id,
                        "http_status": poll.status_code,
                        "failed_checks": failed_checks,
                        "corr_rejected": corr_rej,
                        "error": "BRAIN 提交被拒: " + (", ".join(failed_checks) if failed_checks else (detail_msg or f"HTTP {poll.status_code}")),
                        "raw": err_data,
                    }
                time.sleep(min(self.poll_interval, 5.0))
            return {
                "success": False,
                "status": "SUBMIT_TIMEOUT",
                "alpha_id": alpha_id,
                "error": "BRAIN 提交輪詢逾時，請稍後查詢官網狀態避免重複送出",
            }
        if resp.status_code in (200, 201):
            data = _safe_json(resp)
            resp_st = str((data.get("status") or data.get("state") or "") if isinstance(data, dict) else "").upper()
            if resp_st in _IN_PROGRESS_STATES or _is_incomplete_progress(data):
                return {
                    "success": False,
                    "status": "SUBMIT_TIMEOUT",
                    "alpha_id": alpha_id,
                    "error": f"BRAIN 提交仍在進行中 ({resp_st or 'IN_PROGRESS'})，未確認正式送出",
                    "raw": data,
                }
            failed_checks = _extract_failed_checks(data)
            if failed_checks:
                corr_rej = any("CORR" in c.upper() for c in failed_checks)
                return {
                    "success": False,
                    "status": "SUBMIT_REJECTED",
                    "alpha_id": alpha_id,
                    "failed_checks": failed_checks,
                    "corr_rejected": corr_rej,
                    "error": "BRAIN 提交被拒: " + ", ".join(failed_checks),
                    "raw": data,
                }
            ok_remote, remote_st, remote_raw = _verify_not_unsubmitted()
            if not ok_remote:
                if str(remote_st or "").upper().startswith("VERIFY_"):
                    return {
                        "success": False,
                        "status": "SUBMIT_TRANSIENT_ERROR",
                        "alpha_id": alpha_id,
                        "error": f"官網狀態驗證暫時失敗 ({remote_st})，保留候選不刪除",
                        "raw": remote_raw or data,
                    }
                r_failed = _extract_failed_checks(remote_raw)
                return {
                    "success": False,
                    "status": "SUBMIT_REJECTED",
                    "alpha_id": alpha_id,
                    "failed_checks": r_failed or [f"REMOTE_STATUS_{remote_st}"],
                    "corr_rejected": any("CORR" in c.upper() for c in r_failed),
                    "error": f"官網狀態仍為 {remote_st}，未正式送出",
                    "raw": remote_raw or data,
                }
            self._record_daily_submission(
                alpha_id,
                day_str=day_str,
                submission_type=_eff_sub_type,
                region=_eff_region,
                delay=_eff_delay,
                pyramid_category=_eff_cat,
            )
            return {
                "success": True,
                "status": "SUBMITTED",
                "alpha_id": alpha_id,
                "region": _eff_region,
                "delay": _eff_delay,
                "submission_type": _eff_sub_type,
                "pyramid_category": _eff_cat,
                "raw": data,
            }
        return {
            "success": False,
            "status": "SUBMIT_TRANSIENT_ERROR" if (resp.status_code >= 500 or resp.status_code == 429) else "SUBMIT_ERROR",
            "alpha_id": alpha_id,
            "http_status": resp.status_code,
            "error": mask_sensitive_data((resp.text or "")[:300]),
        }

    def _ensure_daily_submission_pool_columns(self, conn: Any) -> None:
        """P102: Extend brain_daily_submissions with submission_type, region, delay, pyramid_category."""
        existing = {row[1] for row in conn.execute("PRAGMA table_info(brain_daily_submissions)").fetchall()}
        for col, ddl in (
            ("submission_type", "TEXT NOT NULL DEFAULT 'REGULAR'"),
            ("region", "TEXT NOT NULL DEFAULT 'USA'"),
            ("delay", "INTEGER NOT NULL DEFAULT 1"),
            ("pyramid_category", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col not in existing:
                conn.execute(f"ALTER TABLE brain_daily_submissions ADD COLUMN {col} {ddl}")

    def submit_daily_superalpha(self, alpha_id: str, *, region: str = "USA", day_str: str | None = None) -> dict[str, Any]:
        """P102: Dedicated SuperAlpha daily slot (1/day separate from Regular 4/day)."""
        from quant_core.settings import is_auto_submit_enabled

        if not is_auto_submit_enabled():
            return {
                "success": False,
                "status": "SUBMISSION_FROZEN",
                "alpha_id": alpha_id,
                "error": "BRAIN_AUTO_SUBMIT_ENABLED != true (SUBMISSION_FROZEN)",
            }
        day = day_str or self._today_taipei()
        db_p = self._quota_db()
        conn = open_managed_connection(db_p, timeout=10.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            self._ensure_daily_submission_pool_columns(conn)
            sa_cnt = safe_int(
                conn.execute(
                    "SELECT COUNT(*) FROM brain_daily_submissions WHERE submitted_date = ? AND UPPER(submission_type) = 'SUPERALPHA'",
                    (day,),
                ).fetchone()[0],
                0,
            )
        finally:
            conn.close()
        if sa_cnt >= 1:
            return {"success": False, "status": "SUPERALPHA_DAILY_QUOTA_REACHED", "alpha_id": alpha_id}
        res = self.submit_alpha(
            alpha_id,
            max_daily_submissions=99,
            enforce_checks=True,
            day_str=day,
            _bypass_regular_daily_cap=True,
            submission_type="SUPERALPHA",
        )
        if res.get("success"):
            conn2 = open_managed_connection(db_p, timeout=10.0)
            try:
                with conn2:
                    self._ensure_daily_submission_pool_columns(conn2)
                    conn2.execute(
                        "UPDATE brain_daily_submissions SET submission_type = 'SUPERALPHA', region = ? WHERE alpha_id = ?",
                        (str(region).upper(), str(alpha_id)),
                    )
            finally:
                conn2.close()
        return res

    @staticmethod
    def format_official_alpha_description(
        idea: str,
        data_rationale: str,
        operator_rationale: str,
    ) -> str:
        """P115_POWER_POOL_DESCRIPTION_AND_TAGS: Official 3-section BRAIN description template."""
        i_txt = str(idea or "").strip()
        d_txt = str(data_rationale or "").strip()
        o_txt = str(operator_rationale or "").strip()
        return (
            f"Idea: {i_txt}\n\n"
            f"Rationale for data used: {d_txt}\n\n"
            f"Rationale for operators used: {o_txt}"
        ).strip()

    def patch_alpha_description(
        self,
        alpha_id: str,
        description: str,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """P115: Write >=100-char official 3-part description (and optional tags like PowerPoolSelected) via PATCH /alphas/{id}."""
        desc = str(description or "").strip()
        if len(desc) < 100:
            return {"success": False, "status": "DESCRIPTION_TOO_SHORT", "length": len(desc)}
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        if self.offline_mode:
            return {"success": True, "status": "OFFLINE_SKIPPED", "alpha_id": alpha_id, "tags": clean_tags}
        if not self.is_authenticated and not self.authenticate():
            return {"success": False, "status": "AUTH_FAILED", "alpha_id": alpha_id}
        payload: dict[str, Any] = {"regular": {"description": desc}}
        if clean_tags:
            payload["tags"] = clean_tags
        try:
            r = self.session.patch(
                f"{self.BASE_URL}/alphas/{alpha_id}",
                json=payload,
                timeout=min(self.timeout, 20.0),
            )
            return {
                "success": r.status_code in (200, 204),
                "status_code": r.status_code,
                "alpha_id": alpha_id,
                "tags": clean_tags,
            }
        except Exception as exc:
            return {"success": False, "status": "PATCH_ERROR", "error": str(exc), "alpha_id": alpha_id}


    def _poll_async_correlation_endpoint(
        self,
        alpha_id: str,
        kind: str,
        *,
        timeout: float = 20.0,
        max_polls: int = 6,
        max_wait_sec: float = 45.0,
        sleep_fn: Any = None,
    ) -> dict[str, Any]:
        if getattr(self, "offline_mode", True) or not alpha_id:
            return {"ok": False, "max_corr": None, "reason": "OFFLINE_OR_EMPTY"}
        url = f"{getattr(self, 'BASE_URL', None) or getattr(self, 'base_url', 'https://api.worldquantbrain.com')}/alphas/{alpha_id}/correlations/{kind}"
        _sleep = sleep_fn or time.sleep
        deadline = time.monotonic() + max(1.0, float(max_wait_sec))
        polls = max(1, int(max_polls))
        last_code = None
        for attempt in range(polls):
            try:
                resp = self.session.get(url, timeout=timeout)
                last_code = getattr(resp, "status_code", None)
                headers = getattr(resp, "headers", None) or {}
                if last_code in (200, 202):
                    raw_content = getattr(resp, "content", b"") or b""
                    if last_code == 200 and raw_content:
                        data = resp.json()
                        if isinstance(data, dict) and (data.get("max") is not None or data.get("min") is not None or data.get("records")):
                            mx = data.get("max")
                            if mx is None and isinstance(data.get("records"), list) and data["records"]:
                                vals = [abs(safe_float(r[-1], 0.0)) for r in data["records"] if isinstance(r, (list, tuple)) and r]
                                mx = max(vals) if vals else None
                            return {"ok": True, "max_corr": mx, "min_corr": data.get("min"), "raw": data, "polls": attempt + 1}
                    ra_hdr = headers.get("Retry-After")
                    wait_s = min(15.0, max(1.0, safe_float(ra_hdr, 2.0)))
                    if attempt + 1 < polls and time.monotonic() + wait_s <= deadline:
                        _sleep(wait_s)
                        continue
                    return {"ok": False, "max_corr": None, "status_code": last_code, "reason": "ASYNC_PENDING", "polls": attempt + 1}
                if last_code == 429:
                    ra_hdr = headers.get("Retry-After")
                    wait_s = min(20.0, max(2.0, safe_float(ra_hdr, 4.0)))
                    if attempt + 1 < polls and time.monotonic() + wait_s <= deadline:
                        _sleep(wait_s)
                        continue
                return {"ok": False, "status_code": last_code, "max_corr": None, "polls": attempt + 1}
            except Exception as exc:
                return {"ok": False, "error": str(exc), "max_corr": None, "polls": attempt + 1}
        return {"ok": False, "status_code": last_code, "max_corr": None, "reason": "ASYNC_TIMEOUT"}

    def fetch_prod_correlation(
        self,
        alpha_id: str,
        timeout: float = 20.0,
        max_polls: int = 6,
        max_wait_sec: float = 45.0,
        sleep_fn: Any = None,
    ) -> dict[str, Any]:
        return self._poll_async_correlation_endpoint(
            alpha_id, "prod", timeout=timeout, max_polls=max_polls, max_wait_sec=max_wait_sec, sleep_fn=sleep_fn
        )

    def fetch_power_pool_correlation(
        self,
        alpha_id: str,
        timeout: float = 20.0,
        max_polls: int = 6,
        max_wait_sec: float = 45.0,
        sleep_fn: Any = None,
    ) -> dict[str, Any]:
        return self._poll_async_correlation_endpoint(
            alpha_id, "power-pool", timeout=timeout, max_polls=max_polls, max_wait_sec=max_wait_sec, sleep_fn=sleep_fn
        )

    def _ensure_alpha_corr_cache_table(self, conn: Any) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_alpha_corr_cache ("
            "alpha_id TEXT PRIMARY KEY, "
            "prod_corr REAL, "
            "power_pool_corr REAL, "
            "local_self_corr REAL, "
            "updated_at TEXT NOT NULL)"
        )

    def _load_alpha_corr_cache_map(self, db_p: Path, alpha_ids: list[str]) -> dict[str, dict[str, float | None]]:
        out: dict[str, dict[str, float | None]] = {}
        target_ids = list({str(a) for a in alpha_ids if a})
        if not target_ids or not db_p.exists():
            return out
        try:
            conn = open_managed_connection(db_p, timeout=10.0)
            try:
                self._ensure_alpha_corr_cache_table(conn)
                chunk_size = 500
                for i in range(0, len(target_ids), chunk_size):
                    chunk = target_ids[i : i + chunk_size]
                    placeholders = ",".join("?" for _ in chunk)
                    for r in conn.execute(
                        f"SELECT alpha_id, prod_corr, power_pool_corr, local_self_corr "
                        f"FROM brain_alpha_corr_cache WHERE alpha_id IN ({placeholders})",
                        chunk,
                    ).fetchall():
                        aid = str(r[0])
                        out[aid] = {
                            "prod_corr": (float(r[1]) if r[1] is not None else None),
                            "power_pool_corr": (float(r[2]) if r[2] is not None else None),
                            "local_self_corr": (float(r[3]) if r[3] is not None else None),
                        }
            finally:
                conn.close()
        except Exception as _exc:
            logger.debug("load_alpha_corr_cache_map skipped: %s", _exc)
        return out

    def _upsert_alpha_corr_cache(
        self,
        db_p: Path,
        alpha_id: str,
        *,
        prod_corr: float | None = None,
        power_pool_corr: float | None = None,
        local_self_corr: float | None = None,
    ) -> None:
        try:
            conn = open_managed_connection(db_p, timeout=10.0)
            try:
                self._ensure_alpha_corr_cache_table(conn)
                now_iso = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO brain_alpha_corr_cache (alpha_id, prod_corr, power_pool_corr, local_self_corr, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(alpha_id) DO UPDATE SET "
                    "prod_corr = COALESCE(excluded.prod_corr, brain_alpha_corr_cache.prod_corr), "
                    "power_pool_corr = COALESCE(excluded.power_pool_corr, brain_alpha_corr_cache.power_pool_corr), "
                    "local_self_corr = COALESCE(excluded.local_self_corr, brain_alpha_corr_cache.local_self_corr), "
                    "updated_at = excluded.updated_at",
                    (str(alpha_id), prod_corr, power_pool_corr, local_self_corr, now_iso),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as _exc:
            logger.debug("upsert_alpha_corr_cache skipped for %s: %s", alpha_id, _exc)

    def prefetch_top_candidates_prod_corr_async(self, candidates: list[dict[str, Any]], *, max_items: int = 8) -> bool:
        """P114: Non-blocking daemon thread polling /correlations/prod for top candidates missing cached prod_corr."""
        if getattr(self, "offline_mode", True) or not candidates:
            return False
        if getattr(self, "_p114_corr_prefetch_running", False):
            return False
        db_p = self._quota_db()
        targets = [
            (str(c.get("alpha_id") or ""), bool(c.get("p114_power_pool_ac_safe")))
            for c in candidates
            if c.get("alpha_id") and c.get("prod_correlation") is None
        ][: max(1, int(max_items))]
        if not targets:
            return False
        self._p114_corr_prefetch_running = True
        import threading as _thr

        def _worker() -> None:
            try:
                for aid, check_pp in targets:
                    try:
                        pr = self.fetch_prod_correlation(aid, timeout=20.0, max_polls=20, max_wait_sec=150.0)
                        p_val = safe_float(pr.get("max_corr"), None) if pr.get("ok") and pr.get("max_corr") is not None else None
                        pp_val = None
                        if check_pp:
                            ppr = self.fetch_power_pool_correlation(aid, timeout=20.0, max_polls=10, max_wait_sec=60.0)
                            if ppr.get("ok") and ppr.get("max_corr") is not None:
                                pp_val = safe_float(ppr.get("max_corr"), None)
                        if p_val is not None or pp_val is not None:
                            self._upsert_alpha_corr_cache(db_p, aid, prod_corr=p_val, power_pool_corr=pp_val)
                    except Exception as _wexc:
                        logger.debug("P114 bg prod_corr prefetch skipped for %s: %s", aid, _wexc)
            finally:
                self._p114_corr_prefetch_running = False

        _thr.Thread(target=_worker, name="brain-p114-prod-corr", daemon=True).start()
        return True

    def fetch_pyramid_live_state(self, timeout: float = 20.0) -> dict[str, Any]:
        if getattr(self, "offline_mode", True):
            return {"ok": False, "multipliers": [], "summary": {}}
        base_url = str(getattr(self, "BASE_URL", "https://api.worldquantbrain.com") or "https://api.worldquantbrain.com").rstrip("/")
        out: dict[str, Any] = {"ok": True, "multipliers": [], "summary": {}}
        for key, ep in (
            ("multipliers", "/users/self/activities/pyramid-multipliers"),
            ("summary", "/users/self/activities/pyramid-alphas"),
        ):
            try:
                resp = self.session.get(f"{base_url}{ep}", timeout=timeout)
                if resp.status_code == 200 and resp.content:
                    out[key] = resp.json()
                elif resp.status_code != 200:
                    out[f"{key}_status"] = resp.status_code
            except Exception as exc:
                out["ok"] = False
                out[f"{key}_error"] = str(exc)
        return out

    def fetch_osmosis_summary(self, timeout: float = 20.0) -> dict[str, Any]:
        if getattr(self, "offline_mode", True):
            return {"ok": False, "summary": {}}
        try:
            resp = self.session.get(f"{self.BASE_URL}/users/self/osmosis/summary", timeout=timeout)
            if resp.status_code == 200 and resp.content:
                return {"ok": True, "summary": resp.json()}
            return {"ok": False, "status_code": resp.status_code, "summary": {}}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "summary": {}}

_P334_UNBLOCK_RESERVE_AND_AI_POOL_PRIORITY = True
