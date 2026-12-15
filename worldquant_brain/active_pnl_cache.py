"""Local 4-year daily PnL diff cache for exact WorldQuant BRAIN self-correlation screening.

Upgraded in P98 to match BRAIN's 4-year (1008 trading days) rolling daily PnL diff correlation window,
partitioned by region, delay, and sticky Power Pool membership.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from worldquant_brain.sqlite_resilience import execute_with_sqlite_retry

DEFAULT_SELF_CORR_WINDOW_DAYS = 1008


def _daily_diffs(cum_pnl: Sequence[float], window_days: int = DEFAULT_SELF_CORR_WINDOW_DAYS) -> list[float]:
    vals = [float(x) for x in cum_pnl if x is not None and math.isfinite(float(x))]
    if len(vals) < 2:
        return []
    diffs = [vals[i] - vals[i - 1] for i in range(1, len(vals))]
    if window_days > 0 and len(diffs) > window_days:
        diffs = diffs[-window_days:]
    return diffs


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 20:
        return 0.0
    xs = a[-n:]
    ys = b[-n:]
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


class ActivePnlCache:
    """Cache 4-year daily PnL diffs of submitted ACTIVE alphas for exact pre-submit self-correlation screening."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._init_table()

    def _init_table(self) -> None:
        def _op(conn):
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS active_alpha_pnl_cache (
                    alpha_id TEXT PRIMARY KEY,
                    region TEXT NOT NULL DEFAULT 'USA',
                    delay INTEGER NOT NULL DEFAULT 1,
                    is_power_pool INTEGER NOT NULL DEFAULT 0,
                    pnl_diffs_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(active_alpha_pnl_cache)").fetchall()}
            if "delay" not in cols:
                conn.execute("ALTER TABLE active_alpha_pnl_cache ADD COLUMN delay INTEGER NOT NULL DEFAULT 1")
            if "is_power_pool" not in cols:
                conn.execute("ALTER TABLE active_alpha_pnl_cache ADD COLUMN is_power_pool INTEGER NOT NULL DEFAULT 0")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS failed_corr_pnl_cache (
                    alpha_id TEXT PRIMARY KEY,
                    region TEXT NOT NULL DEFAULT 'USA',
                    delay INTEGER NOT NULL DEFAULT 1,
                    fail_kind TEXT NOT NULL DEFAULT 'PROD_CORRELATION',
                    max_corr_seen REAL NOT NULL DEFAULT 0.70,
                    expression TEXT NOT NULL DEFAULT '',
                    pnl_diffs_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

        execute_with_sqlite_retry(self.db_path, _op)

    def upsert_cumulative_pnl(
        self,
        alpha_id: str,
        region: str,
        cum_pnl: Sequence[float],
        *,
        delay: int = 1,
        is_power_pool: bool = False,
        window_days: int = DEFAULT_SELF_CORR_WINDOW_DAYS,
    ) -> None:
        if len(cum_pnl) < 30:
            return
        diffs = _daily_diffs(cum_pnl, window_days=window_days)
        if len(diffs) < 20:
            return
        now = datetime.now(timezone.utc).isoformat()
        reg = str(region or "USA").strip().upper()
        payload = json.dumps([round(x, 6) for x in diffs])

        def _op(conn):
            conn.execute(
                """
                INSERT INTO active_alpha_pnl_cache (alpha_id, region, delay, is_power_pool, pnl_diffs_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(alpha_id) DO UPDATE SET
                    region = excluded.region,
                    delay = excluded.delay,
                    is_power_pool = MAX(active_alpha_pnl_cache.is_power_pool, excluded.is_power_pool),
                    pnl_diffs_json = excluded.pnl_diffs_json,
                    updated_at = excluded.updated_at
                """,
                (str(alpha_id), reg, int(delay), 1 if is_power_pool else 0, payload, now),
            )
            conn.commit()

        execute_with_sqlite_retry(self.db_path, _op)

    def max_local_self_correlation(
        self,
        candidate_cum_pnl: Sequence[float],
        *,
        region: str = "USA",
        delay: int | None = None,
        power_pool_only: bool = False,
        window_days: int = DEFAULT_SELF_CORR_WINDOW_DAYS,
    ) -> tuple[float, str | None]:
        cand_diffs = _daily_diffs(candidate_cum_pnl, window_days=window_days)
        if len(cand_diffs) < 20:
            return 0.0, None
        reg = str(region or "USA").strip().upper()

        def _op(conn):
            sql = "SELECT alpha_id, pnl_diffs_json FROM active_alpha_pnl_cache WHERE region = ?"
            params: list[object] = [reg]
            if delay is not None:
                sql += " AND delay = ?"
                params.append(int(delay))
            if power_pool_only:
                sql += " AND is_power_pool = 1"
            return conn.execute(sql, tuple(params)).fetchall()

        rows = execute_with_sqlite_retry(self.db_path, _op) or []
        worst_corr = 0.0
        worst_id: str | None = None
        for aid, raw_json in rows:
            try:
                ref_diffs = json.loads(raw_json)
            except Exception:
                continue
            if not isinstance(ref_diffs, list) or len(ref_diffs) < 20:
                continue
            c = abs(_pearson(cand_diffs, ref_diffs))
            if c > worst_corr:
                worst_corr = c
                worst_id = str(aid)
        return round(worst_corr, 6), worst_id

    def upsert_failed_corr_pnl(
        self,
        alpha_id: str,
        region: str,
        cum_pnl: Sequence[float],
        *,
        delay: int = 1,
        fail_kind: str = "PROD_CORRELATION",
        max_corr_seen: float = 0.70,
        expression: str = "",
        window_days: int = DEFAULT_SELF_CORR_WINDOW_DAYS,
    ) -> None:
        if len(cum_pnl) < 30:
            return
        diffs = _daily_diffs(cum_pnl, window_days=window_days)
        if len(diffs) < 20:
            return
        now = datetime.now(timezone.utc).isoformat()
        reg = str(region or "USA").strip().upper() or "USA"
        payload = json.dumps([round(x, 6) for x in diffs])
        kind_u = str(fail_kind or "PROD_CORRELATION").strip().upper() or "PROD_CORRELATION"

        def _op(conn):
            conn.execute(
                """
                INSERT INTO failed_corr_pnl_cache
                    (alpha_id, region, delay, fail_kind, max_corr_seen, expression, pnl_diffs_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alpha_id) DO UPDATE SET
                    region = excluded.region,
                    delay = excluded.delay,
                    fail_kind = excluded.fail_kind,
                    max_corr_seen = MAX(failed_corr_pnl_cache.max_corr_seen, excluded.max_corr_seen),
                    expression = COALESCE(NULLIF(excluded.expression, ''), failed_corr_pnl_cache.expression),
                    pnl_diffs_json = excluded.pnl_diffs_json,
                    updated_at = excluded.updated_at
                """,
                (str(alpha_id), reg, int(delay), kind_u, float(max_corr_seen or 0.70), str(expression or ""), payload, now),
            )
            conn.commit()

        execute_with_sqlite_retry(self.db_path, _op)

    def max_local_corr_risk(
        self,
        candidate_cum_pnl: Sequence[float],
        *,
        region: str = "USA",
        delay: int | None = None,
        window_days: int = DEFAULT_SELF_CORR_WINDOW_DAYS,
    ) -> dict[str, Any]:
        """Compute worst local PnL correlation against BOTH ACTIVE alphas and cached FAILED_CORR clusters."""
        active_corr, active_id = self.max_local_self_correlation(
            candidate_cum_pnl, region=region, delay=delay, window_days=window_days
        )
        cand_diffs = _daily_diffs(candidate_cum_pnl, window_days=window_days)
        prod_corr = 0.0
        prod_id: str | None = None
        if len(cand_diffs) >= 20:
            reg = str(region or "USA").strip().upper() or "USA"

            def _op(conn):
                sql = "SELECT alpha_id, pnl_diffs_json FROM failed_corr_pnl_cache WHERE region = ?"
                params: list[object] = [reg]
                if delay is not None:
                    sql += " AND delay = ?"
                    params.append(int(delay))
                return conn.execute(sql, tuple(params)).fetchall()

            rows = execute_with_sqlite_retry(self.db_path, _op) or []
            for aid, raw_json in rows:
                try:
                    ref_diffs = json.loads(raw_json)
                except Exception:
                    continue
                if not isinstance(ref_diffs, list) or len(ref_diffs) < 20:
                    continue
                c = abs(_pearson(cand_diffs, ref_diffs))
                if c > prod_corr:
                    prod_corr = c
                    prod_id = str(aid)
        return {
            "active_max_corr": round(active_corr, 6),
            "active_alpha_id": active_id,
            "prod_cluster_max_corr": round(prod_corr, 6),
            "prod_cluster_alpha_id": prod_id,
        }

    def repair_regions_from_submissions(self) -> int:
        """Fix rows in active_alpha_pnl_cache whose region/delay/is_power_pool drifted from brain_daily_submissions."""
        def _op(conn):
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            updated = 0
            if "brain_daily_submissions" in tbls:
                cur = conn.execute(
                    """
                    UPDATE active_alpha_pnl_cache
                    SET region = COALESCE(
                            (SELECT UPPER(s.region) FROM brain_daily_submissions s WHERE s.alpha_id = active_alpha_pnl_cache.alpha_id AND s.region IS NOT NULL AND s.region != '' LIMIT 1),
                            region
                        ),
                        delay = COALESCE(
                            (SELECT COALESCE(s.delay, 1) FROM brain_daily_submissions s WHERE s.alpha_id = active_alpha_pnl_cache.alpha_id LIMIT 1),
                            delay
                        ),
                        is_power_pool = MAX(
                            is_power_pool,
                            COALESCE((SELECT CASE WHEN UPPER(COALESCE(s.submission_type,'')) LIKE 'POWER_POOL%' THEN 1 ELSE 0 END FROM brain_daily_submissions s WHERE s.alpha_id = active_alpha_pnl_cache.alpha_id LIMIT 1), 0)
                        )
                    WHERE EXISTS (
                        SELECT 1 FROM brain_daily_submissions s
                        WHERE s.alpha_id = active_alpha_pnl_cache.alpha_id
                          AND UPPER(COALESCE(s.region,'')) != ''
                          AND UPPER(s.region) != UPPER(active_alpha_pnl_cache.region)
                    )
                    """
                )
                updated += int(cur.rowcount or 0)
            if "alphas" in tbls:
                cur2 = conn.execute(
                    """
                    UPDATE active_alpha_pnl_cache
                    SET region = COALESCE(
                            (SELECT UPPER(a.region) FROM alphas a WHERE (a.brain_alpha_id = active_alpha_pnl_cache.alpha_id OR a.alpha_id = active_alpha_pnl_cache.alpha_id) AND a.region IS NOT NULL AND a.region != '' LIMIT 1),
                            region
                        )
                    WHERE EXISTS (
                        SELECT 1 FROM alphas a
                        WHERE (a.brain_alpha_id = active_alpha_pnl_cache.alpha_id OR a.alpha_id = active_alpha_pnl_cache.alpha_id)
                          AND UPPER(COALESCE(a.region,'')) != ''
                          AND UPPER(a.region) != UPPER(active_alpha_pnl_cache.region)
                    )
                    """
                )
                updated += int(cur2.rowcount or 0)
            conn.commit()
            return updated

        return int(execute_with_sqlite_retry(self.db_path, _op) or 0)
