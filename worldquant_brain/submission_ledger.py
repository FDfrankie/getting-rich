from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class QuotaSnapshot:
    day_est: str
    regular_submitted: int
    regular_limit: int
    power_pool_submitted: int
    power_pool_limit: int
    super_alpha_submitted: int
    super_alpha_limit: int
    exhausted_regular: bool
    exhausted_power_pool: bool

    @property
    def regular_remaining(self) -> int:
        return 0 if self.exhausted_regular else max(0, self.regular_limit - self.regular_submitted)

    @property
    def power_pool_remaining(self) -> int:
        return 0 if self.exhausted_power_pool else max(0, self.power_pool_limit - self.power_pool_submitted)

    @property
    def super_alpha_remaining(self) -> int:
        return max(0, self.super_alpha_limit - self.super_alpha_submitted)


def _safe_nonneg_int(raw_val: Any, default: int = 0) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return max(0, int(default))
    try:
        fv = float(raw_val)
    except (TypeError, ValueError):
        return max(0, int(default))
    if not math.isfinite(fv):
        return max(0, int(default))
    return max(0, int(fv))


def _est_day_str(now_utc: datetime | None = None) -> str:
    from zoneinfo import ZoneInfo

    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    return ref.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def read_quota_snapshot(
    db_path: Path | str,
    *,
    day_est: str | None = None,
    regular_limit: int = 1,
    power_pool_limit: int = 2,
    super_alpha_limit: int = 1,
) -> QuotaSnapshot:
    day = str(day_est or _est_day_str()).strip()
    reg_cnt = 0
    pp_cnt = 0
    sa_cnt = 0
    ex_reg = False
    ex_pp = False
    p = Path(db_path)
    if p.is_file():
        con = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        try:
            tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_daily_quota_state" in tbls:
                cols = {r[1] for r in con.execute("PRAGMA table_info(brain_daily_quota_state)").fetchall()}
                qcol = "quota_day" if "quota_day" in cols else ("day_est" if "day_est" in cols else "")
                if qcol and "exhausted_regular" in cols:
                    row = con.execute(
                        "SELECT exhausted_regular, "
                        + ("exhausted_power_pool" if "exhausted_power_pool" in cols else "0")
                        + f" FROM brain_daily_quota_state WHERE {qcol} = ?",
                        (day,),
                    ).fetchone()
                    if row is not None:
                        ex_reg = bool(row[0])
                        ex_pp = bool(row[1])
            if "brain_daily_submissions" in tbls:
                cols = {r[1] for r in con.execute("PRAGMA table_info(brain_daily_submissions)").fetchall()}
                dcol = "submitted_date" if "submitted_date" in cols else ("day_str" if "day_str" in cols else ("day_est" if "day_est" in cols else ""))
                tcol = "submission_type" if "submission_type" in cols else ""
                if dcol:
                    if tcol:
                        for stype, cnt in con.execute(
                            f"SELECT UPPER(COALESCE({tcol},'REGULAR')), COUNT(*) FROM brain_daily_submissions WHERE {dcol}=? GROUP BY UPPER(COALESCE({tcol},'REGULAR'))",
                            (day,),
                        ).fetchall():
                            su = str(stype or "REGULAR").strip().upper()
                            if su == "SUPERALPHA" or "SUPER" in su:
                                sa_cnt += int(cnt)
                            elif su in ("POWER_POOL_PURE", "POWER_POOL", "PP_PURE"):
                                pp_cnt += int(cnt)
                            else:
                                reg_cnt += int(cnt)
                    else:
                        row = con.execute(
                            f"SELECT COUNT(*) FROM brain_daily_submissions WHERE {dcol}=?",
                            (day,),
                        ).fetchone()
                        reg_cnt += int(row[0] or 0) if row else 0
        finally:
            con.close()
    return QuotaSnapshot(
        day_est=day,
        regular_submitted=reg_cnt,
        regular_limit=_safe_nonneg_int(regular_limit, 1),
        power_pool_submitted=pp_cnt,
        power_pool_limit=_safe_nonneg_int(power_pool_limit, 2),
        super_alpha_submitted=sa_cnt,
        super_alpha_limit=_safe_nonneg_int(super_alpha_limit, 1),
        exhausted_regular=ex_reg,
        exhausted_power_pool=ex_pp,
    )


def summarize_submission_breakdown(today_sub: Mapping[str, Any] | None) -> dict[str, int]:
    data = today_sub if isinstance(today_sub, Mapping) else {}
    reg = data.get("regular_count")
    if reg is None:
        reg = data.get("count", 0)
    pp_raw = data.get("power_pool_count")
    if pp_raw is None:
        pp_raw = data.get("pp_count", 0)
    sa_raw = data.get("super_alpha_count")
    if sa_raw is None:
        sa_raw = data.get("sa_count", 0)
    return {
        "regular": _safe_nonneg_int(reg, 0),
        "power_pool": _safe_nonneg_int(pp_raw, 0),
        "super_alpha": _safe_nonneg_int(sa_raw, 0),
    }
