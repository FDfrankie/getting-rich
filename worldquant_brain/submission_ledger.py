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


_P693_SUBMISSION_LEDGER_HARDENING = True


def _parse_bool_flag(raw_val: Any, default: bool = False) -> bool:
    if raw_val is None:
        return bool(default)
    if isinstance(raw_val, bool):
        return raw_val
    if isinstance(raw_val, str):
        tok = raw_val.strip().lower()
        if tok in ("true", "1", "yes", "on", "y"):
            return True
        if tok in ("false", "0", "no", "off", "n", ""):
            return False
        return bool(default)
    if isinstance(raw_val, (int, float)):
        try:
            fv = float(raw_val)
            return (fv != 0.0) if math.isfinite(fv) else bool(default)
        except (TypeError, ValueError, OverflowError):
            return bool(default)
    return bool(raw_val)


def _safe_finite_float(raw_val: Any, default: float | None = None) -> float | None:
    if raw_val is None or isinstance(raw_val, bool):
        return default
    try:
        fv = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return default
    return fv if math.isfinite(fv) else default


def _safe_nonneg_int(raw_val: Any, default: int = 0) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return max(0, int(default))
    try:
        fv = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return max(0, int(default))
    if not math.isfinite(fv):
        return max(0, int(default))
    return max(0, int(fv))


def _est_day_str(now_utc: datetime | None = None) -> str:
    from datetime import timedelta

    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        return ref.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    except Exception:
        return ref.astimezone(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")


def read_quota_snapshot(
    db_path: Path | str,
    *,
    day_est: str | None = None,
    regular_limit: int = 1,
    power_pool_limit: int = 2,
    super_alpha_limit: int = 1,
) -> QuotaSnapshot:
    day = str(day_est or "").strip() or _est_day_str()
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
                        ex_reg = _parse_bool_flag(row[0], False)
                        ex_pp = _parse_bool_flag(row[1], False)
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


def classify_pending_candidate(
    row: Mapping[str, Any],
    *,
    max_abs_corr: float = 0.68,
    min_sharpe_default: float = 1.58,
    min_fitness_default: float = 1.0,
) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        return {"eligible": False, "status": "BELOW_CUTOFF", "reason": "INVALID_ROW", "track": "NONE"}
    if _parse_bool_flag(row.get("corr_blocked", False), False):
        return {"eligible": False, "status": "FAILED_CORR", "reason": "CORR_BLOCKED", "track": "NONE"}
    eff_max_corr = _safe_finite_float(max_abs_corr, 0.68)
    if eff_max_corr is None or eff_max_corr <= 0.0:
        eff_max_corr = 0.68
    for ck in ("prod_corr", "prod_correlation", "self_corr", "self_correlation", "local_self_corr", "local_self_correlation"):
        cv = row.get(ck)
        if cv is None or isinstance(cv, bool):
            continue
        try:
            cvf = float(cv)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(cvf) and abs(cvf) >= eff_max_corr:
            return {"eligible": False, "status": "FAILED_CORR", "reason": f"{ck}={cvf:.4f}", "track": "NONE"}
    raw_sh = row.get("sharpe")
    raw_ft = row.get("fitness")
    if isinstance(raw_sh, bool) or isinstance(raw_ft, bool):
        return {"eligible": False, "status": "BELOW_CUTOFF", "reason": "NON_NUMERIC_METRIC", "track": "NONE"}
    try:
        sh = float(raw_sh if raw_sh is not None else 0.0)
        ft = float(raw_ft if raw_ft is not None else 0.0)
    except (TypeError, ValueError, OverflowError):
        return {"eligible": False, "status": "BELOW_CUTOFF", "reason": "NON_NUMERIC_METRIC", "track": "NONE"}
    if not (math.isfinite(sh) and math.isfinite(ft)):
        return {"eligible": False, "status": "BELOW_CUTOFF", "reason": "NON_FINITE_METRIC", "track": "NONE"}
    sett = row.get("settings") if isinstance(row.get("settings"), Mapping) else {}
    reg = str(row.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
    raw_dly = row.get("delay") if row.get("delay") is not None else sett.get("delay")
    dly_f = _safe_finite_float(raw_dly, None)
    dly = int(dly_f) if dly_f is not None else 1
    eff_min_sh_def = _safe_finite_float(min_sharpe_default, 1.58)
    eff_min_ft_def = _safe_finite_float(min_fitness_default, 1.0)
    base_sh = eff_min_sh_def if eff_min_sh_def is not None else 1.58
    base_ft = eff_min_ft_def if eff_min_ft_def is not None else 1.0
    min_sh = max(base_sh, 2.08) if reg == "CHN" else base_sh
    min_ft = base_ft
    try:
        from worldquant_brain.consultant_rules import get_delay_submission_thresholds

        thr_sh, thr_ft = get_delay_submission_thresholds(reg, dly)
        min_sh = max(min_sh, float(thr_sh))
        min_ft = max(min_ft, float(thr_ft))
    except Exception:
        min_sh = 2.69 if dly == 0 else min_sh
        min_ft = 1.50 if dly == 0 else min_ft
    if sh >= min_sh and ft >= min_ft:
        return {"eligible": True, "status": "PENDING", "reason": "REGULAR_ELIGIBLE", "track": "REGULAR"}

    expr = str(row.get("expression") or "").strip()
    is_pp_flag = _parse_bool_flag(row.get("power_pool_eligible"), False) or _parse_bool_flag(row.get("is_power_pool_pure"), False)
    if sh >= 1.25 and ft >= 0.50 and (is_pp_flag or expr):
        op_cnt = row.get("operator_count")
        fld_cnt = row.get("field_count")
        if expr and (op_cnt is None or fld_cnt is None):
            try:
                from worldquant_brain.expr_kernel import count_fields_and_ops

                fc, oc = count_fields_and_ops(expr)
                if op_cnt is None:
                    op_cnt = oc
                if fld_cnt is None:
                    fld_cnt = fc
            except Exception:
                op_cnt = op_cnt if op_cnt is not None else 99
                fld_cnt = fld_cnt if fld_cnt is not None else 99
        if is_pp_flag and (op_cnt is None or fld_cnt is None):
            return {"eligible": True, "status": "PENDING", "reason": "POWER_POOL_PURE_ELIGIBLE", "track": "POWER_POOL_PURE"}
        op_f = _safe_finite_float(op_cnt, None)
        fld_f = _safe_finite_float(fld_cnt, None)
        if op_f is not None and fld_f is not None and 0 <= int(op_f) <= 8 and 0 <= int(fld_f) <= 3:
            return {"eligible": True, "status": "PENDING", "reason": "POWER_POOL_PURE_ELIGIBLE", "track": "POWER_POOL_PURE"}
    if sh < min_sh:
        return {"eligible": False, "status": "BELOW_CUTOFF", "reason": f"LOW_SHARPE({sh:.2f}<{min_sh:.2f})", "track": "NONE"}
    return {"eligible": False, "status": "BELOW_CUTOFF", "reason": f"LOW_FITNESS({ft:.2f}<{min_ft:.2f})", "track": "NONE"}
