from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence


def extract_ai_pool_batch_items(raw_payload: Any) -> tuple[list[dict[str, Any]], int]:
    if isinstance(raw_payload, list):
        items = [x for x in raw_payload if isinstance(x, Mapping)]
        return [dict(x) for x in items], len(items)
    if isinstance(raw_payload, Mapping):
        raw_items = raw_payload.get("candidates")
        if not isinstance(raw_items, list):
            raw_items = raw_payload.get("alphas")
        items = [dict(x) for x in raw_items if isinstance(x, Mapping)] if isinstance(raw_items, list) else []
        audit = raw_payload.get("audit_summary")
        reported = 0
        if isinstance(audit, Mapping):
            raw_tot = audit.get("total_candidates")
            if raw_tot is not None and not isinstance(raw_tot, bool):
                try:
                    reported = max(0, int(raw_tot))
                except (TypeError, ValueError):
                    reported = 0
        return items, max(len(items), reported)
    return [], 0


def filter_submit_ready_elites(
    candidates: Iterable[Mapping[str, Any]],
    *,
    max_abs_corr: float = 0.68,
    min_sharpe: float = 1.58,
    min_fitness: float = 1.0,
) -> list[dict[str, Any]]:
    elites: list[dict[str, Any]] = []
    for raw in candidates:
        if not isinstance(raw, Mapping):
            continue
        if bool(raw.get("corr_blocked", False)):
            continue
        corr_bad = False
        for ck in ("prod_corr", "prod_correlation", "self_corr", "self_correlation", "local_self_corr", "local_self_correlation"):
            cv = raw.get(ck)
            if cv is None or isinstance(cv, bool):
                continue
            try:
                cvf = float(cv)
            except (TypeError, ValueError):
                continue
            if math.isfinite(cvf) and abs(cvf) >= float(max_abs_corr):
                corr_bad = True
                break
        if corr_bad:
            continue
        try:
            sh = float(raw.get("sharpe") or 0.0)
            ft = float(raw.get("fitness") or 0.0)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(sh) and math.isfinite(ft)):
            continue
        _sett = raw.get("settings") if isinstance(raw.get("settings"), Mapping) else {}
        _reg = str(raw.get("region") or _sett.get("region") or "USA").strip().upper()
        _dly_raw = raw.get("delay") if raw.get("delay") is not None else _sett.get("delay")
        _dly = 1
        if _dly_raw is not None and not isinstance(_dly_raw, bool):
            try:
                _dly = int(_dly_raw)
            except (TypeError, ValueError):
                _dly = 1
        _eff_min_sh = max(float(min_sharpe), 2.08) if _reg == "CHN" else float(min_sharpe)
        _eff_min_ft = float(min_fitness)
        try:
            from worldquant_brain.consultant_rules import get_delay_submission_thresholds as _get_dly_thr_tc
            _thr_sh, _thr_ft = _get_dly_thr_tc(_reg, _dly)
            _eff_min_sh = max(_eff_min_sh, float(_thr_sh))
            _eff_min_ft = max(_eff_min_ft, float(_thr_ft))
        except Exception as _tc_exc:
            import logging as _tc_lg
            _tc_lg.getLogger(__name__).debug("delay threshold lookup fallback in telemetry_contract: %s", _tc_exc)
        if sh >= _eff_min_sh and ft >= _eff_min_ft:
            elites.append(dict(raw))

    def _sort_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
        vals: list[float] = []
        for k in ("score", "fitness", "sharpe"):
            try:
                fv = float(row.get(k) or 0.0)
                vals.append(fv if math.isfinite(fv) else 0.0)
            except (TypeError, ValueError):
                vals.append(0.0)
        return (vals[0], vals[1], vals[2])

    elites.sort(key=_sort_key, reverse=True)
    return elites


def is_viable_empty_queue(stage: str, rows: Sequence[Any]) -> bool:
    return str(stage or "").strip().upper() == "VIABLE_EMPTY" and not rows


def build_daily_quota_summary(
    regular_count: int = 0,
    regular_cap: int = 1,
    pp_count: int = 0,
    pp_cap: int = 2,
    sa_count: int = 0,
    sa_cap: int = 1,
) -> dict[str, Any]:
    rc = max(0, int(regular_count))
    rm = max(0, int(regular_cap))
    pc = max(0, int(pp_count))
    pm = max(0, int(pp_cap))
    sc = max(0, int(sa_count))
    sm = max(0, int(sa_cap))
    return {
        "regular_count": rc,
        "regular_cap": rm,
        "regular_remaining": max(0, rm - rc),
        "pp_count": pc,
        "pp_cap": pm,
        "pp_remaining": max(0, pm - pc),
        "sa_count": sc,
        "sa_cap": sm,
        "sa_remaining": max(0, sm - sc),
        "label": f"Regular {rc}/{rm} | PP {pc}/{pm} | SA {sc}/{sm}",
    }
