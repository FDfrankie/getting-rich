from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from worldquant_brain.ai_tuned_pool_loader import compute_candidate_ev_score
from worldquant_brain.consultant_rules import get_delay_submission_thresholds, get_region_profile
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.d0_and_ast_engine import ASTFamilyPruner, SQLiteEVPriorityQueue, skeleton_hash
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import resolve_effective_corr_threshold, score_alpha_with_surrogate
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard, extract_core_fields

_DEFAULT_UNIVERSE_BY_REGION: dict[str, str] = {
    "USA": "TOP3000",
    "EUR": "TOP2500",
    "GLB": "TOP3000",
    "ASI": "MINVOL1M",
    "JPN": "TOP1600",
    "CHN": "TOP2000U",
    "IND": "TOP500",
    "GBR": "TOP700",
    "DEU": "TOP500",
    "AMR": "TOP600",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    from quant_core.io_utils import atomic_write_json

    atomic_write_json(path, dict(payload), indent=2, ensure_ascii=False, fsync=False, max_retries=8)


_SHORT_WIN_OPS_RE = re.compile(r"\b(ts_delta|ts_rank|ts_zscore|ts_mean|ts_std_dev)\s*\(([^()]+),\s*([1-9]|1[0-9])\s*\)", re.IGNORECASE)


def _has_wrapper(expr: str, op: str) -> bool:
    from worldquant_brain.expr_kernel import extract_operator_counts as _ek_ops, try_parse_ast as _ek_try_parse
    s = str(expr or "")
    parsed, _ = _ek_try_parse(s)
    if parsed is not None:
        return _ek_ops(s).get(op.lower(), 0) > 0
    return bool(re.search(rf"\b{re.escape(op.lower())}\s*\(", s.lower()))


def _replace_short_window(expr: str, min_win: int = 20) -> str:
    def _sub(match: re.Match[str]) -> str:
        op_name = match.group(1)
        inner = match.group(2)
        val = int(match.group(3))
        return f"{op_name}({inner}, {max(val, min_win)})"
    return _SHORT_WIN_OPS_RE.sub(_sub, expr)


def _pick_supported_neutralization(region: str, preferred: tuple[str, ...], *, exclude: str = "") -> str:
    unsupported = set(get_region_profile(region).unsupported_neutralizations)
    excl_u = str(exclude or "").strip().upper()
    if excl_u:
        for cand in preferred:
            if cand not in unsupported and cand != excl_u:
                return cand
    for cand in preferred:
        if cand not in unsupported:
            return cand
    return "MARKET"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        out = float(val)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError, OverflowError):
        return float(default)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return int(default)
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else int(default)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _clamp_trunc(val: Any, cap: float = 0.04) -> float:
    v = _safe_float(val, cap)
    if v <= 0.0:
        return float(cap)
    return min(float(cap), v)


def _clamp_repair_decay(region: str, delay: int, min_decay: int, current_decay: Any) -> int:
    cur = _safe_int(current_decay, 4)
    if str(region or "").strip().upper() == "USA" and _safe_int(delay, 1) == 0:
        return min(4, max(0, cur))
    return max(_safe_int(min_decay, 0), cur)


def build_failure_repair_mutations(
    expression: str,
    settings: Mapping[str, Any],
    failed_codes: list[str],
    bank: CrowdedFactorBank,
) -> list[tuple[str, str, dict[str, Any]]]:
    expr = str(expression or "").strip()
    if not expr:
        return []
    reg = str(settings.get("region") or "USA").strip().upper() or "USA"
    dly = _safe_int(settings.get("delay"), 1)
    base_s = dict(settings)
    base_s["region"] = reg
    base_s["delay"] = dly
    base_s["simulationMode"] = "QUICK"
    base_s["testPeriod"] = "P2Y0M"
    base_s.pop("test_period", None)
    base_s.setdefault("universe", _DEFAULT_UNIVERSE_BY_REGION.get(reg, "TOP500"))
    base_s.setdefault("instrumentType", "EQUITY")
    base_s.setdefault("pasteurization", "ON")
    base_s.setdefault("unitHandling", "VERIFY")
    base_s.setdefault("nanHandling", "ON")
    base_s.setdefault("language", "FASTEXPR")
    if reg in ("ASI", "JPN", "CHN", "KOR", "TWN", "HKG"):
        base_s["maxTrade"] = "ON"

    codes_u = {str(c or "").strip().upper() for c in failed_codes}
    has_semicolon = ";" in expr
    def _heavy_op_count(ex: str) -> int:
        _low = str(ex or "").lower()
        _ops = (
            "ts_regression(", "group_neutralize(", "group_rank(", "group_zscore(",
            "group_backfill(", "vector_neut(", "trade_when(", "quantile(",
            "ts_corr(", "ts_rank(", "ts_zscore(", "ts_decay_linear(", "hump(",
        )
        return sum(_low.count(op) for op in _ops)

    _heavy_cnt = _heavy_op_count(expr)
    has_tvr_wrap = (
        _has_wrapper(expr, "ts_decay_linear")
        or _has_wrapper(expr, "hump")
        or _has_wrapper(expr, "ts_target_tvr_decay")
    )
    orig_neut = str(base_s.get("neutralization") or "").strip().upper()
    muts: list[tuple[str, str, dict[str, Any]]] = []

    if "LOW_ROBUST_UNIVERSE_SHARPE" in codes_u or "LOW_SUB_UNIVERSE_SHARPE" in codes_u or "LOW_ASI_JPN_SHARPE" in codes_u:
        s1 = dict(base_s)
        s1["neutralization"] = _pick_supported_neutralization(reg, ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"), exclude=orig_neut)
        s1["truncation"] = _clamp_trunc(s1.get("truncation"), 0.04)
        s1["decay"] = _clamp_repair_decay(reg, dly, 6, s1.get("decay"))
        m_expr = expr if (has_semicolon or _has_wrapper(expr, "group_neutralize") or _heavy_cnt >= 5) else f"group_neutralize(winsorize(zscore({expr}), std=3.0), subindustry)"
        muts.append(("FIX_ROBUST_UNIV_GROUP_NEUT", m_expr, s1))
        if not has_semicolon and _heavy_cnt < 5:
            s1b = dict(base_s)
            s1b["neutralization"] = _pick_supported_neutralization(reg, ("MARKET", "SECTOR", "INDUSTRY"), exclude=s1["neutralization"])
            s1b["truncation"] = 0.05
            s1b["decay"] = _clamp_repair_decay(reg, dly, 6, s1b.get("decay"))
            m_rank = expr if _has_wrapper(expr, "ts_decay_linear") else f"ts_decay_linear(winsorize(rank({expr}), std=2.5), 6)"
            muts.append(("FIX_SUBUNIV_MARKET_RANK_SMOOTH", m_rank, s1b))
            s1c = dict(base_s)
            s1c["neutralization"] = _pick_supported_neutralization(reg, ("SECTOR", "MARKET", "STATISTICAL"), exclude=orig_neut)
            s1c["truncation"] = 0.04
            s1c["decay"] = _clamp_repair_decay(reg, dly, 8, s1c.get("decay"))
            m_dec = expr if has_tvr_wrap else f"ts_decay_linear(winsorize(zscore({expr}), std=2.5), 8)"
            muts.append(("FIX_ROBUST_UNIV_DECAY_TRUNC", m_dec, s1c))

    if "PROD_CORRELATION" in codes_u or "SELF_CORRELATION" in codes_u or "CLUSTER_TEST" in codes_u:
        crowd = bank.evaluate_crowding(expr, region=reg)
        ortho = bank.auto_orthogonalize(expr, crowd.get("matched_expression") or "ts_zscore(returns, 20)")
        s2 = dict(base_s)
        _neut_cands = ("CROWDING", "STATISTICAL", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET")
        s2["neutralization"] = _pick_supported_neutralization(reg, _neut_cands, exclude=orig_neut)
        s2["truncation"] = 0.03
        s2["decay"] = _clamp_repair_decay(reg, dly, 6, s2.get("decay"))
        if ortho != expr:
            muts.append(("FIX_CORR_ORTHO_CROWDING", ortho, s2))
        if not has_semicolon and re.search(r"\bclose\b", expr, flags=re.IGNORECASE):
            _sw_expr = re.sub(r"\bclose\b", "vwap", expr, flags=re.IGNORECASE)
            s2sw = dict(s2)
            s2sw["neutralization"] = _pick_supported_neutralization(reg, ("STATISTICAL", "CROWDING", "SECTOR", "MARKET"), exclude=orig_neut)
            muts.append(("FIX_CORR_CROSS_FIELD_VWAP", f"vector_neut(zscore({_sw_expr}), rank(ts_mean(returns, 20)))", s2sw))
        if not has_semicolon and re.search(r"\breturns\b", expr, flags=re.IGNORECASE):
            _sw_r = f"group_neutralize(vector_neut(zscore({expr}), rank(volume / adv20)), sector)"
            s2sr = dict(s2)
            s2sr["neutralization"] = _pick_supported_neutralization(reg, ("STATISTICAL", "SLOW_AND_FAST", "SECTOR"), exclude=orig_neut)
            muts.append(("FIX_CORR_LIQ_ORTHO_SWAP", _sw_r, s2sr))
        if not has_semicolon:
            _vneut_expr = ortho if (_has_wrapper(ortho, "vector_neut") or _heavy_cnt >= 5) else f"vector_neut(winsorize(zscore({expr}), std=3.0), rank(ts_mean(returns, 20)))"
            s2b = dict(s2)
            s2b["neutralization"] = _pick_supported_neutralization(reg, ("STATISTICAL", "SLOW_AND_FAST", "SECTOR", "INDUSTRY", "SUBINDUSTRY"), exclude=s2["neutralization"])
            s2b["decay"] = _clamp_repair_decay(reg, dly, 8, s2b.get("decay"))
            if _vneut_expr != expr:
                muts.append(("FIX_CORR_ORTHO_VNEUT_L2", _vneut_expr, s2b))
            if _heavy_cnt < 5 and not _has_wrapper(expr, "vector_neut") and not _has_wrapper(expr, "group_neutralize"):
                _ortho_vol = f"group_neutralize(winsorize(vector_neut(zscore({_replace_short_window(expr, min_win=40)}), rank(ts_std_dev(returns, 20))), std=3.0), subindustry)"
                s2v = dict(s2)
                s2v["neutralization"] = _pick_supported_neutralization(reg, ("SUBINDUSTRY", "INDUSTRY", "CROWDING", "STATISTICAL"), exclude=orig_neut)
                s2v["decay"] = _clamp_repair_decay(reg, dly, 4, s2v.get("decay"))
                muts.append(("FIX_CORR_ORTHO_VOL_W40", _ortho_vol, s2v))
            else:
                s2v = dict(s2)
            if _heavy_cnt < 5 and not has_tvr_wrap and not _has_wrapper(expr, "vector_neut") and not _has_wrapper(expr, "group_neutralize"):
                _ortho_adv = f"hump(group_neutralize(winsorize(vector_neut(rank({_replace_short_window(expr, min_win=60)}), rank(adv20)), std=3.0), industry), hump=0.002)"
                s2a = dict(s2)
                s2a["neutralization"] = _pick_supported_neutralization(reg, ("INDUSTRY", "CROWDING", "SLOW_AND_FAST", "SECTOR"), exclude=s2v["neutralization"])
                s2a["decay"] = _clamp_repair_decay(reg, dly, 6, s2a.get("decay"))
                muts.append(("FIX_CORR_ORTHO_ADV_W60", _ortho_adv, s2a))
            if _heavy_cnt < 5 and not _has_wrapper(expr, "quantile") and not _has_wrapper(expr, "group_neutralize"):
                _q_expr = f"group_neutralize(quantile(winsorize(zscore({expr}), std=3.0), driver=gaussian, sigma=1.0), subindustry)"
                s2c = dict(s2)
                s2c["neutralization"] = _pick_supported_neutralization(reg, ("REVERSION_AND_MOMENTUM", "CROWDING", "SECTOR", "INDUSTRY"), exclude=s2b["neutralization"])
                s2c["decay"] = _clamp_repair_decay(reg, dly, 10, s2c.get("decay"))
                muts.append(("FIX_CORR_QUANTILE_GAUSS_L3", _q_expr, s2c))
            if _heavy_cnt < 5 and not _has_wrapper(expr, "trade_when"):
                _tw_inner = expr if _has_wrapper(expr, "group_neutralize") else f"group_neutralize(winsorize(zscore({expr}), std=3.0), subindustry)"
                _tw_expr = f"trade_when((adv20 > ts_mean(adv20, 20)), {_tw_inner}, -1)"
                s2d = dict(s2)
                s2d["neutralization"] = _pick_supported_neutralization(reg, ("CROWDING", "STATISTICAL", "SECTOR", "INDUSTRY"), exclude=orig_neut)
                s2d["decay"] = _clamp_repair_decay(reg, dly, 6, s2d.get("decay"))
                muts.append(("FIX_CORR_TRADE_WHEN_TAIL", _tw_expr, s2d))
            if _heavy_cnt < 5 and not _has_wrapper(expr, "quantile"):
                _cau_inner = expr if _has_wrapper(expr, "vector_neut") else f"vector_neut(zscore({expr}), rank(returns))"
                _cau_expr = _cau_inner if _has_wrapper(expr, "group_neutralize") else f"group_neutralize(quantile({_cau_inner}, driver=cauchy, sigma=1.0), subindustry)"
                s2e = dict(s2)
                s2e["neutralization"] = _pick_supported_neutralization(reg, ("CROWDING", "REVERSION_AND_MOMENTUM", "STATISTICAL", "SUBINDUSTRY", "INDUSTRY"), exclude=orig_neut)
                s2e["decay"] = _clamp_repair_decay(reg, dly, 8, s2e.get("decay"))
                muts.append(("FIX_CORR_ORTHO_CAUCHY", _cau_expr, s2e))
            if _heavy_cnt < 5 and not _has_wrapper(expr, "signed_power"):
                _sp_base = expr if _has_wrapper(expr, "vector_neut") else f"vector_neut(zscore({expr}), rank(adv20))"
                _sp_core = f"signed_power(zscore({_sp_base}), 1.5)"
                _sp_expr = _sp_core if _has_wrapper(expr, "group_neutralize") else f"group_neutralize({_sp_core}, industry)"
                s2f = dict(s2)
                s2f["neutralization"] = _pick_supported_neutralization(reg, ("STATISTICAL", "CROWDING", "SUBINDUSTRY", "INDUSTRY", "MARKET"), exclude=orig_neut)
                s2f["decay"] = _clamp_repair_decay(reg, dly, 6, s2f.get("decay"))
                muts.append(("FIX_CORR_RANK_SIGNED_POW", _sp_expr, s2f))
        try:
            from worldquant_brain.pipeline_v2.cross_dataset_orthogonizer import CrossDatasetOrthogonizer

            _xds_ortho = CrossDatasetOrthogonizer()
            _xds_muts = _xds_ortho.generate_orthogonal_variants(
                expr,
                base_s,
                max_variants=6,
            )
            for _x_tag, _x_expr, _x_sett in _xds_muts:
                _x_sett["neutralization"] = _pick_supported_neutralization(
                    reg,
                    ("STATISTICAL", "CROWDING", "SLOW_AND_FAST", "SECTOR", "MARKET"),
                    exclude=orig_neut,
                )
                muts.append((_x_tag, _x_expr, _x_sett))
        except Exception as _xds_exc:
            import logging as _pm_xds_lg

            _pm_xds_lg.getLogger(__name__).debug("CrossDatasetOrthogonizer skipped: %s", _xds_exc)

    if "CONCENTRATED_WEIGHT" in codes_u:
        s3 = dict(base_s)
        s3["truncation"] = 0.025
        m_expr = expr if (has_semicolon or _has_wrapper(expr, "winsorize")) else f"winsorize(zscore({expr}), std=2.5)"
        muts.append(("FIX_CONC_WEIGHT_WINSOR25", m_expr, s3))

    if "HIGH_TURNOVER" in codes_u:
        s4 = dict(base_s)
        s4["decay"] = _clamp_repair_decay(reg, dly, 10, s4.get("decay"))
        m_expr = _replace_short_window(expr, min_win=20) if (has_semicolon or has_tvr_wrap or _heavy_cnt >= 5) else f"hump(ts_decay_linear({expr}, 8), hump=0.003)"
        muts.append(("FIX_HIGH_TVR_DECAY8_HUMP", m_expr, s4))

    if dly == 0 and ("LOW_SUB_UNIVERSE_SHARPE" in codes_u or "LOW_ROBUST_UNIVERSE_SHARPE" in codes_u):
        _req_sh_d0_s, _req_fit_d0_s = get_delay_submission_thresholds(reg, dly)
        _sd0_su = dict(base_s)
        _sd0_su["neutralization"] = _pick_supported_neutralization(reg, ("CROWDING", "INDUSTRY", "FAST", "SECTOR"), exclude=orig_neut)
        _sd0_su["truncation"] = 0.03
        _sd0_su["decay"] = 3
        _sd0_su["target_sharpe"] = _req_sh_d0_s
        _sd0_su["target_fitness"] = _req_fit_d0_s
        _su_expr = expr if (has_semicolon or _has_wrapper(expr, "winsorize")) else f"winsorize({expr}, std=2.5)"
        muts.append(("FIX_D0_SUBUNIV_ROBUST", _su_expr, _sd0_su))
        if not has_semicolon and _heavy_cnt < 5:
            _sd0_vn = dict(base_s)
            _sd0_vn["neutralization"] = _pick_supported_neutralization(reg, ("CROWDING", "FAST", "REVERSION_AND_MOMENTUM", "INDUSTRY"), exclude=orig_neut)
            _sd0_vn["truncation"] = 0.03
            _sd0_vn["decay"] = 2
            _sd0_vn["target_sharpe"] = _req_sh_d0_s
            _sd0_vn["target_fitness"] = _req_fit_d0_s
            _vn_inner = expr if _has_wrapper(expr, "vector_neut") else f"vector_neut({expr}, rank(cap))"
            _vn_expr = _vn_inner if _has_wrapper(expr, "group_neutralize") else f"winsorize(group_neutralize({_vn_inner}, industry), std=2.5)"
            muts.append(("FIX_D0_SUBUNIV_VECTOR_NEUT", _vn_expr, _sd0_vn))

    if "IS_LADDER_SHARPE" in codes_u or "LOW_2Y_SHARPE" in codes_u or (dly == 0 and "LOW_SHARPE" in codes_u):
        s5 = dict(base_s)
        s5["decay"] = _clamp_repair_decay(reg, dly, 8, s5.get("decay"))
        slow_expr = _replace_short_window(expr, min_win=20)
        slow_has_tvr = (
            _has_wrapper(slow_expr, "ts_decay_linear")
            or _has_wrapper(slow_expr, "hump")
            or _has_wrapper(slow_expr, "ts_target_tvr_decay")
        )
        if dly == 0:
            _ds_inner = expr
            _m_dlin = re.match(r"^\s*ts_decay_linear\s*\((.+),\s*\d+\s*\)\s*$", expr, flags=re.IGNORECASE | re.DOTALL)
            if _m_dlin and any(k in _m_dlin.group(1).lower() for k in ("ts_", "vector_neut", "group_rank", "group_neutralize")):
                _ds_inner = _m_dlin.group(1).strip()
            _d0_fast_neut = _pick_supported_neutralization(reg, ("CROWDING", "FAST", "REVERSION_AND_MOMENTUM", "INDUSTRY"), exclude=orig_neut)
            _sd0 = dict(base_s)
            _sd0["neutralization"] = _d0_fast_neut
            _sd0["decay"] = 2
            _sd0["truncation"] = 0.04
            _req_sh_d0, _req_fit_d0 = get_delay_submission_thresholds(reg, dly)
            _sd0["target_sharpe"] = _req_sh_d0
            _sd0["target_fitness"] = _req_fit_d0
            muts.append(("FIX_D0_DESMOOTH_FAST_REACTION", _ds_inner, _sd0))
            if not has_semicolon and _heavy_cnt < 5:
                _so_neut = _pick_supported_neutralization(reg, ("FAST", "CROWDING", "REVERSION_AND_MOMENTUM", "INDUSTRY"), exclude=_d0_fast_neut)
                _sd0_o = dict(base_s)
                _sd0_o["neutralization"] = _so_neut
                _sd0_o["decay"] = 3
                _sd0_o["truncation"] = 0.04
                _sd0_o["target_sharpe"] = _req_sh_d0
                _sd0_o["target_fitness"] = _req_fit_d0
                _so_expr = expr if _has_wrapper(expr, "vector_neut") else f"winsorize(zscore(vector_neut({expr}, rank(returns))), std=3.0)"
                muts.append(("FIX_D0_SHARPE_ZSCORE_ORTHO", _so_expr, _sd0_o))
        if dly != 0 and not has_semicolon and not slow_has_tvr and _heavy_op_count(slow_expr) < 5:
            slow_expr = f"winsorize(zscore(ts_decay_linear({slow_expr}, 10)), std=3.0)"
            s5_hump = dict(s5)
            s5_hump["decay"] = _clamp_repair_decay(reg, dly, 4, s5_hump.get("decay"))
            s5_hump["truncation"] = _clamp_trunc(s5_hump.get("truncation"), 0.04)
            _hump_expr = f"hump(winsorize(zscore(ts_decay_linear({_replace_short_window(expr, min_win=30)}, 12)), std=3.0), hump=0.002)"
            muts.append(("FIX_LADDER_SLOW_DECAY12_HUMP", _hump_expr, s5_hump))
        if dly != 0 or slow_expr != expr:
            muts.append(("FIX_LADDER_DUAL_HORIZON", slow_expr, s5))
        if dly != 0 and not has_semicolon and _heavy_cnt < 5 and not has_tvr_wrap and not _has_wrapper(expr, "vector_neut") and not _has_wrapper(expr, "group_neutralize"):
            _gm_expr = f"group_neutralize(winsorize(vector_neut(ts_decay_linear({_replace_short_window(expr, min_win=40)}, 8), group_mean(returns, 1, subindustry)), std=3.0), subindustry)"
            s5b = dict(s5)
            s5b["neutralization"] = _pick_supported_neutralization(reg, ("SUBINDUSTRY", "INDUSTRY", "CROWDING", "STATISTICAL"), exclude=orig_neut)
            s5b["truncation"] = _clamp_trunc(s5b.get("truncation"), 0.04)
            s5b["decay"] = _clamp_repair_decay(reg, dly, 4, s5b.get("decay"))
            muts.append(("FIX_LADDER_GMEAN_NEUT_W40", _gm_expr, s5b))

    if "LOW_DURATION" in codes_u:
        s6 = dict(base_s)
        s6["decay"] = _clamp_repair_decay(reg, dly, 8, s6.get("decay"))
        s6["truncation"] = _clamp_trunc(s6.get("truncation"), 0.04)
        dur_expr = expr if (has_semicolon or has_tvr_wrap or _heavy_cnt >= 5) else f"winsorize(zscore(ts_decay_linear(ts_backfill({expr}, 60), 12)), std=3.0)"
        muts.append(("FIX_LOW_DURATION_BACKFILL12", dur_expr, s6))

    if "LOW_MARGIN" in codes_u:
        s_mg = dict(base_s)
        s_mg["decay"] = _clamp_repair_decay(reg, dly, 10, s_mg.get("decay"))
        s_mg["truncation"] = _clamp_trunc(s_mg.get("truncation"), 0.04)
        mg_expr = _replace_short_window(expr, min_win=15) if (has_semicolon or has_tvr_wrap or _heavy_cnt >= 5) else f"hump({expr}, hump=0.003)"
        muts.append(("FIX_LOW_MARGIN_DECAY_HUMP", mg_expr, s_mg))

    if "LOW_FITNESS" in codes_u:
        s_fit = dict(base_s)
        s_fit["neutralization"] = _pick_supported_neutralization(reg, ("CROWDING", "SUBINDUSTRY", "INDUSTRY", "STATISTICAL"), exclude=orig_neut)
        s_fit["truncation"] = 0.04
        s_fit["decay"] = _clamp_repair_decay(reg, dly, 8, s_fit.get("decay"))
        fit_expr = _replace_short_window(expr, min_win=20) if (has_semicolon or has_tvr_wrap or _heavy_cnt >= 5) else f"winsorize(zscore(ts_decay_linear({expr}, 6)), std=3.0)"
        muts.append(("FIX_LOW_FITNESS_SHARPE_TVR", fit_expr, s_fit))

    if "LOW_RETURNS" in codes_u:
        s_ret = dict(base_s)
        s_ret["neutralization"] = _pick_supported_neutralization(reg, ("SUBINDUSTRY", "CROWDING", "INDUSTRY", "SECTOR"), exclude=orig_neut)
        s_ret["truncation"] = 0.05
        s_ret["decay"] = _clamp_repair_decay(reg, dly, 4, s_ret.get("decay"))
        ret_expr = expr if (has_semicolon or _heavy_cnt >= 5) else f"winsorize(zscore({expr}), std=3.0)"
        muts.append(("FIX_LOW_RETURNS_SHARPE_SCALE", ret_expr, s_ret))

    if "OLD_SIMULATION" in codes_u and not ({"PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST"} & codes_u):
        s7 = dict(base_s)
        s7["simulationMode"] = "FULL"
        s7["testPeriod"] = "P0Y0M"
        s7.pop("test_period", None)
        muts.append(("FIX_OLD_SIM_REFRESH", expr, s7))

    if not muts:
        crowd = bank.evaluate_crowding(expr, region=reg)
        if crowd["is_crowded"]:
            s_def = dict(base_s)
            s_def["truncation"] = 0.03
            muts.append(("AUTO_ORTHO_CROWDED", crowd["auto_orthogonalized_expr"], s_def))

    return muts


def run_post_mortem_auto_repair(
    *,
    db_path: str | Path = r"C:\quant_envs\state\alpha_vault.db",
    feedback_path: str | Path = "data_persistence/failed_checks_feedback.json",
    queue_db_path: str | Path = r"C:\quant_envs\state\ev_priority_queue.db",
    vault_path: str | Path = "data_persistence/qualified_alpha_formulas_vault.json",
    out_report_path: str | Path | None = "data_persistence/post_mortem_repair_report.json",
    max_repairs: int = 60,
    max_corr_risk: float = 0.72,
) -> dict[str, Any]:
    fb_p = Path(feedback_path)
    vp_p = Path(vault_path)
    db_p = Path(db_path)
    q_p = Path(queue_db_path)

    bank = CrowdedFactorBank(vault_path=vp_p if vp_p.is_file() else None)
    pruners_by_domain: dict[tuple[str, str], ASTFamilyPruner] = {}
    guard = PreSimSevenGateGuard(vault_path=vp_p if vp_p.is_file() else None, feedback_path=fb_p if fb_p.is_file() else None)
    sources: list[dict[str, Any]] = []
    seen_src_keys: set[tuple[str, str]] = set()
    _d0_dead = {
        "ai_news_scores", "social_sent_score", "acquisition_model", "other545", "model68",
        "forward_beta_risk", "event_sentiment_signals", "model267", "news_sentiment_nlp", "news_sentiment_transfer",
    }
    _all_repair_codes = (
        "LOW_ROBUST_UNIVERSE_SHARPE", "LOW_SUB_UNIVERSE_SHARPE", "LOW_ASI_JPN_SHARPE",
        "PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST",
        "CONCENTRATED_WEIGHT", "HIGH_TURNOVER", "IS_LADDER_SHARPE", "LOW_2Y_SHARPE",
        "LOW_DURATION", "OLD_SIMULATION", "LOW_RETURNS", "LOW_MARGIN", "LOW_FITNESS",
    )

    def _append_funnel_rows(rows_iter: list[tuple[Any, ...]], *, tier_prio: int) -> None:
        for aid, expr, sjson, rsn, sh_v, tv_v, ds_id in rows_iter:
            _ex_s = str(expr or "").strip()
            if not _ex_s:
                continue
            _ex_l = _ex_s.lower()
            _rsn_u = str(rsn or "").upper()
            if "fnd110_kic" in _ex_l or "fnd110_calendar_year" in _ex_l or "TURNOVER_OUT_OF_RANGE" in _rsn_u:
                continue
            try:
                sett = json.loads(sjson) if sjson else {}
            except ValueError:
                sett = {}
            if not isinstance(sett, dict):
                sett = {}
            _row_dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
            _row_reg_u = str(sett.get("region") or "").strip().upper()
            _ds_lo = str(ds_id or sett.get("dataset_id") or "").strip().lower()
            if _row_reg_u == "USA" and _row_dly == 0 and _ds_lo in _d0_dead:
                continue
            _max_tv = 0.95 if _row_dly == 0 else 0.75
            if float(sh_v or 0.0) > 8.0 or float(tv_v or 0.0) > _max_tv:
                continue
            codes = [code for code in _all_repair_codes if code in _rsn_u]
            if _row_reg_u == "USA" and _row_dly == 0 and float(sh_v or 0.0) >= 1.65 and "LOW_SHARPE" in _rsn_u and "LOW_SHARPE" not in codes:
                codes.append("LOW_SHARPE")
            if not codes:
                continue
            _aid_s = str(aid or "nm")
            _sk = (_aid_s, _ex_s)
            if _sk in seen_src_keys:
                continue
            seen_src_keys.add(_sk)
            sources.append({
                "alpha_id": _aid_s,
                "expression": _ex_s,
                "settings": sett,
                "failed_codes": codes,
                "dataset_id": str(ds_id or sett.get("dataset_id") or "post_mortem_repair"),
                "tier_prio": tier_prio,
            })

    if fb_p.is_file():
        fb = json.loads(fb_p.read_text(encoding="utf-8-sig"))
        for row in fb.get("recent_failures") or []:
            if isinstance(row, Mapping) and row.get("expression"):
                _aid_fb = str(row.get("alpha_id") or "fb")
                _ex_fb = str(row["expression"]).strip()
                _sk_fb = (_aid_fb, _ex_fb)
                if _sk_fb not in seen_src_keys:
                    seen_src_keys.add(_sk_fb)
                    sources.append({
                        "alpha_id": _aid_fb,
                        "expression": _ex_fb,
                        "settings": dict(row.get("settings") or {"region": row.get("region") or "USA", "delay": 1}),
                        "failed_codes": list(row.get("failed_codes") or []),
                        "dataset_id": str(row.get("dataset_id") or (row.get("settings") or {}).get("dataset_id") or "post_mortem_repair"),
                        "prod_corr": row.get("prod_corr") if row.get("prod_corr") is not None else row.get("prod_correlation"),
                        "self_corr": row.get("self_corr") if row.get("self_corr") is not None else row.get("self_correlation"),
                        "tier_prio": 0,
                    })

    if db_p.is_file():
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=5.0)
        try:
            _tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if r and r[0]}
            if "funnel_reference_db" in _tbls:
                _f_cols = {
                    str(c[1]).lower()
                    for c in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()
                    if c and len(c) > 1 and c[1]
                }
                _ds_sel = "COALESCE(dataset_id, '')" if "dataset_id" in _f_cols else "''"
                _upd_ord = "COALESCE(updated_at, '') DESC" if "updated_at" in _f_cols else "rowid DESC"
                _usa_d0_ord = """
                  CASE WHEN UPPER(COALESCE(json_extract(settings_json, '$.region'), '')) = 'USA'
                        AND COALESCE(CAST(json_extract(settings_json, '$.delay') AS INTEGER), 1) = 0
                       THEN 0 ELSE 1 END ASC
                """
                rows_72h = conn.execute(
                    f"""
                    SELECT COALESCE(alpha_id, ''), expression, COALESCE(settings_json, '{{}}'), COALESCE(UPPER(reason), ''),
                           COALESCE(sharpe, 0.0), COALESCE(turnover, 0.0), {_ds_sel}
                    FROM funnel_reference_db
                    WHERE outcome IN ('NEAR_MISS', 'SUBMIT_FAILED')
                      AND datetime(replace(substr(COALESCE(updated_at, ''), 1, 19), 'T', ' ')) >= datetime('now', '-72 hours')
                      AND expression IS NOT NULL AND expression != ''
                    ORDER BY {_usa_d0_ord}, sharpe DESC
                    LIMIT 200
                    """
                ).fetchall()
                _append_funnel_rows(rows_72h, tier_prio=1)

                rows_14d = conn.execute(
                    f"""
                    SELECT COALESCE(alpha_id, ''), expression, COALESCE(settings_json, '{{}}'), COALESCE(UPPER(reason), ''),
                           COALESCE(sharpe, 0.0), COALESCE(turnover, 0.0), {_ds_sel}
                    FROM funnel_reference_db
                    WHERE outcome IN ('NEAR_MISS', 'SUBMIT_FAILED', 'REJECTED')
                      AND COALESCE(sharpe, 0.0) >= 1.15
                      AND datetime(replace(substr(COALESCE(updated_at, ''), 1, 19), 'T', ' ')) >= datetime('now', '-14 days')
                      AND expression IS NOT NULL AND expression != ''
                    ORDER BY {_usa_d0_ord}, sharpe DESC, {_upd_ord}
                    LIMIT 400
                    """
                ).fetchall()
                _append_funnel_rows(rows_14d, tier_prio=2)

            if "brain_candidate_pool" in _tbls:
                _b_cols = {
                    str(c[1]).lower()
                    for c in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()
                    if c and len(c) > 1 and c[1]
                }
                _has_qa = "qualified_alpha_archive" in _tbls
                _has_fr = "funnel_reference_db" in _tbls
                _has_rej = "brain_rejected_alphas" in _tbls
                _b_sett = "COALESCE(b.settings_json, '')" if "settings_json" in _b_cols else "''"
                _b_ds = "COALESCE(b.dataset_id, '')" if "dataset_id" in _b_cols else "''"
                _b_reg = "COALESCE(b.region, '')" if "region" in _b_cols else "''"
                _b_dly = "b.delay" if "delay" in _b_cols else "NULL"
                _b_pc = "b.prod_corr" if "prod_corr" in _b_cols else ("b.prod_correlation" if "prod_correlation" in _b_cols else "NULL")
                _b_sc = "b.self_corr" if "self_corr" in _b_cols else ("b.self_correlation" if "self_correlation" in _b_cols else "NULL")
                _joins = []
                _sett_exprs = [_b_sett]
                _ds_exprs = [_b_ds]
                _rsn_exprs = []
                if _has_rej:
                    _rej_cols = {str(c[1]).lower() for c in conn.execute("PRAGMA table_info(brain_rejected_alphas)").fetchall() if c and len(c) > 1}
                    if "alpha_id" in _rej_cols and "reason" in _rej_cols:
                        _joins.append("LEFT JOIN brain_rejected_alphas r ON r.alpha_id = b.alpha_id")
                        _rsn_exprs.append("COALESCE(UPPER(r.reason), '')")
                if _has_qa:
                    _qa_cols = {str(c[1]).lower() for c in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall() if c and len(c) > 1}
                    if "alpha_id" in _qa_cols:
                        _joins.append("LEFT JOIN qualified_alpha_archive q ON q.alpha_id = b.alpha_id")
                        if "settings_json" in _qa_cols:
                            _sett_exprs.append("COALESCE(q.settings_json, '')")
                        if "dataset_id" in _qa_cols:
                            _ds_exprs.append("COALESCE(q.dataset_id, '')")
                if _has_fr:
                    _fr_cols = {str(c[1]).lower() for c in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall() if c and len(c) > 1}
                    if "alpha_id" in _fr_cols:
                        _joins.append("LEFT JOIN funnel_reference_db f ON f.alpha_id = b.alpha_id")
                        if "settings_json" in _fr_cols:
                            _sett_exprs.append("COALESCE(f.settings_json, '')")
                        if "dataset_id" in _fr_cols:
                            _ds_exprs.append("COALESCE(f.dataset_id, '')")
                        if "reason" in _fr_cols:
                            _rsn_exprs.append("COALESCE(UPPER(f.reason), '')")
                _sel_sett = "COALESCE(" + ", ".join(f"NULLIF({x}, '')" for x in _sett_exprs) + ", '{}')"
                _sel_ds = "COALESCE(" + ", ".join(f"NULLIF({x}, '')" for x in _ds_exprs) + ", '')"
                _sel_rsn = ("COALESCE(" + ", ".join(f"NULLIF({x}, '')" for x in _rsn_exprs) + ", '')") if _rsn_exprs else "''"
                _b_tv = "COALESCE(b.turnover, 0.0)" if "turnover" in _b_cols else "0.0"
                pool_rows = conn.execute(
                    f"""
                    SELECT COALESCE(b.alpha_id, ''), COALESCE(b.expression, ''), {_sel_sett}, UPPER(COALESCE(b.status, '')),
                           {_sel_rsn}, COALESCE(b.sharpe, 0.0), {_b_tv}, {_sel_ds}, {_b_reg}, {_b_dly}, {_b_pc}, {_b_sc}
                    FROM brain_candidate_pool b {' '.join(_joins)}
                    WHERE UPPER(COALESCE(b.status, '')) IN ('NEEDS_REPAIR', 'FAILED_CORR', 'FAILED_CHECKS', 'LOW_VF_STANDBY')
                      AND COALESCE(b.sharpe, 0.0) >= 1.15
                      AND COALESCE(b.expression, '') != ''
                    ORDER BY CASE WHEN UPPER(COALESCE(b.status, '')) = 'NEEDS_REPAIR' THEN 0 ELSE 1 END ASC, b.sharpe DESC
                    LIMIT 250
                    """
                ).fetchall()
                for aid, expr, sjson, st_u, fr_rsn, sh_v, tv_v, ds_id, b_reg, b_dly, b_pc, b_sc in pool_rows:
                    _ex_s = str(expr or "").strip()
                    if not _ex_s or "fnd110_kic" in _ex_s.lower() or "fnd110_calendar_year" in _ex_s.lower():
                        continue
                    try:
                        sett = json.loads(sjson) if sjson else {}
                    except ValueError:
                        sett = {}
                    if not isinstance(sett, dict):
                        sett = {}
                    if not sett.get("region") and b_reg:
                        sett["region"] = str(b_reg).strip().upper()
                    if sett.get("delay") is None and b_dly is not None:
                        sett["delay"] = int(b_dly)
                    _row_dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
                    _row_reg_u = str(sett.get("region") or "").strip().upper()
                    _ds_lo = str(ds_id or sett.get("dataset_id") or "").strip().lower()
                    if _row_reg_u == "USA" and _row_dly == 0 and _ds_lo in _d0_dead:
                        continue
                    _max_tv = 0.95 if _row_dly == 0 else 0.75
                    if float(sh_v or 0.0) > 8.0 or float(tv_v or 0.0) > _max_tv:
                        continue
                    _rsn_str = str(fr_rsn or "")
                    codes = [code for code in _all_repair_codes if code in _rsn_str]
                    if "MARGIN " in _rsn_str and "LOW_MARGIN" not in codes:
                        codes.append("LOW_MARGIN")
                    if not codes:
                        if st_u == "FAILED_CORR":
                            codes = ["PROD_CORRELATION", "SELF_CORRELATION"]
                        elif st_u in ("NEEDS_REPAIR", "FAILED_CHECKS"):
                            codes = ["IS_LADDER_SHARPE", "LOW_SUB_UNIVERSE_SHARPE", "LOW_MARGIN"]
                        else:
                            codes = ["LOW_FITNESS", "LOW_SHARPE"]
                    _aid_s = str(aid or "pool")
                    _sk = (_aid_s, _ex_s)
                    if _sk in seen_src_keys:
                        continue
                    seen_src_keys.add(_sk)
                    sources.append({
                        "alpha_id": _aid_s,
                        "expression": _ex_s,
                        "settings": sett,
                        "failed_codes": codes,
                        "dataset_id": str(ds_id or sett.get("dataset_id") or "post_mortem_repair"),
                        "prod_corr": b_pc,
                        "self_corr": b_sc,
                        "tier_prio": 0 if st_u == "NEEDS_REPAIR" else 3,
                    })
        finally:
            conn.close()

    queue = SQLiteEVPriorityQueue(q_p)
    repair_types: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    survivors: list[dict[str, Any]] = []
    repaired_items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    try:
        existing_qids = queue.existing_queue_ids(cooldown_hours=168.0) if hasattr(queue, "existing_queue_ids") else set()
        neg_hyp_ids: set[str] = set()
        exhausted_alpha_ids: set[str] = set()
        try:
            for (hid, d_json) in queue._conn.execute("SELECT hyp_id, COALESCE(detail_json, '') FROM negative_hypotheses").fetchall():
                if hid:
                    neg_hyp_ids.add(str(hid))
                if d_json:
                    try:
                        _dj = json.loads(str(d_json))
                        if isinstance(_dj, dict) and _dj.get("alpha_id"):
                            exhausted_alpha_ids.add(str(_dj["alpha_id"]))
                    except ValueError as _dj_exc:
                        import logging as _pm_lg
                        _pm_lg.getLogger(__name__).debug("negative_hypotheses detail parse skipped: %s", _dj_exc)
        except Exception:
            neg_hyp_ids = set()
        _ci_pm = None
        try:
            from worldquant_brain.corr_immune import CorrImmuneTracker
            _ci_pm = CorrImmuneTracker(db_p)
        except Exception as _ci_init_exc:
            import logging as _pm_ci_init_lg
            _pm_ci_init_lg.getLogger(__name__).debug("post_mortem CorrImmuneTracker init skipped: %s", _ci_init_exc)
        sources.sort(
            key=lambda s: (
                int(s.get("tier_prio", 9)),
                1 if str(s.get("alpha_id") or "") in exhausted_alpha_ids else 0,
            )
        )
        for src in sources:
            if len(survivors) >= int(max_repairs):
                break
            src_lr = lint_fastexpr(src["expression"], src["settings"], consultant_mode=True)
            src_errs = [str(e) for e in (src_lr.get("errors") or [])]
            if any(e.startswith(("FE04:", "FE19:", "FE22:")) for e in src_errs):
                reject_counts["PARENT_PREFILTER_FE04_FE19_FE22"] += 1
                continue
            muts = build_failure_repair_mutations(src["expression"], src["settings"], src["failed_codes"], bank)
            _src_pc = float(src.get("prod_corr") or 0.0) if src.get("prod_corr") is not None else 0.0
            _src_sc = float(src.get("self_corr") or 0.0) if src.get("self_corr") is not None else 0.0
            _src_ds_l = str(src.get("dataset_id") or "").strip().lower()
            _src_core_flds: set[str] = set()
            _pv_base_set: frozenset[str] = frozenset()
            try:
                from worldquant_brain.pre_sim_guard import _BASE_PV_FIELDS as _pm_pv_base, extract_core_fields as _pm_ecf_s
                _src_core_flds = set(_pm_ecf_s(src["expression"]))
                _pv_base_set = _pm_pv_base
            except Exception as _scf_exc:
                import logging as _pm_scf_lg
                _pm_scf_lg.getLogger(__name__).debug("src core fields skipped: %s", _scf_exc)
            for tag, m_expr, m_sett in muts:
                if len(survivors) >= int(max_repairs):
                    break
                if (_src_pc >= 0.80 or _src_sc >= 0.80) and tag != "FIX_OLD_SIM_REFRESH":
                    _mut_ds_l = str(m_sett.get("dataset_id") or _src_ds_l).strip().lower()
                    _mut_core_flds = set(_src_core_flds)
                    try:
                        from worldquant_brain.pre_sim_guard import extract_core_fields as _pm_ecf_m
                        _mut_core_flds = set(_pm_ecf_m(m_expr))
                    except Exception as _mcf_exc:
                        import logging as _pm_mcf_lg
                        _pm_mcf_lg.getLogger(__name__).debug("mut core fields skipped: %s", _mcf_exc)
                    _src_non_pv = _src_core_flds - _pv_base_set
                    _mut_non_pv = _mut_core_flds - _pv_base_set
                    if _mut_ds_l == _src_ds_l and _mut_non_pv == _src_non_pv:
                        reject_counts["HARD_CORR_80_NO_DS_SWAP"] += 1
                        continue
                reg = str(m_sett.get("region") or "USA").upper()
                dly = int(m_sett.get("delay") if m_sett.get("delay") is not None else 1)
                try:
                    from worldquant_brain.alpha_miner import extract_expression_skeleton as _pm_ees
                    _skel_dedup = _pm_ees(m_expr)
                except Exception:
                    _skel_dedup = m_expr
                try:
                    from worldquant_brain.pre_sim_guard import extract_core_fields as _pm_ecf_d
                    _flds_dedup = ",".join(sorted(_pm_ecf_d(m_expr)))
                except Exception:
                    _flds_dedup = ""
                key = (
                    f"{reg}|{dly}|{m_sett.get('neutralization', '')}|{m_sett.get('decay', '')}|"
                    f"{m_sett.get('truncation', '')}|{m_sett.get('simulationMode', '')}|{_skel_dedup}|{_flds_dedup}"
                )
                if key in seen_keys:
                    reject_counts["DUPLICATE"] += 1
                    continue
                seen_keys.add(key)
                qid = f"pm_{hashlib.sha1((src['alpha_id'] + '|' + tag + '|' + key).encode('utf-8')).hexdigest()[:16]}"
                if qid in existing_qids:
                    reject_counts["ALREADY_QUEUED"] += 1
                    continue
                if qid in neg_hyp_ids:
                    reject_counts["NEGATIVE_HYP_SKIPPED"] += 1
                    continue

                lr = lint_fastexpr(m_expr, m_sett, consultant_mode=True)
                if not lr.get("ok"):
                    reject_counts["LINT_FAIL"] += 1
                    queue.record_negative(qid, "POST_MORTEM", "LINT_FAIL", expression=m_expr, region=reg, detail={"tag": tag, "alpha_id": src["alpha_id"]})
                    continue

                _core_sig = ",".join(sorted(extract_core_fields(m_expr))[:3]) if "extract_core_fields" in globals() else ""
                if not _core_sig:
                    try:
                        from worldquant_brain.pre_sim_guard import extract_core_fields as _pm_ecf
                        _core_sig = ",".join(sorted(_pm_ecf(m_expr))[:3])
                    except Exception:
                        _core_sig = ""
                _dom_key = (reg, str(m_sett.get("neutralization") or "").strip().upper(), _core_sig)
                pruner = pruners_by_domain.setdefault(_dom_key, ASTFamilyPruner(max_similarity=0.80))
                if tag != "FIX_OLD_SIM_REFRESH":
                    ok_ast, sim, matched = pruner.check(m_expr)
                    if not ok_ast:
                        reject_counts["AST_SIMILAR"] += 1
                        queue.record_negative(qid, "POST_MORTEM", "AST_SIMILAR", expression=m_expr, region=reg, detail={"sim": sim, "matched": matched, "tag": tag, "alpha_id": src["alpha_id"]})
                        continue

                    g_res = guard.evaluate(m_expr, m_sett)
                    if not g_res.get("passed"):
                        gr = str(g_res.get("blocked_gate") or "PRESIM_BLOCK")
                        reject_counts["PRESIM_GUARD"] += 1
                        queue.record_negative(qid, "POST_MORTEM", f"PRESIM_GUARD:{gr}", expression=m_expr, region=reg, detail={"tag": tag, "alpha_id": src["alpha_id"]})
                        continue

                _src_ds = str(src.get("dataset_id") or "post_mortem_repair")
                sr = score_alpha_with_surrogate(m_expr, region=reg, dataset_id=_src_ds, delay=dly)
                pp = _safe_float(sr.get("pass_prob"), 0.0)
                _raw_cr = sr.get("corr_risk_prob")
                cr = 0.0 if _raw_cr is None else _safe_float(_raw_cr, 1.0)
                _eff_corr_thr = resolve_effective_corr_threshold(_safe_float(max_corr_risk, 0.70), sr)
                _enforce_corr_gate = (
                    tag != "FIX_OLD_SIM_REFRESH"
                    and bool(sr.get("surrogate_active"))
                    and (sr.get("corr_gate_trusted") is not False)
                )
                if _enforce_corr_gate and cr >= _eff_corr_thr:
                    reject_counts["SURROGATE_CORR_HIGH"] += 1
                    queue.record_negative(qid, "POST_MORTEM", "SURROGATE_CORR_HIGH", expression=m_expr, region=reg, detail={"tag": tag, "corr_risk_prob": cr, "eff_thr": _eff_corr_thr, "alpha_id": src["alpha_id"]})
                    continue
                if tag != "FIX_OLD_SIM_REFRESH" and _ci_pm is not None:
                    try:
                        _pm_blocked, _pm_reason = _ci_pm.should_block_candidate(
                            reg,
                            m_expr,
                            is_rescue=True,
                            neutralization=str(m_sett.get("neutralization") or ""),
                        )
                        if _pm_blocked:
                            reject_counts["CORR_IMMUNE_BLOCKED"] += 1
                            queue.record_negative(
                                qid,
                                "POST_MORTEM",
                                "CORR_IMMUNE_BLOCKED",
                                expression=m_expr,
                                region=reg,
                                detail={"tag": tag, "reason": _pm_reason, "alpha_id": src["alpha_id"]},
                            )
                            continue
                    except Exception as _ci_pm_exc:
                        import logging as _pm_ci_lg
                        _pm_ci_lg.getLogger(__name__).debug("post_mortem CorrImmuneTracker check skipped: %s", _ci_pm_exc)

                pdef = 2.40 if (reg == "USA" and dly == 0) else (1.6 if reg != "USA" else 0.7)
                rval = 1.35 if (reg == "USA" and dly == 0) else (1.3 if reg != "USA" else 1.0)
                ev = compute_candidate_ev_score(pp, cr, pyramid_deficit=pdef, region_unlock_value=rval)
                est_sec = 18.0 if reg in ("ASI", "JPN") else 12.0
                pruner.add(m_expr, item_id=qid)
                repair_types[tag] += 1
                repaired_items.append({
                    "alpha_id": src["alpha_id"],
                    "queue_id": qid,
                    "tag": tag,
                    "region": reg,
                    "delay": dly,
                    "status": "QUEUED",
                })
                survivors.append({
                    "queue_id": qid,
                    "expression": m_expr,
                    "region": reg,
                    "delay": dly,
                    "dataset_id": _src_ds,
                    "settings": m_sett,
                    "pass_prob": pp,
                    "corr_risk_prob": cr,
                    "ev_score": ev,
                    "estimated_sec": est_sec,
                    "ev_per_sec": ev / est_sec,
                    "source": f"POST_MORTEM:{tag}",
                    "skeleton_hash": skeleton_hash(m_expr),
                })
        enqueued = queue.enqueue_batch(survivors) if survivors else 0
        qstats = queue.stats()
    finally:
        queue.close()

    report = {
        "schema_version": 1,
        "updated_at_utc": _utc_now_iso(),
        "sources_scanned": len(sources),
        "bank_factors": bank.factor_count,
        "survivors_count": len(survivors),
        "enqueued_changes": int(enqueued),
        "repair_types": dict(repair_types),
        "reject_counts": dict(reject_counts),
        "repaired_items": repaired_items,
        "queue_stats": qstats,
    }
    if out_report_path is not None:
        _atomic_write_json(Path(out_report_path), report)
    return report
