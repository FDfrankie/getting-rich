from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from worldquant_brain.ai_tuned_pool_loader import compute_candidate_ev_score
from worldquant_brain.consultant_rules import get_region_profile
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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


_SHORT_WIN_OPS_RE = re.compile(r"\b(ts_delta|ts_rank|ts_zscore|ts_mean|ts_std_dev)\s*\(([^()]+),\s*([1-9]|1[0-9])\s*\)", re.IGNORECASE)


def _has_wrapper(expr: str, op: str) -> bool:
    return bool(re.search(rf"\b{re.escape(op.lower())}\s*\(", str(expr or "").lower()))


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


def _clamp_repair_decay(region: str, delay: int, min_decay: int, current_decay: Any) -> int:
    cur = int(current_decay) if current_decay is not None else 4
    if str(region or "").strip().upper() == "USA" and int(delay) == 0:
        return min(4, max(0, cur))
    return max(int(min_decay), cur)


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
    dly = int(settings.get("delay") if settings.get("delay") is not None else 1)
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

    if "LOW_ROBUST_UNIVERSE_SHARPE" in codes_u or "LOW_SUB_UNIVERSE_SHARPE" in codes_u:
        s1 = dict(base_s)
        s1["neutralization"] = _pick_supported_neutralization(reg, ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"))
        s1["truncation"] = min(0.04, float(s1.get("truncation") or 0.04))
        s1["decay"] = _clamp_repair_decay(reg, dly, 6, s1.get("decay"))
        m_expr = expr if (has_semicolon or _has_wrapper(expr, "group_neutralize") or _heavy_cnt >= 5) else f"group_neutralize(winsorize(zscore({expr}), std=3.0), subindustry)"
        muts.append(("FIX_ROBUST_UNIV_GROUP_NEUT", m_expr, s1))

    if "PROD_CORRELATION" in codes_u or "SELF_CORRELATION" in codes_u or "CLUSTER_TEST" in codes_u:
        crowd = bank.evaluate_crowding(expr, region=reg)
        ortho = expr if has_semicolon else bank.auto_orthogonalize(expr, crowd.get("matched_expression") or "ts_zscore(returns, 20)")
        s2 = dict(base_s)
        _neut_cands = ("CROWDING", "STATISTICAL", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET")
        s2["neutralization"] = _pick_supported_neutralization(reg, _neut_cands, exclude=orig_neut)
        s2["truncation"] = 0.03
        s2["decay"] = _clamp_repair_decay(reg, dly, 6, s2.get("decay"))
        muts.append(("FIX_CORR_ORTHO_CROWDING", ortho, s2))
        if not has_semicolon:
            _vneut_expr = ortho if (_has_wrapper(ortho, "vector_neut") or _heavy_cnt >= 5) else f"vector_neut(winsorize(zscore({expr}), std=3.0), rank(ts_mean(returns, 20)))"
            s2b = dict(s2)
            s2b["neutralization"] = _pick_supported_neutralization(reg, ("STATISTICAL", "SLOW_AND_FAST", "SECTOR", "INDUSTRY", "SUBINDUSTRY"), exclude=s2["neutralization"])
            s2b["decay"] = _clamp_repair_decay(reg, dly, 8, s2b.get("decay"))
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
            muts.append(("FIX_D0_DESMOOTH_FAST_REACTION", _ds_inner, _sd0))
            if not has_semicolon and _heavy_cnt < 5:
                _so_neut = _pick_supported_neutralization(reg, ("FAST", "CROWDING", "REVERSION_AND_MOMENTUM", "INDUSTRY"), exclude=_d0_fast_neut)
                _sd0_o = dict(base_s)
                _sd0_o["neutralization"] = _so_neut
                _sd0_o["decay"] = 3
                _sd0_o["truncation"] = 0.04
                _so_expr = expr if _has_wrapper(expr, "vector_neut") else f"winsorize(zscore(vector_neut({expr}, rank(returns))), std=3.0)"
                muts.append(("FIX_D0_SHARPE_ZSCORE_ORTHO", _so_expr, _sd0_o))
            if "LOW_SUB_UNIVERSE_SHARPE" in codes_u:
                _sd0_su = dict(base_s)
                _sd0_su["neutralization"] = _pick_supported_neutralization(reg, ("CROWDING", "INDUSTRY", "FAST", "SECTOR"), exclude=orig_neut)
                _sd0_su["truncation"] = 0.03
                _sd0_su["decay"] = 3
                _su_expr = expr if (has_semicolon or _has_wrapper(expr, "winsorize")) else f"winsorize({expr}, std=2.5)"
                muts.append(("FIX_D0_SUBUNIV_ROBUST", _su_expr, _sd0_su))
        if not has_semicolon and not slow_has_tvr and _heavy_op_count(slow_expr) < 5:
            slow_expr = f"winsorize(zscore(ts_decay_linear({slow_expr}, 10)), std=3.0)"
        muts.append(("FIX_LADDER_DUAL_HORIZON", slow_expr, s5))
        if not has_semicolon and _heavy_cnt < 5 and not has_tvr_wrap and not _has_wrapper(expr, "vector_neut") and not _has_wrapper(expr, "group_neutralize"):
            _gm_expr = f"group_neutralize(winsorize(vector_neut(ts_decay_linear({_replace_short_window(expr, min_win=40)}, 8), group_mean(returns, 1, subindustry)), std=3.0), subindustry)"
            s5b = dict(s5)
            s5b["neutralization"] = _pick_supported_neutralization(reg, ("SUBINDUSTRY", "INDUSTRY", "CROWDING", "STATISTICAL"), exclude=orig_neut)
            s5b["truncation"] = min(0.04, float(s5b.get("truncation") or 0.04))
            s5b["decay"] = _clamp_repair_decay(reg, dly, 4, s5b.get("decay"))
            muts.append(("FIX_LADDER_GMEAN_NEUT_W40", _gm_expr, s5b))

    if "LOW_DURATION" in codes_u:
        s6 = dict(base_s)
        s6["decay"] = _clamp_repair_decay(reg, dly, 8, s6.get("decay"))
        s6["truncation"] = min(0.04, float(s6.get("truncation") or 0.04))
        dur_expr = expr if (has_semicolon or has_tvr_wrap or _heavy_cnt >= 5) else f"winsorize(zscore(ts_decay_linear(ts_backfill({expr}, 60), 12)), std=3.0)"
        muts.append(("FIX_LOW_DURATION_BACKFILL12", dur_expr, s6))

    if "LOW_MARGIN" in codes_u:
        s_mg = dict(base_s)
        s_mg["decay"] = _clamp_repair_decay(reg, dly, 10, s_mg.get("decay"))
        s_mg["truncation"] = min(0.04, float(s_mg.get("truncation") or 0.04))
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

    if fb_p.is_file():
        fb = json.loads(fb_p.read_text(encoding="utf-8-sig"))
        for row in fb.get("recent_failures") or []:
            if isinstance(row, Mapping) and row.get("expression"):
                sources.append({
                    "alpha_id": str(row.get("alpha_id") or "fb"),
                    "expression": str(row["expression"]),
                    "settings": dict(row.get("settings") or {"region": row.get("region") or "USA", "delay": 1}),
                    "failed_codes": list(row.get("failed_codes") or []),
                })

    if db_p.is_file():
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=5.0)
        try:
            _f_cols = {
                str(c[1]).lower()
                for c in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()
                if c and len(c) > 1 and c[1]
            }
            _ds_sel = "COALESCE(dataset_id, '')" if "dataset_id" in _f_cols else "''"
            rows = conn.execute(
                f"""
                SELECT COALESCE(alpha_id, ''), expression, COALESCE(settings_json, '{{}}'), COALESCE(UPPER(reason), ''),
                       COALESCE(sharpe, 0.0), COALESCE(turnover, 0.0), {_ds_sel}
                FROM funnel_reference_db
                WHERE outcome IN ('NEAR_MISS', 'SUBMIT_FAILED')
                  AND updated_at >= datetime('now', '-72 hours')
                  AND expression IS NOT NULL AND expression != ''
                ORDER BY
                  CASE WHEN UPPER(COALESCE(json_extract(settings_json, '$.region'), '')) = 'USA'
                        AND COALESCE(CAST(json_extract(settings_json, '$.delay') AS INTEGER), 1) = 0
                       THEN 0 ELSE 1 END ASC,
                  sharpe DESC
                LIMIT 80
                """
            ).fetchall()
            for aid, expr, sjson, rsn, sh_v, tv_v, ds_id in rows:
                _ex_l = str(expr or "").lower()
                _rsn_u = str(rsn or "").upper()
                if "fnd110_kic" in _ex_l or "fnd110_calendar_year" in _ex_l or "TURNOVER_OUT_OF_RANGE" in _rsn_u:
                    continue
                try:
                    sett = json.loads(sjson) if sjson else {}
                except ValueError:
                    sett = {}
                _row_dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
                _row_reg_u = str(sett.get("region") or "").strip().upper()
                _ds_lo = str(ds_id or sett.get("dataset_id") or "").strip().lower()
                _d0_dead = {
                    "ai_news_scores", "social_sent_score", "acquisition_model", "other545", "model68",
                    "forward_beta_risk", "event_sentiment_signals", "model267", "news_sentiment_nlp", "news_sentiment_transfer",
                }
                if _row_reg_u == "USA" and _row_dly == 0 and _ds_lo in _d0_dead:
                    continue
                _max_tv = 0.95 if _row_dly == 0 else 0.75
                if float(sh_v or 0.0) > 8.0 or float(tv_v or 0.0) > _max_tv:
                    continue
                codes = [
                    code for code in (
                        "LOW_ROBUST_UNIVERSE_SHARPE", "LOW_SUB_UNIVERSE_SHARPE",
                        "PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST",
                        "CONCENTRATED_WEIGHT", "HIGH_TURNOVER", "IS_LADDER_SHARPE", "LOW_2Y_SHARPE",
                        "LOW_DURATION", "OLD_SIMULATION", "LOW_RETURNS", "LOW_MARGIN", "LOW_FITNESS",
                    )
                    if code in _rsn_u
                ]
                if _row_reg_u == "USA" and _row_dly == 0 and float(sh_v or 0.0) >= 1.65 and "LOW_SHARPE" in _rsn_u and "LOW_SHARPE" not in codes:
                    codes.append("LOW_SHARPE")
                if codes:
                    sources.append({
                        "alpha_id": str(aid or "nm"),
                        "expression": str(expr),
                        "settings": sett,
                        "failed_codes": codes,
                        "dataset_id": str(ds_id or sett.get("dataset_id") or "post_mortem_repair"),
                    })
        finally:
            conn.close()

    queue = SQLiteEVPriorityQueue(q_p)
    repair_types: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    survivors: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    try:
        existing_qids = queue.existing_queue_ids(cooldown_hours=24.0) if hasattr(queue, "existing_queue_ids") else set()
        for src in sources:
            if len(survivors) >= int(max_repairs):
                break
            src_lr = lint_fastexpr(src["expression"], src["settings"], consultant_mode=True)
            src_errs = [str(e) for e in (src_lr.get("errors") or [])]
            if any(e.startswith(("FE04:", "FE19:", "FE22:")) for e in src_errs):
                reject_counts["PARENT_PREFILTER_FE04_FE19_FE22"] += 1
                continue
            muts = build_failure_repair_mutations(src["expression"], src["settings"], src["failed_codes"], bank)
            for tag, m_expr, m_sett in muts:
                if len(survivors) >= int(max_repairs):
                    break
                reg = str(m_sett.get("region") or "USA").upper()
                dly = int(m_sett.get("delay") if m_sett.get("delay") is not None else 1)
                key = (
                    f"{reg}|{dly}|{m_sett.get('neutralization', '')}|{m_sett.get('decay', '')}|"
                    f"{m_sett.get('truncation', '')}|{m_sett.get('simulationMode', '')}|{m_expr}"
                )
                if key in seen_keys:
                    reject_counts["DUPLICATE"] += 1
                    continue
                seen_keys.add(key)
                qid = f"pm_{hashlib.sha1((src['alpha_id'] + '|' + tag + '|' + key).encode('utf-8')).hexdigest()[:16]}"
                if qid in existing_qids:
                    reject_counts["ALREADY_QUEUED"] += 1
                    continue

                lr = lint_fastexpr(m_expr, m_sett, consultant_mode=True)
                if not lr.get("ok"):
                    reject_counts["LINT_FAIL"] += 1
                    queue.record_negative(qid, "POST_MORTEM", "LINT_FAIL", expression=m_expr, region=reg, detail={"tag": tag})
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
                        queue.record_negative(qid, "POST_MORTEM", "AST_SIMILAR", expression=m_expr, region=reg, detail={"sim": sim, "matched": matched, "tag": tag})
                        continue

                    g_res = guard.evaluate(m_expr, m_sett)
                    if not g_res.get("passed"):
                        gr = str(g_res.get("blocked_gate") or "PRESIM_BLOCK")
                        reject_counts["PRESIM_GUARD"] += 1
                        queue.record_negative(qid, "POST_MORTEM", f"PRESIM_GUARD:{gr}", expression=m_expr, region=reg, detail={"tag": tag})
                        continue

                _src_ds = str(src.get("dataset_id") or "post_mortem_repair")
                sr = score_alpha_with_surrogate(m_expr, region=reg, dataset_id=_src_ds, delay=dly)
                pp = float(sr.get("pass_prob") or 0.0)
                cr = float(sr.get("corr_risk_prob") or 0.0)
                _eff_corr_thr = resolve_effective_corr_threshold(float(max_corr_risk), sr)
                _enforce_corr_gate = (
                    tag != "FIX_OLD_SIM_REFRESH"
                    and bool(sr.get("surrogate_active"))
                    and (sr.get("corr_gate_trusted") is not False)
                )
                if _enforce_corr_gate and cr >= _eff_corr_thr:
                    reject_counts["SURROGATE_CORR_HIGH"] += 1
                    queue.record_negative(qid, "POST_MORTEM", "SURROGATE_CORR_HIGH", expression=m_expr, region=reg, detail={"tag": tag, "corr_risk_prob": cr, "eff_thr": _eff_corr_thr})
                    continue
                if tag != "FIX_OLD_SIM_REFRESH":
                    try:
                        from worldquant_brain.corr_immune import CorrImmuneTracker
                        _ci_pm = CorrImmuneTracker(db_p)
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
                                detail={"tag": tag, "reason": _pm_reason},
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
                survivors.append({
                    "queue_id": qid,
                    "expression": m_expr,
                    "region": reg,
                    "delay": dly,
                    "dataset_id": "post_mortem_repair",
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
        "queue_stats": qstats,
    }
    if out_report_path is not None:
        _atomic_write_json(Path(out_report_path), report)
    return report
