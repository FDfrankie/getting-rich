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
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.d0_and_ast_engine import ASTFamilyPruner, SQLiteEVPriorityQueue, skeleton_hash
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import score_alpha_with_surrogate
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard

_DEFAULT_UNIVERSE_BY_REGION: dict[str, str] = {
    "USA": "TOP3000",
    "EUR": "TOP2500",
    "GLB": "TOP3000",
    "ASI": "MINVOL1M",
    "JPN": "TOP1600",
    "CHN": "TOP2000U",
    "IND": "TOP500",
    "GBR": "TOP1200",
    "DEU": "TOP300",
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
    base_s.setdefault("universe", _DEFAULT_UNIVERSE_BY_REGION.get(reg, "TOP500"))
    base_s.setdefault("instrumentType", "EQUITY")
    base_s.setdefault("pasteurization", "ON")
    base_s.setdefault("unitHandling", "VERIFY")
    base_s.setdefault("nanHandling", "ON")
    base_s.setdefault("language", "FASTEXPR")
    if reg in ("ASI", "JPN", "CHN", "KOR", "TWN", "HKG"):
        base_s["maxTrade"] = "ON"

    codes_u = {str(c or "").strip().upper() for c in failed_codes}
    muts: list[tuple[str, str, dict[str, Any]]] = []

    if "LOW_ROBUST_UNIVERSE_SHARPE" in codes_u or "LOW_SUB_UNIVERSE_SHARPE" in codes_u:
        s1 = dict(base_s)
        s1["neutralization"] = "SUBINDUSTRY"
        s1["truncation"] = min(0.04, float(s1.get("truncation") or 0.04))
        s1["decay"] = max(6, int(s1.get("decay") or 4))
        m_expr = expr if _has_wrapper(expr, "group_neutralize") else f"group_neutralize(winsorize(zscore({expr}), std=3.0), subindustry)"
        muts.append(("FIX_ROBUST_UNIV_GROUP_NEUT", m_expr, s1))

    if "PROD_CORRELATION" in codes_u or "SELF_CORRELATION" in codes_u or "CLUSTER_TEST" in codes_u:
        crowd = bank.evaluate_crowding(expr, region=reg)
        ortho = bank.auto_orthogonalize(expr, crowd.get("matched_expression") or "ts_zscore(returns, 20)")
        s2 = dict(base_s)
        s2["neutralization"] = "CROWDING" if reg in ("USA", "EUR", "GLB", "ASI", "JPN") else "STATISTICAL"
        s2["truncation"] = 0.03
        s2["decay"] = max(6, int(s2.get("decay") or 4))
        muts.append(("FIX_CORR_ORTHO_CROWDING", ortho, s2))

    if "CONCENTRATED_WEIGHT" in codes_u:
        s3 = dict(base_s)
        s3["truncation"] = 0.025
        m_expr = expr if _has_wrapper(expr, "winsorize") else f"winsorize(zscore({expr}), std=2.5)"
        muts.append(("FIX_CONC_WEIGHT_WINSOR25", m_expr, s3))

    if "HIGH_TURNOVER" in codes_u:
        s4 = dict(base_s)
        s4["decay"] = max(10, int(s4.get("decay") or 4))
        _has_tvr_wrap = (
            _has_wrapper(expr, "ts_decay_linear")
            or _has_wrapper(expr, "hump")
            or _has_wrapper(expr, "ts_target_tvr_decay")
        )
        m_expr = _replace_short_window(expr, min_win=20) if _has_tvr_wrap else f"hump(ts_decay_linear({expr}, 8), hump=0.003)"
        muts.append(("FIX_HIGH_TVR_DECAY8_HUMP", m_expr, s4))

    if "IS_LADDER_SHARPE" in codes_u or "LOW_2Y_SHARPE" in codes_u:
        s5 = dict(base_s)
        s5["decay"] = max(8, int(s5.get("decay") or 4))
        slow_expr = _replace_short_window(expr, min_win=20)
        if not _has_wrapper(slow_expr, "ts_decay_linear"):
            slow_expr = f"winsorize(zscore(ts_decay_linear({slow_expr}, 10)), std=3.0)"
        muts.append(("FIX_LADDER_DUAL_HORIZON", slow_expr, s5))

    if "LOW_DURATION" in codes_u:
        s6 = dict(base_s)
        s6["decay"] = max(8, int(s6.get("decay") or 4))
        s6["truncation"] = min(0.04, float(s6.get("truncation") or 0.04))
        dur_expr = expr if _has_wrapper(expr, "ts_decay_linear") else f"winsorize(zscore(ts_decay_linear(ts_backfill({expr}, 60), 12)), std=3.0)"
        muts.append(("FIX_LOW_DURATION_BACKFILL12", dur_expr, s6))

    if "OLD_SIMULATION" in codes_u and not ({"PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST"} & codes_u):
        s7 = dict(base_s)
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
    pruner = ASTFamilyPruner(max_similarity=0.80)
    guard = PreSimSevenGateGuard(vault_path=vp_p if vp_p.is_file() else None, feedback_path=fb_p if fb_p.is_file() else None)
    sources: list[dict[str, Any]] = []
    fail_exprs_for_seed: list[str] = []

    if fb_p.is_file():
        fb = json.loads(fb_p.read_text(encoding="utf-8-sig"))
        for row in fb.get("recent_failures") or []:
            if isinstance(row, Mapping) and row.get("expression"):
                fail_exprs_for_seed.append(str(row["expression"]))
                sources.append({
                    "alpha_id": str(row.get("alpha_id") or "fb"),
                    "expression": str(row["expression"]),
                    "settings": dict(row.get("settings") or {"region": row.get("region") or "USA", "delay": 1}),
                    "failed_codes": list(row.get("failed_codes") or []),
                })

    if db_p.is_file():
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=5.0)
        try:
            rows = conn.execute(
                """
                SELECT COALESCE(alpha_id, ''), expression, COALESCE(settings_json, '{}'), COALESCE(UPPER(reason), '')
                FROM funnel_reference_db
                WHERE outcome IN ('NEAR_MISS', 'SUBMIT_FAILED')
                  AND updated_at >= datetime('now', '-72 hours')
                  AND expression IS NOT NULL AND expression != ''
                ORDER BY sharpe DESC
                LIMIT 60
                """
            ).fetchall()
            for aid, expr, sjson, rsn in rows:
                try:
                    sett = json.loads(sjson) if sjson else {}
                except ValueError:
                    sett = {}
                codes = [
                    code for code in (
                        "LOW_ROBUST_UNIVERSE_SHARPE", "LOW_SUB_UNIVERSE_SHARPE",
                        "PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST",
                        "CONCENTRATED_WEIGHT", "HIGH_TURNOVER", "IS_LADDER_SHARPE", "LOW_2Y_SHARPE",
                        "LOW_DURATION", "OLD_SIMULATION", "LOW_RETURNS",
                    )
                    if code in str(rsn or "")
                ]
                if codes:
                    sources.append({"alpha_id": str(aid or "nm"), "expression": str(expr), "settings": sett, "failed_codes": codes})
        finally:
            conn.close()

    pruner.seed_failed(fail_exprs_for_seed[:120], prefix="PM_ORIG")
    queue = SQLiteEVPriorityQueue(q_p)
    repair_types: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    survivors: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    try:
        for src in sources:
            if len(survivors) >= int(max_repairs):
                break
            muts = build_failure_repair_mutations(src["expression"], src["settings"], src["failed_codes"], bank)
            for tag, m_expr, m_sett in muts:
                if len(survivors) >= int(max_repairs):
                    break
                reg = str(m_sett.get("region") or "USA").upper()
                dly = int(m_sett.get("delay") if m_sett.get("delay") is not None else 1)
                key = f"{reg}|{dly}|{m_expr}"
                if key in seen_keys:
                    reject_counts["DUPLICATE"] += 1
                    continue
                seen_keys.add(key)
                qid = f"pm_{hashlib.sha1((src['alpha_id'] + '|' + tag + '|' + key).encode('utf-8')).hexdigest()[:16]}"

                lr = lint_fastexpr(m_expr, m_sett, consultant_mode=True)
                if not lr.get("ok"):
                    reject_counts["LINT_FAIL"] += 1
                    queue.record_negative(qid, "POST_MORTEM", "LINT_FAIL", expression=m_expr, region=reg, detail={"tag": tag})
                    continue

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

                sr = score_alpha_with_surrogate(m_expr, region=reg, dataset_id="post_mortem_repair", delay=dly)
                pp = float(sr.get("pass_prob") or 0.0)
                cr = float(sr.get("corr_risk_prob") or 0.0)
                if cr >= max_corr_risk:
                    reject_counts["SURROGATE_CORR_HIGH"] += 1
                    queue.record_negative(qid, "POST_MORTEM", "SURROGATE_CORR_HIGH", expression=m_expr, region=reg, detail={"tag": tag, "corr_risk_prob": cr})
                    continue

                pdef = 1.6 if reg != "USA" else (1.5 if dly == 0 else 0.7)
                rval = 1.3 if reg != "USA" else 1.0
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
