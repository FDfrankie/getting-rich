"""P109 Near-Miss Auto-Rescue Escalator & Offline Cooldown 10-Region Prescreen Engine."""
from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

_logger = logging.getLogger(__name__)

# 12 Previously Idle Gold-Exclusive Operators now activated in P109
P109_GOLD_IDLE_OPERATORS: tuple[str, ...] = (
    "vec_count",
    "vec_max",
    "vec_min",
    "vec_range",
    "vec_stddev",
    "inst_pnl",
    "equal",
    "not_equal",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
)

# 20 Previously Idle High-Value Cross-Region Datasets from Consultant Blueprint
P109_CROSS_REGION_DATASETS: tuple[str, ...] = (
    "analyst14",
    "analyst37",
    "analyst69",
    "fundamental65",
    "fundamental94",
    "insider",
    "macro38",
    "model25",
    "model26",
    "model77",
    "model109",
    "other",
    "other176",
    "other401",
    "other423",
    "other463",
    "pv1",
    "risk62",
    "risk69",
    "risk72",
)

P109_GOLD_OPERATOR_TEMPLATES: tuple[str, ...] = (
    # Vector dispersion / range / count templates (Gold-exclusive)
    "group_rank(ts_zscore(vec_stddev({vec_f}), 60), subindustry)",
    "group_rank(ts_rank(vec_max({vec_f}) - vec_min({vec_f}), 120), subindustry)",
    "rank(vec_range({vec_f}) / (abs(vec_avg({vec_f})) + 0.001))",
    "ts_decay_linear(rank(vec_count({vec_f}) * ts_delta(close, 5)), 6)",
    # Inst PnL adaptive feedback gating (Gold-exclusive)
    "trade_when(greater(ts_mean(inst_pnl({sig}), 20), 0), {sig}, -1)",
    # Low-turnover conditional gate using Gold comparison operators
    "trade_when(greater_equal(ts_rank(ts_std_dev(returns, 20), 63), 0.5), ts_decay_linear({sig}, 6), -1)",
    "trade_when(less(abs(ts_zscore(volume, 20)), 2.5), hump({sig}, 0.01), -1)",
)


def _norm_skel(expr: str) -> str:
    return re.sub(r"\b\d+(?:\.\d+)?\b", "N", re.sub(r"\s+", "", str(expr or "")))


def build_near_miss_rescue_mutations(
    expression: str,
    *,
    sharpe: float = 0.0,
    fitness: float = 0.0,
    turnover: float = 0.20,
    fail_reason: str = "",
    region: str = "USA",
) -> list[dict[str, str]]:
    """Generate targeted BRAIN playbook rescue mutations for NEAR_MISS and strong-negative sign-flip gems."""
    expr = str(expression or "").strip()
    sh_val = float(sharpe or 0.0)
    fit_val = float(fitness or 0.0)
    reg_u = str(region or "USA").strip().upper() or "USA"
    if not expr:
        return []
    out: list[dict[str, str]] = []
    if sh_val < 0.0:
        # Strong negative edge (-1.35 or stronger; >=1.65 magnitude required in asymmetric KOR/TWN)
        min_neg_mag = 1.65 if reg_u in {"KOR", "TWN"} else 1.35
        if abs(sh_val) < min_neg_mag or fit_val > -0.75:
            return []
        neg_expr = expr[2:-1].strip() if (expr.startswith("-(") and expr.endswith(")")) else (expr[1:].strip() if expr.startswith("-") else f"-({expr})")
        out.append({"strategy": "neg_sign_flip", "expression": neg_expr})
        if reg_u == "CHN":
            out.append({"strategy": "chn_robust_sign_flip", "expression": f"if_else(abs(returns) < 0.095, {neg_expr}, nan)"})
        if "ts_decay_linear(" not in neg_expr:
            out.append({"strategy": "neg_flip_decay6", "expression": f"ts_decay_linear(({neg_expr}), 6)"})
        return out
    reason_u = str(fail_reason or "").upper()

    # 1. High-turnover ladder (turnover > 0.25 -> decay -> hump -> target_tvr)
    if float(turnover or 0.0) > 0.22 or "TURNOVER" in reason_u or "FITNESS" in reason_u:
        if "ts_decay_linear(" not in expr:
            out.append({"strategy": "tvr_decay6", "expression": f"ts_decay_linear(({expr}), 6)"})
        if "hump(" not in expr:
            out.append({"strategy": "tvr_hump01", "expression": f"hump(({expr}), 0.01)"})
        if "ts_target_tvr_decay(" not in expr:
            out.append({"strategy": "tvr_target15", "expression": f"ts_target_tvr_decay(({expr}), lambda_min=0, lambda_max=1, target_tvr=0.15)"})

    # 2. Volatility regime gate (Fitness in [0.85, 0.99] with strong Sharpe)
    if "trade_when(" not in expr:
        out.append(
            {
                "strategy": "vol_regime_gate",
                "expression": f"trade_when(greater(ts_rank(ts_std_dev(returns, 20), 63), 0.5), ({expr}), -1)",
            }
        )

    # 3. Correlation breaker (FAILED_CORR >= 0.70)
    if "CORR" in reason_u or float(sharpe or 0.0) >= 1.45:
        if "vector_neut(" not in expr:
            out.append(
                {
                    "strategy": "corr_breaker_vneut",
                    "expression": f"vector_neut(({expr}), ts_rank(ts_std_dev(returns, 20), 60))",
                }
            )

    return out


def load_near_miss_rescue_batch(
    db_path: str | Path,
    *,
    limit: int = 20,
    min_sharpe: float = 1.20,
    min_fitness: float = 0.75,
) -> list[dict[str, Any]]:
    """Load NEAR_MISS alphas from SQLite and return deduplicated, once-per-variant rescue simulation jobs."""
    from datetime import datetime, timezone

    db_p = Path(db_path)
    if not db_p.exists():
        return []
    jobs: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    try:
        conn = sqlite3.connect(str(db_p), timeout=5.0)
    except Exception as exc:
        _logger.debug("load_near_miss_rescue_batch open failed: %s", exc)
        return []
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS near_miss_rescue_history "
                "(rescue_hash TEXT PRIMARY KEY, expression TEXT NOT NULL, region TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            tried_history = {
                str(r[0]) for r in conn.execute("SELECT rescue_hash FROM near_miss_rescue_history").fetchall() if r[0]
            }
        except Exception:
            tried_history = set()
        src_rows: list[tuple[str, float, float, float, str, str]] = []
        if "alphas" in tables:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(alphas)").fetchall()}
            if {"expression", "sharpe", "fitness"}.issubset(cols):
                reg_col = "COALESCE(UPPER(region), 'USA')" if "region" in cols else "'USA'"
                # P111: prioritize recent 14-day near-misses over stale legacy rows
                recency_sql = "(CASE WHEN COALESCE(created_at, '') >= datetime('now', '-14 days') THEN 0 ELSE 1 END) ASC, " if "created_at" in cols else ""
                tv_col = "COALESCE(turnover, 0.20)" if "turnover" in cols else "0.20"
                st_col = "COALESCE(UPPER(status), '')" if "status" in cols else "''"
                q = conn.execute(
                    f"""
                    SELECT expression, sharpe, fitness, {tv_col}, {reg_col}, {st_col}
                    FROM alphas
                    WHERE ((sharpe >= ? AND fitness >= ? AND fitness < 1.05)
                       OR (sharpe <= -1.35 AND fitness <= -0.75)
                       OR {st_col} IN ('NEAR_MISS', 'FAILED_CORR'))
                      AND UPPER(COALESCE({reg_col}, 'USA')) != 'AMR'
                    ORDER BY {recency_sql}ABS(fitness) DESC, ABS(sharpe) DESC
                    LIMIT ?
                    """,
                    (float(min_sharpe), float(min_fitness), max(10, int(limit) * 3)),
                ).fetchall()
                src_rows.extend((str(r[0] or ""), float(r[1] or 0.0), float(r[2] or 0.0), float(r[3] or 0.2), str(r[4] or "USA"), str(r[5] or "")) for r in q)
        if "funnel_reference_db" in tables:
            import json as _json
            ref_rows = conn.execute(
                """
                SELECT expression, sharpe, fitness, turnover, settings_json, outcome
                FROM funnel_reference_db
                WHERE sharpe IS NOT NULL AND fitness IS NOT NULL
                  AND ((sharpe >= ? AND fitness >= ? AND fitness < 1.05)
                       OR (sharpe <= -1.35 AND fitness <= -0.75))
                  AND UPPER(COALESCE(outcome, '')) NOT IN ('PASSED', 'SUBMITTED')
                ORDER BY ABS(sharpe) DESC, ABS(fitness) DESC
                LIMIT ?
                """,
                (float(min_sharpe), float(min_fitness), max(10, int(limit) * 3)),
            ).fetchall()
            for rexpr, rsh, rfit, rtv, rsj, routc in ref_rows:
                try:
                    r_reg = str((_json.loads(rsj or "{}") or {}).get("region") or "USA").strip().upper() or "USA"
                except Exception:
                    r_reg = "USA"
                if r_reg != "AMR":
                    src_rows.append((str(rexpr or ""), float(rsh or 0.0), float(rfit or 0.0), float(rtv or 0.20), r_reg, str(routc or "")))
        try:
            from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
        except Exception:
            sanitize_regional_sim_settings = None  # type: ignore[assignment]
        now_iso = datetime.now(timezone.utc).isoformat()
        new_hist: list[tuple[str, str, str, str]] = []
        for expr, sh, fit, tv, reg, st in src_rows:
            if str(reg or "").strip().upper() == "AMR":
                continue
            for mut in build_near_miss_rescue_mutations(expr, sharpe=sh, fitness=fit, turnover=tv, fail_reason=st, region=reg):
                m_expr = mut["expression"]
                try:
                    from worldquant_brain.fastexpr_linter import lint_fastexpr
                    from worldquant_brain.two_stage_funnel import contains_locked_above_gold_operator
                    if contains_locked_above_gold_operator(m_expr) or not lint_fastexpr(m_expr, {"region": reg, "delay": 1}, consultant_mode=True).get("ok", False):
                        continue
                except Exception as _lint_exc:
                    _logger.debug("Near-miss lint check skipped for %s: %s", m_expr, _lint_exc)
                h = hashlib.sha256(f"{reg}|{_norm_skel(m_expr)}".encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes or h in tried_history:
                    continue
                seen_hashes.add(h)
                new_hist.append((h, m_expr, reg, now_iso))
                sett = {"region": reg, "delay": 1, "simulationMode": "FULL"}
                if sanitize_regional_sim_settings is not None:
                    try:
                        sett = sanitize_regional_sim_settings(sett, consultant_mode=True, quick_mode=False)
                        sett["simulationMode"] = "FULL"
                    except Exception:
                        pass
                jobs.append(
                    {
                        "expression": m_expr,
                        "region": reg,
                        "stage": "STAGE2_FULL_NEAR_MISS",
                        "dataset_id": f"near_miss_rescue_{mut['strategy']}",
                        "probe": f"p109_rescue_{mut['strategy']}_sh{sh:.2f}",
                        "settings": sett,
                    }
                )
                if len(jobs) >= max(1, int(limit)):
                    break
            if len(jobs) >= max(1, int(limit)):
                break
        if new_hist:
            try:
                conn.executemany(
                    "INSERT OR IGNORE INTO near_miss_rescue_history (rescue_hash, expression, region, created_at) VALUES (?, ?, ?, ?)",
                    new_hist,
                )
                conn.commit()
            except Exception:
                pass
    except Exception as exc:
        _logger.warning("load_near_miss_rescue_batch query warning: %s", exc)
    finally:
        conn.close()
    return jobs


def _build_offline_pv_candidates(
    region: str,
    *,
    max_candidates: int = 32,
    seed_offset: int = 0,
) -> list[str]:
    """Generate diverse pure-PV FastExpr candidates for zero-API offline prescreening."""
    reg_u = str(region or "USA").strip().upper() or "USA"
    out: list[str] = []
    seen: set[str] = set()

    def _add(expr: str) -> None:
        s = " ".join(str(expr or "").strip().split())
        if s and s not in seen and len(out) < max_candidates:
            seen.add(s)
            out.append(s)

    # 1. Diverse domain PV formulas
    try:
        from worldquant_brain.alpha_template_expander import generate_diverse_domain_candidate
        from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
        for _ in range(max(12, max_candidates // 2)):
            cand = generate_diverse_domain_candidate()
            e = str((cand or {}).get("expression") or "").strip()
            if e and is_pure_pv_fastexpr(e):
                _add(e)
    except Exception:
        pass

    # 2. Pure-PV KB runtime seeds
    try:
        from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
        from worldquant_brain.two_stage_funnel import load_compiled_kb_runtime_seeds
        for kb_e in load_compiled_kb_runtime_seeds(max_seeds=80, offset=seed_offset, power_pool_only=True):
            if len(out) >= max_candidates:
                break
            if is_pure_pv_fastexpr(kb_e):
                _add(kb_e)
    except Exception:
        pass

    # 3. Region-aware baseline PV library
    baselines = (
        "ts_decay_linear(group_rank(-ts_zscore(close / vwap, 20), subindustry), 6)",
        "group_neutralize(rank(-ts_delta(close, 5)) * rank(volume / ts_mean(volume, 20)), industry)",
        "ts_decay_linear(rank(vwap / close - 1), 6)",
        "group_rank(-ts_zscore(returns, 20), subindustry)",
        "trade_when(greater(ts_rank(ts_std_dev(returns, 20), 63), 0.5), rank(-ts_delta(close, 10)), -1)",
        "hump(rank(ts_corr(close, volume, 20)), 0.01)",
        "ts_decay_linear(group_rank(-ts_rank(returns, 21) * ts_std_dev(returns, 20), industry), 6)",
        "group_neutralize(rank((close - low) / (high - low + 0.000001) - 0.5), subindustry)",
    )
    if reg_u == "CHN":
        baselines = (
            "if_else(abs(returns) < 0.095, ts_decay_linear(group_rank(-ts_zscore(close / vwap, 20), sector), 8), nan)",
            "if_else(abs(returns) < 0.095, ts_decay_linear(group_neutralize(-rank(ts_rank(returns, 21)), sector), 6), nan)",
            "trade_when(volume > adv20 * 0.5, ts_decay_linear(group_rank(-ts_delta(close, 10), sector), 8), abs(returns) > 0.095)",
        ) + baselines
    for b in baselines:
        _add(b)
    return out[:max_candidates]


def run_offline_cooldown_prescreen_cycle(
    db_path: str | Path,
    *,
    regions: Sequence[str] = ("CHN", "ASI", "KOR", "TWN", "HKG", "USA", "EUR", "JPN", "IND", "GBR", "DEU", "GLB"),
    candidate_expressions: Sequence[str] | None = None,
    min_local_sharpe: float = 0.80,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """P109/P133: Continuous multi-region offline local alpha mining & DB queuing when BRAIN session is expired or throttled."""
    from worldquant_brain.consultant_rules import get_region_profile
    from worldquant_brain.local_alpha_prescreener import (
        enqueue_prescreened_candidates,
        prescreen_candidates,
    )
    from worldquant_brain.local_cs_screener import attach_panel_groups, load_panel_for_region

    summary: dict[str, Any] = {
        "regions_checked": 0,
        "panels_ready": 0,
        "accepted": 0,
        "enqueued": 0,
        "rejected_neg_sharpe": 0,
        "per_region": {},
    }
    for r_idx, reg in enumerate(regions):
        reg_u = str(reg or "USA").upper()
        if reg_u == "AMR":
            continue
        summary["regions_checked"] += 1
        panel = load_panel_for_region(reg_u, allow_download=False)
        if not panel:
            summary["per_region"][reg_u] = {"status": "NO_LOCAL_PANEL", "accepted": 0, "enqueued": 0}
            continue
        panel = attach_panel_groups(panel)
        summary["panels_ready"] += 1
        exprs = (
            list(candidate_expressions)
            if candidate_expressions is not None
            else _build_offline_pv_candidates(reg_u, max_candidates=28, seed_offset=seed_offset + r_idx * 17)
        )
        prof = get_region_profile(reg_u)
        neut = str(prof.preferred_neutralizations[0] if prof.preferred_neutralizations else "SUBINDUSTRY")
        eff_sh = max(float(min_local_sharpe), 1.05 if reg_u == "CHN" else 0.80)
        eff_fit = 0.60 if reg_u == "CHN" else 0.50
        res_list = prescreen_candidates(
            exprs,
            panel,
            min_sharpe=eff_sh,
            min_fitness=eff_fit,
            min_turnover=0.02,
            max_turnover=0.60,
            max_self_corr=0.55,
            bypass_non_pv=False,
            require_half_split_consistency=True,
            cost_bps=1.5,
            region=reg_u,
            neutralization=neut,
            auto_flip_strong_negative=True,
        )
        # P118_NESTED_LOCAL_SHARPE_GUARD: Enforce strictly positive local_sharpe > 0.0 fail-closed
        pos_res = [r for r in res_list if r.passed and not r.bypassed_non_pv and r.local_sharpe > 0.0]
        enq = 0
        if pos_res and db_path:
            try:
                enq = enqueue_prescreened_candidates(db_path, pos_res, region=reg_u, delay=1)
            except Exception as _enq_exc:
                _logger.debug("Offline cycle enqueue failed for %s: %s", reg_u, _enq_exc)
        summary["accepted"] += len(pos_res)
        summary["enqueued"] += int(enq)
        summary["rejected_neg_sharpe"] += max(0, len(exprs) - len(pos_res))
        summary["per_region"][reg_u] = {"status": "SCREENED", "accepted": len(pos_res), "enqueued": int(enq)}
    return summary
