from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

from quant_core.io_utils import atomic_write_json
from worldquant_brain.ai_tuned_triage_index import _parse_region_delay, default_vault_db_path
from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    LIVE_Q4_2026_PYRAMID_MULTIPLIERS,
)
from worldquant_brain.superalpha_optimizer import (
    get_superalpha_family_weights,
    run_superalpha_optimization,
)

_logger = logging.getLogger(__name__)
_P654_PMA_HARDENING = True
_P688_PMA_NAN_AND_POOL_FALLBACK = True
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_TELEMETRY = _REPO_ROOT / "data_persistence" / "brain_account_telemetry.json"
_DEFAULT_REPORT_OUT = _REPO_ROOT / "data_persistence" / "portfolio_marginal_advisor_p586.json"
_LOCKED_GOLD_REGIONS: frozenset[str] = frozenset({"KOR", "TWN", "HKG"})
_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")
_STOP_WORDS: frozenset[str] = frozenset({
    "rank", "group_rank", "group_neutralize", "group_zscore", "ts_decay_linear",
    "ts_zscore", "ts_rank", "ts_delta", "ts_mean", "ts_std_dev", "ts_regression",
    "ts_backfill", "ts_delay", "vector_neut", "winsorize", "zscore", "scale",
    "quantile", "signed_power", "trade_when", "hump", "abs", "log", "sign",
    "max", "min", "subindustry", "industry", "sector", "market", "crowding",
    "fast", "reversion_and_momentum", "true", "false", "std", "driver", "gaussian",
})


def _extract_feature_tokens(expr: str) -> frozenset[str]:
    return frozenset(
        tok.lower()
        for tok in _TOKEN_RE.findall(str(expr or ""))
        if tok.lower() not in _STOP_WORDS and not tok.isdigit()
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter) / float(len(a | b))


def _infer_category(dataset_id: str, expr: str) -> str:
    ds_l = str(dataset_id or "").lower()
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
    if ds_l.startswith(("mac", "macro")):
        return "macro"
    ex_l = str(expr or "").lower()
    if any(k in ex_l for k in ("sales", "assets", "equity", "debt", "ebitda", "cashflow", "revenue", "fnd6_")):
        return "fundamental"
    if any(k in ex_l for k in ("close", "vwap", "volume", "returns", "adv20")):
        return "pv"
    return "other"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0, *, min_val: int | None = None) -> int:
    if val is None or isinstance(val, bool):
        out = default
    else:
        try:
            f = float(val)
            out = int(f) if math.isfinite(f) else default
        except (TypeError, ValueError):
            out = default
    if min_val is not None:
        out = max(min_val, out)
    return out


def _compute_hhi(counts: Mapping[str, int]) -> float:
    total = sum(max(0, _safe_int(v, 0)) for v in counts.values())
    if total <= 0:
        return 0.0
    return round(sum((float(_safe_int(v, 0)) / float(total)) ** 2 for v in counts.values() if _safe_int(v, 0) > 0), 4)


def build_superalpha_baskets(
    candidates: Sequence[Mapping[str, Any]],
    *,
    basket_size: int = 3,
    top_k: int = 5,
    max_pool: int = 24,
) -> list[dict[str, Any]]:
    safe_bsize = _safe_int(basket_size, 3, min_val=1)
    safe_top_k = _safe_int(top_k, 5, min_val=1)
    safe_max_pool = _safe_int(max_pool, 24, min_val=1)
    valid_cands = [c for c in candidates if isinstance(c, Mapping)]
    dedup: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for c in sorted(
        valid_cands,
        key=lambda x: (_safe_float(x.get("sharpe"), 0.0) * 0.6 + _safe_float(x.get("fitness"), 0.0) * 0.4),
        reverse=True,
    ):
        aid = str(c.get("alpha_id") or "").strip()
        if not aid or aid in seen_ids:
            continue
        toks = _extract_feature_tokens(str(c.get("expression") or ""))
        if not toks:
            continue
        seen_ids.add(aid)
        dedup.append({
            "alpha_id": aid,
            "region": str(c.get("region") or "USA").upper(),
            "delay": _safe_int(c.get("delay"), 1),
            "category": str(c.get("category") or "other").lower(),
            "sharpe": round(_safe_float(c.get("sharpe"), 0.0), 3),
            "fitness": round(_safe_float(c.get("fitness"), 0.0), 3),
            "turnover": round(_safe_float(c.get("turnover"), 0.0), 4),
            "tokens": toks,
        })
        if len(dedup) >= safe_max_pool:
            break

    if len(dedup) < safe_bsize:
        return []

    baskets: list[dict[str, Any]] = []
    for combo in combinations(dedup[:min(len(dedup), 18)], safe_bsize):
        p_jacc: list[float] = []
        for i in range(safe_bsize):
            for j in range(i + 1, safe_bsize):
                p_jacc.append(_jaccard(combo[i]["tokens"], combo[j]["tokens"]))
        avg_j = sum(p_jacc) / len(p_jacc) if p_jacc else 0.0
        max_j = max(p_jacc) if p_jacc else 0.0
        if max_j > 0.35:
            continue
        regs = {x["region"] for x in combo}
        cats = {x["category"] for x in combo}
        mean_sh = sum(x["sharpe"] for x in combo) / float(safe_bsize)
        mean_fit = sum(x["fitness"] for x in combo) / float(safe_bsize)
        rho_proxy = min(0.85, max(0.05, avg_j * 1.6))
        port_sh_proxy = mean_sh * math.sqrt(float(safe_bsize) / (1.0 + (float(safe_bsize) - 1.0) * rho_proxy))
        div_bonus = 1.0 + 0.08 * (len(regs) - 1) + 0.06 * (len(cats) - 1)
        adj_factor = max(0.25, div_bonus * (1.0 - 0.35 * avg_j))
        score = port_sh_proxy * adj_factor if port_sh_proxy >= 0.0 else port_sh_proxy / adj_factor
        baskets.append({
            "alpha_ids": [x["alpha_id"] for x in combo],
            "regions": [x["region"] for x in combo],
            "delays": [x["delay"] for x in combo],
            "categories": [x["category"] for x in combo],
            "distinct_regions": len(regs),
            "distinct_categories": len(cats),
            "mean_sharpe": round(mean_sh, 3),
            "mean_fitness": round(mean_fit, 3),
            "avg_token_jaccard": round(avg_j, 4),
            "max_token_jaccard": round(max_j, 4),
            "proxy_portfolio_sharpe": round(port_sh_proxy, 3),
            "composite_score": round(score, 4),
        })
    baskets.sort(key=lambda b: b["composite_score"], reverse=True)
    return baskets[:safe_top_k]


def analyze_portfolio_marginal_gaps(
    *,
    vault_db_path: str | Path | None = None,
    telemetry_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    v_path = Path(vault_db_path) if vault_db_path else default_vault_db_path()
    tel_p = Path(telemetry_path) if telemetry_path else _DEFAULT_TELEMETRY
    out_p = Path(output_path) if output_path else _DEFAULT_REPORT_OUT

    if not v_path.is_file():
        return {"ok": False, "error": "vault_db_missing"}

    telemetry: dict[str, Any] = {}
    if tel_p.is_file():
        try:
            _tel_raw = json.loads(tel_p.read_text(encoding="utf-8-sig"))
            telemetry = dict(_tel_raw) if isinstance(_tel_raw, Mapping) else {}
        except Exception as _tel_exc:
            _logger.debug("telemetry read skipped for %s: %s", tel_p, _tel_exc)
            telemetry = {}

    submitted: list[dict[str, Any]] = []
    archive_elites: list[dict[str, Any]] = []
    with closing(sqlite3.connect(f"file:{v_path.as_posix()}?mode=ro", uri=True, timeout=5.0)) as conn:
        conn.execute("PRAGMA busy_timeout=5000")
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if r and r[0]
        }
        if "brain_candidate_pool" in tables and "qualified_alpha_archive" in tables:
            sub_rows = conn.execute(
                """
                SELECT p.alpha_id, p.expression, p.sharpe, p.fitness, p.turnover,
                       COALESCE(q.settings_json, ''), COALESCE(q.source, '')
                FROM brain_candidate_pool p
                LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id
                WHERE UPPER(COALESCE(p.status, '')) = 'SUBMITTED'
                """
            ).fetchall()
        elif "brain_candidate_pool" in tables:
            sub_rows = conn.execute(
                """
                SELECT alpha_id, expression, sharpe, fitness, turnover, '', ''
                FROM brain_candidate_pool
                WHERE UPPER(COALESCE(status, '')) = 'SUBMITTED'
                """
            ).fetchall()
        else:
            sub_rows = []
        for aid, expr, sh, fit, to_v, sett_raw, src in sub_rows:
            reg, dly = _parse_region_delay(str(sett_raw or ""), str(expr or ""))
            cat = _infer_category(str(src or ""), str(expr or ""))
            submitted.append({
                "alpha_id": str(aid),
                "expression": str(expr or ""),
                "region": reg,
                "delay": dly,
                "category": cat,
                "sharpe": _safe_float(sh, 0.0),
                "fitness": _safe_float(fit, 0.0),
                "turnover": _safe_float(to_v, 0.0),
                "tokens": _extract_feature_tokens(str(expr or "")),
            })

        arch_rows = (
            conn.execute(
                """
                SELECT alpha_id, expression, sharpe, fitness, turnover, COALESCE(settings_json, ''), COALESCE(source, '')
                FROM qualified_alpha_archive
                WHERE COALESCE(sharpe, 0) >= 1.58 AND COALESCE(fitness, 0) >= 1.0
                  AND COALESCE(turnover, 0) >= 0.01 AND COALESCE(turnover, 0) <= 0.70
                ORDER BY COALESCE(sharpe, 0) DESC, COALESCE(fitness, 0) DESC
                LIMIT 120
                """
            ).fetchall()
            if "qualified_alpha_archive" in tables
            else []
        )
        for aid, expr, sh, fit, to_v, sett_raw, src in arch_rows:
            reg, dly = _parse_region_delay(str(sett_raw or ""), str(expr or ""))
            if reg in _LOCKED_GOLD_REGIONS:
                continue
            cat = _infer_category(str(src or ""), str(expr or ""))
            archive_elites.append({
                "alpha_id": str(aid),
                "expression": str(expr or ""),
                "region": reg,
                "delay": dly,
                "category": cat,
                "sharpe": _safe_float(sh, 0.0),
                "fitness": _safe_float(fit, 0.0),
                "turnover": _safe_float(to_v, 0.0),
            })

    reg_counts: Counter[str] = Counter()
    rd_counts: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    rdc_counts: Counter[tuple[str, int, str]] = Counter()
    tok_by_rd: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in submitted:
        reg_counts[row["region"]] += 1
        rd_counts[f"{row['region']}|D{row['delay']}"] += 1
        cat_counts[row["category"]] += 1
        rdc_counts[(row["region"], row["delay"], row["category"])] += 1
        tok_by_rd[(row["region"], row["delay"])].update(row["tokens"])

    pw_sims: list[float] = []
    for i in range(len(submitted)):
        for j in range(i + 1, len(submitted)):
            if submitted[i]["region"] == submitted[j]["region"]:
                pw_sims.append(_jaccard(submitted[i]["tokens"], submitted[j]["tokens"]))
    avg_same_reg_jaccard = round(sum(pw_sims) / len(pw_sims), 4) if pw_sims else 0.0

    sub_count = len(submitted)
    _skip_amr = os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() not in ("0", "false", "no", "off")
    expert_gaps = {("USA", 0, "pv"), ("USA", 0, "fundamental")}
    candidate_arms: set[tuple[str, int, str]] = set(LIVE_Q4_2026_PYRAMID_MULTIPLIERS.keys()) | expert_gaps
    for reg_k in CONSULTANT_REGION_PROFILES:
        if reg_k in _LOCKED_GOLD_REGIONS:
            continue
        if _skip_amr and reg_k == "AMR":
            continue
        for cat_k in ("fundamental", "analyst", "model", "pv", "option", "other"):
            candidate_arms.add((reg_k, 1, cat_k))
    ranked_gaps: list[dict[str, Any]] = []
    for reg, dly, cat in sorted(candidate_arms):
        if reg in _LOCKED_GOLD_REGIONS or reg not in CONSULTANT_REGION_PROFILES:
            continue
        if _skip_amr and reg == "AMR":
            continue
        have_n = int(rdc_counts.get((reg, dly, cat), 0))
        deficit = max(0, 3 - have_n)
        if deficit == 0:
            continue
        reg_share = float(reg_counts.get(reg, 0)) / max(1.0, float(sub_count))
        marginal_orthogonality = round(max(0.35, 1.0 - 0.65 * reg_share - 0.10 * min(3, have_n)), 4)
        pyr_mult = float(LIVE_Q4_2026_PYRAMID_MULTIPLIERS.get((reg, dly, cat), 1.0))
        pyr_roi = round(pyr_mult * (1.0 + 0.35 * deficit) * (1.5 if have_n == 0 else 1.0), 4)
        osmosis_bonus = 1.35 if reg_counts.get(reg, 0) == 0 else (1.10 if reg_counts.get(reg, 0) <= 2 else 1.0)
        e2m_mult = 2.6 if (reg, dly, cat) in expert_gaps else (1.25 if (dly == 1 and reg in ("GLB", "ASI", "JPN", "EUR")) else 1.0)
        score = round(marginal_orthogonality * pyr_roi * osmosis_bonus * e2m_mult, 4)
        ranked_gaps.append({
            "region": reg,
            "delay": dly,
            "category": cat,
            "submitted_count": have_n,
            "deficit_to_3": deficit,
            "marginal_orthogonality": marginal_orthogonality,
            "pyramid_roi_weight": pyr_roi,
            "osmosis_diversity_bonus": osmosis_bonus,
            "expert_to_master_multiplier": e2m_mult,
            "marginal_contribution_score": score,
        })
    ranked_gaps.sort(key=lambda x: x["marginal_contribution_score"], reverse=True)

    sa_source = submitted + archive_elites
    superalpha_baskets = build_superalpha_baskets(sa_source, basket_size=3, top_k=5)

    sa_opt_summary: dict[str, Any] = {}
    sa_family_weights: dict[str, float] = {}
    try:
        sa_opt = run_superalpha_optimization(
            vault_db_path=v_path,
            telemetry_path=tel_p,
            output_path=None,
        )
        if isinstance(sa_opt, Mapping) and sa_opt.get("ok"):
            sa_family_weights = {
                str(k): fv
                for k, v in (sa_opt.get("family_weights") or {}).items()
                if (fv := _safe_float(v, float("nan"))) == fv
            }
            corr_info = sa_opt.get("account_correlation_matrix") or {}
            sim_info = sa_opt.get("superalpha_simulation") or {}
            sa_opt_summary = {
                "ok": True,
                "account_correlation_summary": {
                    "alpha_count": _safe_int(corr_info.get("alpha_count"), 0, min_val=0),
                    "pnl_backed_count": _safe_int(corr_info.get("pnl_backed_count"), 0, min_val=0),
                    "mean_offdiag_corr": round(_safe_float(corr_info.get("mean_offdiag_corr"), 0.0), 6),
                    "max_offdiag_corr": round(_safe_float(corr_info.get("max_offdiag_corr"), 0.0), 6),
                    "effective_independent_alphas": round(_safe_float(corr_info.get("effective_independent_alphas"), 0.0), 4),
                },
                "simulated_baskets_count": len(sim_info.get("baskets") or []),
                "recommended_low_corr_families": list(sim_info.get("recommended_low_corr_families") or [])[:8],
            }
    except Exception as exc:
        sa_opt_summary = {"ok": False, "error": str(exc)}

    recommended_targets: list[list[Any]] = []
    seen_rd: set[tuple[str, int]] = set()
    for g in ranked_gaps:
        tk = (g["region"], int(g["delay"]))
        if tk not in seen_rd:
            seen_rd.add(tk)
            recommended_targets.append([tk[0], tk[1]])
        if len(recommended_targets) >= 6:
            break

    report = {
        "ok": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "submitted_count": sub_count,
        "account_level": str(telemetry.get("level") or "GOLD"),
        "pyramid_filled": _safe_int(telemetry.get("pyramid_filled"), 0, min_val=0),
        "pyramid_total": _safe_int(telemetry.get("pyramid_total"), 211, min_val=1),
        "concentration_metrics": {
            "region_hhi": _compute_hhi(reg_counts),
            "region_delay_hhi": _compute_hhi(rd_counts),
            "category_hhi": _compute_hhi(cat_counts),
            "avg_same_region_token_jaccard": avg_same_reg_jaccard,
            "by_region": dict(reg_counts.most_common()),
            "by_region_delay": dict(rd_counts.most_common()),
            "by_category": dict(cat_counts.most_common()),
        },
        "top_marginal_gaps": ranked_gaps[:20],
        "recommended_genetic_targets": recommended_targets,
        "superalpha_3baskets": superalpha_baskets,
        "superalpha_family_weights": sa_family_weights,
        "superalpha_optimization": sa_opt_summary,
    }
    atomic_write_json(out_p, report, indent=2, ensure_ascii=False, allow_nan=False)
    return report


def get_superalpha_marginal_family_weights(
    *,
    vault_db_path: str | Path | None = None,
    telemetry_path: str | Path | None = None,
    sim_path: str | Path | None = None,
) -> dict[str, float]:
    if vault_db_path is None:
        cached = get_superalpha_family_weights(sim_path=sim_path)
        if cached:
            return cached
    try:
        sa_opt = run_superalpha_optimization(
            vault_db_path=vault_db_path,
            telemetry_path=telemetry_path,
            output_path=None,
        )
    except Exception as _sa_exc:
        _logger.debug("superalpha optimization skipped: %s", _sa_exc)
        return {}
    if isinstance(sa_opt, Mapping) and sa_opt.get("ok"):
        return {
            str(k): fv
            for k, v in (sa_opt.get("family_weights") or {}).items()
            if (fv := _safe_float(v, float("nan"))) == fv
        }
    return {}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P586 BRAIN Expert->Master Portfolio Marginal Advisor")
    parser.add_argument("--vault-db", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = analyze_portfolio_marginal_gaps(vault_db_path=args.vault_db, output_path=args.out)
    print(json.dumps({
        "ok": rep.get("ok"),
        "submitted_count": rep.get("submitted_count"),
        "concentration_metrics": rep.get("concentration_metrics"),
        "top_5_gaps": (rep.get("top_marginal_gaps") or [])[:5],
        "superalpha_baskets_count": len(rep.get("superalpha_3baskets") or []),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
