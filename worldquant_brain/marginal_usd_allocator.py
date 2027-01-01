from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from quant_core.io_utils import atomic_write_json
from worldquant_brain.ai_tuned_triage_index import _parse_region_delay, default_vault_db_path
from worldquant_brain.consultant_rules import LIVE_Q4_2026_PYRAMID_MULTIPLIERS
from worldquant_brain.superalpha_optimizer import get_superalpha_family_weights

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_EVAL_OUT = _REPO_ROOT / "data_persistence" / "marginal_usd_allocator_eval_p585.json"
_DEFAULT_BLENDED_OUT = _REPO_ROOT / "data_persistence" / "marginal_usd_allocator_eval_p586.json"
_logger = logging.getLogger(__name__)
_P654_MUA_HARDENING = True
_P689_MUA_NO_MUTATE_AND_REPLAY_FIX = True
_BLENDED_CACHE: dict[str, tuple[tuple[int, int], dict[str, float]]] = {}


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


def load_cached_blended_marginal_multipliers(root: str | Path | None = None) -> dict[str, float]:
    base = Path(root) if root else _REPO_ROOT
    fp = base / "data_persistence" / "marginal_usd_allocator_eval_p586.json"
    if not fp.is_file():
        return {}
    try:
        st = fp.stat()
        mt_key = (st.st_mtime_ns, st.st_size)
        key = str(fp.resolve())
        hit = _BLENDED_CACHE.get(key)
        if hit is not None and hit[0] == mt_key:
            return dict(hit[1])
        raw = json.loads(fp.read_text(encoding="utf-8-sig"))
        mults = raw.get("blended_multipliers") if isinstance(raw, Mapping) else None
        if isinstance(mults, Mapping):
            parsed: dict[str, float] = {}
            for k, v in mults.items():
                fv = _safe_float(v, float("nan"))
                if math.isfinite(fv):
                    parsed[str(k).upper()] = fv
            _BLENDED_CACHE[key] = (mt_key, parsed)
            return dict(parsed)
    except Exception as _load_exc:
        _logger.debug("load_cached_blended_marginal_multipliers skipped for %s: %s", fp, _load_exc)
        return {}
    return {}


def compute_blended_marginal_prior_multipliers(
    *,
    vault_db_path: str | Path | None = None,
    output_path: str | Path | None = None,
    blend_alpha: float = 0.25,
    lo_clamp: float = 0.80,
    hi_clamp: float = 1.30,
    expert_gaps: Sequence[tuple[str, int, str]] = (("USA", 0, "pv"), ("USA", 0, "fundamental")),
    superalpha_family_weights: Mapping[str, float] | None = None,
    superalpha_sim_path: str | Path | None = None,
    superalpha_blend: float = 0.35,
) -> dict[str, Any]:
    eval_res = evaluate_marginal_usd_bandit(vault_db_path=vault_db_path, output_path=output_path or _DEFAULT_BLENDED_OUT)
    if not eval_res.get("ok"):
        return eval_res
    arms = list(eval_res.get("all_arms_ucb") or eval_res.get("top_15_arms_ucb") or eval_res.get("top_arms_ucb") or [])
    if not arms:
        return eval_res
    eff_sa_raw = (
        dict(superalpha_family_weights)
        if superalpha_family_weights is not None
        else get_superalpha_family_weights(sim_path=superalpha_sim_path)
    )
    safe_lo = max(0.05, _safe_float(lo_clamp, 0.80))
    safe_hi = max(safe_lo, _safe_float(hi_clamp, 1.30))
    sa_lookup: dict[str, float] = {}
    for k, v in eff_sa_raw.items():
        fv = _safe_float(v, float("nan"))
        if math.isfinite(fv):
            sa_lookup[str(k).strip().upper()] = fv
    sb = max(0.0, min(0.65, _safe_float(superalpha_blend, 0.35)))
    raw_scores = [max(0.0, _safe_float(a.get("expected_marginal_usd_score"), 0.0)) for a in arms]
    med_s = sorted(raw_scores)[len(raw_scores) // 2] if raw_scores else 0.01
    denom = max(1e-6, med_s)
    alpha = max(0.0, min(0.5, _safe_float(blend_alpha, 0.25)))
    exp_set = {(str(r).upper(), _safe_int(d, 0), str(c).lower()) for r, d, c in expert_gaps}
    blended_map: dict[str, float] = {}
    for arm in arms:
        reg = str(arm.get("region") or "").upper()
        if reg in _LOCKED_GOLD_REGIONS:
            continue
        dly = _safe_int(arm.get("delay"), 1)
        cat = str(arm.get("category") or "other").lower()
        sc = max(0.0, _safe_float(arm.get("expected_marginal_usd_score"), 0.0))
        norm_tilt = max(0.25, min(2.25, sc / denom))
        mult = (1.0 - alpha) * 1.0 + alpha * norm_tilt
        arm_k = f"{reg}|D{dly}|{cat}"
        sa_w = sa_lookup.get(arm_k.upper())
        if sa_w is not None:
            sa_clamped = max(safe_lo, min(safe_hi, sa_w))
            mult = (1.0 - sb) * mult + sb * sa_clamped
        mult = max(safe_lo, min(safe_hi, mult))
        if (reg, dly, cat) in exp_set:
            mult = max(1.15, mult)
        blended_map[arm_k] = round(mult, 4)
    for k_raw, sa_val in eff_sa_raw.items():
        sa_fv = _safe_float(sa_val, float("nan"))
        if not math.isfinite(sa_fv):
            continue
        parts = str(k_raw).split("|")
        if len(parts) != 3:
            continue
        rg = parts[0].strip().upper()
        if not rg or rg in _LOCKED_GOLD_REGIONS:
            continue
        try:
            dg = int(parts[1].strip().upper().lstrip("D"))
        except ValueError:
            continue
        cg = parts[2].strip().lower()
        gk = f"{rg}|D{dg}|{cg}"
        if gk not in blended_map:
            sa_clamped = max(safe_lo, min(safe_hi, sa_fv))
            if (rg, dg, cg) in exp_set:
                sa_clamped = max(1.15, sa_clamped)
            blended_map[gk] = round(sa_clamped, 4)
    for rg, dg, cg in exp_set:
        gk = f"{rg}|D{dg}|{cg}"
        if gk not in blended_map:
            blended_map[gk] = 1.25
        else:
            blended_map[gk] = round(max(1.15, blended_map[gk]), 4)

    _cf = eval_res.get("counterfactual_replay") if isinstance(eval_res.get("counterfactual_replay"), Mapping) else {}
    v_static = _safe_float(_cf.get("static_mean_emv_per_sim") if _cf.get("static_mean_emv_per_sim") is not None else _cf.get("static_mean_emv"), 0.0)
    v_bandit = _safe_float(_cf.get("bandit_top_quartile_mean_emv_per_sim") if _cf.get("bandit_top_quartile_mean_emv_per_sim") is not None else _cf.get("bandit_top_q_mean_emv"), 0.0)
    blended_emv_est = round((1.0 - alpha) * v_static + alpha * v_bandit, 6)
    eval_res["blend_alpha"] = round(alpha, 4)
    eval_res["superalpha_weights_applied"] = bool(sa_lookup)
    eval_res["superalpha_weights_count"] = len(sa_lookup)
    eval_res["blended_multipliers"] = dict(sorted(blended_map.items()))
    eval_res["blended_vs_static_replay"] = {
        "static_mean_emv": v_static,
        "raw_bandit_mean_emv": v_bandit,
        "blended_mean_emv_est": blended_emv_est,
        "retains_usa_d0_priority": all(blended_map.get(f"{r}|D{d}|{c}", 0.0) >= 1.15 for r, d, c in exp_set),
    }
    eval_res["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    out_p = Path(output_path) if output_path else _DEFAULT_BLENDED_OUT
    atomic_write_json(out_p, eval_res, indent=2, ensure_ascii=False, allow_nan=False)
    return eval_res


def _infer_arm_category(dataset_id: str, expr: str) -> str:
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
    ex_l = str(expr or "").lower()
    if any(k in ex_l for k in ("sales", "assets", "equity", "debt", "ebitda", "cashflow", "revenue", "fnd6_")):
        return "fundamental"
    if any(k in ex_l for k in ("close", "vwap", "volume", "returns", "adv20")):
        return "pv"
    return "other"


_LOCKED_GOLD_REGIONS: frozenset[str] = frozenset({"KOR", "TWN", "HKG"})


def _sample_beta(alpha: float, beta: float, rng: random.Random) -> float:
    return rng.betavariate(max(0.1, float(alpha)), max(0.1, float(beta)))


class MarginalUSDContextualBandit:
    def __init__(
        self,
        *,
        expert_gaps: Sequence[tuple[str, int, str]] = (("USA", 0, "pv"), ("USA", 0, "fundamental")),
        prior_alpha: float = 0.5,
        prior_beta: float = 49.5,
        include_locked_regions: bool = False,
        seed: int = 585,
    ) -> None:
        self.expert_gaps = {(r.upper(), int(d), c.lower()) for r, d, c in expert_gaps}
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.include_locked_regions = bool(include_locked_regions)
        self.rng = random.Random(seed)
        self.arms: dict[tuple[str, int, str], dict[str, float]] = defaultdict(
            lambda: {"pulls": 0.0, "accepts": 0.0, "corr_fails": 0.0, "submitted": 0.0}
        )

    def update(
        self,
        region: str,
        delay: int,
        category: str,
        *,
        accepted: bool = False,
        pp_accepted: bool = False,
        corr_failed: bool = False,
        submitted: bool = False,
    ) -> None:
        key = (str(region or "USA").upper(), _safe_int(delay, 1), str(category or "other").lower())
        st = self.arms[key]
        st["pulls"] += 1.0
        if accepted:
            st["accepts"] += 1.0
        if pp_accepted:
            st["pp_accepts"] = float(st.get("pp_accepts", 0.0)) + 1.0
        if corr_failed:
            st["corr_fails"] += 1.0
        if submitted:
            st["submitted"] += 1.0

    def expected_marginal_multiplier(self, region: str, delay: int, category: str) -> float:
        key = (str(region or "USA").upper(), _safe_int(delay, 1), str(category or "other").lower())
        st = self.arms.get(key)
        sub_cnt = float(st["submitted"]) if st is not None else 0.0
        pyr_mult = float(LIVE_Q4_2026_PYRAMID_MULTIPLIERS.get(key, 1.0))
        empty_pyr_boost = 2.5 if sub_cnt <= 0.0 else (1.4 if sub_cnt < 3.0 else 1.0)
        distinct_regs = len({k[0] for k, v in self.arms.items() if v["submitted"] > 0.0})
        osmosis_boost = 1.35 if (distinct_regs < 10 and all(v["submitted"] <= 0.0 for k, v in self.arms.items() if k[0] == key[0])) else 1.0
        expert_boost = 4.0 if key in self.expert_gaps else 1.0
        return round(pyr_mult * empty_pyr_boost * osmosis_boost * expert_boost, 4)

    def score_arms(self, *, mode: str = "thompson", c_ucb: float = 0.02, min_pulls_for_eval: int = 0) -> list[dict[str, Any]]:
        total_pulls = max(1.0, sum(v["pulls"] for v in self.arms.values()))
        scored: list[dict[str, Any]] = []
        for key, st in self.arms.items():
            if (not self.include_locked_regions) and key[0] in _LOCKED_GOLD_REGIONS:
                continue
            if st["pulls"] < float(min_pulls_for_eval):
                continue
            pp_acc = float(st.get("pp_accepts", 0.0))
            a_acc = self.prior_alpha + st["accepts"]
            b_acc = self.prior_beta + max(0.0, st["pulls"] - st["accepts"])
            a_pp = 0.5 + pp_acc
            b_pp = 14.5 + max(0.0, st["pulls"] - pp_acc)
            a_surv = 3.0 + max(0.0, st["accepts"] - st["corr_fails"])
            b_surv = 1.0 + st["corr_fails"]
            mean_acc = a_acc / (a_acc + b_acc)
            mean_pp = a_pp / (a_pp + b_pp)
            mean_surv = a_surv / (a_surv + b_surv)
            if mode == "ucb":
                bonus = c_ucb * math.sqrt(math.log(total_pulls + 1.0) / max(1.0, st["pulls"]))
                p_eff = min(1.0, mean_acc + bonus)
            else:
                p_eff = _sample_beta(a_acc, b_acc, self.rng)
            dead_arm_decay = 0.15 if (st["pulls"] >= 100.0 and (st["accepts"] + pp_acc) <= 0.0) else 1.0
            marg_mult = self.expected_marginal_multiplier(*key)
            emv = (p_eff * mean_surv + 0.65 * mean_pp) * marg_mult * dead_arm_decay
            scored.append({
                "region": key[0],
                "delay": key[1],
                "category": key[2],
                "pulls": int(st["pulls"]),
                "accepts": int(st["accepts"]),
                "pp_accepts": int(pp_acc),
                "corr_fails": int(st["corr_fails"]),
                "submitted": int(st["submitted"]),
                "dead_arm_decay": dead_arm_decay,
                "posterior_accept": round(mean_acc, 5),
                "posterior_pp_accept": round(mean_pp, 5),
                "posterior_corr_survive": round(mean_surv, 4),
                "marginal_value_mult": marg_mult,
                "expected_marginal_usd_score": round(emv, 6),
            })
        scored.sort(key=lambda x: x["expected_marginal_usd_score"], reverse=True)
        return scored

    def allocate_slots(self, total_slots: int = 8, *, mode: str = "thompson", max_share_per_arm: int = 3) -> list[dict[str, Any]]:
        safe_slots = _safe_int(total_slots, 8, min_val=0)
        safe_share = _safe_int(max_share_per_arm, 3, min_val=1)
        if safe_slots <= 0:
            return []
        ranked = self.score_arms(mode=mode)
        if not ranked:
            return []
        alloc: list[dict[str, Any]] = []
        counts: dict[tuple[str, int, str], int] = defaultdict(int)
        for _ in range(safe_slots):
            for cand in ranked:
                k = (cand["region"], cand["delay"], cand["category"])
                if counts[k] < safe_share:
                    counts[k] += 1
                    alloc.append({"region": k[0], "delay": k[1], "category": k[2], "emv_score": cand["expected_marginal_usd_score"]})
                    break
        return alloc


def evaluate_marginal_usd_bandit(
    *,
    vault_db_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    v_path = Path(vault_db_path) if vault_db_path else default_vault_db_path()
    out_p = Path(output_path) if output_path else _DEFAULT_EVAL_OUT
    bandit = MarginalUSDContextualBandit()
    if not v_path.is_file():
        return {"ok": False, "error": "vault_db_missing"}

    rows: list[tuple[str, int, str, bool, bool, bool]] = []
    uri = f"file:{v_path.as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
        conn.execute("PRAGMA busy_timeout=5000")
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if r and r[0]
        }
        seen_sub_ids: set[str] = set()
        sub_map: dict[tuple[str, int, str], int] = defaultdict(int)
        if "brain_daily_submissions" in tables:
            for aid, reg, dly, cat in conn.execute("SELECT alpha_id, region, delay, pyramid_category FROM brain_daily_submissions"):
                seen_sub_ids.add(str(aid or ""))
                sub_map[(str(reg or "USA").upper(), _safe_int(dly, 1), str(cat or "other").lower())] += 1
        try:
            if "brain_candidate_pool" in tables and "qualified_alpha_archive" in tables:
                for aid, expr, sj in conn.execute(
                    "SELECT p.alpha_id, p.expression, q.settings_json "
                    "FROM brain_candidate_pool p "
                    "LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id "
                    "WHERE UPPER(COALESCE(p.status, '')) = 'SUBMITTED'"
                ):
                    a_s = str(aid or "")
                    if a_s in seen_sub_ids:
                        continue
                    seen_sub_ids.add(a_s)
                    reg, dly = _parse_region_delay(sj)
                    cat = _infer_arm_category("", str(expr or ""))
                    sub_map[(reg, dly, cat)] += 1
        except sqlite3.Error as _union_exc:
            _logger.debug("submitted union query skipped: %s", _union_exc)
        for k, cnt in sub_map.items():
            bandit.arms[k]["submitted"] = float(cnt)

        if "funnel_reference_db" in tables:
            cur = conn.execute(
                """
                SELECT settings_json, dataset_id, expression, outcome, reason
                FROM funnel_reference_db
                ORDER BY updated_at ASC
                """
            )
            for sj, ds_id, expr, outcome, reason in cur:
                reg, dly = _parse_region_delay(sj)
                cat = _infer_arm_category(str(ds_id or ""), str(expr or ""))
                out_u = str(outcome or "").upper()
                rsn_u = str(reason or "").upper()
                acc = out_u in ("PASSED", "SUBMITTED")
                c_fail = ("CORR" in out_u) or ("PROD_CORRELATION" in rsn_u) or ("SELF_CORRELATION" in rsn_u)
                sub = out_u == "SUBMITTED"
                rows.append((reg, dly, cat, acc, c_fail, sub))

    split = max(1, int(len(rows) * 0.7)) if rows else 0
    tr_accepts = sum(1 for r in rows[:split] if r[3])
    emp_rate = max(0.002, min(0.10, tr_accepts / float(max(1, split))))
    bandit.prior_alpha = round(emp_rate * 50.0, 4)
    bandit.prior_beta = round((1.0 - emp_rate) * 50.0, 4)
    has_auth_sub = bool(sub_map)
    for reg, dly, cat, acc, c_fail, sub in rows[:split]:
        bandit.update(reg, dly, cat, accepted=acc, corr_failed=c_fail, submitted=(sub and not has_auth_sub))

    ucb_top = bandit.score_arms(mode="ucb", min_pulls_for_eval=20)
    static_obs = 0
    static_emv = 0.0
    bandit_top_k_hits = 0
    bandit_emv_sum = 0.0
    top_k_arms = {(x["region"], x["delay"], x["category"]) for x in ucb_top[: max(3, len(ucb_top) // 4)]}
    top_k_obs = 0
    for reg, dly, cat, acc, c_fail, _sub in rows[split:]:
        if reg in _LOCKED_GOLD_REGIONS:
            continue
        static_obs += 1
        rew = (1.0 if acc else 0.0) * (0.2 if c_fail else 1.0) * bandit.expected_marginal_multiplier(reg, dly, cat)
        static_emv += rew
        if (reg, dly, cat) in top_k_arms:
            top_k_obs += 1
            bandit_emv_sum += rew
            if acc and not c_fail:
                bandit_top_k_hits += 1

    static_mean_emv = static_emv / float(max(1, static_obs))
    bandit_mean_emv = bandit_emv_sum / float(max(1, top_k_obs))
    lift_ratio = bandit_mean_emv / max(1e-9, static_mean_emv) if static_mean_emv > 0 else 0.0

    for reg, dly, cat, acc, c_fail, sub in rows[split:]:
        bandit.update(reg, dly, cat, accepted=acc, corr_failed=c_fail, submitted=(sub and not has_auth_sub))

    final_ranking = bandit.score_arms(mode="ucb", min_pulls_for_eval=20)
    report = {
        "ok": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_historical_trials": len(rows),
        "train_trials": split,
        "test_trials": len(rows) - split,
        "counterfactual_replay": {
            "static_mean_emv_per_sim": round(static_mean_emv, 6),
            "bandit_top_quartile_mean_emv_per_sim": round(bandit_mean_emv, 6),
            "bandit_top_quartile_obs": top_k_obs,
            "bandit_top_quartile_clean_hits": bandit_top_k_hits,
            "emv_lift_ratio": round(lift_ratio, 3),
        },
        "recommended_8slot_allocation": bandit.allocate_slots(total_slots=8, mode="thompson"),
        "top_15_arms_ucb": final_ranking[:15],
        "all_arms_ucb": final_ranking,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    atomic_write_json(out_p, report, indent=2, ensure_ascii=False, allow_nan=False)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P585 Consultant Expected-Marginal-USD Contextual Bandit Allocator")
    parser.add_argument("--vault-db", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = evaluate_marginal_usd_bandit(vault_db_path=args.vault_db, output_path=args.output)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
