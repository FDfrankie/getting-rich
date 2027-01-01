r"""P99 Persistent Reserve Re-Test, 10-Region Porting & Orthogonal Evolution Engine.

Eliminates the legacy 10-job cap and auto_submit=False bypass by maintaining a persistent
SQLite `reserve_retest_queue` on `C:\quant_envs\state\alpha_vault.db` (via quant_core.db.managed_connection).
"""
from __future__ import annotations
import logging

import hashlib
import json
import math
import re
from datetime import datetime, timezone

_logger = logging.getLogger(__name__)
from pathlib import Path
from typing import Any, Mapping, Sequence

from quant_core.db import managed_connection
from worldquant_brain.consultant_rules import (
    GOLD_UNLOCKED_REGIONS_10,
    GRAND_MASTER_LOCKED_REGIONS,
    get_region_profile,
    load_live_gold_catalog,
    sanitize_regional_sim_settings,
)

DEFAULT_RETEST_MASTER_VAULT = (
    Path(__file__).resolve().parents[1]
    / "BRAIN_官方知識庫與研究紀錄"
    / "consultant_retest_master_vault.json"
)


def _safe_fin_float(raw_val: Any, default: float = 0.0) -> float:
    if raw_val is None or isinstance(raw_val, bool):
        return float(default)
    try:
        fv = float(raw_val)
        return fv if math.isfinite(fv) else float(default)
    except (TypeError, ValueError, OverflowError):
        return float(default)


def _safe_fin_int(raw_val: Any, default: int = 0) -> int:
    if raw_val is None or isinstance(raw_val, bool):
        return int(default)
    try:
        fv = float(raw_val)
        return int(fv) if math.isfinite(fv) else int(default)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _canonical_skeleton(expr: str) -> str:
    s = re.sub(r"\s+", "", str(expr or "").lower())
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "N", s)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _strip_ts_backfill(expr: str) -> str:
    """Remove ts_backfill(x, N) wrapper to produce Power-Pool-Clean variant."""
    return re.sub(r"ts_backfill\(\s*([^,()]+)\s*,\s*\d+\s*\)", r"\1", str(expr or ""))


def _job_id(job_type: str, region: str, expression: str, sim_mode: str) -> str:
    raw = f"{job_type}|{region.upper()}|{sim_mode.upper()}|{expression.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


UNIVERSAL_CROSS_REGION_FIELDS: frozenset[str] = frozenset({
    "open", "high", "low", "close", "volume", "vwap", "returns", "adv20", "sharesout", "cap",
    "market", "sector", "industry", "subindustry", "country", "exchange",
})


def _infer_region_from_expression(expr: str, explicit_region: str | None) -> str:
    reg = str(explicit_region or "").strip().upper()
    if reg:
        return reg
    raw = str(expr or "")
    ns = re.sub(r"\s+", "", raw.lower())
    if (
        "abs(returns)<0.095" in ns
        or "abs(returns)<0.098" in ns
        or "oth370_" in ns
        or "datayes_china" in ns
        or "beginning_cash_balance" in ns
        or "bonus_share_rate" in ns
    ):
        return "CHN"
    if re.search(r"\b[a-z0-9_]+_jp\b", raw.lower()):
        return "JPN"
    return "USA"


def _is_reserve_expr_region_valid(
    region: str,
    expr: str,
    field_index: Mapping[str, Any] | None = None,
) -> bool:
    reg_u = str(region or "USA").strip().upper() or "USA"
    raw = str(expr or "")
    low = raw.lower()
    if "adj_net_income_median" in low:
        return False
    ns = re.sub(r"\s+", "", low)
    if reg_u != "CHN" and (
        "abs(returns)<0.095" in ns
        or "abs(returns)<0.098" in ns
        or "oth370_" in ns
        or "datayes_china" in ns
    ):
        return False
    if reg_u != "JPN" and re.search(r"\bmdl\d*_[a-z0-9_]*_jp\b", low):
        return False
    if field_index:
        from worldquant_brain.corr_immune import is_expression_region_compatible
        ok, _ = is_expression_region_compatible(reg_u, raw, field_index)
        if not ok:
            return False
    return True


_P611_RESERVE_SEMICOLON_AND_USA_CROWDING_HYGIENE = True


def _wrap_reserve_last_stmt(expr: str, wrap_tpl: str) -> str:
    s = str(expr or "").strip()
    if ";" not in s:
        return wrap_tpl.format(tail=s)
    depth = 0
    in_sq = False
    in_dq = False
    last_semi = -1
    for idx, ch in enumerate(s):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch == ";" and depth == 0:
                last_semi = idx
    if last_semi < 0:
        return wrap_tpl.format(tail=s)
    prefix = s[:last_semi].strip()
    tail = s[last_semi + 1 :].strip()
    if not tail:
        return wrap_tpl.format(tail=s)
    return f"{prefix}; {wrap_tpl.format(tail=tail)}"


def _strip_ts_backfill_balanced(expr: str) -> str:
    """P102: Balanced-parenthesis stripper for ts_backfill(x, N) -> x."""
    s = str(expr or "")
    needle = "ts_backfill("
    while needle in s:
        idx = s.find(needle)
        start = idx + len(needle)
        depth = 1
        comma_pos = -1
        end = start
        while end < len(s) and depth > 0:
            ch = s[end]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 1 and comma_pos == -1:
                comma_pos = end
            end += 1
        if depth != 0:
            break
        inner = s[start : (comma_pos if comma_pos != -1 else end - 1)].strip()
        s = s[:idx] + inner + s[end:]
    return s


def _load_cooled_down_region_delays(state_path: str | Path | None = None) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    p = Path(state_path) if state_path is not None else (Path(__file__).resolve().parents[1] / "data_persistence" / "continuous_feedback_state.json")
    if not p.is_file():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return out
    brain_blk = raw.get("brain") if isinstance(raw, Mapping) and isinstance(raw.get("brain"), Mapping) else (raw if isinstance(raw, Mapping) else {})
    for item in (brain_blk.get("cooled_down_region_delays") or ()):
        s = str(item or "").strip().upper()
        if "|D" in s:
            rp, dp = s.split("|D", 1)
            if rp.strip() and dp.strip().isdigit():
                out.add((rp.strip(), int(dp.strip())))
        elif "|" in s:
            rp, dp = s.split("|", 1)
            dp_c = dp.strip().lstrip("D")
            if rp.strip() and dp_c.isdigit():
                out.add((rp.strip(), int(dp_c)))
    for reg_item in (brain_blk.get("cooled_down_regions") or ()):
        rs = str(reg_item or "").strip().upper()
        if rs:
            out.add((rs, 1))
            if rs != "USA":
                out.add((rs, 0))
    return out


class ReserveRetestEngine:
    """Persistent scheduler for RESERVE_FULL_RETEST, RESERVE_10REGION_PORT, and RESERVE_ORTHO_EVOLVE."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._init_schema()
        self.recover_stale_dispatched(stale_minutes=30)

    def _init_schema(self) -> None:
        with managed_connection(self.db_path, immediate_write=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reserve_retest_queue (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    source_alpha_id TEXT NOT NULL DEFAULT '',
                    target_region TEXT NOT NULL DEFAULT 'USA',
                    simulation_mode TEXT NOT NULL DEFAULT 'FULL',
                    expression TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    priority REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rrq_status_prio ON reserve_retest_queue(status, priority DESC)"
            )
            conn.commit()

    def load_reserve_pool(
        self,
        *,
        master_vault_json: str | Path | None = None,
        min_sharpe: float = 1.25,
        min_fitness: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Aggregate high-scoring Reserve alphas from SQLite + master JSON, deduplicated by AST skeleton."""
        rows: list[dict[str, Any]] = []
        try:
            with managed_connection(self.db_path, readonly=True) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "brain_candidate_pool" in tables:
                    pool_cols = {r[1] for r in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()}
                    has_sjson = "settings_json" in pool_cols
                    has_reg = "region" in pool_cols
                    sel_sjson = "settings_json" if has_sjson else "NULL"
                    sel_reg = "region" if has_reg else "'USA'"
                    q = conn.execute(
                        f"""
                        SELECT alpha_id, expression, sharpe, fitness, turnover, {sel_sjson}, {sel_reg}
                        FROM brain_candidate_pool
                        WHERE status IN ('CONSULTANT_RESERVE', 'PENDING', 'SUBMITTED')
                          AND (sharpe >= ? OR fitness >= ?)
                        ORDER BY fitness DESC, sharpe DESC
                        """,
                        (float(min_sharpe), float(min_fitness)),
                    ).fetchall()
                    for aid, expr, sh, fit, tv, sjson, reg_c in q:
                        if not expr:
                            continue
                        sett = {}
                        if sjson:
                            try:
                                sett = json.loads(sjson)
                            except Exception:
                                sett = {}
                        rows.append(
                            {
                                "alpha_id": str(aid or ""),
                                "expression": str(expr),
                                "sharpe": float(sh or 0.0),
                                "fitness": float(fit or 0.0),
                                "turnover": float(tv or 0.0),
                                "region": _infer_region_from_expression(str(expr), str((sett or {}).get("region") or reg_c or "")),
                                "settings": sett if isinstance(sett, dict) else {},
                            }
                        )
                if "qualified_alpha_archive" in tables:
                    arch_cols = {r[1] for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()}
                    if {"alpha_id", "expression", "sharpe", "fitness"}.issubset(arch_cols):
                        sel_sjson = "settings_json" if "settings_json" in arch_cols else "NULL"
                        sel_tv = "turnover" if "turnover" in arch_cols else "0.0"
                        qa = conn.execute(
                            f"""
                            SELECT alpha_id, expression, sharpe, fitness, {sel_tv}, {sel_sjson}
                            FROM qualified_alpha_archive
                            WHERE sharpe >= ? OR fitness >= ?
                            ORDER BY fitness DESC, sharpe DESC
                            """,
                            (float(min_sharpe), float(min_fitness)),
                        ).fetchall()
                        for aid, expr, sh, fit, tv, sjson in qa:
                            if not expr:
                                continue
                            sett = {}
                            if sjson:
                                try:
                                    sett = json.loads(sjson)
                                except Exception:
                                    sett = {}
                            rows.append(
                                {
                                    "alpha_id": str(aid or ""),
                                    "expression": str(expr),
                                    "sharpe": float(sh or 0.0),
                                    "fitness": float(fit or 0.0),
                                    "turnover": float(tv or 0.0),
                                    "region": _infer_region_from_expression(str(expr), str((sett or {}).get("region") or "")),
                                    "settings": sett if isinstance(sett, dict) else {},
                                }
                            )
        except Exception as _load_exc:
            logging.getLogger(__name__).warning("load_reserve_pool SQLite warning: %s", _load_exc)

        mj = Path(master_vault_json) if master_vault_json is not None else DEFAULT_RETEST_MASTER_VAULT
        if mj.exists():
            try:
                raw_json = json.loads(mj.read_text(encoding="utf-8-sig"))
                items = raw_json if isinstance(raw_json, list) else (raw_json.get("alphas") or raw_json.get("records") or [])
                for it in items:
                    if not isinstance(it, Mapping):
                        continue
                    sh = _safe_fin_float(it.get("sharpe"), 0.0)
                    fit = _safe_fin_float(it.get("fitness"), 0.0)
                    expr = str(it.get("expression") or "").strip()
                    if expr and (sh >= min_sharpe or fit >= min_fitness):
                        sett = dict(it.get("settings") or {}) if isinstance(it.get("settings"), Mapping) else {}
                        rows.append(
                            {
                                "alpha_id": str(it.get("alpha_id") or ""),
                                "expression": expr,
                                "sharpe": sh,
                                "fitness": fit,
                                "turnover": _safe_fin_float(it.get("turnover"), 0.0),
                                "region": _infer_region_from_expression(expr, str(it.get("region") or sett.get("region") or "")),
                                "settings": sett,
                            }
                        )
            except Exception as _vault_exc:
                _logger.debug("Failed loading reserve master vault %s: %s", DEFAULT_RETEST_MASTER_VAULT, _vault_exc)

        rows.sort(key=lambda r: (r["fitness"], r["sharpe"]), reverse=True)
        deduped: list[dict[str, Any]] = []
        seen_skel: set[str] = set()
        for r in rows:
            sk = _canonical_skeleton(r["expression"])
            if sk not in seen_skel:
                seen_skel.add(sk)
                r["skeleton"] = sk
                deduped.append(r)
        return deduped

    def seed_jobs(
        self,
        reserve_alphas: Sequence[Mapping[str, Any]],
        *,
        unlocked_regions: Sequence[str] | None = None,
        max_full_retest: int | None = None,
        max_port_sources: int = 300,
        max_ortho_pairs: int = 120,
    ) -> int:
        """Populate reserve_retest_queue with RESERVE_FULL_RETEST, RESERVE_10REGION_PORT, and RESERVE_ORTHO_EVOLVE jobs."""
        _cat_info = load_live_gold_catalog()
        _unavail_regs = {str(r).strip().upper() for r in (_cat_info.get("regions_unavailable") or ())}
        _default_regs = _cat_info.get("regions_accessible") or GOLD_UNLOCKED_REGIONS_10
        regs = [
            str(r).strip().upper()
            for r in (unlocked_regions or _default_regs)
            if str(r).strip().upper() not in GRAND_MASTER_LOCKED_REGIONS
            and str(r).strip().upper() not in _unavail_regs
        ]
        if not regs:
            regs = [r for r in GOLD_UNLOCKED_REGIONS_10 if r not in _unavail_regs]

        now = datetime.now(timezone.utc).isoformat()
        jobs: list[tuple[str, str, str, str, str, str, str, float]] = []

        from worldquant_brain.fastexpr_linter import contains_turnover_wrapper, lint_fastexpr
        from worldquant_brain.two_stage_funnel import contains_locked_above_gold_operator
        from worldquant_brain.corr_immune import has_outer_orthogonalization_ast

        cooled_rd = _load_cooled_down_region_delays()
        _cooled_full_kept = 0
        _full_slice = list(reserve_alphas) if max_full_retest is None else list(reserve_alphas)[:max_full_retest]
        _cooled_full_cap = max(1, len(_full_slice) // 5) if _full_slice else 0
        for r in _full_slice:
            expr = str(r.get("expression") or "").strip()
            if not expr:
                continue
            orig_reg = _infer_region_from_expression(expr, str(r.get("region") or (r.get("settings") or {}).get("region") or ""))
            if orig_reg in GRAND_MASTER_LOCKED_REGIONS or orig_reg in _unavail_regs:
                orig_reg = "USA"
            clean_expr = expr if bool(r.get("preserve_expression")) else _strip_ts_backfill_balanced(expr)
            if not _is_reserve_expr_region_valid(orig_reg, clean_expr):
                continue
            if _safe_fin_float(r.get("turnover"), 0.0) > 0.22 and not contains_turnover_wrapper(clean_expr):
                clean_expr = _wrap_reserve_last_stmt(clean_expr, "ts_target_tvr_decay({tail}, lambda_min=0, lambda_max=1, target_tvr=0.18)")
            sett = sanitize_regional_sim_settings(
                {**dict(r.get("settings") or {}), "region": orig_reg, "simulationMode": "FULL"},
                consultant_mode=True,
                quick_mode=False,
            )
            sett["simulationMode"] = "FULL"
            _r_dly = _safe_fin_int(sett.get("delay"), 1)
            _is_cooled = (orig_reg, _r_dly) in cooled_rd
            _has_ortho = has_outer_orthogonalization_ast(clean_expr)
            _rp_c = get_region_profile(orig_reg)
            _unsup_c = {str(n).upper() for n in getattr(_rp_c, "unsupported_neutralizations", ())}
            if _is_cooled:
                if "CROWDING" not in _unsup_c:
                    sett["neutralization"] = "CROWDING"
                if not _has_ortho and (orig_reg == "USA" and _r_dly == 1):
                    continue
                if not _has_ortho and _cooled_full_kept >= _cooled_full_cap:
                    continue
                _cooled_full_kept += 1
            if orig_reg == "USA":
                _tr_val = _safe_fin_float(sett.get("truncation"), 0.08)
                sett["truncation"] = min(_tr_val if _tr_val > 0.0 else 0.04, 0.04)
                if _r_dly != 0:
                    sett["decay"] = max(_safe_fin_int(sett.get("decay"), 0), 6)
                if (
                    not _has_ortho
                    and "CROWDING" not in _unsup_c
                    and str(sett.get("neutralization") or "").upper() in ("", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET")
                ):
                    sett["neutralization"] = "CROWDING"
            if contains_locked_above_gold_operator(clean_expr) or not lint_fastexpr(clean_expr, sett, consultant_mode=True).get("ok", False):
                continue
            _p471_full_bonus = 8.0 if orig_reg == "USA" else 15.0
            if _is_cooled:
                _p471_full_bonus -= 12.0
            prio = round(_safe_fin_float(r.get("fitness"), 0.0) * 1.5 + _safe_fin_float(r.get("sharpe"), 0.0) + _p471_full_bonus, 4)
            _sett_canon = json.dumps(sett, sort_keys=True)
            jid = _job_id("RESERVE_FULL_RETEST", orig_reg, clean_expr, f"FULL|{_sett_canon}")
            jobs.append((jid, "RESERVE_FULL_RETEST", str(r.get("alpha_id") or ""), orig_reg, "FULL", clean_expr, _sett_canon, prio))

        _us_only_prefixes = (
            "fnd6_", "fnd14_", "fnd110_", "fscore_", "fn_", "anl4_", "anl21_", "anl83_", "analyst_count_",
            "scl12_", "nws12_", "nws18_", "pv13_", "est_", "actual_", "actuals_", "adj_", "opt3_",
            "operating_income", "cashflow", "ebitda", "implied_volatility",
            "call_breakeven", "put_breakeven", "option_breakeven", "historical_volatility",
            "pcr_oi_", "rp_", "snt_", "news_",
        )
        _reg_cache_fields: dict[str, set[str]] = {}
        try:
            from worldquant_brain.miner_service import load_region_fields_cache
            _raw_rc = load_region_fields_cache(ttl_seconds=86400 * 7)
            for _rk, _rds in (_raw_rc or {}).items():
                if isinstance(_rds, dict):
                    _fset: set[str] = set()
                    for _flist in _rds.values():
                        for _f in (_flist or []):
                            _fn = str(_f or "").strip()
                            if _fn.startswith("VEC:"):
                                _fn = _fn[4:]
                            if _fn:
                                _fset.add(_fn.lower())
                    if _fset:
                        _reg_cache_fields[str(_rk).upper()] = _fset
        except Exception:
            _reg_cache_fields = {}
        from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
        for r in list(reserve_alphas)[:max_port_sources]:
            expr = _strip_ts_backfill_balanced(str(r.get("expression") or "").strip())
            if not expr:
                continue
            _expr_l = expr.lower()
            if any(pfx in _expr_l for pfx in _us_only_prefixes):
                continue
            _is_pv = bool(is_pure_pv_fastexpr(expr))
            _expr_tokens = {
                tok.lower()
                for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)
                if tok.lower() not in {"subindustry", "industry", "sector", "market", "country", "exchange", "std", "lambda_min", "lambda_max", "target_tvr", "hump", "lag", "rettype", "range", "true", "false"}
            }
            orig_reg = str(r.get("region") or (r.get("settings") or {}).get("region") or "USA").upper()
            base_prio = float(r.get("fitness") or 0.0) * 1.2 + float(r.get("sharpe") or 0.0)
            for tgt in regs:
                if tgt == orig_reg or tgt in GRAND_MASTER_LOCKED_REGIONS:
                    continue
                if not _is_pv:
                    if tgt not in _reg_cache_fields:
                        continue
                    if any(t not in _reg_cache_fields[tgt] for t in _expr_tokens):
                        continue
                sett = sanitize_regional_sim_settings(
                    {"region": tgt, "delay": 1, "simulationMode": "QUICK"},
                    consultant_mode=True,
                    quick_mode=True,
                )
                if tgt in ("JPN", "ASI"):
                    sett["maxTrade"] = "ON"
                if tgt in ("EUR", "ASI", "GLB"):
                    sett["neutralization"] = "COUNTRY"
                elif tgt == "CHN" and str(sett.get("neutralization") or "").upper() in ("COUNTRY", "STATISTICAL"):
                    sett["neutralization"] = "SUBINDUSTRY"
                sett["simulationMode"] = "QUICK"
                if contains_locked_above_gold_operator(expr) or not lint_fastexpr(expr, sett, consultant_mode=True).get("ok", False):
                    continue
                jid = _job_id("RESERVE_10REGION_PORT", tgt, expr, "QUICK")
                _p471_port_bonus = 13.0 if tgt != "USA" else 9.0
                jobs.append((jid, "RESERVE_10REGION_PORT", str(r.get("alpha_id") or ""), tgt, "QUICK", expr, json.dumps(sett), round(base_prio + _p471_port_bonus, 4)))

        from worldquant_brain.multi_sim_client import is_non_numeric_metadata_field
        top_list = list(reserve_alphas)[: max(2, int(max_ortho_pairs ** 0.5) + 8)]
        pairs_added = 0
        seen_ortho_skels: set[tuple[str, str]] = set()
        for i in range(len(top_list)):
            if pairs_added >= max_ortho_pairs:
                break
            for j in range(i + 1, len(top_list)):
                if pairs_added >= max_ortho_pairs:
                    break
                a, b = top_list[i], top_list[j]
                ea, eb = _strip_ts_backfill_balanced(str(a.get("expression") or "").strip()), _strip_ts_backfill_balanced(str(b.get("expression") or "").strip())
                if not ea or not eb or ea == eb or (";" in ea) or (";" in eb):
                    continue
                if _canonical_skeleton(ea) == _canonical_skeleton(eb):
                    continue
                _toks_ab = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", f"{ea} {eb}")
                if any(is_non_numeric_metadata_field(_tk) for _tk in _toks_ab):
                    continue
                reg = str(a.get("region") or "USA").upper()
                reg_b = str(b.get("region") or "USA").upper()
                if reg != reg_b:
                    continue
                if reg in GRAND_MASTER_LOCKED_REGIONS:
                    continue
                _p471_marker = "P471_RESERVE_PYRAMID_DECONGEST"
                _dly_a = int(a.get("delay") if a.get("delay") is not None else 1)
                _dly_b = int(b.get("delay") if b.get("delay") is not None else 1)
                _ortho_dly = 0 if (reg == "USA" and _dly_a == 0 and _dly_b == 0) else 1
                sett = sanitize_regional_sim_settings({"region": reg, "delay": _ortho_dly, "simulationMode": "FULL"}, consultant_mode=True, quick_mode=False)
                sett["simulationMode"] = "FULL"
                sett["truncation"] = min(float(sett.get("truncation") or 0.08), 0.04)
                if _ortho_dly == 0:
                    sett["decay"] = min(max(int(sett.get("decay") or 0), 0), 4)
                else:
                    sett["decay"] = max(int(sett.get("decay") or 0), 6)
                _rp_ortho = get_region_profile(reg)
                _unsup_ortho = {str(n).upper() for n in getattr(_rp_ortho, "unsupported_neutralizations", ())}
                if reg == "USA" and "CROWDING" not in _unsup_ortho and str(sett.get("neutralization") or "").upper() in ("", "SUBINDUSTRY", "INDUSTRY"):
                    sett["neutralization"] = "CROWDING"
                _p471_ortho_bonus = 5.0 if reg == "USA" else 9.0
                prio = round((float(a.get("sharpe") or 0.0) + float(b.get("sharpe") or 0.0)) * 0.5 + _p471_ortho_bonus, 4)
                _ = _p471_marker
                _pair_emitted = False
                for synth_expr in (
                    f"group_neutralize(winsorize(vector_neut(rank({ea}), rank({eb})), std=3.0), subindustry)",
                    f"group_neutralize(winsorize(vector_neut(rank({ea}), rank({eb})), std=3.0), industry)",
                    f"0.5 * group_rank({ea}, subindustry) + 0.5 * group_rank({eb}, subindustry)",
                ):
                    if contains_locked_above_gold_operator(synth_expr) or not lint_fastexpr(synth_expr, sett, consultant_mode=True).get("ok", False):
                        continue
                    _sk_syn = _canonical_skeleton(synth_expr)
                    if (reg, _sk_syn) in seen_ortho_skels:
                        continue
                    seen_ortho_skels.add((reg, _sk_syn))
                    jid = _job_id("RESERVE_ORTHO_EVOLVE", reg, synth_expr, "FULL")
                    jobs.append((jid, "RESERVE_ORTHO_EVOLVE", f"{a.get('alpha_id','')}+{b.get('alpha_id','')}", reg, "FULL", synth_expr, json.dumps(sett), prio))
                    _pair_emitted = True
                if _pair_emitted:
                    pairs_added += 1

        inserted = 0
        with managed_connection(self.db_path, immediate_write=True) as conn:
            for row in jobs:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO reserve_retest_queue
                    (job_id, job_type, source_alpha_id, target_region, simulation_mode, expression, settings_json, priority, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                    """,
                    (*row, now, now),
                )
                inserted += cur.rowcount
            conn.commit()
        return inserted

    def pop_next_batch(
        self,
        batch_size: int = 2,
        *,
        job_types: Sequence[str] | None = None,
        max_surrogate_corr_risk: float = 0.88,
        surrogate_model_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Atomically claim a homogeneous (region, mode, delay, universe) PENDING batch from reserve_retest_queue."""
        now = datetime.now(timezone.utc).isoformat()
        claimed: list[dict[str, Any]] = []
        want = max(1, int(batch_size))
        cooled_rd = _load_cooled_down_region_delays()
        type_filter = [str(t).strip() for t in (job_types or ()) if str(t).strip()]
        with managed_connection(self.db_path, immediate_write=True) as conn:
            if type_filter:
                placeholders = ",".join("?" for _ in type_filter)
                rows = conn.execute(
                    f"""
                    SELECT job_id, job_type, source_alpha_id, target_region, simulation_mode, expression, settings_json
                    FROM reserve_retest_queue
                    WHERE status = 'PENDING' AND job_type IN ({placeholders})
                    ORDER BY priority DESC, created_at ASC
                    LIMIT ?
                    """,
                    (*type_filter, max(want * 24, 96)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT job_id, job_type, source_alpha_id, target_region, simulation_mode, expression, settings_json
                    FROM reserve_retest_queue
                    WHERE status = 'PENDING'
                    ORDER BY priority DESC, created_at ASC
                    LIMIT ?
                    """,
                    (max(want * 24, 96),),
                ).fetchall()
            _field_idx = None
            _corr_tracker = None
            _core_sig_fn = None
            try:
                from worldquant_brain.corr_immune import (
                    CorrImmuneTracker,
                    core_signal_signature,
                    load_region_field_index,
                )
                _field_idx = load_region_field_index(db_path=self.db_path)
                _corr_tracker = CorrImmuneTracker(self.db_path)
                _core_sig_fn = core_signal_signature
            except Exception:
                _field_idx = None
                _corr_tracker = None
                _core_sig_fn = None
            anchor_sig: tuple[str, str, int, str] | None = None
            seen_batch_cores: set[str] = set()
            for jid, jtype, src_id, reg, smode, expr, sjson in rows:
                sett = json.loads(sjson) if sjson else {"region": reg, "simulationMode": smode}
                _smode_u = str(sett.get("simulationMode") or smode or "").strip().upper()
                _jtype_u = str(jtype or "").strip().upper()
                if _smode_u == "FULL" or _jtype_u in ("STAGE2_FULL_PROMOTE", "RESERVE_FULL_RETEST"):
                    sett["simulationMode"] = "FULL"
                    sett["testPeriod"] = "P0Y0M"
                    sett.pop("test_period", None)
                _reg_u = str(sett.get("region") or reg or "USA").upper()
                _dly_u = int(sett.get("delay") if sett.get("delay") is not None else 1)
                _expr_s = str(expr or "")
                _neut_u = str(sett.get("neutralization") or "").upper()
                if _jtype_u != "STAGE2_FULL_PROMOTE" and (_reg_u, _dly_u) in cooled_rd and _smode_u == "FULL":
                    try:
                        from worldquant_brain.corr_immune import has_outer_orthogonalization_ast as _ho_ast
                        _is_orth = _ho_ast(_expr_s)
                    except Exception:
                        _is_orth = False
                    if _neut_u != "CROWDING" and not _is_orth:
                        continue
                if not _is_reserve_expr_region_valid(_reg_u, _expr_s, _field_idx):
                    conn.execute(
                        "UPDATE reserve_retest_queue SET status = 'FAILED', updated_at = ? WHERE job_id = ?",
                        (now, jid),
                    )
                    continue
                if _corr_tracker is not None:
                    _blk_c, _ = _corr_tracker.should_block_candidate(_reg_u, _expr_s, is_rescue=True, neutralization=_neut_u)
                    if _blk_c:
                        conn.execute(
                            "UPDATE reserve_retest_queue SET status = 'FAILED', updated_at = ? WHERE job_id = ?",
                            (now, jid),
                        )
                        continue
                _sur_pass = 0.5
                _sur_corr = 0.0
                if float(max_surrogate_corr_risk or 0.0) > 0.0:
                    try:
                        from worldquant_brain.local_alpha_prescreener import (
                            resolve_effective_corr_threshold,
                            score_alpha_with_surrogate,
                        )
                        _sc = score_alpha_with_surrogate(
                            _expr_s,
                            region=_reg_u,
                            dataset_id=f"{str(jtype or 'reserve').lower()}_{_reg_u.lower()}",
                            delay=int(sett.get("delay") if sett.get("delay") is not None else 1),
                            model_dir=surrogate_model_dir,
                        )
                        if _sc.get("surrogate_active"):
                            _sur_pass = float(_sc.get("pass_prob") or 0.5)
                            _sur_corr = float(_sc.get("corr_risk_prob") or 0.0)
                            if _sur_corr >= resolve_effective_corr_threshold(float(max_surrogate_corr_risk), _sc):
                                conn.execute(
                                    "UPDATE reserve_retest_queue SET status = 'FAILED', updated_at = ? WHERE job_id = ?",
                                    (now, jid),
                                )
                                continue
                    except Exception as _sur_exc:
                        logging.getLogger(__name__).debug("Reserve surrogate scoring skipped: %s", _sur_exc)
                sig = (
                    _reg_u,
                    str(sett.get("simulationMode") or smode or "FULL").upper(),
                    int(sett.get("delay") if sett.get("delay") is not None else 1),
                    str(sett.get("universe") or "").upper(),
                )
                if anchor_sig is None:
                    anchor_sig = sig
                elif sig != anchor_sig:
                    continue
                _cs = _core_sig_fn(_expr_s) if _core_sig_fn is not None else ""
                if _cs and _cs in seen_batch_cores:
                    continue
                if _cs:
                    seen_batch_cores.add(_cs)
                conn.execute(
                    "UPDATE reserve_retest_queue SET status = 'DISPATCHED', updated_at = ? WHERE job_id = ?",
                    (now, jid),
                )
                claimed.append(
                    {
                        "job_id": jid,
                        "expression": expr,
                        "settings": sett,
                        "stage": ("STAGE2_FULL_PROMOTE" if jtype == "STAGE2_FULL_PROMOTE" else (jtype if smode == "FULL" else "STAGE1")),
                        "dataset_id": f"{jtype.lower()}_{reg.lower()}",
                        "source_alpha_id": src_id,
                        "surrogate_pass_prob": round(_sur_pass, 4),
                        "surrogate_corr_risk": round(_sur_corr, 4),
                    }
                )
                if len(claimed) >= want:
                    break
            conn.commit()
        return claimed

    def pending_count(self) -> int:
        with managed_connection(self.db_path, readonly=True) as conn:
            row = conn.execute("SELECT COUNT(*) FROM reserve_retest_queue WHERE status = 'PENDING'").fetchone()
            return int(row[0] or 0) if row else 0

    def recover_stale_dispatched(self, *, stale_minutes: int = 30) -> int:
        """Re-queue crash-orphaned DISPATCHED jobs older than stale_minutes back to PENDING."""
        from datetime import timedelta
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=max(1, int(stale_minutes)))).isoformat()
        now = datetime.now(timezone.utc).isoformat()
        with managed_connection(self.db_path, immediate_write=True) as conn:
            cur = conn.execute(
                """
                UPDATE reserve_retest_queue
                SET status = 'PENDING', updated_at = ?
                WHERE status = 'DISPATCHED' AND updated_at < ?
                """,
                (now, cutoff),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def mark_job_done(self, job_id: str, *, status: str = "COMPLETED") -> None:
        """Mark a dispatched reserve retest job COMPLETED or FAILED."""
        if not job_id:
            return
        st = str(status or "COMPLETED").strip().upper()
        if st not in ("COMPLETED", "FAILED", "PENDING"):
            st = "COMPLETED"
        now = datetime.now(timezone.utc).isoformat()
        with managed_connection(self.db_path, immediate_write=True) as conn:
            conn.execute(
                "UPDATE reserve_retest_queue SET status = ?, updated_at = ? WHERE job_id = ?",
                (st, now, str(job_id)),
            )
            conn.commit()

    def enqueue_job(
        self,
        *,
        expression: str,
        settings: Mapping[str, Any],
        job_type: str = "STAGE2_FULL_PROMOTE",
        priority: float = 99.0,
        source_alpha_id: str = "",
    ) -> str:
        """P103: Persist QUICK->FULL or high-priority retest jobs directly into reserve_retest_queue."""
        import hashlib, json
        from datetime import datetime, timezone
        expr_clean = str(expression or "").strip()
        sett_dict = dict(settings or {})
        target_reg = str(sett_dict.get("region") or "USA").strip().upper() or "USA"
        sim_mode = str(sett_dict.get("simulationMode") or ("QUICK" if "STAGE1" in str(job_type).upper() else "FULL")).strip().upper()
        jtype_u = str(job_type or "").strip().upper()
        if sim_mode == "FULL" or jtype_u in ("STAGE2_FULL_PROMOTE", "RESERVE_FULL_RETEST"):
            sim_mode = "FULL"
            sett_dict["simulationMode"] = "FULL"
            sett_dict["testPeriod"] = "P0Y0M"
            sett_dict.pop("test_period", None)
        job_id = hashlib.sha256(f"{job_type}|{target_reg}|{sim_mode}|{expr_clean}|{json.dumps(sett_dict, sort_keys=True)}".encode("utf-8")).hexdigest()[:24]
        now_iso = datetime.now(timezone.utc).isoformat()
        with managed_connection(self.db_path, immediate_write=True) as conn:
            conn.execute(
                """INSERT OR IGNORE INTO reserve_retest_queue
                   (job_id, source_alpha_id, target_region, simulation_mode, expression, settings_json, job_type, priority, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)""",
                (job_id, str(source_alpha_id), target_reg, sim_mode, expr_clean, json.dumps(sett_dict, sort_keys=True), str(job_type), float(priority), now_iso, now_iso),
            )
            conn.commit()
        return job_id
