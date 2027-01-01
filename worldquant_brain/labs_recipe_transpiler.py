#!/usr/bin/env python3
"""
worldquant_brain/labs_recipe_transpiler.py (P271)
1-to-1 Gold-safe, FE18-clean FASTEXPR transpiler for 14 diverse BRAIN Labs evolutionary families
(F, P, S, D, V, G, K, Q, M, R, B, T, L, E + legacy A) with 4 orthogonalization/transform modes (m=0..3)
and permanent deduplication in data_persistence/labs_ingested_recipes.json.
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quant_core.io_utils import atomic_write_json

_LEDGER_LOCK = threading.RLock()

_KV_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?)")
_TEXT_RECIPE_RE = re.compile(
    r"S\s*=\s*([+-]?\d+(?:\.\d+)?)\s+"
    r"F\s*=\s*([+-]?\d+(?:\.\d+)?)\s+"
    r"T\s*=\s*([+-]?\d+(?:\.\d+)?)\s*\|\s*"
    r"([A-Za-z]\|[A-Za-z0-9_=.,+-]+)"
)
_SUPPORTED_FAMILIES = ("F", "A", "P", "S", "D", "V", "G", "K", "Q", "M", "R", "B", "T", "L", "E")
_P690_LABS_TRANSPILER_BOM_AND_FINITE_GUARD = True


def extract_recipes_from_text(text: str) -> list[dict[str, Any]]:
    """Parse pasted BRAIN Labs text summary lines into structured recipe dicts (P257 compat)."""
    rows: list[dict[str, Any]] = []
    for match in _TEXT_RECIPE_RE.finditer(str(text or "")):
        sh_s, fit_s, tvr_s, rec_s = match.groups()
        sh_f, fit_f, tvr_f = float(sh_s), float(fit_s), float(tvr_s)
        if not (math.isfinite(sh_f) and math.isfinite(fit_f) and math.isfinite(tvr_f)):
            continue
        rows.append({
            "recipe": rec_s.strip(),
            "sharpe": sh_f,
            "fitness": fit_f,
            "turnover": tvr_f,
        })
    return rows

_BLEND_CORES: tuple[str, ...] = (
    "ebitda / (abs(enterprise_value) + 1)",
    "cashflow_op / (abs(assets) + 1)",
    "ts_zscore(operating_income / (abs(sales) + 1), 63)",
    "-ts_zscore(debt / (abs(equity) + 1), 63)",
    "-ts_zscore(abs(returns) / (volume / (adv20 + 1) + 0.01), 40)",
    "-(close - open) / (high - low + 0.01)",
    "-ts_corr(rank(close), rank(volume), 20)",
    "ts_zscore((cashflow_op - operating_income) / (abs(assets) + 1), 63)",
    "ts_mean(returns, 63) / (ts_std_dev(returns, 63) + 0.001)",
    "-ts_skewness(returns, 40)",
)


def _clamp_int(val: float, lo: int, hi: int) -> int:
    _labs_math_guard = "P660_LABS_TRANSPILER_FINITE_MATH"
    _ = _labs_math_guard
    try:
        f = float(val)
    except (TypeError, ValueError):
        return lo
    if not math.isfinite(f):
        return lo
    return max(lo, min(hi, int(round(f))))


def _fmt_num(val: float, digits: int = 3) -> str:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "0"
    if not math.isfinite(f):
        return "0"
    txt = f"{f:.{digits}f}".rstrip("0").rstrip(".")
    return txt if txt and txt != "-0" else "0"


def _ewma_to_decay_window(alpha_val: float, lo: int = 3, hi: int = 60) -> int:
    try:
        f = float(alpha_val)
    except (TypeError, ValueError):
        f = 0.15
    if not math.isfinite(f):
        f = 0.15
    a = max(0.01, min(0.95, f))
    return _clamp_int((2.0 / a) - 1.0, lo, hi)


def _wrap_transform(core: str, mode: int, decay_d: int) -> str:
    """Apply FE18-compliant orthogonalization/normalization mode + linear decay."""
    m = _clamp_int(mode, 0, 3)
    if m == 1:
        inner = f"vector_neut(group_zscore({core}, subindustry), rank(adv20 * close))"
    elif m == 2:
        inner = f"signed_power(group_neutralize({core}, subindustry), 0.7)"
    elif m == 3:
        inner = f"vector_neut(group_rank({core}, subindustry), rank(ts_mean(returns, 20)))"
    else:
        inner = f"vector_neut(group_rank({core}, subindustry), rank(ts_std_dev(returns, 60)))"
    return f"ts_decay_linear({inner}, {decay_d})"


def parse_recipe_kv(recipe: str) -> tuple[str, dict[str, float]]:
    raw = str(recipe or "").strip()
    if "|" not in raw:
        raise ValueError(f"invalid_recipe_format:{raw}")
    fam, body = raw.split("|", 1)
    fam = fam.strip().upper()
    if fam not in _SUPPORTED_FAMILIES:
        raise ValueError(f"unsupported_family:{fam}")
    params: dict[str, float] = {}
    for k, v in _KV_RE.findall(body):
        fv = float(v)
        if math.isfinite(fv):
            params[k.lower()] = fv
    if not params:
        raise ValueError(f"empty_recipe_params:{raw}")
    return fam, params


def transpile_recipe_to_fastexpr(recipe: str) -> dict[str, Any]:
    """Transpile a Labs evolutionary recipe string into an orthogonalized Gold-safe FASTEXPR candidate."""
    fam, p = parse_recipe_kv(recipe)
    mode = _clamp_int(p.get("m", 0), 0, 3)
    trunc = 0.05

    if fam == "F":
        wy = max(0.05, min(0.95, p.get("wy", 0.5)))
        wc = max(0.05, min(0.95, p.get("wc", round(1.0 - wy, 3))))
        wd = max(0.0, min(1.0, p.get("wd", 0.0)))
        decay_d = _ewma_to_decay_window(p.get("a", 0.10), lo=3, hi=60)
        core = f"{_fmt_num(wy)} * zscore(ebitda / (abs(enterprise_value) + 1)) + {_fmt_num(wc)} * zscore(cashflow_op / (abs(assets) + 1))"
        if wd > 0.0:
            core = f"{core} - {_fmt_num(wd)} * zscore(returns)"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_fundamental"

    elif fam == "S":
        win = _clamp_int(p.get("win", 63), 10, 252)
        decay_d = _ewma_to_decay_window(p.get("a", 0.15), lo=3, hi=40)
        sign = "" if int(round(p.get("dir", 1))) >= 1 else "-"
        core = f"{sign}ts_zscore(operating_income / (abs(sales) + 1), {win})"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_margin"

    elif fam == "D":
        win = _clamp_int(p.get("win", 63), 10, 252)
        decay_d = _ewma_to_decay_window(p.get("a", 0.15), lo=3, hi=40)
        sign = "" if int(round(p.get("dir", 0))) >= 1 else "-"
        core = f"{sign}ts_zscore(debt / (abs(equity) + 1), {win})"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_leverage"

    elif fam == "V":
        win = _clamp_int(p.get("win", 40), 10, 252)
        decay_d = _ewma_to_decay_window(p.get("a", 0.15), lo=3, hi=40)
        sign = "" if int(round(p.get("dir", 0))) >= 1 else "-"
        core = f"{sign}ts_zscore(abs(returns) / (volume / (adv20 + 1) + 0.01), {win})"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_illiquidity"

    elif fam == "G":
        wg = max(0.0, min(1.5, p.get("wg", 0.5)))
        wv = max(0.0, min(1.5, p.get("wv", 0.5)))
        decay_d = _ewma_to_decay_window(p.get("a", 0.20), lo=3, hi=40)
        intraday = "-zscore((close - open) / (high - low + 0.01))"
        parts = [intraday]
        if wg > 0.0:
            parts.append(f"- {_fmt_num(wg)} * zscore((open - ts_delay(close, 1)) / (abs(ts_delay(close, 1)) + 0.01))")
        if wv > 0.0:
            parts.append(f"+ {_fmt_num(wv)} * zscore((vwap - close) / (high - low + 0.01))")
        core = " ".join(parts)
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_ohlc_micro"

    elif fam == "K":
        win = _clamp_int(p.get("win", 20), 5, 126)
        decay_d = _ewma_to_decay_window(p.get("a", 0.20), lo=3, hi=40)
        sign = "" if int(round(p.get("dir", 0))) >= 1 else "-"
        core = f"{sign}ts_corr(rank(close), rank(volume), {win})"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_pv_corr"

    elif fam == "Q":
        wq = max(0.05, min(0.95, p.get("wq", 0.5)))
        wt = round(1.0 - wq, 3)
        win = _clamp_int(p.get("win", 63), 10, 252)
        decay_d = _ewma_to_decay_window(p.get("a", 0.12), lo=3, hi=50)
        accr = f"ts_zscore((cashflow_op - operating_income) / (abs(assets) + 1), {win})"
        aturn = f"ts_zscore(sales / (abs(assets) + 1), {win})"
        core = f"{_fmt_num(wq)} * {accr} + {_fmt_num(wt)} * {aturn}"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_accruals_quality"

    elif fam == "M":
        wl = _clamp_int(p.get("wl", 63), 15, 252)
        wr = max(0.0, min(1.5, p.get("wr", 0.5)))
        decay_d = _ewma_to_decay_window(p.get("a", 0.15), lo=3, hi=45)
        mom = f"zscore(ts_mean(returns, {wl}) / (ts_std_dev(returns, {wl}) + 0.001))"
        if wr > 0.0:
            rev = "zscore(ts_mean(returns, 5) / (ts_std_dev(returns, 20) + 0.001))"
            core = f"{mom} - {_fmt_num(wr)} * {rev}"
        else:
            core = mom
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_vol_momentum"

    elif fam == "R":
        sub = _clamp_int(p.get("sub", 0), 0, 3)
        decay_d = _ewma_to_decay_window(p.get("a", 0.18), lo=3, hi=45)
        sign = "" if int(round(p.get("dir", 1))) >= 1 else "-"
        if sub == 1:
            base = "rank(cashflow_op / (abs(assets) + 1)) * rank(-ts_mean(returns, 5))"
        elif sub == 2:
            base = "rank(operating_income / (abs(sales) + 1)) * rank(-abs(returns) / (volume / (adv20 + 1) + 0.01))"
        elif sub == 3:
            base = "rank(-debt / (abs(equity) + 1)) * rank((vwap - close) / (abs(close) + 0.01))"
        else:
            base = "rank(ebitda / (abs(enterprise_value) + 1)) * rank((vwap - close) / (abs(close) + 0.01))"
        core = f"{sign}({base})" if sign else base
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_rank_interaction"

    elif fam == "B":
        f1 = _clamp_int(p.get("f1", 0), 0, len(_BLEND_CORES) - 1)
        f2 = _clamp_int(p.get("f2", 4), 0, len(_BLEND_CORES) - 1)
        if f2 == f1:
            f2 = (f1 + 1) % len(_BLEND_CORES)
        wb = max(0.20, min(0.80, p.get("wb", 0.60)))
        wb2 = round(1.0 - wb, 3)
        decay_d = _ewma_to_decay_window(p.get("a", 0.15), lo=3, hi=50)
        core = f"{_fmt_num(wb)} * zscore({_BLEND_CORES[f1]}) + {_fmt_num(wb2)} * zscore({_BLEND_CORES[f2]})"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_cross_blend"

    elif fam == "T":
        win = _clamp_int(p.get("win", 40), 10, 126)
        decay_d = _ewma_to_decay_window(p.get("a", 0.15), lo=3, hi=45)
        sign = "" if int(round(p.get("dir", 0))) >= 1 else "-"
        core = f"{sign}ts_skewness(returns, {win})"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_tail_skew"

    elif fam == "L":
        win = _clamp_int(p.get("win", 63), 10, 252)
        decay_d = _ewma_to_decay_window(p.get("a", 0.12), lo=3, hi=50)
        sign = "" if int(round(p.get("dir", 0))) >= 1 else "-"
        core = f"{sign}ts_zscore(capex / (abs(assets) + 1), {win})"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_capex_discipline"

    elif fam == "E":
        win = _clamp_int(p.get("win", 63), 10, 252)
        decay_d = _ewma_to_decay_window(p.get("a", 0.12), lo=3, hi=50)
        sign = "" if int(round(p.get("dir", 1))) >= 1 else "-"
        core = f"{sign}(ts_delta(cashflow_op / (abs(assets) + 1), {win}) / (ts_std_dev(cashflow_op / (abs(assets) + 1), {win}) + 0.001))"
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_cf_acceleration"

    elif fam == "A":
        wd = max(0.0, min(1.5, p.get("wd", 0.5)))
        ws = max(0.0, min(1.5, p.get("ws", 0.2)))
        decay_d = _ewma_to_decay_window(p.get("a", 0.10), lo=3, hi=60)
        parts = ["zscore(ts_delta(est_eps_fy1_mean, 5) / (abs(close) + 0.01))"]
        if wd > 0.0:
            parts.append(f"- {_fmt_num(wd)} * zscore(est_eps_fy1_std / (abs(est_eps_fy1_mean) + 0.05))")
        if ws > 0.0:
            parts.append(f"+ {_fmt_num(ws)} * zscore((est_eps_fy1_mean - est_eps_fy1_median) / (abs(est_eps_fy1_mean) + 0.05))")
        expr = _wrap_transform(" ".join(parts), mode, decay_d)
        dataset_id = "labs_evo_analyst"

    else:
        win_b = _ewma_to_decay_window(p.get("ba", 0.05), lo=10, hi=120)
        decay_d = _ewma_to_decay_window(p.get("sa", 0.20), lo=3, hi=40)
        wv = max(0.0, min(1.5, p.get("wv", 0.0)))
        base = (
            f"zscore(-ts_regression(returns, group_mean(returns, 1, market), {win_b}, rettype=0)"
            f" / (ts_std_dev(returns, {win_b}) + 0.001))"
        )
        if wv > 0.0:
            vwap_term = "zscore(((vwap - close) / (abs(close) + 0.01)) * sqrt(min(max(volume / (adv20 + 1), 0.2), 3.0)))"
            core = f"{base} + {_fmt_num(wv)} * {vwap_term}"
        else:
            core = base
        expr = _wrap_transform(core, mode, decay_d)
        dataset_id = "labs_evo_pv_beta"

    return {
        "family": fam,
        "recipe": str(recipe).strip(),
        "expression": expr,
        "dataset_id": dataset_id,
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "decay": 0,
            "truncation": trunc,
            "neutralization": "SUBINDUSTRY",
            "language": "FASTEXPR",
            "simulationMode": "FULL",
        },
    }


def _registry_path(root: Path) -> Path:
    return root / "data_persistence" / "labs_ingested_recipes.json"


def _load_registry(root: Path) -> dict[str, Any]:
    _reg_guard = "P660_LABS_INGEST_DEDUP_AND_REG_GUARD"
    _ = _reg_guard
    p = _registry_path(root)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                if not isinstance(data.get("recipes"), dict):
                    data["recipes"] = {}
                recipes = data["recipes"]
                legacy_seen = data.get("seen")
                if isinstance(legacy_seen, dict):
                    for _k, _v in legacy_seen.items():
                        if isinstance(_v, dict):
                            rkey = str(_v.get("recipe") or "").strip()
                            if rkey and rkey not in recipes:
                                recipes[rkey] = {
                                    "sharpe": _v.get("sharpe", 0.0),
                                    "fitness": _v.get("fitness", 0.0),
                                    "turnover": _v.get("turnover", 0.0),
                                    "family": rkey.split("|", 1)[0].upper(),
                                    "expression": _v.get("expression", ""),
                                    "ingested_at_utc": _v.get("ingested_at") or _v.get("ingested_at_utc", ""),
                                }
                if not isinstance(data.get("batches"), list):
                    data["batches"] = []
                return data
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at labs_recipe_transpiler.py:%d: %s", type(_srm_exc).__name__, 318, _srm_exc)
    return {"recipes": {}, "batches": []}


def _save_registry(root: Path, reg: dict[str, Any]) -> None:
    p = _registry_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p, reg, indent=2, allow_nan=False)


def ingest_labs_payload(
    payload: dict[str, Any],
    *,
    root: Path | str = ".",
    min_sharpe: float = 1.65,
    min_fitness: float | None = None,
    max_turnover: float = 0.45,
) -> dict[str, Any]:
    """Validate, transpile, deduplicate, and write qualified Labs recipes into ai_tuned_alphas/."""
    root_path = Path(root).resolve()
    if not isinstance(payload, dict):
        raise ValueError("payload_recipes_must_be_list")
    if "recipes" in payload:
        raw_items = payload.get("recipes")
        if not isinstance(raw_items, list):
            raise ValueError("payload_recipes_must_be_list")
        eff_min_fitness = float(1.25 if min_fitness is None else min_fitness)
    elif isinstance(payload.get("text"), str):
        raw_items = extract_recipes_from_text(payload["text"])
        eff_min_fitness = float(0.90 if min_fitness is None else min_fitness)
    else:
        raise ValueError("payload_recipes_must_be_list")

    eff_min_sharpe = float(min_sharpe) if math.isfinite(float(min_sharpe)) else 1.65
    eff_min_fitness = eff_min_fitness if math.isfinite(eff_min_fitness) else 1.25
    eff_max_turnover = float(max_turnover) if math.isfinite(float(max_turnover)) else 0.45

    with _LEDGER_LOCK:
        reg = _load_registry(root_path)
        seen: dict[str, Any] = reg["recipes"]
        seen_exprs: set[str] = {
            str(v.get("expression") or "").strip()
            for v in seen.values()
            if isinstance(v, dict) and str(v.get("expression") or "").strip()
        }
        now_utc = datetime.now(timezone.utc)
        ts_tag = now_utc.strftime("%Y%m%d_%H%M%S")

        accepted: list[dict[str, Any]] = []
        skipped_threshold = 0
        skipped_duplicate = 0
        errors: list[str] = []

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            recipe_str = str(item.get("recipe") or "").strip()
            if not recipe_str:
                continue
            raw_sh = item.get("sharpe", 0.0)
            raw_fit = item.get("fitness", 0.0)
            raw_tvr = item.get("turnover", 1.0)
            if isinstance(raw_sh, bool) or isinstance(raw_fit, bool) or isinstance(raw_tvr, bool):
                errors.append(f"bad_metrics:{recipe_str}")
                continue
            try:
                sh = float(raw_sh)
                fit = float(raw_fit)
                tvr = float(raw_tvr)
            except (TypeError, ValueError):
                errors.append(f"bad_metrics:{recipe_str}")
                continue
            if not (math.isfinite(sh) and math.isfinite(fit) and math.isfinite(tvr)):
                errors.append(f"non_finite_metrics:{recipe_str}")
                continue

            if sh < eff_min_sharpe or fit < eff_min_fitness or tvr < 0.0 or tvr > eff_max_turnover:
                skipped_threshold += 1
                continue

            try:
                transpiled = transpile_recipe_to_fastexpr(recipe_str)
            except Exception as exc:
                errors.append(f"transpile_err:{recipe_str}:{exc}")
                continue

            canon_recipe = transpiled["recipe"]
            canon_expr = str(transpiled.get("expression") or "").strip()
            if canon_recipe in seen or (canon_expr and canon_expr in seen_exprs):
                skipped_duplicate += 1
                continue
            if canon_expr:
                seen_exprs.add(canon_expr)

            seen[canon_recipe] = {
                "sharpe": sh,
                "fitness": fit,
                "turnover": tvr,
                "family": transpiled["family"],
                "expression": transpiled["expression"],
                "ingested_at_utc": now_utc.isoformat(),
            }
            accepted.append({
                "expression": transpiled["expression"],
                "priority": 98,
                "dataset_id": transpiled["dataset_id"],
                "source": "BRAIN_LABS_EVOSCREEN",
                "track_hint": "POWER_POOL",
                "tuning_rationale": f"Labs auto-bridge S={sh:+.2f} F={fit:+.2f} T={tvr:.3f} | {canon_recipe}",
                "settings": transpiled["settings"],
            })

        out_file_name = None
        if accepted:
            out_dir = root_path / "ai_tuned_alphas"
            out_dir.mkdir(parents=True, exist_ok=True)
            uniq = uuid.uuid4().hex[:6]
            out_file_name = f"ai_tuned_batch_labs_{ts_tag}_{uniq}.json"
            batch_doc = {
                "batch_id": f"labs_{ts_tag}_{uniq}",
                "created_utc": now_utc.isoformat(),
                "source": "BRAIN_LABS_AUTO_BRIDGE_P271",
                "candidates": accepted,
            }
            atomic_write_json(out_dir / out_file_name, batch_doc, indent=2, allow_nan=False)
            reg["batches"].append({
                "file": out_file_name,
                "count": len(accepted),
                "created_utc": now_utc.isoformat(),
            })
            reg["batches"] = reg["batches"][-100:]
            _save_registry(root_path, reg)

        return {
            "ok": True,
            "received": len(raw_items),
            "parsed": len(raw_items),
            "qualified": len(accepted) + skipped_duplicate,
            "new_written": len(accepted),
            "skipped_duplicate": skipped_duplicate,
            "skipped_dups": skipped_duplicate,
            "skipped_threshold": skipped_threshold,
            "batch_file": out_file_name,
            "total_ingested": len(seen),
            "errors": errors,
        }


def get_labs_bridge_status(root: Path | str = ".") -> dict[str, Any]:
    with _LEDGER_LOCK:
        reg = _load_registry(Path(root).resolve())
        recipes = reg.get("recipes", {})
        batches = reg.get("batches", [])

        def _safe_fit(row: dict[str, Any]) -> float:
            raw_v = row.get("fitness", 0.0)
            if isinstance(raw_v, bool):
                return float("-inf")
            try:
                val = float(raw_v)
                return val if math.isfinite(val) else float("-inf")
            except (TypeError, ValueError):
                return float("-inf")

        top = sorted(
            (
                {"recipe": k, **(v if isinstance(v, dict) else {})}
                for k, v in recipes.items()
            ),
            key=_safe_fit,
            reverse=True,
        )[:5]
        return {
            "ok": True,
            "total_ingested": len(recipes),
            "batches_count": len(batches),
            "latest_batch": batches[-1] if batches else None,
            "top_recipes": top,
        }
