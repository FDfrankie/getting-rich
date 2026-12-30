from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b(?!\s*\()")
_STOP_WORDS = {
    "rank", "zscore", "winsorize", "group_rank", "group_zscore", "group_neutralize",
    "ts_decay_linear", "ts_mean", "ts_std_dev", "ts_delta", "ts_rank", "ts_zscore",
    "ts_corr", "ts_sum", "ts_delay", "ts_backfill", "ts_target_tvr_decay",
    "vector_neut", "regression_neut", "hump", "vec_avg", "log", "tanh", "bucket", "densify",
    "trade_when", "divide", "subtract", "add", "multiply", "abs", "sign", "signed_power",
    "subindustry", "industry", "sector", "market", "country", "exchange",
    "std", "driver", "gaussian", "uniform", "cauchy", "true", "false", "nan",
    "lambda_min", "lambda_max", "target_tvr", "rettype", "range", "buckets", "sigma", "filter", "scale",
    "newval", "lower", "upper", "constant", "days", "skip", "pct", "mode", "longscale", "shortscale",
}

_ASSIGN_LHS_RE = re.compile(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")


def _split_last_semicolon_stmt(expr: str) -> tuple[str, str]:
    s = str(expr or "").strip()
    if ";" not in s:
        return "", s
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
        return "", s
    prefix = s[:last_semi].strip()
    tail = s[last_semi + 1 :].strip()
    if not tail:
        return "", s
    return prefix, tail

_CANONICAL_CROWDED_FACTORS: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("short_reversal", "winsorize(zscore(-ts_delta(close, 5)), std=3.0)", frozenset({"close", "returns", "vwap"})),
    ("momentum_20", "winsorize(zscore(ts_delta(close, 20) / close), std=3.0)", frozenset({"close", "returns"})),
    ("momentum_60", "winsorize(zscore(ts_delta(close, 60) / close), std=3.0)", frozenset({"close", "returns"})),
    ("realized_vol", "winsorize(zscore(ts_std_dev(returns, 20)), std=3.0)", frozenset({"returns", "close", "high", "low"})),
    ("liquidity_adv20", "winsorize(zscore(log(adv20 + 1.0)), std=3.0)", frozenset({"adv20", "volume"})),
    ("size_cap", "winsorize(zscore(log(cap + 1.0)), std=3.0)", frozenset({"cap", "sharesout"})),
    ("accruals_cf", "winsorize(zscore(divide(cashflow_op, add(assets, 1.0))), std=3.0)", frozenset({"cashflow_op", "assets", "income"})),
)


def _extract_fields(expr: str) -> frozenset[str]:
    raw = str(expr or "").lower()
    local_vars = set(_ASSIGN_LHS_RE.findall(raw))
    toks = _TOKEN_RE.findall(raw)
    return frozenset(
        t for t in toks
        if t not in _STOP_WORDS and t not in local_vars and len(t) >= 3 and not t.isdigit()
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union) if union else 0.0


class CrowdedFactorBank:
    def __init__(self, vault_path: str | Path | None = None, *, crowding_threshold: float = 0.65) -> None:
        self.crowding_threshold = float(crowding_threshold)
        self._factors: list[tuple[str, str, frozenset[str], str]] = [
            (name, fexpr, flds, "ALL") for name, fexpr, flds in _CANONICAL_CROWDED_FACTORS
        ]
        if vault_path is not None:
            vp = Path(vault_path)
            if vp.is_file():
                self._load_vault(vp)

    def _load_vault(self, vp: Path) -> None:
        try:
            raw = json.loads(vp.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, Mapping):
            return
        for bucket in ("submitted", "consultant_reserve"):
            for item in raw.get(bucket) or []:
                if not isinstance(item, Mapping):
                    continue
                expr = str(item.get("expression") or "").strip()
                if not expr:
                    continue
                sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
                reg = str(sett.get("region") or item.get("region") or "USA").strip().upper()
                aid = str(item.get("alpha_id") or f"{bucket}_{len(self._factors)}")
                flds = _extract_fields(expr)
                if flds:
                    self._factors.append((f"vault:{bucket}:{aid}", expr, flds, reg))

    def evaluate_crowding(
        self,
        expression: str,
        region: str = "USA",
        panel_corr_map: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        reg_u = str(region or "USA").strip().upper() or "USA"
        flds = _extract_fields(expression)
        best_score = 0.0
        best_name = ""
        best_expr = ""
        for name, fexpr, ref_flds, freg in self._factors:
            if freg != "ALL" and freg != reg_u:
                continue
            jac = _jaccard(flds, ref_flds)
            ref_expr_flds = _extract_fields(fexpr)
            if flds and flds == ref_expr_flds:
                sim = 1.0
            elif flds and flds.issubset(ref_flds):
                sim = max(jac, 0.75 * float(len(flds)) / float(max(1, len(ref_flds))))
            else:
                sim = jac
            if sim > best_score:
                best_score = sim
                best_name = name
                best_expr = fexpr
        if isinstance(panel_corr_map, Mapping):
            for fname, corr_val in panel_corr_map.items():
                ac = abs(float(corr_val or 0.0))
                if ac > best_score:
                    best_score = ac
                    best_name = str(fname)
                    best_expr = next((fe for nm, fe, _, _ in self._factors if nm == fname), "ts_delta(close, 5)")
        is_crowded = best_score >= self.crowding_threshold
        return {
            "is_crowded": bool(is_crowded),
            "max_crowding_score": round(float(best_score), 4),
            "matched_factor": best_name,
            "matched_expression": best_expr,
            "threshold": self.crowding_threshold,
            "auto_orthogonalized_expr": self.auto_orthogonalize(expression, best_expr) if is_crowded else expression,
        }

    def auto_orthogonalize(self, expression: str, factor_expr: str = "") -> str:
        expr = str(expression or "").strip()
        if not expr:
            return ""
        prefix, tail = _split_last_semicolon_stmt(expr)
        low = tail.lower()
        full_low = expr.lower()

        def _join(new_tail: str) -> str:
            return f"{prefix}; {new_tail}" if prefix else new_tail

        if "vector_neut(" in full_low:
            if low.startswith("group_neutralize(winsorize(zscore("):
                if "quantile(" not in low:
                    return _join(f"quantile({tail}, driver=gaussian, sigma=1.0)")
                return _join(f"signed_power(zscore({tail}), 1.5)")
            if low.startswith("winsorize(zscore("):
                if "group_neutralize(" not in low:
                    return _join(f"group_neutralize({tail}, subindustry)")
                if "quantile(" not in low:
                    return _join(f"quantile({tail}, driver=gaussian, sigma=1.0)")
                return expr
            if low.startswith("group_neutralize("):
                if "winsorize(" in low and "zscore(" in low:
                    return _join(f"quantile({tail}, driver=gaussian, sigma=1.0)") if "quantile(" not in low else expr
                if "winsorize(" in low:
                    return _join(f"zscore({tail})")
                if "zscore(" in low:
                    return _join(f"winsorize({tail}, std=3.0)")
                return _join(f"winsorize(zscore({tail}), std=3.0)")
            if low.startswith("quantile(") or low.startswith("hump("):
                return _join(f"group_neutralize({tail}, subindustry)") if "group_neutralize(" not in low else expr
            if low.startswith("winsorize("):
                return _join(f"zscore({tail})") if "zscore(" not in low else _join(f"group_neutralize({tail}, subindustry)")
            if low.startswith("zscore("):
                return _join(f"winsorize({tail}, std=3.0)") if "winsorize(" not in low else _join(f"group_neutralize({tail}, subindustry)")
            return _join(f"group_neutralize(winsorize(zscore({tail}), std=3.0), subindustry)")
        f_ref = str(factor_expr or "").strip()
        f_low = f_ref.lower()
        _unsafe_ref = (
            not f_ref
            or ";" in f_ref
            or f_low == full_low
            or f_low == low
            or len(f_ref) > 160
            or any(op in f_low for op in ("ts_target_tvr_decay(", "hump(", "trade_when(", "vector_neut("))
        )
        if _unsafe_ref:
            f_ref = "ts_zscore(returns, 20)"
        _base_ortho = f"vector_neut({tail}, {f_ref})"
        _wrap = _base_ortho
        if not low.startswith("zscore(") and not low.startswith("winsorize(zscore("):
            _wrap = f"zscore({_wrap})"
        if not low.startswith("winsorize("):
            _wrap = f"winsorize({_wrap}, std=3.0)"
        return _join(_wrap)

    @property
    def factor_count(self) -> int:
        return len(self._factors)
