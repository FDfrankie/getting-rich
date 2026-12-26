"""Bounded Single-Failure Parameter Binary Search for WorldQuant BRAIN Near-Misses.

Triggers ONLY when:
  - Exactly 1 check failed (len(failed_checks) == 1)
  - Candidate is genuinely near-miss (abs(sharpe) >= 1.10)
Performs bounded bracket midpoint probing (max 3-4 steps) on the parameter
most directly responsible for the single failing check, tagging outputs as
`PARAMETER_VARIANT` (never counted as Structural Novelty).
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class BinarySearchBracket:
    param_name: str
    low: float
    high: float
    current: float
    is_int: bool = False

    def next_midpoints(self, last_direction: str = "BOTH") -> list[float | int]:
        """Return bounded midpoint candidates from [low, current] and/or [current, high]."""
        pts: list[float] = []
        if last_direction in ("LOWER", "BOTH") and self.current > self.low:
            pts.append((self.low + self.current) / 2.0)
        if last_direction in ("UPPER", "BOTH") and self.high > self.current:
            pts.append((self.current + self.high) / 2.0)

        out: list[float | int] = []
        seen: set[float | int] = set()
        for v in pts:
            val: float | int = int(round(v)) if self.is_int else round(v, 4)
            if val != (int(round(self.current)) if self.is_int else round(self.current, 4)) and val not in seen:
                seen.add(val)
                out.append(val)
        return out


def _format_float_param(value: float) -> str:
    formatted = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return formatted if formatted else "0"


def _replace_hump(expr: str, new_hump: float) -> str:
    num_str = _format_float_param(new_hump)
    if re.search(r"hump\s*=\s*\d+(?:\.\d+)?", expr):
        return re.sub(r"(hump\s*=\s*)\d+(?:\.\d+)?", rf"\g<1>{num_str}", expr, count=1)
    return f"hump({expr}, hump={num_str})"


def _find_primary_window_span(expr: str) -> tuple[int, int, int] | None:
    for m in re.finditer(r"ts_[a-z_]+\(", expr):
        depth = 1
        idx = m.end()
        last_comma = -1
        while idx < len(expr) and depth > 0:
            ch = expr[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "," and depth == 1:
                arg_tail = expr[idx + 1:]
                wm = re.match(r"\s*(\d+)\s*(?:,|\))", arg_tail)
                if wm:
                    return int(wm.group(1)), idx + 1 + wm.start(1), idx + 1 + wm.end(1)
                last_comma = idx
            idx += 1
        if last_comma != -1:
            wm = re.match(r"\s*(\d+)\s*\)", expr[last_comma + 1:])
            if wm:
                return int(wm.group(1)), last_comma + 1 + wm.start(1), last_comma + 1 + wm.end(1)
    return None


def _replace_first_window(expr: str, old_w: int, new_w: int) -> str:
    found = _find_primary_window_span(expr)
    if found is not None and found[0] == old_w:
        return f"{expr[:found[1]]}{new_w}{expr[found[2]:]}"
    return re.sub(rf"(,\s*){old_w}(\s*[,)])", rf"\g<1>{new_w}\g<2>", expr, count=1)


def _extract_primary_window(expr: str) -> int | None:
    found = _find_primary_window_span(expr)
    if found is not None:
        return found[0]
    return None


def generate_single_failure_binary_search(
    expression: str,
    base_settings: Mapping[str, Any],
    *,
    failed_checks: list[str],
    sharpe: float,
    turnover: float | None = None,
    max_candidates: int = 3,
) -> list[dict[str, Any]]:
    """Generate bounded binary-search midpoint variants when exactly ONE check failed."""
    failed = [str(c).upper() for c in failed_checks if c]
    if len(failed) != 1 or isinstance(sharpe, bool):
        return []
    try:
        sharpe_f = float(sharpe)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(sharpe_f) or abs(sharpe_f) < 1.10:
        return []

    check = failed[0]
    expr = str(expression or "").strip()
    if not expr:
        return []

    raw_decay = base_settings.get("decay")
    base_decay = 4
    if raw_decay is not None and not isinstance(raw_decay, bool):
        try:
            df = float(raw_decay)
            if math.isfinite(df):
                base_decay = int(df)
        except (TypeError, ValueError) as _exc_l129:
            _logger.debug("Suppressed %s at param_binary_search.py:129: %s", type(_exc_l129).__name__, _exc_l129)
    raw_trunc = base_settings.get("truncation")
    base_trunc = 0.05
    if raw_trunc is not None and not isinstance(raw_trunc, bool):
        try:
            tf = float(raw_trunc)
            if math.isfinite(tf) and tf > 0.0:
                base_trunc = tf
        except (TypeError, ValueError) as _exc_l138:
            _logger.debug("Suppressed %s at param_binary_search.py:138: %s", type(_exc_l138).__name__, _exc_l138)
    out: list[dict[str, Any]] = []

    if "TURNOVER" in check or "FITNESS" in check:
        to = float(turnover) if turnover is not None else 0.35
        if to >= 0.30 or "HIGH_TURNOVER" in check:
            decay_br = BinarySearchBracket("decay", low=float(base_decay), high=16.0, current=float(base_decay), is_int=True)
            for mid_d in decay_br.next_midpoints("UPPER"):
                s = dict(base_settings)
                s["decay"] = int(mid_d)
                out.append({
                    "name": f"BinSearch_Decay_{mid_d}",
                    "expression": expr,
                    "settings": s,
                    "reason": f"BINARY_SEARCH_DECAY:{base_decay}->{mid_d}",
                    "edit_class": "PARAMETER_VARIANT",
                    "structural_novelty": False,
                })
            h_match = re.search(r"hump\s*=\s*(\d+(?:\.\d+)?)", expr)
            cur_h = float(h_match.group(1)) if h_match else 0.008
            h_br = BinarySearchBracket("hump", low=cur_h, high=0.024, current=cur_h, is_int=False)
            for mid_h in h_br.next_midpoints("UPPER"):
                out.append({
                    "name": f"BinSearch_Hump_{mid_h}",
                    "expression": _replace_hump(expr, float(mid_h)),
                    "settings": dict(base_settings),
                    "reason": f"BINARY_SEARCH_HUMP:{cur_h}->{mid_h}",
                    "edit_class": "PARAMETER_VARIANT",
                    "structural_novelty": False,
                })
        else:
            decay_br = BinarySearchBracket("decay", low=0.0, high=float(max(2, base_decay)), current=float(base_decay), is_int=True)
            for mid_d in decay_br.next_midpoints("LOWER"):
                s = dict(base_settings)
                s["decay"] = int(mid_d)
                out.append({
                    "name": f"BinSearch_DecayDown_{mid_d}",
                    "expression": expr,
                    "settings": s,
                    "reason": f"BINARY_SEARCH_DECAY_DOWN:{base_decay}->{mid_d}",
                    "edit_class": "PARAMETER_VARIANT",
                    "structural_novelty": False,
                })

    elif "WEIGHT" in check or "CONCENTRATION" in check:
        trunc_br = BinarySearchBracket("truncation", low=0.02, high=max(0.06, base_trunc), current=base_trunc, is_int=False)
        for mid_t in trunc_br.next_midpoints("LOWER"):
            s = dict(base_settings)
            s["truncation"] = float(mid_t)
            out.append({
                "name": f"BinSearch_Trunc_{mid_t}",
                "expression": expr,
                "settings": s,
                "reason": f"BINARY_SEARCH_TRUNCATION:{base_trunc}->{mid_t}",
                "edit_class": "PARAMETER_VARIANT",
                "structural_novelty": False,
            })

    elif "SHARPE" in check or "2Y_SHARPE" in check:
        w = _extract_primary_window(expr)
        if w is not None and w >= 4:
            w_br = BinarySearchBracket("window", low=float(max(3, w // 2)), high=float(min(120, w * 2)), current=float(w), is_int=True)
            for mid_w in w_br.next_midpoints("BOTH"):
                cand_expr = _replace_first_window(expr, w, int(mid_w))
                if cand_expr != expr:
                    out.append({
                        "name": f"BinSearch_Win_{w}_to_{mid_w}",
                        "expression": cand_expr,
                        "settings": dict(base_settings),
                        "reason": f"BINARY_SEARCH_WINDOW:{w}->{mid_w}",
                        "edit_class": "PARAMETER_VARIANT",
                        "structural_novelty": False,
                    })

    return out[:max(1, int(max_candidates))]
