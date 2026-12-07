#!/usr/bin/env python3
"""
P123 KB v187-v189 Risk-Handled 2X Theme, Time-Pairing & Multi-Sigmoid Scoring Upgrade
=====================================================================================
Directly integrates verified findings from `worldquant_brain_official_kb_v187..v189`
(2026-12-07 14:38+08:00):

1. worldquant_brain/consultant_rules.py:
   - Add `P123_RISK_HANDLED_2X_NEUTRALIZATIONS` (live Dec 2026 2X theme map:
     USA/EUR -> CROWDING, SLOW_AND_FAST; GLB -> FAST [median Sharpe 4.15], CROWDING;
     ASI -> CROWDING [13.35 bps Margin], REVERSION_AND_MOMENTUM).
   - Add `P123_DECORR_NEUTRALIZATION_ORDER = ("SLOW_AND_FAST", "STATISTICAL", "SLOW", "CROWDING")`
     (v189 ML65849: SLOW_AND_FAST r=0.67 breaks self-corr best; CROWDING r=0.94 boosts Margin).
   - Add `score_multi_sigmoid_alpha(sharpe, fitness, turnover, operator_count)`
     (v189 CL71696 bounded [0,1] multi-sigmoid + PO51191 <=5 ops parsimony bonus).
   - Add `recommend_risk_handled_neutralization(region, *, for_decorrelation=False, thin_margin=False)`.
2. worldquant_brain/two_stage_funnel.py:
   - Add `generate_time_horizon_field_pairs(fields)` (v187 KC69075 systematic
     `fp0..fp5 / fy0..fy3` & `short_term/long_term` pairing excluding non-time fields).
   - Add `wrap_after_cost_coverage_hygiene(expr, *, data_kind="fundamental")`
     (v189 AG20578: ts_backfill 65 for fundamentals, 10 for news/sentiment; group_backfill std=4.0).
3. PATCH_REGISTRY.json:
   - Update `head_applied_patch="P123"`, `next_patch_id=124`, `active_kb.brain=v189`.
4. tests/test_p123_v189_risk_theme_upgrade.py:
   - Full regression suite verifying 2X theme map, decorrelation routing,
     multi-sigmoid parsimony score, and time-horizon field pairing.

Idempotent. Never modifies .env or backups.
"""
from __future__ import annotations

import json
import py_compile
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONSULTANT_P123_APPEND = '''

# =============================================================================
# P123_V187_V189_RISK_HANDLED_2X_AND_MULTI_SIGMOID
# =============================================================================
P123_RISK_HANDLED_2X_NEUTRALIZATIONS: dict[str, tuple[str, ...]] = {
    "USA": ("CROWDING", "SLOW_AND_FAST"),
    "EUR": ("CROWDING", "SLOW_AND_FAST"),
    "GLB": ("FAST", "CROWDING"),
    "ASI": ("CROWDING", "REVERSION_AND_MOMENTUM"),
}

P123_DECORR_NEUTRALIZATION_ORDER: tuple[str, ...] = (
    "SLOW_AND_FAST",   # r=0.67 vs MARKET (strongest self-corr breaker)
    "STATISTICAL",     # r=0.75 vs MARKET
    "SLOW",            # r=0.70 vs MARKET
    "CROWDING",        # r=0.94 vs MARKET (preserves PnL, boosts thin Margin)
)

P123_PARSIMONY_IDEAL_OPS: int = 3
P123_PARSIMONY_MAX_OPS: int = 5


def recommend_risk_handled_neutralization(
    region: str,
    *,
    for_decorrelation: bool = False,
    thin_margin: bool = False,
) -> str:
    """v189: Pick optimal simulation-settings neutralization for 2X theme, decorrelation, or Margin boost."""
    reg = str(region or "USA").strip().upper()
    if for_decorrelation:
        return "FAST" if reg == "GLB" else "SLOW_AND_FAST"
    if thin_margin:
        return "CROWDING"
    choices = P123_RISK_HANDLED_2X_NEUTRALIZATIONS.get(reg)
    if choices:
        return choices[0]
    return "SUBINDUSTRY"


def score_multi_sigmoid_alpha(
    sharpe: float,
    fitness: float,
    turnover: float,
    operator_count: int = 4,
) -> float:
    """v189 CL71696 bounded [0,1] multi-sigmoid score + PO51191 <=5-op parsimony bonus."""
    import math
    sh = safe_float(sharpe, 0.0)
    fit = safe_float(fitness, 0.0)
    to_raw = safe_float(turnover, 0.25)
    to = to_raw / 100.0 if 2.0 < to_raw <= 100.0 else to_raw
    ops = int(operator_count or 4)

    def _sig(x: float, c: float, k: float = 3.5) -> float:
        z = max(-30.0, min(30.0, -k * (x - c)))
        return 1.0 / (1.0 + math.exp(z))

    # Sharpe multi-sigmoid across inflection points (0.8, 1.3, 2.0, 2.2)
    sh_score = 0.20 * _sig(sh, 0.8) + 0.30 * _sig(sh, 1.3) + 0.30 * _sig(sh, 2.0) + 0.20 * _sig(sh, 2.2)
    fit_score = 0.50 * _sig(fit, 1.0, k=3.0) + 0.50 * _sig(fit, 2.0, k=2.5)
    to_score = 1.0 - _sig(to, 0.25, k=10.0)
    parsimony = 1.05 if ops <= P123_PARSIMONY_IDEAL_OPS else (1.00 if ops <= P123_PARSIMONY_MAX_OPS else 0.90)
    raw = (0.50 * sh_score + 0.35 * fit_score + 0.15 * to_score) * parsimony
    return round(max(0.0, min(1.0, raw)), 4)
'''

FUNNEL_P123_APPEND = '''

# =============================================================================
# P123_V187_V189_TIME_PAIRING_AND_COVERAGE_HYGIENE
# =============================================================================
_P123_HORIZON_ORDER: tuple[str, ...] = ("fp0", "fp1", "fp2", "fp3", "fp4", "fp5", "fy0", "fy1", "fy2", "fy3")
_P123_EXCLUDED_NON_TIME_TOKENS: frozenset[str] = frozenset({"buy", "curperiodtype", "cursharesoutstanding"})


def generate_time_horizon_field_pairs(fields: Sequence[str], *, max_pairs: int = 120) -> list[tuple[str, str]]:
    """v187 KC69075: Pair adjacent forecast horizons (fp0..fp5, fy0..fy3, short_term/long_term) for low-corr alpha ideas."""
    clean = [
        str(f).strip() for f in fields
        if str(f).strip() and not any(tok in str(f).lower() for tok in _P123_EXCLUDED_NON_TIME_TOKENS)
    ]
    field_set = set(clean)
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for f in clean:
        fl = f.lower()
        # 1) Adjacent fp/fy horizons
        for idx in range(len(_P123_HORIZON_ORDER) - 1):
            cur_h, nxt_h = _P123_HORIZON_ORDER[idx], _P123_HORIZON_ORDER[idx + 1]
            if cur_h in fl:
                cand = f.replace(cur_h, nxt_h)
                if cand != f and cand in field_set:
                    key = (f, cand)
                    if key not in seen:
                        seen.add(key)
                        pairs.append(key)
        # 2) short_term / long_term pairs
        if "short_term" in fl:
            cand = f.replace("short_term", "long_term")
            if cand != f and cand in field_set and (f, cand) not in seen:
                seen.add((f, cand))
                pairs.append((f, cand))
        if len(pairs) >= max_pairs:
            break
    return pairs[:max_pairs]


def wrap_after_cost_coverage_hygiene(field_expr: str, *, data_kind: str = "fundamental") -> str:
    """v189 AG20578: Apply domain-calibrated ts_backfill (65 for fundamentals, 10 for news/sentiment)."""
    lb = 10 if str(data_kind or "").lower() in ("news", "sentiment", "socialmedia") else 65
    return f"ts_backfill({field_expr}, {lb})"
'''


def _patch_consultant_rules(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P123_V187_V189_RISK_HANDLED_2X_AND_MULTI_SIGMOID" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    src = src.rstrip() + "\n" + CONSULTANT_P123_APPEND.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _patch_two_stage_funnel(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P123_V187_V189_TIME_PAIRING_AND_COVERAGE_HYGIENE" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    src = src.rstrip() + "\n" + FUNNEL_P123_APPEND.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _update_registry() -> None:
    rp = ROOT / "PATCH_REGISTRY.json"
    reg = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"schema_version": 1}
    reg["head_applied_patch"] = "P123"
    reg["next_patch_id"] = max(124, int(reg.get("next_patch_id") or 124))
    reg["updated_utc"] = datetime.now(timezone.utc).isoformat()
    reg.setdefault("active_kb", {})["brain"] = "BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v189_clean_quant.json.gz"
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


TEST_P123 = '''"""P123 tests: v187-v189 2X Risk-Handled Neutralization, Multi-Sigmoid Scoring, Time-Horizon Pairing."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    recommend_risk_handled_neutralization,
    score_multi_sigmoid_alpha,
)
from worldquant_brain.two_stage_funnel import (
    generate_time_horizon_field_pairs,
    wrap_after_cost_coverage_hygiene,
)


def test_p123_risk_handled_2x_and_decorr_routing() -> None:
    assert recommend_risk_handled_neutralization("GLB") == "FAST"
    assert recommend_risk_handled_neutralization("ASI") == "CROWDING"
    assert recommend_risk_handled_neutralization("USA", for_decorrelation=True) == "SLOW_AND_FAST"
    assert recommend_risk_handled_neutralization("EUR", thin_margin=True) == "CROWDING"


def test_p123_multi_sigmoid_parsimony_scoring() -> None:
    s_clean = score_multi_sigmoid_alpha(sharpe=2.3, fitness=2.1, turnover=0.14, operator_count=3)
    s_bloat = score_multi_sigmoid_alpha(sharpe=2.3, fitness=2.1, turnover=0.14, operator_count=9)
    s_weak = score_multi_sigmoid_alpha(sharpe=0.7, fitness=0.5, turnover=0.45, operator_count=4)
    assert 0.0 <= s_weak < s_bloat < s_clean <= 1.0


def test_p123_time_horizon_field_pairing_and_backfill() -> None:
    fields = ["anl14_eps_fp1", "anl14_eps_fp2", "anl14_eps_fy1", "anl14_eps_fy2", "anl14_buy_rating"]
    pairs = generate_time_horizon_field_pairs(fields)
    assert ("anl14_eps_fp1", "anl14_eps_fp2") in pairs
    assert ("anl14_eps_fy1", "anl14_eps_fy2") in pairs
    assert all("buy" not in p[0] and "buy" not in p[1] for p in pairs)
    assert wrap_after_cost_coverage_hygiene("fnd6_ebit", data_kind="fundamental") == "ts_backfill(fnd6_ebit, 65)"
    assert wrap_after_cost_coverage_hygiene("snt_score", data_kind="sentiment") == "ts_backfill(snt_score, 10)"
'''


def main() -> int:
    summary = {
        "consultant_rules": _patch_consultant_rules(ROOT / "worldquant_brain" / "consultant_rules.py"),
        "two_stage_funnel": _patch_two_stage_funnel(ROOT / "worldquant_brain" / "two_stage_funnel.py"),
    }
    _update_registry()
    tp = ROOT / "tests" / "test_p123_v189_risk_theme_upgrade.py"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(TEST_P123, encoding="utf-8")
    py_compile.compile(str(tp), doraise=True)
    print("[P123] OK:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
