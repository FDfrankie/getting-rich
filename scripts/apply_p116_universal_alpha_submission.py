#!/usr/bin/env python3
"""
P116 Universal Alpha Submission Engine & AI Rulebook
====================================================
Consolidates ALL WorldQuant BRAIN Consultant Alpha submission tracks into a
single deterministic decision engine + formula-aware 3-section description
generator + authoritative AI rulebook:

1. worldquant_brain/consultant_rules.py:
   - Add `classify_alpha_submission_track(...)` covering all 5 tracks:
       POWER_POOL_COMBINED > POWER_POOL_PURE > REGULAR_ATOM > REGULAR > SUPER
     (Fixes P114's PURE vs COMBINED routing so Combined alphas do NOT burn
      the 1/day & 10/month Pure Power Pool quota!)
   - Add `build_formula_aware_description(...)` that parses actual data fields
     and operators from any FastExpr formula and produces an authentic >=100-char
     3-section English description:
       Idea: ...
       Rationale for data used: ...
       Rationale for operators used: ...
2. worldquant_brain/submit_api.py:
   - Wire `flush_daily_candidates()` to route every candidate via
     `classify_alpha_submission_track()` (distinguishing POWER_POOL_COMBINED
     vs POWER_POOL_PURE vs REGULAR automatically).
   - Wire `submit_alpha()` to use `build_formula_aware_description()` so every
     submitted Alpha gets a unique, formula-specific 3-part description +
     `PowerPoolSelected` tag for both Combined and Pure Power Pool tracks.
3. docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md:
   - Single-source-of-truth rulebook for Antigravity and all collaborating AIs.
4. tests/test_p116_universal_alpha_submission.py:
   - Regression tests covering all 5 tracks, Combined-vs-Pure quota routing,
     and formula-aware descriptions on real user formulas.

Idempotent. Safe to run after P113/P114/P115 or standalone. Never touches .env.
"""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

AI_RULEBOOK_MD = """# WorldQuant BRAIN Consultant — Universal Alpha Submission Rules (For AI)

> **Single Source of Truth** for Antigravity (`agy`) and all collaborating AIs.
> Code enforcement lives in `worldquant_brain/consultant_rules.py` (`classify_alpha_submission_track`, `build_formula_aware_description`), `worldquant_brain/submit_api.py` (`verify_alpha_for_submission`, `patch_alpha_description`, `flush_daily_candidates`, `submit_alpha`), and `worldquant_brain/miner_service.py` (Pure Power Pool mining lane).

## 1. The 5 Official Alpha Submission Tracks (Priority Order)

| Priority | Track (`submission_type`) | Qualification Criteria | Official Exemptions & Traps | Pre-Submit `PATCH /alphas/{id}` | Quota Consumption |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 (Best)** | `POWER_POOL_COMBINED` (`power_pool_scope="COMBINED"`) | Passes **BOTH** Regular (`Sharpe >= region D1/D0`, `Fitness >= 1.0/1.3`, `TO 1%-max_to`, `Margin >= 5 bps`, `Self-Corr < 0.70`, `Prod-Corr < 0.70`) **AND** Power Pool (`<= 8` counted ops, `<= 3` unique fields, `PP Corr < 0.50`, AC-safe `< 0.30` preferred) | **EXEMPT** from Pure Power Pool 1/day & 10/month cap! Must still pass FULL 10Y Regular IS checks. | 3-section English description (`>= 100` chars) + `"tags": ["PowerPoolSelected"]` | Regular `4/day` cap; **0** Pure PP quota |
| **2** | `POWER_POOL_PURE` (`power_pool_scope="PURE"`) | Fails Regular cutoffs, **BUT** passes `Sharpe >= 1.0`, `TO 1%-70%`, `<= 8` counted ops (excl. `ts_backfill`/`group_backfill`), `<= 3` unique fields (excl. grouping fields), `PP Corr < 0.50`, Sub-Universe PASS, matches an **Active Power Pool Theme** | **EXEMPT** from `Fitness`, `Prod Corr`, `IS Ladder`, Regular `Self-Corr`, and mandatory neutralization (unless theme requires). **NEVER** exempt from `Quick Simulate` (must be FULL 10Y) or `Sub-Universe` / `Concentrated Weight`. | 3-section English description (`>= 100` chars) + `"tags": ["PowerPoolSelected"]` | **1/day & 10/month** (after 3 months since first submission) |
| **3** | `REGULAR` (ATOM-tagged) | Passes Regular thresholds + single dataset / non-`pv1` ATOM + 2Y Sharpe pass | **TRAP**: `inst_pnl()` and `convert()` count as `pv1` and silently break non-`pv1` ATOM eligibility! | 3-section English description (`>= 100` chars) | Regular `4/day` cap |
| **4** | `REGULAR` (Standard D1 / D0) | Region-specific D1/D0 Sharpe (`USA 1.58/2.0`, `CHN 2.08/3.50`, etc.), `Fitness >= 1.0/1.3`, `TO 1%-30%` (`IND 40%`), `Margin >= 5 bps`, `Self-Corr < 0.70` (or +10% Sharpe override), `Prod-Corr < 0.70` | `NEUTRALIZATION=NONE` requires `group_neutralize()` or `group_normalize()`. FULL 10Y sim only. | 3-section English description (`>= 100` chars) | Regular `4/day` cap (D0 tracked separately) |
| **5** | `SUPER` (SuperAlpha) | `ACTIVE` alphas only, `Selection Limit >= 10`, total op cap `8,000` (keep `<= 200`) | **Gold Account Trap**: Without SuperAlpha permission, API returns HTTP 400 `"Not permissioned for super simulations"` — must auto-skip cleanly. | `selection_description` (`>= 100` chars) + `combo_description` (`>= 100` chars) | Separate `1/day` SuperAlpha cap (when permissioned) |

## 2. Mandatory 3-Section Description Format

Before `POST /alphas/{id}/submit`, **always** `PATCH /alphas/{id}` with `{"regular": {"description": ...}}` (and `"tags": ["PowerPoolSelected"]` for Combined & Pure Power Pool). Exact English headers required on separate paragraphs (`>= 100` chars total, formula-specific — never generic copy-paste):

```text
Idea: <economic hypothesis / market inefficiency captured by this specific formula>

Rationale for data used: <meaning of the exact data fields and grouping fields used>

Rationale for operators used: <functional purpose of each operator in the expression>
```

## 3. Hard Platform & Account Constraints (Gold Consultant)

1. **Unlocked Regions (10)**: `USA` (D1 & D0), `JPN`, `AMR`, `GBR`, `EUR`, `DEU`, `ASI`, `IND`, `GLB`, `CHN`.
2. **Locked Regions (3, Grand Master)**: `HKG`, `KOR`, `TWN`. **Never** submit `region="ALL"` on `type="REGULAR"` (HTTP 400).
3. **Allowed Power Pool Grouping Fields (excluded from 3-field limit)**: `country`, `industry`, `subindustry`, `currency`, `market`, `sector`, `exchange`.
4. **Excluded Power Pool Operators (excluded from 8-op limit)**: `ts_backfill`, `group_backfill`.
5. **FastExpr Syntax & Gold Operator Rules**:
   - **NO scientific notation** (`1e-6` -> `0.000001`).
   - Named arguments required for `winsorize(x, std=4)`; 3-arg `group_mean(x, weight, group)`.
   - UI `RAM` neutralization = API `REVERSION_AND_MOMENTUM`.
   - **16 Expert+-locked operators blacklisted on Gold** (e.g., `regression_neut` -> use `vector_neut`, `ts_ir`, `ts_max`, `ts_min`, `clamp`, `keep`, `convert`, `scale_down`).
6. **Self-Correlation Pool Warning**: Once an Alpha is tagged `PowerPoolSelected`, it stays in your Power Pool self-correlation pool permanently even if you untag it later. Always prefer AC-safe (`< 0.30`) or strictly `< 0.50` Power Pool correlation before tagging.
"""

CONSULTANT_RULES_APPEND = '''

# =============================================================================
# P116_UNIVERSAL_ALPHA_SUBMISSION_ENGINE
# =============================================================================
_P116_FIELD_SEMANTICS: tuple[tuple[str, str], ...] = (
    ("anl", "analyst forecast and consensus estimate data capturing forward earnings expectations"),
    ("fnd", "fundamental financial statement metrics reflecting balance-sheet and cash-flow quality"),
    ("shrt", "short-interest and securities-lending demand indicators reflecting bearish positioning"),
    ("mdl", "quantitative risk/factor model exposures capturing structural style premia"),
    ("news", "news-flow and media-attention signals capturing information diffusion"),
    ("snt", "market sentiment indicators reflecting investor positioning and tone"),
    ("opt", "options-implied volatility and skew metrics capturing forward tail-risk pricing"),
    ("est", "consensus estimate revision metrics capturing analyst expectation shifts"),
    ("ins", "insider trading and ownership activity reflecting informed corporate conviction"),
    ("pv", "price-volume liquidity and return microstructure data"),
    ("common_stock_shares_outstanding", "shares outstanding capturing capital-structure adjusted scale"),
    ("shares", "share-count data normalizing per-share or inverse-price valuation scale"),
    ("cap", "market capitalization normalizing firm size and valuation scale"),
    ("close", "closing equity price capturing price-level and return dynamics"),
    ("open", "opening equity price capturing overnight price discovery"),
    ("high", "intraday high price capturing upper range and breakout pressure"),
    ("low", "intraday low price capturing downside range and support pressure"),
    ("volume", "trading volume capturing liquidity participation and conviction"),
    ("vwap", "volume-weighted average price capturing execution-anchored fair value"),
    ("returns", "daily asset returns capturing short-horizon price momentum and reversal"),
    ("adv", "average daily dollar volume capturing institutional liquidity capacity"),
)

_P116_OP_SEMANTICS: dict[str, str] = {
    "ts_delta": "ts_delta measures short-horizon directional changes",
    "ts_zscore": "ts_zscore standardizes recent shifts against rolling volatility",
    "ts_rank": "ts_rank maps values to rolling time-series percentiles to remove scale drift",
    "ts_decay_linear": "ts_decay_linear applies linear decay to smooth daily noise and lower turnover",
    "ts_target_tvr_decay": "ts_target_tvr_decay dynamically adapts decay to anchor portfolio turnover near target",
    "ts_backfill": "ts_backfill handles missing observations cleanly without lookahead bias",
    "group_backfill": "group_backfill imputes missing values using peer-group medians",
    "ts_mean": "ts_mean averages rolling observations to isolate persistent trend",
    "ts_std_dev": "ts_std_dev scales signals by rolling dispersion to equalize risk",
    "ts_corr": "ts_corr captures rolling co-movement between paired series",
    "ts_regression": "ts_regression extracts residual alpha orthogonal to a control series",
    "group_rank": "group_rank ranks stocks cross-sectionally within peer groups to neutralize sector bias and outliers",
    "group_neutralize": "group_neutralize removes peer-group mean exposure for market/industry neutrality",
    "group_zscore": "group_zscore standardizes cross-sectional dispersion within peer groups",
    "group_mean": "group_mean computes peer-group baselines for relative-value comparison",
    "rank": "rank maps cross-sectional values uniformly to dampen extreme outliers",
    "winsorize": "winsorize clips extreme tail outliers to stabilize weights",
    "vec_avg": "vec_avg aggregates vector-field observations into a daily scalar signal",
    "vector_neut": "vector_neut orthogonalizes the primary signal against an unwanted factor exposure",
    "trade_when": "trade_when gates rebalancing to active regimes to conserve turnover",
    "signed_power": "signed_power reshapes tail convexity while preserving signal sign",
    "zscore": "zscore standardizes cross-sectional values to unit variance",
    "scale": "scale normalizes book-size weights cleanly",
}


def build_formula_aware_description(
    expression: str,
    *,
    region: str = "USA",
    delay: int = 1,
    category: str = "",
    track: str = "REGULAR",
) -> str:
    """P116: Generate a formula-specific >=100-char official 3-section BRAIN description."""
    expr = str(expression or "").strip()
    reg_u = str(region or "USA").strip().upper() or "USA"
    delay_i = safe_int(delay, 1)
    cat_s = str(category or "").strip() or "cross-sectional"

    tag = tag_special_alpha_programs(expr, sharpe=1.6, region=reg_u) if expr else {}
    fields = list(tag.get("unique_fields") or [])
    expr_low = expr.lower()

    # Detect grouping fields present in expression
    group_candidates = ("subindustry", "industry", "sector", "country", "market", "exchange", "currency")
    used_groups = [g for g in group_candidates if re.search(rf"\\b{g}\\b", expr_low)]

    # Detect operators present in expression (preserving order of appearance)
    raw_ops = re.findall(r"\\b([a-zA-Z_][a-zA-Z0-9_]*)\\s*\\(", expr)
    seen_ops: list[str] = []
    for op in raw_ops:
        op_l = op.lower()
        if op_l not in seen_ops:
            seen_ops.append(op_l)

    # Infer idea phrasing from fields + operators
    has_rev_ops = any(o in seen_ops for o in ("ts_delta", "ts_zscore"))
    has_mom_ops = any(o in seen_ops for o in ("ts_rank", "ts_mean", "ts_sum"))
    peer_phrase = f" within each {used_groups[0]}" if used_groups else " cross-sectionally"
    if any(f.lower().startswith(("anl", "est")) for f in fields):
        signal_theme = "analyst expectation and valuation-adjusted earnings momentum"
    elif any(f.lower().startswith("shrt") for f in fields):
        signal_theme = "short-interest positioning and crowd-consensus mean reversion"
    elif any(f.lower().startswith("fnd") for f in fields):
        signal_theme = "fundamental quality and relative valuation mispricing"
    elif any(f.lower().startswith(("news", "snt")) for f in fields):
        signal_theme = "information-diffusion and sentiment-driven mispricing"
    elif has_rev_ops and not has_mom_ops:
        signal_theme = "short-horizon dislocation and mean reversion"
    else:
        signal_theme = f"{cat_s} relative-value and persistent alpha dispersion"

    idea_txt = (
        f"Captures {signal_theme}{peer_phrase} in {reg_u} Delay-{delay_i} equities "
        f"by isolating disciplined relative shifts across {', '.join(fields[:3]) if fields else 'regional universe signals'} "
        f"while controlling turnover and peer exposure."
    )

    # Build data rationale from actual fields
    field_notes: list[str] = []
    for f in fields[:4]:
        fl = f.lower()
        desc = "regional dataset signal providing orthogonal alpha information"
        for prefix, sem in _P116_FIELD_SEMANTICS:
            if fl.startswith(prefix) or prefix in fl:
                desc = sem
                break
        field_notes.append(f"{f} ({desc})")
    if field_notes:
        data_txt = "Uses " + "; ".join(field_notes) + "."
    else:
        data_txt = f"Uses verified {reg_u} universe data fields ({expr[:80]}) with strict coverage hygiene."
    if used_groups:
        data_txt += f" Peer grouping field(s) ({', '.join(used_groups)}) benchmark firms against economically comparable peers."

    # Build operator rationale from actual operators
    op_notes: list[str] = []
    for op in seen_ops[:6]:
        if op in _P116_OP_SEMANTICS:
            op_notes.append(_P116_OP_SEMANTICS[op])
        else:
            op_notes.append(f"{op}() transforms the raw signal to improve cross-sectional comparability")
    if op_notes:
        op_txt = "; ".join(op_notes) + "."
    else:
        op_txt = "Applies cross-sectional normalization and smoothing operators to control outliers and stabilize turnover."

    return (
        f"Idea: {idea_txt}\\n\\n"
        f"Rationale for data used: {data_txt}\\n\\n"
        f"Rationale for operators used: {op_txt}"
    )


def classify_alpha_submission_track(
    expression: str,
    *,
    sharpe: float,
    fitness: float,
    turnover: float,
    margin: float | None = None,
    region: str = "USA",
    delay: int = 1,
    self_correlation: float | None = None,
    prod_correlation: float | None = None,
    power_pool_correlation: float | None = None,
    alpha_type: str = "REGULAR",
    ac_safe_pp_cap: float = 0.30,
) -> dict[str, Any]:
    """P116: Unified 5-track decision engine for ALL WorldQuant BRAIN Consultant alphas.

    Priority order:
      1. SUPER (when alpha_type == 'SUPER')
      2. POWER_POOL_COMBINED (passes Regular AND Power Pool -> 0 Pure PP quota burned!)
      3. POWER_POOL_PURE (fails Regular, passes Power Pool Sharpe>=1.0, TO 1%-70%, <=8 ops, <=3 fields)
      4. REGULAR_ATOM (passes Regular + ATOM eligible without pv1 trap)
      5. REGULAR (standard D1/D0 Regular alpha)
    """
    atype = str(alpha_type or "REGULAR").strip().upper()
    reg_u = str(region or "USA").strip().upper() or "USA"
    delay_i = safe_int(delay, 1)
    sh = safe_float(sharpe, 0.0)
    fit = safe_float(fitness, 0.0)
    to_raw = safe_float(turnover, 0.0)
    to = to_raw / 100.0 if 2.0 < to_raw <= 100.0 else to_raw
    mg_raw = safe_float(margin, 0.0) if margin is not None else None
    mg = (mg_raw / 10000.0 if (mg_raw is not None and mg_raw > 0.5) else mg_raw)

    if atype == "SUPER":
        return {
            "track": "SUPER",
            "submission_type": "SUPER",
            "power_pool_scope": "",
            "is_power_pool_verify": False,
            "tags": [],
            "eligible": True,
            "reason": "SuperAlpha track (requires permissioned account + selection/combo descriptions >= 100 chars)",
        }

    rp = get_region_profile(reg_u)
    min_sh = float(rp.min_sharpe_d0 if delay_i == 0 else rp.min_sharpe_d1)
    min_fit = float(getattr(rp, "min_fitness_d0", 1.30) if delay_i == 0 else getattr(rp, "min_fitness_d1", 1.00))
    max_to = float(rp.max_turnover if delay_i != 0 else 0.70)

    reg_ok = (
        sh >= min_sh
        and fit >= min_fit
        and (0.01 <= to <= max_to)
        and (mg is None or mg >= 0.0005)
        and (prod_correlation is None or safe_float(prod_correlation, 0.0) < 0.70)
    )

    tag = tag_special_alpha_programs(
        expression,
        sharpe=sh,
        region=reg_u,
        self_correlation=self_correlation,
        power_pool_correlation=power_pool_correlation,
    )
    pp_corr_val = power_pool_correlation if power_pool_correlation is not None else self_correlation
    pp_corr_ok = (pp_corr_val is None) or (abs(safe_float(pp_corr_val, 0.0)) < 0.50)
    pp_ac_safe = (pp_corr_val is None) or (abs(safe_float(pp_corr_val, 0.0)) < ac_safe_pp_cap)
    pp_ok = (
        bool(tag.get("power_pool_eligible"))
        and sh >= 1.0
        and (0.01 <= to <= 0.70)
        and pp_corr_ok
    )

    if reg_ok and pp_ok and pp_ac_safe:
        return {
            "track": "POWER_POOL_COMBINED",
            "submission_type": "POWER_POOL_COMBINED",
            "power_pool_scope": "COMBINED",
            "is_power_pool_verify": False,
            "tags": ["PowerPoolSelected"],
            "eligible": True,
            "reason": "Passes BOTH Regular and AC-safe Power Pool (exempt from Pure PP daily/monthly quota)",
        }
    if (not reg_ok) and pp_ok:
        return {
            "track": "POWER_POOL_PURE",
            "submission_type": "POWER_POOL_PURE",
            "power_pool_scope": "PURE",
            "is_power_pool_verify": True,
            "tags": ["PowerPoolSelected"],
            "eligible": True,
            "reason": "Pure Power Pool alpha (Sharpe>=1.0, <=8 ops, <=3 fields, exempt from Fitness/ProdCorr/ISLadder)",
        }
    if reg_ok and bool(tag.get("atom_eligible")) and not bool(tag.get("atom_pv1_trap_detected")):
        return {
            "track": "REGULAR_ATOM",
            "submission_type": "REGULAR",
            "power_pool_scope": "",
            "is_power_pool_verify": False,
            "tags": [],
            "eligible": True,
            "reason": "Regular ATOM-eligible alpha (no pv1 trap)",
        }
    if reg_ok:
        return {
            "track": "REGULAR",
            "submission_type": "REGULAR",
            "power_pool_scope": "",
            "is_power_pool_verify": False,
            "tags": [],
            "eligible": True,
            "reason": "Standard Regular alpha",
        }
    return {
        "track": "INELIGIBLE",
        "submission_type": "REGULAR",
        "power_pool_scope": "",
        "is_power_pool_verify": False,
        "tags": [],
        "eligible": False,
        "reason": f"Below Regular (Sharpe>={min_sh}, Fitness>={min_fit}) and Power Pool criteria",
    }
'''


def _patch_consultant_rules(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P116_UNIVERSAL_ALPHA_SUBMISSION_ENGINE" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    src = src.rstrip() + "\n" + CONSULTANT_RULES_APPEND.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _patch_submit_api(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src

    # 1) Upgrade submit_alpha() description generation to use build_formula_aware_description
    if "P116_FORMULA_AWARE_DESC" not in src:
        marker_p115 = "            # P115_OFFICIAL_DESC_HEADERS: Use exact official 3-section headers + PowerPoolSelected tag\n"
        if marker_p115 in src:
            old_blk = (
                "            # P115_OFFICIAL_DESC_HEADERS: Use exact official 3-section headers + PowerPoolSelected tag\n"
                "            if isinstance(_rat, dict):\n"
                "                _desc_text = self.format_official_alpha_description(\n"
                "                    _rat.get(\"idea\", \"\"),\n"
                "                    _rat.get(\"data_rationale\", \"\"),\n"
                "                    _rat.get(\"operator_rationale\", \"\"),\n"
                "                )\n"
                "            elif _eff_expr:\n"
                "                _desc_text = self.format_official_alpha_description(\n"
                "                    f\"Cross-sectional {_eff_region} D{_eff_delay} {_eff_cat or 'alpha'} signal capturing persistent mispricing.\",\n"
                "                    f\"Uses verified regional universe fields ({_eff_expr[:80]}) with strict coverage hygiene.\",\n"
                "                    \"Applies normalized cross-sectional ranking and decay to stabilize turnover and drawdowns.\",\n"
                "                )"
            )
            new_blk = (
                "            # P116_FORMULA_AWARE_DESC: Always generate formula-specific 3-section official description\n"
                "            if _eff_expr:\n"
                "                try:\n"
                "                    from worldquant_brain.consultant_rules import build_formula_aware_description\n"
                "                    _desc_text = build_formula_aware_description(\n"
                "                        _eff_expr,\n"
                "                        region=_eff_region,\n"
                "                        delay=_eff_delay,\n"
                "                        category=_eff_cat,\n"
                "                        track=_eff_sub_type,\n"
                "                    )\n"
                "                except Exception as _fdesc_exc:\n"
                "                    logger.debug(\"build_formula_aware_description fallback: %s\", _fdesc_exc)\n"
                "            if not _desc_text and isinstance(_rat, dict):\n"
                "                _desc_text = self.format_official_alpha_description(\n"
                "                    _rat.get(\"idea\", \"\"),\n"
                "                    _rat.get(\"data_rationale\", \"\"),\n"
                "                    _rat.get(\"operator_rationale\", \"\"),\n"
                "                )"
            )
            if old_blk not in src:
                raise RuntimeError("Could not locate P115 description block in submit_api.py")
            src = src.replace(old_blk, new_blk, 1)
        else:
            # Fallback if P115 wasn't applied yet
            old_pre = (
                "            if isinstance(_rat, dict):\n"
                "                _desc_text = (\n"
                "                    f\"Idea: {_rat.get('idea', '')} | \"\n"
                "                    f\"Data Rationale: {_rat.get('data_rationale', '')} | \"\n"
                "                    f\"Operator Rationale: {_rat.get('operator_rationale', '')}\"\n"
                "                )\n"
                "            elif _eff_expr:\n"
                "                _desc_text = (\n"
                "                    f\"Idea: Cross-sectional {_eff_region} D{_eff_delay} {_eff_cat or 'alpha'} signal capturing persistent mispricing. | \"\n"
                "                    f\"Data Rationale: Uses verified regional universe fields ({_eff_expr[:60]}) with strict coverage hygiene. | \"\n"
                "                    f\"Operator Rationale: Applies normalized cross-sectional ranking and decay to stabilize turnover and drawdowns.\"\n"
                "                )"
            )
            new_pre = (
                "            # P116_FORMULA_AWARE_DESC: Always generate formula-specific 3-section official description\n"
                "            if _eff_expr:\n"
                "                from worldquant_brain.consultant_rules import build_formula_aware_description\n"
                "                _desc_text = build_formula_aware_description(\n"
                "                    _eff_expr,\n"
                "                    region=_eff_region,\n"
                "                    delay=_eff_delay,\n"
                "                    category=_eff_cat,\n"
                "                    track=_eff_sub_type,\n"
                "                )"
            )
            if old_pre not in src:
                raise RuntimeError("Could not locate pre-P115 description block in submit_api.py")
            src = src.replace(old_pre, new_pre, 1)

    # 2) Upgrade flush_daily_candidates() auto-routing to use classify_alpha_submission_track
    #    (Fixes P114's PURE vs COMBINED routing so Combined alphas don't burn Pure PP quota!)
    if "P116_UNIFIED_TRACK_ROUTER" not in src:
        p114_route = (
            "            # P114_POWER_POOL_AUTO_ROUTE: auto-tag AC-safe (<0.30) Power Pool gems when eligible\n"
            "            _pp_auto = bool(row.get(\"p114_power_pool_ac_safe\")) if isinstance(row, dict) else False\n"
            "            _pp_corr_cached = row.get(\"power_pool_correlation\") if isinstance(row, dict) else None\n"
            "            if _pp_auto and _pp_corr_cached is not None and float(_pp_corr_cached) >= 0.30:\n"
            "                _pp_auto = False\n"
            "            res = self.submit_alpha(\n"
            "                aid,\n"
            "                max_daily_submissions=limit,\n"
            "                enforce_checks=True,\n"
            "                day_str=day,\n"
            "                submission_type=(\"POWER_POOL_PURE\" if _pp_auto else \"\"),\n"
            "                power_pool_scope=(\"PURE\" if _pp_auto else \"\"),\n"
            "                is_consultant_reserve=_is_res_row,\n"
            "                overfit_probes=_row_probes,\n"
            "            )"
        )
        orig_route = (
            "            res = self.submit_alpha(\n"
            "                aid,\n"
            "                max_daily_submissions=limit,\n"
            "                enforce_checks=True,\n"
            "                day_str=day,\n"
            "                is_consultant_reserve=_is_res_row,\n"
            "                overfit_probes=_row_probes,\n"
            "            )"
        )
        unified_route = (
            "            # P116_UNIFIED_TRACK_ROUTER: Classify into COMBINED vs PURE vs REGULAR cleanly\n"
            "            _p116_sub_type = \"\"\n"
            "            _p116_pp_scope = \"\"\n"
            "            try:\n"
            "                from worldquant_brain.consultant_rules import classify_alpha_submission_track\n"
            "                _r_dict = dict(row) if not isinstance(row, dict) else row\n"
            "                _r_sett = _r_dict.get(\"settings\") if isinstance(_r_dict.get(\"settings\"), dict) else {}\n"
            "                _track = classify_alpha_submission_track(\n"
            "                    str(_r_dict.get(\"expression\") or \"\"),\n"
            "                    sharpe=safe_float(_r_dict.get(\"sharpe\"), 0.0),\n"
            "                    fitness=safe_float(_r_dict.get(\"fitness\"), 0.0),\n"
            "                    turnover=safe_float(_r_dict.get(\"turnover\"), 0.0),\n"
            "                    margin=_r_dict.get(\"margin\"),\n"
            "                    region=str(_r_sett.get(\"region\") or \"USA\"),\n"
            "                    delay=safe_int(_r_sett.get(\"delay\"), 1),\n"
            "                    self_correlation=_r_dict.get(\"self_correlation\"),\n"
            "                    prod_correlation=_r_dict.get(\"prod_correlation\"),\n"
            "                    power_pool_correlation=_r_dict.get(\"power_pool_correlation\"),\n"
            "                )\n"
            "                if _track.get(\"track\") in (\"POWER_POOL_COMBINED\", \"POWER_POOL_PURE\"):\n"
            "                    _p116_sub_type = str(_track.get(\"submission_type\") or \"\")\n"
            "                    _p116_pp_scope = str(_track.get(\"power_pool_scope\") or \"\")\n"
            "            except Exception as _trk_exc:\n"
            "                logger.debug(\"P116 track classification fallback: %s\", _trk_exc)\n"
            "            res = self.submit_alpha(\n"
            "                aid,\n"
            "                max_daily_submissions=limit,\n"
            "                enforce_checks=True,\n"
            "                day_str=day,\n"
            "                submission_type=_p116_sub_type,\n"
            "                power_pool_scope=_p116_pp_scope,\n"
            "                is_consultant_reserve=_is_res_row,\n"
            "                overfit_probes=_row_probes,\n"
            "            )"
        )
        if p114_route in src:
            src = src.replace(p114_route, unified_route, 1)
        elif orig_route in src:
            src = src.replace(orig_route, unified_route, 1)
        else:
            raise RuntimeError("Could not locate flush_daily_candidates submit_alpha call in submit_api.py")

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


TEST_CONTENT = '''"""P116 regression tests: Unified 5-track submission router + formula-aware 3-section descriptions."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    build_formula_aware_description,
    classify_alpha_submission_track,
)


def test_p116_combined_power_pool_does_not_route_as_pure() -> None:
    expr = "Ts_target_tvr_decay(ts_decay_linear(group_rank(ts_zscore(ts_delta(common_stock_shares_outstanding_count / cap, 2), 20), subindustry), 5), lambda_min=0, lambda_max=1, target_tvr=0.18)"
    res = classify_alpha_submission_track(
        expr,
        sharpe=1.61,
        fitness=1.01,
        turnover=0.1941,
        margin=0.000784,
        region="USA",
        delay=1,
        power_pool_correlation=0.22,
    )
    assert res["track"] == "POWER_POOL_COMBINED"
    assert res["power_pool_scope"] == "COMBINED"
    assert res["is_power_pool_verify"] is False
    assert res["tags"] == ["PowerPoolSelected"]


def test_p116_pure_power_pool_route_for_low_fitness_low_sharpe() -> None:
    expr = "Group_rank(ts_rank(anl4_afv4_eps_high / cap, 60), industry) * group_rank(ts_rank(anl4_afv4_eps_high / cap, 120), industry)"
    res = classify_alpha_submission_track(
        expr,
        sharpe=1.22,
        fitness=0.68,
        turnover=0.45,
        margin=0.0006,
        region="USA",
        delay=1,
        power_pool_correlation=0.35,
    )
    assert res["track"] == "POWER_POOL_PURE"
    assert res["power_pool_scope"] == "PURE"
    assert res["is_power_pool_verify"] is True
    assert res["tags"] == ["PowerPoolSelected"]


def test_p116_formula_aware_description_contains_exact_fields_and_headers() -> None:
    expr = "Group_rank(ts_rank(anl4_afv4_eps_high / cap, 60), industry) * group_rank(ts_rank(anl4_afv4_eps_high / cap, 120), industry)"
    desc = build_formula_aware_description(expr, region="USA", delay=1, track="POWER_POOL_COMBINED")
    assert desc.startswith("Idea: ")
    assert "\\n\\nRationale for data used: " in desc
    assert "\\n\\nRationale for operators used: " in desc
    assert "anl4_afv4_eps_high" in desc
    assert "cap" in desc
    assert "industry" in desc
    assert "ts_rank" in desc
    assert "group_rank" in desc
    assert len(desc) >= 200


def test_p116_superalpha_track() -> None:
    res = classify_alpha_submission_track("rank(close)", sharpe=2.1, fitness=1.4, turnover=0.15, alpha_type="SUPER")
    assert res["track"] == "SUPER"
    assert res["submission_type"] == "SUPER"
'''


def main() -> int:
    changed_rules = _patch_consultant_rules(ROOT / "worldquant_brain" / "consultant_rules.py")
    changed_submit = _patch_submit_api(ROOT / "worldquant_brain" / "submit_api.py")

    rulebook_path = ROOT / "docs" / "BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md"
    rulebook_path.parent.mkdir(parents=True, exist_ok=True)
    rulebook_path.write_text(AI_RULEBOOK_MD.strip() + "\n", encoding="utf-8")

    test_path = ROOT / "tests" / "test_p116_universal_alpha_submission.py"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(TEST_CONTENT, encoding="utf-8")
    py_compile.compile(str(test_path), doraise=True)

    print(
        f"[P116] OK: consultant_rules_changed={changed_rules}, "
        f"submit_api_changed={changed_submit}, "
        f"rulebook={rulebook_path.name}, test={test_path.name}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
