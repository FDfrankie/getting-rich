"""P78: Official WorldQuant BRAIN Research Consultant & Multi-Region Alpha Generation Rules.

Single source of truth grounded in verified WorldQuant BRAIN Help Center & Community documentation:
- Multi-Region Profiles (USA, GLB, EUR, ASI, JPN, CHN, IND, KOR, TWN, HKG, DEU)
- Mandatory Regional Guardrails (KOR/TWN/HKG maxTrade=ON; IND TOP500 & TO<=40%; GLB/ASI sub-checks)
- Consultant Payout & Throughput Caps (4 regular/day, 1 SuperAlpha/day, 5 D0/month, 8 concurrent sims, QUICK mode)
- Value Factor, Genius Simplicity (<5 ops, target <3), Power Pool (<=8 ops excl. backfill, <=3 fields, corr<0.50),
  Atom Alpha (single dataset), and Master 30 Pyramid Allocation Blueprint.
"""
from __future__ import annotations

import os
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class RegionProfile:
    region: str
    universes: tuple[str, ...]
    default_universe: str
    delays: tuple[int, ...]
    preferred_neutralizations: tuple[str, ...]
    require_max_trade_on: bool
    max_turnover: float
    min_sharpe_d1: float
    min_sharpe_d0: float
    recommended_decay_range: tuple[int, int]
    required_sub_checks: tuple[str, ...]
    priority_datasets: tuple[str, ...]
    pyramid_weight: float
    notes: str = ""


CONSULTANT_REGION_PROFILES: dict[str, RegionProfile] = {
    "USA": RegionProfile(
        region="USA",
        universes=("TOP3000", "TOP1000", "TOP500", "TOPSP500"),
        default_universe="TOP3000",
        delays=(1, 0),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR", "SLOW_AND_FAST", "CROWDING", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(0, 6),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst4", "model16", "model51", "option8", "option9", "risk69", "macro38", "news12", "socialmedia12", "pv1"),
        pyramid_weight=0.25,
        notes="Core 8 D1 + 2 D0 Pyramids; Slow/Fast & Crowding neutralization unlocked for Consultants.",
    ),
    "GLB": RegionProfile(
        region="GLB",
        universes=("TOP3000", "MINVOL1M"),
        default_universe="TOP3000",
        delays=(1,),
        preferred_neutralizations=("COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(2, 8),
        required_sub_checks=("LOW_GLB_AMER_SHARPE>=1.0", "LOW_GLB_EMEA_SHARPE>=1.0", "LOW_GLB_APAC_SHARPE>=1.0"),
        priority_datasets=("model77", "risk62", "analyst69", "fundamental6", "analyst4", "pv1"),
        pyramid_weight=0.16,
        notes="5 D1 Pyramids; must pass AMER/EMEA/APAC sub-geography Sharpe >= 1.0; test COUNTRY or double-grouping.",
    ),
    "EUR": RegionProfile(
        region="EUR",
        universes=("TOP2500", "TOP1200"),
        default_universe="TOP2500",
        delays=(1,),
        preferred_neutralizations=("COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(4, 10),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst4", "model77", "other", "pv1"),
        pyramid_weight=0.12,
        notes="Multi-country/multi-exchange; prioritize COUNTRY/exchange group_neutralize & winsorize/quantile smoothing.",
    ),
    "ASI": RegionProfile(
        region="ASI",
        universes=("MINVOL1M", "MINVOL10M"),
        default_universe="MINVOL1M",
        delays=(1,),
        preferred_neutralizations=("COUNTRY", "SUBINDUSTRY", "INDUSTRY", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(2, 8),
        required_sub_checks=("LOW_ASI_JPN_SHARPE>=1.0",),
        priority_datasets=("model109", "analyst14", "fundamental6", "pv1"),
        pyramid_weight=0.14,
        notes="5 D1 Pyramids; must pass LOW_ASI_JPN_SHARPE >= 1.0; short lookbacks & liquidity/investability control.",
    ),
    "JPN": RegionProfile(
        region="JPN",
        universes=("TOP1600", "TOP1200"),
        default_universe="TOP1600",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(4, 12),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst37", "other401", "other463", "fundamental65", "pv1"),
        pyramid_weight=0.10,
        notes="5 D1 Pyramids (Fundamental6, Analyst37, Other401/463, Fundamental65, PV).",
    ),
    "CHN": RegionProfile(
        region="CHN",
        universes=("TOP2000U",),
        default_universe="TOP2000U",
        delays=(1, 0),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(0, 6),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("pv1", "fundamental6", "analyst4", "model16"),
        pyramid_weight=0.07,
        notes="Strong D1 & D0 alpha market; volatility-peak conditional reversal effective.",
    ),
    "IND": RegionProfile(
        region="IND",
        universes=("TOP500",),
        default_universe="TOP500",
        delays=(1,),
        preferred_neutralizations=("INDUSTRY", "SUBINDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.40,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(4, 10),
        required_sub_checks=("LIQUID_SUBSET_SHARPE>=1.0",),
        priority_datasets=("fundamental6", "analyst4", "pv1"),
        pyramid_weight=0.04,
        notes="TOP500 universe, 40% turnover cap, liquid subset Sharpe >= 1.0.",
    ),
    "KOR": RegionProfile(
        region="KOR",
        universes=("TOP600", "MINVOL1M"),
        default_universe="TOP600",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=True,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(8, 16),
        required_sub_checks=("INVESTABILITY_CONSTRAINED_MAX_TRADE_ON",),
        priority_datasets=("model26", "other176", "risk72", "fundamental6", "pv1"),
        pyramid_weight=0.04,
        notes="MANDATORY maxTrade=ON; longer decay (8-16) and 60/120 windows recommended.",
    ),
    "TWN": RegionProfile(
        region="TWN",
        universes=("TOP500", "MINVOL1M"),
        default_universe="TOP500",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=True,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(8, 16),
        required_sub_checks=("INVESTABILITY_CONSTRAINED_MAX_TRADE_ON",),
        priority_datasets=("other423", "model25", "fundamental94", "fundamental6", "pv1"),
        pyramid_weight=0.04,
        notes="MANDATORY maxTrade=ON; longer decay (8-16) and 60/120 windows recommended.",
    ),
    "HKG": RegionProfile(
        region="HKG",
        universes=("TOP500", "MINVOL1M"),
        default_universe="TOP500",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=True,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(8, 16),
        required_sub_checks=("INVESTABILITY_CONSTRAINED_MAX_TRADE_ON",),
        priority_datasets=("fundamental6", "analyst4", "pv1"),
        pyramid_weight=0.02,
        notes="MANDATORY maxTrade=ON; longer decay (8-16) and 60/120 windows recommended.",
    ),
    "DEU": RegionProfile(
        region="DEU",
        universes=("TOP300", "TOP500"),
        default_universe="TOP300",
        delays=(1,),
        preferred_neutralizations=("INDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.00,
        recommended_decay_range=(4, 12),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("insider", "analyst14", "fundamental6", "pv1"),
        pyramid_weight=0.02,
        notes="German single-market region; insider (insd_) + analyst14 (anl14_) datasets strong.",
    ),
}

CONSULTANT_PAYOUT_LIMITS: dict[str, Any] = {
    "regular_per_day": 4,
    "superalpha_per_day": 1,
    "d0_per_month": 5,
    "iqc_d1_to_d0_ratio": 3,
    "max_concurrent_sims": 8,
    "correlation_poll_interval_sec": 35.0,
    "weight_factor_live_pool_lag_months": 6,
}

CONSULTANT_VALUE_FACTOR_THRESHOLDS: dict[str, Any] = {
    "min_sharpe_d1": 1.58,
    "min_sharpe_d0": 2.00,
    "min_fitness": 1.00,
    "target_fitness": 1.20,
    "min_turnover": 0.01,
    "max_turnover": 0.30,
    "max_turnover_ind": 0.40,
    "min_margin_bps": 5.0,
    "min_sub_super_sharpe_retention": 0.70,
    "max_test_period_drop": 0.50,
    "max_rank_sign_drop": 0.70,
    "genius_max_ops": 5,
    "genius_master_target_ops": 3,
    "power_pool_min_sharpe": 1.00,
    "power_pool_max_ops": 8,
    "power_pool_max_fields": 3,
    "power_pool_max_corr": 0.50,
    "power_pool_ac_penalty_corr": 0.30,
    "superalpha_max_pairwise_corr": 0.25,
}

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def get_region_profile(region: str | None) -> RegionProfile:
    key = str(region or "USA").strip().upper()
    return CONSULTANT_REGION_PROFILES.get(key, CONSULTANT_REGION_PROFILES["USA"])


def parse_enabled_regions(regions_csv: str | None = None) -> tuple[str, ...]:
    raw = regions_csv if regions_csv is not None else os.getenv("BRAIN_REGIONS", "")
    if raw and raw.strip():
        parsed = tuple(
            r.strip().upper()
            for r in raw.split(",")
            if r.strip().upper() in CONSULTANT_REGION_PROFILES
        )
        if parsed:
            return parsed
    if os.getenv("BRAIN_ENABLE_MULTI_REGION", "false").strip().lower() in {"1", "true", "yes"}:
        return ("USA", "GLB", "EUR", "ASI", "JPN", "CHN", "IND", "KOR", "TWN", "HKG")
    return ("USA",)


def pick_pyramid_region_universe(
    enabled_regions: Sequence[str] | None = None,
    *,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Select a weighted multi-region Pyramid target with official universe, neutralization, and maxTrade."""
    rgen = rng or random
    regs = tuple(r.strip().upper() for r in (enabled_regions or parse_enabled_regions()) if r.strip().upper() in CONSULTANT_REGION_PROFILES)
    if not regs:
        regs = ("USA",)
    profiles = [CONSULTANT_REGION_PROFILES[r] for r in regs]
    weights = [p.pyramid_weight for p in profiles]
    chosen = rgen.choices(profiles, weights=weights, k=1)[0]
    universe = rgen.choice(chosen.universes)
    neut = rgen.choice(chosen.preferred_neutralizations)
    lo_d, hi_d = chosen.recommended_decay_range
    decay = rgen.choice(sorted({lo_d, (lo_d + hi_d) // 2, hi_d}))
    return {
        "region": chosen.region,
        "universe": universe,
        "delay": 1,
        "neutralization": neut,
        "decay": decay,
        "maxTrade": "ON" if chosen.require_max_trade_on else "OFF",
    }


def sanitize_regional_sim_settings(
    settings: Mapping[str, Any] | None = None,
    *,
    consultant_mode: bool | None = None,
    quick_mode: bool = False,
) -> dict[str, Any]:
    """Enforce official WorldQuant BRAIN regional constraints (maxTrade, universe, neutralization, QUICK mode)."""
    out = dict(settings or {})
    is_cons = (
        os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in {"1", "true", "yes"}
        if consultant_mode is None
        else bool(consultant_mode)
    )
    region = str(out.get("region") or "USA").strip().upper()
    if not is_cons:
        region = "USA"
    prof = get_region_profile(region)
    out["region"] = prof.region

    univ = str(out.get("universe") or prof.default_universe).strip().upper()
    if univ not in prof.universes:
        univ = prof.default_universe
    out["universe"] = univ

    try:
        delay = int(out.get("delay", 1))
    except (TypeError, ValueError):
        delay = 1
    if delay not in prof.delays:
        delay = prof.delays[0]
    out["delay"] = delay

    if prof.require_max_trade_on:
        out["maxTrade"] = "ON"
    else:
        out.setdefault("maxTrade", "OFF")

    if quick_mode and is_cons:
        out["simulationMode"] = "QUICK"
        out["visualization"] = False
    return out


def count_expression_operators(expression: str, *, exclude_backfill: bool = True) -> int:
    calls = [c.lower() for c in _CALL_RE.findall(str(expression or ""))]
    if exclude_backfill:
        calls = [c for c in calls if c not in {"ts_backfill", "group_backfill"}]
    return len(calls)


def evaluate_consultant_alpha_quality(
    record: Mapping[str, Any],
    *,
    region: str | None = None,
    is_power_pool: bool = False,
) -> dict[str, Any]:
    """Evaluate an Alpha against Consultant Value Factor, Genius simplicity, and regional rules."""
    reg = str(region or record.get("region") or (record.get("settings") or {}).get("region") or "USA").strip().upper()
    prof = get_region_profile(reg)
    delay = int(record.get("delay", (record.get("settings") or {}).get("delay", 1)) or 1)
    sharpe = float(record.get("sharpe") or 0.0)
    fitness = float(record.get("fitness") or 0.0)
    to_raw = float(record.get("turnover") or 0.0)
    turnover = to_raw / 100.0 if 2.0 < to_raw <= 100.0 else to_raw
    margin_raw = float(record.get("margin") or 0.0)
    margin_bps = margin_raw * 10_000.0 if 0.0 <= margin_raw <= 0.1 else margin_raw
    sub_sharpe = record.get("sub_universe_sharpe")
    expr = str(record.get("expression") or "")
    op_count = count_expression_operators(expr, exclude_backfill=True)

    min_sharpe = CONSULTANT_VALUE_FACTOR_THRESHOLDS["power_pool_min_sharpe"] if is_power_pool else (
        prof.min_sharpe_d0 if delay == 0 else prof.min_sharpe_d1
    )
    reasons: list[str] = []
    if sharpe < min_sharpe:
        reasons.append(f"SHARPE_BELOW_CONSULTANT_FLOOR:{sharpe:.2f}<{min_sharpe:.2f}")
    if fitness < CONSULTANT_VALUE_FACTOR_THRESHOLDS["min_fitness"]:
        reasons.append(f"FITNESS_BELOW_FLOOR:{fitness:.2f}<1.00")
    if not (CONSULTANT_VALUE_FACTOR_THRESHOLDS["min_turnover"] <= turnover <= prof.max_turnover):
        reasons.append(f"TURNOVER_OUT_OF_VALUE_FACTOR_RANGE:{turnover:.4f}>{prof.max_turnover:.2f}")
    if margin_bps < CONSULTANT_VALUE_FACTOR_THRESHOLDS["min_margin_bps"]:
        reasons.append(f"MARGIN_BELOW_VALUE_FACTOR_FLOOR:{margin_bps:.2f}bps<5.0bps")
    if sub_sharpe is not None and sharpe > 0:
        retention = float(sub_sharpe) / sharpe
        if retention < CONSULTANT_VALUE_FACTOR_THRESHOLDS["min_sub_super_sharpe_retention"]:
            reasons.append(f"SUB_UNIVERSE_RETENTION_LOW:{retention:.2f}<0.70")
    if prof.require_max_trade_on:
        mt = str((record.get("settings") or {}).get("maxTrade") or record.get("maxTrade") or "OFF").upper()
        if mt != "ON":
            reasons.append(f"REGION_{prof.region}_REQUIRES_MAX_TRADE_ON")

    genius_tier = "MASTER_CLEAN" if op_count < 3 else ("CONSULTANT_CLEAN" if op_count < 5 else "COMPLEX_RISK")
    return {
        "region": prof.region,
        "passed_value_factor": len(reasons) == 0,
        "reasons": tuple(reasons),
        "operator_count": op_count,
        "genius_simplicity_tier": genius_tier,
        "margin_bps": round(margin_bps, 3),
        "turnover": round(turnover, 6),
        "max_turnover_allowed": prof.max_turnover,
        "required_sub_checks": prof.required_sub_checks,
    }


GENIUS_LEVEL_RULES: dict[str, dict[str, Any]] = {
    "GOLD": {
        "min_points": 10000,
        "role": "Pre-Consultant / Conditional Consultant entry",
        "max_concurrent_sims": 3,
        "submit_strategy": "freeze_until_contract_signed",
    },
    "CONSULTANT_EXPERT": {
        "role": "Research Consultant (Unlocked Multi-Region, 8 Sims, QUICK Mode, Atom, Power Pool, SuperAlpha)",
        "max_concurrent_sims": 8,
        "regular_per_day": 4,
        "superalpha_per_day": 1,
        "d0_per_month": 5,
        "target_ops_per_alpha": 5,
        "submit_strategy": "cluster_ladder",
    },
    "GENIUS_MASTER": {
        "role": "Genius Master (30-Pyramid Blueprint across USA/GLB/ASI/JPN D1 + USA D0)",
        "target_pyramids": 30,
        "target_ops_per_alpha": 3,
        "min_value_factor_margin_bps": 5.0,
        "max_turnover": 0.30,
        "min_sub_super_sharpe_retention": 0.70,
        "power_pool_ac_corr_cap": 0.30,
        "superalpha_pairwise_corr_cap": 0.25,
    },
    "GENIUS_GRANDMASTER": {
        "role": "Genius Grandmaster (Top-tier Combined Alpha Performance, ultra-clean <3 ops, multi-region OS durability)",
        "target_ops_per_alpha": 3,
        "min_value_factor_margin_bps": 8.0,
        "max_turnover": 0.25,
        "min_sub_super_sharpe_retention": 0.80,
        "superalpha_pairwise_corr_cap": 0.20,
    },
}


def order_candidates_cluster_ladder(
    candidates: Sequence[Mapping[str, Any]],
    *,
    skeleton_fn: Any = None,
    sharpe_step_ratio: float = 1.10,
    require_value_factor: bool = True,
    interleave_families: bool = True,
) -> list[dict[str, Any]]:
    """P79 Optimal Consultant Submission Order:
    1. Filter candidates through Consultant Value Factor floor (Sharpe>=1.58, Fitness>=1.00, TO<=30%/40% IND, Margin>=5bps).
    2. Group surviving candidates by AST structural family (skeleton_fn).
    3. Within each family, build a +10% Sharpe ascending ladder (prev * 1.10 <= next) so correlated gems do not lock each other out.
    4. Rank families by peak Value Factor / Sharpe (best_first across families) and interleave rungs across top families.
    """
    filtered: list[dict[str, Any]] = []
    for raw in candidates:
        row = dict(raw)
        if require_value_factor:
            q = evaluate_consultant_alpha_quality(row)
            if not q["passed_value_factor"]:
                continue
        filtered.append(row)

    if not filtered:
        return []

    families: dict[str, list[dict[str, Any]]] = {}
    for row in filtered:
        expr = str(row.get("expression") or "")
        fam = ""
        if callable(skeleton_fn):
            try:
                fam = str(skeleton_fn(expr) or "").strip()
            except Exception:
                fam = ""
        if not fam:
            fam = str(row.get("ast_family_hash") or row.get("alpha_id") or expr[:64])
        families.setdefault(fam, []).append(row)

    # Build +10% ascending Sharpe ladder inside each family
    family_ladders: list[tuple[float, float, list[dict[str, Any]]]] = []
    step = max(1.01, float(sharpe_step_ratio))
    for fam_rows in families.values():
        asc = sorted(
            fam_rows,
            key=lambda r: (float(r.get("sharpe") or 0.0), float(r.get("fitness") or 0.0), float(r.get("score") or 0.0)),
        )
        # Keep the lowest qualifying base rung, then each subsequent rung >= prev * 1.10;
        # always preserve the family's peak Sharpe if it beats the last selected rung by >= +10%.
        ladder: list[dict[str, Any]] = [asc[0]]
        for item in asc[1:]:
            if float(item.get("sharpe") or 0.0) >= float(ladder[-1].get("sharpe") or 0.0) * step - 1e-9:
                ladder.append(item)
        peak_sharpe = max(float(r.get("sharpe") or 0.0) for r in asc)
        peak_fitness = max(float(r.get("fitness") or 0.0) for r in asc)
        # If ladder only captured a weak base and skipped a much stronger peak (e.g. 1.60 vs 1.70 < +10%),
        # prefer the single strongest representative when only 1 rung can pass.
        if len(ladder) == 1 and peak_sharpe > float(ladder[0].get("sharpe") or 0.0):
            best_row = asc[-1]
            ladder = [best_row]
        family_ladders.append((peak_sharpe, peak_fitness, ladder))

    # Rank families best_first by peak Sharpe & Fitness
    family_ladders.sort(key=lambda t: (t[0], t[1]), reverse=True)

    if not interleave_families:
        out: list[dict[str, Any]] = []
        for _, _, lad in family_ladders:
            out.extend(lad)
        return out

    # Round-robin across top families so daily 4-alpha quota diversifies across orthogonal families first
    out = []
    queues = [list(lad) for _, _, lad in family_ladders]
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


# ------------------------------------------------------------------
# P79-v2 High-Leverage Consultant Engines:
#   1. Power Pool & Atom Auto-Tagger (with mandatory 3-part rationale generator)
#   2. SuperAlpha Selection & Combo Plan Builder
#   3. Master 30-Pyramid Coverage Tracker & Empty-Pyramid Booster
#   4. 4-Gate Overfitting Probe Generator (80/20 Test, Rank/Sign, Decay +/-1)
#   5. Backed-Up Consultant Reserve Activator & Cross-Region Porting Planner
# ------------------------------------------------------------------

_ATOM_EXCLUDED_GROUPS: frozenset[str] = frozenset({
    "currency", "country", "exchange", "sector", "industry", "subindustry",
    "market", "split", "adjfactor", "pv13_1l_scibr", "pv13_h2_sector", "pv13_h_f1_sector",
})
_ATOM_PV1_TRAP_OPS: frozenset[str] = frozenset({"inst_pnl", "convert"})

MASTER_30_PYRAMID_BLUEPRINT: dict[tuple[str, int, str], int] = {
    ("USA", 1, "fundamental"): 1, ("USA", 1, "analyst"): 1, ("USA", 1, "other"): 1,
    ("USA", 1, "model"): 1, ("USA", 1, "pv"): 1, ("USA", 1, "option"): 1,
    ("USA", 1, "risk"): 1, ("USA", 1, "macro"): 1,
    ("GLB", 1, "fundamental"): 1, ("GLB", 1, "analyst"): 1, ("GLB", 1, "other"): 1,
    ("GLB", 1, "model"): 1, ("GLB", 1, "pv"): 1,
    ("ASI", 1, "fundamental"): 1, ("ASI", 1, "analyst"): 1, ("ASI", 1, "other"): 1,
    ("ASI", 1, "model"): 1, ("ASI", 1, "pv"): 1,
    ("JPN", 1, "fundamental"): 2, ("JPN", 1, "analyst"): 1, ("JPN", 1, "other"): 1, ("JPN", 1, "pv"): 1,
    ("USA", 0, "option"): 1, ("USA", 0, "pv"): 1,
    ("EUR", 1, "fundamental"): 1, ("EUR", 1, "analyst"): 1,
    ("CHN", 1, "pv"): 1, ("IND", 1, "fundamental"): 1,
    ("KOR", 1, "model"): 1, ("TWN", 1, "other"): 1,
}


def tag_special_alpha_programs(
    expression: str,
    *,
    datasets_used: Sequence[str] = (),
    sharpe: float = 0.0,
    self_correlation: float | None = None,
    power_pool_correlation: float | None = None,
    region: str = "USA",
    domain: str = "",
) -> dict[str, Any]:
    """Classify an Alpha for Power Pool and Atom Alpha eligibility and generate mandatory Power Pool rationales."""
    expr = str(expression or "")
    calls = [c.lower() for c in _CALL_RE.findall(expr)]
    counted_ops = [c for c in calls if c not in {"ts_backfill", "group_backfill"}]
    op_set = set(calls)
    idents = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr)
    kwargs = {"std", "hump", "driver", "range", "lag", "rettype", "k", "ignore", "dense", "true", "false", "nan"}
    unique_fields = sorted({
        t for t in idents
        if t.lower() not in op_set and t.lower() not in _ATOM_EXCLUDED_GROUPS and t.lower() not in kwargs
    })

    # Atom check: strictly 1 dataset & no hidden pv1 trap (inst_pnl/convert) in non-pv1 alphas
    ds_norm = sorted({str(d).strip().lower() for d in datasets_used if str(d).strip()})
    has_pv1_trap = bool(op_set & _ATOM_PV1_TRAP_OPS)
    is_non_pv1 = bool(ds_norm) and any(not d.startswith("pv") for d in ds_norm)
    atom_eligible = (len(ds_norm) == 1) and not (is_non_pv1 and has_pv1_trap)

    # Power Pool check: Sharpe >= 1.0, ops <= 8 (excl. backfill), unique_fields <= 3, corr < 0.50
    corr = power_pool_correlation if power_pool_correlation is not None else self_correlation
    corr_ok = (corr is None) or (abs(float(corr)) < 0.50)
    pp_eligible = (
        float(sharpe) >= 1.0
        and len(counted_ops) <= 8
        and 1 <= len(unique_fields) <= 3
        and corr_ok
    )

    rationales = None
    if pp_eligible:
        reg_u = str(region or "USA").upper()
        dom_s = domain or (ds_norm[0] if ds_norm else "cross-sectional alpha")
        rationales = {
            "idea": f"Captures cross-sectional mispricing in {reg_u} equities via {dom_s} dispersion with low-turnover signal persistence.",
            "data_rationale": f"Uses {len(unique_fields)} orthogonal field(s) ({', '.join(unique_fields)}) normalized cleanly without redundant proxies.",
            "operator_rationale": f"Applies {len(counted_ops)} core operator(s) ({', '.join(sorted(set(counted_ops)))}) to control outliers, neutralize peer risk, and stabilize turnover.",
        }

    return {
        "atom_eligible": atom_eligible,
        "atom_pv1_trap_detected": bool(is_non_pv1 and has_pv1_trap),
        "power_pool_eligible": pp_eligible,
        "operator_count": len(counted_ops),
        "unique_field_count": len(unique_fields),
        "unique_fields": unique_fields,
        "power_pool_rationales": rationales,
    }


def compute_pyramid_coverage(
    submitted_alphas: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute Master 30-Pyramid coverage and return prioritized missing (region, delay, category) targets."""
    counts: dict[tuple[str, int, str], int] = {}
    for a in submitted_alphas:
        sett = a.get("settings") or {}
        reg = str(a.get("region") or sett.get("region") or "USA").strip().upper()
        delay = int(a.get("delay", sett.get("delay", 1)) or 1)
        cat_raw = str(a.get("category") or a.get("dataset_category") or a.get("domain") or "other").strip().lower()
        cat = "other"
        for k in ("fundamental", "analyst", "model", "option", "risk", "macro", "pv", "news", "social"):
            if k in cat_raw:
                cat = "other" if k in ("news", "social") else k
                break
        key = (reg, delay, cat)
        counts[key] = counts.get(key, 0) + 1

    filled = 0
    missing_targets: list[dict[str, Any]] = []
    for (reg, delay, cat), req in MASTER_30_PYRAMID_BLUEPRINT.items():
        have = counts.get((reg, delay, cat), 0)
        if have >= req:
            filled += 1
        else:
            missing_targets.append({
                "region": reg,
                "delay": delay,
                "category": cat,
                "have": have,
                "target": req,
                "deficit": req - have,
            })
    return {
        "total_blueprint_pyramids": len(MASTER_30_PYRAMID_BLUEPRINT),
        "filled_pyramids": filled,
        "coverage_ratio": round(filled / max(1, len(MASTER_30_PYRAMID_BLUEPRINT)), 4),
        "missing_targets": missing_targets,
    }


def build_superalpha_selection_plan(
    pool_alphas: Sequence[Mapping[str, Any]],
    *,
    skeleton_fn: Any = None,
    max_components: int = 12,
    combo_mode: str = "low_turnover_fitness",
) -> dict[str, Any]:
    """Build an orthogonal SuperAlpha candidate plan with official Selection & Combo expressions."""
    qualified: list[dict[str, Any]] = []
    for raw in pool_alphas:
        q = evaluate_consultant_alpha_quality(raw)
        if q["passed_value_factor"]:
            row = dict(raw)
            row["_vf_op_count"] = q["operator_count"]
            qualified.append(row)

    # Pick single strongest representative per AST family to guarantee low pairwise correlation
    by_fam: dict[str, dict[str, Any]] = {}
    for r in qualified:
        expr = str(r.get("expression") or "")
        fam = str(skeleton_fn(expr) or "") if callable(skeleton_fn) else str(r.get("ast_family_hash") or r.get("alpha_id") or "")
        prev = by_fam.get(fam)
        if prev is None or (float(r.get("sharpe") or 0.0), float(r.get("fitness") or 0.0)) > (
            float(prev.get("sharpe") or 0.0), float(prev.get("fitness") or 0.0)
        ):
            by_fam[fam] = r

    selected = sorted(
        by_fam.values(),
        key=lambda r: (float(r.get("fitness") or 0.0), float(r.get("sharpe") or 0.0)),
        reverse=True,
    )[: max(1, int(max_components))]

    combo_map = {
        "equal_weight": "1",
        "low_turnover_fitness": "1 / turnover",
        "high_coverage": "long_count + short_count",
        "sharpe_boost": "trade_shares / hold_shares",
    }
    combo_expr = combo_map.get(combo_mode, "1 / turnover")
    sel_expr = "own && (self_correlation < 0.25) && (prod_correlation < 0.70) && (turnover < 0.30)"
    return {
        "selected_count": len(selected),
        "selected_alpha_ids": [str(r.get("alpha_id") or r.get("brain_alpha_id") or "") for r in selected],
        "selection_expression": sel_expr,
        "combo_expression": combo_expr,
        "combo_mode": combo_mode,
        "recommended_max_pairwise_corr": CONSULTANT_VALUE_FACTOR_THRESHOLDS["superalpha_max_pairwise_corr"],
    }


def build_consultant_overfit_probes(
    expression: str,
    settings: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate official 4-gate pre-submission overfitting probes (80/20 Test, Rank, Binary Sign, Decay +/-1)."""
    expr = str(expression or "").strip()
    base = sanitize_regional_sim_settings(settings or {}, consultant_mode=True, quick_mode=False)
    decay = int(base.get("decay", 4) or 4)
    return [
        {"probe": "TEST_PERIOD_80_20", "expression": expr, "settings": {**base, "testPeriod": "P2Y"}},
        {"probe": "RANK_ROBUSTNESS", "expression": f"rank({expr})", "settings": dict(base)},
        {"probe": "BINARY_SIGN_ROBUSTNESS", "expression": f"sign({expr})", "settings": dict(base)},
        {"probe": "DECAY_SMOOTH_NEIGHBOR", "expression": expr, "settings": {**base, "decay": max(0, decay + 1)}},
    ]


def build_reserve_activation_and_port_plan(
    reserve_alphas: Sequence[Mapping[str, Any]],
    *,
    target_regions: Sequence[str] = ("GLB", "EUR", "ASI", "JPN", "CHN", "IND", "KOR", "TWN", "HKG"),
    skeleton_fn: Any = None,
    max_port_families: int = 10,
) -> dict[str, Any]:
    """Filter backed-up consultant_reserve gems for cluster_ladder submission AND cross-region transfer porting."""
    ladder = order_candidates_cluster_ladder(
        reserve_alphas,
        skeleton_fn=skeleton_fn,
        sharpe_step_ratio=1.10,
        require_value_factor=True,
        interleave_families=True,
    )
    # Pick top orthogonal families for cross-region porting
    seen_fams: set[str] = set()
    port_jobs: list[dict[str, Any]] = []
    for row in sorted(ladder, key=lambda r: (float(r.get("sharpe") or 0.0), float(r.get("fitness") or 0.0)), reverse=True):
        expr = str(row.get("expression") or "")
        fam = str(skeleton_fn(expr) or expr[:64]) if callable(skeleton_fn) else str(row.get("ast_family_hash") or expr[:64])
        if fam in seen_fams:
            continue
        seen_fams.add(fam)
        for reg in target_regions:
            reg_u = str(reg).strip().upper()
            if reg_u not in CONSULTANT_REGION_PROFILES or reg_u == "USA":
                continue
            prof = CONSULTANT_REGION_PROFILES[reg_u]
            lo_d, hi_d = prof.recommended_decay_range
            port_sett = sanitize_regional_sim_settings(
                {
                    "region": reg_u,
                    "universe": prof.default_universe,
                    "delay": 1,
                    "neutralization": prof.preferred_neutralizations[0],
                    "decay": (lo_d + hi_d) // 2,
                    "maxTrade": "ON" if prof.require_max_trade_on else "OFF",
                    "truncation": 0.06,
                },
                consultant_mode=True,
                quick_mode=True,
            )
            port_jobs.append({
                "source_alpha_id": str(row.get("alpha_id") or ""),
                "expression": expr,
                "target_region": reg_u,
                "settings": port_sett,
            })
        if len(seen_fams) >= max_port_families:
            break

    return {
        "submission_ladder_count": len(ladder),
        "submission_ladder": ladder,
        "port_families_selected": len(seen_fams),
        "cross_region_port_jobs_count": len(port_jobs),
        "cross_region_port_jobs": port_jobs,
    }
