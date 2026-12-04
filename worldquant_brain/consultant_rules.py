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
