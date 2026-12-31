"""P78: Official WorldQuant BRAIN Research Consultant & Multi-Region Alpha Generation Rules.

Single source of truth grounded in verified WorldQuant BRAIN Help Center & Community documentation:
- Multi-Region Profiles (USA, GLB, EUR, ASI, JPN, CHN, IND, KOR, TWN, HKG, DEU)
- Mandatory Regional Guardrails (KOR/TWN/HKG maxTrade=ON; IND TOP500 & TO<=40%; GLB/ASI sub-checks)
- Consultant Payout & Throughput Caps (4 regular/day, 1 SuperAlpha/day, 5 D0/month, 8 concurrent sims, QUICK mode)
- Value Factor, Genius Simplicity (<5 ops, target <3), Power Pool (<=8 ops excl. backfill, <=3 fields, corr<0.50),
  Atom Alpha (single dataset), and Master 30 Pyramid Allocation Blueprint.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import random
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

_logger = logging.getLogger(__name__)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Safely coerce value to finite float, returning default on None, bool, NaN/Inf, or invalid input."""
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        v = float(value)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def safe_int(value: Any, default: int = 0) -> int:
    """Safely coerce value to int, returning default on None, bool, empty, or invalid input."""
    if value is None or isinstance(value, bool):
        return int(default)
    try:
        if isinstance(value, str):
            s = value.strip()
            if not s:
                return int(default)
            return int(float(s)) if "." in s else int(s)
        if isinstance(value, float) and not math.isfinite(value):
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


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
    unsupported_neutralizations: tuple[str, ...] = ()
    notes: str = ""
    min_fitness_d1: float = 1.00
    min_fitness_d0: float = 1.50


GOLD_CONSULTANT_REGIONS: tuple[str, ...] = (
    "USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN",
)
GRAND_MASTER_ONLY_REGIONS: tuple[str, ...] = ("KOR", "TWN", "HKG")

from worldquant_brain.shared_constants import GOLD_UNLOCKED_OPERATORS

CONSULTANT_REGION_PROFILES: dict[str, RegionProfile] = {
    "USA": RegionProfile(
        region="USA",
        universes=("TOP3000", "TOP2000", "TOP1000", "TOP500", "TOP200", "TOPSP500"),
        default_universe="TOP3000",
        delays=(1, 0),
        preferred_neutralizations=(
            "SUBINDUSTRY", "INDUSTRY", "SECTOR", "SLOW_AND_FAST",
            "CROWDING", "FAST", "SLOW", "STATISTICAL", "REVERSION_AND_MOMENTUM", "MARKET",
        ),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(0, 6),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst4", "model16", "model51", "option8", "option9", "risk69", "macro38", "news12", "socialmedia12", "pv1"),
        pyramid_weight=0.24,
        unsupported_neutralizations=("COUNTRY",),
        notes="Core D1/D0 market; Slow/Fast, Crowding, Statistical & REVERSION_AND_MOMENTUM neutralizations unlocked.",
    ),
    "JPN": RegionProfile(
        region="JPN",
        universes=("TOP1600", "TOP1200"),
        default_universe="TOP1600",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=True,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(4, 12),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst37", "other401", "other463", "fundamental65", "pv1"),
        pyramid_weight=0.08,
        unsupported_neutralizations=("COUNTRY",),
        notes="TOP1600 D1; MANDATORY maxTrade=ON.",
    ),
    "AMR": RegionProfile(
        region="AMR",
        universes=("TOP600",),
        default_universe="TOP600",
        delays=(1,),
        preferred_neutralizations=("COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(4, 10),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst4", "pv1"),
        pyramid_weight=0.04,
        notes="Americas TOP600 D1 unlocked at Gold Consultant tier.",
    ),
    "GBR": RegionProfile(
        region="GBR",
        universes=("TOP700", "TOP500", "TOP300"),
        default_universe="TOP700",
        delays=(1,),
        preferred_neutralizations=("STATISTICAL", "SECTOR", "INDUSTRY", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(4, 12),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst4", "pv1"),
        pyramid_weight=0.02,
        unsupported_neutralizations=("COUNTRY",),
        notes="UK TOP700 D1; Statistical > Fast > Crowding for Model, Sector for Fundamental.",
    ),
    "EUR": RegionProfile(
        region="EUR",
        universes=("TOP2500", "TOPCS1600", "TOP1200", "TOP800", "TOP400", "ILLIQUID_MINVOL1M"),
        default_universe="TOP2500",
        delays=(1,),
        preferred_neutralizations=("COUNTRY", "CROWDING", "SLOW_AND_FAST", "SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(4, 10),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("fundamental6", "analyst4", "model77", "other", "pv1"),
        pyramid_weight=0.14,
        notes="Multi-country EUR; Crowding/SLOW_AND_FAST/COUNTRY neutralization & winsorize smoothing.",
    ),
    "DEU": RegionProfile(
        region="DEU",
        universes=("TOP500",),
        default_universe="TOP500",
        delays=(1,),
        preferred_neutralizations=("INDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(4, 12),
        required_sub_checks=("SUB_UNIVERSE_SHARPE",),
        priority_datasets=("insider", "analyst14", "fundamental6", "pv1"),
        pyramid_weight=0.02,
        unsupported_neutralizations=("COUNTRY",),
        notes="German TOP500 D1 single-market region.",
    ),
    "ASI": RegionProfile(
        region="ASI",
        universes=("MINVOL1M", "MINVOL10M", "ILLIQUID_MINVOL1M"),
        default_universe="MINVOL1M",
        delays=(1,),
        preferred_neutralizations=("CROWDING", "REVERSION_AND_MOMENTUM", "COUNTRY", "SUBINDUSTRY", "INDUSTRY", "MARKET"),
        require_max_trade_on=True,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(4, 10),
        required_sub_checks=("LOW_ASI_JPN_SHARPE>=1.0", "ROBUST_RETENTION>=0.90"),
        priority_datasets=("model109", "analyst14", "fundamental6", "pv1"),
        pyramid_weight=0.14,
        notes="MINVOL1M D1; MANDATORY maxTrade=ON, Crowding/RAM 2X theme, Robust >= 90%, Japan Sharpe >= 1.0.",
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
        min_sharpe_d0=2.69,
        recommended_decay_range=(4, 10),
        required_sub_checks=("LIQUID_SUBSET_SHARPE>=1.0",),
        priority_datasets=("fundamental6", "analyst4", "pv1"),
        pyramid_weight=0.04,
        unsupported_neutralizations=("COUNTRY",),
        notes="TOP500 universe, 40% turnover cap, liquid subset Sharpe >= 1.0.",
    ),
    "GLB": RegionProfile(
        region="GLB",
        universes=("TOP3000", "MINVOL1M", "TOPDIV3000"),
        default_universe="TOP3000",
        delays=(1,),
        preferred_neutralizations=("FAST", "CROWDING", "COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"),
        require_max_trade_on=False,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(2, 8),
        required_sub_checks=("LOW_GLB_AMER_SHARPE>=1.0", "LOW_GLB_EMEA_SHARPE>=1.0", "LOW_GLB_APAC_SHARPE>=1.0"),
        priority_datasets=("model77", "risk62", "analyst69", "fundamental6", "analyst4", "pv1"),
        pyramid_weight=0.16,
        notes="TOP3000/TOPDIV3000 D1; FAST/CROWDING 2X theme; must pass AMER/EMEA/APAC subregion Sharpe >= 1.0.",
    ),
    "CHN": RegionProfile(
        region="CHN",
        universes=("TOP2000U",),
        default_universe="TOP2000U",
        delays=(1, 0),
        preferred_neutralizations=("SECTOR", "MARKET", "SUBINDUSTRY", "INDUSTRY"),
        require_max_trade_on=True,
        max_turnover=0.35,
        min_sharpe_d1=1.58,
        min_sharpe_d0=3.49,
        recommended_decay_range=(6, 14),
        required_sub_checks=("SUB_UNIVERSE_SHARPE", "ROBUST_RETENTION>=0.40"),
        priority_datasets=("model207", "china_funda_data", "ai_equity_alpha", "model307", "china_stock_funda", "pv1", "fundamental6"),
        pyramid_weight=0.12,
        unsupported_neutralizations=("COUNTRY", "STATISTICAL"),
        notes="TOP2000U D1/D0; empirical SECTOR/MARKET outperforms INDUSTRY; contrarian reversal & abs(returns)<0.095 limit guard.",
    ),
}

GRAND_MASTER_REGION_PROFILES: dict[str, RegionProfile] = {
    "KOR": RegionProfile(
        region="KOR",
        universes=("TOP600", "MINVOL1M"),
        default_universe="TOP600",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=True,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(6, 14),
        required_sub_checks=("INVESTABILITY_CONSTRAINED_MAX_TRADE_ON",),
        priority_datasets=("analyst25", "model26", "other176", "risk72", "fundamental6", "pv1"),
        pyramid_weight=0.04,
        unsupported_neutralizations=("COUNTRY",),
        notes="2X-3X Theme; MANDATORY maxTrade=ON; keep TO < 30%; do not naive sign-flip (-1)*Alpha.",
    ),
    "TWN": RegionProfile(
        region="TWN",
        universes=("TOP500", "MINVOL1M", "TOP100"),
        default_universe="TOP500",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=True,
        max_turnover=0.20,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(6, 14),
        required_sub_checks=("INVESTABILITY_CONSTRAINED_MAX_TRADE_ON", "MARGIN>=10BPS"),
        priority_datasets=("other423", "model25", "fundamental94", "fundamental6", "pv1"),
        pyramid_weight=0.04,
        unsupported_neutralizations=("COUNTRY",),
        notes="2X-3X Theme; MANDATORY maxTrade=ON, Margin >= 10 bps, TO < 20%, do not naive sign-flip (-1)*Alpha.",
    ),
    "HKG": RegionProfile(
        region="HKG",
        universes=("TOP800", "TOP500", "MINVOL1M"),
        default_universe="TOP800",
        delays=(1,),
        preferred_neutralizations=("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
        require_max_trade_on=True,
        max_turnover=0.30,
        min_sharpe_d1=1.58,
        min_sharpe_d0=2.69,
        recommended_decay_range=(6, 14),
        required_sub_checks=("INVESTABILITY_CONSTRAINED_MAX_TRADE_ON",),
        priority_datasets=("model25", "other85", "analyst4", "fundamental6", "pv1"),
        pyramid_weight=0.02,
        unsupported_neutralizations=("COUNTRY",),
        notes="2X-3X Theme; MANDATORY maxTrade=ON, TO < 30%, TOP800 universe.",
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

POWER_POOL_LIMITS: dict[str, Any] = {
    "min_sharpe": 1.0,
    "max_total_operators": 8,
    "excluded_operators": ("ts_backfill", "group_backfill"),
    "max_unique_fields": 3,
    "grouping_fields": ("country", "industry", "subindustry", "currency", "market", "sector", "exchange"),
    "max_corr": 0.50,
}

CONSULTANT_VALUE_FACTOR_THRESHOLDS: dict[str, Any] = {
    "min_sharpe_d1": 1.58,
    "min_sharpe_d0": 2.69,
    "min_fitness": 1.00,
    "min_fitness_d0": 1.50,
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
    "power_pool_min_sharpe": POWER_POOL_LIMITS["min_sharpe"],
    "power_pool_max_ops": POWER_POOL_LIMITS["max_total_operators"],
    "power_pool_max_fields": POWER_POOL_LIMITS["max_unique_fields"],
    "power_pool_max_corr": POWER_POOL_LIMITS["max_corr"],
    "power_pool_ac_penalty_corr": 0.30,
    "superalpha_max_pairwise_corr": 0.25,
}

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def get_region_profile(region: str | None) -> RegionProfile:
    key = str(region or "USA").strip().upper()
    if key in CONSULTANT_REGION_PROFILES:
        return CONSULTANT_REGION_PROFILES[key]
    if key in GRAND_MASTER_REGION_PROFILES:
        return GRAND_MASTER_REGION_PROFILES[key]
    return CONSULTANT_REGION_PROFILES["USA"]


def get_delay_submission_thresholds(region: str | None, delay: int = 1) -> tuple[float, float]:
    prof = get_region_profile(region)
    dly = safe_int(delay, 1)
    if dly == 0:
        min_sh = float(getattr(prof, "min_sharpe_d0", 2.69) or 2.69)
        if prof.region == "CHN":
            min_sh = max(min_sh, 3.49)
        else:
            min_sh = max(min_sh, 2.69)
        return (round(min_sh, 2), 1.50)
    min_sh_d1 = float(getattr(prof, "min_sharpe_d1", 1.58) or 1.58)
    if prof.region == "CHN":
        min_sh_d1 = max(min_sh_d1, 2.08)
    return (round(min_sh_d1, 2), 1.00)


def parse_enabled_regions(regions_csv: str | None = None) -> tuple[str, ...]:
    _include_gm = os.getenv("BRAIN_INCLUDE_CAMPAIGN_REGIONS", "true").strip().lower() in {"1", "true", "yes"}
    _all_valid = set(CONSULTANT_REGION_PROFILES.keys()) | (set(GRAND_MASTER_REGION_PROFILES.keys()) if _include_gm else set())
    raw = regions_csv if regions_csv is not None else os.getenv("BRAIN_REGIONS", "")
    if raw and raw.strip():
        parsed = tuple(
            r.strip().upper()
            for r in raw.split(",")
            if r.strip().upper() in _all_valid
        )
        if parsed:
            return parsed
    if os.getenv("BRAIN_ENABLE_MULTI_REGION", "false").strip().lower() in {"1", "true", "yes"}:
        if _include_gm:
            return tuple(list(GOLD_CONSULTANT_REGIONS) + [r for r in ("KOR", "HKG", "TWN") if r in GRAND_MASTER_REGION_PROFILES])
        return GOLD_CONSULTANT_REGIONS
    return ("USA",)


def pick_pyramid_region_universe(
    enabled_regions: Sequence[str] | None = None,
    *,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Select a weighted multi-region Pyramid target with official universe, neutralization, and maxTrade (13-region safe)."""
    rgen = rng or random
    _all_profiles = {**CONSULTANT_REGION_PROFILES, **GRAND_MASTER_REGION_PROFILES}
    regs = tuple(r.strip().upper() for r in (enabled_regions or parse_enabled_regions()) if r.strip().upper() in _all_profiles)
    if not regs:
        regs = ("USA",)
    profiles = [_all_profiles[r] for r in regs]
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

    delay = safe_int(out.get("delay"), 1)
    if delay not in prof.delays:
        delay = prof.delays[0]
    out["delay"] = delay

    if prof.require_max_trade_on or prof.region in {"ASI", "JPN", "CHN", "HKG", "KOR", "TWN"}:
        out["maxTrade"] = "ON"
    else:
        mt_norm = str(out.get("maxTrade") or "OFF").strip().upper()
        out["maxTrade"] = "ON" if mt_norm == "ON" else "OFF"

    neut = str(out.get("neutralization") or "").strip().upper()
    if neut == "RAM":
        neut = "REVERSION_AND_MOMENTUM"
    if not neut or neut in prof.unsupported_neutralizations:
        out["neutralization"] = prof.preferred_neutralizations[0]
    else:
        out["neutralization"] = neut

    _legacy_tp = out.pop("test_period", None)
    if quick_mode and is_cons:
        out["simulationMode"] = "QUICK"
        out["visualization"] = False
        if _legacy_tp and not out.get("testPeriod"):
            out["testPeriod"] = str(_legacy_tp).strip()
    elif str(out.get("simulationMode") or "").strip().upper() == "FULL":
        out["testPeriod"] = "P0Y0M"
    elif _legacy_tp and not out.get("testPeriod"):
        out["testPeriod"] = str(_legacy_tp).strip()
    return out


def count_expression_operators(expression: str, *, exclude_backfill: bool = True) -> int:
    expr = str(expression or "")
    calls = [c.lower() for c in _CALL_RE.findall(expr)]
    if exclude_backfill:
        calls = [c for c in calls if c not in {"ts_backfill", "group_backfill"}]
    infix = len(re.findall(r"(?<![eE0-9])[+\-*/^]|(?<=[\w\)])\s*[+\-*/^]", expr))
    return len(calls) + infix


def _resolve_delay(record: Mapping[str, Any], default: int = 1) -> int:
    raw = record.get("delay")
    if raw is None and isinstance(record.get("settings"), Mapping):
        raw = record["settings"].get("delay")
    if raw is None:
        return default
    return safe_int(raw, default)


def evaluate_consultant_alpha_quality(
    record: Mapping[str, Any],
    *,
    region: str | None = None,
    is_power_pool: bool = False,
) -> dict[str, Any]:
    """Evaluate an Alpha against Consultant Value Factor, Genius simplicity, and regional rules."""
    sett = record.get("settings") if isinstance(record.get("settings"), Mapping) else {}
    reg = str(region or record.get("region") or sett.get("region") or "USA").strip().upper()
    prof = get_region_profile(reg)
    delay = _resolve_delay(record, default=1)
    sharpe = safe_float(record.get("sharpe"), 0.0)
    fitness = safe_float(record.get("fitness"), 0.0)
    to_raw = safe_float(record.get("turnover"), 0.0)
    turnover = to_raw / 100.0 if 2.0 < to_raw <= 100.0 else to_raw
    if record.get("margin_bps") is not None:
        margin_bps = safe_float(record.get("margin_bps"), 0.0)
    else:
        margin_raw = safe_float(record.get("margin"), 0.0)
        margin_bps = margin_raw * 10_000.0 if abs(margin_raw) < 0.5 else margin_raw
    sub_sharpe = record.get("sub_universe_sharpe")
    expr = str(record.get("expression") or "")
    op_count = count_expression_operators(expr, exclude_backfill=True)

    _sub_sh, _sub_fit = get_delay_submission_thresholds(prof.region, delay)
    min_sharpe = CONSULTANT_VALUE_FACTOR_THRESHOLDS["power_pool_min_sharpe"] if is_power_pool else _sub_sh
    min_fitness = max(prof.min_fitness_d0 if delay == 0 else prof.min_fitness_d1, _sub_fit)
    reasons: list[str] = []
    if reg == "CHN":
        if sharpe < min_sharpe:
            reasons.append(f"SHARPE_BELOW_CONSULTANT_FLOOR:{sharpe:.2f}<{min_sharpe:.2f}")
        if fitness < min_fitness:
            reasons.append(f"FITNESS_BELOW_FLOOR:{fitness:.2f}<{min_fitness:.2f}")
        _ret_val = safe_float(record.get("returns"), 0.0) if record.get("returns") is not None else None
        _min_ret = 0.12 if int(delay) == 0 else 0.08
        if _ret_val is not None:
            _norm_ret = _ret_val / 100.0 if _ret_val > 1.5 else _ret_val
            if _norm_ret < _min_ret:
                reasons.append(f"CHN_RETURNS_BELOW_FLOOR:{_norm_ret:.4f}<{_min_ret:.2f}")
    else:
        if sharpe < min_sharpe:
            reasons.append(f"SHARPE_BELOW_CONSULTANT_FLOOR:{sharpe:.2f}<{min_sharpe:.2f}")
        if fitness < min_fitness:
            reasons.append(f"FITNESS_BELOW_FLOOR:{fitness:.2f}<{min_fitness:.2f}")
    _eff_min_to = float(CONSULTANT_VALUE_FACTOR_THRESHOLDS["min_turnover"])
    _eff_max_to = 0.70 if (reg == "USA" and int(delay) == 0) else prof.max_turnover
    if turnover < _eff_min_to:
        reasons.append(f"TURNOVER_OUT_OF_VALUE_FACTOR_RANGE:{turnover:.4f}<{_eff_min_to:.2f}")
    elif turnover > _eff_max_to:
        reasons.append(f"TURNOVER_OUT_OF_VALUE_FACTOR_RANGE:{turnover:.4f}>{_eff_max_to:.2f}")
    _min_margin_bps = 10.0 if prof.region == "TWN" else float(CONSULTANT_VALUE_FACTOR_THRESHOLDS["min_margin_bps"])
    if margin_bps < _min_margin_bps:
        reasons.append(f"MARGIN_BELOW_VALUE_FACTOR_FLOOR:{margin_bps:.2f}bps<{_min_margin_bps:.1f}bps")
    if sub_sharpe is not None and sharpe > 0:
        retention = safe_float(sub_sharpe, 0.0) / sharpe
        if retention < CONSULTANT_VALUE_FACTOR_THRESHOLDS["min_sub_super_sharpe_retention"]:
            reasons.append(f"SUB_UNIVERSE_RETENTION_LOW:{retention:.2f}<0.70")
    if prof.require_max_trade_on:
        mt = str(sett.get("maxTrade") or record.get("maxTrade") or "OFF").upper()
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
        "max_turnover_allowed": _eff_max_to,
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


def compute_expected_alpha_value(
    *,
    region: str = "USA",
    fitness: float = 1.0,
    prod_correlation: float = 0.45,
    pyramid_multiplier: float = 1.0,
    is_power_pool_combined: bool = False,
) -> float:
    """Estimate expected Consultant Alpha EV from fitness, prod correlation, pyramid multiplier, and Power Pool."""
    pc = safe_float(prod_correlation, 0.45)
    fit = safe_float(fitness, 0.0)
    pm = safe_float(pyramid_multiplier, 1.0)
    corr_factor = max(0.10, 1.0 - max(0.0, min(0.95, pc)))
    pp_boost = 1.20 if is_power_pool_combined else 1.0
    return round(max(0.0, fit) * corr_factor * max(0.10, pm) * pp_boost, 6)


def order_candidates_cluster_ladder(
    candidates: Sequence[Mapping[str, Any]],
    *,
    skeleton_fn: Any = None,
    sharpe_step_ratio: float = 1.10,
    require_value_factor: bool = True,
    interleave_families: bool = True,
    live_pyramid_multipliers: Mapping[tuple[str, int, str], float] | None = None,
    prioritize_value_factor: bool = True,
    telemetry: Mapping[str, Any] | None = None,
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

    from worldquant_brain.account_telemetry import compute_telemetry_submission_bonus
    from worldquant_brain.pre_submission_gate import compute_deflated_sharpe_ratio
    _tel_dict = dict(telemetry) if isinstance(telemetry, Mapping) else {}
    family_ladders: list[tuple[tuple[Any, ...], list[dict[str, Any]]]] = []
    step = max(1.01, safe_float(sharpe_step_ratio, 1.10))
    for fam_rows in families.values():
        n_fam_trials = max(
            len(fam_rows),
            max(safe_int(r.get("n_trials") if r.get("n_trials") is not None else r.get("family_trial_count"), 1) for r in fam_rows),
        )
        enriched_rows: list[dict[str, Any]] = []
        for r in fam_rows:
            rc = dict(r)
            dsr = compute_deflated_sharpe_ratio(safe_float(rc.get("sharpe"), 0.0), n_trials=n_fam_trials)
            rc["dsr_prob"] = dsr["dsr_prob"]
            enriched_rows.append(rc)
        asc = sorted(
            enriched_rows,
            key=lambda r: (
                safe_float(r.get("sharpe"), 0.0),
                safe_float(r.get("dsr_prob"), 0.0),
                safe_float(r.get("fitness"), 0.0),
                safe_float(r.get("score"), 0.0),
            ),
        )
        n_asc = len(asc)
        dp = [1] * n_asc
        parent = [-1] * n_asc
        sh_vals = [safe_float(r.get("sharpe"), 0.0) for r in asc]
        for i in range(n_asc):
            for j in range(i):
                if sh_vals[i] >= sh_vals[j] * step - 1e-9:
                    if dp[j] + 1 > dp[i]:
                        dp[i] = dp[j] + 1
                        parent[i] = j
        best_end = max(
            range(n_asc),
            key=lambda i: (
                dp[i],
                sh_vals[i],
                safe_float(asc[i].get("dsr_prob"), 0.0),
                safe_float(asc[i].get("fitness"), 0.0),
            ),
        )
        ladder_rev: list[dict[str, Any]] = []
        cur_idx = best_end
        while cur_idx != -1:
            ladder_rev.append(asc[cur_idx])
            cur_idx = parent[cur_idx]
        ladder = list(reversed(ladder_rev))
        peak_sharpe = max(sh_vals)
        peak_dsr = max(safe_float(r.get("dsr_prob"), 0.0) for r in asc)
        peak_fitness = max(safe_float(r.get("fitness"), 0.0) for r in asc)
        _use_ev_rank = (live_pyramid_multipliers is not None) or bool(_tel_dict) or any(
            r.get("prod_correlation") is not None or r.get("pyramid_multiplier") is not None
            for r in ladder
        )
        _has_d0 = 0
        _has_cac_chn = 0
        _has_tel_gap = 0
        _has_usa_d0_gap = 0
        _peak_vf = 0
        _peak_ev = 0.0
        _min_fields = 999
        for _lr in ladder:
            _sett = _lr.get("settings") if isinstance(_lr.get("settings"), Mapping) else {}
            _reg = str(_lr.get("region") or _sett.get("region") or "USA").strip().upper() or "USA"
            _dly = safe_int(_lr.get("delay") if _lr.get("delay") is not None else _sett.get("delay"), 1)
            if _dly == 0:
                _has_d0 = 1
            _vf_ok = 1 if evaluate_consultant_alpha_quality(_lr).get("passed_value_factor") else 0
            _peak_vf = max(_peak_vf, _vf_ok)
            _cat = str(_lr.get("category") or _infer_pyramid_category(_lr) or "other").strip().lower()
            _pm = safe_float(_lr.get("pyramid_multiplier"), 0.0)
            if _pm <= 0.0:
                _pm = safe_float((live_pyramid_multipliers or {}).get((_reg, _dly, _cat)), 0.0)
            if _pm <= 0.0:
                _pm = safe_float(LIVE_Q4_2026_PYRAMID_MULTIPLIERS.get((_reg, _dly, _cat)), 1.0)
            if _pm <= 0.0:
                _pm = 1.0
            _pcorr = _lr.get("prod_correlation")
            _scorr = _lr.get("local_self_correlation") if _lr.get("local_self_correlation") is not None else _lr.get("self_correlation")
            _eff_corr = safe_float(_pcorr, safe_float(_scorr, 0.45))
            _expr = str(_lr.get("expression") or "")
            _tag = tag_special_alpha_programs(_expr, sharpe=safe_float(_lr.get("sharpe"), 0.0), region=_reg, self_correlation=(safe_float(_scorr, 0.0) if _scorr is not None else None)) if _expr else {}
            _pp_theme_match = (_reg, _dly) in ACTIVE_POWER_POOL_THEMES
            _pp_ac_safe = bool(_tag.get("power_pool_eligible")) and _pp_theme_match and (safe_float(_scorr, 0.0) < 0.30 if _scorr is not None else True)
            _lr["p114_power_pool_ac_safe"] = _pp_ac_safe
            _lr["p114_vf_tier"] = 1 if _vf_ok else 2
            _is_atom = bool(_tag.get("atom_eligible") or _tag.get("single_dataset"))
            _ev = compute_expected_alpha_value(
                region=_reg,
                fitness=max(0.01, safe_float(_lr.get("fitness"), 0.0)),
                prod_correlation=_eff_corr,
                pyramid_multiplier=_pm,
                is_power_pool_combined=_pp_ac_safe,
            )
            if _dly == 0:
                _ev *= 1.25
            if _reg == "CHN" and is_cac_2026_active():
                _ev *= 1.30
                _has_cac_chn = 1
            if _is_atom:
                _ev *= 1.10
            if _tel_dict:
                _tel_bonus = compute_telemetry_submission_bonus(
                    region=_reg,
                    delay=_dly,
                    category=_cat,
                    telemetry=_tel_dict,
                )
                if _tel_bonus.get("pyramid_gap_hit"):
                    _has_tel_gap = 1
                    _ev *= 1.35
                    _lr["p512_pyramid_gap_hit"] = True
                    if _reg == "USA" and _dly == 0 and _cat in ("pv", "fundamental"):
                        _has_usa_d0_gap = 1
                        _ev *= 1.25
                elif _tel_bonus.get("osmosis_gap_hit"):
                    _ev *= 1.15
                _ev += float(_tel_bonus.get("shortlist_bonus", 0.0) or 0.0)
            _lr["p114_ev_score"] = round(_ev, 6)
            _peak_ev = max(_peak_ev, _ev)
            _f_cnt = len(set(re.findall(r"\b[a-z][a-z0-9_]{2,}\b", _expr.lower()))) if _expr else 999
            _min_fields = min(_min_fields, _f_cnt)
        _sort_key = (
            _has_usa_d0_gap if _tel_dict else 0,
            _has_tel_gap if _tel_dict else 0,
            _has_cac_chn if is_cac_2026_active() else 0,
            _has_d0 if _use_ev_rank else 0,
            _peak_vf if prioritize_value_factor else 0,
            round(_peak_ev, 6) if _use_ev_rank else 0.0,
            peak_sharpe,
            peak_dsr,
            peak_fitness,
            -_min_fields,
        )
        family_ladders.append((_sort_key, ladder))

    family_ladders.sort(key=lambda t: t[0], reverse=True)

    if not interleave_families:
        out: list[dict[str, Any]] = []
        for _, lad in family_ladders:
            out.extend(lad)
        return out

    out = []
    queues = [list(lad) for _, lad in family_ladders]
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


_ATOM_EXCLUDED_GROUPS: frozenset[str] = frozenset({
    "currency", "country", "exchange", "sector", "industry", "subindustry",
    "market", "split", "adjfactor", "pv13_1l_scibr", "pv13_h2_sector", "pv13_h_f1_sector",
})
_ATOM_PV1_TRAP_OPS: frozenset[str] = frozenset({"inst_pnl", "convert"})

MASTER_30_PYRAMID_BLUEPRINT: dict[tuple[str, int, str], int] = {
    ("USA", 1, "fundamental"): 3, ("USA", 1, "analyst"): 3, ("USA", 1, "other"): 3,
    ("USA", 1, "model"): 3, ("USA", 1, "pv"): 3, ("USA", 1, "option"): 3,
    ("USA", 1, "risk"): 3, ("USA", 1, "macro"): 3,
    ("GLB", 1, "fundamental"): 3, ("GLB", 1, "analyst"): 3, ("GLB", 1, "other"): 3,
    ("GLB", 1, "model"): 3, ("GLB", 1, "pv"): 3,
    ("ASI", 1, "fundamental"): 3, ("ASI", 1, "analyst"): 3, ("ASI", 1, "other"): 3,
    ("ASI", 1, "model"): 3, ("ASI", 1, "pv"): 3,
    ("JPN", 1, "fundamental"): 3, ("JPN", 1, "analyst"): 3, ("JPN", 1, "other"): 3, ("JPN", 1, "pv"): 3,
    ("USA", 0, "option"): 3, ("USA", 0, "pv"): 3, ("USA", 0, "fundamental"): 3,
    ("EUR", 1, "fundamental"): 3, ("EUR", 1, "analyst"): 3,
    ("CHN", 1, "pv"): 3, ("IND", 1, "fundamental"): 3,
    ("AMR", 1, "model"): 3, ("GBR", 1, "other"): 3,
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
    last_2y_sharpe: float | None = None,
    turnover: float | None = None,
    delay: int = 1,
) -> dict[str, Any]:
    """Classify an Alpha for Power Pool and Atom Alpha eligibility and generate mandatory Power Pool rationales."""
    from worldquant_brain.canonical_ast import parse_fastexpr

    expr = str(expression or "")
    kwargs = {"std", "hump", "driver", "range", "lag", "rettype", "k", "ignore", "dense", "true", "false", "nan"}
    excluded_ops = set(POWER_POOL_LIMITS["excluded_operators"])
    grouping_excl = _ATOM_EXCLUDED_GROUPS | set(POWER_POOL_LIMITS["grouping_fields"])
    ast_res = parse_fastexpr(expr)
    if ast_res.parse_ok:
        counted_ops = [
            op_name
            for op_name, cnt in ast_res.operator_multiset.items()
            if op_name not in excluded_ops
            for _ in range(cnt)
        ]
        op_set = set(ast_res.operator_multiset.keys())
        unique_fields = sorted(
            f for f in ast_res.fields
            if f.lower() not in grouping_excl and f.lower() not in kwargs
        )
    else:
        calls = [c.lower() for c in _CALL_RE.findall(expr)]
        counted_ops = [c for c in calls if c not in excluded_ops]
        op_set = set(calls)
        idents = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr)
        unique_fields = sorted({
            t for t in idents
            if t.lower() not in op_set and t.lower() not in grouping_excl and t.lower() not in kwargs
        })

    ds_norm = sorted({str(d).strip().lower() for d in datasets_used if str(d).strip()})
    has_pv1_trap = bool(op_set & _ATOM_PV1_TRAP_OPS)
    is_non_pv1 = bool(ds_norm) and any(d != "pv1" for d in ds_norm)
    dly_i = safe_int(delay, 1)
    base_2y = 3.96 if dly_i == 0 else 2.38
    norm_to: float | None = None
    if turnover is not None:
        raw_to = safe_float(turnover, 0.0)
        norm_to = raw_to / 100.0 if 2.0 < raw_to <= 100.0 else raw_to
    req_2y = round(base_2y * 0.85, 4) if (norm_to is not None and norm_to < 0.30) else base_2y
    atom_2y_ok = True if last_2y_sharpe is None else (safe_float(last_2y_sharpe, 0.0) >= req_2y)
    atom_eligible = (len(ds_norm) == 1) and not (is_non_pv1 and has_pv1_trap) and atom_2y_ok

    corr = power_pool_correlation if power_pool_correlation is not None else self_correlation
    corr_ok = (corr is None) or (abs(safe_float(corr, 0.0)) < POWER_POOL_LIMITS["max_corr"])
    pp_eligible = (
        safe_float(sharpe, 0.0) >= POWER_POOL_LIMITS["min_sharpe"]
        and len(counted_ops) <= POWER_POOL_LIMITS["max_total_operators"]
        and 1 <= len(unique_fields) <= POWER_POOL_LIMITS["max_unique_fields"]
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
        "atom_required_2y_sharpe": req_2y,
        "atom_2y_sharpe_passed": atom_2y_ok,
        "atom_pv1_trap_detected": bool(is_non_pv1 and has_pv1_trap),
        "power_pool_eligible": pp_eligible,
        "operator_count": len(counted_ops),
        "unique_field_count": len(unique_fields),
        "unique_fields": unique_fields,
        "power_pool_rationales": rationales,
    }


_PYRAMID_EXPR_PREFIX_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bfnd\d*_[a-z0-9_]+", re.I), "fundamental"),
    (re.compile(r"\banl\d*_[a-z0-9_]+", re.I), "analyst"),
    (re.compile(r"\bmdl\d*_[a-z0-9_]+", re.I), "model"),
    (re.compile(r"\bopt\d*_[a-z0-9_]+", re.I), "option"),
    (re.compile(r"\brsk\d*_[a-z0-9_]+", re.I), "risk"),
    (re.compile(r"\bmcr\d*_[a-z0-9_]+", re.I), "macro"),
    (re.compile(r"\b(nws|scl|news|social)\d*_[a-z0-9_]+", re.I), "other"),
)

_PYRAMID_PV_TOKEN_RE = re.compile(
    r"\b(close|open|high|low|volume|vwap|returns|adv20|cap|sharesout)\b",
    re.I,
)

_PYRAMID_SYNTHETIC_LABELS: frozenset[str] = frozenset({
    "",
    "other",
    "ai_tuned_pool",
    "unknown",
    "manual",
    "rescue",
    "stage2",
})


def _infer_pyramid_category(alpha: Mapping[str, Any]) -> str:
    cat_raw = str(
        alpha.get("category")
        or alpha.get("dataset_category")
        or alpha.get("domain")
        or alpha.get("dataset_id")
        or ""
    ).strip().lower()
    if any(tok in cat_raw for tok in ("ai_equity_alpha", "model207", "model307", "model37")):
        return "model"
    if any(tok in cat_raw for tok in ("china_funda_data", "china_stock_funda")):
        return "fundamental"
    if "price_signal" in cat_raw:
        return "pv"
    if "insider" in cat_raw:
        return "other"
    for k in ("fundamental", "analyst", "model", "option", "risk", "macro", "pv", "news", "social"):
        if k in cat_raw:
            if k == "social":
                return "socialmedia" if "socialmedia" in cat_raw else "social"
            return k
    for prefix, mapped in (
        ("fnd", "fundamental"),
        ("fund", "fundamental"),
        ("anl", "analyst"),
        ("mdl", "model"),
        ("opt", "option"),
        ("rsk", "risk"),
        ("mcr", "macro"),
    ):
        if cat_raw.startswith(prefix):
            return mapped
    if cat_raw in _PYRAMID_SYNTHETIC_LABELS:
        expr = str(alpha.get("expression") or alpha.get("regular") or "").strip()
        if expr:
            for pat, mapped in _PYRAMID_EXPR_PREFIX_RULES:
                if pat.search(expr):
                    return mapped
            expr_low = expr.lower()
            if any(tok in expr_low for tok in ("est_eps", "anl4_", "adj_net_income", "analyst")):
                return "analyst"
            if any(tok in expr_low for tok in ("fscore_", "model16", "composite_factor", "mdl")):
                return "model"
            if any(tok in expr_low for tok in ("fn_", "fnd", "operating_income", "cashflow", "assets", "liabilities", "bookvalue", "cogs", "ebitda", "debt", "equity", "allowance_for_doubtful_accounts", "accounts_receivable", "accounts_payable", "inventory", "depreciation", "amortization", "goodwill", "revenue", "net_income")):
                return "fundamental"
            if any(tok in expr_low for tok in ("implied_volatility", "historical_volatility", "pcr_oi", "breakeven")):
                return "option"
            if any(tok in expr_low for tok in ("beta_last_", "systematic_risk", "unsystematic_risk")):
                return "risk"
            if _PYRAMID_PV_TOKEN_RE.search(expr):
                return "pv"
    return "other"


def compute_pyramid_coverage(
    submitted_alphas: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute Master 30-Pyramid coverage and return prioritized missing (region, delay, category) targets."""
    counts: dict[tuple[str, int, str], int] = {}
    for a in submitted_alphas:
        sett = a.get("settings") if isinstance(a.get("settings"), Mapping) else {}
        reg = str(a.get("region") or sett.get("region") or "USA").strip().upper()
        delay = _resolve_delay(a, default=1)
        cat = _infer_pyramid_category(a)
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
    region: str = "GLB",
    neutralization: str | None = None,
) -> dict[str, Any]:
    """Build an orthogonal SuperAlpha candidate plan with official Selection & Combo expressions."""
    qualified: list[dict[str, Any]] = []
    for raw in pool_alphas:
        q = evaluate_consultant_alpha_quality(raw)
        if q["passed_value_factor"]:
            tv = safe_float(q.get("turnover"), 0.0)
            if 0.02 <= tv <= 0.40:
                row = dict(raw)
                row["_vf_op_count"] = q["operator_count"]
                qualified.append(row)

    by_fam: dict[str, dict[str, Any]] = {}
    for r in qualified:
        expr = str(r.get("expression") or "")
        fam = str(skeleton_fn(expr) or "") if callable(skeleton_fn) else str(r.get("ast_family_hash") or r.get("alpha_id") or "")
        prev = by_fam.get(fam)
        if prev is None or (safe_float(r.get("sharpe"), 0.0), safe_float(r.get("fitness"), 0.0)) > (
            safe_float(prev.get("sharpe"), 0.0), safe_float(prev.get("fitness"), 0.0)
        ):
            by_fam[fam] = r

    selected = sorted(
        by_fam.values(),
        key=lambda r: (safe_float(r.get("fitness"), 0.0), safe_float(r.get("sharpe"), 0.0)),
        reverse=True,
    )[: max(1, safe_int(max_components, 12))]

    combo_map = {
        "equal_weight": "1",
        "low_turnover_fitness": "1 / turnover",
        "high_coverage": "long_count + short_count",
        "sharpe_boost": "trade_shares / hold_shares",
        "combo_a": "combo_a(alpha, nlength=255, mode='algo1')",
        "algo1": "combo_a(alpha, nlength=255, mode='algo1')",
        "combo_a_algo2": "combo_a(alpha, nlength=255, mode='algo2')",
        "algo2": "combo_a(alpha, nlength=255, mode='algo2')",
        "combo_a_120": "combo_a(alpha, nlength=120, mode='algo1')",
    }
    combo_expr = combo_map.get(combo_mode, "combo_a(alpha, nlength=255, mode='algo1')")
    _usa_prod_guard = "(prod_correlation > 0) && " if str(region or "").strip().upper() == "USA" else ""
    sel_expr = (
        f"own && {_usa_prod_guard}(self_correlation < 0.30) && (prod_correlation < 0.70) "
        "&& (turnover >= 0.02) && (turnover <= 0.40) && (operator_count <= 200) "
        "? (sharpe * fitness) : 0"
    )
    reg_raw = str(region or "AUTO").strip().upper()
    if reg_raw in ("", "AUTO"):
        reg_counts: dict[str, int] = {}
        for r in qualified:
            _rs = r.get("settings") if isinstance(r.get("settings"), Mapping) else {}
            _rr = str(r.get("region") or _rs.get("region") or "USA").strip().upper() or "USA"
            reg_counts[_rr] = reg_counts.get(_rr, 0) + 1
        if reg_counts.get("GLB", 0) >= 10:
            reg_u = "GLB"
        elif reg_counts:
            reg_u = max(reg_counts.items(), key=lambda kv: (kv[1], kv[0] == "USA"))[0]
        else:
            reg_u = "USA"
    else:
        reg_u = reg_raw
    eff_neut = str(neutralization or get_region_profile(reg_u).preferred_neutralizations[0]).strip().upper()
    sel_limit = max(10, min(1000, max(50, len(selected))))
    return {
        "selected_count": len(selected),
        "selected_alpha_ids": [str(r.get("alpha_id") or r.get("brain_alpha_id") or "") for r in selected],
        "selection_expression": sel_expr,
        "combo_expression": combo_expr,
        "combo_mode": combo_mode,
        "region": reg_u,
        "neutralization": eff_neut,
        "settings": {
            "instrumentType": "EQUITY",
            "region": reg_u,
            "universe": "TOP3000" if reg_u in ("GLB", "USA") else get_region_profile(reg_u).default_universe,
            "delay": 1,
            "decay": 0,
            "neutralization": eff_neut,
            "truncation": 0.08,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "language": "FASTEXPR",
            "visualization": False,
            "maxTrade": "OFF",
            "selectionLimit": sel_limit,
            "selectionHandling": "POSITIVE",
            "componentActivation": "IS",
        },
        "recommended_max_pairwise_corr": CONSULTANT_VALUE_FACTOR_THRESHOLDS["superalpha_max_pairwise_corr"],
    }


def build_region_agnostic_payload(
    expression: str,
    *,
    settings: Mapping[str, Any] | None = None,
    decay: int = 4,
    neutralization: str = "SUBINDUSTRY",
    truncation: float = 0.08,
    delay: int = 1,
    universe: str = "TOP3000",
    quick_mode: bool = False,
) -> dict[str, Any]:
    """Build single-object POST /simulations payload for Region-Agnostic (region='ALL') Parent Alpha."""
    sett = dict(settings) if isinstance(settings, Mapping) else {}
    clean_expr = re.sub(
        r"\b1e-(\d+)\b",
        lambda m: "0." + ("0" * (max(1, int(m.group(1))) - 1)) + "1",
        str(expression or "").strip(),
        flags=re.IGNORECASE,
    )
    sim_settings: dict[str, Any] = {
        "instrumentType": "EQUITY",
        "region": "ALL",
        "universe": str(sett.get("universe") or universe).strip().upper(),
        "delay": safe_int(sett.get("delay"), delay),
        "decay": max(0, safe_int(sett.get("decay"), decay)),
        "neutralization": str(sett.get("neutralization") or neutralization).strip().upper(),
        "truncation": safe_float(sett.get("truncation"), truncation),
        "pasteurization": str(sett.get("pasteurization") or "ON").strip().upper(),
        "unitHandling": str(sett.get("unitHandling") or "VERIFY").strip().upper(),
        "nanHandling": str(sett.get("nanHandling") or "OFF").strip().upper(),
        "language": "FASTEXPR",
        "visualization": False,
    }
    if quick_mode:
        sim_settings["simulationMode"] = "QUICK"
    return {
        "type": "REGULAR",
        "settings": sim_settings,
        "regular": clean_expr,
    }


def build_consultant_overfit_probes(
    expression: str,
    settings: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate official 4-gate pre-submission overfitting probes (80/20 Test, Rank, Binary Sign, Decay +/-1)."""
    expr = str(expression or "").strip()
    base = sanitize_regional_sim_settings(settings or {}, consultant_mode=True, quick_mode=False)
    decay = safe_int(base.get("decay"), 4)
    return [
        {"probe": "TEST_PERIOD_80_20", "gate": "test_period_80_20", "expression": expr, "settings": {**base, "testPeriod": "P2Y"}},
        {"probe": "RANK_ROBUSTNESS", "gate": "rank_robustness", "expression": f"rank({expr})", "settings": dict(base)},
        {"probe": "BINARY_SIGN_ROBUSTNESS", "gate": "binary_sign_robustness", "expression": f"sign({expr})", "settings": dict(base)},
        {"probe": "DECAY_SMOOTH_NEIGHBOR", "gate": "decay_smooth_neighbor", "expression": expr, "settings": {**base, "decay": max(0, decay + 1)}},
    ]


def cluster_orthogonal_reserve_alphas(
    records: Sequence[Mapping[str, Any]],
    *,
    max_per_cluster: int = 2,
    jaccard_threshold: float = 0.55,
    skeleton_fn: Any = None,
) -> dict[str, Any]:
    """Group reserve Alphas into orthogonal structural clusters and select top Value Factor x DSR representatives."""
    import re

    _BOILERPLATE_TOKENS = {
        "n", "rank", "group_rank", "group_neutralize", "group_zscore", "group_scale",
        "ts_backfill", "group_backfill", "ts_rank", "ts_mean", "ts_std_dev",
        "ts_decay_linear", "ts_delta", "subindustry", "industry", "sector",
        "market", "country", "cap", "close", "returns", "volume",
    }

    def _tokens(expr: str, row: Mapping[str, Any]) -> set[str]:
        skel = str(skeleton_fn(expr) or expr) if callable(skeleton_fn) else expr
        all_toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", skel.lower()))
        core_toks = all_toks - _BOILERPLATE_TOKENS
        toks = core_toks if core_toks else all_toks
        ds = str(row.get("dataset_id") or "").strip().lower()
        if ds:
            toks.add(f"ds:{ds}")
        return toks or {"empty"}

    def _score(row: Mapping[str, Any]) -> float:
        q = evaluate_consultant_alpha_quality(row)
        sh = safe_float(row.get("sharpe"), 0.0)
        fit = safe_float(row.get("fitness"), 0.0)
        dsr = safe_float(row.get("dsr_prob") if row.get("dsr_prob") is not None else row.get("dsr"), 0.0)
        vf_bonus = 2.0 if (q.get("passed_value_factor") or q.get("value_factor_passed")) else 1.0
        dsr_mult = 1.0 + max(0.0, dsr)
        return round((max(0.0, fit) * 1.5 + max(0.0, sh)) * vf_bonus * dsr_mult, 6)

    ranked = sorted(records, key=_score, reverse=True)
    clusters: list[dict[str, Any]] = []
    for row in ranked:
        expr = str(row.get("expression") or "").strip()
        if not expr:
            continue
        sett = row.get("settings") if isinstance(row.get("settings"), Mapping) else {}
        reg = str(sett.get("region") or row.get("region") or "USA").strip().upper()
        cat = _infer_pyramid_category(row)
        sig = (reg, cat)
        toks = _tokens(expr, row)

        matched_cluster = None
        for cl in clusters:
            if cl["sig"] != sig:
                continue
            ref_toks = cl["tokens"]
            inter = len(toks & ref_toks)
            union = max(1, len(toks | ref_toks))
            if (inter / union) >= float(jaccard_threshold):
                matched_cluster = cl
                break

        if matched_cluster is None:
            cid = f"ORTHO_{len(clusters) + 1:04d}_{reg}_{cat}"
            clusters.append({"id": cid, "sig": sig, "tokens": toks, "members": [row]})
        else:
            matched_cluster["members"].append(row)

    selected: list[dict[str, Any]] = []
    cap = max(1, int(max_per_cluster))
    for cl in clusters:
        csize = len(cl["members"])
        for rank_idx, member in enumerate(cl["members"][:cap]):
            enriched = dict(member)
            enriched["orthogonal_cluster_id"] = cl["id"]
            enriched["cluster_size"] = csize
            enriched["cluster_rank"] = rank_idx + 1
            enriched["cluster_composite_score"] = _score(member)
            selected.append(enriched)

    selected.sort(key=lambda r: safe_float(r.get("cluster_composite_score"), 0.0), reverse=True)
    return {
        "input_count": len(records),
        "orthogonal_cluster_count": len(clusters),
        "selected_count": len(selected),
        "selected": selected,
    }


def build_reserve_activation_and_port_plan(
    reserve_alphas: Sequence[Mapping[str, Any]],
    *,
    target_regions: Sequence[str] = ("GLB", "EUR", "ASI", "CHN", "JPN", "AMR", "IND", "DEU", "GBR"),
    skeleton_fn: Any = None,
    max_port_families: int = 10,
) -> dict[str, Any]:
    """Filter backed-up consultant_reserve gems through orthogonal clustering, cluster_ladder & cross-region porting."""
    ortho_res = cluster_orthogonal_reserve_alphas(
        reserve_alphas,
        max_per_cluster=2,
        jaccard_threshold=0.55,
        skeleton_fn=skeleton_fn,
    )
    clustered_pool = ortho_res["selected"] if ortho_res["selected"] else list(reserve_alphas)
    ladder = order_candidates_cluster_ladder(
        clustered_pool,
        skeleton_fn=skeleton_fn,
        sharpe_step_ratio=1.10,
        require_value_factor=True,
        interleave_families=True,
    )
    seen_fams: set[str] = set()
    port_jobs: list[dict[str, Any]] = []
    for row in sorted(ladder, key=lambda r: (safe_float(r.get("sharpe"), 0.0), safe_float(r.get("fitness"), 0.0)), reverse=True):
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
        "input_reserve_count": int(ortho_res["input_count"]),
        "orthogonal_cluster_count": int(ortho_res["orthogonal_cluster_count"]),
        "orthogonal_selected_count": int(ortho_res["selected_count"]),
        "submission_ladder_count": len(ladder),
        "submission_ladder": ladder,
        "port_families_selected": len(seen_fams),
        "cross_region_port_jobs_count": len(port_jobs),
        "cross_region_port_jobs": port_jobs,
    }


def compute_dynamic_slot_allocation(
    submitted_records: Sequence[Mapping[str, Any]],
    unlocked_regions: Sequence[str] | None = None,
    total_slots: int = 8,
) -> dict[str, Any]:
    """P80: Dynamic 30-Pyramid Gap Allocator splitting 8 Consultant slots into ~60% (5) Explore vs ~40% (3) Refine/Port."""
    cov = compute_pyramid_coverage(submitted_records)
    allowed = tuple(
        r.strip().upper()
        for r in (unlocked_regions or parse_enabled_regions())
        if str(r or "").strip().upper() in CONSULTANT_REGION_PROFILES
    ) or tuple(CONSULTANT_REGION_PROFILES.keys())

    tot = max(2, int(total_slots))
    refine_cnt = max(1, int(round(tot * 0.375)))
    explore_cnt = max(1, tot - refine_cnt)

    _skip_amr = os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() in ("1", "true", "yes")
    _blended_mults: dict[str, float] = {}
    try:
        from worldquant_brain.marginal_usd_allocator import load_cached_blended_marginal_multipliers
        _blended_mults = load_cached_blended_marginal_multipliers()
    except Exception:
        _blended_mults = {}
    ranked_targets: list[dict[str, Any]] = []
    for t in cov.get("missing_targets", []):
        reg = str(t.get("region") or "USA").strip().upper()
        if _skip_amr and reg == "AMR":
            continue
        if reg not in allowed or reg not in CONSULTANT_REGION_PROFILES:
            continue
        prof = CONSULTANT_REGION_PROFILES[reg]
        _delay_i = safe_int(t.get("delay"), 1)
        crowding_mult = 0.90 if (reg == "USA" and _delay_i == 0) else (0.45 if reg == "USA" else 1.0)
        cat = str(t.get("category") or "fundamental").lower()
        matching_ds = [d for d in prof.priority_datasets if cat in d.lower()]
        if not matching_ds:
            matching_ds = list(prof.priority_datasets[:2])
        lo_d, hi_d = prof.recommended_decay_range
        deficit = safe_int(t.get("deficit"), 1)
        _bm = float(_blended_mults.get(f"{reg}|D{_delay_i}|{cat}", 1.0)) if not (reg == "USA" and _delay_i == 0) else 1.0
        _bm = max(0.80, min(1.30, _bm))
        pyr_mult = round(safe_float(prof.pyramid_weight, 0.1) * 10.0 * crowding_mult * (1.0 + 0.1 * deficit) * _bm, 4)
        ranked_targets.append({
            "region": reg,
            "category": cat,
            "delay": safe_int(t.get("delay"), 1),
            "universe": prof.default_universe,
            "neutralization": prof.preferred_neutralizations[0],
            "recommended_decay": (lo_d + hi_d) // 2,
            "maxTrade": "ON" if prof.require_max_trade_on else "OFF",
            "deficit": deficit,
            "pyramid_multiplier": pyr_mult,
            "priority_datasets": tuple(matching_ds),
            "mode": "STAGE1_QUICK",
        })

    if not ranked_targets:
        for reg in allowed:
            if _skip_amr and reg == "AMR":
                continue
            if reg not in CONSULTANT_REGION_PROFILES:
                continue
            prof = CONSULTANT_REGION_PROFILES[reg]
            crowding_mult = 0.45 if reg == "USA" else 1.0
            lo_d, hi_d = prof.recommended_decay_range
            ranked_targets.append({
                "region": reg,
                "category": "fundamental",
                "delay": 1,
                "universe": prof.default_universe,
                "neutralization": prof.preferred_neutralizations[0],
                "recommended_decay": (lo_d + hi_d) // 2,
                "maxTrade": "ON" if prof.require_max_trade_on else "OFF",
                "deficit": 0,
                "pyramid_multiplier": round(float(prof.pyramid_weight) * 10.0 * crowding_mult, 4),
                "priority_datasets": prof.priority_datasets[:2],
                "mode": "STAGE1_QUICK",
            })

    ranked_targets.sort(key=lambda x: (float(x["pyramid_multiplier"]), int(x["deficit"])), reverse=True)
    _diversified: list[dict[str, Any]] = []
    _used_indices: set[int] = set()
    _seen_regions: set[str] = set()
    for _ri, _rt in enumerate(ranked_targets):
        _rreg = str(_rt.get("region") or "").upper()
        if _rreg not in _seen_regions:
            _diversified.append(_rt)
            _used_indices.add(_ri)
            _seen_regions.add(_rreg)
    for _ri, _rt in enumerate(ranked_targets):
        if _ri not in _used_indices:
            _diversified.append(_rt)
    exploration_slots: list[dict[str, Any]] = []
    usa_d0_gap = [
        t for t in ranked_targets
        if str(t.get("region") or "").upper() == "USA"
        and int(t.get("delay", 1) if t.get("delay") is not None else 1) == 0
        and str(t.get("category") or "").lower() in ("pv", "fundamental")
    ]
    non_usa_div = [t for t in _diversified if str(t.get("region") or "").upper() != "USA"]
    selected_regions: set[str] = set()
    _d0_reserve = 0
    if usa_d0_gap and explore_cnt > 0:
        _d0_reserve = min(2, explore_cnt)
        _d0_sorted = sorted(
            usa_d0_gap,
            key=lambda x: (0 if str(x.get("category") or "").lower() == "pv" else 1),
        )
        for _di in range(_d0_reserve):
            _d0_pick = dict(_d0_sorted[_di % len(_d0_sorted)])
            _d0_pick["slot_index"] = len(exploration_slots) + 1
            exploration_slots.append(_d0_pick)
        selected_regions.add("USA")
    try:
        from datetime import date as _date_dsa
        from zoneinfo import ZoneInfo as _ZI_DSA
        _est_d_dsa = datetime.now(_ZI_DSA("America/New_York")).date()
    except Exception:
        from datetime import date as _date_dsa
        _est_d_dsa = datetime.now(timezone(timedelta(hours=-5))).date()
    _eur_d1_sub_cnt = sum(
        1
        for _sr in (submitted_records or ())
        if isinstance(_sr, Mapping)
        and str(_sr.get("region") or "").strip().upper() == "EUR"
        and safe_int(_sr.get("delay"), 1) == 1
    )
    _eur_osmo_needs_slots = _eur_d1_sub_cnt < 10
    try:
        import json as _json_op
        _op_path = Path(__file__).resolve().parents[1] / "data_persistence" / "osmosis_allocation_plan.json"
        if _op_path.is_file():
            _op_raw = _json_op.loads(_op_path.read_text(encoding="utf-8-sig"))
            if isinstance(_op_raw, Mapping):
                _op_elig = safe_int(_op_raw.get("eligible_scope_count"), 0)
                _op_req = safe_int(_op_raw.get("required_scopes"), 3)
                _op_eur_st = str(((_op_raw.get("scopes") or {}).get("EUR_D1") or {}).get("status") or "").strip().upper()
                if _op_elig < _op_req and _op_eur_st != "READY":
                    _eur_osmo_needs_slots = True
    except Exception:
        _eur_osmo_needs_slots = _eur_d1_sub_cnt < 10
    if (
        _est_d_dsa <= _date_dsa(2027, 1, 3)
        and "EUR" in allowed
        and "EUR" in CONSULTANT_REGION_PROFILES
        and (_eur_osmo_needs_slots or _eur_d1_sub_cnt < 10)
        and len(exploration_slots) < explore_cnt
        and explore_cnt >= 4
    ):
        _eur_prof = CONSULTANT_REGION_PROFILES["EUR"]
        _eur_lo, _eur_hi = _eur_prof.recommended_decay_range
        _eur_target_slots = min(2 if explore_cnt >= 5 else 1, explore_cnt - len(exploration_slots))
        _eur_missing = [
            t for t in ranked_targets
            if str(t.get("region") or "").upper() == "EUR" and safe_int(t.get("delay"), 1) == 1
        ]
        for _ei in range(_eur_target_slots):
            if _eur_missing:
                _e_pick = dict(_eur_missing[_ei % len(_eur_missing)])
                _e_pick["slot_index"] = len(exploration_slots) + 1
                exploration_slots.append(_e_pick)
            else:
                _e_ds = _eur_prof.priority_datasets[_ei % len(_eur_prof.priority_datasets)] if _eur_prof.priority_datasets else "analyst4"
                exploration_slots.append({
                    "region": "EUR",
                    "category": _infer_pyramid_category({"dataset_id": _e_ds}),
                    "delay": 1,
                    "universe": _eur_prof.default_universe,
                    "neutralization": _eur_prof.preferred_neutralizations[_ei % len(_eur_prof.preferred_neutralizations)],
                    "recommended_decay": (_eur_lo + _eur_hi) // 2,
                    "maxTrade": "OFF",
                    "deficit": 3,
                    "pyramid_multiplier": 2.4,
                    "priority_datasets": (_e_ds,),
                    "mode": "STAGE1_QUICK",
                    "slot_index": len(exploration_slots) + 1,
                })
        if _eur_target_slots > 0:
            selected_regions.add("EUR")
    if is_cac_2026_active() and "CHN" in allowed and "CHN" in CONSULTANT_REGION_PROFILES:
        _chn_prof = CONSULTANT_REGION_PROFILES["CHN"]
        _chn_target_slots = (
            min(max(0, explore_cnt - _d0_reserve), 1 if explore_cnt <= 5 else 2)
            if usa_d0_gap
            else min(explore_cnt, 3 if explore_cnt <= 5 else 4)
        )
        _chn_lo, _chn_hi = _chn_prof.recommended_decay_range
        for _ci in range(_chn_target_slots):
            if len(exploration_slots) >= explore_cnt:
                break
            _c_ds = _chn_prof.priority_datasets[_ci % len(_chn_prof.priority_datasets)] if _chn_prof.priority_datasets else "pv1"
            exploration_slots.append({
                "region": "CHN",
                "category": _infer_pyramid_category({"dataset_id": _c_ds}),
                "delay": 1,
                "universe": _chn_prof.default_universe,
                "neutralization": _chn_prof.preferred_neutralizations[_ci % len(_chn_prof.preferred_neutralizations)],
                "recommended_decay": (_chn_lo + _chn_hi) // 2,
                "maxTrade": "ON",
                "deficit": 10,
                "pyramid_multiplier": 2.0,
                "priority_datasets": (_c_ds,),
                "mode": "STAGE1_QUICK",
                "slot_index": len(exploration_slots) + 1,
            })
        if _chn_target_slots > 0:
            selected_regions.add("CHN")
    for cand in non_usa_div:
        if len(exploration_slots) >= explore_cnt:
            break
        reg_c = str(cand.get("region") or "").upper()
        if reg_c in selected_regions:
            continue
        selected_regions.add(reg_c)
        base_t = dict(cand)
        base_t["slot_index"] = len(exploration_slots) + 1
        exploration_slots.append(base_t)
    fill_i = 0
    while len(exploration_slots) < explore_cnt and _diversified:
        cand = _diversified[fill_i % len(_diversified)]
        fill_i += 1
        base_t = dict(cand)
        base_t["slot_index"] = len(exploration_slots) + 1
        exploration_slots.append(base_t)
    for idx_e, slot_e in enumerate(exploration_slots, start=1):
        slot_e["slot_index"] = idx_e

    refinement_slots: list[dict[str, Any]] = []
    for idx in range(refine_cnt):
        role = "STAGE2_FULL_NEAR_MISS" if idx < max(1, refine_cnt - 1) else "CONSULTANT_RESERVE_CROSS_REGION_PORT"
        refinement_slots.append({
            "slot_index": explore_cnt + idx + 1,
            "role": role,
            "simulationMode": "FULL" if role == "STAGE2_FULL_NEAR_MISS" else "QUICK",
        })

    return {
        "total_slots": tot,
        "exploration_slot_count": explore_cnt,
        "refinement_and_port_slot_count": refine_cnt,
        "exploration_ratio": round(explore_cnt / tot, 4),
        "refinement_ratio": round(refine_cnt / tot, 4),
        "exploration_slots": exploration_slots,
        "refinement_and_port_slots": refinement_slots,
        "coverage_summary": {
            "filled_pyramids": cov["filled_pyramids"],
            "total_blueprint_pyramids": cov["total_blueprint_pyramids"],
            "coverage_ratio": cov["coverage_ratio"],
            "uncovered_count": len(cov["missing_targets"]),
        },
    }


def _normalize_superalpha_family_key(expr: str, dataset_id: str = "") -> str:
    """Collapse near-clone field/window variants (e.g. _median/_avg/_mean, window constants) into a canonical family key."""
    s = re.sub(r"\s+", "", str(expr or "").lower())
    if not s:
        return f"ds:{str(dataset_id or '').strip().lower()}" if dataset_id else ""
    s = re.sub(r"_(median|avg|mean|std|stddev|min|max)\b", "_AGG", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "N", s)
    return s


def assemble_superalpha_candidate_basket(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_alphas: int = 10,
    max_pairwise_corr: float = 0.45,
    max_per_family: int = 2,
    max_ops: int = 5,
    require_pairwise_corr: bool = True,
    skeleton_fn: Any = None,
    output_path: Any = None,
) -> dict[str, Any]:
    """P80/P91: Select up to 10 orthogonal, multi-region/category <=5-op Value-Factor Alphas for SuperAlpha composition."""
    qualified: list[dict[str, Any]] = []
    op_cap = max(1, int(max_ops))
    fam_cap = max(1, int(max_per_family))
    for raw in candidates:
        q = evaluate_consultant_alpha_quality(raw)
        if not q["passed_value_factor"]:
            continue
        expr_raw = str(raw.get("expression") or "").strip()
        if expr_raw and safe_int(q.get("operator_count"), 0) > op_cap:
            continue
        row = dict(raw)
        sett = row.get("settings") if isinstance(row.get("settings"), Mapping) else {}
        row["region"] = str(row.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
        row["category"] = _infer_pyramid_category(row)
        row["_dataset_key"] = str(row.get("dataset_id") or "").strip().lower()
        row["_family_key"] = _normalize_superalpha_family_key(expr_raw, row["_dataset_key"])
        row["_vf_score"] = round(safe_float(row.get("fitness"), 0.0) * 1.5 + safe_float(row.get("sharpe"), 0.0), 4)
        qualified.append(row)

    qualified.sort(key=lambda r: (safe_float(r.get("fitness"), 0.0), safe_float(r.get("sharpe"), 0.0)), reverse=True)

    selected: list[dict[str, Any]] = []
    selected_raw: list[Mapping[str, Any]] = []
    seen_skels: set[str] = set()
    family_counts: dict[str, int] = {}
    dataset_counts: dict[str, int] = {}
    seen_reg_cat: set[tuple[str, str]] = set()
    seen_regions: set[str] = set()
    seen_cats: set[str] = set()
    corr_limit = float(max_pairwise_corr)

    def _pair_corr_ok(cand: Mapping[str, Any], picked: Sequence[Mapping[str, Any]]) -> bool:
        if not picked:
            return True
        cmap = cand.get("pairwise_corr") or cand.get("correlations") or {}
        cid = str(cand.get("alpha_id") or cand.get("brain_alpha_id") or "")
        c_fam = str(cand.get("_family_key") or "")
        c_reg = str(cand.get("region") or "")
        c_cat = str(cand.get("category") or "")
        c_ds = str(cand.get("_dataset_key") or "")
        for p in picked:
            pid = str(p.get("alpha_id") or p.get("brain_alpha_id") or "")
            pmap = p.get("pairwise_corr") or p.get("correlations") or {}
            corr_val: float | None = None
            if isinstance(cmap, Mapping) and pid and pid in cmap:
                try:
                    corr_val = float(cmap[pid])
                except (TypeError, ValueError):
                    corr_val = None
            if corr_val is None and isinstance(pmap, Mapping) and cid and cid in pmap:
                try:
                    corr_val = float(pmap[cid])
                except (TypeError, ValueError):
                    corr_val = None
            if corr_val is not None:
                if abs(corr_val) >= corr_limit:
                    return False
            else:
                if require_pairwise_corr:
                    return False
                if c_fam and c_fam == str(p.get("_family_key") or ""):
                    return False
                if c_ds and c_ds == str(p.get("_dataset_key") or ""):
                    return False
                if (c_reg, c_cat) == (str(p.get("region") or ""), str(p.get("category") or "")):
                    return False
        return True

    pool = list(qualified)
    while pool and len(selected) < max(1, int(max_alphas)):
        best_idx = -1
        best_rank: tuple[int, int, int, float, float] | None = None
        for idx, cand in enumerate(pool):
            expr = str(cand.get("expression") or "").strip()
            skel = str(skeleton_fn(expr) or expr[:80]) if callable(skeleton_fn) else expr[:80]
            fam = str(cand.get("_family_key") or skel)
            ds_k = str(cand.get("_dataset_key") or "")
            if skel in seen_skels:
                continue
            if fam and fam in family_counts:
                continue
            if ds_k and dataset_counts.get(ds_k, 0) >= fam_cap:
                continue
            if not _pair_corr_ok(cand, selected_raw):
                continue
            reg = str(cand["region"])
            cat = str(cand["category"])
            rank_key = (
                1 if (reg, cat) not in seen_reg_cat else 0,
                1 if reg not in seen_regions else 0,
                1 if cat not in seen_cats else 0,
                safe_float(cand.get("fitness"), 0.0),
                safe_float(cand.get("sharpe"), 0.0),
            )
            if best_rank is None or rank_key > best_rank:
                best_rank = rank_key
                best_idx = idx
        if best_idx < 0:
            break
        chosen = pool.pop(best_idx)
        expr = str(chosen.get("expression") or "").strip()
        skel = str(skeleton_fn(expr) or expr[:80]) if callable(skeleton_fn) else expr[:80]
        fam = str(chosen.get("_family_key") or skel)
        ds_k = str(chosen.get("_dataset_key") or "")
        seen_skels.add(skel)
        if fam:
            family_counts[fam] = family_counts.get(fam, 0) + 1
        if ds_k:
            dataset_counts[ds_k] = dataset_counts.get(ds_k, 0) + 1
        seen_reg_cat.add((str(chosen["region"]), str(chosen["category"])))
        seen_regions.add(str(chosen["region"]))
        seen_cats.add(str(chosen["category"]))
        selected_raw.append(chosen)
        selected.append({
            "alpha_id": str(chosen.get("alpha_id") or chosen.get("brain_alpha_id") or ""),
            "region": chosen["region"],
            "category": chosen["category"],
            "sharpe": safe_float(chosen.get("sharpe"), 0.0),
            "fitness": safe_float(chosen.get("fitness"), 0.0),
            "turnover": safe_float(chosen.get("turnover"), 0.0),
            "expression": expr,
        })

    result = {
        "selected_count": len(selected),
        "max_alphas": safe_int(max_alphas, 10),
        "max_pairwise_corr": corr_limit,
        "regions_represented": sorted(seen_regions),
        "categories_represented": sorted(seen_cats),
        "selection_expression": f"own && (self_correlation < {corr_limit:.2f}) && (prod_correlation < 0.70) && (turnover >= 0.02) && (turnover <= 0.40)",
        "combo_expression": "combo_a(alpha, nlength=255, mode='algo1')",
        "neutralization": "COUNTRY" if ("GLB" in seen_regions or len(seen_regions) > 1) else "SUBINDUSTRY",
        "basket": selected,
    }
    if output_path is not None:
        import json as _json_out
        from pathlib import Path as _PathOut
        p_out = _PathOut(output_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = p_out.with_suffix(p_out.suffix + f".{os.getpid()}.tmp")
        try:
            tmp.write_text(_json_out.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p_out)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError as _unlink_exc:
                    _logger.debug("Temp SuperAlpha basket unlink skipped: %s", _unlink_exc)
    return result


GOLD_UNLOCKED_REGIONS_10: tuple[str, ...] = (
    "USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN",
)
GRAND_MASTER_LOCKED_REGIONS: frozenset[str] = frozenset({"KOR", "TWN", "HKG"})


def load_live_gold_catalog(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load verified region & 85-operator SSOT JSON with live accessibility filtering."""
    import json as _json
    from pathlib import Path as _Path

    root = _Path(data_dir) if data_dir is not None else (_Path(__file__).resolve().parents[1] / "data_persistence")
    cap_path = root / "consultant_platform_capabilities.json"

    regions_unlocked: list[str] = list(GOLD_UNLOCKED_REGIONS_10)
    regions_locked: list[str] = sorted(GRAND_MASTER_LOCKED_REGIONS)
    regions_unavailable: list[str] = []
    operators: list[str] = []
    region_datasets: dict[str, Any] = {}
    source = "FALLBACK_GOLD_10REGIONS"

    if cap_path.exists():
        try:
            cap = _json.loads(cap_path.read_text(encoding="utf-8"))
            if isinstance(cap, dict):
                raw_regs = [str(r).strip().upper() for r in (cap.get("regions_unlocked") or []) if str(r).strip()]
                filtered = [r for r in raw_regs if r not in GRAND_MASTER_LOCKED_REGIONS]
                if filtered:
                    regions_unlocked = filtered
                raw_locked = [str(r).strip().upper() for r in (cap.get("regions_locked_grand_master") or []) if str(r).strip()]
                if raw_locked:
                    regions_locked = sorted(set(raw_locked) | GRAND_MASTER_LOCKED_REGIONS)
                reg_meta = cap.get("regions") if isinstance(cap.get("regions"), dict) else {}
                for rk, rv in reg_meta.items():
                    rk_u = str(rk).strip().upper()
                    if isinstance(rv, dict):
                        if rv.get("accessible") is False:
                            if rk_u and rk_u not in regions_unavailable:
                                regions_unavailable.append(rk_u)
                        else:
                            region_datasets[rk_u] = rv
                if isinstance(cap.get("unlocked_operators"), list):
                    operators = [str(op) for op in cap["unlocked_operators"] if op]
                source = str(cap.get("source") or "consultant_platform_capabilities.json")
        except Exception as _cap_exc:
            _logger.debug("Failed loading consultant_platform_capabilities.json: %s", _cap_exc)

    unavailable_set = set(regions_unavailable)
    regions_accessible = [r for r in regions_unlocked if r not in unavailable_set]
    if is_kor_hkg_twn_campaign_active():
        for _gm_r in ("KOR", "TWN", "HKG"):
            if _gm_r not in regions_unlocked:
                regions_unlocked.append(_gm_r)
            if _gm_r not in regions_accessible and _gm_r not in unavailable_set:
                regions_accessible.append(_gm_r)

    return {
        "source": source,
        "regions_unlocked": regions_unlocked,
        "regions_accessible": regions_accessible,
        "regions_unavailable": sorted(set(regions_unavailable)),
        "regions_locked_grand_master": regions_locked,
        "unlocked_operators": operators,
        "unlocked_operators_count": len(operators),
        "region_datasets": region_datasets,
    }


def get_quarter_submission_days_status(
    submission_dates_iso: Sequence[str],
    *,
    quarter_prefix: str | None = None,
    required_days: int = 20,
    today_iso: str | None = None,
) -> dict[str, Any]:
    """P103: Dynamically compute active quarter boundaries in America/New_York toward the 20-day Quarterly Payment threshold."""
    from datetime import date as _date, datetime as _dt, timedelta as _td, timezone as _tz
    if today_iso:
        t_dt = _date.fromisoformat(str(today_iso)[:10])
    else:
        try:
            from zoneinfo import ZoneInfo
            t_dt = _dt.now(ZoneInfo("America/New_York")).date()
        except Exception:
            t_dt = _dt.now(_tz(_td(hours=-5))).date()
    q_idx = (t_dt.month - 1) // 3
    q_start_m = q_idx * 3 + 1
    q_end_m = q_start_m + 2
    q_start = _date(t_dt.year, q_start_m, 1)
    q_end = (_date(t_dt.year + 1, 1, 1) - _td(days=1)) if q_end_m == 12 else (_date(t_dt.year, q_end_m + 1, 1) - _td(days=1))

    if quarter_prefix:
        distinct_days = sorted({str(d)[:10] for d in submission_dates_iso if str(d).startswith(quarter_prefix)})
    else:
        distinct_days = sorted({
            str(d)[:10]
            for d in submission_dates_iso
            if len(str(d)) >= 10 and q_start.isoformat() <= str(d)[:10] <= q_end.isoformat()
        })
    done = len(distinct_days)
    remaining_needed = max(0, int(required_days) - done)
    days_left = max(0, (q_end - t_dt).days)
    return {
        "distinct_days_completed": done,
        "required_days": int(required_days),
        "remaining_needed": remaining_needed,
        "calendar_days_left": days_left,
        "buffer_days": days_left - remaining_needed,
        "on_track": days_left >= remaining_needed,
        "quarter_start": q_start.isoformat(),
        "quarter_end": q_end.isoformat(),
    }


def compute_consultant_edv_score(
    *,
    fitness: float,
    region: str = "USA",
    prod_correlation: float = 0.45,
    pyramid_multiplier: float = 1.0,
    is_power_pool_combined: bool = False,
) -> float:
    """P108 Expected Daily Value (EDV) ranking score for Consultant daily 4-slot optimization."""
    prof = CONSULTANT_REGION_PROFILES.get(str(region or "USA").upper())
    m_region = float(getattr(prof, "pyramid_weight", 1.0) if prof is not None else 1.0)
    corr_factor = max(0.05, 1.0 - max(0.0, min(0.95, float(prod_correlation or 0.0))))
    b_program = 1.30 if is_power_pool_combined else 1.0
    return round(m_region * max(0.5, float(pyramid_multiplier or 1.0)) * corr_factor * max(0.0, float(fitness or 0.0)) * b_program, 6)


JAN27_PP_THEME_START: str = "2026-12-21"
JAN27_PP_THEME_END: str = "2027-01-17"
JAN27_PP_EXCLUDED_REGIONS: frozenset[str] = frozenset({"DEU", "GBR"})
JAN27_PP_RECOMMENDED_DATASETS: dict[str, tuple[str, ...]] = {
    "USA": ("equity_forum_data", "news_sentiment_nlp", "event_relation", "news_sentiment_dl", "other546"),
    "ASI": ("ai_news_scores", "mmp_nlp_sentiment", "behavioral_signals", "model307", "news85"),
    "EUR": ("london_sentiment", "news_sentiment_dl", "news_sentiment_nlp", "ai_news_scores", "workforce_flow_skills"),
    "GLB": ("finnews_nlp_scores", "retail_sentiment_cn", "event_relation", "model307", "other546"),
}
UNDERUTILIZED_ALLOWED_META_FIELDS: frozenset[str] = frozenset({
    "currency", "country", "exchange", "sector", "industry", "subindustry", "market", "split", "adjfactor",
})
UNDERUTILIZED_FORBIDDEN_PV_FIELDS: frozenset[str] = frozenset({
    "close", "returns", "adv20", "volume", "cap",
})


def is_jan27_underutilized_pp_active(today_iso: str | None = None) -> bool:
    from datetime import datetime, timedelta, timezone
    d = str(today_iso or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
    return JAN27_PP_THEME_START <= d <= JAN27_PP_THEME_END


def load_cached_underutilized_fields(region: str, delay: int = 1, catalog_path: str | None = None) -> frozenset[str]:
    import json as _u_json
    from pathlib import Path as _u_Path
    reg_u = str(region or "").strip().upper()
    if reg_u in JAN27_PP_EXCLUDED_REGIONS:
        return frozenset()
    p = _u_Path(catalog_path) if catalog_path else (_u_Path(__file__).resolve().parents[1] / "data_persistence" / "brain_underutilized_catalog.json")
    if not p.is_file():
        return frozenset()
    try:
        raw = _u_json.loads(p.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return frozenset()
    if not isinstance(raw, Mapping):
        return frozenset()
    by_rd = raw.get("by_region_delay") if isinstance(raw.get("by_region_delay"), Mapping) else raw
    key = f"{reg_u}_D{int(delay)}"
    vals = by_rd.get(key) if isinstance(by_rd, Mapping) else None
    if not isinstance(vals, (list, tuple, set, frozenset)):
        return frozenset()
    return frozenset(str(x).strip().lower() for x in vals if str(x).strip())


def is_quota_free_underutilized_alpha(
    expression: str,
    cached_underutilized_fields: Any,
    *,
    require_nonempty_data_field: bool = True,
) -> bool:
    import re as _u_re
    expr = str(expression or "").strip()
    if not expr or not cached_underutilized_fields:
        return False
    underutil = frozenset(str(f).strip().lower() for f in cached_underutilized_fields if str(f).strip())
    if not underutil:
        return False
    cleaned = _u_re.sub(r'"[^"]*"|\'[^\']*\'', " ", expr)
    func_names = {m.group(1).lower() for m in _u_re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", cleaned)}
    kw_names = {m.group(1).lower() for m in _u_re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", cleaned)}
    assign_lhs = {m.group(1).lower() for m in _u_re.finditer(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", cleaned)}
    ignore_toks = func_names | kw_names | assign_lhs | {"true", "false", "nan", "none", "inf"}
    all_ids = {m.group(0).lower() for m in _u_re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned)}
    toks = all_ids - ignore_toks
    if not toks:
        return False
    if toks & UNDERUTILIZED_FORBIDDEN_PV_FIELDS:
        return False
    allowed = underutil | UNDERUTILIZED_ALLOWED_META_FIELDS
    if not toks.issubset(allowed):
        return False
    if require_nonempty_data_field and not (toks & underutil):
        return False
    return True


ACTIVE_POWER_POOL_THEMES: frozenset[tuple[str, int]] = (
    frozenset((r, 1) for r in GOLD_CONSULTANT_REGIONS if r not in JAN27_PP_EXCLUDED_REGIONS) | frozenset({("USA", 0)})
    if is_jan27_underutilized_pp_active()
    else frozenset()
)

LIVE_Q4_2026_PYRAMID_MULTIPLIERS: dict[tuple[str, int, str], float] = {
    ("USA", 1, "analyst"): 1.2, ("GLB", 1, "analyst"): 1.4, ("EUR", 1, "analyst"): 1.3, ("ASI", 1, "analyst"): 1.5,
    ("CHN", 1, "analyst"): 1.8, ("JPN", 1, "analyst"): 1.7, ("IND", 1, "analyst"): 1.4, ("DEU", 1, "analyst"): 1.8, ("GBR", 1, "analyst"): 1.6,
    ("ASI", 1, "broker"): 1.1, ("JPN", 1, "broker"): 1.2,
    ("USA", 1, "earnings"): 1.3, ("GLB", 1, "earnings"): 1.1, ("EUR", 1, "earnings"): 1.2, ("ASI", 1, "earnings"): 1.1,
    ("JPN", 1, "earnings"): 1.3, ("IND", 1, "earnings"): 1.1, ("DEU", 1, "earnings"): 1.5, ("GBR", 1, "earnings"): 1.3,
    ("USA", 1, "fundamental"): 1.1, ("GLB", 1, "fundamental"): 1.4, ("EUR", 1, "fundamental"): 1.1, ("ASI", 1, "fundamental"): 1.1,
    ("CHN", 1, "fundamental"): 1.8, ("JPN", 1, "fundamental"): 1.7, ("IND", 1, "fundamental"): 1.2, ("DEU", 1, "fundamental"): 1.8, ("GBR", 1, "fundamental"): 1.5,
    ("USA", 1, "imbalance"): 1.0, ("EUR", 1, "imbalance"): 1.0, ("ASI", 1, "imbalance"): 1.0, ("JPN", 1, "imbalance"): 1.0,
    ("IND", 1, "imbalance"): 1.0, ("DEU", 1, "imbalance"): 1.2, ("GBR", 1, "imbalance"): 1.0,
    ("USA", 1, "insiders"): 1.1, ("GLB", 1, "insiders"): 1.0, ("EUR", 1, "insiders"): 1.1, ("JPN", 1, "insiders"): 1.0,
    ("IND", 1, "insiders"): 1.1, ("DEU", 1, "insiders"): 1.6, ("GBR", 1, "insiders"): 1.4,
    ("USA", 1, "institutions"): 1.1, ("GLB", 1, "institutions"): 1.0, ("EUR", 1, "institutions"): 1.1, ("ASI", 1, "institutions"): 1.2,
    ("CHN", 1, "institutions"): 1.5, ("JPN", 1, "institutions"): 1.3, ("IND", 1, "institutions"): 1.0, ("DEU", 1, "institutions"): 1.6, ("GBR", 1, "institutions"): 1.4,
    ("USA", 1, "macro"): 1.1, ("GLB", 1, "macro"): 1.1, ("ASI", 1, "macro"): 1.0, ("CHN", 1, "macro"): 1.8,
    ("JPN", 1, "macro"): 1.1, ("IND", 1, "macro"): 1.0, ("DEU", 1, "macro"): 1.5, ("GBR", 1, "macro"): 1.3,
    ("USA", 1, "model"): 1.3, ("GLB", 1, "model"): 1.3, ("EUR", 1, "model"): 1.3, ("ASI", 1, "model"): 1.3,
    ("CHN", 1, "model"): 1.6, ("JPN", 1, "model"): 1.7, ("IND", 1, "model"): 1.2, ("DEU", 1, "model"): 1.8, ("GBR", 1, "model"): 1.5,
    ("USA", 1, "news"): 1.2, ("GLB", 1, "news"): 1.3, ("EUR", 1, "news"): 1.4, ("ASI", 1, "news"): 1.3,
    ("CHN", 1, "news"): 1.7, ("JPN", 1, "news"): 1.6, ("IND", 1, "news"): 1.3, ("DEU", 1, "news"): 1.8, ("GBR", 1, "news"): 1.6,
    ("USA", 1, "option"): 1.3, ("IND", 1, "option"): 1.2, ("DEU", 1, "option"): 1.7, ("GBR", 1, "option"): 1.5,
    ("USA", 1, "other"): 1.4, ("GLB", 1, "other"): 1.2, ("EUR", 1, "other"): 1.5, ("ASI", 1, "other"): 1.3,
    ("CHN", 1, "other"): 1.9, ("JPN", 1, "other"): 1.7, ("IND", 1, "other"): 1.3, ("DEU", 1, "other"): 1.8, ("GBR", 1, "other"): 1.5,
    ("USA", 1, "pv"): 1.1, ("GLB", 1, "pv"): 1.0, ("EUR", 1, "pv"): 1.1, ("ASI", 1, "pv"): 1.0,
    ("CHN", 1, "pv"): 1.5, ("JPN", 1, "pv"): 1.5, ("AMR", 1, "pv"): 1.4, ("IND", 1, "pv"): 1.1, ("DEU", 1, "pv"): 1.6, ("GBR", 1, "pv"): 1.4,
    ("USA", 1, "risk"): 1.1, ("GLB", 1, "risk"): 1.0, ("EUR", 1, "risk"): 1.0, ("ASI", 1, "risk"): 1.0,
    ("CHN", 1, "risk"): 1.6, ("JPN", 1, "risk"): 1.3, ("IND", 1, "risk"): 1.0, ("DEU", 1, "risk"): 1.5, ("GBR", 1, "risk"): 1.2,
    ("USA", 1, "sentiment"): 1.5, ("GLB", 1, "sentiment"): 1.3, ("EUR", 1, "sentiment"): 1.4, ("ASI", 1, "sentiment"): 1.4,
    ("CHN", 1, "sentiment"): 1.7, ("JPN", 1, "sentiment"): 1.6, ("AMR", 1, "sentiment"): 1.7, ("IND", 1, "sentiment"): 1.2, ("DEU", 1, "sentiment"): 1.8, ("GBR", 1, "sentiment"): 1.7,
    ("USA", 1, "shortinterest"): 1.1, ("ASI", 1, "shortinterest"): 1.3, ("CHN", 1, "shortinterest"): 1.3, ("JPN", 1, "shortinterest"): 1.4,
    ("IND", 1, "shortinterest"): 1.0, ("DEU", 1, "shortinterest"): 1.3, ("GBR", 1, "shortinterest"): 1.2,
    ("USA", 1, "socialmedia"): 1.1, ("GLB", 1, "socialmedia"): 1.1, ("EUR", 1, "socialmedia"): 1.2, ("ASI", 1, "socialmedia"): 1.2,
    ("CHN", 1, "socialmedia"): 1.1, ("JPN", 1, "socialmedia"): 1.2, ("DEU", 1, "socialmedia"): 1.5, ("GBR", 1, "socialmedia"): 1.3,
    ("USA", 0, "analyst"): 1.8, ("EUR", 0, "analyst"): 1.6, ("CHN", 0, "analyst"): 1.9, ("JPN", 0, "analyst"): 1.9, ("DEU", 0, "analyst"): 1.9, ("GBR", 0, "analyst"): 1.9,
    ("USA", 0, "earnings"): 1.4, ("EUR", 0, "earnings"): 1.4, ("DEU", 0, "earnings"): 1.8, ("GBR", 0, "earnings"): 1.7,
    ("USA", 0, "fundamental"): 1.5, ("EUR", 0, "fundamental"): 1.3, ("CHN", 0, "fundamental"): 1.9, ("JPN", 0, "fundamental"): 1.9, ("DEU", 0, "fundamental"): 1.9, ("GBR", 0, "fundamental"): 1.9,
    ("EUR", 0, "imbalance"): 1.0, ("JPN", 0, "imbalance"): 1.2, ("DEU", 0, "imbalance"): 1.7, ("GBR", 0, "imbalance"): 1.3,
    ("USA", 0, "insiders"): 1.5, ("EUR", 0, "insiders"): 1.4, ("DEU", 0, "insiders"): 1.9, ("GBR", 0, "insiders"): 1.8,
    ("USA", 0, "institutions"): 1.4, ("EUR", 0, "institutions"): 1.5, ("DEU", 0, "institutions"): 1.8, ("GBR", 0, "institutions"): 1.7,
    ("USA", 0, "model"): 1.6, ("EUR", 0, "model"): 1.6, ("CHN", 0, "model"): 1.8, ("JPN", 0, "model"): 1.9, ("DEU", 0, "model"): 1.9, ("GBR", 0, "model"): 1.6,
    ("USA", 0, "news"): 1.7, ("EUR", 0, "news"): 1.5, ("CHN", 0, "news"): 1.8, ("JPN", 0, "news"): 1.9, ("DEU", 0, "news"): 1.9, ("GBR", 0, "news"): 1.9,
    ("USA", 0, "option"): 1.7,
    ("USA", 0, "other"): 1.7, ("EUR", 0, "other"): 1.7, ("CHN", 0, "other"): 1.9, ("JPN", 0, "other"): 1.7, ("DEU", 0, "other"): 1.9, ("GBR", 0, "other"): 1.9,
    ("USA", 0, "pv"): 1.6, ("EUR", 0, "pv"): 1.4, ("CHN", 0, "pv"): 1.6, ("JPN", 0, "pv"): 1.8, ("AMR", 0, "pv"): 1.6, ("DEU", 0, "pv"): 1.8, ("GBR", 0, "pv"): 1.4,
    ("USA", 0, "risk"): 1.1, ("EUR", 0, "risk"): 1.2, ("JPN", 0, "risk"): 1.5, ("DEU", 0, "risk"): 1.8, ("GBR", 0, "risk"): 1.2,
    ("USA", 0, "sentiment"): 1.8, ("EUR", 0, "sentiment"): 1.6, ("CHN", 0, "sentiment"): 1.8, ("JPN", 0, "sentiment"): 1.9, ("AMR", 0, "sentiment"): 1.9, ("DEU", 0, "sentiment"): 1.9, ("GBR", 0, "sentiment"): 1.9,
    ("USA", 0, "shortinterest"): 1.5, ("CHN", 0, "shortinterest"): 1.2, ("JPN", 0, "shortinterest"): 1.8, ("DEU", 0, "shortinterest"): 1.8, ("GBR", 0, "shortinterest"): 1.1,
    ("USA", 0, "socialmedia"): 1.5, ("EUR", 0, "socialmedia"): 1.1, ("JPN", 0, "socialmedia"): 1.7, ("DEU", 0, "socialmedia"): 1.8, ("GBR", 0, "socialmedia"): 1.8,
}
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

    group_candidates = ("subindustry", "industry", "sector", "country", "market", "exchange", "currency")
    used_groups = [g for g in group_candidates if re.search(rf"\b{g}\b", expr_low)]

    raw_ops = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr)
    seen_ops: list[str] = []
    for op in raw_ops:
        op_l = op.lower()
        if op_l not in seen_ops:
            seen_ops.append(op_l)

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
        f"Idea: {idea_txt}\n\n"
        f"Rationale for data used: {data_txt}\n\n"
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
    pp_min_fit = 0.25 if delay_i == 0 else 0.50
    pp_ok = (
        bool(tag.get("power_pool_eligible"))
        and sh >= 1.0
        and fit >= pp_min_fit
        and (0.01 <= to <= 0.70)
        and pp_corr_ok
    )
    _active_pp = globals().get("ACTIVE_POWER_POOL_THEMES") or ()
    pp_theme_match = (reg_u not in JAN27_PP_EXCLUDED_REGIONS) and any(
        (
            isinstance(t, tuple) and len(t) == 2 and str(t[0] or "").upper() == reg_u and int(t[1]) == delay_i
        )
        or (
            isinstance(t, Mapping) and str(t.get("region") or "").upper() == reg_u and int(t.get("delay", 1)) == delay_i
        )
        for t in _active_pp
    )

    if reg_ok and pp_ok and pp_ac_safe:
        return {
            "track": "POWER_POOL_COMBINED",
            "submission_type": "POWER_POOL_COMBINED",
            "power_pool_scope": "COMBINED",
            "is_power_pool_verify": False,
            "pp_theme_match": pp_theme_match,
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
            "pp_theme_match": pp_theme_match,
            "tags": ["PowerPoolSelected"],
            "eligible": True,
            "reason": "Pure Power Pool alpha (Sharpe>=1.0, Fitness>=0.50, TO 1%-70%, <=8 ops, <=3 fields)",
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
def _is_valid_three_part_description(text: str) -> bool:
    t = str(text or "").strip()
    if len(t) < 120:
        return False
    return (
        "Idea:" in t
        and "Rationale for data used:" in t
        and "Rationale for operators used:" in t
    )


def _load_cached_alpha_description(db_path: str | Path | None, expr_hash: str) -> str | None:
    if not db_path:
        return None
    try:
        import sqlite3
        p = Path(db_path)
        if not p.exists():
            return None
        conn = sqlite3.connect(str(p), timeout=5.0)
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='alpha_description_cache' LIMIT 1"
            ).fetchone()
            if not has_tbl:
                return None
            row = conn.execute(
                "SELECT description FROM alpha_description_cache WHERE expr_hash = ? AND COALESCE(source, '') != 'deterministic_fallback'",
                (expr_hash,),
            ).fetchone()
            if row and _is_valid_three_part_description(row[0]):
                return str(row[0]).strip()
        finally:
            conn.close()
    except Exception:
        return None
    return None


def _save_cached_alpha_description(db_path: str | Path | None, expr_hash: str, description: str, source: str) -> None:
    if not db_path or not _is_valid_three_part_description(description):
        return
    try:
        import sqlite3
        from datetime import datetime, timedelta, timezone
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p), timeout=5.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS alpha_description_cache ("
                "expr_hash TEXT PRIMARY KEY, description TEXT NOT NULL, source TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO alpha_description_cache (expr_hash, description, source, updated_at) VALUES (?, ?, ?, ?)",
                (expr_hash, description.strip(), source, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        return


def generate_alpha_description_with_gemini_fallback(
    expression: str,
    *,
    region: str = "USA",
    delay: int = 1,
    category: str = "",
    track: str = "POWER_POOL_COMBINED",
    db_path: str | Path | None = None,
    timeout: float = 12.0,
) -> str:
    """P119: Generate high-quality 3-section BRAIN description via Gemini API (cached) with deterministic fallback."""
    import hashlib
    expr = str(expression or "").strip()
    if not expr:
        return build_formula_aware_description(expr, region=region, delay=delay, category=category, track=track)

    expr_hash = hashlib.sha256(f"{region}|{delay}|{expr}".encode("utf-8")).hexdigest()[:32]
    cached = _load_cached_alpha_description(db_path, expr_hash)
    if cached:
        return cached

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    use_gemini = os.getenv("BRAIN_USE_GEMINI_DESC", "true").strip().lower() not in ("0", "false", "no")
    if api_key and use_gemini:
        model = (os.getenv("BRAIN_GEMINI_DESC_MODEL") or "gemini-2.5-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        prompt = (
            "Write a concise, authentic English WorldQuant BRAIN Power Pool Alpha description "
            "for the following FastExpr formula. Output ONLY the exact three sections below "
            "(no markdown fences, no bullet points, total 250-650 characters, naming the exact "
            "data fields and operators used in the formula):\n\n"
            "Idea: <economic intuition and market inefficiency captured>\n\n"
            "Rationale for data used: <economic meaning of each data field and grouping field>\n\n"
            "Rationale for operators used: <functional role of each operator in the formula>\n\n"
            f"Region: {region}, Delay: {delay}, Track: {track}\n"
            f"Formula: {expr}"
        )
        try:
            import requests
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.35, "maxOutputTokens": 600, "thinkingConfig": {"thinkingBudget": 0}},
                },
                timeout=timeout,
            )
            if resp.status_code == 200:
                body = resp.json() if resp.content else {}
                cands = body.get("candidates") if isinstance(body, dict) else []
                if cands and isinstance(cands[0], dict):
                    parts = ((cands[0].get("content") or {}).get("parts") or [])
                    txt = "".join(str(pt.get("text") or "") for pt in parts if isinstance(pt, dict)).strip()
                    txt = txt.replace("```text", "").replace("```", "").strip()
                    if _is_valid_three_part_description(txt):
                        _save_cached_alpha_description(db_path, expr_hash, txt, f"gemini:{model}")
                        return txt
        except Exception as _desc_exc:
            _logger.debug("Gemini alpha description generation fallback: %s", _desc_exc)

    fallback = build_formula_aware_description(
        expr,
        region=region,
        delay=delay,
        category=category,
        track=track,
    )
    pass
    return fallback
P120_MAX_TRADE_MANDATORY_REGIONS: frozenset[str] = frozenset({"ASI", "JPN", "CHN", "HKG", "KOR", "TWN"})
P120_NO_NAIVE_SIGN_FLIP_REGIONS: frozenset[str] = frozenset({"KOR", "TWN"})
from worldquant_brain.shared_constants import CHN_D0_MIN_SHARPE as _SC_CHN_D0_MIN_SHARPE, OFFICIAL_D0_MIN_SHARPE as _SC_OFFICIAL_D0_MIN_SHARPE
P120_OFFICIAL_D0_MIN_SHARPE: float = _SC_OFFICIAL_D0_MIN_SHARPE
P574_CHN_D0_MIN_SHARPE: float = _SC_CHN_D0_MIN_SHARPE
P120_OFFICIAL_D0_MIN_FITNESS: float = 1.50
P120_TWN_MIN_MARGIN: float = 0.0010
P120_CAMPAIGN_DATASETS_BY_REGION: dict[str, tuple[str, ...]] = {
    "ASI": ("model109", "mdl109", "analyst14", "anl14", "model25", "mdl25", "other466", "oth466"),
    "TWN": ("other423", "oth423", "model25", "mdl25", "fundamental94"),
    "KOR": ("model26", "mdl26", "other176", "oth176", "risk72"),
    "HKG": ("model25", "mdl25", "other466", "oth466", "model31", "mdl31"),
    "GLB": ("model77", "mdl77", "risk62", "analyst69", "anl69"),
}


def is_kor_hkg_twn_campaign_active(now_utc: datetime | None = None) -> bool:
    """Verified live in v183: KOR/HKG/TWN D1 2X/3X theme runs 2026-12-07 to 2027-01-03."""
    from datetime import datetime, timedelta, timezone
    dt = now_utc or datetime.now(timezone.utc)
    start = datetime(2026, 12, 7, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2027, 1, 4, 5, 0, 0, tzinfo=timezone.utc)
    return start <= dt <= end


def get_effective_unlocked_regions() -> tuple[str, ...]:
    """Return all currently live-unlocked regions (13 during KOR/HKG/TWN campaign, 10 otherwise)."""
    _skip_amr = os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() not in ("0", "false", "no", "off")
    base = ("USA", "JPN", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN") if _skip_amr else ("USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN")
    if is_kor_hkg_twn_campaign_active():
        return base + ("KOR", "TWN", "HKG")
    return base


def sanitize_v183_regional_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """P356_USA_D0_FUNDAMENTAL_AND_RISK_NEUT: Enforce regional constraints and Survey risk-handled default neutralizations."""
    out = dict(settings or {})
    reg = str(out.get("region") or "USA").strip().upper()
    if reg in P120_MAX_TRADE_MANDATORY_REGIONS:
        out["maxTrade"] = "ON"
    if not out.get("neutralization"):
        if reg == "GLB":
            out["neutralization"] = "FAST"
        elif reg in ("EUR", "ASI"):
            out["neutralization"] = "CROWDING"
    if str(out.get("simulationMode") or "").strip().upper() == "FULL":
        out["testPeriod"] = "P0Y0M"
        out.pop("test_period", None)
    return out
P121_VALUE_FACTOR_REGION_WEIGHTS: dict[str, float] = {
    "ASI": 1.35,
    "USA": 1.25,
    "TWN": 1.22,
    "EUR": 1.15,
    "GLB": 1.12,
    "JPN": 1.05,
    "CHN": 1.05,
    "HKG": 1.05,
    "KOR": 1.02,
    "IND": 1.00,
    "GBR": 0.98,
    "DEU": 0.98,
    "AMR": 0.92,
}

P121_VALUE_FACTOR_DATASET_WEIGHTS: dict[str, float] = {
    "model": 1.30,
    "pv": 1.22,
    "analyst": 1.18,
    "fundamental": 1.18,
    "other": 1.12,
    "option": 1.08,
    "institutions": 1.04,
    "news": 1.04,
    "insiders": 1.04,
    "sentiment": 1.04,
    "macro": 0.98,
    "risk": 0.98,
    "shortinterest": 0.98,
    "socialmedia": 0.98,
    "earnings": 0.92,
    "imbalance": 0.88,
}

P121_ATOM_HIGH_YIELD_DATASETS: tuple[str, ...] = (
    "model109",
    "model77",
    "model139",
    "model138",
    "analyst16",
    "model110",
    "other176",
    "risk70",
)

P121_SINGLE_DATASET_MAX_SHARE: float = 0.20
P121_GLB_PREFERRED_NEUTRALIZATIONS: tuple[str, ...] = ("REVERSION_AND_MOMENTUM", "FAST", "COUNTRY")


def is_prod_corr_rescuable(max_prod_corr: float | None, count_in_070_080: int | None = None) -> bool:
    """v184 Prod-Corr rescue rule: worth rescuing if max_prod_corr < 0.80 and colliding count in [0.70, 0.80] <= 100."""
    if max_prod_corr is None:
        return True
    mc = abs(safe_float(max_prod_corr, 1.0))
    if mc < 0.70:
        return True
    if mc >= 0.80:
        return False
    if count_in_070_080 is None:
        return True
    return safe_int(count_in_070_080, 101) <= 100


def score_v186_value_factor_priority(
    record: Mapping[str, Any],
    *,
    current_dataset_share: float = 0.0,
) -> float:
    """v186 Value Factor (0.50 -> 0.99) composite priority score for daily submission selection."""
    sett = record.get("settings") if isinstance(record.get("settings"), Mapping) else {}
    reg = str(record.get("region") or sett.get("region") or "USA").strip().upper()
    cat = str(record.get("category") or record.get("dataset_category") or "other").strip().lower()
    sh = safe_float(record.get("sharpe"), 0.0)
    fit = safe_float(record.get("fitness"), 0.0)
    mg_raw = safe_float(record.get("margin"), 0.0)
    mg = mg_raw / 10000.0 if mg_raw > 0.5 else mg_raw

    reg_w = P121_VALUE_FACTOR_REGION_WEIGHTS.get(reg, 1.0)
    ds_w = P121_VALUE_FACTOR_DATASET_WEIGHTS.get(cat, 1.0)
    fit_bonus = 1.20 if fit >= 2.5 else (1.10 if fit >= 2.0 else (0.85 if fit < 1.0 else 1.0))
    margin_bonus = 1.12 if mg >= 0.0010 else 1.0
    cap_penalty = 0.65 if safe_float(current_dataset_share, 0.0) >= P121_SINGLE_DATASET_MAX_SHARE else 1.0
    return round(max(0.0, sh) * max(0.5, fit) * reg_w * ds_w * fit_bonus * margin_bonus * cap_penalty, 4)


def build_compact_superalpha_selection(alpha_names: Sequence[str], *, max_names: int = 63) -> str:
    """v186 SuperAlpha Selection Expression trick: max(name == 'A', ...) fits up to 63 alphas in 64-op cap."""
    clean = [str(n).strip() for n in alpha_names if str(n).strip()][: max(1, min(int(max_names), 63))]
    if not clean:
        return ""
    if len(clean) == 1:
        return f"name == '{clean[0]}'"
    clauses = ", ".join(f"name == '{n}'" for n in clean)
    return f"max({clauses})"
P123_RISK_HANDLED_2X_NEUTRALIZATIONS: dict[str, tuple[str, ...]] = {
    "USA": ("CROWDING", "SLOW_AND_FAST"),
    "EUR": ("CROWDING", "SLOW_AND_FAST"),
    "GLB": ("FAST", "CROWDING"),
    "ASI": ("CROWDING", "REVERSION_AND_MOMENTUM"),
}

P123_DECORR_NEUTRALIZATION_ORDER: tuple[str, ...] = (
    "SLOW_AND_FAST",
    "STATISTICAL",
    "SLOW",
    "CROWDING",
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
    ops = safe_int(operator_count, 4) if operator_count is not None else 4

    def _sig(x: float, c: float, k: float = 3.5) -> float:
        z = max(-30.0, min(30.0, -k * (x - c)))
        return 1.0 / (1.0 + math.exp(z))

    sh_score = 0.20 * _sig(sh, 0.8) + 0.30 * _sig(sh, 1.3) + 0.30 * _sig(sh, 2.0) + 0.20 * _sig(sh, 2.2)
    fit_score = 0.50 * _sig(fit, 1.0, k=3.0) + 0.50 * _sig(fit, 2.0, k=2.5)
    to_score = 1.0 - _sig(to, 0.25, k=10.0)
    parsimony = 1.05 if ops <= P123_PARSIMONY_IDEAL_OPS else (1.00 if ops <= P123_PARSIMONY_MAX_OPS else 0.90)
    raw = (0.50 * sh_score + 0.35 * fit_score + 0.15 * to_score) * parsimony
    return round(max(0.0, min(1.0, raw)), 4)

CAC_2026_CONFIG = {
    "name": "China Alpha Competition (CAC 2026)",
    "region": "CHN",
    "universe": "TOP2000U",
    "eligible_delays": (1, 0),
    "start_utc": "2026-12-07T13:00:00+00:00",
    "end_utc": "2027-01-04T04:59:59+00:00",
    "min_qualifying_alphas": 10,
    "target_diversified_alphas": 14,
    "pool_usd": 25000,
    "ranking_metric": "COMBINED_OS_AFTER_COST_SHARPE",
    "tiebreaker": "AVG_OS_FITNESS",
    "d1_target": {"min_sharpe": 1.58, "ranking_boost_sharpe": 2.08, "min_fitness": 1.00, "max_turnover": 0.35, "min_margin_bps": 5.0},
    "d0_target": {"min_sharpe": 3.49, "min_fitness": 1.50, "min_returns": 0.12, "max_turnover": 0.35, "min_margin_bps": 10.0},
    "priority_datasets_d1": (
        "model207", "model307", "china_funda_data", "china_stock_funda",
        "insider_feats", "price_signal_dl", "model37", "news_sentiment_enriched",
        "other315", "other370", "news38", "pv1", "fundamental6",
    ),
    "priority_datasets_d0": (
        "ai_equity_alpha", "insider_feats", "china_stock_funda", "model37",
        "china_funda_data", "news38", "news50", "pv173",
    ),
}


def is_cac_2026_active(now_utc: datetime | None = None) -> bool:
    """Return True during the official CAC 2026 submission window."""
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    start = datetime.fromisoformat(CAC_2026_CONFIG["start_utc"])
    end = datetime.fromisoformat(CAC_2026_CONFIG["end_utc"])
    return start <= dt <= end


def score_cac_2026_ac_priority(rec: Mapping[str, Any]) -> float:
    """Score a CHN candidate specifically for Combined OS After-Cost Sharpe + OS Fitness."""
    if not isinstance(rec, Mapping):
        return 0.0
    _cac_sett = rec.get("settings") if isinstance(rec.get("settings"), Mapping) else {}
    reg = str(rec.get("region") or _cac_sett.get("region") or "").strip().upper()
    if reg != "CHN":
        return 0.0
    delay = _resolve_delay(rec, default=1)
    if delay not in (0, 1):
        return 0.0
    sharpe = safe_float(rec.get("sharpe"), 0.0)
    fitness = safe_float(rec.get("fitness"), 0.0)
    to_raw = safe_float(rec.get("turnover"), 0.50) if rec.get("turnover") is not None else 0.50
    turnover = to_raw / 100.0 if 2.0 < to_raw <= 100.0 else to_raw
    if rec.get("margin_bps") is not None:
        margin_bps = safe_float(rec.get("margin_bps"), 0.0)
    else:
        m_raw = safe_float(rec.get("margin"), 0.0)
        margin_bps = m_raw * 10000.0 if abs(m_raw) < 0.5 else m_raw
    if rec.get("op_count") is not None:
        op_count = safe_int(rec.get("op_count"), 6)
    elif rec.get("expression"):
        op_count = count_expression_operators(str(rec.get("expression") or ""), exclude_backfill=True)
    else:
        op_count = 6

    if delay == 0 and (sharpe < _SC_CHN_D0_MIN_SHARPE or fitness < 1.50):
        return 0.0
    if delay == 1 and (sharpe < 1.58 or fitness < 1.00):
        return 0.0

    to_mult = 1.25 if turnover <= 0.15 else (1.10 if turnover <= 0.25 else (0.85 if turnover <= 0.35 else 0.55))
    margin_mult = 1.20 if margin_bps >= 15.0 else (1.08 if margin_bps >= 10.0 else (0.90 if margin_bps >= 5.0 else 0.60))
    simplicity_mult = 1.12 if op_count <= 5 else (1.0 if op_count <= 8 else 0.85)
    return round(sharpe * max(0.5, fitness) * to_mult * margin_mult * simplicity_mult, 4)

P127_V205_V213_RULES = {
    'CHN_D0_MIN_SHARPE': _SC_CHN_D0_MIN_SHARPE,
    'CHN_D0_MIN_FITNESS': 1.50,
    'CHN_D0_MIN_RETURNS': 0.12,
    'EUR_D1_SUBUNIVERSE_SHARPE_RATIO': 0.52,
    'FITNESS_TURNOVER_FLOOR': 0.125,
    'MIN_COVERAGE_RATIO': 0.75,
    'GLB_LOW_CROWDING_DATASETS': ('tech_chart_model', 'predictive_starmine', 'model135', 'analyst_consensus'),
    'OTHER_CATEGORY_SIGNAL_FIELDS': ('oth384_presentation_posnum', 'oth384_presentation_negnum', 'oth17_fmdscore1', 'oth17_fmdscore2', 'oth17_fmdscore3'),
}

P129_V214_V228_RULES = {
    'POOL_ORTHOGONAL_MIN_SHARPE': 1.58,
    'POWER_POOL_VOL_RETURN_EXPONENT': 0.80,
    'PREFER_CROWDING_NEUT_FOR_ORTHOGONAL': True,
    'AVOID_RAW_MODEL_SCORE_FOR_ORTHOGONAL': True,
}


D0_IS_LADDER_MIN_SHARPE: dict[int, float] = {5: 3.96, 6: 3.64, 7: 3.33, 8: 3.17, 9: 2.85, 10: 2.69}
D0_VS_D1_SHARPE_MULTIPLIER: float = 1.10
POWER_POOL_MIN_TAGGED_PER_THEME: int = 5
POWER_POOL_REGIONAL_SCOPES: dict[str, tuple[str, ...]] = {
    "USA": ("USA",),
    "EUR": ("EUR",),
    "ASI": ("ASI",),
    "GLB": ("GLB",),
    "OTHER": ("JPN", "CHN", "HKG", "TWN", "KOR", "AMR", "IND"),
}

