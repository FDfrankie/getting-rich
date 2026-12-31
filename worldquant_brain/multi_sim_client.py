"""WorldQuant BRAIN Multi-Simulation & Dataset Field Discovery Client.

Supports batching 2-10 REGULAR alpha expressions into a single POST /simulations
Multi-Simulation request, polling the parent batch until COMPLETE, fetching all
child alpha metrics & IS-checks, and querying /data-fields for non-PV screening.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

_AUTH_LOCK = threading.Lock()
_LAST_AUTH_FAIL_TS = 0.0
_AUTH_FAIL_COOLDOWN_SEC = 30.0
_AUTH_REFRESH_REUSE_SEC = 5.0


def _carry_afv2_metadata(dst: dict[str, Any], src: Mapping[str, Any]) -> dict[str, Any]:
    """Propagate AlphaFactoryV2 & AI-tuned pool routing metadata across multi-sim results."""
    for key in (
        "archetype",
        "_primary_field",
        "source_quick_alpha_id",
        "_afv2_queue_type",
        "_afv2_sim_hash",
        "_afv2_managed",
        "ai_tuned_hash",
        "ai_tuned_batch_id",
        "parent_alpha_id",
        "track_hint",
        "tuning_rationale",
        "source",
    ):
        if key in src:
            dst[key] = src[key]
    return dst


def _is_rate_limit_error(text: str) -> bool:
    low = (text or "").lower()
    return "429" in low or "too many requests" in low or "rate limit" in low


def _is_auth_rate_or_captcha_error(text: str) -> bool:
    """True ONLY for genuine auth/CAPTCHA blocks (never plain /simulations 429 rate limits)."""
    low = (text or "").lower()
    return "captcha" in low or "authentication" in low or "unauthorized" in low


_LAST_AUTH_FAIL_WALL_TS: float = 0.0


_AUTH_TLS = threading.local()


def _ensure_authenticated(
    client: Any,
    *,
    force_refresh: bool = False,
    caller_ts: float | None = None,
    min_ok_gen: int | None = None,
) -> bool:
    """Serialize authentication/refresh under _AUTH_LOCK with a 30s failure cooldown."""
    global _LAST_AUTH_FAIL_TS, _LAST_AUTH_FAIL_WALL_TS
    _tls_gen = getattr(_AUTH_TLS, "min_ok_gen", None)
    _req_gen = (
        int(min_ok_gen)
        if min_ok_gen is not None
        else (
            int(_tls_gen)
            if _tls_gen is not None
            else (int(getattr(client, "_multi_sim_auth_ok_gen", 0) or 0) if caller_ts is not None else None)
        )
    )
    with _AUTH_LOCK:
        now = time.monotonic()
        _cur_gen = int(getattr(client, "_multi_sim_auth_ok_gen", 0) or 0)
        if force_refresh and getattr(client, "is_authenticated", False) and _req_gen is not None and _cur_gen > _req_gen:
            return True
        fail_ts = max(
            float(getattr(client, "_multi_sim_last_auth_fail_ts", 0.0) or 0.0),
            float(_LAST_AUTH_FAIL_TS or 0.0),
        )
        if fail_ts > 0.0 and (now - fail_ts) < _AUTH_FAIL_COOLDOWN_SEC:
            _ck_newer = False
            try:
                _ck_fn = getattr(client, "_effective_cookie_file", None)
                _ck_p = Path(_ck_fn()) if callable(_ck_fn) and _ck_fn() else Path(os.getenv("BRAIN_SESSION_COOKIES_PATH", r"C:\quant_envs\state\brain_session_cookies.json"))
                if _ck_p.is_file() and _LAST_AUTH_FAIL_WALL_TS > 0.0 and float(_ck_p.stat().st_mtime) > _LAST_AUTH_FAIL_WALL_TS:
                    _ck_newer = True
            except Exception as _ck_exc:
                logger.debug("worldquant_brain/multi_sim_client.py:cookie mtime check skipped: %s", _ck_exc)
            if getattr(client, "is_authenticated", False) or _ck_newer:
                _LAST_AUTH_FAIL_TS = 0.0
                _LAST_AUTH_FAIL_WALL_TS = 0.0
                try:
                    setattr(client, "_multi_sim_last_auth_fail_ts", 0.0)
                except Exception as _clr_exc:
                    logger.debug("worldquant_brain/multi_sim_client.py:fail_ts clear skipped: %s", _clr_exc)
            else:
                return False

        if getattr(client, "is_authenticated", False):
            if not force_refresh:
                return True

        if force_refresh:
            _sess = getattr(client, "session", None)
            _base_u = str(getattr(client, "BASE_URL", "https://api.worldquantbrain.com") or "https://api.worldquantbrain.com").rstrip("/")
            _still_alive = False
            if _sess is not None and hasattr(_sess, "get"):
                try:
                    _pr = _sess.get(f"{_base_u}/users/self", timeout=10.0)
                    if int(getattr(_pr, "status_code", 0) or 0) == 200:
                        _still_alive = True
                except Exception as _pr_exc:
                    logger.debug("401 pre-clear /users/self probe skipped: %s", _pr_exc)
                if not _still_alive and hasattr(client, "_load_persisted_cookies"):
                    try:
                        client._load_persisted_cookies()
                        _pr2 = _sess.get(f"{_base_u}/users/self", timeout=10.0)
                        if int(getattr(_pr2, "status_code", 0) or 0) == 200:
                            _still_alive = True
                    except Exception as _pr2_exc:
                        logger.debug("401 disk-cookie /users/self probe skipped: %s", _pr2_exc)
            if _still_alive:
                client.authenticated = True
                now_alive = time.monotonic()
                _LAST_AUTH_FAIL_TS = 0.0
                _LAST_AUTH_FAIL_WALL_TS = 0.0
                try:
                    setattr(client, "_multi_sim_last_auth_fail_ts", 0.0)
                    setattr(client, "_multi_sim_last_auth_ok_ts", now_alive)
                except Exception as _silent_exc:
                    logger.debug("worldquant_brain/multi_sim_client.py:alive flag skipped: %s", _silent_exc)
                return True
            client.authenticated = False
        try:
            ok = bool(client.authenticate())
        except Exception as _auth_exc:
            if getattr(_auth_exc, "reason", "") == "LOCAL_SIGNIN_COOLDOWN" or "LOCAL_SIGNIN_COOLDOWN" in str(_auth_exc).upper():
                _LAST_AUTH_FAIL_TS = time.monotonic()
                _LAST_AUTH_FAIL_WALL_TS = time.time()
                try:
                    setattr(client, "last_auth_error", str(_auth_exc)[:240])
                    setattr(client, "_multi_sim_last_auth_fail_ts", _LAST_AUTH_FAIL_TS)
                except Exception as _silent_exc:
                    logger.debug("worldquant_brain/multi_sim_client.py:cooldown flag skipped: %s", _silent_exc)
                return False
            raise
        now_after = time.monotonic()
        if ok:
            _LAST_AUTH_FAIL_TS = 0.0
            _LAST_AUTH_FAIL_WALL_TS = 0.0
            try:
                setattr(client, "_multi_sim_last_auth_fail_ts", 0.0)
                setattr(client, "_multi_sim_last_auth_ok_ts", now_after)
                setattr(client, "_multi_sim_auth_ok_gen", int(getattr(client, "_multi_sim_auth_ok_gen", 0) or 0) + 1)
            except Exception as _silent_exc:
                logger.debug("worldquant_brain/multi_sim_client.py:L50 suppressed exception: %s", _silent_exc)
            return True

        _LAST_AUTH_FAIL_TS = now_after
        _LAST_AUTH_FAIL_WALL_TS = time.time()
        try:
            setattr(client, "_multi_sim_last_auth_fail_ts", now_after)
        except Exception as _silent_exc:
            logger.debug("worldquant_brain/multi_sim_client.py:L57 suppressed exception: %s", _silent_exc)
        return False

DEFAULT_SIM_SETTINGS: dict[str, Any] = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "decay": 4,
    "neutralization": "SUBINDUSTRY",
    "truncation": 0.08,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
    "language": "FASTEXPR",
    "visualization": False,
}

CURATED_DATASET_FIELDS: dict[str, tuple[str, ...]] = {
    "univ1": (
        "topsp500",
        "top200",
        "top500",
        "top1000",
        "top2000",
        "top3000",
    ),
    "model16": (
        "analyst_revision_rank_derivative",
        "cashflow_efficiency_rank_derivative",
        "composite_factor_score_derivative",
        "earnings_certainty_rank_derivative",
        "fscore_bfl_growth",
        "fscore_bfl_momentum",
        "fscore_bfl_profitability",
        "fscore_bfl_quality",
        "fscore_bfl_value",
        "fscore_bfl_surface",
        "fscore_bfl_total",
    ),
    "model51": (
        "beta_last_30_days_spy",
        "beta_last_60_days_spy",
        "beta_last_90_days_spy",
        "beta_last_360_days_spy",
        "correlation_last_30_days_spy",
        "correlation_last_60_days_spy",
        "correlation_last_90_days_spy",
        "correlation_last_360_days_spy",
        "systematic_risk_last_30_days",
        "systematic_risk_last_60_days",
        "systematic_risk_last_90_days",
        "unsystematic_risk_last_30_days",
        "unsystematic_risk_last_90_days",
        "unsystematic_risk_last_360_days",
    ),
    "socialmedia8": (
        "snt_social_value",
        "snt_social_value_fast_d1",
        "snt_social_volume",
        "snt_social_volume_fast_d1",
    ),
    "socialmedia12": (
        "scl12_buzz",
        "scl12_buzz_fast_d1",
        "scl12_sentiment",
        "scl12_sentiment_fast_d1",
        "snt_buzz",
        "snt_buzz_bfl",
        "snt_buzz_ret",
        "VEC:scl12_sentvec",
        "VEC:scl12_buzzvec",
        "VEC:scl12_alltype_sentvec",
    ),
    "option8": (
        "historical_volatility_10",
        "historical_volatility_20",
        "historical_volatility_30",
        "historical_volatility_60",
        "historical_volatility_90",
        "historical_volatility_120",
        "historical_volatility_180",
        "implied_volatility_call_10",
        "implied_volatility_call_20",
        "implied_volatility_call_120",
        "implied_volatility_call_180",
        "implied_volatility_call_1080",
    ),
    "option9": (
        "pcr_oi_10",
        "pcr_oi_30",
        "pcr_oi_60",
        "pcr_oi_90",
        "pcr_oi_180",
        "pcr_oi_360",
        "pcr_oi_all",
        "call_breakeven_10",
        "call_breakeven_20",
        "call_breakeven_30",
        "call_breakeven_60",
        "call_breakeven_90",
        "put_breakeven_10",
    ),
    "pv13": (
        "pv13_custretsig_retsig",
        "pv13_com_page_rank",
        "pv13_com_rk_au",
        "primary_sector_focused_company_count",
    ),
    "news12": (
        "news_max_up_ret",
        "news_tot_ticks",
        "news_atr14",
        "news_pe_ratio",
        "news_mins_20_pct_dn",
        "VEC:after_hours_vwap_2",
        "VEC:after_session_vwap",
        "VEC:actual_earnings_per_share_value",
        "VEC:nws12_prez_4l",
        "VEC:nws12_afterhsz_sl",
    ),
    "news18": (
        "VEC:composite_sentiment_score_2",
        "VEC:corporate_action_sentiment",
        "VEC:earnings_evaluation_sentiment",
        "VEC:equity_sentiment_score",
        "VEC:event_novelty_score_2",
        "VEC:event_sentiment_score",
        "VEC:nws18_ghc_lna",
        "VEC:nws18_nip",
        "nws18_acb",
        "nws18_bam",
        "nws18_bee",
        "nws18_ber",
        "rp_css_earnings",
        "rp_ess_earnings",
        "rp_css_ratings",
        "rp_ess_ratings",
    ),
    "model77": (
        "time_weighted_cash_flow_to_price",
        "standardized_unexpected_earnings_2",
        "corporate_governance_score",
        "board_structure_governance_score",
        "board_functionality_score",
        "customer_product_responsibility_score",
    ),
    "model110": (
        "mdl110_alternative",
        "mdl110_analyst_sentiment",
        "mdl110_growth",
        "mdl110_price_momentum_reversal",
        "mdl110_quality",
        "mdl110_score",
        "mdl110_tree",
        "mdl110_value",
    ),
    "shortinterest2": (
        "short_interest",
        "short_interest_ratio",
        "days_to_cover",
        "short_fee_rate",
        "util_rate",
    ),
    "shortinterest3": (
        "available_market_value_usd",
        "available_share_count",
        "average_loan_duration_days",
        "borrow_activity_score",
        "loan_rate_volatility",
        "loan_utilization_ratio",
    ),
    "other455": (
        "oth455_relation_n2v_p10_q200_w1_kmeans_cluster_10",
        "oth455_relation_n2v_p10_q200_w1_kmeans_cluster_20",
        "oth455_relation_n2v_p10_q200_w1_pca_fact1_cluster_10",
        "oth455_relation_n2v_p10_q200_w1_pca_fact1_value",
    ),
    "analyst4": (
        "est_eps",
        "actual_eps_value_quarterly",
        "actual_sales_value_quarterly",
        "actual_sales_value_annual",
        "anl4_adjusted_netincome_ft",
        "adj_net_income_avg",
        "anl4_qf_az_eps_number",
        "anl4_ebit_value",
        "anl4_ebitda_value",
        "VEC:anl4_ads1detailafv110_estvalue",
        "VEC:anl4_ads1detailafv110_prewval",
    ),
    "fundamental6": (
        "assets",
        "assets_curr",
        "capex",
        "cash",
        "cash_st",
        "cashflow",
        "cashflow_op",
        "cogs",
        "current_ratio",
        "ebitda",
        "equity",
        "inventory_turnover",
        "debt",
        "debt_lt",
        "debt_st",
    ),
    "fundamental2": (
        "common_stock_shares_outstanding_count",
        "allocated_sbp_expense_total",
        "net_deferred_tax_assets_liabilities_2",
        "common_shares_outstanding_total",
        "income_tax_expense_total_3",
        "deferred_tax_liabilities_total_4",
        "unrecognized_compensation_cost_nonvested_awards",
        "deferred_tax_assets_net_value",
        "fn_accum_oth_income_loss_net_of_tax_a",
        "fn_comp_not_rec_a",
        "fn_op_lease_rent_exp_a",
        "fn_eff_income_tax_rate_continuing_operations_a",
    ),
}


BRONZE_ALLOWED_NEUTRALIZATIONS: frozenset[str] = frozenset({
    "NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY",
})
CONSULTANT_ONLY_NEUTRALIZATIONS: frozenset[str] = frozenset({
    "SLOW", "FAST", "SLOW_AND_FAST", "CROWDING", "STATISTICAL", "REVERSION_AND_MOMENTUM",
})
DEPRECATED_DATA_FIELDS: frozenset[str] = frozenset({
    "opt6_nexterntod", "opt6_lasterntod",
})
BRONZE_UNLOCKED_OPERATORS: frozenset[str] = frozenset({
    "abs", "add", "densify", "divide", "inverse", "log", "max", "min", "multiply",
    "power", "reverse", "sign", "signed_power", "sqrt", "subtract",
    "and", "if_else", "is_nan", "not", "or",
    "days_from_last_change", "hump", "kth_element", "last_diff_value",
    "ts_arg_max", "ts_arg_min", "ts_av_diff", "ts_backfill", "ts_corr",
    "ts_count_nans", "ts_covariance", "ts_decay_linear", "ts_delay", "ts_delta",
    "ts_mean", "ts_product", "ts_quantile", "ts_rank", "ts_regression",
    "ts_scale", "ts_std_dev", "ts_step", "ts_sum", "ts_zscore",
    "normalize", "quantile", "rank", "scale", "winsorize", "zscore",
    "vec_avg", "vec_sum",
    "bucket", "trade_when",
    "group_backfill", "group_mean", "group_neutralize", "group_rank", "group_scale", "group_zscore",
})
DATASET_NEUTRALIZATION_DEFAULTS: dict[str, str] = {
    "fundamental": "INDUSTRY",
    "analyst": "INDUSTRY",
    "earnings": "INDUSTRY",
    "short": "INDUSTRY",
    "option": "SECTOR",
    "pv": "MARKET",
    "news": "SUBINDUSTRY",
    "social": "INDUSTRY",
    "sentiment": "SUBINDUSTRY",
    "model": "INDUSTRY",
    "institution": "SECTOR",
    "univ": "SUBINDUSTRY",
}
_FASTEXPR_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def is_consultant_mode() -> bool:
    return os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in {"1", "true", "yes"}


def default_neutralization_for_dataset(dataset_id: str = "") -> str:
    ds = (dataset_id or "").strip().lower()
    for prefix, neut in DATASET_NEUTRALIZATION_DEFAULTS.items():
        if prefix in ds:
            return neut
    return "SUBINDUSTRY"

DATASET_SIM_PROFILES: dict[str, dict[str, Any]] = {
    "fundamental": {"neutralization": "SUBINDUSTRY", "decay": 0, "nanHandling": "ON", "truncation": 0.08},
    "analyst": {"neutralization": "SUBINDUSTRY", "decay": 2, "nanHandling": "ON", "truncation": 0.08},
    "earnings": {"neutralization": "INDUSTRY", "decay": 2, "nanHandling": "ON", "truncation": 0.08},
    "option": {"neutralization": "INDUSTRY", "decay": 6, "nanHandling": "ON", "truncation": 0.08},
    "model": {"neutralization": "INDUSTRY", "decay": 4, "nanHandling": "ON", "truncation": 0.08},
    "news": {"neutralization": "SUBINDUSTRY", "decay": 4, "nanHandling": "ON", "truncation": 0.08},
    "social": {"neutralization": "INDUSTRY", "decay": 4, "nanHandling": "ON", "truncation": 0.08},
    "sentiment": {"neutralization": "SUBINDUSTRY", "decay": 4, "nanHandling": "ON", "truncation": 0.08},
    "short": {"neutralization": "INDUSTRY", "decay": 4, "nanHandling": "ON", "truncation": 0.08},
    "pv13": {"neutralization": "SUBINDUSTRY", "decay": 4, "nanHandling": "ON", "truncation": 0.08},
    "pv": {"neutralization": "INDUSTRY", "decay": 12, "nanHandling": "OFF", "truncation": 0.08},
}


def default_sim_profile_for_dataset(dataset_id: str = "") -> dict[str, Any]:
    """Return empirical USA TOP3000 D1 settings (neutralization, decay, nanHandling, truncation) for dataset."""
    ds = (dataset_id or "").strip().lower()
    if "pv13" in ds:
        return dict(DATASET_SIM_PROFILES["pv13"])
    for prefix, prof in DATASET_SIM_PROFILES.items():
        if prefix == "pv13":
            continue
        if prefix in ds:
            return dict(prof)
    return {"neutralization": default_neutralization_for_dataset(ds), "decay": 4, "nanHandling": "ON", "truncation": 0.08}


def min_decay_for_expression(expression: str, dataset_id: str = "") -> int:
    """P42 (FE12): Compute empirical minimum decay floor to prevent >90% turnover blowups."""
    expr_l = str(expression or "").lower()
    ds_l = str(dataset_id or "").strip().lower()
    has_internal_damper = ("ts_decay_linear(" in expr_l) or ("hump(" in expr_l) or ("trade_when(" in expr_l)
    floor = 0
    if "option" in ds_l or any(tok in expr_l for tok in ("parkinson_volatility", "call_breakeven", "put_breakeven", "implied_volatility", "historical_volatility")):
        floor = max(floor, 4 if has_internal_damper else 6)
    if re.search(r"\bts_delta\s*\([^()]*,\s*[1-5]\s*\)", expr_l) and not has_internal_damper:
        floor = max(floor, 6)
    return floor


def sanitize_sim_settings(settings: Mapping[str, Any] | None = None, *, dataset_id: str = "") -> dict[str, Any]:
    """Ensure simulation settings apply dataset-calibrated defaults, Consultant regional rules, and Bronze-safe neutralizations."""
    merged = dict(DEFAULT_SIM_SETTINGS)
    if dataset_id:
        merged.update(default_sim_profile_for_dataset(dataset_id))
    if settings:
        merged.update(dict(settings))
    cons = is_consultant_mode()
    try:
        from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
        merged = sanitize_regional_sim_settings(merged, consultant_mode=cons)
    except Exception as exc:
        logger.debug("Regional sim settings sanitization fallback used: %s", exc)
        _reg_fb = str(merged.get("region") or "USA").strip().upper()
        _neut_fb = str(merged.get("neutralization") or "SUBINDUSTRY").strip().upper()
        if _neut_fb == "RAM":
            _neut_fb = "REVERSION_AND_MOMENTUM"
        if _reg_fb == "CHN" and _neut_fb in ("COUNTRY", "STATISTICAL"):
            _neut_fb = "SUBINDUSTRY"
        merged["neutralization"] = _neut_fb
        if _reg_fb in ("JPN", "ASI", "CHN", "KOR", "TWN", "HKG"):
            merged["maxTrade"] = "ON"
    neut = str(merged.get("neutralization") or "SUBINDUSTRY").strip().upper()
    if neut == "RAM":
        neut = "REVERSION_AND_MOMENTUM" 
    if not cons and neut not in BRONZE_ALLOWED_NEUTRALIZATIONS:
        fallback = default_neutralization_for_dataset(dataset_id)
        logger.debug("Mapping unavailable neutralization %s -> %s (Bronze mode)", neut, fallback)
        merged["neutralization"] = fallback
    else:
        merged["neutralization"] = neut
    _legacy_tp = merged.pop("test_period", None)
    if str(merged.get("simulationMode") or "").strip().upper() == "FULL":
        merged["testPeriod"] = "P0Y0M"
    elif _legacy_tp and not merged.get("testPeriod"):
        merged["testPeriod"] = str(_legacy_tp).strip()
    return merged


def find_locked_bronze_operators(expression: str) -> list[str]:
    """Return sorted list of function-call operators in expression not unlocked on Bronze accounts."""
    if is_consultant_mode():
        return []
    calls = _FASTEXPR_CALL_RE.findall(str(expression or ""))
    return sorted({c for c in calls if c.lower() not in BRONZE_UNLOCKED_OPERATORS})


_POWER_POOL_EXCLUDED_GROUPS: frozenset[str] = frozenset({
    "currency", "country", "exchange", "sector", "industry", "subindustry", "market",
    "split", "adjfactor", "pv13_1l_scibr", "pv13_h2_sector", "pv13_h_f1_sector",
})
_POWER_POOL_KWARGS: frozenset[str] = frozenset({
    "std", "hump", "driver", "range", "lag", "rettype", "k", "ignore", "dense", "true", "false", "nan",
    "lambda_min", "lambda_max", "target_tvr", "constant", "filter", "limit", "threshold", "weight", "rate", "sigma",
})
_ASSIGN_LHS_RE = re.compile(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")


def check_power_pool_eligibility(expression: str) -> dict[str, Any]:
    """Official BRAIN Power Pool structural check: <= 8 operators (excl. backfill) and <= 3 unique data fields."""
    expr = str(expression or "")
    calls = [c.lower() for c in _FASTEXPR_CALL_RE.findall(expr)]
    counted_ops = [c for c in calls if c not in {"ts_backfill", "group_backfill"}]
    op_set = set(calls)
    local_vars = {v.lower() for v in _ASSIGN_LHS_RE.findall(expr)}
    all_idents = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr)
    unique_fields = sorted({
        tok for tok in all_idents
        if tok.lower() not in op_set
        and tok.lower() not in local_vars
        and tok.lower() not in _POWER_POOL_EXCLUDED_GROUPS
        and tok.lower() not in _POWER_POOL_KWARGS
    })
    return {
        "eligible": len(counted_ops) <= 8 and len(unique_fields) <= 3,
        "operator_count": len(counted_ops),
        "unique_field_count": len(unique_fields),
        "unique_fields": unique_fields,
    }


_UNIVERSE_FLAG_BACKFILL_RE = re.compile(r"ts_backfill\(\s*(top\d+|topsp500)\s*,\s*[^()]*\)", re.IGNORECASE)
_SCI_EPS_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)[eE]([+-]?\d+)(?![A-Za-z0-9_])")


def _sci_to_decimal(m: re.Match[str]) -> str:
    try:
        exp = int(m.group(2))
        if abs(exp) > 12:
            return m.group(0)
        val = float(m.group(0))
        if not math.isfinite(val):
            return m.group(0)
        s = f"{val:.12f}".rstrip("0").rstrip(".")
        return s or "0"
    except (TypeError, ValueError):
        return m.group(0)


def strip_universe_flag_backfill(expression: str) -> str:
    """Normalize FastExpr: unwrap univ1 ts_backfill flags and expand 1e-N scientific literals to decimals."""
    out = _UNIVERSE_FLAG_BACKFILL_RE.sub(r"\1", str(expression))
    return _SCI_EPS_RE.sub(_sci_to_decimal, out)


def build_sim_payload(
    expression: str,
    settings: Mapping[str, Any] | None = None,
    *,
    dataset_id: str = "",
) -> dict[str, Any]:
    merged = sanitize_sim_settings(settings, dataset_id=dataset_id)
    return {
        "type": "REGULAR",
        "settings": merged,
        "regular": strip_universe_flag_backfill(str(expression).strip()),
    }


def _safe_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _extract_alpha_metrics(alpha_data: Mapping[str, Any]) -> dict[str, Any]:
    is_blk = alpha_data.get("is") if isinstance(alpha_data.get("is"), Mapping) else alpha_data
    checks = is_blk.get("checks") if isinstance(is_blk, Mapping) else None
    failed_checks: list[str] = []
    if isinstance(checks, list):
        for chk in checks:
            if isinstance(chk, Mapping):
                res = str(chk.get("result") or "").upper()
                if res in ("FAIL", "FAILED", "ERROR"):
                    failed_checks.append(str(chk.get("name") or chk.get("message") or "CHECK_FAILED"))
    sharpe = is_blk.get("sharpe") if isinstance(is_blk, Mapping) else None
    fitness = is_blk.get("fitness") if isinstance(is_blk, Mapping) else None
    turnover = is_blk.get("turnover") if isinstance(is_blk, Mapping) else None
    margin = is_blk.get("margin") if isinstance(is_blk, Mapping) else None
    returns = is_blk.get("returns") if isinstance(is_blk, Mapping) else None
    drawdown = is_blk.get("drawdown") if isinstance(is_blk, Mapping) else None
    ic_blk = is_blk.get("investabilityConstrained") if isinstance(is_blk, Mapping) else None
    ic_sharpe = ic_blk.get("sharpe") if isinstance(ic_blk, Mapping) else None
    ic_fitness = ic_blk.get("fitness") if isinstance(ic_blk, Mapping) else None
    ic_turnover = ic_blk.get("turnover") if isinstance(ic_blk, Mapping) else None
    ic_margin = ic_blk.get("margin") if isinstance(ic_blk, Mapping) else None
    return {
        "sharpe": _safe_finite_float(sharpe),
        "fitness": _safe_finite_float(fitness),
        "turnover": _safe_finite_float(turnover),
        "margin": _safe_finite_float(margin),
        "returns": _safe_finite_float(returns),
        "drawdown": _safe_finite_float(drawdown),
        "ic_sharpe": _safe_finite_float(ic_sharpe),
        "ic_fitness": _safe_finite_float(ic_fitness),
        "ic_turnover": _safe_finite_float(ic_turnover),
        "ic_margin": _safe_finite_float(ic_margin),
        "checks_passed": bool(isinstance(checks, list) and len(checks) > 0 and len(failed_checks) == 0),
        "failed_checks": failed_checks,
    }


def _request_with_retry(
    client: Any,
    method: str,
    url: str,
    *,
    json_body: Any = None,
    params: Mapping[str, Any] | None = None,
    max_retries: int = 4,
    retry_on_429: bool = True,
    max_sleep_sec: float = 60.0,
) -> Any:
    timeout = float(getattr(client, "timeout", 30.0) or 30.0)
    resp = None
    _raw_cap = _safe_finite_float(max_sleep_sec)
    _sleep_cap = max(1.0, _raw_cap if _raw_cap is not None else 60.0)
    try:
        import requests as _req_mod
        _net_excs: tuple[type[BaseException], ...] = (OSError, TimeoutError, _req_mod.RequestException)
    except Exception:
        _net_excs = (OSError, TimeoutError)
    refreshed_401 = False
    attempt = 0
    while True:
        _pre_req_gen = int(getattr(client, "_multi_sim_auth_ok_gen", 0) or 0)
        try:
            resp = client.session.request(method, url, json=json_body, params=params, timeout=timeout)
        except _net_excs:
            if attempt < max_retries:
                time.sleep(min(1.0 * (2**attempt), min(15.0, _sleep_cap)))
                attempt += 1
                continue
            raise
        code = int(getattr(resp, "status_code", 0) or 0)
        if code == 401 and not refreshed_401:
            refreshed_401 = True
            _AUTH_TLS.min_ok_gen = _pre_req_gen
            try:
                _reauth_ok = _ensure_authenticated(client, force_refresh=True)
            finally:
                _AUTH_TLS.min_ok_gen = None
            if _reauth_ok:
                continue
            return resp
        if code == 403:
            return resp
        if code == 429:
            resp_text = str(getattr(resp, "text", "") or "")
            raw_ra = resp.headers.get("Retry-After")
            parsed_ra = _safe_finite_float(raw_ra)
            retry_after = parsed_ra if (parsed_ra is not None and parsed_ra > 0.0) else (3.0 * (2**attempt))
            _is_sim_post = str(method or "").upper() == "POST" and str(url or "").rstrip("/").endswith("/simulations")
            if _is_sim_post:
                _SIM_TOKEN_BUCKET.record_429(retry_after)
            if (not retry_on_429) or _is_auth_rate_or_captcha_error(resp_text) or attempt >= max_retries:
                return resp
            time.sleep(min(max(1.0, retry_after), _sleep_cap))
            attempt += 1
            continue
        if code in (500, 502, 503, 504) and attempt < max_retries:
            time.sleep(min(2.0 * (2**attempt), min(30.0, _sleep_cap)))
            attempt += 1
            continue
        if 200 <= code < 300:
            if str(method or "").upper() == "POST" and str(url or "").rstrip("/").endswith("/simulations"):
                _SIM_TOKEN_BUCKET.record_success()
            return resp
        return resp
        return resp
    return resp


def fetch_available_datasets(
    client: Any,
    *,
    region: str = "USA",
    universe: str = "TOP3000",
    delay: int = 1,
    min_coverage: float = 0.40,
    max_datasets: int = 50,
) -> list[dict[str, Any]]:
    """Dynamically discover datasets unlocked on the user's BRAIN account via GET /data-sets.

    Prioritizes higher valueScore and lower global alphaCount (less crowded = easier corr pass).
    """
    if getattr(client, "offline_mode", True):
        return []
    if not _ensure_authenticated(client):
        return []

    base_url = getattr(client, "BASE_URL", "https://api.worldquantbrain.com")
    results: list[Any] = []
    offset = 0
    page_limit = 50
    try:
        while offset < 250:
            params = {
                "instrumentType": "EQUITY",
                "region": region,
                "universe": universe,
                "delay": int(delay),
                "limit": page_limit,
                "offset": offset,
            }
            resp = _request_with_retry(client, "GET", f"{base_url}/data-sets", params=params, max_retries=2)
            if int(getattr(resp, "status_code", 0) or 0) != 200:
                break
            data = resp.json() if getattr(resp, "content", None) else {}
            page_res = data.get("results") if isinstance(data, Mapping) else None
            if not isinstance(page_res, list) or not page_res:
                break
            results.extend(page_res)
            if len(page_res) < page_limit:
                break
            offset += page_limit
    except Exception as exc:
        logger.warning("fetch_available_datasets error: %s", exc)
        if not results:
            return []
    if not results:
        return []

    items: list[dict[str, Any]] = []
    for row in results:
        if not isinstance(row, Mapping):
            continue
        ds_id = str(row.get("id") or "").strip()
        if not ds_id:
            continue
        cov = row.get("coverage")
        if cov is not None:
            try:
                if float(cov) < min_coverage:
                    continue
            except (TypeError, ValueError) as _cov_exc:
                logger.debug("Non-numeric dataset coverage ignored for %s: %s", ds_id, _cov_exc)
        val_score = float(row.get("valueScore") or 1.0)
        alpha_cnt = int(row.get("alphaCount") or 0)
        field_cnt = int(row.get("fieldCount") or 0)
        cat = row.get("category")
        cat_id = str(cat.get("id") if isinstance(cat, Mapping) else (cat or "")).lower()
        items.append(
            {
                "id": ds_id,
                "name": str(row.get("name") or ds_id),
                "category": cat_id,
                "value_score": val_score,
                "alpha_count": alpha_cnt,
                "field_count": field_cnt,
                "coverage": float(cov) if cov is not None else 1.0,
            }
        )

    def _dataset_tier(d: Mapping[str, Any]) -> int:
        ds_id_l = str(d.get("id") or "").lower()
        if ds_id_l in {"fundamental6", "fundamental2"} or ds_id_l.startswith("fundamental"):
            return 0
        if ds_id_l.startswith("analyst") or ds_id_l in {"option8", "option9"} or ds_id_l.startswith("option"):
            return 1
        if (
            ds_id_l in {"model16", "model51", "pv13", "news12", "news18", "socialmedia12"}
            or ds_id_l.startswith(("model", "risk"))
        ):
            return 2
        return 3

    items.sort(key=lambda d: (float(d.get("coverage", 1.0)) < 0.65, _dataset_tier(d), -d["value_score"], d["alpha_count"]))
    return items[:max_datasets]


def fetch_dataset_fields(
    client: Any,
    dataset_id: str,
    *,
    region: str = "USA",
    universe: str = "TOP3000",
    delay: int = 1,
    min_coverage: float = 0.50,
    limit: int = 100,
    matrix_only: bool = False,
) -> list[str]:
    """Fetch high-coverage MATRIX and VECTOR data fields for a dataset from /data-fields.

    VECTOR fields are prefixed with `VEC:` internally so probes wrap them with vec_avg/vec_sum.
    """
    if getattr(client, "offline_mode", True):
        return list(CURATED_DATASET_FIELDS.get(dataset_id, ()))
    if not getattr(client, "is_authenticated", False) and not client.authenticate():
        return list(CURATED_DATASET_FIELDS.get(dataset_id, ()))

    base_url = getattr(client, "BASE_URL", "https://api.worldquantbrain.com")
    fields_meta: list[tuple[int, int, float, int, str]] = []
    seen_fids: set[str] = set()
    offset = 0
    fetch_cap = max(int(limit), min(200, int(limit) * 2))
    page_size = min(50, max(10, int(limit)))

    max_pages = 200
    pages_fetched = 0
    while len(fields_meta) < fetch_cap and offset < 10000 and pages_fetched < max_pages:
        pages_fetched += 1
        params = {
            "dataset.id": dataset_id,
            "delay": int(delay),
            "instrumentType": "EQUITY",
            "region": region,
            "universe": universe,
            "limit": page_size,
            "offset": offset,
        }
        try:
            resp = _request_with_retry(client, "GET", f"{base_url}/data-fields", params=params, max_retries=2)
            if int(getattr(resp, "status_code", 0) or 0) != 200:
                break
            data = resp.json() if getattr(resp, "content", None) else {}
            results = data.get("results") if isinstance(data, Mapping) else None
            if not isinstance(results, list) or not results:
                break
            for row in results:
                if not isinstance(row, Mapping):
                    continue
                fid = str(row.get("id") or "").strip()
                if not fid or is_non_numeric_metadata_field(fid):
                    continue
                ftype = str(row.get("type") or "MATRIX").upper()
                if matrix_only and ftype != "MATRIX":
                    continue
                if ftype not in ("MATRIX", "VECTOR"):
                    continue
                cov = row.get("coverage")
                cov_f = 1.0
                if cov is not None:
                    try:
                        cov_f = float(cov)
                        if cov_f < min_coverage:
                            continue
                    except (TypeError, ValueError) as _cov_exc:
                        logger.debug("Non-numeric field coverage ignored for %s: %s", fid, _cov_exc)
                tok = f"VEC:{fid}" if ftype == "VECTOR" else fid
                if tok in seen_fids:
                    continue
                seen_fids.add(tok)
                raw_ac = row.get("alphaCount")
                try:
                    ac_i = int(raw_ac) if raw_ac is not None else 999999
                except (TypeError, ValueError):
                    ac_i = 999999
                fields_meta.append((0 if ac_i == 0 else 1, ac_i, -round(cov_f, 3), len(fields_meta), tok))
                if len(fields_meta) >= fetch_cap:
                    break
            if len(results) < page_size:
                break
            offset += page_size
        except Exception as exc:
            logger.warning("fetch_dataset_fields(%s) error: %s", dataset_id, exc)
            break

    if not fields_meta:
        return list(CURATED_DATASET_FIELDS.get(dataset_id, ()))
    fields_meta.sort()
    return [row[4] for row in fields_meta[:limit]]


_UNAVAILABLE_NEUT_RE = re.compile(r"Neutralization\s+([A-Z0-9_]+)\s+is\s+not\s+available", re.IGNORECASE)

_NON_NUMERIC_FIELD_RE = re.compile(
    r"(?:currency_code|_currency$|_code$|_id$|_flag$|_name$|_date$|_type$|_status$|_country$|_ticker$|_cusip$|_isin$|_sedol$|_cik$|_is_active$|_filer$|company_is_active|transtime|msgtype|checksum|grouping_\d+|_clusters?$|^top_\d+_|^in_universe$|calendar_year|calendar_period|fiscal_period|fiscal_year|period_start|period_end|revision_number|_preliminary(?:_|$)|_original_value(?:_|$)|_metric(?:_fast_d1)?$|_curcd(?:_|$)|_cur_cd(?:_|$)|_end_dt$|_start_dt$)",
    re.IGNORECASE,
)


def is_non_numeric_metadata_field(field_id: str) -> bool:
    """Return True if a BRAIN field ID is a categorical/metadata code rather than a numeric signal."""
    fid = str(field_id or "").strip()
    if fid.startswith("VEC:"):
        fid = fid[4:]
    return bool(fid and _NON_NUMERIC_FIELD_RE.search(fid))


_GLOBAL_SIM_LOCK = threading.Lock()
_GLOBAL_SIM_SEM_CAP: int = 0
_GLOBAL_SIM_SEM: threading.BoundedSemaphore | None = None
_GLOBAL_SIM_SEM_HOLDERS: int = 0
_GLOBAL_POST_PACE_LOCK = threading.Lock()
_GLOBAL_LAST_POST_TS: float = 0.0


class _TrackedSimSemaphore:
    def __init__(self, inner: threading.BoundedSemaphore) -> None:
        self._inner = inner

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        global _GLOBAL_SIM_SEM_HOLDERS
        ok = self._inner.acquire(blocking=blocking, timeout=timeout)
        if ok:
            with _GLOBAL_SIM_LOCK:
                _GLOBAL_SIM_SEM_HOLDERS += 1
        return bool(ok)

    def release(self) -> None:
        global _GLOBAL_SIM_SEM_HOLDERS
        try:
            self._inner.release()
        finally:
            with _GLOBAL_SIM_LOCK:
                _GLOBAL_SIM_SEM_HOLDERS = max(0, _GLOBAL_SIM_SEM_HOLDERS - 1)

    def __enter__(self) -> _TrackedSimSemaphore:
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.release()
        return False


def _get_global_sim_semaphore() -> Any:
    global _GLOBAL_SIM_SEM, _GLOBAL_SIM_SEM_CAP
    cap = bronze_max_concurrent_sims()
    with _GLOBAL_SIM_LOCK:
        if _GLOBAL_SIM_SEM is None or (_GLOBAL_SIM_SEM_CAP != cap and _GLOBAL_SIM_SEM_HOLDERS == 0):
            _GLOBAL_SIM_SEM = _TrackedSimSemaphore(threading.BoundedSemaphore(cap))
            _GLOBAL_SIM_SEM_CAP = cap
        return _GLOBAL_SIM_SEM


def _pace_global_sim_post(min_spacing: float | None = None) -> None:
    global _GLOBAL_LAST_POST_TS
    spacing = api_min_spacing_seconds() if min_spacing is None else max(0.0, float(min_spacing))
    limiter_wait = _SIM_TOKEN_BUCKET.acquire(base_spacing=spacing)
    if limiter_wait > 0.0:
        time.sleep(limiter_wait)
    with _GLOBAL_POST_PACE_LOCK:
        _GLOBAL_LAST_POST_TS = time.monotonic()


class _SimTokenBucketLimiter:
    def __init__(self, *, base_spacing_sec: float = 0.8, max_spacing_sec: float = 20.0) -> None:
        self._lock = threading.Lock()
        self._base_spacing = max(0.0, float(base_spacing_sec))
        self._max_spacing = max(self._base_spacing, float(max_spacing_sec))
        self._cur_spacing = self._base_spacing
        self._next_allowed_ts = 0.0
        self._backoff_until_ts = 0.0
        self._consec_ok = 0

    def acquire(self, *, base_spacing: float | None = None) -> float:
        with self._lock:
            now = time.monotonic()
            eff_base = self._base_spacing if base_spacing is None else max(0.0, float(base_spacing))
            eff_sp = max(eff_base, self._cur_spacing)
            slot = max(now, self._next_allowed_ts, self._backoff_until_ts)
            wait = max(0.0, slot - now)
            self._next_allowed_ts = slot + eff_sp
            return wait

    def record_429(self, retry_after_sec: float | None = None) -> float:
        with self._lock:
            self._consec_ok = 0
            now = time.monotonic()
            ra = max(0.0, float(retry_after_sec)) if retry_after_sec is not None else 0.0
            self._cur_spacing = min(self._max_spacing, max(self._base_spacing * 1.5, self._cur_spacing * 1.6, min(ra * 0.25, self._max_spacing)))
            penalty = min(60.0, max(2.0, ra if ra > 0.0 else self._cur_spacing * 2.0))
            self._backoff_until_ts = max(self._backoff_until_ts, now + penalty)
            return penalty

    def record_success(self) -> float:
        with self._lock:
            self._consec_ok += 1
            if self._consec_ok >= 2 and self._cur_spacing > self._base_spacing:
                self._cur_spacing = max(self._base_spacing, self._cur_spacing * 0.70)
                self._consec_ok = 0
            return self._cur_spacing

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return {
                "current_spacing_sec": round(self._cur_spacing, 3),
                "base_spacing_sec": round(self._base_spacing, 3),
                "backoff_remaining_sec": round(max(0.0, self._backoff_until_ts - time.monotonic()), 3),
            }


_SIM_TOKEN_BUCKET = _SimTokenBucketLimiter()


def _simulate_single_fallback(
    client: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    max_wait_seconds: float,
    poll_interval: float,
    item_delay_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    """Concurrently fall back to single-alpha simulations (Bronze 3-slot pool) when multi-sim POST is rejected."""
    from concurrent.futures import ThreadPoolExecutor

    unavailable_neuts: set[str] = getattr(client, "_unavailable_neutralizations", None)
    if unavailable_neuts is None:
        unavailable_neuts = set()
        try:
            setattr(client, "_unavailable_neutralizations", unavailable_neuts)
        except Exception as _attr_exc:
            logger.debug("Could not attach _unavailable_neutralizations to client: %s", _attr_exc)

    n_items = len(items)
    if n_items == 0:
        return []

    slot_cap = bronze_max_concurrent_sims()
    raw_bronze_env = os.getenv("BRAIN_BRONZE_CONCURRENCY")
    if not is_consultant_mode() and raw_bronze_env:
        try:
            slot_cap = min(slot_cap, max(1, int(raw_bronze_env)))
        except (TypeError, ValueError) as _cap_exc:
            logger.debug("Invalid BRAIN_BRONZE_CONCURRENCY=%r ignored: %s", raw_bronze_env, _cap_exc)
    max_workers = max(1, min(slot_cap, n_items))
    neut_lock = threading.Lock()
    abort_event = threading.Event()
    abort_info: dict[str, str] = {"status": "", "error": ""}

    def _run_one(idx: int, it: Mapping[str, Any]) -> dict[str, Any]:
        expr = strip_universe_flag_backfill(str(it.get("expression") or ""))
        dataset_id = str(it.get("dataset_id") or "")
        sett = sanitize_sim_settings(it.get("settings"), dataset_id=dataset_id)
        stage = it.get("stage", "STAGE1")

        if abort_event.is_set():
            return {
                "success": False,
                "status": abort_info["status"] or "RATE_LIMITED",
                "expression": expr,
                "settings": sett,
                "stage": stage,
                "dataset_id": dataset_id,
                "job_id": str(it.get("job_id") or ""),
                "error": abort_info["error"] or "Aborted due to upstream auth/rate-limit",
            }

        item_neut = str(sett.get("neutralization") or "").upper()
        with neut_lock:
            neut_blocked = bool(item_neut and item_neut in unavailable_neuts)
        if neut_blocked:
            return {
                "success": False,
                "status": "SKIPPED",
                "expression": expr,
                "settings": sett,
                "stage": stage,
                "dataset_id": dataset_id,
                "job_id": str(it.get("job_id") or ""),
                "error": f"Neutralization {item_neut} is not available (cached)",
            }

        if idx > 0 and item_delay_seconds > 0:
            time.sleep(min(item_delay_seconds * (idx % max_workers), 2.5))

        try:
            if item_delay_seconds > 0:
                _pace_global_sim_post(min(api_min_spacing_seconds(), max(item_delay_seconds, 2.0)))
            _sem = _get_global_sim_semaphore()
            with _sem:
                res = client.simulate_alpha(
                    expr,
                    settings=sett,
                    max_wait_seconds=max_wait_seconds,
                    poll_interval=poll_interval,
                )
            out = dict(res) if isinstance(res, Mapping) else {"success": False, "status": "FAILED", "error": str(res)}
            out.setdefault("expression", expr)
            out.setdefault("settings", sett)
            out["stage"] = stage
            out["dataset_id"] = dataset_id
            out["job_id"] = str(it.get("job_id") or "")
            if it.get("probe") is not None:
                out.setdefault("probe", it.get("probe"))
            err_text = str(out.get("error") or "")
            with neut_lock:
                for m_neut in _UNAVAILABLE_NEUT_RE.finditer(err_text):
                    unavailable_neuts.add(m_neut.group(1).upper())
            status_text = str(out.get("status") or "").upper()
            is_auth_blk = status_text == "AUTH_FAILED" or _is_auth_rate_or_captcha_error(err_text)
            is_rl_blk = (not is_auth_blk) and (status_text == "RATE_LIMITED" or _is_rate_limit_error(err_text))
            if is_auth_blk or is_rl_blk:
                with neut_lock:
                    abort_info["status"] = "AUTH_FAILED" if is_auth_blk else "RATE_LIMITED"
                    abort_info["error"] = err_text or ("Authentication blocked" if is_auth_blk else "429 rate-limited during single-sim fallback")
                abort_event.set()
            return out
        except Exception as exc:
            err_text = str(exc)
            with neut_lock:
                for m_neut in _UNAVAILABLE_NEUT_RE.finditer(err_text):
                    unavailable_neuts.add(m_neut.group(1).upper())
            is_auth = _is_auth_rate_or_captcha_error(err_text)
            is_rl = (not is_auth) and _is_rate_limit_error(err_text)
            fail_status = "AUTH_FAILED" if is_auth else ("RATE_LIMITED" if is_rl else "FAILED")
            if is_auth or is_rl:
                with neut_lock:
                    abort_info["status"] = fail_status
                    abort_info["error"] = err_text
                abort_event.set()
            return {
                "success": False,
                "status": fail_status,
                "expression": expr,
                "settings": sett,
                "stage": stage,
                "dataset_id": dataset_id,
                "job_id": str(it.get("job_id") or ""),
                "error": err_text,
            }

    if max_workers == 1:
        return [_run_one(idx, it) for idx, it in enumerate(items)]

    results: list[dict[str, Any] | None] = [None] * n_items
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [(idx, pool.submit(_run_one, idx, it)) for idx, it in enumerate(items)]
        for idx, fut in futs:
            results[idx] = fut.result()
    return [r for r in results if r is not None]


def bronze_max_concurrent_sims() -> int:
    """Official BRAIN Help Center (32/32 helpful): Regular/Bronze max 3 concurrent sims, Consultants max 8."""
    if os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in ("1", "true", "yes"):
        return int(os.getenv("BRAIN_MAX_CONCURRENT_SIMS", "8") or "8")
    return min(3, max(1, int(os.getenv("BRAIN_MAX_CONCURRENT_SIMS", "3") or "3")))


def api_min_spacing_seconds() -> float:
    return max(0.6, float(os.getenv("BRAIN_API_MIN_SPACING_SEC", "1.0") or "1.0"))


def _extract_child_sim_error(
    c_data: Mapping[str, Any] | None,
    c_status: str,
    c_code: int = 200,
) -> str:
    if isinstance(c_data, Mapping):
        for key in ("message", "error", "detail", "reason"):
            val = c_data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:240]
            if isinstance(val, Mapping):
                sub = str(val.get("message") or val.get("detail") or val).strip()
                if sub:
                    return sub[:240]
        for list_key in ("errors", "warnings"):
            items_l = c_data.get(list_key)
            if isinstance(items_l, (list, tuple)) and items_l:
                parts: list[str] = []
                for elem in items_l[:3]:
                    if isinstance(elem, Mapping):
                        txt = str(elem.get("message") or elem.get("detail") or elem.get("name") or elem).strip()
                    else:
                        txt = str(elem).strip()
                    if txt:
                        parts.append(txt)
                if parts:
                    return "; ".join(parts)[:240]
        extra = {
            k: v for k, v in c_data.items()
            if k not in ("id", "type", "settings", "regular", "status", "progress") and v not in (None, "", [], {})
        }
        if extra:
            try:
                return f"Child simulation {c_status}: {json.dumps(extra, ensure_ascii=False)[:180]}"
            except Exception as _dump_exc:
                logger.debug("extra json dump failed: %s", _dump_exc)
    if int(c_code or 0) not in (0, 200):
        return f"Child simulation {c_status} (HTTP {int(c_code)})"
    return f"Child simulation {c_status}"


def _classify_child_sim_error(error_text: str) -> str:
    low = str(error_text or "").strip().lower()
    if any(k in low for k in ("unknown variable", "not found", "invalid field", "no such field", "undefined")):
        return "UNKNOWN_FIELD"
    if any(k in low for k in ("not entitled", "not allowed", "permission", "locked", "unauthorized", "forbidden", "access denied", "operator", "dataset")):
        if any(k in low for k in ("not entitled", "not allowed", "permission", "locked", "unauthorized", "forbidden", "access denied")):
            return "DATASET_OR_OP_LOCKED"
    if "cancelled" in low or "canceled" in low:
        return "CANCELLED"
    if any(k in low for k in ("parent", "http ", "502", "503", "504", "500", "bad gateway", "status code")):
        return "PARENT_OR_HTTP_ERROR"
    if any(k in low for k in ("missing metric", "no sharpe", "no fitness", "incomplete metric", "is metrics missing")):
        return "MISSING_METRICS"
    if any(k in low for k in ("unit", "type error", "dimension", "incompatible", "cannot mix")):
        return "UNIT_TYPE_ERROR"
    if any(k in low for k in ("syntax", "parse", "unexpected token", "argument")):
        return "SYNTAX"
    if any(k in low for k in ("timeout", "timed out", "resource", "memory", "limit exceeded")):
        return "TIMEOUT"
    if any(k in low for k in ("no data", "empty", "zero", "all nan", "coverage", "no returns")):
        return "EMPTY_RETURNS"
    return "UNKNOWN_CHILD_FAIL"


def _has_full_item(items: Sequence[Mapping[str, Any]] | None) -> bool:
    for it in (items or []):
        if not isinstance(it, Mapping):
            continue
        s = it.get("settings") or {}
        sm = str(s.get("simulationMode") or "").upper()
        if sm == "FULL":
            return True
        if sm == "QUICK":
            continue
        if str(s.get("testPeriod") or "").upper() in ("P0Y0M", "P0Y"):
            return True
        st = str(it.get("stage") or "").upper()
        if any(_kw in st for _kw in ("STAGE2", "FULL_PROMOTE", "FULL_RETEST", "FULL_REFRESH")):
            return True
    return False


def _resolve_default_batch_timeout(items: Sequence[Mapping[str, Any]] | None) -> float:
    if _has_full_item(items):
        return 360.0
    _quick_env = os.getenv("BRAIN_QUICK_SIM_TIMEOUT_SEC")
    if _quick_env is not None and str(_quick_env).strip():
        return float(str(_quick_env).strip())
    _seq = list(items or ())
    _heavy_regs = frozenset({"GLB", "EUR", "ASI", "JPN", "CHN", "IND", "GBR"})
    _has_heavy_reg = any(
        (
            str((it.get("settings") or {}).get("region") or "").strip().upper() in _heavy_regs
            or int((it.get("settings") or {}).get("delay") if (it.get("settings") or {}).get("delay") is not None else 1) == 0
        )
        for it in _seq
        if isinstance(it, Mapping)
    )
    if _has_heavy_reg:
        return 300.0
    if len(_seq) >= 5:
        return 240.0
    return 180.0


def simulate_multi_alpha(
    client: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    max_wait_seconds: float | None = None,
    poll_interval: float = float(os.getenv("BRAIN_SIM_POLL_INTERVAL_SEC", "1.2") or "1.2"),
    fallback_item_delay: float = 1.5,
    _split_depth: int = 0,
) -> list[dict[str, Any]]:
    """Run 2-10 alpha expressions in a single WorldQuant BRAIN Multi-Simulation batch.

    Each element of `items` must have `expression` and optional `settings`, `stage`, `dataset_id`.
    Returns a list of result dicts aligned 1-to-1 with `items` (preserving input metadata).
    """
    if max_wait_seconds is None:
        _default_timeout = str(_resolve_default_batch_timeout(items))
        max_wait_seconds = float(os.getenv("BRAIN_SIM_TIMEOUT_SEC", _default_timeout) or _default_timeout)
    if not items:
        return []

    if getattr(client, "offline_mode", True):
        return [
            _carry_afv2_metadata(
                {
                    "success": False,
                    "status": "OFFLINE",
                    "expression": strip_universe_flag_backfill(str(it.get("expression") or "")),
                    "settings": sanitize_sim_settings(it.get("settings"), dataset_id=str(it.get("dataset_id") or "")),
                    "stage": it.get("stage", "STAGE1"),
                    "dataset_id": it.get("dataset_id", ""),
                    "probe": it.get("probe", ""),
                    "job_id": it.get("job_id", ""),
                    "error": "offline_mode=True",
                },
                it,
            )
            for it in items
        ]

    _bronze_bypass = (not is_consultant_mode()) and (os.getenv("BRAIN_FORCE_MULTI_SIM", "false").lower() != "true")
    if (_bronze_bypass or os.getenv("BRAIN_DISABLE_MULTI_SIM", "false").lower() == "true" or getattr(client, "_multi_sim_forbidden", False)) and len(items) > 1:
        return _simulate_single_fallback(
            client,
            items,
            max_wait_seconds=max_wait_seconds,
            poll_interval=poll_interval,
            item_delay_seconds=fallback_item_delay,
        )

    if len(items) == 1:
        it = items[0]
        dataset_id = str(it.get("dataset_id") or "")
        expr = strip_universe_flag_backfill(str(it.get("expression") or ""))
        sett = sanitize_sim_settings(it.get("settings"), dataset_id=dataset_id)
        if fallback_item_delay > 0:
            _pace_global_sim_post(min(api_min_spacing_seconds(), max(fallback_item_delay, 2.0)))
        _sem = _get_global_sim_semaphore()
        with _sem:
            res = client.simulate_alpha(
                expr,
                settings=sett,
                max_wait_seconds=max_wait_seconds,
                poll_interval=poll_interval,
            )
        out = dict(res) if isinstance(res, Mapping) else {"success": False, "status": "FAILED", "error": str(res)}
        out.setdefault("expression", expr)
        out.setdefault("settings", sett)
        out["stage"] = it.get("stage", "STAGE1")
        out["dataset_id"] = dataset_id
        out["job_id"] = str(it.get("job_id") or "")
        if it.get("probe") is not None:
            out.setdefault("probe", it.get("probe"))
        return [_carry_afv2_metadata(out, it)]

    if not _ensure_authenticated(client, force_refresh=False):
        _is_bio_standby = bool(getattr(client, "biometrics_required", False)) or (
            float(getattr(client, "_multi_sim_last_auth_fail_ts", 0.0) or 0.0) > 0.0
        )
        _st_auth = "AUTH_STANDBY" if _is_bio_standby else "AUTH_FAILED"
        return [
            _carry_afv2_metadata(
                {
                    "success": False,
                    "status": _st_auth,
                    "expression": strip_universe_flag_backfill(str(it.get("expression") or "")),
                    "settings": sanitize_sim_settings(it.get("settings"), dataset_id=str(it.get("dataset_id") or "")),
                    "stage": it.get("stage", "STAGE1"),
                    "dataset_id": it.get("dataset_id", ""),
                    "probe": it.get("probe", ""),
                    "job_id": it.get("job_id", ""),
                    "error": "PERSONA_BIOMETRICS_REQUIRED / AUTH_STANDBY" if _st_auth == "AUTH_STANDBY" else "BRAIN authentication failed",
                },
                it,
            )
            for it in items
        ]

    base_url = getattr(client, "BASE_URL", "https://api.worldquantbrain.com")
    payloads = [
        build_sim_payload(
            str(it.get("expression") or ""),
            it.get("settings"),
            dataset_id=str(it.get("dataset_id") or ""),
        )
        for it in items
    ]

    _fallback_needed = False
    _fallback_code = 0
    _fallback_body = ""
    parent_data: dict[str, Any] = {}
    _poll_location: str | None = None
    _sem = _get_global_sim_semaphore()
    resp = None
    code = 0
    location = None
    for _post_att in range(4):
        if fallback_item_delay > 0:
            _pace_global_sim_post()
        with _sem:
            resp = _request_with_retry(
                client,
                "POST",
                f"{base_url}/simulations",
                json_body=payloads,
                max_retries=0,
                retry_on_429=False,
                max_sleep_sec=1.0,
            )
            code = int(getattr(resp, "status_code", 0) or 0)
            location = resp.headers.get("Location") or resp.headers.get("location") if resp is not None else None
        if code == 429 and _post_att < 3:
            _r_txt = str(getattr(resp, "text", "") or "")
            if _is_auth_rate_or_captcha_error(_r_txt):
                break
            if fallback_item_delay <= 0:
                _raw_ra = resp.headers.get("Retry-After") if resp is not None else None
                try:
                    _ra_s = float(_raw_ra) if _raw_ra else (3.0 * (2**_post_att))
                except (TypeError, ValueError):
                    _ra_s = 3.0 * (2**_post_att)
                time.sleep(min(max(1.0, _ra_s), 30.0))
            continue
        if code in (500, 502, 503, 504) and _post_att < 3:
            time.sleep(min(2.0 * (2**_post_att), 30.0))
            continue
        break
    resp_text = str(getattr(resp, "text", "") or "") if resp is not None else ""

    if code == 401 or _is_auth_rate_or_captcha_error(resp_text):
        err_msg = f"Multi-sim auth/CAPTCHA blocked (HTTP {code})"
        return [
            _carry_afv2_metadata(
                {
                    "success": False,
                    "status": "AUTH_FAILED",
                    "expression": payloads[idx]["regular"],
                    "settings": payloads[idx]["settings"],
                    "stage": items[idx].get("stage", "STAGE1"),
                    "dataset_id": items[idx].get("dataset_id", ""),
                    "probe": items[idx].get("probe", ""),
                    "job_id": items[idx].get("job_id", ""),
                    "error": err_msg,
                },
                items[idx],
            )
            for idx in range(len(items))
        ]
    if code == 429 or _is_rate_limit_error(resp_text):
        _detail_429 = str(resp_text or "").strip()[:180]
        err_msg = f"Multi-sim rate-limited (HTTP {code}: {_detail_429 or '429 Too Many Requests'})"
        return [
            _carry_afv2_metadata(
                {
                    "success": False,
                    "status": "RATE_LIMITED",
                    "expression": payloads[idx]["regular"],
                    "settings": payloads[idx]["settings"],
                    "stage": items[idx].get("stage", "STAGE1"),
                    "dataset_id": items[idx].get("dataset_id", ""),
                    "probe": items[idx].get("probe", ""),
                    "job_id": items[idx].get("job_id", ""),
                    "error": err_msg,
                },
                items[idx],
            )
            for idx in range(len(items))
        ]

    if code in (400, 403) or (code in (200, 201, 202) and not location):
        _fallback_needed = True
        _fallback_code = code
        _fallback_body = str(resp_text or "").strip()[:300]
    elif code not in (200, 201, 202) or not location:
        err_msg = f"Multi-sim POST failed (HTTP {code})"
        return [
            _carry_afv2_metadata(
                {
                    "success": False,
                    "status": "SUBMIT_ERROR",
                    "expression": payloads[idx]["regular"],
                    "settings": payloads[idx]["settings"],
                    "stage": items[idx].get("stage", "STAGE1"),
                    "dataset_id": items[idx].get("dataset_id", ""),
                    "probe": items[idx].get("probe", ""),
                    "job_id": items[idx].get("job_id", ""),
                    "error": err_msg,
                },
                items[idx],
            )
            for idx in range(len(items))
        ]
    else:
        _poll_location = f"{base_url}{location}" if location.startswith("/") else location

    if _poll_location is not None:
        _poll_started = time.monotonic()
        deadline = _poll_started + float(max_wait_seconds)
        _hard_cap = _poll_started + min(float(max_wait_seconds) + 180.0, float(max_wait_seconds) * 2.0)
        _last_progress = -1.0
        _last_progress_ts = _poll_started
        _timed_out = False
        while True:
            poll = _request_with_retry(client, "GET", _poll_location, max_retries=1, max_sleep_sec=15.0)
            p_code = int(getattr(poll, "status_code", 0) or 0)
            if p_code == 200 and getattr(poll, "content", None):
                try:
                    pdata = poll.json() if hasattr(poll, "json") else {}
                except Exception as _poll_json_exc:
                    logger.debug("Parent multi-sim poll JSON decode failed: %s", _poll_json_exc)
                    pdata = {}
                if isinstance(pdata, Mapping):
                    parent_data = dict(pdata)
                    _raw_p_live = parent_data.get("progress")
                    if _raw_p_live is not None:
                        try:
                            _live_p = float(_raw_p_live)
                            if _live_p > _last_progress + 0.005:
                                _last_progress = _live_p
                                _last_progress_ts = time.monotonic()
                        except (TypeError, ValueError):
                            _live_p = -1.0
                    status = str(parent_data.get("status") or "").upper()
                    if status in ("COMPLETE", "COMPLETED", "WARNING", "ERROR", "FAIL", "FAILED"):
                        break
            elif p_code in (401, 403, 404):
                parent_data = {"status": "ERROR", "error": f"POLL_HTTP_{p_code}"}
                break
            _now_m = time.monotonic()
            if _now_m >= deadline:
                _cur_p_raw = parent_data.get("progress") if isinstance(parent_data, Mapping) else None
                try:
                    _cur_p = float(_cur_p_raw) if _cur_p_raw is not None else 0.0
                except (TypeError, ValueError):
                    _cur_p = 0.0
                _stall_grace_sec = 210.0 if len(items) >= 8 else 120.0
                if (
                    _now_m < _hard_cap
                    and float(max_wait_seconds) >= 30.0
                    and float(poll_interval) >= 0.25
                    and _cur_p > 0.0
                    and _cur_p < 1.0
                    and (_now_m - _last_progress_ts) <= _stall_grace_sec
                ):
                    deadline = min(_hard_cap, _now_m + 60.0)
                else:
                    _timed_out = True
                    break
            retry_after = poll.headers.get("Retry-After") if poll is not None else None
            try:
                sleep_s = float(retry_after) if retry_after else float(poll_interval)
            except (TypeError, ValueError):
                sleep_s = float(poll_interval)
            time.sleep(min(max(sleep_s, 0.05), 30.0))

    if _fallback_needed:
        if _fallback_code == 403:
            _fb_lo = str(_fallback_body or "").lower()
            if any(_tok in _fb_lo for _tok in ("entitl", "forbidden", "not allowed", "disabled", "permission", "multi-simulation", "not enabled")):
                try:
                    setattr(client, "_multi_sim_forbidden", True)
                    setattr(client, "_multi_sim_forbidden_reason", "FEATURE_NOT_ENTITLED")
                except Exception as _silent_exc:
                    logger.debug("worldquant_brain/multi_sim_client.py:L542 suppressed exception: %s", _silent_exc)
        if _fallback_body:
            _found_unavail = [m.group(1).upper() for m in _UNAVAILABLE_NEUT_RE.finditer(_fallback_body)]
            if _found_unavail:
                _unavail_set = getattr(client, "_unavailable_neutralizations", None)
                if _unavail_set is None:
                    _unavail_set = set()
                    try:
                        setattr(client, "_unavailable_neutralizations", _unavail_set)
                    except Exception as _u_exc:
                        logger.debug("Could not attach _unavailable_neutralizations on 400 fallback: %s", _u_exc)
                _unavail_set.update(_found_unavail)
            _reg_m = re.search(r"region\s+([a-z0-9_]+)\s+is\s+not\s+available", _fallback_body, re.IGNORECASE)
            if _reg_m:
                _reg_u = _reg_m.group(1).upper()
                logger.warning(
                    "Multi-sim POST returned HTTP %s: Region %s unavailable; skipping single-alpha fallback for %d items",
                    _fallback_code,
                    _reg_u,
                    len(items),
                )
                return [
                    {
                        "expression": str(it.get("expression") or ""),
                        "settings": dict(it.get("settings") or {}),
                        "status": "FAILED",
                        "error": f"REGION_UNAVAILABLE:{_reg_u}",
                        "metrics": {},
                        **{k: v for k, v in it.items() if k not in ("expression", "settings", "status", "error", "metrics")},
                    }
                    for it in items
                ]
        logger.warning(
            "Multi-sim POST returned HTTP %s without Location (body=%s); falling back to single-alpha simulation for %d items",
            _fallback_code,
            _fallback_body or "<empty>",
            len(items),
        )
        return _simulate_single_fallback(
            client,
            items,
            max_wait_seconds=max_wait_seconds,
            poll_interval=poll_interval,
            item_delay_seconds=fallback_item_delay,
        )

    _timed_out = locals().get("_timed_out", False)
    children = parent_data.get("children")
    if not isinstance(children, list) or not children:
        _p_status = str(parent_data.get("status") or "").upper()
        _p_prog = parent_data.get("progress")
        _p_msg = str(parent_data.get("message") or "").strip()
        if _timed_out or (not _p_msg and not _p_status and _p_prog is not None):
            err_msg = f"MULTI_SIM_TIMEOUT (progress={_p_prog})"
        else:
            err_msg = str(_p_msg or _p_status or "MULTI_SIM_NO_CHILDREN")
        _b_reg = str((payloads[0].get("settings") or {}).get("region") or "USA") if payloads else "USA"
        _b_ds = str(items[0].get("dataset_id") or "") if items else ""
        logger.warning(
            "[P169_R3_PARENT_FAIL] len=%d depth=%d region=%s ds=%s status=%s progress=%s msg=%s",
            len(items), _split_depth, _b_reg, _b_ds, _p_status or "NONE", _p_prog, err_msg[:180],
        )
        _prog_f: float | None = None
        if _p_prog is not None:
            try:
                _prog_f = float(_p_prog)
            except (TypeError, ValueError):
                _prog_f = None
        if (
            _split_depth == 0
            and not _timed_out
            and len(items) >= 4
            and ("429" not in err_msg)
            and ("AUTH" not in err_msg.upper())
            and ("MULTI_SIM_TIMEOUT" not in err_msg)
            and ("MULTI_SIM_NO_CHILDREN" not in err_msg)
        ):
            from concurrent.futures import ThreadPoolExecutor

            _mid = len(items) // 2
            _split_wait = min(300.0, max(180.0, float(max_wait_seconds or 240.0)))
            logger.warning("[P169_R3_SPLIT_RESCUE] Concurrent binary-splitting failed %d-alpha batch into %d + %d (wait=%.0fs)", len(items), _mid, len(items) - _mid, _split_wait)
            with ThreadPoolExecutor(max_workers=2) as _split_pool:
                _fut_left = _split_pool.submit(
                    simulate_multi_alpha,
                    client, items[:_mid], max_wait_seconds=_split_wait,
                    poll_interval=poll_interval, fallback_item_delay=fallback_item_delay, _split_depth=1,
                )
                _fut_right = _split_pool.submit(
                    simulate_multi_alpha,
                    client, items[_mid:], max_wait_seconds=_split_wait,
                    poll_interval=poll_interval, fallback_item_delay=fallback_item_delay, _split_depth=1,
                )
                _left = _fut_left.result()
                _right = _fut_right.result()
            return list(_left) + list(_right)
        return [
            _carry_afv2_metadata(
                {
                    "success": False,
                    "status": "FAILED",
                    "expression": payloads[idx]["regular"],
                    "settings": payloads[idx]["settings"],
                    "stage": items[idx].get("stage", "STAGE1"),
                    "dataset_id": items[idx].get("dataset_id", ""),
                    "probe": items[idx].get("probe", ""),
                    "job_id": items[idx].get("job_id", ""),
                    "error": err_msg,
                },
                items[idx],
            )
            for idx in range(len(items))
        ]

    def _fetch_one_child(idx: int, child_id: Any) -> tuple[int, dict[str, Any]]:
        it = items[idx] if idx < len(items) else {}
        expr = payloads[idx]["regular"] if idx < len(payloads) else ""
        sett = payloads[idx]["settings"] if idx < len(payloads) else dict(DEFAULT_SIM_SETTINGS)
        c_url = child_id if str(child_id).startswith("http") else f"{base_url}/simulations/{child_id}"
        c_resp = _request_with_retry(client, "GET", c_url, max_retries=3, retry_on_429=True, max_sleep_sec=15.0)
        c_code = int(getattr(c_resp, "status_code", 0) or 0)
        if (c_resp is None or c_code in (0, 500, 502, 503, 504)) and float(poll_interval) >= 0.1:
            time.sleep(min(2.0, max(0.2, float(poll_interval))))
            c_resp = _request_with_retry(client, "GET", c_url, max_retries=2, retry_on_429=True, max_sleep_sec=15.0)
            c_code = int(getattr(c_resp, "status_code", 0) or 0)
        try:
            c_data = c_resp.json() if (c_code == 200 and getattr(c_resp, "content", None)) else {}
        except Exception as _json_exc:
            logger.debug("Child sim JSON decode failed: %s", _json_exc)
            c_data = {}
        alpha_id = str(c_data.get("alpha") or "").strip() if isinstance(c_data, Mapping) else ""
        c_status = str(c_data.get("status") or "FAILED").upper() if isinstance(c_data, Mapping) else "FAILED"

        if not alpha_id:
            _child_err = _extract_child_sim_error(c_data, c_status, c_code)
            _child_cat = _classify_child_sim_error(_child_err)
            logger.warning(
                "[P544_CHILD_FAIL] cat=%s reg=%s dly=%s http=%d status=%s msg=%s expr=%s",
                _child_cat,
                str(sett.get("region") or "?"),
                str(sett.get("delay") if sett.get("delay") is not None else "?"),
                c_code,
                c_status,
                _child_err[:180],
                expr[:100],
            )
            return (
                idx,
                _carry_afv2_metadata(
                    {
                        "success": False,
                        "status": c_status,
                        "alpha_id": None,
                        "expression": expr,
                        "settings": sett,
                        "stage": it.get("stage", "STAGE1"),
                        "dataset_id": it.get("dataset_id", ""),
                        "probe": it.get("probe", ""),
                        "job_id": it.get("job_id", ""),
                        "error": _child_err,
                        "error_category": _child_cat,
                    },
                    it,
                ),
            )

        a_data: Mapping[str, Any] = {}
        metrics: dict[str, Any] = {}
        has_valid_metrics = False
        _metric_waits = (0.5, 1.5, 3.0, 4.5, 5.5) if float(poll_interval) >= 0.2 else (0.0,)
        for _mw in _metric_waits:
            if _mw > 0.0:
                time.sleep(_mw)
            a_resp = _request_with_retry(client, "GET", f"{base_url}/alphas/{alpha_id}", max_retries=2)
            a_code = int(getattr(a_resp, "status_code", 0) or 0)
            try:
                a_data = a_resp.json() if (a_code == 200 and getattr(a_resp, "content", None)) else {}
            except Exception as _a_json_exc:
                logger.debug("Alpha metrics JSON decode failed for %s: %s", alpha_id, _a_json_exc)
                a_data = {}
            metrics = _extract_alpha_metrics(a_data) if isinstance(a_data, Mapping) else {}
            has_valid_metrics = metrics.get("sharpe") is not None and metrics.get("fitness") is not None
            if has_valid_metrics:
                break
        return (
            idx,
            _carry_afv2_metadata(
                {
                    "success": bool(has_valid_metrics),
                    "status": "COMPLETED" if has_valid_metrics else "INCOMPLETE_METRICS",
                    "sim_warning": str(c_data.get("message") or "") if isinstance(c_data, Mapping) else "",
                    "alpha_id": alpha_id,
                    "expression": expr,
                    "settings": sett,
                    "stage": it.get("stage", "STAGE1"),
                    "dataset_id": it.get("dataset_id", ""),
                    "probe": it.get("probe", ""),
                    "job_id": it.get("job_id", ""),
                    "metrics": metrics,
                    "sharpe": metrics.get("sharpe"),
                    "fitness": metrics.get("fitness"),
                    "turnover": metrics.get("turnover"),
                    "margin": metrics.get("margin"),
                    "checks_passed": metrics.get("checks_passed", False),
                    "failed_checks": metrics.get("failed_checks", []),
                },
                it,
            ),
        )

    results_by_idx: dict[int, dict[str, Any]] = {}
    if len(children) > 1 and float(poll_interval) >= 0.1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(5, len(children)), thread_name_prefix="brain-child-fetch") as _cf_pool:
            for _r_idx, _r_val in _cf_pool.map(lambda pair: _fetch_one_child(pair[0], pair[1]), enumerate(children)):
                results_by_idx[_r_idx] = _r_val
    else:
        for _idx, _child_id in enumerate(children):
            _r_idx, _r_val = _fetch_one_child(_idx, _child_id)
            results_by_idx[_r_idx] = _r_val
    results: list[dict[str, Any]] = [results_by_idx[i] for i in range(len(children))]

    if _split_depth == 0 and len(items) >= 4:
        cancelled_indices = [
            idx
            for idx, r in enumerate(results)
            if not r.get("success")
            and "CANCELLED" in f"{r.get('status', '')} {r.get('error', '')}".upper()
            and "429" not in str(r.get("error") or "")
            and "AUTH" not in str(r.get("status") or "").upper()
            and "TIMEOUT" not in str(r.get("error") or "").upper()
        ]
        if cancelled_indices:
            from concurrent.futures import ThreadPoolExecutor

            if len(cancelled_indices) > (len(items) // 2):
                _backoff_sec = min(2.5, max(0.0, float(poll_interval or 0.0) * 0.5))
            else:
                _backoff_sec = min(1.0, max(0.0, float(poll_interval or 0.0) * 0.25))
            if _backoff_sec > 0.0:
                time.sleep(_backoff_sec)
            cancelled_items = [items[i] for i in cancelled_indices]
            _half_cap = max(2, len(items) // 2)
            chunk_size = (
                max(1, min(_half_cap, (len(cancelled_items) + 1) // 2))
                if len(cancelled_items) >= 4
                else len(cancelled_items)
            )
            _has_full_retry = any(
                str((_ci.get("settings") or {}).get("simulationMode") or "").strip().upper() == "FULL"
                or str((_ci.get("settings") or {}).get("testPeriod") or "").strip().upper() in ("P0Y0M", "P0Y")
                for _ci in cancelled_items
            )
            _retry_wait = (
                max(float(max_wait_seconds or 360.0), 360.0)
                if _has_full_retry
                else min(float(max_wait_seconds or 240.0), 240.0)
            )
            logger.warning(
                "[CHILD_CANCEL_SPLIT_RETRY] Concurrently retrying %d/%d cancelled child sim(s) in chunk_size=%d (wait=%.0fs)",
                len(cancelled_items),
                len(items),
                chunk_size,
                _retry_wait,
            )
            _chunks = [cancelled_items[start : start + chunk_size] for start in range(0, len(cancelled_items), chunk_size)]
            retried_results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=1) as _retry_pool:
                _chunk_futs = [
                    _retry_pool.submit(
                        simulate_multi_alpha,
                        client,
                        sub_items,
                        max_wait_seconds=_retry_wait,
                        poll_interval=poll_interval,
                        fallback_item_delay=fallback_item_delay,
                        _split_depth=1,
                    )
                    for sub_items in _chunks
                ]
                for _cfut in _chunk_futs:
                    retried_results.extend(_cfut.result())
            for pos, orig_idx in enumerate(cancelled_indices):
                if pos < len(retried_results):
                    results[orig_idx] = retried_results[pos]

    return results


def correlation_poll_interval_seconds() -> float:
    """Return safe sequential polling spacing for /correlations/self and /prod (KB #277: 30-40s)."""
    raw = float(os.getenv("BRAIN_CORR_POLL_INTERVAL_SECONDS", "30.0") or "30.0")
    return max(20.0, raw)


def is_empty_correlation_computing(status_code: int, body: Any) -> bool:
    """Treat HTTP 200 with empty body on /correlations/* as still-computing rather than failure (KB #277)."""
    if int(status_code) != 200:
        return False
    if body is None:
        return True
    if isinstance(body, (bytes, bytearray)):
        return len(body.strip()) == 0
    if isinstance(body, str):
        return len(body.strip()) == 0
    if isinstance(body, Mapping):
        return len(body) == 0
    return False


def apply_consultant_quick_mode(
    settings: Mapping[str, Any],
    *,
    quick_mode: bool = False,
) -> dict[str, Any]:
    """Enable simulationMode='QUICK' in Stage-1 screening and 'FULL' in Stage-2 for Consultants (KB #280)."""
    out = dict(settings or {})
    if is_consultant_mode():
        if quick_mode:
            out["simulationMode"] = "QUICK"
            out["visualization"] = False
        else:
            out["simulationMode"] = "FULL"
            out["testPeriod"] = "P0Y0M"
            out.pop("test_period", None)
    return out

P112_NON_ALPHA_FIELD_SUBSTRINGS: tuple[str, ...] = (
    "_is_active", "_filer", "_status", "_flag", "company_is_active",
)


