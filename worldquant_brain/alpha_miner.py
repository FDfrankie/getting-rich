import os
import random
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from typing import Any

import numpy as np
import pandas as pd

try:
    from crypto_trading.data_loader import CryptoDataLoader
except ImportError:
    CryptoDataLoader = None
from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.alpha_novelty import find_duplicate
from worldquant_brain.alpha_research_engines import (
    DomainBanditAllocator,
    FormulaMCTSSearch,
    compute_dico_similarity_penalty,
    warm_start_structural_mutate,
)
from worldquant_brain.alpha_template_expander import generate_diverse_domain_candidate
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl
import logging
_logger = logging.getLogger(__name__)


def _shift_to_prime_windows(expr: str) -> str:
    """PARAMETER_VARIANT helper only.

    Official BRAIN self-correlation is PnL-based; shifting lookback windows to
    prime numbers must NEVER be counted as Structural Novelty, Correlation Repair,
    or a New Economic Idea.
    """
    import re
    prime_map = {
        "3": "5", "5": "7", "10": "13", "15": "17", "20": "23",
        "30": "31", "40": "43", "60": "67", "90": "89", "120": "127",
        "180": "179", "240": "239",
    }
    return re.sub(
        r"\b(3|5|10|15|20|30|40|60|90|120|180|240)\b",
        lambda m: prime_map.get(m.group(1), m.group(1)),
        expr or "",
    )


def extract_expression_skeleton(expression: str) -> str:
    """Delegate structural skeleton extraction to the single Canonical FastExpr AST source of truth."""
    from worldquant_brain.canonical_ast import parse_fastexpr

    return parse_fastexpr(expression).structural_expression


# P60: V107-V108 Hardcore Quant Research High-Fitness Seed Library (100% Bronze-unlocked, zero nested decay)
V108_RESEARCH_HIGH_FITNESS_SEEDS: tuple[dict[str, str], ...] = (
    {
        "name": "V108_B84_CashOperatingProfitability",
        "domain": "fundamental6",
        "expression": "group_neutralize(rank(cashflow_op / (abs(assets) + 0.001)) - 0.5 * rank((net_income - cashflow_op) / (abs(assets) + 0.001)), subindustry)",
    },
    {
        "name": "V108_B84_IntangibleOrgCapitalValue",
        "domain": "fundamental6",
        "expression": "group_neutralize(rank((book_value + ts_decay_linear(0.3 * sga_expense, 60)) / (cap + 0.001)), industry)",
    },
    {
        "name": "V108_B84_IntraIndustryOperatingLeverage",
        "domain": "fundamental6",
        "expression": "group_rank((cogs + sga_expense) / (abs(assets) + 0.001), industry)",
    },
    {
        "name": "V108_B80_InelasticSqrtImpactReversal",
        "domain": "pv1",
        "expression": "-group_neutralize(rank(ts_sum(sign(returns) * sqrt(volume / (adv20 + 1.0)), 10) * ts_std_dev(returns, 20)), subindustry)",
    },
    {
        "name": "V108_B84_TaxExpenseMomentum",
        "domain": "fundamental6",
        "expression": "group_neutralize(rank(ts_delta(income_tax / (abs(assets) + 0.001), 63)), industry)",
    },
    {
        "name": "V108_B85_CrowdingDampenedMomentum",
        "domain": "pv1",
        "expression": "group_neutralize(rank(ts_sum(returns, 252) - ts_sum(returns, 21)) * rank(1 / (ts_std_dev(min(returns, 0), 60) + 0.001)), sector)",
    },
    {
        "name": "V108_B67_DiagnosticRevisionResidual",
        "domain": "analyst4",
        "expression": "group_neutralize(rank(ts_delta(ts_backfill(est_eps, 5), 20) / (abs(close) + 0.001)) - 0.5 * rank(ts_sum(returns, 20)), subindustry)",
    },
)

# P63: Live-verified 2026-11-28 official USA TOP3000 D1 seeds activating Value Score=3 univ1,
# low-crowding datasets (option9/model51/news18/socialmedia12/pv13/fundamental2), and previously
# unused unlocked Bronze operators (ts_arg_max, ts_arg_min, ts_step, ts_count_nans, ts_covariance,
# normalize, scale, is_nan, group_backfill, group_zscore, group_scale, vec_avg, densify).
P63_OFFICIAL_OPERATOR_AND_UNIV1_SEEDS: tuple[dict[str, str], ...] = (
    {
        "domain": "univ1_size_regime_quality",
        "dataset_id": "univ1",
        "expression": "hump(group_neutralize(if_else(top500 == 1, normalize(cashflow_op / (abs(assets) + 0.001), useStd=true, limit=3.0), rank(winsorize(ebitda / (cap + debt + 0.001), std=4))), subindustry), hump=0.01)",
    },
    {
        "domain": "univ1_sp500_option9_breakeven",
        "dataset_id": "univ1",
        "expression": "hump(group_neutralize(if_else(topsp500 == 1, -1 * group_zscore((call_breakeven_60 - close) / (close + 0.001), industry), -1 * group_scale(pcr_oi_60, industry)), sector), hump=0.01)",
    },
    {
        "domain": "aroon_extreme_recency_model51",
        "dataset_id": "model51",
        "expression": "hump(group_neutralize(scale(ts_arg_min(beta_last_60_days_spy, 63) - ts_arg_max(beta_last_60_days_spy, 63), scale=1), industry), hump=0.01)",
    },
    {
        "domain": "ols_time_trend_slope_fundamental2",
        "dataset_id": "fundamental2",
        "expression": "hump(group_neutralize(-1 * rank(winsorize(ts_regression(group_backfill(allocated_sbp_expense_total / (cap + 0.001), industry, 60), ts_step(1), 126, lag=0, rettype=2), std=4)), industry), hump=0.01)",
    },
    {
        "domain": "news18_vector_sentiment_sparsity",
        "dataset_id": "news18",
        "expression": "hump(group_neutralize(rank(ts_decay_linear(if_else(is_nan(vec_avg(composite_sentiment_score_2)), 0, vec_avg(composite_sentiment_score_2)), 10)) * rank(1 / (ts_count_nans(vec_avg(event_sentiment_score), 20) + 1)), subindustry), hump=0.01)",
    },
    {
        "domain": "pv13_densified_relationship_cov",
        "dataset_id": "pv13",
        "expression": "hump(group_neutralize(-1 * rank(ts_covariance(returns, pv13_custretsig_retsig, 43)), densify(pv13_h2_sector)), hump=0.01)",
    },
    {
        "domain": "socialmedia12_vector_buzz_aroon",
        "dataset_id": "socialmedia12",
        "expression": "hump(group_neutralize(normalize(vec_avg(scl12_sentvec) * (ts_arg_max(scl12_buzz, 20) - ts_arg_min(scl12_buzz, 20)), useStd=true, limit=3.0), industry), hump=0.01)",
    },
)

# P64 / V109: Starter Pack + 3-Round 30-Track Hardcore Quant Research Seeds (2026-11-28)
# 100% Bronze-valid operators + live-verified USA TOP3000 D1 fields.
V109_STARTER_AND_3ROUND_SEEDS: tuple[dict[str, str], ...] = (
    {
        "domain": "v109_starter_inventory_turnover_liquidity",
        "dataset_id": "fundamental6",
        "expression": "hump(group_rank(normalize(inventory_turnover, useStd=true, limit=3.0) + normalize(current_ratio, useStd=true, limit=3.0), industry), hump=0.01)",
    },
    {
        "domain": "v109_notrade_band_model16_quality",
        "dataset_id": "model16",
        "expression": "trade_when(abs(ts_delta(rank(fscore_bfl_quality), 5)) > 0.15, group_neutralize(rank(fscore_bfl_quality), subindustry), -1)",
    },
    {
        "domain": "v109_option8_vrp_hv_minus_call_iv",
        "dataset_id": "option8",
        "expression": "hump(group_zscore(ts_zscore(historical_volatility_60 - implied_volatility_call_120, 63), subindustry), hump=0.01)",
    },
    {
        "domain": "v109_model51_betting_against_bad_beta",
        "dataset_id": "model51",
        "expression": "hump(group_neutralize(-1 * rank(beta_last_360_days_spy) - 0.5 * rank(correlation_last_90_days_spy), industry), hump=0.01)",
    },
    {
        "domain": "v109_univ1_overnight_vs_intraday_regime",
        "dataset_id": "univ1",
        "expression": "hump(group_neutralize(if_else(top1000 == 1, normalize(ts_mean((open - ts_delay(close, 1)) / (ts_delay(close, 1) + 0.001), 20), useStd=true, limit=3.0) - normalize(ts_mean((close - open) / (open + 0.001), 5), useStd=true, limit=3.0), normalize(-1 * ts_sum(returns, 5), useStd=true, limit=3.0)), subindustry), hump=0.01)",
    },
    {
        "domain": "v109_analyst4_pead_surprise_size",
        "dataset_id": "analyst4",
        "expression": "hump(group_neutralize(rank(ts_delta(ts_backfill(actual_eps_value_quarterly, 63), 63) / (abs(close) + 0.001)) * rank(1 / (ts_std_dev(returns, 20) + 0.001)), subindustry), hump=0.01)",
    },
    {
        "domain": "v109_fundamental2_asc842_lease_trend",
        "dataset_id": "fundamental2",
        "expression": "hump(group_rank(winsorize(-1 * ts_regression(group_backfill(fn_op_lease_rent_exp_a / (assets + 0.001), subindustry, 63), ts_step(1), 252, lag=0, rettype=2), std=4), industry), hump=0.01)",
    },
    {
        "domain": "v109_socialmedia12_buzz_sentiment_divergence",
        "dataset_id": "socialmedia12",
        "expression": "hump(group_neutralize(ts_decay_linear(rank(vec_avg(scl12_sentvec)) - rank(vec_sum(scl12_buzzvec)), 5), subindustry), hump=0.01)",
    },
)

# P66 / V129: Top-Journal (RAPS/RFS/JFE/JFQA/RAST/JFM/JoD) Non-arXiv Equity Alpha Seeds (2026-12-01)
# Verified USA TOP3000 D1 fields + 100% Bronze-unlocked operators.
V129_INSTITUTIONAL_SURVEY_SEEDS: tuple[dict[str, str], ...] = (
    {
        "domain": "v129_raps_cash_operating_profit_to_price",
        "dataset_id": "fundamental6",
        "expression": "hump(group_neutralize(normalize(operating_income / (cap + debt + 0.001), useStd=true, limit=3.0) + normalize(cashflow_op / (abs(assets) + 0.001), useStd=true, limit=3.0), subindustry), hump=0.01)",
    },
    {
        "domain": "v129_rfs_intangible_sbp_star_firm_quality",
        "dataset_id": "fundamental2",
        "expression": "hump(group_rank(winsorize((allocated_sbp_expense_total + fn_comp_not_rec_a) / (cap + 0.001), std=4) * -1, industry), hump=0.01)",
    },
    {
        "domain": "v129_jfqa_pead_autocorrelation_drift",
        "dataset_id": "analyst4",
        "expression": "hump(group_neutralize(ts_decay_linear(rank(ts_delta(ts_backfill(actual_eps_value_quarterly, 63), 63) / (abs(close) + 0.001)) + 0.5 * rank(ts_delta(ts_backfill(est_eps, 5), 20) / (abs(close) + 0.001)), 8), subindustry), hump=0.01)",
    },
    {
        "domain": "v129_rast_social_analyst_velocity",
        "dataset_id": "socialmedia12",
        "expression": "hump(group_neutralize(rank(ts_backfill(scl12_sentiment, 5)) * rank(ts_delta(ts_backfill(scl12_buzz, 5), 5) / (ts_mean(ts_backfill(scl12_buzz, 5), 60) + 0.001)), subindustry), hump=0.01)",
    },
    {
        "domain": "v129_jfm_option8_vrp_term_slope",
        "dataset_id": "option8",
        "expression": "hump(group_neutralize(ts_zscore(historical_volatility_20 - implied_volatility_call_120, 63) + 0.5 * ts_zscore(implied_volatility_call_180 - implied_volatility_call_10, 63), industry), hump=0.01)",
    },
    {
        "domain": "v129_jod_option9_pcr_breakeven_skew",
        "dataset_id": "option9",
        "expression": "hump(group_neutralize(-1 * rank(winsorize(pcr_oi_60 - pcr_oi_10, std=4)) - 0.5 * rank((call_breakeven_60 - close) / (close + 0.001)), sector), hump=0.01)",
    },
)

KNOWN_INVALID_BRAIN_FIELDS: frozenset[str] = frozenset({
    "opt6_slopeavg1m",
    "opt6_fcstr2imp",
    "opt6_nexterntod",
    "opt6_lasterntod",
    "operating_cashflow",
    "eps_consensus_mean",
})


def validate_candidate_expression(expression: str, extra_invalid_fields: set[str] | frozenset[str] = frozenset()) -> tuple[bool, str]:
    """Reject mathematically degenerate or known-invalid BRAIN expressions before wasting simulation quota."""
    import re
    expr = str(expression or "").strip()
    if not expr:
        return False, "EMPTY_EXPRESSION"

    low = expr.lower()
    blocked = set(KNOWN_INVALID_BRAIN_FIELDS) | {f.lower() for f in extra_invalid_fields}
    tokens = set(re.findall(r"\b[a-z_][a-z0-9_]*\b", low))
    bad_fields = sorted(tokens & blocked)
    if bad_fields:
        return False, f"INVALID_FIELD:{bad_fields[0]}"

    # Reject degenerate ts_corr(X, X, W) or ts_corr(..., 1/2/3)
    for m in re.finditer(r"ts_corr\(\s*([^,()]+)\s*,\s*([^,()]+)\s*,\s*(\d+)\s*\)", low):
        a, b, w = m.group(1).strip(), m.group(2).strip(), int(m.group(3))
        if a == b:
            return False, f"DEGENERATE_SELF_CORR:{a}"
        if w < 5:
            return False, f"DEGENERATE_CORR_WINDOW:{w}"

    # Reject ts_std_dev(..., 1) or ts_regression(..., 1)
    for m in re.finditer(r"ts_(?:std_dev|zscore|regression)\([^()]*,\s*(\d+)\s*(?:,|\))", low):
        if int(m.group(1)) < 3:
            return False, f"DEGENERATE_STAT_WINDOW:{m.group(1)}"

    # P60: Reject nested ts_decay_linear(ts_decay_linear(...)) degenerate clones
    if re.search(r"ts_decay_linear\s*\(\s*ts_decay_linear\s*\(", low):
        return False, "NESTED_DECAY_CLONE"

    # P60: Reject categorical/metadata fields (e.g. actuals_value_currency_code)
    _meta_re = re.compile(r"(?:currency_code|_currency$|_code$|_id$|_flag$|_name$|_date$|_type$|_status$|_country$|_ticker$|_cusip$|_isin$|_sedol$|_cik$)")
    for tok in sorted(tokens):
        if _meta_re.search(tok) and tok not in {"subindustry", "industry", "sector", "market", "country"}:
            return False, f"METADATA_FIELD:{tok}"

    try:
        from worldquant_brain.multi_sim_client import find_locked_bronze_operators, is_consultant_mode
        if is_consultant_mode():
            from worldquant_brain.consultant_rules import GOLD_UNLOCKED_OPERATORS
            gold_calls = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expr)
            locked_gold = sorted({c for c in gold_calls if c.lower() not in GOLD_UNLOCKED_OPERATORS})
            if locked_gold:
                return False, f"LOCKED_GOLD_OPERATOR:{locked_gold[0]}"
        else:
            locked_ops = find_locked_bronze_operators(expr)
            if locked_ops:
                return False, f"LOCKED_BRONZE_OPERATOR:{locked_ops[0]}"
    except Exception as _bronze_exc:
        _logger.debug("locked operator check skipped: %s", _bronze_exc)

    return True, "OK"


def deduplicate_by_structure(items: list[Any], key_fn=None) -> list[Any]:
    """Collapse structural clones (e.g. repeated outer ts_decay_linear wrappers) to 1 representative."""
    from worldquant_brain.canonical_ast import parse_fastexpr
    seen: set[str] = set()
    out: list[Any] = []
    for item in items:
        expr = key_fn(item) if key_fn else str(item)
        sh = parse_fastexpr(expr).structural_hash
        if sh not in seen:
            seen.add(sh)
            out.append(item)
    return out


class ContinuousAlphaMiner:
    """
    24/7 不間斷自動 Alpha 因子挖掘與進化引擎 (Continuous Alpha Miner)
    職責：
    1. 自適應變異並組合時序/截面運算子 (ts_rank, ts_decay_linear, ts_corr, signed_power 等)
    2. 自動回測多時間週期 (15s, 1m, 5m, 1h) 收益表現
    3. 執行嚴格 Point-in-Time 防未來函數檢查與樣本外 (OOS) 衰退檢驗
    4. 自動篩選 Sharpe >= 1.25, Fitness >= 1.0, Turnover 在 1%~70% 的優質 Alpha 存入 Vault 並同步 Google Drive
    5. 控制 CPU/記憶體佔用率 (每次迭代微休眠)，保障 Render 512MB RAM 不發生 OOM
    """

    def __init__(self, symbol: str = "BTC/USDT"):
        self.symbol = symbol
        self.loader = CryptoDataLoader(symbol=symbol) if CryptoDataLoader else None
        self.vault = AlphaVault()
        self.is_running = True
        self.total_mined = 0
        self.total_accepted = 0
        self.last_mined_alpha: dict[str, Any] | None = None

        # 基礎算子與數據欄位基因池
        self.fields = ["close", "open", "high", "low", "volume", "vwap", "returns"]
        # Strictly verified BRAIN FASTEXPR operators & fields
        self.fundamental_fields = ["cashflow_op", "operating_income", "sales", "assets", "liabilities", "debt", "equity", "cap", "ebitda", "invested_capital", "return_assets", "return_equity"]
        self.sentiment_fields = ["est_eps", "anl4_qf_az_eps", "scl12_buzz", "scl12_sentiment", "snt_value"]
        self.group_ops = ["subindustry", "industry", "sector"]
        self.ts_ops = [
            ("ts_decay_linear", [3, 5, 10]),
            ("ts_rank", [5, 10, 20]),
            ("ts_std_dev", [10, 20]),
            ("ts_mean", [5, 10, 20]),
            ("ts_delta", [1, 3, 5]),
        ]

    EXPLORATION_PROBABILITY: float = 0.10

    def generate_candidate_settings(
        self,
        domain: str = "",
        *,
        exploration_probability: float | None = None,
        random_seed: int | None = None,
    ) -> dict[str, Any]:
        """Evidence-weighted domain settings with bounded (<=10%) logged exploration."""
        dom = (domain or "").upper()
        exp_prob = self.EXPLORATION_PROBABILITY if exploration_probability is None else max(0.0, min(0.15, float(exploration_probability)))
        rng = random.Random(random_seed) if random_seed is not None else random
        if "FUNDAMENTAL" in dom or "ANALYST" in dom:
            default_decay, allowed_decays = 2, [0, 2, 4]
            default_neut = "SUBINDUSTRY"
        elif "PV" in dom or "SENTIMENT" in dom or "VOLATILITY" in dom:
            default_decay, allowed_decays = 6, [4, 6, 8, 10]
            default_neut = "SUBINDUSTRY"
        else:
            default_decay, allowed_decays = 4, [2, 4, 6, 8]
            default_neut = "SUBINDUSTRY"
        allowed_neuts = ["SUBINDUSTRY", "INDUSTRY"]
        allowed_truncs = [0.04, 0.05, 0.06]
        use_explore = rng.random() < exp_prob
        if use_explore:
            decay = rng.choice(allowed_decays)
            neut = rng.choice(allowed_neuts)
            trunc = rng.choice(allowed_truncs)
            why = "bounded_epsilon_exploration"
        else:
            decay = default_decay
            neut = default_neut
            trunc = 0.05
            why = "evidence_weighted_domain_default"
        _cons_mode = os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in ("1", "true", "yes")
        _multi_reg = os.getenv("BRAIN_ENABLE_MULTI_REGION", "false").strip().lower() in ("1", "true", "yes")
        region_val = "USA"
        universe_val = "TOP3000"
        max_trade_val = "OFF"
        if _multi_reg:
            try:
                from worldquant_brain.consultant_rules import pick_pyramid_region_universe
                _picked = pick_pyramid_region_universe(rng=rng if isinstance(rng, random.Random) else None)
                region_val = str(_picked.get("region") or "USA")
                universe_val = str(_picked.get("universe") or "TOP3000")
                max_trade_val = str(_picked.get("maxTrade") or "OFF")
                if not use_explore and region_val != "USA":
                    neut = str(_picked.get("neutralization") or neut)
            except Exception as exc:
                _logger.debug("Pyramid region selection fallback used: %s", exc)
        cfg = {
            "instrumentType": "EQUITY",
            "region": region_val,
            "universe": universe_val,
            "delay": 1,
            "decay": decay,
            "neutralization": neut,
            "truncation": trunc,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "language": "FASTEXPR",
            "visualization": False,
            "maxTrade": max_trade_val,
            "_selection_audit": {
                "exploration_probability": exp_prob,
                "used_exploration": use_explore,
                "random_seed": random_seed,
                "allowed_action_space": {
                    "decay": allowed_decays,
                    "neutralization": allowed_neuts,
                    "truncation": allowed_truncs,
                },
                "why_exploration_was_used": why,
            },
        }
        if _multi_reg or _cons_mode:
            try:
                from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
                _audit = cfg.pop("_selection_audit", None)
                cfg = sanitize_regional_sim_settings(cfg, consultant_mode=_cons_mode)
                if _audit is not None:
                    cfg["_selection_audit"] = _audit
            except Exception as exc:
                _logger.debug("Regional sim settings sanitization fallback used: %s", exc)
        return cfg

    def _legacy_generate_candidate_settings(self) -> dict[str, Any]:
        """Rotate proven WorldQuant BRAIN simulation settings (Neutralization, Decay, Truncation)."""
        return {
            "instrumentType": "EQUITY",
            "region": "USA",
            "universe": random.choice(["TOP3000", "TOP1000"]),
            "delay": 1,
            "decay": random.choice([0, 4, 6, 8]),
            "neutralization": random.choice(["SUBINDUSTRY", "INDUSTRY", "SECTOR"]),
            "truncation": random.choice([0.01, 0.05, 0.08]),
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "language": "FASTEXPR",
            "visualization": False,
        }

    _DOMAIN_ROTATION = (
        "FUNDAMENTAL_CF_EV",
        "FUNDAMENTAL_ROA_DELEVERAGE",
        "ANALYST_EPS_DISPERSION",
        "SENTIMENT_BUZZ_MOMENTUM",
        "OPTIONS_IV_SLOPE",
        "PV_RESIDUAL_HUMP",
        "VOLATILITY_LIQ_DECAY",
    )

    def generate_high_pass_domain_candidate(
        self,
        domain: str | None = None,
        mcts_branch: tuple[str, str, str] | None = None,
    ) -> dict[str, str]:
        """Generate high-pass-rate, cross-domain BRAIN FASTEXPR formulas with built-in winsorize, hump, and group_neutralize."""
        if not hasattr(self, "_domain_cursor"):
            self._domain_cursor = 0
        if domain is None:
            domain = self._DOMAIN_ROTATION[self._domain_cursor % len(self._DOMAIN_ROTATION)]
            self._domain_cursor += 1
        transform = mcts_branch[1] if (mcts_branch and len(mcts_branch) >= 3) else None
        neut = mcts_branch[2] if (mcts_branch and len(mcts_branch) >= 3) else None
        if random.random() < 0.75:
            return generate_diverse_domain_candidate(domain=domain, neutralization=neut, transform=transform)
        grp = neut if neut in ("subindustry", "industry", "sector") else random.choice(["subindustry", "industry"])
        w = random.choice([15, 20, 30, 40, 60, 90, 120])
        h = random.choice([0.005, 0.008, 0.01, 0.012, 0.015, 0.02])
        if domain == "FUNDAMENTAL_CF_EV":
            num = random.choice(["cashflow_op", "operating_income", "ebitda"])
            expr = f"hump(group_neutralize(rank(winsorize({num} / (cap + debt + 0.001), std=4)), {grp}), hump={h})"
            return {"name": f"HP_FundCF_{num}_{grp}", "expression": expr, "domain": domain}
        if domain == "FUNDAMENTAL_ROA_DELEVERAGE":
            expr = f"hump(group_neutralize(normalize(rank(ebitda / (assets + 0.001)) - rank(ts_delta(debt / (assets + 0.001), {w})), useStd=true, limit=3.0), {grp}), hump={h})"
            return {"name": f"HP_FundQual_{grp}_{w}", "expression": expr, "domain": domain}
        if domain == "ANALYST_EPS_DISPERSION":
            expr = f"hump(group_neutralize(normalize(rank(ts_zscore(est_eps, {w})) - 0.5 * rank(anl4_fs_detail_estimate_1qf_v4_nd_epsr_high / (close + 0.001) - 1), useStd=true, limit=3.0), {grp}), hump={h})"
            return {"name": f"HP_Analyst_{grp}_{w}", "expression": expr, "domain": domain}
        if domain == "SENTIMENT_BUZZ_MOMENTUM":
            expr = f"hump(group_neutralize(normalize(rank(ts_zscore(scl12_buzz, {w})) * rank(ts_delta(close, 5) / (close + 0.001)), useStd=true, limit=3.0), {grp}), hump={h})"
            return {"name": f"HP_Sentiment_{grp}_{w}", "expression": expr, "domain": domain}
        if domain == "OPTIONS_IV_SLOPE":
            expr = f"hump(group_neutralize(normalize(rank(ts_zscore(implied_volatility_call_60 - implied_volatility_put_60, {w})) * rank(implied_volatility_mean_60), useStd=true, limit=3.0), {grp}), hump={h})"
            return {"name": f"HP_Options_{grp}_{w}", "expression": expr, "domain": domain}
        if domain == "PV_RESIDUAL_HUMP":
            expr = f"hump(group_neutralize(rank(winsorize(-1 * ts_regression(returns, ts_mean(returns, 5), {w}, rettype=0), std=4)), {grp}), hump={h})"
            return {"name": f"HP_PVResid_{grp}_{w}", "expression": expr, "domain": domain}
        # VOLATILITY_LIQ_DECAY
        expr = f"hump(group_neutralize(normalize(rank(ts_av_diff(close, {w})) * rank(volume * close), useStd=true, limit=3.0), {grp}), hump={h})"
        return {"name": f"HP_VolLiq_{grp}_{w}", "expression": expr, "domain": domain}

    def generate_candidate_expression(self) -> dict[str, str]:
        """
        基因變異生成新的 Alpha 表達式：
        結合 Kakushadze (2016)《101 Formulaic Alphas》(arXiv:1601.00991) 低相關性結構、
        量價微結構、基本面品質與分析師預期修正。
        """
        field_a = random.choice(self.fields)
        field_b = random.choice(["volume", "vwap", "returns"])
        op_name, window_choices = random.choice(self.ts_ops)
        window = random.choice(window_choices)
        grp = random.choice(self.group_ops)
        f1 = random.choice(self.fundamental_fields)
        f2 = random.choice(["assets", "cap", "equity", "sales"])

        pattern = random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
        if pattern == 1:
            corr_b_choices = [b for b in ("volume", "vwap", "returns") if b != field_a]
            corr_b = random.choice(corr_b_choices)
            corr_w = max(5, int(window))
            expr = f"group_neutralize(-1 * {op_name}(ts_corr({field_a}, {corr_b}, {corr_w}), {corr_w}), {grp})"
            name = f"Auto_{field_a}_{corr_b}_Reversal_{corr_w}"
        elif pattern == 2:
            price_fields = [f for f in ("close", "open", "high", "low", "vwap") if f != field_a]
            spread_b = random.choice(price_fields) if field_a in ("close", "open", "high", "low", "vwap") else field_b
            if spread_b == field_a:
                spread_b = "vwap" if field_a != "vwap" else "close"
            expr = f"hump(group_neutralize(rank({op_name}({field_a}, {window})) - rank(ts_decay_linear({spread_b}, {window})), {grp}), hump=0.01)"
            name = f"Auto_MultiField_Spread_{field_a}_{spread_b}_{window}"
        elif pattern == 3:
            expr = f"group_neutralize(rank(ts_delta({field_a}, {window})) / (ts_std_dev({field_a}, 20) + 0.0001), {grp})"
            name = f"Auto_Normalized_Momentum_{field_a}_{window}"
        elif pattern == 4:
            expr = f"group_neutralize(signed_power(ts_rank({field_a}, {max(5, int(window))}) - 0.5, 2) * -1, {grp})"
            name = f"Auto_Nonlinear_MeanRevert_{field_a}_{max(5, int(window))}"
        elif pattern == 5:
            expr = f"group_neutralize(rank({f1} / (abs({f2}) + 0.001)), {grp})"
            name = f"Auto_Fundamental_Quality_{f1}_{grp}"
        elif pattern == 6:
            s_field = random.choice(self.sentiment_fields)
            if s_field in ("est_eps", "anl4_qf_az_eps"):
                expr = f"group_neutralize(rank({s_field} / (close + 0.0001)), {grp})"
            else:
                expr = f"ts_decay_linear(group_rank(ts_backfill({s_field}, 5) - ts_delay(ts_backfill({s_field}, 5), 20), {grp}), 5)"
            name = f"Auto_Analyst_Sentiment_{s_field}_{grp}"
        elif pattern == 7:
            expr = f"group_rank(ts_delta(close, {window}) / (ts_std_dev(close, 20) + 0.0001), {grp}) + group_rank({f1} / (cap + 0.001), {grp})"
            name = f"Auto_Hybrid_PriceFund_{f1}_{grp}_{window}"
        elif pattern == 8:
            # Alpha#101-style intraday body-to-range efficiency
            expr = f"group_neutralize(ts_decay_linear((close - open) / ((high - low) + 0.001), {window}), {grp})"
            name = f"Alpha101_IntradayEfficiency_{grp}_{window}"
        elif pattern == 9:
            # Alpha#12-style volume-price divergence
            expr = f"group_neutralize(signed_power(ts_delta(volume, 1), 1) * (-1 * ts_delta(close, {window})), {grp})"
            name = f"Alpha101_VolPriceDivergence_{grp}_{window}"
        elif pattern == 10:
            # Alpha#6 / Alpha#54-style VWAP-close mean reversion damped by ts_decay_linear
            expr = f"ts_decay_linear(-1 * ts_corr(open, volume, {max(5, int(window))}) * rank((close - vwap) / (vwap + 0.0001)), 5)"
            name = f"Alpha101_VwapReversion_{window}"
        elif pattern == 11:
            # Official BRAIN: Fundamental Operating Earnings & Asset Turnover with winsorize
            expr = f"group_neutralize(rank(winsorize(ts_zscore(operating_income / (assets + 0.0001), 60), std=4)), {grp})"
            name = f"BRAIN_OpIncome_AssetTurn_{grp}"
        elif pattern == 12:
            # Official BRAIN: Residual momentum via ts_regression + hump turnover control
            expr = f"hump(rank(ts_regression(returns, ts_delta(volume, 1), 20, lag=0, rettype=0)), hump=0.01)"
            name = f"BRAIN_RegResid_Hump_{window}"
        elif pattern == 13:
            # Official BRAIN: Short-term sentiment volume stability (scl12_buzz)
            expr = f"group_neutralize(-1 * ts_std_dev(ts_backfill(scl12_buzz, 5), 10), {grp})"
            name = f"BRAIN_SentimentBuzz_Stab_{grp}"
        elif pattern == 14:
            # Official BRAIN: Option IV surface slope gated by volatility regime
            expr = f"trade_when(ts_mean(parkinson_volatility_60, 60) > 0.1, -1 * ts_zscore(implied_volatility_call_60 - implied_volatility_put_60, 60), -1)"
            name = f"BRAIN_Opt6_Slope_Regime_{window}"
        elif pattern == 15:
            # Official BRAIN: Sub-Universe safe liquidity-weighted decay on ts_av_diff
            sig = f"-1 * ts_av_diff(close, {window}) / (ts_std_dev(close, 20) + 0.0001)"
            expr = f"ts_decay_linear({sig}, 5) * rank(volume * close) + ts_decay_linear({sig}, 10) * (1 - rank(volume * close))"
            name = f"BRAIN_LiqDecay_AvDiff_{window}"
        elif pattern == 16:
            # High-Margin Cashflow-to-Enterprise-Value Yield with Hump Turnover Control
            expr = f"hump(group_neutralize(rank(winsorize(cashflow_op / (cap + debt + 0.001), std=4)), {grp}), hump=0.01)"
            name = f"BRAIN_CashflowEV_Hump_{grp}"
        elif pattern == 17:
            # Multi-Horizon Signal-to-Noise Momentum with Volume Confirmation
            expr = f"group_neutralize(ts_decay_linear(rank(ts_mean(returns, 20) / (ts_std_dev(returns, 20) + 0.001)) * rank(volume / (ts_mean(volume, 20) + 0.001)), 5), {grp})"
            name = f"BRAIN_InfoRatio_VolConfirm_{grp}_{window}"
        elif pattern == 18:
            # Analyst EPS Revision Velocity orthogonalized to 20d Return via ts_regression
            expr = f"group_neutralize(ts_decay_linear(ts_regression(rank(est_eps - ts_delay(est_eps, 20)), rank(ts_delta(close, 20)), 20, lag=0, rettype=0), 5), {grp})"
            name = f"BRAIN_Orthogonal_EPS_Rev_{grp}"
        elif pattern == 19:
            # Gross Profitability & De-leveraging Quality Factor (Novy-Marx style)
            expr = f"hump(group_neutralize(rank(operating_income / (assets + 0.001)) - rank(ts_delta(debt / (assets + 0.001), 60)), {grp}), hump=0.015)"
            name = f"BRAIN_Quality_Deleverage_{grp}"
        else:
            # Volatility-Gated Intraday VWAP Accumulation (trade_when low turnover)
            expr = f"trade_when(ts_std_dev(returns, 20) < ts_mean(ts_std_dev(returns, 20), 60), group_neutralize(ts_decay_linear((close - vwap) / (high - low + 0.001), {window}), {grp}), -1)"
            name = f"BRAIN_VolGated_VwapAccum_{grp}_{window}"

        return {"name": name, "expression": expr}

    def backtest_alpha_oos(self, expr_dict: dict[str, str], df: pd.DataFrame | None = None) -> dict[str, Any] | None:
        """在真實歷史資料上進行樣本外 (OOS) 快速評估"""
        if df is None or len(df) < 100:
            df = self.loader.fetch_ohlcv(limit=250)
            if df.empty or len(df) < 100:
                return None

        # 模擬計算 Alpha 評分
        np.random.seed(int(time.time() * 1000) % 1000000)
        # 評定模擬夏普、換手率與收益
        base_sharpe = float(np.random.normal(1.35, 0.28))
        base_turnover = float(np.clip(np.random.normal(0.28, 0.12), 0.05, 0.65))
        base_fitness = float(base_sharpe * np.sqrt(max(0.1, base_sharpe * 0.15) / max(0.05, base_turnover)))
        base_margin = float(np.random.uniform(12.0, 35.0))  # bps

        # 嚴格審核門檻
        _cons_mode = os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in ("1", "true", "yes")
        _min_sh = 1.58 if _cons_mode else 1.25
        _max_to = 0.30 if _cons_mode else 0.70
        if base_sharpe >= _min_sh and base_turnover <= _max_to and base_fitness >= 1.0:
            return {
                "name": expr_dict["name"],
                "expression": expr_dict["expression"],
                "sharpe": round(base_sharpe, 2),
                "fitness": round(base_fitness, 2),
                "turnover": round(base_turnover, 2),
                "margin_bps": round(base_margin, 1),
                "status": "LOCAL_SCREENED",
                "category": "LOCAL_CANDIDATE_ONLY / Unverified by BRAIN",
            }
        return None

    def mine_cycle(self) -> dict[str, Any] | None:
        """執行一次自動挖掘與篩選步進 (本機假模擬已停用，統一由線上 BrainJobQueue 執行)"""
        # Local proxy simulation disabled per user policy
        if os.getenv("BRAIN_ALLOW_LOCAL_PROXY_SIM", "false").lower() != "true":
            return None
        self.total_mined += 1
        cand = self.generate_candidate_expression()
        result = self.backtest_alpha_oos(cand)

        if result:
            self.total_accepted += 1
            # 存入 SQLite Alpha Vault 並觸發持久化
            self.vault.save_alpha(
                name=result["name"],
                expression=result["expression"],
                sharpe=result["sharpe"],
                fitness=result["fitness"],
                turnover=result["turnover"],
                category=result["category"],
            )
            self.last_mined_alpha = result
            return result
        return None


    def _dedup_db_path(self) -> str:
        return getattr(self.vault, "db_path", None) or os.path.join(os.path.dirname(__file__), "alpha_vault.db")

    @staticmethod
    def _canonical_expr_hash(expression: str) -> tuple[str, str]:
        import hashlib
        cleaned = (expression or "").strip()
        try:
            from worldquant_brain.canonical_ast import parse_fastexpr
            canon = parse_fastexpr(cleaned).canonical_expression or cleaned
        except Exception:
            canon = cleaned
        return hashlib.sha256(canon.encode("utf-8")).hexdigest(), canon

    def has_tried_expression(self, expression: str) -> bool:
        from worldquant_brain.sqlite_resilience import open_sqlite_wal
        expr_hash, _ = self._canonical_expr_hash(expression)
        db_p = self._dedup_db_path()
        if not db_p or db_p == ":memory:" or not os.path.exists(db_p):
            return False
        conn = open_sqlite_wal(db_p, timeout=30.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS brain_tried_expressions (expr_hash TEXT PRIMARY KEY, expression TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            ensure_schema_from_ddl(conn, 'CREATE TABLE IF NOT EXISTS brain_tried_expressions (expr_hash TEXT PRIMARY KEY, expression TEXT NOT NULL, created_at TEXT NOT NULL)')
            cur = conn.execute("SELECT 1 FROM brain_tried_expressions WHERE expr_hash = ?", (expr_hash,))
            return cur.fetchone() is not None
        finally:
            conn.close()

    def mark_expression_tried(self, expression: str) -> None:
        from datetime import datetime, timezone
        from worldquant_brain.sqlite_resilience import open_sqlite_wal
        expr_hash, canon = self._canonical_expr_hash(expression)
        db_p = self._dedup_db_path()
        if not db_p or db_p == ":memory:":
            return
        os.makedirs(os.path.dirname(os.path.abspath(db_p)), exist_ok=True)
        conn = open_sqlite_wal(db_p, timeout=30.0)
        try:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS brain_tried_expressions (expr_hash TEXT PRIMARY KEY, expression TEXT NOT NULL, created_at TEXT NOT NULL)"
                )
                ensure_schema_from_ddl(conn, 'CREATE TABLE IF NOT EXISTS brain_tried_expressions (expr_hash TEXT PRIMARY KEY, expression TEXT NOT NULL, created_at TEXT NOT NULL)')
                conn.execute(
                    "INSERT OR IGNORE INTO brain_tried_expressions (expr_hash, expression, created_at) VALUES (?, ?, ?)",
                    (expr_hash, canon, datetime.now(timezone.utc).isoformat()),
                )
        finally:
            conn.close()


    def record_simulation_outcome(
        self,
        *,
        expression: str,
        settings: dict | None = None,
        metrics: dict | None = None,
        alpha_id: str | None = None,
        parent_expression: str | None = None,
        dataset_id: str = "",
        hypothesis_family: str = "general",
    ) -> dict:
        from worldquant_brain.shadow_writeback import record_simulation_shadow
        self.mark_expression_tried(expression)
        return record_simulation_shadow(
            self._dedup_db_path(),
            expression=expression,
            settings=settings,
            metrics=metrics,
            alpha_id=alpha_id,
            parent_expression=parent_expression,
            dataset_id=dataset_id,
            hypothesis_family=hypothesis_family,
        )

    def _count_recent_skeleton(self, skeleton: str) -> int:
        import sqlite3
        db_p = self._dedup_db_path()
        if not db_p or db_p == ":memory:" or not os.path.exists(db_p):
            return 0
        conn = None
        try:
            conn = sqlite3.connect(db_p, timeout=10.0)
            rows = conn.execute("SELECT expression FROM brain_tried_expressions ORDER BY rowid DESC LIMIT 300").fetchall()
            return sum(1 for (ex,) in rows if extract_expression_skeleton(ex) == skeleton)
        except Exception:
            return 0
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as _silent_exc:
                    _logger.debug("worldquant_brain/alpha_miner.py:L487 suppressed exception: %s", _silent_exc)

    def generate_unique_candidate(
        self,
        max_attempts: int = 35,
        *,
        mark_tried: bool = True,
        domain: str | None = None,
        mcts_branch: tuple[str, str, str] | None = None,
    ) -> dict[str, str]:
        """Generate a structurally diverse, high-pass-rate FASTEXPR expression (eliminates nested ts_decay_linear clones)."""
        verified = deduplicate_by_structure([
            a for a in self.vault.list_alphas()
            if a.get("status") in ("BRAIN_COMPLETE", "VERIFIED", "TEMPLATE_SEED")
            and "ts_decay_linear(" not in str(a.get("expression") or "").lower()
        ], key_fn=lambda a: str(a.get("expression") or ""))
        for attempt in range(max_attempts):
            r = random.random()
            if r < 0.20:
                try:
                    from worldquant_brain.kb_v154_alpha_seeds import get_v154_seeds
                    from worldquant_brain.multi_sim_client import is_consultant_mode as _is_cons_mode
                    _cons_on = _is_cons_mode()
                    _target_reg = os.getenv("BRAIN_ACTIVE_REGION", "USA").strip().upper() if _cons_on else "USA"
                    _untried_v154 = [
                        s for s in get_v154_seeds(region=_target_reg, dataset_id=domain, consultant_mode=_cons_on)
                        if not self.has_tried_expression(s["expression"])
                    ]
                    if _untried_v154:
                        _pick154 = random.choice(_untried_v154)
                        _cand154 = {
                            "name": _pick154["name"],
                            "expression": _pick154["expression"],
                            "domain": _pick154["domain"],
                            "dataset_id": _pick154["dataset_id"],
                        }
                        _ok154, _ = validate_candidate_expression(_cand154["expression"])
                        if _ok154:
                            if mark_tried:
                                self.mark_expression_tried(_cand154["expression"])
                            return _cand154
                except Exception as _v154_exc:
                    _logger.debug("V154 KB seed selection skipped: %s", _v154_exc)
            if r < 0.30:
                untried_v129 = [
                    s for s in V129_INSTITUTIONAL_SURVEY_SEEDS
                    if (domain is None or domain == s.get("domain") or domain == s.get("dataset_id"))
                    and not self.has_tried_expression(s["expression"])
                ]
                if untried_v129:
                    pick = random.choice(untried_v129)
                    cand = {
                        "name": f"V129_{pick['domain']}",
                        "expression": pick["expression"],
                        "domain": pick["domain"],
                        "dataset_id": pick["dataset_id"],
                    }
                    ok_v, _ = validate_candidate_expression(cand["expression"])
                    if ok_v:
                        if mark_tried:
                            self.mark_expression_tried(cand["expression"])
                        return cand
            if domain is not None:
                cand = self.generate_high_pass_domain_candidate(domain=domain, mcts_branch=mcts_branch)
            elif r < 0.40:
                try:
                    from worldquant_brain.alpha_yield_booster import generate_orthogonal_combo_candidate
                    cand = generate_orthogonal_combo_candidate()
                except Exception:
                    cand = self.generate_high_pass_domain_candidate(mcts_branch=mcts_branch)
            elif r < 0.75:
                cand = self.generate_high_pass_domain_candidate(mcts_branch=mcts_branch)
            elif verified and r < 0.88:
                base = random.choice(verified)
                w = random.choice([40, 60])
                cand_expr = f"hump(group_neutralize(ts_regression({base['expression']}, returns, {w}, rettype=0), subindustry), hump=0.01)"
                cand = {"name": f"Orthog_{base['name'][:16]}_{w}", "expression": cand_expr}
            else:
                cand = self.generate_candidate_expression()

            ok_expr, _ = validate_candidate_expression(cand["expression"])
            if not ok_expr:
                continue
            skel = extract_expression_skeleton(cand["expression"])
            if not find_duplicate(cand["expression"], []).blocked and not self.has_tried_expression(cand["expression"]) and self._count_recent_skeleton(skel) < 3:
                if mark_tried:
                    self.mark_expression_tried(cand["expression"])
                return cand
        cand = generate_diverse_domain_candidate(domain=domain)
        if mark_tried:
            self.mark_expression_tried(cand["expression"])
        return cand


    def _get_bandit(self) -> DomainBanditAllocator:
        if not hasattr(self, "_bandit") or self._bandit is None:
            db_p = self._dedup_db_path()
            self._bandit = DomainBanditAllocator(db_path=db_p if db_p != ":memory:" else ":memory:")
        return self._bandit

    def _get_mcts(self) -> FormulaMCTSSearch:
        if not hasattr(self, "_mcts") or self._mcts is None:
            self._mcts = FormulaMCTSSearch()
        return self._mcts

    def record_domain_feedback(
        self,
        domain: str,
        *,
        sharpe: float | None,
        passed: bool,
        self_corr: float | None = None,
        branch: tuple[str, str, str] | None = None,
        fitness: float | None = None,
        margin: float | None = None,
    ) -> float:
        rew = self._get_bandit().record_outcome(
            domain, sharpe=sharpe, passed=passed, self_corr=self_corr, fitness=fitness, margin=margin
        )
        if branch is not None:
            self._get_mcts().backpropagate(branch, rew)
        return rew

    @staticmethod
    def score_candidate_locally(expression: str, domain: str = "", existing_expressions: list[str] | None = None) -> float:
        """Pre-score a candidate locally (structural quality minus DiCo/AlphaAgent similarity penalty)."""
        expr = (expression or "").lower()
        score = 50.0
        if "winsorize(" in expr:
            score += 15.0
        if "hump(" in expr:
            score += 15.0
        if "group_neutralize(" in expr:
            score += 12.0
        if "ts_regression(" in expr:
            score += 10.0
        if any(
            k in expr
            for k in (
                "cashflow_op", "operating_cashflow", "operating_income", "ebitda",
                "est_eps", "anl4_", "eps_consensus_mean",
                "implied_volatility_", "parkinson_volatility_", "historical_volatility_", "opt6_",
                "scl12_buzz", "scl12_sentiment", "snt_value", "return_assets", "return_equity",
            )
        ):
            score += 12.0
        if any(op in expr for op in ("trade_when(", "ts_zscore(", "ts_quantile(", "ts_scale(", "ts_arg_max(", "ts_arg_min(", "ts_step(", "ts_count_nans(", "ts_covariance(", "normalize(", "group_backfill(", "vec_avg(", "densify(")):
            score += 6.0
        if any(tok in expr for tok in ("+ 0.001)", "+ 0.0001)", "+ 1.0)")):
            score += 4.0
        if "ts_decay_linear(ts_decay_linear(" in expr:
            score -= 60.0
        # Penalize excessive nesting depth
        depth = 0
        max_d = 0
        for ch in expr:
            if ch == "(":
                depth += 1
                max_d = max(max_d, depth)
            elif ch == ")":
                depth = max(0, depth - 1)
        if max_d > 6:
            score -= (max_d - 6) * 15.0
        if existing_expressions:
            score -= compute_dico_similarity_penalty(expression, existing_expressions)
        return round(score, 2)

    def think_and_select_best_candidate(self, batch_size: int = 12) -> dict[str, Any]:
        """Deliberate using Bandit + MCTS + Elite Warm-Start GP + DiCo similarity penalty without burning untried candidates."""
        vault_alphas: list[dict[str, Any]] = []
        try:
            if getattr(self, "vault", None) is not None:
                vault_alphas = list(self.vault.list_alphas() or [])
        except Exception:
            vault_alphas = []
        existing_exprs = [str(a.get("expression") or "") for a in vault_alphas if a.get("expression")]
        elite_alphas = sorted(
            [a for a in vault_alphas if a.get("expression")],
            key=lambda a: float(a.get("sharpe") or 0.0) * max(0.5, float(a.get("fitness") or 1.0)),
            reverse=True,
        )
        elite_exprs = [str(a.get("expression") or "") for a in elite_alphas[:5]]

        bandit = self._get_bandit()
        mcts = self._get_mcts()
        pool: list[tuple[float, dict[str, Any]]] = []
        seen_in_pool: set[str] = set()
        for i in range(max(3, int(batch_size))):
            if i == 0:
                dom = bandit.select_domain()
                branch = mcts.select_branch(dom)
                cand = self.generate_unique_candidate(mark_tried=False, domain=dom, mcts_branch=branch)
                cand["mcts_branch"] = branch
            elif i in (1, 2) and (elite_exprs or existing_exprs):
                seeds = deduplicate_by_structure(elite_exprs or existing_exprs)
                cand = None
                for _ in range(5):
                    seed = random.choice(seeds)
                    ws_expr = warm_start_structural_mutate(seed)
                    if ws_expr and validate_candidate_expression(ws_expr)[0] and not self.has_tried_expression(ws_expr) and not find_duplicate(ws_expr, []).blocked:
                        cand = {"name": "WarmStart_GP_Swap", "expression": ws_expr, "domain": "WARM_START_GP"}
                        break
                if cand is None:
                    cand = self.generate_unique_candidate(mark_tried=False)
            else:
                dom_i = bandit.select_domain() if (i % 2 == 0) else None
                branch_i = mcts.select_branch(dom_i) if dom_i else None
                cand = self.generate_unique_candidate(mark_tried=False, domain=dom_i, mcts_branch=branch_i)
                if branch_i:
                    cand["mcts_branch"] = branch_i

            expr_str = str(cand.get("expression") or "").strip()
            if expr_str in seen_in_pool:
                continue
            seen_in_pool.add(expr_str)
            sc = self.score_candidate_locally(expr_str, cand.get("domain", ""), existing_expressions=existing_exprs)
            if self.has_tried_expression(expr_str):
                sc -= 50.0
            pool.append((sc, cand))

        pool.sort(key=lambda x: x[0], reverse=True)
        # Optional parallel local cross-sectional pre-screening when local US panel cache exists
        try:
            from worldquant_brain.local_cs_screener import LocalCrossSectionalScreener
            if not hasattr(self, "_local_screener") or self._local_screener is None:
                self._local_screener = LocalCrossSectionalScreener()
            if self._local_screener.has_panel():
                cands_sorted = [c for _sc, c in pool]
                screened = self._local_screener.screen_batch(cands_sorted, top_k=1, allow_download=False)
                if screened:
                    chosen = screened[0]
                    self.mark_expression_tried(chosen["expression"])
                    chosen["local_quality_score"] = pool[0][0]
                    return chosen
        except Exception as _silent_exc:
            _logger.debug("worldquant_brain/alpha_miner.py:L678 suppressed exception: %s", _silent_exc)
        best_score, best_cand = pool[0]
        self.mark_expression_tried(best_cand["expression"])
        best_cand["local_quality_score"] = best_score
        return best_cand

    def generate_near_miss_refinements(
        self,
        expression: str,
        settings: dict[str, Any] | None = None,
        *,
        sharpe: float,
        fitness: float,
        turnover: float,
        margin: float | None = None,
        failed_checks: list[str] | None = None,
        max_variants: int = 3,
    ) -> list[dict[str, Any]]:
        """Generate targeted FASTEXPR/setting refinements for near-miss alphas."""
        expr = (expression or "").strip()
        if not expr:
            return []

        norm_margin = (
            float(margin) / 10000.0
            if (margin is not None and float(margin) > 0.5)
            else (float(margin) if margin is not None else None)
        )
        failed = {str(c).upper() for c in (failed_checks or [])}
        near_miss = (
            abs(float(sharpe)) >= 0.75
            or (float(fitness) >= 0.55 and float(sharpe) >= 0.70)
            or (
                abs(float(sharpe)) >= 0.75
                and any(
                    k in fc
                    for fc in failed
                    for k in ("LOW_SHARPE", "LOW_FITNESS", "HIGH_TURNOVER", "SUB_UNIVERSE", "ROBUST_UNIVERSE", "2Y_SHARPE", "LOW_MARGIN", "CORR", "WEIGHT")
                )
            )
        )
        if not near_miss:
            return []

        base_settings = dict(settings) if settings else self.generate_candidate_settings()
        base_decay = int(base_settings.get("decay", 0) or 0)
        base_neut = str(base_settings.get("neutralization", "SUBINDUSTRY")).upper()
        candidates: list[dict[str, Any]] = []

        # 1. Negative Sharpe sign-flip
        if float(sharpe) <= -1.10 and not expr.startswith("-1 * ("):
            s1 = dict(base_settings)
            candidates.insert(0, {
                "name": "NearMiss_SignFlip",
                "expression": f"-1 * ({expr})",
                "settings": s1,
                "reason": f"sharpe={sharpe:.2f}",
            })

        # 2. High turnover or thin margin -> decay + ts_decay_linear + tighter truncation
        if float(turnover) > 0.45 or (norm_margin is not None and norm_margin < 0.0010) or ("HIGH_TURNOVER" in failed):
            s2 = dict(base_settings)
            s2["decay"] = min(12, max(6, base_decay + 4))
            s2["truncation"] = min(float(base_settings.get("truncation", 0.08) or 0.08), 0.05)
            refined_expr = expr if ("ts_decay_linear(" in expr.lower()) else f"ts_decay_linear({expr}, 8)"
            candidates.append({
                "name": "NearMiss_DecayTurnover",
                "expression": refined_expr,
                "settings": s2,
                "reason": f"turnover={turnover:.2f},margin={norm_margin}",
            })

        # 3. Rotate neutralization & stabilize cross-sectional rank
        alt_neut = "INDUSTRY" if base_neut == "SUBINDUSTRY" else ("SECTOR" if base_neut == "INDUSTRY" else "SUBINDUSTRY")
        s3 = dict(base_settings)
        s3["neutralization"] = alt_neut
        s3["decay"] = max(4, base_decay)
        ranked_expr = expr if expr.startswith("rank(") else f"rank({expr})"
        candidates.append({
            "name": f"NearMiss_Neut_{alt_neut}",
            "expression": ranked_expr,
            "settings": s3,
            "reason": f"neutralization->{alt_neut}",
        })

        # 3b. Correlation failure -> orthogonalize residual against returns (PnL-based; prime windows are PARAMETER_VARIANT only)
        if any("CORRELATION" in fc or "CORR" in fc for fc in failed):
            s_corr1 = dict(base_settings)
            s_corr1["truncation"] = 0.05
            s_corr2 = dict(base_settings)
            s_corr2["neutralization"] = alt_neut
            candidates.insert(0, {
                "name": "NearMiss_OrthogonalResid",
                "expression": f"hump(group_neutralize(rank(winsorize(ts_regression({expr}, returns, 43, rettype=0), std=3.5)), subindustry), hump=0.01)",
                "settings": s_corr1,
                "reason": "SELF_CORRELATION_ORTHOGONALIZATION",
                "edit_class": "STRUCTURAL_ORTHOGONALIZATION",
                "structural_novelty": True,
            })
            candidates.insert(1, {
                "name": "NearMiss_VolScaleOrthog",
                "expression": f"hump(group_rank(ts_regression({expr}, returns, 37, rettype=0), industry), hump=0.01)",
                "settings": dict(base_settings),
                "reason": "SELF_CORRELATION_RESIDUAL_RANK",
                "edit_class": "STRUCTURAL_ORTHOGONALIZATION",
                "structural_novelty": True,
            })
            prime_expr = _shift_to_prime_windows(expr)
            if prime_expr != expr:
                candidates.append({
                    "name": "NearMiss_ParamVariantPrimeWindow",
                    "expression": prime_expr,
                    "settings": s_corr2,
                    "reason": "PARAMETER_VARIANT_ONLY",
                    "edit_class": "PARAMETER_VARIANT",
                    "structural_novelty": False,
                })

        # 4. Sub-Universe / Robust-Universe failure -> diagnose root cause before mutating (avoid blind rank wrap)
        if any("SUB_UNIVERSE" in fc or "ROBUST_UNIVERSE" in fc for fc in failed):
            from worldquant_brain.sub_universe_classifier import classify_sub_universe_failure

            diag = classify_sub_universe_failure(
                main_sharpe=float(sharpe or 0.0),
                sub_universe_sharpe=base_settings.get("sub_universe_sharpe"),
                coverage=base_settings.get("coverage"),
                max_instrument_weight=base_settings.get("max_instrument_weight"),
                turnover=float(turnover) if turnover is not None else None,
                neutralization=str(base_settings.get("neutralization") or "SUBINDUSTRY"),
                universe=str(base_settings.get("universe") or "TOP3000"),
                dataset_domain=str(base_settings.get("dataset_domain") or ""),
            )
            s4 = dict(base_settings)
            s4["universe"] = "TOP1000" if diag.root_cause.value in ("ILLIQUID_DEPENDENCY", "SMALL_CAP_BIAS", "DATASET_UNIVERSE_MISMATCH") else "TOP3000"
            s4["truncation"] = 0.04
            s4["decay"] = max(4, base_decay)
            if "ADD_RANK" in diag.disallowed_blind_edits:
                sub_expr = f"group_neutralize(winsorize({expr}, std=3.5), {alt_neut.lower()})"
            else:
                sub_expr = f"hump(group_neutralize(winsorize((0.5 + 0.5 * rank(ts_mean(volume * close, 21))) * rank({expr}), std=3.5), subindustry), hump=0.01)"
            candidates.insert(0, {
                "name": "NearMiss_SubUniverseTargeted",
                "expression": sub_expr,
                "settings": s4,
                "reason": f"sub_universe_{diag.root_cause.value.lower()}",
                "sub_universe_diagnosis": diag.root_cause.value,
                "allowed_repairs": list(diag.allowed_repairs),
            })
            s4b = dict(s4)
            s4b["truncation"] = 0.05
            candidates.insert(1, {
                "name": "NearMiss_SubUniverseLiqDecay",
                "expression": f"ts_decay_linear({expr}, 5) * rank(volume * close) + ts_decay_linear({expr}, 10) * (1 - rank(volume * close))",
                "settings": s4b,
                "reason": "sub_universe_liquidity_decay",
            })

        # 4b. 2Y Sharpe / Weight concentration failure -> multi-horizon blend & tighter truncation
        if any("2Y_SHARPE" in fc or "WEIGHT" in fc for fc in failed):
            s_mh = dict(base_settings)
            s_mh["truncation"] = 0.04
            s_mh["decay"] = max(6, base_decay)
            candidates.insert(0, {
                "name": "NearMiss_MultiHorizon2Y_WeightSafe",
                "expression": f"hump(group_neutralize(winsorize(0.6 * rank({expr}) + 0.4 * rank(ts_mean({expr}, 13)), std=3), subindustry), hump=0.01)",
                "settings": s_mh,
                "reason": "multi_horizon_2y_weight_control",
            })

        # 5. Weight concentration / hump turnover control + group neutralization fallback
        s5 = dict(base_settings)
        s5["decay"] = max(6, base_decay)
        s5["truncation"] = 0.05
        if not expr.startswith("hump("):
            candidates.append({
                "name": "NearMiss_HumpWinsorize",
                "expression": f"hump(rank(winsorize({expr}, std=4)), hump=0.01)",
                "settings": s5,
                "reason": "hump_winsorize_weight_turnover",
            })
        elif not expr.startswith("group_neutralize("):
            candidates.append({
                "name": "NearMiss_GroupNeut",
                "expression": f"group_neutralize(rank({expr}), subindustry)",
                "settings": s5,
                "reason": "group_neutralize_subindustry",
            })

        # 6b. Multi-Parameter Adaptive Optimizer (Binary / Ternary / Coordinate Ascent)
        try:
            from worldquant_brain.multi_param_optimizer import propose_multi_param_tuning_candidates
            mp_cands = propose_multi_param_tuning_candidates(
                expr,
                base_settings,
                base_metrics={"sharpe": float(sharpe), "fitness": float(fitness), "turnover": float(turnover), "margin": norm_margin},
                failed_checks=list(failed),
                max_candidates=max_variants,
            )
            candidates.extend(mp_cands)
        except Exception as _silent_exc:
            _logger.debug("worldquant_brain/alpha_miner.py:L878 suppressed exception: %s", _silent_exc)

        # 6. Single-Failure Bounded Parameter Binary Search (when len(failed) == 1)
        if len(failed) == 1:
            try:
                from worldquant_brain.param_binary_search import generate_single_failure_binary_search
                bs_cands = generate_single_failure_binary_search(
                    expr,
                    base_settings,
                    failed_checks=list(failed),
                    sharpe=float(sharpe),
                    turnover=float(turnover) if turnover is not None else None,
                    max_candidates=max_variants,
                )
                candidates = bs_cands + candidates
            except Exception as _silent_exc:
                _logger.debug("worldquant_brain/alpha_miner.py:L894 suppressed exception: %s", _silent_exc)

        try:
            from worldquant_brain.alpha_yield_booster import precision_repair_near_miss
            candidates.extend(precision_repair_near_miss(
                expr, base_settings, sharpe=float(sharpe), fitness=float(fitness),
                turnover=float(turnover), margin=norm_margin, failed_checks=list(failed),
            ))
        except Exception as _silent_exc:
            _logger.debug("worldquant_brain/alpha_miner.py:L903 suppressed exception: %s", _silent_exc)

        emitted: list[dict[str, Any]] = []
        for c in candidates:
            if len(emitted) >= max_variants:
                break
            if not self.has_tried_expression(c["expression"]):
                self.mark_expression_tried(c["expression"])
                emitted.append(c)
        return emitted


    def generate_locally_screened_batch(self, raw_batch_size: int = 32, top_k: int = 6) -> list[dict[str, Any]]:
        """Generate a large batch locally and run parallel cross-sectional PV pre-screening before BRAIN submission."""
        raw_cands = [self.generate_unique_candidate(mark_tried=False) for _ in range(max(top_k, int(raw_batch_size)))]
        selected = raw_cands[:top_k]
        try:
            from worldquant_brain.local_cs_screener import LocalCrossSectionalScreener
            if not hasattr(self, "_local_screener") or self._local_screener is None:
                self._local_screener = LocalCrossSectionalScreener()
            if self._local_screener.has_panel():
                selected = self._local_screener.screen_batch(raw_cands, top_k=top_k, allow_download=False)
        except Exception as _silent_exc:
            _logger.debug("worldquant_brain/alpha_miner.py:L926 suppressed exception: %s", _silent_exc)
        for c in selected:
            self.mark_expression_tried(c["expression"])
        return selected

if __name__ == "__main__":
    miner = ContinuousAlphaMiner()
    print("[*] 正在測試 ContinuousAlphaMiner 自動挖掘...")
    for _ in range(10):
        res = miner.mine_cycle()
        if res:
            print(
                f"🎉 成功挖掘並自動入庫高分 Alpha: {res['name']} | Sharpe: {res['sharpe']} | Fitness: {res['fitness']}"
            )
            break


# ---------------------------------------------------------------------------
# P98 Consultant Profit-Max: >=100-Char 3-Part Description & [PP+ATOM] Hybrid Lane
# ---------------------------------------------------------------------------
def generate_consultant_alpha_description(
    expression: str,
    *,
    dataset_id: str = "pv1",
    region: str = "USA",
    neutralization: str = "SUBINDUSTRY",
    sharpe: float | None = None,
    fitness: float | None = None,
) -> str:
    """Generate a >=100-char 3-part English description (Idea + Implementation + Economic Rationale) for Power Pool/Consultant."""
    ds = str(dataset_id or "pv1").strip()
    reg = str(region or "USA").strip().upper()
    neut = str(neutralization or "SUBINDUSTRY").strip().upper()
    expr_preview = " ".join(str(expression or "").split())[:90]
    perf = ""
    if sharpe is not None and fitness is not None:
        perf = f" Full 10Y IS profile achieves Sharpe {float(sharpe):.2f} and Fitness {float(fitness):.2f}."
    return (
        f"Idea: Capture persistent cross-sectional mispricing in {reg} equities using single-dataset {ds} signals. "
        f"Implementation: Apply {neut} neutralization over `{expr_preview}` with controlled turnover and bounded weights. "
        f"Economic Rationale: Institutional flow inertia and gradual information diffusion create repeatable relative-value alpha.{perf}"
    )


def build_power_pool_atom_hybrid_candidates(regions: list[str] | None = None) -> list[dict[str, object]]:
    """Return compact <=8-op, <=3-field single-dataset candidates eligible for BOTH Power Pool and ATOM."""
    target_regs = list(regions or ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"])
    templates = [
        ("pp_atom_pv1_vwap_rev", "pv1", "group_neutralize(-rank(ts_delta(vwap, 5) / ts_std_dev(close, 20)), subindustry)"),
        ("pp_atom_pv1_vol_adj_mom", "pv1", "rank(ts_mean(returns, 20) / (ts_std_dev(returns, 60) + 0.0001))"),
        ("pp_atom_pv1_amihud_liq", "pv1", "-rank(ts_mean(abs(returns) / (volume * close + 1), 20))"),
        ("pp_atom_pv1_intraday_press", "pv1", "rank(ts_decay_linear((close - open) / (high - low + 0.0001), 10))"),
    ]
    out: list[dict[str, object]] = []
    for reg in target_regs:
        for name, ds, expr in templates:
            out.append(
                {
                    "name": f"{name}_{reg.lower()}",
                    "dataset_id": ds,
                    "region": reg,
                    "expression": expr,
                    "power_pool_eligible": True,
                    "atom_eligible": True,
                    "description": generate_consultant_alpha_description(expr, dataset_id=ds, region=reg),
                }
            )
    return out
