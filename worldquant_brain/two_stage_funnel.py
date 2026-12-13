"""RL-Guided Two-Stage Alpha Discovery Funnel with Reference DB Repulsion & Attraction.

Design principles:
  1. Reference DB (`funnel_reference_db`) is for RL learning & directional guidance,
     NEVER for re-mining old seeds:
       - REJECTED / SUBMIT_FAILED records train negative RL rewards and act as
         repulsion zones (new formulas too structurally similar are skipped).
       - PASSED / SUBMITTED records train positive RL rewards for (dataset, probe)
         selection, while blocking parameter-only clones of already-submitted alphas.
  2. Immediate In-Session Near-Miss Refinement:
       - When a Stage-1 simulation lands a NEAR_MISS (|Sharpe| >= 0.90), fine-tuning
         variants are queued immediately in the current session (not re-mined from
         historical DB later).
  3. UCB1 Contextual Bandit RL (`funnel_rl_policy`) balances exploring fresh
     (dataset, probe) pairs and exploiting high-yield directions.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import math
import re

_logger = logging.getLogger(__name__)
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.multi_sim_client import (
    DEFAULT_SIM_SETTINGS,
    default_neutralization_for_dataset,
    default_sim_profile_for_dataset,
    is_consultant_mode,
    min_decay_for_expression,
)

GOLD_REGION_WHITELIST: frozenset[str] = frozenset({
    "USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN",
})
LOCKED_GM_REGIONS: frozenset[str] = frozenset({"KOR", "TWN", "HKG"})
_USA_ONLY_SEED_DATASETS: frozenset[str] = frozenset({
    "socialmedia8", "socialmedia12", "model16", "model51", "option8", "option9",
    "news12", "news18", "pv13", "fundamental2",
})

# Curated v8 multi-field economic hypothesis seeds grounded in official BRAIN Data Explorer & Research Papers 01-14.
# Every expression uses strictly verified Bronze-unlocked operators (66-op whitelist) and live USA TOP3000 D1 fields.
V8_ECONOMIC_HYPOTHESIS_SEEDS: tuple[dict[str, Any], ...] = (
    # --- P36 GOLD-MEDAL & AGONALPHA SPECTACULAR SEEDS (USA TOP3000 D1, 100% Bronze 66-op compliant) ---
    {
        "name": "p36_gold_roe_trend_126",
        "dataset_id": "fundamental6",
        "expression": "group_rank(ts_rank(operating_income / (equity + 0.001), 126), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 0,
        "truncation": 0.08,
        "nanHandling": "ON",
    },
    {
        "name": "p36_gold_fcf_yield_126",
        "dataset_id": "fundamental6",
        "expression": "group_rank(ts_rank(cashflow_op / (equity + 0.001), 126), industry)",
        "neutralization": "INDUSTRY",
        "universe": "TOP3000",
        "decay": 0,
        "truncation": 0.08,
        "nanHandling": "ON",
    },
    {
        "name": "p36_gold_roe_asset_turn_mix_126",
        "dataset_id": "fundamental6",
        "expression": "0.5 * group_rank(ts_rank(operating_income / (equity + 0.001), 126), subindustry) + 0.5 * group_rank(ts_rank(sales / (assets + 0.001), 126), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 0,
        "truncation": 0.08,
        "nanHandling": "ON",
    },
    {
        "name": "p36_gold_fund_analyst_hybrid_126",
        "dataset_id": "analyst4",
        "expression": "0.5 * group_rank(ts_rank(operating_income / (equity + 0.001), 126), subindustry) + 0.5 * group_rank(ts_rank(est_eps / (close + 0.001), 126), industry)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 2,
        "truncation": 0.08,
        "nanHandling": "ON",
    },
    {
        "name": "p36_agon_vol_stability_88er8JAl",
        "dataset_id": "pv1",
        "expression": "-ts_std_dev(volume / (adv20 + 1.0), 40)",
        "neutralization": "INDUSTRY",
        "universe": "TOP3000",
        "decay": 2,
        "truncation": 0.05,
        "nanHandling": "OFF",
    },
    {
        "name": "p36_agon_iv_spread_180_A17q5RdR",
        "dataset_id": "option8",
        "expression": "ts_mean(ts_backfill(implied_volatility_call_180 - implied_volatility_put_180, 60), 40)",
        "neutralization": "INDUSTRY",
        "universe": "TOP3000",
        "decay": 0,
        "truncation": 0.08,
        "nanHandling": "ON",
    },

    # --- P33 EMPIRICAL TOP-20 WINNER FAMILIES (from 2,134-Alpha forensic sort + official BRAIN KB fixes) ---
    # Family B (58JQGZ7n Sharpe=1.78, Fit=1.45, ONLY failed Sub-Univ 0.59<0.77) -> Official KB Liquidity-Weighted Dual Decay + TOP1000/TOP500 + outer rank()
    {
        "name": "p33_58JQGZ7n_subuniv_top1000",
        "dataset_id": "socialmedia12",
        "expression": "group_neutralize(rank(-1 * ts_std_dev(ts_backfill(scl12_buzz, 5), 8)), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP1000",
        "decay": 2,
    },
    {
        "name": "p33_58JQGZ7n_subuniv_liq_dual_decay",
        "dataset_id": "socialmedia12",
        "expression": "ts_decay_linear(group_neutralize(rank(-1 * ts_std_dev(ts_backfill(scl12_buzz, 5), 8)), subindustry), 5) * rank(volume * close) + ts_decay_linear(group_neutralize(rank(-1 * ts_std_dev(ts_backfill(scl12_buzz, 5), 8)), subindustry), 10) * (1 - rank(volume * close))",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 0,
    },
    {
        "name": "p33_58JQGZ7n_subuniv_top500_w10",
        "dataset_id": "socialmedia12",
        "expression": "group_neutralize(rank(-1 * ts_std_dev(ts_backfill(scl12_buzz, 5), 10)), industry)",
        "neutralization": "INDUSTRY",
        "universe": "TOP500",
        "decay": 2,
    },
    # Family A (P05o9gqw Sharpe=1.67, Fit=1.02, TO=22.18%, Margin=7.52bps — ALREADY passes Fit & TO!)
    {
        "name": "p33_P05o9gqw_unsystematic90_reg60",
        "dataset_id": "model51",
        "expression": "rank(ts_regression(ts_backfill(unsystematic_risk_last_90_days, 20), returns, 60, lag=2, rettype=0))",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    {
        "name": "p33_P05o9gqw_unsystematic360_top1000",
        "dataset_id": "model51",
        "expression": "rank(ts_regression(ts_backfill(unsystematic_risk_last_360_days, 20), returns, 60, lag=2, rettype=0))",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP1000",
        "decay": 4,
    },
    {
        "name": "p33_P05o9gqw_unsystematic60_reg60_ind",
        "dataset_id": "model51",
        "expression": "rank(ts_regression(ts_backfill(unsystematic_risk_last_60_days, 20), returns, 60, lag=2, rettype=0))",
        "neutralization": "INDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    # Family C (wpoRn25p Sharpe=1.85, Fit=0.99, TO=57.12% & rK7dNQRa Sharpe=1.94, TO=92.32%) -> Official KB trade_when(volume>adv20, ..., -1) + Decay 6/8
    {
        "name": "p33_wpoRn25p_trade_when_vol",
        "dataset_id": "pv1",
        "expression": "trade_when(volume > adv20, signed_power(ts_rank(close, 5) - 0.5, 2) * -1, -1)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    {
        "name": "p33_wpoRn25p_decay8_top1000",
        "dataset_id": "pv1",
        "expression": "signed_power(ts_rank(close, 5) - 0.5, 2) * -1",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP1000",
        "decay": 8,
    },
    {
        "name": "p33_rK7dNQRa_trade_when_intraday_rev",
        "dataset_id": "pv1",
        "expression": "trade_when(volume > adv20, -group_neutralize(ts_decay_linear((close - open) / ((high - low) + 0.001), 5), sector), -1)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP1000",
        "decay": 6,
    },
    {
        "name": "p33_P05M7vpq_trade_when_vol_idio",
        "dataset_id": "model51",
        "expression": "trade_when(volume > adv20, rank(ts_backfill(unsystematic_risk_last_360_days, 20) - last_diff_value(ts_backfill(unsystematic_risk_last_360_days, 20), 1)), -1)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 6,
    },
    # P41 (KB-430 Playbook v3.0): Curated Bronze-unlocked USA TOP3000 D1 high-yield & low-corr families
    {
        "name": "p41_goodwill_accruals_low_to",
        "dataset_id": "fundamental6",
        "expression": "-ts_backfill(zscore(ts_backfill(goodwill, 60) / ts_backfill(sales, 60)), 65) * rank(ts_backfill(fn_accrued_liab_a, 65))",
        "neutralization": "INDUSTRY",
        "universe": "TOP3000",
        "decay": 10,
    },
    {
        "name": "p41_goodwill_cap_bucket_low_to",
        "dataset_id": "fundamental6",
        "expression": "-group_rank(ts_mean(ts_backfill(goodwill, 60), 252) / ts_mean(ts_backfill(sales, 60), 252), densify(bucket(rank(cap), range=\"0.1, 0.9, 0.1\")))",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    {
        "name": "p41_ev_ebitda_quality_prod",
        "dataset_id": "fundamental6",
        "expression": "group_rank(-rank(ts_backfill(enterprise_value, 60) / ts_backfill(ebitda, 60)), subindustry) * group_rank(ts_backfill(ebitda, 60) / ts_backfill(assets, 60), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    {
        "name": "p41_intangible_ts_corr252",
        "dataset_id": "fundamental6",
        "expression": "-group_rank(ts_corr(ts_delta(ts_backfill(fnd6_intan, 60), 252), ts_delta(close, 252) / ts_delay(close, 252), 252), industry)",
        "neutralization": "INDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    {
        "name": "p41_semivariance_30d_cap_neut",
        "dataset_id": "pv1",
        "expression": "group_neutralize(power(ts_std_dev(abs(returns) - returns, 30), 2) - power(ts_std_dev(abs(returns) + returns, 30), 2), densify(bucket(rank(cap), range=\"0.1, 1, 0.1\")))",
        "neutralization": "INDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    {
        "name": "p41_return_quality_sector_min20",
        "dataset_id": "pv1",
        "expression": "group_rank(ts_mean(returns - group_mean(returns, volume, densify(sector)), 20) / (ts_std_dev(returns, 20) + 0.0001), densify(sector))",
        "neutralization": "SECTOR",
        "universe": "TOP3000",
        "decay": 2,
    },
    {
        "name": "p41_assets_cap_delta2_z20",
        "dataset_id": "fundamental6",
        "expression": "group_rank(ts_zscore(ts_delta(ts_backfill(assets, 60) / cap, 2), 20), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    # P32 LIVE-EVIDENCE PRIORITY SEEDS (un-frozen from 9ql2kwdx Sharpe=0.98@0.47%TO, P05M7vpq Sharpe=2.06@101%TO, blaKrN1p Sharpe=-0.91@11.9%TO)
    {
        "name": "p32_rescue_9ql2kwdx_pcr_slope_d0",
        "dataset_id": "option9",
        "expression": "group_neutralize(-rank(ts_backfill(pcr_oi_30, 5) - ts_backfill(pcr_oi_360, 5)), sector)",
        "neutralization": "SECTOR",
        "universe": "TOP3000",
        "decay": 0,
    },
    {
        "name": "p32_rescue_9ql2kwdx_pcr_slope_top1000",
        "dataset_id": "option9",
        "expression": "group_neutralize(-rank(ts_backfill(pcr_oi_30, 5) - ts_backfill(pcr_oi_360, 5)), sector)",
        "neutralization": "SECTOR",
        "universe": "TOP1000",
        "decay": 0,
    },
    {
        "name": "p32_rescue_P05M7vpq_idio_decay4",
        "dataset_id": "model51",
        "expression": "ts_decay_linear(rank(ts_backfill(unsystematic_risk_last_360_days, 20) - last_diff_value(ts_backfill(unsystematic_risk_last_360_days, 20), 1)), 4)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 4,
    },
    {
        "name": "p32_rescue_P05M7vpq_idio_decay8",
        "dataset_id": "model51",
        "expression": "ts_decay_linear(rank(ts_backfill(unsystematic_risk_last_360_days, 20) - last_diff_value(ts_backfill(unsystematic_risk_last_360_days, 20), 1)), 8)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP3000",
        "decay": 6,
    },
    {
        "name": "p32_rescue_blaKrN1p_corr360_flip",
        "dataset_id": "model51",
        "expression": "-winsorize(ts_rank(ts_backfill(correlation_last_360_days_spy, 5), 120), std=4)",
        "neutralization": "SUBINDUSTRY",
        "universe": "TOP1000",
        "decay": 2,
    },
    {
        "name": "p32_rescue_Jj82WNl2_corr60_flip",
        "dataset_id": "model51",
        "expression": "-winsorize(ts_rank(ts_backfill(correlation_last_60_days_spy, 5), 120), std=4)",
        "neutralization": "INDUSTRY",
        "universe": "TOP1000",
        "decay": 2,
    },
    # model51 (Systematic Risk Metrics, 96% coverage — P05M7vpq family)
    {
        "name": "v8_model51_beta_term_slope",
        "dataset_id": "model51",
        "expression": "group_neutralize(rank(ts_backfill(beta_last_30_days_spy, 5) - ts_backfill(beta_last_360_days_spy, 5)), industry)",
        "neutralization": "INDUSTRY",
        "decay": 2,
    },
    {
        "name": "v8_model51_beta_term_rev",
        "dataset_id": "model51",
        "expression": "group_neutralize(-rank(ts_backfill(beta_last_30_days_spy, 5) - ts_backfill(beta_last_360_days_spy, 5)), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
    },
    {
        "name": "v8_model51_idio_risk_shift",
        "dataset_id": "model51",
        "expression": "group_neutralize(rank(ts_backfill(unsystematic_risk_last_30_days, 5) - ts_backfill(unsystematic_risk_last_360_days, 5)), industry)",
        "neutralization": "INDUSTRY",
        "decay": 4,
    },
    {
        "name": "v8_model51_idio_rev_low_to",
        "dataset_id": "model51",
        "expression": "ts_decay_linear(rank(ts_backfill(unsystematic_risk_last_360_days, 20) - last_diff_value(ts_backfill(unsystematic_risk_last_360_days, 20), 5)), 8)",
        "neutralization": "SUBINDUSTRY",
        "decay": 6,
    },
    {
        "name": "v8_model51_corr_regime_shift",
        "dataset_id": "model51",
        "expression": "group_neutralize(rank(ts_backfill(correlation_last_30_days_spy, 5) - ts_backfill(correlation_last_360_days_spy, 5)), sector)",
        "neutralization": "SECTOR",
        "decay": 2,
    },
    # option9 (Options Analytics, 98% coverage)
    {
        "name": "v8_option9_pcr_term_slope",
        "dataset_id": "option9",
        "expression": "group_neutralize(-rank(ts_backfill(pcr_oi_30, 5) - ts_backfill(pcr_oi_360, 5)), sector)",
        "neutralization": "SECTOR",
        "decay": 2,
    },
    {
        "name": "v8_option9_pcr_short_vs_all",
        "dataset_id": "option9",
        "expression": "group_neutralize(-ts_zscore(ts_backfill(pcr_oi_30, 5) / (ts_backfill(pcr_oi_all, 5) + 0.01), 60), sector)",
        "neutralization": "SECTOR",
        "decay": 4,
    },
    {
        "name": "v8_option9_breakeven_skew",
        "dataset_id": "option9",
        "expression": "group_neutralize(rank((ts_backfill(call_breakeven_10, 2) - close) / (close + 0.001) - (close - ts_backfill(put_breakeven_10, 2)) / (close + 0.001)), sector)",
        "neutralization": "SECTOR",
        "decay": 4,
    },
    # socialmedia8 (100% coverage, only 17k alphas)
    {
        "name": "v8_social8_sent_vol_divergence",
        "dataset_id": "socialmedia8",
        "expression": "group_neutralize(rank(ts_backfill(snt_social_value_fast_d1, 5)) - rank(ts_backfill(snt_social_volume_fast_d1, 5)), industry)",
        "neutralization": "INDUSTRY",
        "decay": 4,
    },
    {
        "name": "v8_social8_value_zscore_smooth",
        "dataset_id": "socialmedia8",
        "expression": "group_neutralize(ts_decay_linear(ts_zscore(ts_backfill(snt_social_value, 5), 60), 5), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 2,
    },
    # socialmedia12 (99% coverage, Matrix + Vector)
    {
        "name": "v8_social12_slow_news_paper02",
        "dataset_id": "socialmedia12",
        "expression": "group_neutralize(ts_decay_linear(rank(ts_backfill(scl12_sentiment, 5)) - rank(returns), 5), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 2,
    },
    {
        "name": "v8_social12_vec_sent_stability",
        "dataset_id": "socialmedia12",
        "expression": "group_neutralize(ts_mean(vec_avg(scl12_sentvec), 20) / (ts_std_dev(vec_avg(scl12_sentvec), 20) + 0.05), industry)",
        "neutralization": "INDUSTRY",
        "decay": 2,
    },
    {
        "name": "v8_social12_buzz_vol_stability",
        "dataset_id": "socialmedia12",
        "expression": "group_neutralize(-ts_std_dev(ts_backfill(scl12_buzz, 5), 20), industry)",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    # news18 (RavenPack 90% coverage Vectors)
    {
        "name": "v8_news18_vec_analyst_rec_chg",
        "dataset_id": "news18",
        "expression": "group_neutralize(ts_decay_linear(rank(ts_backfill(vec_avg(nws18_ghc_lna), 5)), 8), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
    },
    {
        "name": "v8_news18_vec_narrative_impact",
        "dataset_id": "news18",
        "expression": "group_neutralize(ts_decay_linear(rank(ts_backfill(vec_avg(nws18_nip), 5)), 8), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
    },
    # Research Papers 04, 08, 09, 12 & Bronze Official Examples
    {
        "name": "v8_paper09_goodwill_burden",
        "dataset_id": "fundamental6",
        "expression": "group_rank(-ts_backfill(goodwill / (abs(sales) + 0.001), 60), industry)",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    {
        "name": "v8_paper04_bronze_ev_cashflow",
        "dataset_id": "fundamental6",
        "expression": "group_rank(-ts_zscore(ts_backfill(enterprise_value / (abs(cashflow) + 0.001), 60), 63), industry)",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    {
        "name": "v8_paper08_good_bad_semivar",
        "dataset_id": "pv1",
        "expression": "group_neutralize(rank(ts_mean(if_else(returns > 0, returns * returns, 0), 20) - ts_mean(if_else(returns < 0, returns * returns, 0), 20)), subindustry)",
        "neutralization": "MARKET",
        "decay": 2,
    },
    {
        "name": "v8_bronze_est_ptp_fcf_corr",
        "dataset_id": "analyst4",
        "expression": "group_neutralize(-ts_corr(ts_backfill(est_ptp, 5), ts_backfill(est_fcf, 5), 120), industry)",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    {
        "name": "v8_liq_bucket_cashflow_assets",
        "dataset_id": "fundamental6",
        "expression": "group_neutralize(rank(ts_backfill(cashflow_op / (abs(assets) + 0.001), 60)), densify(bucket(rank(volume), range=\"0, 1, 0.1\")))",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    # v9 model16 100%-coverage derivative fields
    {
        "name": "v9_model16_analyst_rev_deriv",
        "dataset_id": "model16",
        "expression": "group_neutralize(ts_decay_linear(rank(analyst_revision_rank_derivative), 5), industry)",
        "neutralization": "INDUSTRY",
        "decay": 2,
    },
    {
        "name": "v9_model16_cashflow_eff_deriv",
        "dataset_id": "model16",
        "expression": "group_rank(cashflow_efficiency_rank_derivative, industry)",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    {
        "name": "v9_model16_earnings_cert_spread",
        "dataset_id": "model16",
        "expression": "group_neutralize(rank(earnings_certainty_rank_derivative) + rank(cashflow_efficiency_rank_derivative), subindustry)",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    {
        "name": "v9_model16_composite_delta20",
        "dataset_id": "model16",
        "expression": "group_neutralize(ts_zscore(composite_factor_score_derivative, 60), industry)",
        "neutralization": "INDUSTRY",
        "decay": 2,
    },
    # v9 pv13 supply-chain & competitor network centrality + pv13 extra grouping
    {
        "name": "v9_pv13_customer_return_sig",
        "dataset_id": "pv13",
        "expression": "group_neutralize(ts_decay_linear(rank(ts_backfill(pv13_custretsig_retsig, 5)), 5), densify(pv13_h2_sector))",
        "neutralization": "SECTOR",
        "decay": 2,
    },
    {
        "name": "v9_pv13_competitor_pagerank_rev",
        "dataset_id": "pv13",
        "expression": "group_neutralize(-rank(ts_backfill(pv13_com_page_rank, 20)) * rank(ts_delta(close, 5) / (close + 0.001)), densify(pv13_1l_scibr))",
        "neutralization": "INDUSTRY",
        "decay": 4,
    },
    {
        "name": "v9_pv13_hits_authority_mom",
        "dataset_id": "pv13",
        "expression": "group_neutralize(rank(ts_backfill(pv13_com_rk_au, 20)) * rank(ts_zscore(returns, 20)), densify(pv13_h2_sector))",
        "neutralization": "SECTOR",
        "decay": 4,
    },
    # v9 option8 97-98% IV/HV volatility risk premium & term structure
    {
        "name": "v9_option8_iv_hv_risk_premium",
        "dataset_id": "option8",
        "expression": "group_neutralize(rank(ts_backfill(implied_volatility_call_120, 2) / (ts_backfill(historical_volatility_90, 2) + 0.001)), sector)",
        "neutralization": "SECTOR",
        "decay": 2,
    },
    {
        "name": "v9_option8_iv_term_structure",
        "dataset_id": "option8",
        "expression": "group_neutralize(-rank(ts_backfill(implied_volatility_call_10, 2) / (ts_backfill(implied_volatility_call_180, 2) + 0.001)), sector)",
        "neutralization": "SECTOR",
        "decay": 4,
    },
    # v9 news12 85-97% event signals
    {
        "name": "v9_news12_max_up_ret_smooth",
        "dataset_id": "news12",
        "expression": "group_neutralize(ts_decay_linear(rank(ts_backfill(news_max_up_ret, 5)), 8), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
    },
    {
        "name": "v9_news12_vec_prez4l_speed",
        "dataset_id": "news12",
        "expression": "group_neutralize(ts_decay_linear(-rank(ts_backfill(vec_avg(nws12_prez_4l), 5)), 8), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
    },
    # v9 fundamental2 65% XBRL footnote hidden compensation signal
    {
        "name": "v9_fnd2_unrec_sbc_ratio",
        "dataset_id": "fundamental2",
        "expression": "group_rank(-ts_backfill(fn_comp_not_rec_a / (abs(assets) + 0.001), 60), industry)",
        "neutralization": "INDUSTRY",
        "decay": 0,
    },
    # --- P42 (KB v78 Ch.70-71 Wave 1-3 Orthogonal Bronze-Safe Seeds + Live Page 1-2 Rescue) ---
    {
        "name": "p42_wave1_pv1_signed_return_asymmetry",
        "dataset_id": "pv1",
        "expression": "group_neutralize(-rank(ts_decay_linear(ts_mean(max(returns, 0) - max(-returns, 0), 20) / (ts_std_dev(returns, 20) + 0.001), 5)), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 6,
    },
    {
        "name": "p42_wave2_fnd6_short_vs_long_leverage",
        "dataset_id": "fundamental6",
        "expression": "group_rank(-ts_rank(ts_backfill(debt_st, 60) / (ts_backfill(debt_lt, 60) + cap), 126), subindustry)",
        "neutralization": "SUBINDUSTRY",
        "decay": 0,
    },
    {
        "name": "p42_wave2_fnd6_intangible_adj_bm",
        "dataset_id": "fundamental6",
        "expression": "group_rank(ts_scale(ts_backfill(equity, 60) / cap, 120), industry) + 0.5 * group_rank(ts_scale(ts_backfill(operating_income, 60) / cap, 120), subindustry)",
        "neutralization": "INDUSTRY",
        "decay": 2,
    },
    {
        "name": "p42_wave2_fnd6_freshness_weighted_cashflow",
        "dataset_id": "fundamental6",
        "expression": "group_rank(ts_rank(ts_backfill(cashflow_op, 60) / cap, 126), subindustry) * (1 / (1 + days_from_last_change(cashflow_op) / 21))",
        "neutralization": "SUBINDUSTRY",
        "decay": 2,
    },
    {
        "name": "p42_wave3_opt8_ivs_plus_divs_30d",
        "dataset_id": "option8",
        "expression": "group_neutralize(ts_decay_linear(0.5 * rank(ts_backfill(implied_volatility_call_30, 5) - ts_backfill(implied_volatility_put_30, 5)) + 0.5 * rank(ts_delta(ts_backfill(implied_volatility_call_30, 5) - ts_backfill(implied_volatility_put_30, 5), 5)), 5), industry)",
        "neutralization": "INDUSTRY",
        "decay": 6,
    },
    {
        "name": "p42_wave3_opt9_log_vrp_horizon_aligned",
        "dataset_id": "option9",
        "expression": "group_neutralize(ts_decay_linear(rank(log((ts_backfill(implied_volatility_call_30, 5) + 0.001) / (ts_backfill(historical_volatility_20, 5) + 0.001))), 5), industry)",
        "neutralization": "INDUSTRY",
        "decay": 6,
    },
    {
        "name": "p42_wave3_opt8_call_breakeven20_stabilized",
        "dataset_id": "option8",
        "expression": "ts_decay_linear(group_rank(ts_scale(ts_backfill(call_breakeven_20, 5) / cap, 120), industry), 5)",
        "neutralization": "INDUSTRY",
        "decay": 6,
    },
    {
        "name": "p42_wave3_opt8_parkinson_term_stabilized",
        "dataset_id": "option8",
        "expression": "ts_decay_linear(group_scale(zscore(ts_delta(ts_backfill(parkinson_volatility_10, 5), 252)) - zscore(ts_delta(ts_backfill(parkinson_volatility_10, 5), 20)), subindustry), 8)",
        "neutralization": "INDUSTRY",
        "decay": 8,
    },
)

# P41 (Live P40 2026-11-23 20:30 A/B audit):
# - Unblocked live-confirmed 7-PASS winners: accumulated_amortization_finite_intangibles (3q0Kzd5X: 1.50/1.13),
#   allocated_sbp_expense_total (3q0KzL7Q: 1.41/1.04), accumulated_depreciation_depletion_amortization_ppne (O0WLoamY: 1.33/0.96).
# - Block live-confirmed 0/9 dead-weight footnote noise (Sharpe 0.64-0.80, Fitness 0.35-0.47, DD 12-15%).
OBSCURE_FOOTNOTE_SUBSTRINGS: tuple[str, ...] = (
    "statutory_tax_rate",
    "useful_life",
    "exercisable_options",
    "avg_exercise_price",
    "valuation_allowance",
    "diluted_shares_outstanding_adjustment",
    "avg_diluted_sharesout",
    "exclusion_count",
    "deferred_income_tax",
)


def is_obscure_footnote_field(field_name: str) -> bool:
    low = str(field_name or "").lower()
    return any(tok in low for tok in OBSCURE_FOOTNOTE_SUBSTRINGS)


# P40 (KB-304 + P39 live audit):
# - Purged live-confirmed negative-Sharpe / ultra-low-TO legacy probes: last_revision, ts_av_diff60, cap_norm_gauss.
# - Promoted cap_ts126_grp_rank champion family (live P39 Pages 3-6: 16/16 positive, Sharpe 1.40-2.10, Fitness 0.91-1.57)
#   plus KB-304 verified Bronze-safe templates (quantile_ts_rank, ts_scale, group_zscore, small_and_stable, delta4_sector,
#   ts_zscore_252, double_excess_ts_resid, group_backfill_ts252, group_scale_delta_diff).
# - Every probe strictly passes find_locked_bronze_operators() == [].
# P41 (KB-430 Playbook v3.0 + Live P40 2026-11-23 20:30 A/B proof):
# - Promoted cap_ts120_scale_ind to #1 (2/6 7-PASS: 3q0Kzd5X 1.50/1.13, 3q0KzL7Q 1.41/1.04) + cap_ts120_scale_sub.
# - Purged un-neutralized cap_ts252_quantile (0/9 PASS, TO 20-26%, DD up to 14.84%).
# - Removed '+ 0.001' from cap/close denominators to eliminate 15/15 unit compatibility warnings.
# - Added KB-430 empirical SC-breaker probes: cap_av_diff60_grp_rank, cap_multi_win_prod, cap_delta2_zscore20_sub, cap_spow05_scale120.
STAGE1_PROBES: tuple[tuple[str, str], ...] = (
    ("cap_ts120_scale_ind", "group_rank(ts_scale(ts_backfill({f}, 20) / cap, 120), industry)"),
    ("cap_ts126_grp_rank", "group_rank(ts_rank(ts_backfill({f}, 20) / cap, 126), subindustry)"),
    ("cap_ts120_scale_sub", "group_rank(ts_scale(ts_backfill({f}, 20) / cap, 120), subindustry)"),
    ("cap_av_diff60_grp_rank", "group_rank(ts_av_diff(ts_backfill({f}, 20) / cap, 60), subindustry)"),
    ("cap_multi_win_prod", "group_rank(ts_rank(ts_backfill({f}, 20) / cap, 60), industry) * group_rank(ts_rank(ts_backfill({f}, 20) / cap, 120), industry)"),
    ("cap_delta2_zscore20_sub", "ts_decay_linear(group_rank(ts_zscore(ts_delta(ts_backfill({f}, 20) / cap, 2), 20), subindustry), 5)"),
    ("cap_spow05_scale120", "signed_power(group_zscore(ts_scale(ts_backfill({f}, 20) / cap, 120), industry), 0.5)"),
    ("cap_ts63_grp_zscore", "group_zscore(winsorize(ts_rank(ts_backfill({f}, 20) / cap, 63), std=4), subindustry)"),
    ("cap_ts252_zscore_rank", "rank(ts_zscore(ts_backfill({f}, 20) / cap, 252))"),
    ("ts126_grp_rank", "group_rank(ts_rank(ts_backfill({f}, 20), 126), subindustry)"),
    ("rreonlgn_combo_eps", "group_rank(ts_rank(ts_backfill({f}, 20) / cap, 126), subindustry) + 0.5 * group_rank(ts_rank(est_eps / close, 126), industry)"),
    ("small_and_stable_hump", "hump(-rank(ts_backfill({f}, 20)) * rank(ts_std_dev(ts_backfill({f}, 20), 30)), hump=0.0008)"),
    ("delta4_sector_neut", "ts_decay_linear(group_neutralize(-ts_delta(ts_backfill({f}, 20), 4), sector), 5)"),
    ("double_excess_ts_resid", "group_zscore(ts_regression(ts_regression(ts_backfill({f}, 20), ts_mean(returns - group_mean(returns, 1, market), 5), 60, lag=0, rettype=0), ts_mean(returns - group_mean(returns, 1, market), 120), 120, lag=0, rettype=0), subindustry)"),
    ("group_backfill_ts252", "group_backfill(ts_rank(ts_backfill({f}, 20) / cap, 252), subindustry, 63, std=2)"),
    ("group_scale_delta_diff", "group_scale(zscore(ts_delta(ts_backfill({f}, 20), 252)) - zscore(ts_delta(ts_backfill({f}, 20), 20)), subindustry)"),
    ("last_diff_surprise", "group_neutralize(rank(winsorize((ts_backfill({f}, 20) - last_diff_value(ts_backfill({f}, 20), 90)) / (abs(last_diff_value(ts_backfill({f}, 20), 90)) + 0.001), std=4)), industry)"),
    ("rank_bf", "rank(winsorize(ts_backfill({f}, 20), std=4))"),
    ("zscore60", "winsorize(ts_zscore(ts_backfill({f}, 20), 60), std=4)"),
    ("grp_zscore", "winsorize(group_zscore(ts_backfill({f}, 20), industry), std=4)"),
    ("grp_delta20", "group_rank(ts_delta(ts_backfill({f}, 20), 20), subindustry)"),
    ("tsrank120", "group_rank(ts_rank(ts_backfill({f}, 20), 120), industry)"),
    ("decay5_bf", "ts_decay_linear(rank(winsorize(ts_backfill({f}, 20), std=4)), 5)"),
    ("spow_rank", "signed_power(rank(ts_backfill({f}, 20)) - 0.5, 2)"),
    ("cap_bucket_neut", "group_neutralize(rank(ts_backfill({f}, 20)), densify(bucket(rank(cap), range=\"0, 1, 0.1\")))"),
    ("reg_resid60", "rank(ts_regression(ts_backfill({f}, 20), returns, 60, lag=0, rettype=0))"),
    ("cap_resid60", "rank(ts_regression(rank(ts_backfill({f}, 20)), log(cap + 1.0), 60, lag=0, rettype=0))"),
    ("grp_scale_sub", "group_scale(ts_zscore(ts_backfill({f}, 20), 60), subindustry)"),
    ("hump_decay10", "hump(group_neutralize(ts_decay_linear(rank(ts_backfill({f}, 20)), 10), industry), hump=0.0008)"),
    ("ev_cf_rank63", "group_rank(-ts_zscore(ts_backfill({f}, 20), 63), industry)"),
    ("liq_bucket_neut", "group_neutralize(rank(ts_backfill({f}, 20)), densify(bucket(rank(volume), range=\"0, 1, 0.1\")))"),
    ("kth_sparse90", "group_rank(kth_element({f}, 90, k=1, ignore=\"NaN 0\"), industry)"),
    ("is_ladder_boost", "group_neutralize(rank(ts_backfill({f}, 20)) / (1.5 - rank(ts_backfill({f}, 20))), subindustry)"),
)


def _format_probe(template: str, raw_field: str) -> str:
    if raw_field.startswith("VEC:"):
        base_f = f"vec_avg({raw_field[4:]})"
    else:
        base_f = raw_field
    return template.format(f=base_f)

_DEFAULT_STAGE2_NEUTRALIZATIONS: tuple[str, ...] = (
    ("CROWDING", "SUBINDUSTRY", "FAST", "SLOW", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "INDUSTRY", "SECTOR", "STATISTICAL", "MARKET")
    if os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in {"1", "true", "yes"}
    else ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET")
)
_env_neuts = [
    tok.strip().upper()
    for tok in os.getenv("BRAIN_STAGE2_NEUTRALIZATIONS", "").split(",")
    if tok.strip()
]
STAGE2_NEUTRALIZATIONS: tuple[str, ...] = tuple(_env_neuts) if _env_neuts else _DEFAULT_STAGE2_NEUTRALIZATIONS
_UNAVAILABLE_NEUT_RE = re.compile(
    r"Neutralization\s+([A-Z0-9_]+)\s+is\s+not\s+available",
    re.IGNORECASE,
)
STAGE2_DECAYS: tuple[int, ...] = (0, 4, 8, 15)
STAGE2_TRUNCATIONS: tuple[float, ...] = (0.05, 0.08, 0.10)


_LOG_WINDOWS: tuple[int, ...] = (5, 20, 60, 120, 252)
_TS_WIN_RE = re.compile(r"\b(ts_(?:zscore|rank|delta|mean|std_dev|av_diff|decay_linear|corr|regression)\s*\([^()]*?,\s*)(\d+)(\s*(?:,|\)))")
_FIELD_IN_BF_RE = re.compile(
    r"ts_backfill\(\s*((?:vec_(?:avg|sum|max|min|stddev|count|range)\s*\([^)]*\))|[A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)


def _field_family_prefix(raw_field: str) -> str:
    """Group related fields (e.g., news18_sent_7d / news18_sent_30d) by prefix for early-stopping."""
    f = str(raw_field or "").strip()
    if f.upper().startswith("VEC:"):
        f = f[4:]
    else:
        m_vec = re.match(r"^vec_(?:avg|sum|max|min|stddev|count|range)\s*\(([^)]+)\)$", f, re.IGNORECASE)
        if m_vec:
            f = m_vec.group(1).strip()
    parts = [tok for tok in f.lower().split("_") if tok]
    if len(parts) >= 2:
        return "_".join(parts[:2])
    return parts[0] if parts else ""


def _extract_primary_field(expression: str) -> str:
    m = _FIELD_IN_BF_RE.search(expression or "")
    return m.group(1) if m else ""


_TS_OP_HEAD_RE = re.compile(r"\b(ts_(?:zscore|rank|delta|mean|std_dev|av_diff|decay_linear|corr|regression))\s*\(")


def _log_window_variants(expression: str, *, prefer_larger: bool = False) -> list[str]:
    """Generate integer-only logarithmic window jump variants for nested ts_* operators."""
    expr = expression or ""
    m = _TS_OP_HEAD_RE.search(expr)
    if not m:
        return []
    # Find matching closing paren for this ts_* call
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
            last_comma = idx
        idx += 1
    if depth != 0 or last_comma < 0:
        return []
    # Scan top-level comma-separated arguments after first comma for an integer literal window
    args_span = expr[m.end() : idx]
    win_start = win_end = cur_w = -1
    cur_depth = 0
    seg_start = 0
    for pos, ch in enumerate(args_span + ","):
        if ch == "(":
            cur_depth += 1
        elif ch == ")":
            cur_depth -= 1
        elif ch == "," and cur_depth == 0:
            if seg_start > 0:
                raw_arg = args_span[seg_start:pos]
                stripped = raw_arg.strip()
                if stripped.isdigit():
                    lead = len(raw_arg) - len(raw_arg.lstrip())
                    win_start = m.end() + seg_start + lead
                    win_end = win_start + len(stripped)
                    cur_w = int(stripped)
                    break
            seg_start = pos + 1
    if cur_w < 0:
        return []
    targets = [w for w in _LOG_WINDOWS if w != cur_w and (not prefer_larger or w > cur_w)]
    out: list[str] = []
    for w in targets[:3]:
        replaced = expr[:win_start] + str(w) + expr[win_end:]
        if replaced != expr:
            out.append(replaced)
    return out

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _sim_hash(expression: str, settings: Mapping[str, Any]) -> str:
    from worldquant_brain.canonical_ast import parse_fastexpr

    raw_decay = settings.get("decay")
    decay_val = int(raw_decay) if raw_decay is not None else 4
    raw_trunc = settings.get("truncation")
    trunc_val = round(float(raw_trunc), 4) if raw_trunc is not None else 0.08
    raw_delay = settings.get("delay")
    delay_val = int(raw_delay) if raw_delay is not None else 1

    norm = {
        "expr": parse_fastexpr(expression).canonical_expression,
        "region": str(settings.get("region") or "USA").strip().upper(),
        "neutralization": str(settings.get("neutralization") or "SUBINDUSTRY").strip().upper(),
        "decay": decay_val,
        "truncation": trunc_val,
        "universe": str(settings.get("universe") or "TOP3000").strip().upper(),
        "delay": delay_val,
        "maxTrade": str(settings.get("maxTrade") or "OFF").strip().upper(),
        "simulationMode": str(settings.get("simulationMode") or "FULL").strip().upper(),
    }
    return hashlib.sha256(json.dumps(norm, sort_keys=True).encode("utf-8")).hexdigest()


def _structural_skeleton(expression: str) -> str:
    """Delegate structural skeleton extraction to Canonical FastExpr AST."""
    from worldquant_brain.canonical_ast import parse_fastexpr

    return parse_fastexpr(expression).normalized_expression


def _token_set(expression: str) -> frozenset[str]:
    return frozenset(t.lower() for t in _TOKEN_RE.findall(str(expression or "")))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def generate_kb304_corr_breaker_variants(
    expression: str,
    base_settings: Mapping[str, Any],
    *,
    max_variants: int = 6,
) -> list[dict[str, Any]]:
    """P41 (KB-430): Deterministic Bronze-safe operator-family & SC-breaker swaps to break SELF/PROD correlation."""
    expr = str(expression or "").strip()
    if not expr:
        return []
    sett = dict(base_settings or {})
    out: list[dict[str, Any]] = []
    seen: set[str] = {expr}

    def _add(cand_expr: str, reason: str, overrides: Mapping[str, Any] | None = None) -> None:
        c = cand_expr.strip()
        if not c or c in seen or len(out) >= max_variants:
            return
        seen.add(c)
        c_sett = dict(sett)
        if overrides:
            c_sett.update(dict(overrides))
        out.append({"expression": c, "settings": c_sett, "reason": reason})

    # 1. Time-series operator family swap: ts_rank -> ts_scale / ts_zscore / ts_quantile
    if "ts_rank(" in expr:
        _add(expr.replace("ts_rank(", "ts_scale(", 1), "p40_corr_swap_ts_scale")
        _add(expr.replace("ts_rank(", "ts_zscore(", 1), "p40_corr_swap_ts_zscore")
        _add(expr.replace("ts_rank(", "ts_quantile(", 1), "p40_corr_swap_ts_quantile")

    # 2. Cross-sectional operator family swap: rank -> quantile / zscore
    if re.search(r"(?<![A-Za-z0-9_])rank\(", expr):
        _add(re.sub(r"(?<![A-Za-z0-9_])rank\(", "quantile(", expr, count=1), "p40_corr_swap_quantile")
        _add(re.sub(r"(?<![A-Za-z0-9_])rank\(", "zscore(", expr, count=1), "p40_corr_swap_zscore")

    # 3. Vector aggregation swap (Bronze-safe): vec_avg -> vec_sum
    if "vec_avg(" in expr:
        _add(expr.replace("vec_avg(", "vec_sum(", 1), "p40_corr_swap_vec_sum")

    # 4. Grouping swap: subindustry -> cap decile bucket
    if "subindustry" in expr:
        _add(
            expr.replace("subindustry", "densify(bucket(rank(cap), range=\"0, 1, 0.1\"))", 1),
            "p40_corr_swap_cap_bucket",
            {"neutralization": "INDUSTRY"},
        )

    # 5. P41 (KB #371): Empirical SC breakers (ts_av_diff60 cuts SC 0.7+ -> <0.60; signed_power 0.45; multi-window product SC=0.523)
    if "ts_delta(" in expr:
        _add(expr.replace("ts_delta(", "ts_av_diff(", 1), "p41_corr_swap_ts_av_diff")
    elif "ts_rank(" in expr:
        _add(expr.replace("ts_rank(", "ts_av_diff(", 1), "p41_corr_swap_ts_av_diff")
    _add(
        f"signed_power(rank({expr}) - 0.5, 0.45)",
        "p41_corr_signed_power_045",
    )
    _add(
        f"group_rank(ts_rank({expr}, 60), industry) * group_rank(ts_rank({expr}, 120), industry)",
        "p41_corr_multi_window_prod",
        {"decay": 15},
    )
    # 6. Bronze-safe residualization against returns (ts_regression rettype=0)
    _add(
        f"group_rank(ts_regression({expr}, returns, 120, lag=0, rettype=0), industry)",
        "p40_corr_ts_reg_resid120",
    )
    return out[:max_variants]


def _negate_expression(expr: str) -> str:
    s = str(expr).strip()
    if s.startswith("-(") and s.endswith(")"):
        return s[2:-1].strip()
    if s.startswith("-"):
        return s[1:].strip()
    return f"-({s})"


def compute_subuniverse_sharpe_cutoff(
    alpha_sharpe: float,
    alpha_universe_size: int = 3000,
    subuniverse_size: int = 2000,
) -> float:
    """Official WorldQuant BRAIN Sub-Universe Sharpe cutoff (KB 6568644868375):
    subuniverse_sharpe >= 0.75 * sqrt(subuniverse_size / alpha_universe_size) * alpha_sharpe.
    """
    if alpha_universe_size <= 0 or subuniverse_size <= 0:
        return 0.0
    return round(0.75 * math.sqrt(float(subuniverse_size) / float(alpha_universe_size)) * float(alpha_sharpe), 4)


NON_RESCUABLE_CHECKS: tuple[str, ...] = (
    "LOW_UNIVERSE",
    "COVERAGE",
    "DEAD",
    "NO_DATA",
    "SYNTAX",
    "ERROR",
)


def classify_verdict(
    result: Mapping[str, Any],
    *,
    min_sharpe: float = 1.25,
    min_fitness: float = 1.00,
    min_turnover: float = 0.01,
    max_turnover: float = 0.70,
    near_miss_sharpe: float = 1.15,
    near_miss_min_fitness: float | None = None,
    near_miss_min_turnover: float | None = None,
    near_miss_max_turnover: float | None = None,
    near_miss_min_margin: float | None = None,
    near_miss_max_failed_checks: int | None = None,
) -> tuple[str, str]:
    """Multi-factor delay-aware classification into (PASSED | NEAR_MISS | REJECTED, reason)."""
    sharpe = result.get("sharpe")
    fitness = result.get("fitness")
    turnover = result.get("turnover")
    margin = result.get("margin")
    checks_passed = bool(result.get("checks_passed", False))
    failed_checks = [str(c).upper() for c in (result.get("failed_checks") or []) if c]
    sett = result.get("settings") if isinstance(result.get("settings"), Mapping) else {}
    delay = int(sett["delay"]) if sett.get("delay") is not None else 1

    if sharpe is None or fitness is None or turnover is None:
        return "REJECTED", str(result.get("error") or "MISSING_METRICS")

    is_cons = os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in ("1", "true", "yes")
    reg = str(sett.get("region") or "USA").strip().upper() or "USA"
    eff_max_turnover = float(max_turnover)
    cons_min_sharpe = float(min_sharpe)
    if is_cons and delay != 0:
        try:
            from worldquant_brain.consultant_rules import get_region_profile
            prof = get_region_profile(reg)
            eff_max_turnover = min(eff_max_turnover, float(prof.max_turnover))
        except Exception:
            eff_max_turnover = min(eff_max_turnover, 0.40 if reg == "IND" else 0.30)
        cons_min_sharpe = max(cons_min_sharpe, 1.58)

    eff_min_sharpe = (3.49 if reg == "CHN" else 2.69) if delay == 0 else cons_min_sharpe
    eff_min_fitness = 1.50 if delay == 0 else float(min_fitness)  # Official BRAIN KB 14220836385687
    eff_nm_sharpe = max(float(near_miss_sharpe), 1.80) if delay == 0 else float(near_miss_sharpe)

    sh = float(sharpe)
    fit = float(fitness)
    raw_to = float(turnover)
    to = raw_to / 100.0 if 2.0 < raw_to <= 100.0 else raw_to
    norm_margin = (
        float(margin) / 10000.0
        if (margin is not None and float(margin) > 0.5)
        else (float(margin) if margin is not None else None)
    )

    reasons: list[str] = []
    if sh < eff_min_sharpe:
        if is_cons and delay != 0 and sh >= float(min_sharpe):
            reasons.append(f"SHARPE_BELOW_CONSULTANT_1.58({sh:.2f}<{eff_min_sharpe:.2f})")
        else:
            reasons.append(f"LOW_SHARPE({sh:.2f}<{eff_min_sharpe:.2f})")
    if fit < eff_min_fitness:
        reasons.append(f"LOW_FITNESS({fit:.2f}<{eff_min_fitness:.2f})")
    if not (min_turnover <= to <= eff_max_turnover):
        if is_cons and delay != 0 and eff_max_turnover < to <= float(max_turnover):
            reasons.append(f"TURNOVER_ABOVE_VALUE_FACTOR({to:.3f}>{eff_max_turnover:.2f})")
        else:
            reasons.append(f"TURNOVER_OUT_OF_RANGE({to:.3f})")
    min_pass_margin = float(os.getenv("BRAIN_MIN_MARGIN", "0.0005") or "0.0005")
    if is_cons:
        min_pass_margin = max(0.0005, min_pass_margin)
    if norm_margin is not None and norm_margin < min_pass_margin:
        reasons.append(f"LOW_MARGIN({norm_margin:.5f})")
    if not checks_passed:
        reasons.append("FAILED_CHECKS(" + (",".join(failed_checks) if failed_checks else "UNKNOWN") + ")")

    if not reasons:
        return "PASSED", "QUALIFIED"

    # Multi-factor NEAR_MISS eligibility (P14 tight gate: only genuinely rescuable seeds enter Stage 2)
    max_fc = int(
        os.getenv("BRAIN_NEAR_MISS_MAX_FAILED_CHECKS", "2") or "2"
        if near_miss_max_failed_checks is None
        else near_miss_max_failed_checks
    )
    if any(bad in chk for chk in failed_checks for bad in NON_RESCUABLE_CHECKS):
        return "REJECTED", ";".join(reasons)
    _early_eff_fit = -fit if sh < 0 else fit
    _early_high_sh_to = (
        ((abs(sh) >= 1.50) and (0.70 < to <= 1.40) and (_early_eff_fit >= 0.20))
        or ((abs(sh) >= 1.35) and (0.50 < to <= 1.40) and (_early_eff_fit >= 0.25))
    )
    _early_low_to_frozen = (abs(sh) >= 0.90) and (0.0 < to < 0.015) and (_early_eff_fit >= 0.35)
    _neg_flip_min_mag = 1.65 if reg in {"KOR", "TWN"} else 1.35
    _strong_neg_flip = (
        (sh < 0.0)
        and (abs(sh) >= max(eff_nm_sharpe, _neg_flip_min_mag))
        and ((-fit) >= max(0.70, float(near_miss_min_fitness or 0.70)))
        and (0.008 <= to <= 0.78)
    )
    if _strong_neg_flip:
        reasons.append("SIGN_FLIP_CANDIDATE")
    if not (_early_high_sh_to or _early_low_to_frozen or _strong_neg_flip) and len(failed_checks) > max_fc:
        return "REJECTED", ";".join(reasons)
    # P22 turnover-aware rescue: high-turnover raw signals (0.25 < to <= 0.78) have strong decay leverage
    # (decay reduces turnover and lifts Fitness by ~1.3x-1.6x), so allow slightly lower Stage-1 Sharpe/Fitness.
    high_to_leverage = (to > 0.25) and (delay != 0) and (near_miss_min_fitness is None)
    adaptive_nm_sharpe = min(eff_nm_sharpe, 1.05) if high_to_leverage else eff_nm_sharpe
    if not _early_low_to_frozen and abs(sh) < adaptive_nm_sharpe:
        return "REJECTED", ";".join(reasons)
    # When Sharpe is strongly negative (e.g. -1.48), BRAIN Fitness/Margin can also be negative (or positive in mocks);
    # evaluate positive magnitude so Stage-2 negation (-1 * expr) can rescue them reliably.
    eff_fit = -fit if sh < 0 else fit
    eff_margin = abs(norm_margin) if (norm_margin is not None and sh < 0) else norm_margin
    base_nm_fit = float(
        os.getenv("BRAIN_NEAR_MISS_MIN_FITNESS", "0.88") or "0.88"
        if near_miss_min_fitness is None
        else near_miss_min_fitness
    )
    if high_to_leverage:
        min_nm_fit = min(base_nm_fit, 0.72)
    elif sh < 0 and abs(sh) >= adaptive_nm_sharpe and near_miss_min_fitness is None:
        min_nm_fit = min(base_nm_fit, 0.80)
    else:
        min_nm_fit = max(0.82, base_nm_fit - 0.06) if abs(sh) >= eff_min_sharpe else base_nm_fit
    if eff_fit < min_nm_fit and not (_early_high_sh_to or _early_low_to_frozen):
        return "REJECTED", ";".join(reasons)
    nm_min_to = float(
        os.getenv("BRAIN_NEAR_MISS_MIN_TO", "0.008") or "0.008"
        if near_miss_min_turnover is None
        else near_miss_min_turnover
    )
    nm_max_to = float(
        os.getenv("BRAIN_NEAR_MISS_MAX_TO", "0.78") or "0.78"
        if near_miss_max_turnover is None
        else near_miss_max_turnover
    )
    # P26/P42: High-Sharpe / High-Turnover rescue fast-track (up to 140% TO, e.g., j2V5zpGk TO=135%, P05M7vpq TO=100.95%):
    # Cutting 100%-135% turnover -> 25% via decay=10/hump/trade_when lifts Fitness by ~2x.
    high_sharpe_high_to_rescue = (
        ((abs(sh) >= 1.50) and (0.70 < to <= 1.40) and (eff_fit >= 0.20))
        or ((abs(sh) >= 1.35) and (0.50 < to <= 1.40) and (eff_fit >= 0.25))
    )
    if not (high_sharpe_high_to_rescue or _early_low_to_frozen) and not (nm_min_to <= to <= nm_max_to):
        return "REJECTED", ";".join(reasons)
    base_nm_margin = float(
        os.getenv("BRAIN_NEAR_MISS_MIN_MARGIN", "0.0007") or "0.0007"
        if near_miss_min_margin is None
        else near_miss_min_margin
    )
    eff_nm_margin = min(base_nm_margin, 0.0005) if abs(sh) >= eff_min_sharpe else base_nm_margin
    if not high_sharpe_high_to_rescue and eff_margin is not None and eff_margin < eff_nm_margin:
        return "REJECTED", ";".join(reasons)

    return "NEAR_MISS", ";".join(reasons)


class TwoStageAlphaFunnel:
    """SQLite-backed RL-guided alpha discovery funnel with immediate session refinement."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        seed_sharpe_threshold: float | None = None,
        base_settings: Mapping[str, Any] | None = None,
        repulsion_jaccard: float = 0.92,
        max_stage2_variants_per_seed: int | None = None,
        stage1_to_stage2_ratio: int | None = None,
    ) -> None:
        self.db_path = str(db_path)
        default_thresh = float(os.getenv("BRAIN_SEED_SHARPE_THRESHOLD", "1.15") or "1.15")
        self.seed_sharpe_threshold = float(default_thresh if seed_sharpe_threshold is None else seed_sharpe_threshold)
        self.max_stage2_variants_per_seed = max(
            1,
            int(
                os.getenv("BRAIN_MAX_STAGE2_VARIANTS", "4") or "4"
                if max_stage2_variants_per_seed is None
                else max_stage2_variants_per_seed
            ),
        )
        self.stage1_to_stage2_ratio = max(
            0,
            int(
                os.getenv("BRAIN_STAGE1_PER_STAGE2", "3") or "3"
                if stage1_to_stage2_ratio is None
                else stage1_to_stage2_ratio
            ),
        )
        self._stage1_batches_since_stage2: int = 0
        self._weak_prefix_counts: dict[tuple[str, str], int] = {}
        self._prefix_early_stop_limit: int = max(2, int(os.getenv('BRAIN_PREFIX_EARLY_STOP', '3') or '3'))
        self._strong_fields: dict[str, dict[str, float]] = {}
        self._paired_fields: set[tuple[str, str, str]] = set()
        self.repulsion_jaccard = float(repulsion_jaccard)
        self.base_settings = dict(DEFAULT_SIM_SETTINGS)
        if base_settings:
            self.base_settings.update(dict(base_settings))
        _bs_reg = str(self.base_settings.get("region") or "USA").strip().upper()
        if _bs_reg != "USA":
            try:
                from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
                self.base_settings = sanitize_regional_sim_settings(
                    self.base_settings, consultant_mode=is_consultant_mode(), quick_mode=True
                )
            except Exception:
                pass
        # In-session only: near-miss seeds are refined immediately in this run, never re-mined from DB
        self._session_refinement_queue: list[dict[str, Any]] = []
        self._unavailable_neutralizations: set[str] = set()
        self._session_seen_hashes: set[str] = set()
        self._session_canon_keys: set[str] = set()
        self._db_tried_sig: tuple[int, int] | None = None
        self._exhausted_arms: set[tuple[str, str]] = set()
        self._minmax_good_anchors: list[tuple[frozenset[str], float, str]] = []
        self._minmax_bad_anchors: list[tuple[frozenset[str], float, str]] = []
        self._inverse_polarity_hints: dict[tuple[str, str, str], int] = {}
        self._kb_seed_offset: int = 0
        self._infinite_combo_cursor: int = 0
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS funnel_tried (
                        sim_hash TEXT PRIMARY KEY,
                        expression TEXT NOT NULL,
                        settings_json TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        dataset_id TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS funnel_dataset_stats (
                        dataset_id TEXT PRIMARY KEY,
                        screened_count INTEGER NOT NULL DEFAULT 0,
                        seeds_found INTEGER NOT NULL DEFAULT 0,
                        passed_count INTEGER NOT NULL DEFAULT 0,
                        submit_failed_count INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS funnel_reference_db (
                        sim_hash TEXT PRIMARY KEY,
                        expression TEXT NOT NULL,
                        skeleton TEXT NOT NULL DEFAULT '',
                        settings_json TEXT NOT NULL,
                        dataset_id TEXT NOT NULL DEFAULT '',
                        probe TEXT NOT NULL DEFAULT '',
                        stage TEXT NOT NULL DEFAULT 'STAGE1',
                        alpha_id TEXT,
                        outcome TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        sharpe REAL,
                        fitness REAL,
                        turnover REAL,
                        margin REAL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS funnel_rl_policy (
                        arm_key TEXT PRIMARY KEY,
                        dataset_id TEXT NOT NULL,
                        probe TEXT NOT NULL,
                        pulls INTEGER NOT NULL DEFAULT 0,
                        reward_sum REAL NOT NULL DEFAULT 0.0,
                        last_reward REAL NOT NULL DEFAULT 0.0,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                # Backfill skeleton column if upgrading from an earlier schema
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()}
                if "skeleton" not in cols:
                    conn.execute("ALTER TABLE funnel_reference_db ADD COLUMN skeleton TEXT NOT NULL DEFAULT ''")
                stat_cols = {r["name"] for r in conn.execute("PRAGMA table_info(funnel_dataset_stats)").fetchall()}
                if "submit_failed_count" not in stat_cols:
                    conn.execute("ALTER TABLE funnel_dataset_stats ADD COLUMN submit_failed_count INTEGER NOT NULL DEFAULT 0")
            finally:
                conn.commit()

    def _sync_tried_cache(self, conn: sqlite3.Connection) -> None:
        """Bulk-load funnel_tried + funnel_reference_db sim_hashes into memory when DB row counts change."""
        row_t = conn.execute("SELECT COUNT(*) FROM funnel_tried").fetchone()
        row_r = conn.execute("SELECT COUNT(*) FROM funnel_reference_db").fetchone()
        sig = (int(row_t[0] or 0) if row_t else 0, int(row_r[0] or 0) if row_r else 0)
        if self._db_tried_sig == sig:
            return
        for table in ("funnel_tried", "funnel_reference_db"):
            for r in conn.execute(f"SELECT sim_hash FROM {table}").fetchall():
                if r[0]:
                    self._session_seen_hashes.add(str(r[0]))
        self._db_tried_sig = sig

    def _is_tried(self, conn: sqlite3.Connection, sim_hash: str) -> bool:
        if sim_hash in self._session_seen_hashes:
            return True
        if self._db_tried_sig is not None:
            return False
        if conn.execute("SELECT 1 FROM funnel_tried WHERE sim_hash = ?", (sim_hash,)).fetchone() is not None:
            self._session_seen_hashes.add(sim_hash)
            return True
        if conn.execute("SELECT 1 FROM funnel_reference_db WHERE sim_hash = ?", (sim_hash,)).fetchone() is not None:
            self._session_seen_hashes.add(sim_hash)
            return True
        return False

    def _mark_tried(
        self,
        conn: sqlite3.Connection,
        sim_hash: str,
        expression: str,
        settings: Mapping[str, Any],
        stage: str,
        dataset_id: str,
    ) -> None:
        self._session_seen_hashes.add(sim_hash)
        conn.execute(
            """
            INSERT OR IGNORE INTO funnel_tried (sim_hash, expression, settings_json, stage, dataset_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                sim_hash,
                expression,
                json.dumps(dict(settings), sort_keys=True),
                stage,
                dataset_id,
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    def release_unsimulated_items(self, items: Sequence[Mapping[str, Any]]) -> int:
        """Release pre-marked STAGE1 items that were filtered/sliced out before dispatch."""
        hashes: list[str] = []
        for it in items or ():
            if not isinstance(it, Mapping):
                continue
            expr = str(it.get("expression") or "").strip()
            sett = it.get("settings") if isinstance(it.get("settings"), Mapping) else {}
            if not expr:
                continue
            sh = _sim_hash(expr, sett)
            hashes.append(sh)
            self._session_seen_hashes.discard(sh)
        if not hashes:
            return 0
        try:
            with self._connect() as conn:
                placeholders = ",".join("?" for _ in hashes)
                cur = conn.execute(f"DELETE FROM funnel_tried WHERE sim_hash IN ({placeholders})", hashes)
                self._db_tried_sig = None
                return int(cur.rowcount or 0)
        except Exception:
            return 0

    def _update_rl_arm(
        self,
        conn: sqlite3.Connection,
        dataset_id: str,
        probe: str,
        reward: float,
        *,
        region: str | None = None,
    ) -> None:
        if not dataset_id and not probe:
            return
        ds_clean = dataset_id or ""
        pr_clean = probe or "DEFAULT"
        reg_u = str(region or self.base_settings.get("region") or "USA").strip().upper() or "USA"
        now_iso = datetime.now(timezone.utc).isoformat()
        for arm_key in (f"{reg_u}::{ds_clean}::{pr_clean}", f"{ds_clean}::{pr_clean}"):
            conn.execute(
                """
                INSERT INTO funnel_rl_policy (arm_key, dataset_id, probe, pulls, reward_sum, last_reward, updated_at)
                VALUES (?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(arm_key) DO UPDATE SET
                    pulls = pulls + 1,
                    reward_sum = reward_sum + excluded.reward_sum,
                    last_reward = excluded.last_reward,
                    updated_at = excluded.updated_at
                """,
                (arm_key, ds_clean, pr_clean, float(reward), float(reward), now_iso),
            )

    def _ucb_rank_arms(
        self,
        conn: sqlite3.Connection,
        dataset_ids: Sequence[str],
        probes: Sequence[tuple[str, str]],
        *,
        region: str | None = None,
    ) -> list[tuple[str, str, str]]:
        """Rank (dataset_id, probe_name, template) arms using region-contextual UCB1 over historical RL rewards."""
        reg_u = str(region or self.base_settings.get("region") or "USA").strip().upper() or "USA"
        rows = conn.execute("SELECT arm_key, pulls, reward_sum FROM funnel_rl_policy").fetchall()
        arm_map = {str(r["arm_key"]): (int(r["pulls"]), float(r["reward_sum"])) for r in rows}
        total_pulls = max(1, sum(p for p, _ in arm_map.values()))
        scored: list[tuple[float, str, str, str]] = []
        for ds_id in dataset_ids:
            for probe_name, template in probes:
                r_pulls, r_sum = arm_map.get(f"{reg_u}::{ds_id}::{probe_name}", (0, 0.0))
                g_pulls, g_sum = arm_map.get(f"{ds_id}::{probe_name}", (0, 0.0))
                if r_pulls > 0:
                    mean_r = r_sum / r_pulls
                    ucb = mean_r + 1.25 * math.sqrt(math.log(total_pulls + 1.0) / r_pulls)
                elif g_pulls > 0:
                    # Regress gently toward regional exploration while keeping strong global signal
                    mean_g = g_sum / g_pulls
                    ucb = 0.55 * mean_g + 1.35 * math.sqrt(math.log(total_pulls + 1.0) / max(1, g_pulls))
                else:
                    ucb = 10.0  # untried arms get priority exploration
                scored.append((ucb, ds_id, probe_name, template))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(ds, pn, tmpl) for _, ds, pn, tmpl in scored]

    def _load_reference_guards(
        self, conn: sqlite3.Connection
    ) -> tuple[set[str], list[frozenset[str]]]:
        """Load skeletons + Min-Max Push-Pull anchors (cached by DB row counts to avoid redundant AST scans)."""
        try:
            _tbls = {t[0] for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            _c_ref = int(conn.execute("SELECT COUNT(*) FROM funnel_reference_db").fetchone()[0] or 0) if "funnel_reference_db" in _tbls else 0
            _c_pool = int(conn.execute("SELECT COUNT(*) FROM brain_candidate_pool").fetchone()[0] or 0) if "brain_candidate_pool" in _tbls else 0
            _sig = (_c_ref, _c_pool)
        except Exception:
            _tbls = set()
            _sig = (-1, -1)
        if getattr(self, "_db_ref_guards_sig", None) == _sig and hasattr(self, "_cached_ref_guards"):
            return self._cached_ref_guards
        rows = conn.execute(
            """
            SELECT expression, skeleton, outcome, sharpe, settings_json
            FROM funnel_reference_db
            ORDER BY updated_at DESC
            LIMIT 800
            """
        ).fetchall()
        submitted_or_passed_skeletons: set[str] = set()
        failure_tokens: list[frozenset[str]] = []
        good_anchors: list[tuple[frozenset[str], float, str]] = []
        bad_anchors: list[tuple[frozenset[str], float, str]] = []
        # P110/P133: Build SUBMITTED/FAILED_CORR skeleton guard + Min-Max contrastive anchors
        for r in rows:
            outc = str(r["outcome"] or "").upper()
            expr_s = str(r["expression"] or "")
            skel = str(r["skeleton"] or "") or _structural_skeleton(expr_s)
            toks = _token_set(expr_s)
            sh_val = r["sharpe"]
            sh_f = float(sh_val) if sh_val is not None else 0.0
            try:
                r_reg = str((json.loads(r["settings_json"] or "{}") or {}).get("region") or "USA").strip().upper() or "USA"
            except Exception:
                r_reg = "USA"
            if outc in ("PASSED", "SUBMITTED", "FAILED_CORR"):
                if skel:
                    submitted_or_passed_skeletons.add(skel)
                if toks and outc in ("PASSED", "SUBMITTED"):
                    good_w = min(2.5, 1.0 + 0.4 * max(0.0, sh_f - 1.25))
                    good_anchors.append((toks, good_w, r_reg))
            elif outc in ("REJECTED", "SUBMIT_FAILED"):
                if outc == "SUBMIT_FAILED" and skel:
                    submitted_or_passed_skeletons.add(skel)
                if toks:
                    failure_tokens.append(toks)
                    bad_w = min(
                        3.0,
                        1.0
                        + 0.45 * max(0.0, -sh_f)
                        + (0.35 if outc == "SUBMIT_FAILED" else 0.0),
                    )
                    bad_anchors.append((toks, bad_w, r_reg))
            elif outc == "NEAR_MISS" and toks and sh_val is not None and sh_f >= 1.35:
                good_anchors.append((toks, 1.0, r_reg))
        try:
            for cr in conn.execute(
                "SELECT expression, skeleton FROM funnel_reference_db WHERE UPPER(outcome) IN ('SUBMITTED', 'FAILED_CORR', 'SUBMIT_FAILED')"
            ).fetchall():
                _sk = str(cr[1] or "") or _structural_skeleton(str(cr[0] or ""))
                if _sk:
                    submitted_or_passed_skeletons.add(_sk)
            _tbls = {t[0] for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_candidate_pool" in _tbls:
                for pr in conn.execute(
                    "SELECT expression FROM brain_candidate_pool WHERE UPPER(status) IN ('SUBMITTED', 'FAILED_CORR')"
                ).fetchall():
                    _sk = _structural_skeleton(str(pr[0] or ""))
                    if _sk:
                        submitted_or_passed_skeletons.add(_sk)
        except Exception as _guard_exc:
            _logger.debug("Reference guard load skipped: %s", _guard_exc)
        self._minmax_good_anchors = good_anchors[:250]
        self._minmax_bad_anchors = bad_anchors[:400]
        _res_guards = (submitted_or_passed_skeletons, failure_tokens)
        self._cached_ref_guards = _res_guards
        self._db_ref_guards_sig = _sig
        return _res_guards

    def compute_minmax_push_pull_score(self, expression: str, *, region: str = "USA") -> tuple[float, float]:
        """Score candidate via contrastive Min-Max Push-Pull: pull toward winning motifs, push from severe bad alphas."""
        toks = _token_set(expression)
        if not toks:
            return 0.0, 0.0
        reg_u = str(region or "USA").strip().upper() or "USA"
        max_pull = 0.0
        for gtoks, qw, gr in self._minmax_good_anchors:
            sim = _jaccard(toks, gtoks)
            if sim > 0.0:
                max_pull = max(max_pull, sim * qw * (1.2 if gr == reg_u else 0.7))
        max_repel = 0.0
        for btoks, bw, br in self._minmax_bad_anchors:
            sim = _jaccard(toks, btoks)
            if sim > 0.0:
                max_repel = max(max_repel, sim * bw * (1.25 if br == reg_u else 0.65))
        score = 0.8 * min(2.5, max_pull) - 1.2 * min(3.5, max_repel)
        return round(score, 4), round(max_repel, 4)

    def _is_repelled_by_reference(
        self,
        expression: str,
        submitted_skeletons: set[str],
        failure_tokens: list[frozenset[str]],
        *,
        region: str | None = None,
    ) -> bool:
        # 1. Never generate parameter-tweaked clones of already PASSED/SUBMITTED alphas
        if _structural_skeleton(expression) in submitted_skeletons:
            return True
        # 2. Stay away from expressions structurally too close to recent REJECTED/SUBMIT_FAILED ones
        toks = _token_set(expression)
        for ftoks in failure_tokens:
            if _jaccard(toks, ftoks) >= self.repulsion_jaccard:
                return True
        # 3. P133 Min-Max tight neighborhood push: block close neighbors of severe negative/toxic failures in same region
        reg_u = str(region or self.base_settings.get("region") or "USA").strip().upper() or "USA"
        for btoks, bw, br in self._minmax_bad_anchors:
            if bw >= 1.45 and br == reg_u:
                dyn_cut = max(0.65, min(self.repulsion_jaccard, 0.80 - 0.08 * min(2.0, bw - 1.0)))
                if _jaccard(toks, btoks) >= dyn_cut:
                    return True
        return False

    def _rank_and_prune_regional_datasets(
        self,
        conn: sqlite3.Connection,
        datasets_fields: Mapping[str, Sequence[str]],
        *,
        region: str,
    ) -> dict[str, Sequence[str]]:
        """Prune empirically negative/zero-yield regional datasets (>=25 trials, 0>=1.25, avg<=-0.25) and sort best first."""
        reg_u = str(region or "USA").strip().upper() or "USA"
        if len(datasets_fields) <= 2:
            return dict(datasets_fields)
        stats_map: dict[str, tuple[int, int, float]] = {}
        try:
            for ds_k, cnt, ge125, avg_s in conn.execute(
                """
                SELECT dataset_id, COUNT(*),
                       SUM(CASE WHEN sharpe >= 1.25 THEN 1 ELSE 0 END),
                       AVG(sharpe)
                FROM funnel_reference_db
                WHERE UPPER(COALESCE(json_extract(settings_json, '$.region'), 'USA')) = ?
                  AND sharpe IS NOT NULL AND dataset_id != ''
                GROUP BY dataset_id
                """,
                (reg_u,),
            ).fetchall():
                stats_map[str(ds_k or "").strip()] = (int(cnt or 0), int(ge125 or 0), float(avg_s or 0.0))
        except Exception:
            stats_map = {}
        if not stats_map:
            return dict(datasets_fields)

        surviving: list[tuple[tuple[float, float, float], str, Sequence[str]]] = []
        for ds_k, f_list in datasets_fields.items():
            cnt, ge125, avg_s = stats_map.get(str(ds_k), (0, 0, 0.0))
            if cnt >= 25 and ge125 == 0 and avg_s <= -0.25:
                continue
            win_tier = 2.0 if ge125 > 0 else (1.0 if cnt < 10 else 0.0)
            surviving.append(((win_tier, avg_s, -float(cnt)), ds_k, f_list))
        if not surviving:
            return dict(datasets_fields)
        surviving.sort(key=lambda item: item[0], reverse=True)
        return {ds_k: f_list for _, ds_k, f_list in surviving}

    def pending_refinement_count(self) -> int:
        return len(self._session_refinement_queue)

    def enqueue_stage2_variants(self, result, reason: str = "QUICK_BORDERLINE") -> int:
        return self._enqueue_immediate_refinement(result, reason)

    def _enqueue_immediate_refinement(self, result: Mapping[str, Any], reason: str) -> int:
        """Immediately build Stage-2 fine-tuning variants for a current-session NEAR_MISS."""
        expr = str(result.get("expression") or "").strip()
        if not expr:
            return 0
        base_sett = dict(self.base_settings)
        if isinstance(result.get("settings"), Mapping):
            base_sett.update(dict(result["settings"]))
        base_sett["simulationMode"] = "FULL"
        _reg_s2 = str(base_sett.get("region") or "USA").strip().upper() or "USA"
        sharpe = result.get("sharpe")
        is_neg_sharpe = sharpe is not None and float(sharpe) < 0
        if is_neg_sharpe:
            if _reg_s2 in ("KOR", "TWN"):
                return 0
            expr = _negate_expression(expr)
        ds_id = str(result.get("dataset_id") or "")
        src_to = result.get("turnover")

        candidates: list[tuple[str, dict[str, Any]]] = []
        # P22/P133: Always try pure sign-flipped -(expr) first (plus CHN price-limit guard when CHN)
        if is_neg_sharpe:
            candidates.append((expr, dict(base_sett)))
            _reg_s2 = str(base_sett.get("region") or "USA").strip().upper()
            if _reg_s2 == "CHN":
                candidates.append((f"if_else(abs(returns) < 0.095, {expr}, nan)", dict(base_sett, decay=max(6, int(base_sett.get("decay") or 4)))))
                candidates.append((f"ts_decay_linear({expr}, 6)", dict(base_sett, decay=6)))
        src_margin = result.get("margin")
        norm_margin = (
            float(src_margin) / 10000.0
            if (src_margin is not None and float(src_margin) > 0.5)
            else (float(src_margin) if src_margin is not None else None)
        )
        # Diagnostic tuning: target the specific bottleneck instead of blind grid search
        _norm_src_to = (
            float(src_to) / 100.0 if (src_to is not None and 2.0 < float(src_to) <= 150.0) else (float(src_to) if src_to is not None else None)
        )
        from worldquant_brain.fastexpr_linter import contains_turnover_wrapper as _contains_tvr_wrap
        _expr_has_tvr_wrap = _contains_tvr_wrap(expr)
        if _norm_src_to is not None and _norm_src_to > 0.70:
            # P26 aggressive turnover crush for >70% turnover gems (e.g., P05M7vpq 100.95%)
            candidates.append((f"ts_decay_linear({expr}, 10)", dict(base_sett, decay=10)))
            _w4 = expr if "winsorize(" in expr else f"winsorize({expr}, std=4)"
            if not _expr_has_tvr_wrap:
                candidates.append((f"hump({_w4}, hump=0.0015)", dict(base_sett, decay=8)))
            candidates.append((f"trade_when(volume > adv20, {expr}, -1)", dict(base_sett, decay=6)))
        if "TURNOVER" in reason or ("FITNESS" in reason and (_norm_src_to is None or _norm_src_to > 0.25)) or (_norm_src_to is not None and _norm_src_to > 0.40):
            for lw_expr in _log_window_variants(expr, prefer_larger=True):
                candidates.append((lw_expr, dict(base_sett)))
            _w4b = expr if "winsorize(" in expr else f"winsorize({expr}, std=4)"
            if not _expr_has_tvr_wrap:
                candidates.append((f"hump({_w4b}, hump=0.0008)", dict(base_sett, decay=4)))
            candidates.append((f"ts_decay_linear({expr}, 8)", dict(base_sett, decay=6)))
        if "MARGIN" in reason or (norm_margin is not None and norm_margin < 0.0010):
            candidates.append((f"signed_power(rank({expr}) - 0.5, 2)", dict(base_sett, decay=0)))
        # P41 (KB-430): Targeted NEAR_MISS rescue rules (100% Bronze-unlocked)
        if "FITNESS" in reason:
            # KB #66/#285/#370: Fitness = Sharpe * sqrt(|Returns| / max(TO, 0.125)) — cut TO toward 12.5% floor
            candidates.append((f"ts_mean({expr}, 2)", dict(base_sett, decay=8)))
            candidates.append((f"trade_when(volume > adv20, {expr}, -1)", dict(base_sett, decay=6)))
            candidates.append((f"ts_decay_linear({expr}, 5)", dict(base_sett, decay=8)))
            # KB #242: volatility regime gate pushes stuck 0.85-0.99 Fitness > 1.0 without hurting Sharpe
            candidates.append((f"trade_when(ts_rank(ts_std_dev(returns, 20), 63) > 0.5, {expr}, -1)", dict(base_sett, decay=2)))
        # KB v231 Exact Identity Rescue: when MaxTrade=OFF has investabilityConstrained Sharpe>=1.58 & Fit>=1.0, flipping maxTrade=ON directly unlocks investable sub-universe viability
        _res_metrics = result.get("metrics") if isinstance(result.get("metrics"), Mapping) else {}
        _ic_sh = result.get("ic_sharpe") if result.get("ic_sharpe") is not None else _res_metrics.get("ic_sharpe")
        _ic_fit = result.get("ic_fitness") if result.get("ic_fitness") is not None else _res_metrics.get("ic_fitness")
        if (
            str(base_sett.get("maxTrade") or "OFF").upper() == "OFF"
            and _ic_sh is not None
            and _ic_fit is not None
            and float(_ic_sh) >= 1.58
            and float(_ic_fit) >= 1.00
        ):
            candidates.insert(0, (expr, dict(base_sett, maxTrade="ON")))
        if "SUB_UNIVERSE" in reason:
            # KB v266 + Official Sub-universe Sharpe FAQ: MaxTrade=ON + winsorize -> group_neutralize -> hump=0.01 + liquidity-tiered decay
            if str(base_sett.get("maxTrade") or "OFF").upper() == "OFF" and not _expr_has_tvr_wrap:
                candidates.append((f"hump(group_neutralize(winsorize({expr}, std=3), subindustry), hump=0.01)", dict(base_sett, maxTrade="ON", truncation=0.05)))
            candidates.append((
                f"ts_decay_linear({expr}, 5) * rank(volume * close) + ts_decay_linear({expr}, 10) * (1 - rank(volume * close))",
                dict(base_sett, decay=0),
            ))
            if not _expr_has_tvr_wrap:
                candidates.append((f"hump(group_neutralize({expr}, subindustry), hump=0.01)", dict(base_sett, decay=0)))
        if "DRAWDOWN" in reason:
            # KB #328: 3-step drawdown rescue (clamp extremes + industry neut + mild decay)
            _w3 = expr if "winsorize(" in expr else f"winsorize({expr}, std=3)"
            candidates.append((_w3, dict(base_sett, decay=5, neutralization="INDUSTRY", truncation=0.05)))
            # KB #298: rolling volatility normalization + tight truncation
            candidates.append((f"({expr}) / (ts_std_dev(returns, 20) + 0.001)", dict(base_sett, truncation=0.02, neutralization="SUBINDUSTRY")))
        if "WEIGHT" in reason and str(base_sett.get("neutralization") or "").upper() == "MARKET":
            # KB #297: switch Market -> Sector/Industry FIRST to eliminate forced offsetting concentration
            candidates.append((f"zscore({expr})", dict(base_sett, neutralization="INDUSTRY", truncation=0.04)))
            candidates.append((f"zscore({expr})", dict(base_sett, neutralization="SECTOR", truncation=0.04)))
        if "WEIGHT" in reason or "SUB_UNIVERSE" in reason:
            # Official BRAIN Weight/Coverage FAQ: rank/group_rank balances long-short counts + lower truncation
            candidates.append((f"group_rank({expr}, subindustry)", dict(base_sett, truncation=0.05)))
            _w3b = expr if "winsorize(" in expr else f"winsorize({expr}, std=3)"
            candidates.append((f"group_rank({_w3b}, subindustry)", dict(base_sett, truncation=0.04)))
            candidates.append((f"group_rank(signed_power(group_rank({expr}, industry) - 0.5, 0.5), industry)", dict(base_sett, truncation=0.04)))
            if not _expr_has_tvr_wrap:
                candidates.append((f"hump({expr}, hump=0.0008)", dict(base_sett, truncation=0.05)))
        if src_to is not None and float(src_to) < 0.08 and ("FITNESS" in reason or "SHARPE" in reason or "TURNOVER" in reason):
            # Official BRAIN Returns/Turnover FAQ: boost stale low-turnover signals via lower decay, liquid TOP1000, shorter window
            candidates.append((expr, dict(base_sett, decay=0, universe="TOP1000")))
            for sw_expr in _log_window_variants(expr, prefer_larger=False):
                candidates.append((sw_expr, dict(base_sett, decay=0)))
        if "2Y_SHARPE" in reason or "LOW_2Y" in reason or "SHARPE" in reason:
            # Official v7 BRAIN Tip: avoid amplifying concentration when WEIGHT also failed
            if "WEIGHT" not in reason and not _expr_has_tvr_wrap:
                candidates.append((f"hump(group_neutralize(rank({expr}) / (1.5 - rank({expr})), subindustry), hump=0.0008)", dict(base_sett, decay=2)))
            candidates.append((f"group_neutralize(rank({expr}), densify(bucket(rank(volume), range=\"0, 1, 0.1\")))", dict(base_sett, decay=0)))
            for sw_expr in _log_window_variants(expr, prefer_larger=False):
                candidates.append((sw_expr, dict(base_sett, decay=2)))
        base_neut = str(base_sett.get("neutralization") or "").upper()
        base_decay = int(base_sett.get("decay", 4) or 0)
        base_trunc = round(float(base_sett.get("truncation", 0.08) or 0.08), 4)
        low_turnover = (src_to is not None and float(src_to) < 0.08 and "TURNOVER" not in reason)
        weight_issue = ("WEIGHT" in reason or "SUB_UNIVERSE" in reason)

        _sweep_candidates: list[tuple[str, dict[str, Any]]] = []
        # P151: Turnover-conditioned & 2X theme-aware neutralization priority (KB v282)
        if _norm_src_to is not None and _norm_src_to > 0.70 and "FAST" not in self._unavailable_neutralizations:
            _sweep_candidates.append((expr, dict(base_sett, neutralization="FAST")))
        elif _norm_src_to is not None and _norm_src_to < 0.50 and "SLOW" not in self._unavailable_neutralizations:
            _sweep_candidates.append((expr, dict(base_sett, neutralization="SLOW")))
        # KB v252 PowerPoolSelected optimal config: STATISTICAL neutralization + decay=10 + pasteurization=ON when Power-Pool eligible & TO >= 8%
        try:
            from worldquant_brain.multi_sim_client import check_power_pool_eligibility
            if (
                _reg_s2 != "CHN"
                and not low_turnover
                and "STATISTICAL" not in self._unavailable_neutralizations
                and check_power_pool_eligibility(expr).get("eligible", False)
            ):
                _sweep_candidates.append((expr, dict(base_sett, neutralization="STATISTICAL", decay=10, pasteurization="ON")))
        except Exception:
            pass
        for neut in STAGE2_NEUTRALIZATIONS:
            if neut == base_neut or neut in self._unavailable_neutralizations:
                continue
            _sweep_candidates.append((expr, dict(base_sett, neutralization=neut)))
        for dec in STAGE2_DECAYS:
            if dec == base_decay:
                continue
            if low_turnover and dec > base_decay:
                continue
            _sweep_candidates.append((expr, dict(base_sett, decay=dec)))
        for trunc in STAGE2_TRUNCATIONS:
            if round(float(trunc), 4) == base_trunc:
                continue
            if not weight_issue and trunc < 0.06:
                continue
            _sweep_candidates.append((expr, dict(base_sett, truncation=trunc)))

        # Reserve up to 1 sweep slot when structural fixes >= 3 and cap <= 4 (prevents starving P26 trade_when liquidity gate),
        # otherwise reserve up to 2 slots for neut/decay sweeps.
        _sweep_reserve = (
            1
            if (len(candidates) >= 3 and self.max_stage2_variants_per_seed <= 4)
            else min(2, len(_sweep_candidates))
        )
        _struct_cap = max(1, self.max_stage2_variants_per_seed - min(_sweep_reserve, len(_sweep_candidates)))
        _ordered_candidates = candidates[:_struct_cap] + _sweep_candidates

        try:
            from worldquant_brain.consultant_rules import sanitize_regional_sim_settings as _san_reg_s2
        except Exception:
            _san_reg_s2 = None  # type: ignore[assignment]
        _cons_s2 = is_consultant_mode()
        priority_sharpe = abs(float(sharpe)) if sharpe is not None else 0.0
        added = 0
        with self._connect() as conn:
            for c_expr, c_sett in _ordered_candidates:
                if added >= self.max_stage2_variants_per_seed:
                    break
                _c_sett = dict(c_sett)
                if _san_reg_s2 is not None:
                    try:
                        _c_sett = _san_reg_s2(
                            _c_sett,
                            consultant_mode=_cons_s2,
                            quick_mode=(str(_c_sett.get("simulationMode") or "").upper() == "QUICK"),
                        )
                    except Exception:
                        pass
                if contains_locked_above_gold_operator(c_expr) or not lint_fastexpr(c_expr, _c_sett).get("ok", False):
                    continue
                sh = _sim_hash(c_expr, _c_sett)
                if self._is_tried(conn, sh):
                    continue
                self._mark_tried(conn, sh, c_expr, _c_sett, "STAGE2", ds_id)
                self._session_refinement_queue.append(
                    {
                        "expression": c_expr,
                        "settings": _c_sett,
                        "stage": "STAGE2",
                        "dataset_id": ds_id,
                        "probe": str(result.get("probe") or ""),
                        "_priority_sharpe": priority_sharpe,
                    }
                )
                added += 1
        if self._session_refinement_queue:
            self._session_refinement_queue.sort(
                key=lambda item: float(item.get("_priority_sharpe", 0.0)),
                reverse=True,
            )
            if len(self._session_refinement_queue) > 60:
                del self._session_refinement_queue[60:]
        return added

    def _maybe_enqueue_pairwise_synergy(self, ds_id: str, new_field: str, new_abs_sharpe: float) -> int:
        """Pair newly discovered strong field with the strongest distinct peer field in the same dataset."""
        ds_strong = self._strong_fields.get(ds_id) or {}
        peers = sorted(
            ((sc, f) for f, sc in ds_strong.items() if f != new_field),
            reverse=True,
        )
        if not peers:
            return 0
        peer_sh, peer_field = peers[0]
        pair_key = (ds_id, min(new_field, peer_field), max(new_field, peer_field))
        if pair_key in self._paired_fields:
            return 0
        self._paired_fields.add(pair_key)

        new_f = f"vec_avg({new_field[4:]})" if str(new_field).startswith("VEC:") else str(new_field)
        peer_f = f"vec_avg({peer_field[4:]})" if str(peer_field).startswith("VEC:") else str(peer_field)
        synergy_exprs = [
            f"rank(ts_backfill({new_f}, 20)) - rank(ts_backfill({peer_f}, 20))",
            f"rank(ts_regression(ts_backfill({new_f}, 20), ts_backfill({peer_f}, 20), 60, lag=0, rettype=0))",
            f"rank(winsorize(divide(ts_backfill({new_f}, 20), ts_std_dev(ts_backfill({peer_f}, 20), 20) + 0.000001), std=4))",
        ]
        prio = max(new_abs_sharpe, peer_sh) + 0.05
        added = 0
        with self._connect() as conn:
            for expr in synergy_exprs:
                sett = dict(self.base_settings)
                if contains_locked_above_gold_operator(expr) or not lint_fastexpr(expr, sett).get("ok", False):
                    continue
                sh = _sim_hash(expr, sett)
                if self._is_tried(conn, sh):
                    continue
                self._mark_tried(conn, sh, expr, sett, "STAGE2", ds_id)
                self._session_refinement_queue.append(
                    {
                        "expression": expr,
                        "settings": sett,
                        "stage": "STAGE2",
                        "dataset_id": ds_id,
                        "probe": "pairwise_synergy",
                        "_priority_sharpe": prio,
                    }
                )
                added += 1
        if added and self._session_refinement_queue:
            self._session_refinement_queue.sort(
                key=lambda item: float(item.get("_priority_sharpe", 0.0)),
                reverse=True,
            )
            if len(self._session_refinement_queue) > 60:
                del self._session_refinement_queue[60:]
        return added

    def next_stage2_batch(self, batch_size: int = 8) -> list[dict[str, Any]]:
        """Pop immediate in-session near-miss refinement variants (never mines old DB seeds)."""
        if not self._session_refinement_queue:
            return []
        batch = self._session_refinement_queue[:batch_size]
        del self._session_refinement_queue[:batch_size]
        return batch

    def next_stage1_batch(
        self,
        dataset_id: str,
        fields: Sequence[str],
        *,
        batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        """Generate a Stage-1 batch for a specific dataset guided by RL probe rankings and reference repulsion."""
        return self.next_batch({dataset_id: fields}, batch_size=batch_size)

    def next_batch(
        self,
        datasets_fields: Mapping[str, Sequence[str]],
        *,
        batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        """Interleave Stage-1 exploration and priority-sorted Stage-2 refinement so Stage-2 never starves discovery."""
        if (
            self._session_refinement_queue
            and self._stage1_batches_since_stage2 >= self.stage1_to_stage2_ratio
        ):
            s2 = self.next_stage2_batch(batch_size=batch_size)
            if s2:
                self._stage1_batches_since_stage2 = 0
                return s2

        out: list[dict[str, Any]] = []
        with self._connect() as conn:
            self._sync_tried_cache(conn)
            is_cons = is_consultant_mode()
            active_probes = (
                STAGE1_PROBES + POWER_POOL_CLEAN_PROBES + GOLD_UNUSED_OP_PROBES
                if is_cons
                else STAGE1_PROBES
            )
            _cur_region = str(self.base_settings.get("region") or "USA").strip().upper() or "USA"
            eff_datasets_fields = self._rank_and_prune_regional_datasets(conn, datasets_fields, region=_cur_region)
            arms = self._ucb_rank_arms(conn, list(eff_datasets_fields.keys()), active_probes, region=_cur_region)
            submitted_skels, failure_toks = self._load_reference_guards(conn)
            # P30/P107: Inject untried curated v8 seeds filtered by 10-region Gold whitelist & live fields
            active_ds_low = {str(k).lower() for k in eff_datasets_fields.keys()}
            _avail_toks_low = {
                str(f[4:] if str(f).startswith("VEC:") else f).lower()
                for fl in eff_datasets_fields.values()
                for f in (fl or ())
            } | {"close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "cap", "sharesout", "sector", "industry", "subindustry", "market", "country", "exchange", "currency", "std", "hump", "driver", "range", "lag", "rettype"}
            max_econ = min(3, max(1, batch_size))
            econ_added = 0
            for seed in filter_v8_seeds_for_region(_cur_region, V8_ECONOMIC_HYPOTHESIS_SEEDS):
                if econ_added >= max_econ or len(out) >= batch_size:
                    break
                s_ds = str(seed.get("dataset_id") or "")
                if active_ds_low and s_ds.lower() not in active_ds_low and len(active_ds_low) == 1:
                    continue
                s_expr = str(seed["expression"])
                if len(eff_datasets_fields) >= 6 and _avail_toks_low:
                    _s_toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", s_expr)}
                    if any(t not in _avail_toks_low for t in _s_toks):
                        continue
                s_sett = dict(self.base_settings)
                s_sett.update(default_sim_profile_for_dataset(s_ds))
                if seed.get("neutralization"):
                    s_sett["neutralization"] = str(seed["neutralization"])
                if "decay" in seed:
                    s_sett["decay"] = int(seed["decay"])
                if seed.get("truncation") is not None:
                    s_sett["truncation"] = float(seed["truncation"])
                if seed.get("universe"):
                    s_sett["universe"] = str(seed["universe"])
                if seed.get("nanHandling"):
                    s_sett["nanHandling"] = str(seed["nanHandling"])
                raw_dec = s_sett.get("decay")
                s_sett["decay"] = max(int(raw_dec) if raw_dec is not None else 0, min_decay_for_expression(s_expr, s_ds))
                if _cur_region != "USA":
                    try:
                        from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
                        s_sett["region"] = _cur_region
                        s_sett["decay"] = max(int(s_sett.get("decay") or 0), 4)
                        if _cur_region == "CHN" and str(s_sett.get("neutralization") or "").upper() in ("", "SUBINDUSTRY"):
                            s_sett["neutralization"] = "SECTOR"
                        s_sett = sanitize_regional_sim_settings(s_sett, consultant_mode=is_cons, quick_mode=True)
                    except Exception:
                        pass
                sh_e = _sim_hash(s_expr, s_sett)
                if self._is_tried(conn, sh_e):
                    continue
                if self._is_repelled_by_reference(s_expr, submitted_skels, failure_toks):
                    self._mark_tried(conn, sh_e, s_expr, s_sett, "REPELLED", s_ds)
                    continue
                if not lint_fastexpr(s_expr, s_sett).get("ok", False):
                    self._mark_tried(conn, sh_e, s_expr, s_sett, "LINT_BLOCKED", s_ds)
                    continue
                self._mark_tried(conn, sh_e, s_expr, s_sett, "STAGE1_ECON", s_ds)
                out.append(
                    {
                        "expression": s_expr,
                        "settings": s_sett,
                        "stage": "STAGE1",
                        "dataset_id": s_ds,
                        "probe": str(seed["name"]),
                        "field": str(seed["name"]),
                    }
                )
                econ_added += 1
            # P102: Interleaved GEN_LANE_A..D injection (removes _p99_cap=2 starvation & preserves VEC: for Lane B)
            _lane_weights_raw = os.getenv("BRAIN_LANE_WEIGHTS", "1,1,1,1")
            _p99_cap = (
                max(4, min(batch_size, int(batch_size * 0.6)))
                if batch_size > 6
                else min(max(1, int(batch_size * 0.6)), max(1, batch_size - 2))
            )
            _p99_added = 0
            _lane_cursor = getattr(self, "_gen_lane_cursor", 0)
            self._gen_lane_cursor = _lane_cursor + 1
            _p99_out_limit = batch_size if batch_size > 6 else max(1, batch_size - 1)
            if len(out) < _p99_out_limit and _p99_added < _p99_cap:
                _p99_region = str(self.base_settings.get("region") or "USA").upper()
                for _ft_ds, _ft_fields in eff_datasets_fields.items():
                    if len(out) >= _p99_out_limit or _p99_added >= _p99_cap:
                        break
                    if str(_ft_ds or "").lower() == "univ1" or not _ft_fields:
                        continue
                    _clean_fields = [
                        f  # P103: Keep VEC: raw so Lane B wraps vec_* exactly once (fixes vec_avg(vec_avg()) regression)
                        for f in _ft_fields
                        if not is_obscure_footnote_field(f)
                        and not (
                            _field_family_prefix(str(f))
                            and self._weak_prefix_counts.get((_ft_ds, _field_family_prefix(str(f))), 0)
                            >= self._prefix_early_stop_limit
                        )
                    ][:60]
                    if not _clean_fields:
                        continue
                    _nm_rows = [
                        {"expression": str(q.get("expression") or ""), "turnover": float(q.get("turnover") or 0.0)}
                        for q in self._session_refinement_queue
                        if isinstance(q, Mapping)
                        and q.get("expression")
                        and (
                            str(q.get("dataset_id") or "") == str(_ft_ds)
                            or str((q.get("settings") or {}).get("region") or "").upper() == str(_p99_region).upper()
                        )
                    ][:6]
                    _ft_cands = build_four_track_candidates(
                        _clean_fields,
                        region=_p99_region,
                        dataset_id=str(_ft_ds),
                        near_miss_alphas=_nm_rows,
                        limit=max(4, batch_size * 2),
                    )
                    # P103: Round-robin interleave tracks rotated by _lane_cursor so Track B/C/D are never starved
                    _by_track: dict[str, list[dict[str, Any]]] = {}
                    for _cand in _ft_cands:
                        _tk = str(_cand.get("track") or _cand.get("stage") or "A")
                        _by_track.setdefault(_tk, []).append(_cand)
                    _tkeys = list(_by_track.keys())
                    if _tkeys:
                        _rot = _lane_cursor % len(_tkeys)
                        _tkeys = _tkeys[_rot:] + _tkeys[:_rot]
                    _interleaved: list[dict[str, Any]] = []
                    _max_len = max((len(v) for v in _by_track.values()), default=0)
                    for _idx in range(_max_len):
                        for _tk in _tkeys:
                            if _idx < len(_by_track[_tk]):
                                _interleaved.append(_by_track[_tk][_idx])
                    for _fc in _interleaved:
                        if len(out) >= _p99_out_limit or _p99_added >= _p99_cap:
                            break
                        _fexpr = str(_fc.get("expression") or "").strip()
                        if not _fexpr:
                            continue
                        _fsett = dict(self.base_settings)
                        _fsett.update(default_sim_profile_for_dataset(str(_ft_ds)))
                        if _p99_region != "USA":
                            try:
                                from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
                                _fsett["region"] = _p99_region
                                _fsett["decay"] = max(int(_fsett.get("decay") or 0), 4)
                                if _p99_region == "CHN" and str(_fsett.get("neutralization") or "").upper() in ("", "SUBINDUSTRY"):
                                    _fsett["neutralization"] = "SECTOR"
                                _fsett = sanitize_regional_sim_settings(_fsett, consultant_mode=is_cons, quick_mode=True)
                            except Exception:
                                pass
                        _fsh = _sim_hash(_fexpr, _fsett)
                        if self._is_tried(conn, _fsh):
                            continue
                        if self._is_repelled_by_reference(_fexpr, submitted_skels, failure_toks, region=_p99_region):
                            self._mark_tried(conn, _fsh, _fexpr, _fsett, "REPELLED", str(_ft_ds))
                            continue
                        _mm_ft, _ = self.compute_minmax_push_pull_score(_fexpr, region=_p99_region)
                        _mm_cut_ft = -0.85 if _p99_region == "CHN" else -1.15
                        if _mm_ft < _mm_cut_ft:
                            self._mark_tried(conn, _fsh, _fexpr, _fsett, "REPELLED_MINMAX", str(_ft_ds))
                            continue
                        if contains_locked_above_gold_operator(_fexpr) or not lint_fastexpr(_fexpr, _fsett).get("ok", False):
                            self._mark_tried(conn, _fsh, _fexpr, _fsett, "LINT_BLOCKED", str(_ft_ds))
                            continue
                        self._mark_tried(conn, _fsh, _fexpr, _fsett, str(_fc.get("track") or "STAGE1_P99"), str(_ft_ds))
                        out.append(
                            {
                                "expression": _fexpr,
                                "settings": _fsett,
                                "stage": "STAGE1",
                                "dataset_id": str(_ft_ds),
                                "probe": str(_fc.get("name") or "p99_4track"),
                                "field": str(_fc.get("track") or "p99_4track"),
                            }
                        )
                        _p99_added += 1
            # P107: Dedicated USA D0 low-frequency slot ONLY when batch is empty (keeps delay=0 homogeneous)
            if is_cons and _cur_region == "USA" and len(out) == 0 and batch_size >= 4:
                _d0_fields = [f for ds_k, f_list in datasets_fields.items() if str(ds_k).lower() != "univ1" for f in f_list][:10]
                _d0_ds = next((ds_k for ds_k in datasets_fields.keys() if str(ds_k).lower() != "univ1"), "fundamental6")
                for _d0_cand in build_usa_d0_low_freq_candidates(_d0_fields, dataset_id=str(_d0_ds), limit=3):
                    if len(out) >= batch_size:
                        break
                    _d0_expr = str(_d0_cand.get("expression") or "").strip()
                    _d0_sett = dict(_d0_cand.get("settings") or {})
                    if not _d0_expr:
                        continue
                    _d0_sh = _sim_hash(_d0_expr, _d0_sett)
                    if self._is_tried(conn, _d0_sh):
                        continue
                    if not lint_fastexpr(_d0_expr, _d0_sett, consultant_mode=True).get("ok", False):
                        self._mark_tried(conn, _d0_sh, _d0_expr, _d0_sett, "LINT_BLOCKED", str(_d0_ds))
                        continue
                    self._mark_tried(conn, _d0_sh, _d0_expr, _d0_sett, "STAGE1_USA_D0", str(_d0_ds))
                    out.append({
                        "expression": _d0_expr,
                        "settings": _d0_sett,
                        "stage": "STAGE1",
                        "dataset_id": str(_d0_ds),
                        "probe": str(_d0_cand.get("name") or "usa_d0_low_freq"),
                        "field": "USA_D0_LOW_FREQ",
                    })
                    break
            elif is_cons and _cur_region == "CHN" and len(out) == 0 and batch_size >= 4:
                _chn_ds = next((ds_k for ds_k in datasets_fields.keys() if str(ds_k).lower() != "univ1"), "fundamental6")
                _chn_fields = [f for ds_k, f_list in datasets_fields.items() if str(ds_k).lower() != "univ1" for f in f_list][:10]
                for _chn_cand in build_chn_d0_cac_candidates(_chn_fields, dataset_id=str(_chn_ds), delay=0, limit=3):
                    if len(out) >= batch_size:
                        break
                    _c_expr = str(_chn_cand.get("expression") or "").strip()
                    _c_sett = dict(_chn_cand.get("settings") or {})
                    if not _c_expr:
                        continue
                    _c_sh = _sim_hash(_c_expr, _c_sett)
                    if self._is_tried(conn, _c_sh):
                        continue
                    if not lint_fastexpr(_c_expr, _c_sett, consultant_mode=True).get("ok", False):
                        self._mark_tried(conn, _c_sh, _c_expr, _c_sett, "LINT_BLOCKED", str(_chn_ds))
                        continue
                    self._mark_tried(conn, _c_sh, _c_expr, _c_sett, "STAGE1_CHN_ROBUST", str(_chn_ds))
                    out.append({
                        "expression": _c_expr,
                        "settings": _c_sett,
                        "stage": "STAGE1",
                        "dataset_id": str(_chn_ds),
                        "probe": str(_chn_cand.get("name") or "chn_robust"),
                        "field": "CHN_CAC_ROBUST",
                    })
                    break
            import time as _nb_time
            _arm_deadline = _nb_time.monotonic() + 2.5 if len(datasets_fields) > 3 else float("inf")
            for ds_id, probe_name, template in arms:
                if _nb_time.monotonic() >= _arm_deadline:
                    break
                if str(ds_id or "").lower() == "univ1":
                    continue
                if (ds_id, probe_name) in self._exhausted_arms:
                    continue
                if probe_name == "rreonlgn_combo_eps" and (
                    _cur_region != "USA"
                    or "est_eps" not in {str(x).lower() for x in datasets_fields.get("analyst4", ())}
                ):
                    continue
                arm_yielded = 0
                _max_per_arm = 2 if len(datasets_fields) > 1 else batch_size
                _arm_fields = eff_datasets_fields.get(ds_id, ())
                for field in _arm_fields:
                    if arm_yielded >= _max_per_arm:
                        break
                    if len(out) >= batch_size:
                        out = filter_batch_canonical_equiv(out, seen_keys=self._session_canon_keys)
                        if len(out) >= batch_size:
                            self._stage1_batches_since_stage2 += 1
                            return out[:batch_size]
                    if is_obscure_footnote_field(field):
                        continue
                    prefix = _field_family_prefix(field)
                    if prefix and self._weak_prefix_counts.get((ds_id, prefix), 0) >= self._prefix_early_stop_limit:
                        continue
                    ds_low = str(ds_id or "").lower()
                    if probe_name == "cap_norm_gauss" and not any(
                        k in ds_low for k in ("fundamental", "fnd", "balance", "income", "cashflow")
                    ):
                        continue
                    if "fundamental" in ds_low or ds_low.startswith("fnd"):
                        eff_template = template.replace("ts_backfill({f}, 20)", "ts_backfill({f}, 60)")
                    elif ds_low.startswith("pv") or "option" in ds_low or ds_low.startswith("opt"):
                        eff_template = template.replace("ts_backfill({f}, 20)", "ts_backfill({f}, 2)")
                    elif any(k in ds_low for k in ("news", "nws", "social", "analyst", "anl", "model", "mdl", "sentiment")):
                        eff_template = template.replace("ts_backfill({f}, 20)", "ts_backfill({f}, 5)")
                    else:
                        eff_template = template
                    expr = _format_probe(eff_template, field)
                    _eff_probe_name = probe_name
                    if (
                        self._inverse_polarity_hints.get((_cur_region, ds_id, probe_name), 0) >= 2
                        and _cur_region not in {"KOR", "TWN"}
                    ):
                        expr = _negate_expression(expr)
                        _eff_probe_name = f"{probe_name}_inv"
                    sett = dict(self.base_settings)
                    sett.update(default_sim_profile_for_dataset(ds_id))
                    if _cur_region != "USA":
                        try:
                            from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
                            sett["region"] = _cur_region
                            sett["decay"] = max(int(sett.get("decay") or 0), 4)
                            if _cur_region == "CHN" and str(sett.get("neutralization") or "").upper() in ("", "SUBINDUSTRY"):
                                sett["neutralization"] = "SECTOR"
                            sett = sanitize_regional_sim_settings(sett, consultant_mode=is_cons, quick_mode=True)
                        except Exception:
                            pass
                    sh = _sim_hash(expr, sett)
                    if self._is_tried(conn, sh):
                        continue
                    if self._is_repelled_by_reference(expr, submitted_skels, failure_toks, region=_cur_region):
                        self._mark_tried(conn, sh, expr, sett, "REPELLED", ds_id)
                        continue
                    _mm_score, _ = self.compute_minmax_push_pull_score(expr, region=_cur_region)
                    _mm_cut_arm = -0.85 if _cur_region == "CHN" else -1.15
                    if _mm_score < _mm_cut_arm:
                        self._mark_tried(conn, sh, expr, sett, "REPELLED_MINMAX", ds_id)
                        continue
                    if not lint_fastexpr(expr, sett, consultant_mode=is_cons).get("ok", False):
                        self._mark_tried(conn, sh, expr, sett, "LINT_BLOCKED", ds_id)
                        continue
                    self._mark_tried(conn, sh, expr, sett, "STAGE1", ds_id)
                    out.append(
                        {
                            "expression": expr,
                            "settings": sett,
                            "stage": "STAGE1",
                            "dataset_id": ds_id,
                            "probe": _eff_probe_name,
                            "field": field,
                            "_minmax_score": _mm_score,
                        }
                    )
                    arm_yielded += 1
                if arm_yielded == 0 and len(out) < batch_size:
                    self._exhausted_arms.add((ds_id, probe_name))
        if is_cons and len(datasets_fields) > 1 and len(out) < batch_size:
            _kb_reg = str(self.base_settings.get("region") or "USA").strip().upper() or "USA"
            _avail_region_fields: set[str] = {
                "open", "high", "low", "close", "volume", "vwap", "returns", "adv20", "cap", "sharesout",
                "market", "sector", "industry", "subindustry", "country", "exchange", "currency",
                "std", "hump", "driver", "range", "lag", "rettype", "k", "ignore", "dense", "densify",
                "true", "false", "nan", "inf", "lambda_min", "lambda_max", "target_tvr", "mode", "buckets",
                "uniform", "gaussian", "cauchy", "linear", "log", "filter", "usestd", "limit",
            }
            for _flist in datasets_fields.values():
                for _fn in (_flist or []):
                    _fn_s = str(_fn or "").strip()
                    if _fn_s.startswith("VEC:"):
                        _fn_s = _fn_s[4:]
                    if _fn_s:
                        _avail_region_fields.add(_fn_s.lower())
            with self._connect() as conn:
                self._sync_tried_cache(conn)
                submitted_skels, failure_toks = self._load_reference_guards(conn)
                kb_slice = load_compiled_kb_runtime_seeds(
                    max_seeds=200,
                    offset=self._kb_seed_offset,
                    power_pool_only=True,
                )
                if not kb_slice and self._kb_seed_offset > 0:
                    self._kb_seed_offset = 0
                    kb_slice = load_compiled_kb_runtime_seeds(max_seeds=200, offset=0, power_pool_only=True)
                consumed_kb = 0
                for _kb_expr in kb_slice:
                    consumed_kb += 1
                    if len(out) >= batch_size:
                        break
                    if "adj_net_income_median" in _kb_expr.lower():
                        continue
                    if _kb_reg != "USA":
                        _kb_toks = {
                            t.lower()
                            for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", _kb_expr)
                        }
                        if any(t not in _avail_region_fields for t in _kb_toks):
                            continue
                    _kb_sett = dict(self.base_settings)
                    _kb_sh = _sim_hash(_kb_expr, _kb_sett)
                    if self._is_tried(conn, _kb_sh):
                        continue
                    if self._is_repelled_by_reference(_kb_expr, submitted_skels, failure_toks):
                        self._mark_tried(conn, _kb_sh, _kb_expr, _kb_sett, "REPELLED", "kb_runtime")
                        continue
                    if contains_locked_above_gold_operator(_kb_expr) or not lint_fastexpr(_kb_expr, _kb_sett, consultant_mode=True).get("ok", False):
                        self._mark_tried(conn, _kb_sh, _kb_expr, _kb_sett, "LINT_BLOCKED", "kb_runtime")
                        continue
                    self._mark_tried(conn, _kb_sh, _kb_expr, _kb_sett, "STAGE1_KB_SEED", "kb_runtime")
                    out.append(
                        {
                            "expression": _kb_expr,
                            "settings": _kb_sett,
                            "stage": "STAGE1",
                            "dataset_id": "kb_runtime",
                            "probe": "kb_runtime_seed",
                            "field": "kb_runtime_seed",
                        }
                    )
                self._kb_seed_offset += consumed_kb
        if len(out) < batch_size and len(datasets_fields) > 1:
            with self._connect() as conn:
                self._sync_tried_cache(conn)
                submitted_skels, failure_toks = self._load_reference_guards(conn)
                self._fill_combinatorial_fallback(
                    conn,
                    datasets_fields,
                    batch_size=batch_size,
                    out=out,
                    submitted_skels=submitted_skels,
                    failure_toks=failure_toks,
                    is_cons=is_cons,
                )
        if out:
            out = filter_batch_canonical_equiv(out, seen_keys=self._session_canon_keys)
            if out:
                self._stage1_batches_since_stage2 += 1
                return out[:batch_size]
        if self._session_refinement_queue:
            self._stage1_batches_since_stage2 = 0
            return self.next_stage2_batch(batch_size=batch_size)
        return out

    def mark_submitted(
        self,
        *,
        alpha_id: str,
        expression: str = "",
        settings: Mapping[str, Any] | None = None,
        dataset_id: str = "",
        probe: str = "",
    ) -> None:
        """Record successful official submission in reference DB and boost RL reward."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if expression:
                sett = dict(self.base_settings)
                if settings:
                    sett.update(dict(settings))
                sh = _sim_hash(expression, sett)
                conn.execute(
                    """
                    INSERT INTO funnel_reference_db (
                        sim_hash, expression, skeleton, settings_json, dataset_id, probe,
                        alpha_id, outcome, reason, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'SUBMITTED', 'OFFICIAL_SUBMITTED', ?)
                    ON CONFLICT(sim_hash) DO UPDATE SET
                        outcome = 'SUBMITTED',
                        reason = 'OFFICIAL_SUBMITTED',
                        updated_at = excluded.updated_at
                    """,
                    (sh, expression, _structural_skeleton(expression), json.dumps(sett, sort_keys=True), dataset_id, probe, str(alpha_id), now_iso),
                )
            else:
                conn.execute(
                    "UPDATE funnel_reference_db SET outcome = 'SUBMITTED', reason = 'OFFICIAL_SUBMITTED', updated_at = ? WHERE alpha_id = ?",
                    (now_iso, str(alpha_id)),
                )
            self._update_rl_arm(
                conn,
                dataset_id,
                probe,
                +3.0,
                region=str((settings or self.base_settings).get("region") or "USA"),
            )

    def mark_submit_failed(
        self,
        *,
        alpha_id: str,
        reason: str,
        expression: str = "",
        settings: Mapping[str, Any] | None = None,
        dataset_id: str = "",
        probe: str = "",
    ) -> None:
        """Record submission failure with explicit reason in reference DB and penalize RL arm."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if expression:
                sett = dict(self.base_settings)
                if settings:
                    sett.update(dict(settings))
                sh = _sim_hash(expression, sett)
                conn.execute(
                    """
                    INSERT INTO funnel_reference_db (
                        sim_hash, expression, skeleton, settings_json, dataset_id, probe,
                        alpha_id, outcome, reason, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'SUBMIT_FAILED', ?, ?)
                    ON CONFLICT(sim_hash) DO UPDATE SET
                        outcome = 'SUBMIT_FAILED',
                        reason = excluded.reason,
                        updated_at = excluded.updated_at
                    """,
                    (sh, expression, _structural_skeleton(expression), json.dumps(sett, sort_keys=True), dataset_id, probe, str(alpha_id), reason, now_iso),
                )
            else:
                row = conn.execute("SELECT dataset_id, probe FROM funnel_reference_db WHERE alpha_id = ?", (str(alpha_id),)).fetchone()
                if row:
                    dataset_id = dataset_id or str(row["dataset_id"] or "")
                    probe = probe or str(row["probe"] or "")
                conn.execute(
                    "UPDATE funnel_reference_db SET outcome = 'SUBMIT_FAILED', reason = ?, updated_at = ? WHERE alpha_id = ?",
                    (reason, now_iso, str(alpha_id)),
                )
            if dataset_id:
                conn.execute(
                    """
                    INSERT INTO funnel_dataset_stats (dataset_id, screened_count, seeds_found, passed_count, submit_failed_count, updated_at)
                    VALUES (?, 0, 0, 0, 1, ?)
                    ON CONFLICT(dataset_id) DO UPDATE SET
                        submit_failed_count = submit_failed_count + 1,
                        updated_at = excluded.updated_at
                    """,
                    (dataset_id, now_iso),
                )
            self._update_rl_arm(
                conn,
                dataset_id,
                probe,
                -0.3 if "CORR" in str(reason or "").upper() else -1.0,
                region=str((settings or self.base_settings).get("region") or "USA"),
            )

        # P23: When a good Alpha is rejected specifically for SELF/PROD correlation, enqueue 4-pillar de-correlation rescue
        if "CORR" in str(reason or "").upper():
            res_expr = expression
            res_sett = dict(self.base_settings)
            if settings:
                res_sett.update(dict(settings))
            if not res_expr:
                with self._connect() as conn2:
                    r_row = conn2.execute(
                        "SELECT expression, settings_json, dataset_id, probe, sharpe FROM funnel_reference_db WHERE alpha_id = ?",
                        (str(alpha_id),),
                    ).fetchone()
                    if r_row:
                        res_expr = str(r_row["expression"] or "")
                        dataset_id = dataset_id or str(r_row["dataset_id"] or "")
                        probe = probe or str(r_row["probe"] or "")
                        try:
                            res_sett.update(json.loads(str(r_row["settings_json"] or "{}")))
                        except Exception as _sett_exc:
                            _logger.debug("Failed parsing settings_json in decorrelation rescue: %s", _sett_exc)
            if res_expr:
                self.enqueue_decorrelation_rescue(
                    expression=res_expr,
                    settings=res_sett,
                    dataset_id=dataset_id,
                    probe=probe,
                    priority_sharpe=1.50,
                )

    def enqueue_decorrelation_rescue(
        self,
        *,
        expression: str,
        settings: Mapping[str, Any] | None = None,
        dataset_id: str = "",
        probe: str = "",
        priority_sharpe: float = 1.50,
        max_variants: int = 3,
    ) -> int:
        """Enqueue WorldQuant BRAIN 4-pillar de-correlation variants for a good Alpha blocked by correlation."""
        from worldquant_brain.alpha_yield_booster import generate_decorrelation_variants

        base_sett = dict(self.base_settings)
        if settings:
            base_sett.update(dict(settings))
        kb304_variants = generate_kb304_corr_breaker_variants(
            expression,
            base_sett,
            max_variants=max(2, max_variants),
        )
        variants = list(kb304_variants) + list(generate_decorrelation_variants(
            expression,
            base_sett,
            max_variants=max_variants,
            unavailable_neutralizations=self._unavailable_neutralizations,
        ))
        added = 0
        with self._connect() as conn:
            for v in variants:
                c_expr = str(v.get("expression") or "").strip()
                c_sett = dict(v.get("settings") or base_sett)
                if not c_expr:
                    continue
                sh = _sim_hash(c_expr, c_sett)
                if self._is_tried(conn, sh):
                    continue
                self._mark_tried(conn, sh, c_expr, c_sett, "STAGE2", dataset_id)
                self._session_refinement_queue.append(
                    {
                        "expression": c_expr,
                        "settings": c_sett,
                        "stage": "STAGE2",
                        "dataset_id": dataset_id,
                        "probe": probe or str(v.get("reason") or "decorr_rescue"),
                        "_priority_sharpe": float(priority_sharpe),
                    }
                )
                added += 1
        if added and self._session_refinement_queue:
            self._session_refinement_queue.sort(
                key=lambda item: float(item.get("_priority_sharpe", 0.0)),
                reverse=True,
            )
            if len(self._session_refinement_queue) > 60:
                del self._session_refinement_queue[60:]
        return added

    def ingest_results(self, results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        """Record all outcomes in reference DB, update RL policy, and queue immediate session refinements."""
        promoted = 0
        passed = 0
        rejected = 0
        unsimulated_released = 0
        now_iso = datetime.now(timezone.utc).isoformat()
        near_misses_to_queue: list[tuple[Mapping[str, Any], str]] = []

        _PERMANENT_SYNTAX_TOKENS = (
            "SYNTAX", "INVALID FIELD", "UNKNOWN FIELD", "UNEXPECTED TOKEN",
            "PARSE ERROR", "NOT AVAILABLE FOR", "OPERATOR", "TYPE ERROR",
        )

        with self._connect() as conn:
            for r in results:
                ds_id = str(r.get("dataset_id") or "")
                stage = str(r.get("stage") or "STAGE1")
                probe = str(r.get("probe") or "")
                expr = str(r.get("expression") or "").strip()
                sett = dict(r.get("settings") or self.base_settings)
                sharpe = r.get("sharpe")
                fitness = r.get("fitness")
                turnover = r.get("turnover")
                margin = r.get("margin")
                alpha_id = r.get("alpha_id")
                sh_hash = _sim_hash(expr, sett) if expr else hashlib.sha256(str(alpha_id or now_iso).encode()).hexdigest()

                # P18: Do NOT burn funnel_tried or penalize RL when simulation never completed (API/auth/429/timeout error)
                if not r.get("success") and sharpe is None:
                    err_up = str(r.get("error") or r.get("status") or "").upper()
                    for m_neut in _UNAVAILABLE_NEUT_RE.finditer(err_up):
                        self._unavailable_neutralizations.add(m_neut.group(1).upper())
                    is_syntax_err = any(tok in err_up for tok in _PERMANENT_SYNTAX_TOKENS)
                    if not is_syntax_err:
                        conn.execute("DELETE FROM funnel_tried WHERE sim_hash = ?", (sh_hash,))
                        self._session_seen_hashes.discard(sh_hash)
                        self._db_tried_sig = None
                        self._exhausted_arms.clear()
                        unsimulated_released += 1
                        continue

                if ds_id:
                    conn.execute(
                        """
                        INSERT INTO funnel_dataset_stats (dataset_id, screened_count, seeds_found, passed_count, submit_failed_count, updated_at)
                        VALUES (?, 1, 0, 0, 0, ?)
                        ON CONFLICT(dataset_id) DO UPDATE SET
                            screened_count = screened_count + 1,
                            updated_at = excluded.updated_at
                        """,
                        (ds_id, now_iso),
                    )

                verdict, reason = classify_verdict(r, near_miss_sharpe=self.seed_sharpe_threshold)
                err_blob = f"{r.get('error') or ''} {reason or ''}"
                for m_neut in _UNAVAILABLE_NEUT_RE.finditer(err_blob):
                    self._unavailable_neutralizations.add(m_neut.group(1).upper())

                conn.execute(
                    """
                    INSERT INTO funnel_reference_db (
                        sim_hash, expression, skeleton, settings_json, dataset_id, probe, stage,
                        alpha_id, outcome, reason, sharpe, fitness, turnover, margin, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sim_hash) DO UPDATE SET
                        alpha_id = COALESCE(excluded.alpha_id, funnel_reference_db.alpha_id),
                        outcome = excluded.outcome,
                        reason = excluded.reason,
                        sharpe = COALESCE(excluded.sharpe, funnel_reference_db.sharpe),
                        fitness = COALESCE(excluded.fitness, funnel_reference_db.fitness),
                        turnover = COALESCE(excluded.turnover, funnel_reference_db.turnover),
                        margin = COALESCE(excluded.margin, funnel_reference_db.margin),
                        updated_at = excluded.updated_at
                    """,
                    (
                        sh_hash,
                        expr,
                        _structural_skeleton(expr) if expr else "",
                        json.dumps(sett, sort_keys=True),
                        ds_id,
                        probe,
                        stage,
                        alpha_id,
                        verdict,
                        reason,
                        float(sharpe) if sharpe is not None else None,
                        float(fitness) if fitness is not None else None,
                        float(turnover) if turnover is not None else None,
                        float(margin) if margin is not None else None,
                        now_iso,
                    ),
                )

                _res_reg = str(sett.get("region") or self.base_settings.get("region") or "USA").strip().upper() or "USA"
                if verdict == "PASSED":
                    passed += 1
                    _sh_f = float(sharpe or 1.58)
                    _fit_f = float(fitness or 1.0)
                    _pass_rew = 3.0 + min(2.0, max(0.0, (_sh_f - 1.58) * 0.8 + (_fit_f - 1.0) * 0.5))
                    self._update_rl_arm(conn, ds_id, probe, _pass_rew, region=_res_reg)
                    if ds_id:
                        conn.execute(
                            "UPDATE funnel_dataset_stats SET passed_count = passed_count + 1, updated_at = ? WHERE dataset_id = ?",
                            (now_iso, ds_id),
                        )
                elif verdict == "NEAR_MISS":
                    _is_cons_nm = is_consultant_mode()
                    _nm_sh_f = float(sharpe) if sharpe is not None else 0.0
                    _nm_fit_f = float(fitness) if fitness is not None else 0.0
                    _min_nm_sh = max(float(self.seed_sharpe_threshold), 1.30) if _is_cons_nm else float(self.seed_sharpe_threshold)
                    _min_nm_fit = 0.55 if _is_cons_nm else 0.0
                    _nm_salvageable = (
                        (abs(_nm_sh_f) >= _min_nm_sh and _nm_fit_f >= _min_nm_fit)
                        or _nm_sh_f <= -max(float(self.seed_sharpe_threshold), 1.25 if _is_cons_nm else 0.90)
                        or ("CORR" in str(reason or "").upper() and _nm_sh_f >= (1.45 if _is_cons_nm else float(self.seed_sharpe_threshold)))
                    )
                    self._update_rl_arm(conn, ds_id, probe, +1.2 if _nm_salvageable else +0.5, region=_res_reg)
                    if stage == "STAGE1" and _nm_salvageable:
                        promoted += 1
                        near_misses_to_queue.append((r, reason))
                        if ds_id:
                            conn.execute(
                                "UPDATE funnel_dataset_stats SET seeds_found = seeds_found + 1, updated_at = ? WHERE dataset_id = ?",
                                (now_iso, ds_id),
                            )
                else:
                    rejected += 1
                    _rej_sh = float(sharpe) if sharpe is not None else 0.0
                    if sharpe is not None and _rej_sh <= -1.25 and _res_reg not in {"KOR", "TWN"} and not probe.endswith("_inv"):
                        self._inverse_polarity_hints[(_res_reg, ds_id, probe)] = (
                            self._inverse_polarity_hints.get((_res_reg, ds_id, probe), 0) + 1
                        )
                        _neg_rew = -0.15
                    else:
                        _neg_rew = -0.4 - min(1.2, abs(min(0.0, _rej_sh)) * 0.3)
                    self._update_rl_arm(conn, ds_id, probe, _neg_rew, region=_res_reg)

        # Update prefix early-stop stats & collect strong fields for pairwise synergy
        for r in results:
            if str(r.get("stage") or "STAGE1") != "STAGE1":
                continue
            ds_id = str(r.get("dataset_id") or "")
            fld = _extract_primary_field(str(r.get("expression") or ""))
            sh_val = r.get("sharpe")
            if not ds_id or not fld or sh_val is None:
                continue
            abs_sh = abs(float(sh_val))
            pref = _field_family_prefix(fld)
            if pref:
                if abs_sh < 0.30:
                    self._weak_prefix_counts[(ds_id, pref)] = self._weak_prefix_counts.get((ds_id, pref), 0) + 1
                elif abs_sh >= 0.70:
                    self._weak_prefix_counts[(ds_id, pref)] = 0
            if abs_sh >= 0.85:
                ds_strong = self._strong_fields.setdefault(ds_id, {})
                if abs_sh > abs(ds_strong.get(fld, 0.0)):
                    ds_strong[fld] = float(sh_val)
                self._maybe_enqueue_pairwise_synergy(ds_id, fld, abs_sh)

        for nm_res, nm_reason in near_misses_to_queue:
            self._enqueue_immediate_refinement(nm_res, nm_reason)

        return {"promoted": promoted, "passed": passed, "rejected": rejected, "unsimulated_released": unsimulated_released}


    def purge_false_failures(self) -> dict[str, int]:
        """Release funnel_tried & funnel_reference_db entries that never actually simulated (sharpe IS NULL)."""
        with self._connect() as conn:
            before_tried = int(conn.execute("SELECT COUNT(*) FROM funnel_tried").fetchone()[0] or 0)
            before_ref = int(conn.execute("SELECT COUNT(*) FROM funnel_reference_db").fetchone()[0] or 0)

            # P152: Ensure indexes exist so 600k+ purge runs in <0.5s via NOT EXISTS instead of O(N*M) NOT IN scan
            conn.execute("CREATE INDEX IF NOT EXISTS idx_funnel_ref_simhash ON funnel_reference_db(sim_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_funnel_tried_simhash ON funnel_tried(sim_hash)")

            # 1. Remove REJECTED rows in funnel_reference_db that have NULL sharpe (unsimulated API failures)
            cur_ref = conn.execute(
                "DELETE FROM funnel_reference_db WHERE UPPER(outcome) = 'REJECTED' AND sharpe IS NULL"
            )
            deleted_ref = int(cur_ref.rowcount or 0)

            # 2. Remove funnel_tried rows that do NOT have a real simulated entry (sharpe IS NOT NULL) in funnel_reference_db
            cur_tried = conn.execute(
                """DELETE FROM funnel_tried
                   WHERE NOT EXISTS (
                       SELECT 1 FROM funnel_reference_db r
                       WHERE r.sim_hash = funnel_tried.sim_hash AND r.sharpe IS NOT NULL
                   )"""
            )
            deleted_tried = int(cur_tried.rowcount or 0)

            # 3. Reset heavily negative RL arms that only had false failures (seeds_found=0 and passed_count=0)
            conn.execute(
                """DELETE FROM funnel_rl_policy
                   WHERE reward_sum < -5.0 AND dataset_id IN (
                       SELECT dataset_id FROM funnel_dataset_stats WHERE seeds_found = 0 AND passed_count = 0
                   )"""
            )

            after_tried = int(conn.execute("SELECT COUNT(*) FROM funnel_tried").fetchone()[0] or 0)
            after_ref = int(conn.execute("SELECT COUNT(*) FROM funnel_reference_db").fetchone()[0] or 0)

        self._session_seen_hashes.clear()
        self._db_tried_sig = None
        self._exhausted_arms.clear()
        return {
            "before_tried": before_tried,
            "after_tried": after_tried,
            "deleted_tried": deleted_tried,
            "before_ref": before_ref,
            "after_ref": after_ref,
            "deleted_ref": deleted_ref,
        }

    def _fill_combinatorial_fallback(
        self,
        conn: sqlite3.Connection,
        datasets_fields: Mapping[str, Sequence[str]],
        *,
        batch_size: int,
        out: list[dict[str, Any]],
        submitted_skels: set[str],
        failure_toks: list[frozenset[str]],
        is_cons: bool,
    ) -> None:
        """Deterministically synthesize multi-field / multi-window Gold-safe candidates when single-field arms saturate."""
        pool: list[tuple[str, str]] = []
        for ds_k, f_list in datasets_fields.items():
            if str(ds_k or "").lower() == "univ1":
                continue
            for raw_f in f_list:
                f_str = str(raw_f or "").strip()
                if not f_str or is_obscure_footnote_field(f_str):
                    continue
                if f_str.startswith("VEC:"):
                    f_str = f"vec_avg({f_str[4:].strip()})"
                pool.append((str(ds_k), f_str))
        if len(pool) < 2:
            return
        windows = (5, 10, 20, 42, 63, 126, 252)
        decays = (0, 2, 4, 6, 8)
        neuts = ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET")
        templates = (
            "group_rank(ts_zscore({a} - {b}, {w}), {g})",
            "group_rank(ts_corr(rank({a}), rank({b}), {w}), {g})",
            "group_neutralize(vector_neut(ts_rank({a}, {w}), ts_rank({b}, {w})), {g})",
            "ts_decay_linear(group_rank(ts_regression(winsorize(ts_backfill({a}, 20), std=4.0), winsorize(ts_backfill({b}, 20), std=4.0), {w}, rettype=0), {g}), 5)",
            "group_rank(ts_delta({a} / (abs({b}) + 0.001), {w}), {g})",
            "ts_target_tvr_decay(group_neutralize(rank({a}) - rank({b}), {g}), lambda_min=0, lambda_max=1, target_tvr=0.18)",
        )
        n_pool = len(pool)
        attempts = 0
        max_attempts = max(200, batch_size * 25)
        while len(out) < batch_size and attempts < max_attempts:
            idx = self._infinite_combo_cursor
            self._infinite_combo_cursor += 1
            attempts += 1
            ds_a, fld_a = pool[idx % n_pool]
            stride = 1 + ((idx // n_pool) % max(1, n_pool - 1))
            ds_b, fld_b = pool[(idx + stride) % n_pool]
            if fld_a == fld_b:
                continue
            w = windows[(idx // 7) % len(windows)]
            d = decays[(idx // 49) % len(decays)]
            neut = neuts[(idx // 245) % len(neuts)]
            grp = neut.lower()
            tmpl = templates[(idx // 3) % len(templates)]
            expr = tmpl.format(a=fld_a, b=fld_b, w=w, g=grp)
            sett = dict(self.base_settings)
            sett.update(default_sim_profile_for_dataset(ds_a))
            sett["decay"] = max(d, min_decay_for_expression(expr, ds_a))
            sett["neutralization"] = neut
            sh = _sim_hash(expr, sett)
            if self._is_tried(conn, sh):
                continue
            if self._is_repelled_by_reference(expr, submitted_skels, failure_toks):
                self._mark_tried(conn, sh, expr, sett, "REPELLED", ds_a)
                continue
            if contains_locked_above_gold_operator(expr) or not lint_fastexpr(expr, sett, consultant_mode=is_cons).get("ok", False):
                self._mark_tried(conn, sh, expr, sett, "LINT_BLOCKED", ds_a)
                continue
            self._mark_tried(conn, sh, expr, sett, "STAGE1_INFINITE_COMBO", ds_a)
            out.append(
                {
                    "expression": expr,
                    "settings": sett,
                    "stage": "STAGE1",
                    "dataset_id": ds_a,
                    "probe": f"combo_w{w}",
                    "field": f"{fld_a}|{fld_b}",
                }
            )

    def summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            tried = int(conn.execute("SELECT COUNT(*) FROM funnel_tried").fetchone()[0])
            ref_rows = conn.execute(
                "SELECT outcome, COUNT(*) AS cnt FROM funnel_reference_db GROUP BY outcome"
            ).fetchall()
            outcomes = {str(r["outcome"]): int(r["cnt"]) for r in ref_rows}
            rl_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT arm_key, pulls, ROUND(reward_sum, 2) AS reward_sum FROM funnel_rl_policy ORDER BY reward_sum DESC LIMIT 10"
                ).fetchall()
            ]
            ds_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM funnel_dataset_stats ORDER BY passed_count DESC, seeds_found DESC"
                ).fetchall()
            ]
        return {
            "tried_total": tried,
            "session_refinement_queue": len(self._session_refinement_queue),
            "reference_outcomes": outcomes,
            "top_rl_arms": rl_rows,
            "datasets": ds_rows,
        }


# ---------------------------------------------------------------------------
# P98 Consultant Profit-Max: 12.5% / 30% Turnover Kink & IPS Reward
# ---------------------------------------------------------------------------
def compute_turnover_kink_penalty(turnover: float) -> float:
    """Piecewise turnover penalty reflecting BRAIN Fitness denominator & Consultant IPS kink at 12.5% and 30%."""
    tv = max(0.0, float(turnover))
    if tv < 0.01:
        return 0.50
    if tv <= 0.125:
        return 0.0
    if tv <= 0.30:
        return 0.85 * ((tv - 0.125) / 0.175)
    return 0.85 + 2.20 * ((tv - 0.30) / 0.40)


def compute_ips_reward(
    *,
    sharpe: float,
    fitness: float,
    turnover: float,
    returns: float = 0.0,
    sub_universe_sharpe: float = 0.0,
    is_power_pool: bool = False,
    is_atom: bool = False,
) -> float:
    """Estimate Consultant IPS-aligned reward with 12.5%/30% turnover kink and Power Pool/ATOM bonuses."""
    sh = float(sharpe)
    fit = float(fitness)
    ret = float(returns)
    sub_sh = float(sub_universe_sharpe)
    penalty = compute_turnover_kink_penalty(turnover)
    base = 0.50 * sh + 0.35 * fit + 0.15 * max(0.0, sub_sh) + 0.80 * max(0.0, ret)
    bonus = (0.25 if is_power_pool else 0.0) + (0.20 if is_atom else 0.0)
    return round(base + bonus - penalty, 6)


# ---------------------------------------------------------------------------
# P99 4-Track High-Yield Alpha Generation Engine
# ---------------------------------------------------------------------------
POWER_POOL_CLEAN_PROBES: tuple[tuple[str, str], ...] = (
    # Track A (35%): Zero ts_backfill, zero group_backfill, <=3 fields, <=8 total ops
    ("pp_clean_z60_sub", "group_rank(ts_zscore({f}, 60), subindustry)"),
    ("pp_clean_rank126_ind", "group_rank(ts_rank({f}, 126), industry)"),
    ("pp_clean_delta20_std60", "group_rank(ts_delta({f}, 20) / (ts_std_dev({f}, 60) + 0.001), subindustry)"),
    ("pp_clean_tvr_decay15", "ts_target_tvr_decay(group_neutralize(rank({f}), industry), lambda_min=0, lambda_max=1, target_tvr=0.15)"),
    ("pp_clean_cap_norm_tvr", "ts_target_tvr_decay(group_rank({f} / (cap + 0.001), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.18)"),
    ("pp_clean_av_diff60", "group_rank(ts_av_diff({f}, 60), industry)"),
    ("pp_clean_scale120_sub", "group_rank(ts_scale({f}, 120), subindustry)"),
    ("pp_clean_decay10_neg", "ts_decay_linear(group_rank(-{f}, subindustry), 10)"),
)

GOLD_UNUSED_OP_PROBES: tuple[tuple[str, str], ...] = (
    # Track C (15%): Activate 25+ previously unused Gold Consultant operators
    ("gold_vector_neut_ret", "group_neutralize(vector_neut(rank({f}), rank(returns)), subindustry)"),
    ("gold_regression_proj_vol", "group_rank(regression_proj(rank({f}), rank(ts_std_dev(returns, 60))), industry)"),
    ("gold_vector_proj_cap", "group_rank(vector_proj(rank({f}), rank(cap)), subindustry)"),
    ("gold_ts_entropy_filter", "group_rank(-ts_entropy(returns, 20) * ts_rank({f}, 63), industry)"),
    ("gold_arg_max_min_spread", "group_rank(ts_arg_max({f}, 60) - ts_arg_min({f}, 60), subindustry)"),
    ("gold_ts_cov_ret60", "group_rank(ts_covariance({f}, returns, 60), subindustry)"),
    ("gold_tvr_decay18_neut", "ts_target_tvr_decay(group_neutralize(ts_zscore({f}, 63), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.18)"),
    ("gold_sigmoid_z60", "group_neutralize(sigmoid(ts_zscore({f}, 60)), subindustry)"),
    ("gold_tanh_z60", "group_neutralize(tanh(ts_zscore({f}, 60)), industry)"),
    ("gold_ts_min_diff_20", "group_rank(ts_min_diff({f}, 20), subindustry)"),
    ("gold_ts_min_max_cps_60", "group_rank(ts_min_max_cps({f}, 60), industry)"),
    ("gold_ts_min_max_diff_60", "group_rank(ts_min_max_diff({f}, 60), subindustry)"),
    ("gold_ts_skewness_60", "group_rank(-ts_skewness({f}, 60), industry)"),
    ("gold_ts_count_nans_60", "group_rank(-ts_count_nans({f}, 60), subindustry)"),
    ("gold_ts_product_20", "group_rank(ts_product(1 + ts_zscore({f}, 20) * 0.01, 20), industry)"),
    ("gold_ts_quantile_63", "group_rank(ts_quantile({f}, 63), subindustry)"),
    ("gold_ts_sum_20_cap", "group_rank(ts_sum({f}, 20) / (cap + 0.001), industry)"),
    ("gold_ts_corr_vol_60", "group_rank(ts_corr({f}, volume, 60), subindustry)"),
    ("gold_ts_delay_spread_20", "group_rank({f} - ts_delay({f}, 20), industry)"),
    ("gold_days_from_last_chg", "group_rank({f}, subindustry) * inverse(1 + days_from_last_change({f}))"),
    ("gold_normalize_sub", "group_neutralize(normalize({f}), subindustry)"),
    ("gold_quantile_ind", "group_neutralize(quantile({f}), industry)"),
    ("gold_reverse_ts_rank", "group_rank(reverse(ts_rank({f}, 63)), subindustry)"),
    ("gold_scale_cap_neut", "scale(group_neutralize({f}, industry))"),
    ("gold_sqrt_abs_sign", "group_rank(sign({f}) * sqrt(abs({f})), subindustry)"),
    ("gold_group_cartesian_prod", "group_rank(ts_zscore({f}, 60), densify(group_cartesian_product(sector, exchange)))"),
    ("gold_group_extra_sub", "group_neutralize(group_extra({f}, 1, subindustry), industry)"),
    ("gold_if_else_nan_guard", "group_rank(if_else(is_nan({f}), 0, {f}), subindustry)"),
)


def filter_v8_seeds_for_region(
    region: str = "USA",
    seeds: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Filter V8_ECONOMIC_HYPOTHESIS_SEEDS against the 10-region Gold whitelist (strictly excluding KOR/TWN/HKG)."""
    reg_u = str(region or "USA").strip().upper() or "USA"
    _allow_campaign = os.getenv("BRAIN_INCLUDE_CAMPAIGN_REGIONS", "true").strip().lower() in ("1", "true", "yes")
    _allowed_regs = GOLD_REGION_WHITELIST | (LOCKED_GM_REGIONS if _allow_campaign else set())
    if reg_u not in _allowed_regs:
        return []
    src_seeds = V8_ECONOMIC_HYPOTHESIS_SEEDS if seeds is None else seeds
    out: list[dict[str, Any]] = []
    for raw in src_seeds:
        if not isinstance(raw, Mapping):
            continue
        raw_regs = raw.get("regions")
        if raw_regs is None and raw.get("region"):
            raw_regs = [raw.get("region")]
        if raw_regs is not None:
            _inc_camp = str(os.getenv("BRAIN_INCLUDE_CAMPAIGN_REGIONS", "true")).strip().lower() in ("1", "true", "yes", "on")
            allowed = {str(r).strip().upper() for r in raw_regs if str(r).strip()}
            if not _inc_camp:
                allowed = (allowed - LOCKED_GM_REGIONS) & GOLD_REGION_WHITELIST
        else:
            ds_low = str(raw.get("dataset_id") or "").strip().lower()
            expr_low = str(raw.get("expression") or "").lower()
            is_usa_only = ds_low in _USA_ONLY_SEED_DATASETS or any(
                tok in expr_low for tok in ("fnd6_", "anl4_", "scl12_", "nws12_", "nws18_", "pv13_")
            )
            allowed = {"USA"} if is_usa_only else set(GOLD_REGION_WHITELIST)
        if reg_u in allowed:
            item = dict(raw)
            item["allowed_regions"] = tuple(sorted(allowed))
            out.append(item)
    return out


USA_D0_LOW_FREQ_PROBES: tuple[tuple[str, str], ...] = (
    ("usa_d0_lf_ts_rank126", "ts_decay_linear(group_rank(ts_rank({f}, 126), subindustry), 8)"),
    ("usa_d0_lf_scale120", "ts_decay_linear(group_rank(ts_scale({f}, 120), industry), 6)"),
    ("usa_d0_lf_tvr12", "ts_target_tvr_decay(group_neutralize(ts_zscore({f}, 63), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.12)"),
)


def build_usa_d0_low_freq_candidates(
    fields: Sequence[str],
    *,
    dataset_id: str = "fundamental6",
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Build dedicated USA Delay=0 low-frequency candidates (decay>=6, target TO<=30%)."""
    out: list[dict[str, Any]] = []
    clean_fields = [str(f).strip() for f in (fields or ()) if str(f).strip() and not is_obscure_footnote_field(str(f))]
    for idx, raw_f in enumerate(clean_fields):
        if len(out) >= max(1, int(limit)):
            break
        pname, tmpl = USA_D0_LOW_FREQ_PROBES[idx % len(USA_D0_LOW_FREQ_PROBES)]
        expr = _format_probe(tmpl, raw_f)
        out.append({
            "name": f"{pname}_{idx}",
            "expression": expr,
            "dataset_id": str(dataset_id),
            "slot": "USA_D0_LOW_FREQ",
            "settings": {
                "instrumentType": "EQUITY",
                "region": "USA",
                "universe": "TOP3000",
                "delay": 0,
                "decay": 6,
                "neutralization": "SECTOR",
                "truncation": 0.05,
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
                "nanHandling": "ON",
                "language": "FASTEXPR",
                "visualization": False,
            },
        })
    return out


CHN_ROBUST_PROBES: tuple[tuple[str, str], ...] = (
    ("chn_robust_ts_rank63", "if_else(abs(returns) < 0.095, ts_decay_linear(group_rank(ts_rank({f}, 63), subindustry), 6), nan)"),
    ("chn_robust_zscore120", "if_else(abs(returns) < 0.095, ts_decay_linear(group_neutralize(ts_zscore({f}, 120), industry), 8), nan)"),
    ("chn_robust_tvr15", "trade_when(volume > adv20 * 0.5, ts_target_tvr_decay(group_neutralize(ts_rank({f}, 63), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.15), abs(returns) > 0.095)"),
)


def build_chn_d0_cac_candidates(
    fields: Sequence[str],
    *,
    dataset_id: str = "china_funda_data",
    delay: int = 0,
    decay: int = 6,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Build CHN TOP2000U CAC 2026 price-limit (abs(returns)<0.095) Robust-Universe candidates."""
    out: list[dict[str, Any]] = []
    clean_fields = [str(f).strip() for f in (fields or ()) if str(f).strip() and not is_obscure_footnote_field(str(f))]
    dly = 0 if int(delay) == 0 else 1
    dcy = max(4, int(decay))
    for idx, raw_f in enumerate(clean_fields):
        if len(out) >= max(1, int(limit)):
            break
        pname, tmpl = CHN_ROBUST_PROBES[idx % len(CHN_ROBUST_PROBES)]
        expr = _format_probe(tmpl, raw_f)
        out.append({
            "name": f"{pname}_{idx}",
            "expression": expr,
            "dataset_id": str(dataset_id),
            "slot": "CHN_CAC_D0" if dly == 0 else "CHN_CAC_ROBUST",
            "settings": {
                "instrumentType": "EQUITY",
                "region": "CHN",
                "universe": "TOP2000U",
                "delay": dly,
                "decay": dcy,
                "neutralization": "SECTOR",
                "truncation": 0.08,
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
                "nanHandling": "ON",
                "maxTrade": "OFF",
                "language": "FASTEXPR",
                "visualization": False,
            },
        })
    return out

VECTOR_AGG_OPS: tuple[str, ...] = ("vec_avg", "vec_max", "vec_min", "vec_range", "vec_stddev", "vec_count")


def classify_field_semantic_role(field_name: str, field_type: str = "") -> str:
    """Classify a BRAIN data field into an economic role for Track B multi-field pairing."""
    fn = str(field_name or "").strip().lower()
    ft = str(field_type or "").strip().upper()
    if "(" not in fn and (ft == "VECTOR" or fn.startswith(("vec:", "vec_")) or "_vec" in fn):
        return "vector"
    if any(k in fn for k in ("roe", "roa", "margin", "ebit", "ebitda", "income", "profit", "gross")):
        return "profitability"
    if any(k in fn for k in ("cash", "fcf", "ocf", "capex", "dividend")):
        return "cashflow"
    if any(k in fn for k in ("cap", "ev", "book", "sales", "rev", "price", "pe", "pb", "val")):
        return "valuation"
    if any(k in fn for k in ("est_", "eps", "anl", "analyst", "target", "rec", "revise", "surprise")):
        return "revision"
    if any(k in fn for k in ("iv", "implied", "skew", "put", "call", "opt", "gamma", "delta")):
        return "option_iv"
    if any(k in fn for k in ("vol", "std", "var", "beta", "risk", "sigma")):
        return "volatility"
    if any(k in fn for k in ("adv", "volume", "turnover", "liq", "spread", "vwap", "close")):
        return "liquidity"
    return "generic"


def build_four_track_candidates(
    fields: list[str | Mapping[str, Any]],
    *,
    region: str = "USA",
    dataset_id: str = "fundamental6",
    near_miss_alphas: list[Mapping[str, Any]] | None = None,
    limit: int = 24,
) -> list[dict[str, Any]]:
    """Generate a 4-track high-yield candidate batch (35% Track A PP-Clean, 35% Track B Economic Pair,
    15% Track C Unused Gold Ops, 15% Track D Near-Miss Orthogonal Synthesis).
    """
    norm_fields: list[tuple[str, str]] = []
    for item in fields or []:
        if isinstance(item, Mapping):
            fname = str(item.get("id") or item.get("name") or "").strip()
            ftype = str(item.get("type") or "").strip().upper()
        else:
            fname = str(item or "").strip()
            ftype = ""
        if fname:
            _role = classify_field_semantic_role(fname, ftype)
            if fname.upper().startswith("VEC:"):
                fname = fname[4:].strip()
                _role = "vector"
            if fname:
                norm_fields.append((fname, _role))

    by_role: dict[str, list[str]] = {}
    for fname, role in norm_fields:
        by_role.setdefault(role, []).append(fname)

    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _push(track: str, name: str, expr: str, pp_clean: bool = False) -> None:
        if expr in seen or len(out) >= limit:
            return
        seen.add(expr)
        out.append(
            {
                "track": track,
                "name": name,
                "expression": expr,
                "region": str(region).upper(),
                "dataset_id": str(dataset_id),
                "power_pool_clean": pp_clean,
            }
        )

    # Track A (35%): Power-Pool-Clean (ZERO ts_backfill / group_backfill)
    n_a = max(1, int(round(limit * 0.35)))
    non_vec = [f for f, r in norm_fields if r != "vector"] or [f"vec_avg({f})" for f, _ in norm_fields]
    for idx, f in enumerate(non_vec):
        if len(out) >= n_a:
            break
        pname, tmpl = POWER_POOL_CLEAN_PROBES[idx % len(POWER_POOL_CLEAN_PROBES)]
        _push("TRACK_A_PP_CLEAN", f"{pname}_{idx}", tmpl.format(f=f), pp_clean=True)

    # Track B (35%): Economic Multi-Field Pairing & VECTOR Aggregation
    n_b_target = len(out) + max(1, int(round(limit * 0.35)))
    # 1) VECTOR fields with vec_avg/vec_max/vec_min/vec_range/vec_stddev/vec_count
    for v_idx, vf in enumerate(by_role.get("vector", [])):
        if len(out) >= n_b_target:
            break
        vop = VECTOR_AGG_OPS[v_idx % len(VECTOR_AGG_OPS)]
        _push("TRACK_B_ECONOMIC_PAIR", f"vec_{vop}_{v_idx}", f"group_rank(ts_zscore({vop}({vf}), 60), subindustry)", pp_clean=True)
    # 2) Profitability / Cashflow vs Valuation
    qual_fields = by_role.get("profitability", []) + by_role.get("cashflow", [])
    val_fields = by_role.get("valuation", [])
    for qi, qf in enumerate(qual_fields):
        if len(out) >= n_b_target:
            break
        vf = val_fields[qi % len(val_fields)] if val_fields else "cap"
        _push(
            "TRACK_B_ECONOMIC_PAIR",
            f"econ_qual_val_{qi}",
            f"group_rank(ts_rank({qf} / (abs({vf}) + 0.001), 126), subindustry)",
            pp_clean=True,
        )
    # 3) Revision x Low-Vol / Option IV
    rev_fields = by_role.get("revision", [])
    iv_fields = by_role.get("option_iv", []) + by_role.get("volatility", [])
    for ri, rf in enumerate(rev_fields):
        if len(out) >= n_b_target:
            break
        if iv_fields:
            ivf = iv_fields[ri % len(iv_fields)]
            expr = f"rank(ts_delta({rf}, 20)) * rank(-ts_zscore({ivf}, 60))"
        else:
            expr = f"group_rank(ts_zscore({rf}, 63), industry) * (1 - 0.5 * rank(ts_std_dev(returns, 60)))"
        _push("TRACK_B_ECONOMIC_PAIR", f"econ_rev_vol_{ri}", expr, pp_clean=False)
    # 4) Pairwise fallback across distinct non-vector fields (backfill fundamental ratios to prevent sparse 0.0 metrics)
    _ds_is_fnd = any(k in str(dataset_id or "").lower() for k in ("fnd", "fundamental", "balance", "income", "cashflow"))
    for i in range(0, max(0, len(non_vec) - 1)):
        if len(out) >= n_b_target:
            break
        f1, f2 = non_vec[i], non_vec[(i + 1) % len(non_vec)]
        if f1 != f2:
            _n_expr = (
                f"ts_backfill({f1}, 60) / (abs(ts_backfill({f2}, 60)) + 0.001)"
                if (_ds_is_fnd and "vec_" not in str(f1) and "vec_" not in str(f2))
                else f"{f1} / (abs({f2}) + 0.001)"
            )
            _push(
                "TRACK_B_ECONOMIC_PAIR",
                f"econ_ratio_{i}",
                f"ts_target_tvr_decay(group_neutralize(rank({_n_expr}), industry), lambda_min=0, lambda_max=1, target_tvr=0.15)",
                pp_clean=(not _ds_is_fnd),
            )

    # Track C (15%): Unused Gold Operators & Surveyed Region-Specialized Templates
    reg_u = str(region or "USA").strip().upper() or "USA"
    if reg_u == "CHN":
        for idx, f in enumerate(non_vec[:3]):
            _push(
                "TRACK_C_GOLD_OPS",
                f"chn_size_bucket_{idx}",
                f'group_neutralize(rank(ts_zscore(ts_backfill({f}, 20), 120)), densify(bucket(rank(cap), range="0, 1, 0.05")))',
                pp_clean=False,
            )
            _push(
                "TRACK_C_GOLD_OPS",
                f"chn_limit_contrarian_{idx}",
                f"if_else(abs(returns) < 0.095, ts_decay_linear(group_rank(ts_rank({f}, 126), sector), 8), nan)",
                pp_clean=False,
            )
    elif reg_u in {"KOR", "TWN", "HKG"}:
        for idx, f in enumerate(non_vec[:3]):
            _push(
                "TRACK_C_GOLD_OPS",
                f"asia_gm_stable_{idx}",
                f"ts_decay_linear(group_rank(ts_rank({f}, 126), subindustry), 8)",
                pp_clean=True,
            )
            _push(
                "TRACK_C_GOLD_OPS",
                f"asia_gm_lottery_rev_{idx}",
                f"ts_decay_linear(group_rank({f}, subindustry) * rank(-ts_rank(returns, 21)), 8)",
                pp_clean=True,
            )
    elif reg_u in {"ASI", "GLB"}:
        for idx, f in enumerate(non_vec[:3]):
            _push(
                "TRACK_C_GOLD_OPS",
                f"multictry_rank_{idx}",
                f"ts_decay_linear(group_rank(ts_rank({f}, 120), country), 6)",
                pp_clean=True,
            )
    n_c_target = len(out) + max(1, int(round(limit * 0.15)))
    for idx, f in enumerate(non_vec):
        if len(out) >= n_c_target:
            break
        gname, gtmpl = GOLD_UNUSED_OP_PROBES[idx % len(GOLD_UNUSED_OP_PROBES)]
        _push("TRACK_C_GOLD_OPS", f"{gname}_{idx}", gtmpl.format(f=f), pp_clean=False)

    # Track D (15%): Near-Miss Orthogonal Synthesis & Turnover Repair
    nm = [a for a in (near_miss_alphas or []) if str(a.get("expression") or "").strip()]
    from worldquant_brain.fastexpr_linter import contains_turnover_wrapper as _contains_tvr_wrap
    for i in range(len(nm)):
        if len(out) >= limit:
            break
        expr_a = str(nm[i]["expression"]).strip()
        tv_a = float(nm[i].get("turnover", 0.0) or 0.0)
        if tv_a > 0.30 and not _contains_tvr_wrap(expr_a):
            _push("TRACK_D_NEARMISS_SYNTH", f"nm_tvr_repair_{i}", f"ts_decay_linear(hump({expr_a}, hump=0.001), 6)")
        if i + 1 < len(nm):
            expr_b = str(nm[i + 1]["expression"]).strip()
            if expr_a != expr_b:
                _push("TRACK_D_NEARMISS_SYNTH", f"nm_vec_neut_{i}", f"group_neutralize(vector_neut(rank({expr_a}), rank({expr_b})), subindustry)")
                _push("TRACK_D_NEARMISS_SYNTH", f"nm_reg_proj_{i}", f"group_neutralize(regression_proj(rank({expr_a}), rank({expr_b})), industry)")
                _push("TRACK_D_NEARMISS_SYNTH", f"nm_blend_{i}", f"0.5 * group_rank({expr_a}, subindustry) + 0.5 * group_rank({expr_b}, subindustry)")

    return out[:limit]


LOCKED_ABOVE_GOLD_OPERATORS: frozenset[str] = frozenset({
    "regression_neut", "ts_ir", "ts_max", "ts_min",  "ts_decay_exp_window", "clamp", "keep", "convert",  # P118_ADD_TS_MAX_MIN_LOCK
    "vec_ir", "vec_skewness", "vec_kurtosis", "scale_down", "to_nan", "jump_decay",
    "group_max", "group_min",
})


def contains_locked_above_gold_operator(expression: str) -> bool:
    """Return True if expression uses an Expert/Master-locked operator on a Gold account."""
    import re as _re
    tokens = set(_re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(expression or "")))
    return bool(tokens & LOCKED_ABOVE_GOLD_OPERATORS)


def load_p109_expanded_seeds() -> list[dict[str, str]]:
    """P109: Load 36 kb_v154_alpha_seeds + 12 previously idle Gold operator templates."""
    from worldquant_brain.near_miss_rescuer import P109_GOLD_OPERATOR_TEMPLATES, P109_CROSS_REGION_DATASETS

    seeds: list[dict[str, str]] = []
    try:
        from worldquant_brain.kb_v154_alpha_seeds import V154_KB_SURVEY_ALPHA_SEEDS as KB_V154_ALPHA_SEEDS

        for idx, item in enumerate(KB_V154_ALPHA_SEEDS):
            expr = item.get("expression") if isinstance(item, dict) else str(item)
            if expr:
                seeds.append({"source": "kb_v154", "id": f"kb154_{idx}", "expression": str(expr)})
    except Exception as _seed_exc:
        _logger.debug("Failed loading kb_v154_alpha_seeds: %s", _seed_exc)
    for idx, tmpl in enumerate(P109_GOLD_OPERATOR_TEMPLATES):
        seeds.append({"source": "p109_gold_ops", "id": f"gold_op_{idx}", "expression": tmpl})
    _ = P109_CROSS_REGION_DATASETS
    return seeds
# =============================================================================
# P120_V180_V183_SEEDS: Gold-safe, Power-Pool-eligible (<=8 ops, <=3 fields)
# =============================================================================
P120_V180_V183_POWER_POOL_SEEDS: tuple[tuple[str, str], ...] = (
    (
        "novy_marx_12_7m_mom",
        "group_rank(ts_delay(close, 147) / ts_delay(close, 252) - 1, subindustry)",
    ),
    (
        "pontiff_woodgate_net_issuance",
        "group_rank(-ts_delta(sharesout, 252) / ts_delay(sharesout, 252), industry)",
    ),
    (
        "da_gurun_frog_in_the_pan",
        "group_rank(sign(ts_sum(returns, 252)) * (ts_sum(returns < 0, 252) - ts_sum(returns > 0, 252)), subindustry)",
    ),
    (
        "george_hwang_52w_rank_proxy",
        "ts_decay_linear(group_rank(ts_rank(close, 252), subindustry), 5)",
    ),
    (
        "v181_asi_currency_safe_ratio",
        "group_rank(ts_zscore(ts_rank(close / vwap, 20), 60), country)",
    ),
)
# =============================================================================
# P121_V184_V186_TEMPLATES (CAPM Residual, Per-Share Cleaning, Gold-Safe OLS)
# =============================================================================
P121_V184_V186_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "v184_capm_residual_template",
        "group_zscore(ts_decay_linear(ts_regression(winsorize(ts_backfill(ebitda, 63), std=4.0), group_mean(winsorize(ts_backfill(ebitda, 63), std=4.0), log(ts_mean(cap, 21)), sector), 252, rettype=0), 5), sector)",
    ),
    (
        "v186_per_share_retained_earnings",
        "group_rank(ts_delta(retained_earnings / sharesout, 90), market)",
    ),
)


def build_gold_safe_ols_regression_neut(data1: str, data2: str, group: str = "market") -> str:
    """v186 YW82626 Gold-safe single-expression OLS residualization using only group_mean (zero group_sum)."""
    mean_y = f"group_mean({data1}, 1, {group})"
    mean_x = f"group_mean({data2}, 1, {group})"
    dy = f"({data1} - {mean_y})"
    dx = f"({data2} - {mean_x})"
    slope = f"(group_mean({dx} * {dy}, 1, {group}) / (group_mean({dx} * {dx}, 1, {group}) + 0.000001))"
    return f"({dy} - {dx} * {slope})"
def filter_batch_canonical_equiv(batch: list[dict[str, Any]], seen_keys: set[str] | None = None) -> list[dict[str, Any]]:
    """P122_FILTER_BATCH_CANONICAL_EQUIV: Prune mathematically equivalent monotone/alias clones pre-sim."""
    from worldquant_brain.canonical_ast import canonical_equivalence_key
    seen = seen_keys if seen_keys is not None else set()
    out: list[dict[str, Any]] = []
    for item in batch:
        expr = str((item or {}).get('expression') or '')
        key = canonical_equivalence_key(expr) if expr else ''
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        out.append(item)
    return out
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
_KB_RUNTIME_SEEDS_CACHE: dict[str, Any] = {"key": None, "all": [], "pp": []}


def load_compiled_kb_runtime_seeds(
    max_seeds: int | None = 200,
    *,
    offset: int = 0,
    power_pool_only: bool = False,
) -> list[str]:
    """P124_LOAD_COMPILED_KB_RUNTIME_SEEDS: Load clean, Gold-safe FastExpr seeds compiled from latest KB."""
    import json as _p124_json
    from pathlib import Path as _p124_Path
    p = _p124_Path(__file__).resolve().parent.parent / 'data_persistence' / 'kb_runtime_seeds.json'
    if not p.exists():
        return []
    try:
        st = p.stat()
        ckey = (str(p), st.st_mtime_ns, st.st_size)
        if _KB_RUNTIME_SEEDS_CACHE["key"] != ckey:
            data = _p124_json.loads(p.read_text(encoding='utf-8'))
            seeds = data.get('seeds') if isinstance(data, dict) else []
            all_exprs: list[str] = []
            pp_exprs: list[str] = []
            for rec in (seeds or []):
                if not isinstance(rec, dict):
                    continue
                expr = str(rec.get('expression') or '').strip()
                if not expr:
                    continue
                all_exprs.append(expr)
                if rec.get('power_pool_op_ok'):
                    pp_exprs.append(expr)
            _KB_RUNTIME_SEEDS_CACHE["all"] = all_exprs
            _KB_RUNTIME_SEEDS_CACHE["pp"] = pp_exprs
            _KB_RUNTIME_SEEDS_CACHE["key"] = ckey
        pool = _KB_RUNTIME_SEEDS_CACHE["pp"] if power_pool_only else _KB_RUNTIME_SEEDS_CACHE["all"]
        start_off = max(0, int(offset or 0))
        sliced = pool[start_off:] if max_seeds is None else pool[start_off : start_off + max_seeds]
        return list(sliced)
    except Exception:
        return []
