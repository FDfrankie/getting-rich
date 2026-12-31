"""Diverse multi-domain WorldQuant BRAIN FASTEXPR template families to avoid 7-skeleton saturation."""
from __future__ import annotations

import math
import random
from typing import Callable

from worldquant_brain.expr_kernel import split_last_semicolon_stmt as _ek_split_last_semicolon_stmt


_VALID_GROUPS: tuple[str, ...] = ("subindustry", "industry", "sector", "country", "market")


def _grp() -> str:
    return random.choice(["subindustry", "industry", "sector"])


def _normalize_group(grp: str | None, default: str | None = None) -> str:
    cand = str(grp or "").strip().lower()
    if cand in _VALID_GROUPS:
        return cand
    if default is not None:
        d_cand = str(default).strip().lower()
        if d_cand in _VALID_GROUPS:
            return d_cand
    return _grp()


def _apply_hump_if_valid(tail: str, apply_hump: float | None) -> str:
    if apply_hump is None:
        return tail
    try:
        hv = float(apply_hump)
    except (TypeError, ValueError):
        return tail
    if math.isfinite(hv) and 0.0 < hv <= 0.0015:
        return f"hump({tail}, hump={hv})"
    return tail


def _w_short() -> int:
    return random.choice([3, 5, 7, 8, 10, 11, 13, 15, 17, 19, 20])


def _w_med() -> int:
    return random.choice([20, 23, 29, 30, 37, 40, 43, 53, 60, 63, 73, 89, 90, 107, 120])


def _w_long() -> int:
    return random.choice([60, 67, 89, 90, 113, 120, 149, 180, 199, 240])


def _hump() -> float:
    return random.choice([0.0005, 0.0008, 0.001])


def _split_top_level_last_stmt(expr: str) -> tuple[str, str]:
    return _ek_split_last_semicolon_stmt(expr)


def _wrap_hygiene(
    core: str,
    grp: str | None = None,
    h: float | None = None,
    transform: str | None = None,
) -> str:
    g = _normalize_group(grp)
    raw_core = str(core or "").strip()
    prefix, inner = _split_top_level_last_stmt(raw_core)
    inner = str(inner or "").strip() or "returns"
    tr = str(transform or "").strip().upper() or None
    def _join(tail: str) -> str:
        return f"{prefix}; {tail}" if prefix else tail
    apply_hump = h
    if tr == "TS_REGRESSION_RESID" and "ts_regression" not in inner:
        inner = f"ts_regression(rank({inner}), returns, {_w_med()}, rettype=0)"
    elif tr == "REGRESSION_NEUT_CAP" and "ts_regression" not in inner:
        inner = f"ts_regression(rank({inner}), log(cap + 1.0), {_w_med()}, lag=0, rettype=0)"
    elif tr == "REGRESSION_NEUT_VOL" and "ts_regression" not in inner:
        inner = f"ts_regression(rank({inner}), ts_std_dev(returns, 20), {_w_med()}, lag=0, rettype=0)"
    elif tr == "TRADE_WHEN_VOL_EVENT" and "trade_when" not in inner:
        base_sig = f"group_neutralize(rank({inner}), {g})"
        tw = f"trade_when(volume > ts_mean(volume, 20), {base_sig}, -1)"
        return _join(_apply_hump_if_valid(tw, apply_hump))
    elif tr == "ZSCORE_RANK" and "ts_zscore" not in inner:
        inner = f"ts_zscore({inner}, {_w_med()})"
    elif tr == "SUB_UNIVERSE_LIQ_BOOST":
        inner = f"(0.5 + 0.5 * rank(ts_mean(volume * close, 21))) * rank({inner})"
    elif tr == "NONLINEAR_SIGNED_POWER" and "signed_power" not in inner:
        inner = f"signed_power(ts_zscore({inner}, {_w_short()}), 0.75)"
    elif tr == "WINSORIZE_HUMP":
        if "winsorize" not in inner and not inner.lstrip().lower().startswith("rank("):
            inner = f"winsorize({inner}, std=4)"
        if apply_hump is None:
            apply_hump = 0.001
    elif tr == "WINSORIZE_BEFORE_RANK" and "winsorize" not in inner and not inner.lstrip().lower().startswith("rank("):
        inner = f"winsorize({inner}, std=4)"
    elif tr == "LIQUIDITY_TIERED_DECAY" and "ts_decay_linear" not in inner:
        _b = f"group_neutralize(rank({inner}), {g})"
        dec = f"ts_decay_linear({_b}, 5) * rank(volume * close) + ts_decay_linear({_b}, 10) * (1 - rank(volume * close))"
        return _join(_apply_hump_if_valid(dec, apply_hump))
    base = f"group_neutralize(rank({inner}), {g})"
    return _join(_apply_hump_if_valid(base, apply_hump))


_TEMPLATE_FAMILIES: dict[str, list[Callable[..., tuple[str, str]]]] = {
    "FUNDAMENTAL_CF_EV": [
        lambda grp=None, transform=None: (
            "Fund_CF_EV",
            _wrap_hygiene(f"{random.choice(['cashflow_op', 'operating_income', 'ebitda'])} / (cap + debt + 0.001)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_FCF_Delta",
            _wrap_hygiene(f"ts_delta(cashflow_op / (assets + 0.001), {_w_med()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_Sales_Margin",
            _wrap_hygiene(f"ts_zscore(operating_income / (sales + 0.001), {_w_long()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_Accrual_Quality",
            _wrap_hygiene("(cashflow_op - operating_income) / (assets + 0.001)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_EBITDA_EV_Ir",
            _wrap_hygiene(f"ts_mean(ebitda / (cap + debt + 0.001), {_w_med()}) / (ts_std_dev(ebitda / (cap + debt + 0.001), {_w_med()}) + 0.001)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_CF_DebtService",
            _wrap_hygiene(f"(cashflow_op - ts_delta(debt, {_w_med()})) / (cap + 0.001)", grp=grp, transform=transform),
        ),
    ],
    "FUNDAMENTAL_ROA_DELEVERAGE": [
        lambda grp=None, transform=None: (
            "Fund_ROA_Delev",
            _wrap_hygiene(f"rank(ebitda / (assets + 0.001)) - rank(ts_delta(debt / (assets + 0.001), {_w_med()}))", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_AssetTurn_Z",
            _wrap_hygiene(f"ts_zscore(sales / (assets + 0.001), {_w_long()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_Equity_Lev",
            _wrap_hygiene(f"-1 * ts_delta(liabilities / (equity + 0.001), {_w_med()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_ROIC_Trend",
            _wrap_hygiene(f"ts_mean(operating_income / (assets - liabilities + 0.001), {_w_med()}) / (ts_std_dev(operating_income / (assets - liabilities + 0.001), {_w_med()}) + 0.001)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_GrossProf_Assets",
            _wrap_hygiene("(operating_income + ebitda) / (2 * assets + 0.001)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Fund_CapEff_Cash",
            _wrap_hygiene("rank(cashflow_op / (equity + abs(debt) + 0.001)) * rank(sales / (assets + 0.001))", grp=grp, transform=transform),
        ),
    ],
    "ANALYST_EPS_DISPERSION": [
        lambda grp=None, transform=None: (
            "Analyst_EPS_Target",
            _wrap_hygiene(f"rank(ts_zscore(est_eps, {_w_med()})) - 0.5 * rank(anl4_fs_detail_estimate_1qf_v4_nd_epsr_high / (close + 0.001))", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Analyst_EPS_Orthog",
            _wrap_hygiene(f"ts_regression(rank(ts_delta(est_eps, {_w_short()})), rank(ts_delta(close, {_w_short()})), {_w_med()}, rettype=0)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Analyst_Target_Gap",
            _wrap_hygiene(f"ts_zscore((anl4_fs_detail_estimate_1qf_v4_nd_epsr_high - anl4_fs_detail_estimate_1qf_v4_nd_epsr_mean) / (close + 0.001), {_w_med()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Analyst_EPS_Accel",
            _wrap_hygiene(f"ts_delta(anl4_qf_az_eps, {_w_short()}) - ts_delay(ts_delta(anl4_qf_az_eps, {_w_short()}), {_w_short()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Analyst_EPS_Ir",
            _wrap_hygiene(f"ts_mean(est_eps, {_w_med()}) / (ts_std_dev(est_eps, {_w_med()}) + 0.001)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Analyst_Rev_Yield",
            _wrap_hygiene(f"rank(est_eps / (close + 0.001)) + rank(ts_delta(anl4_qf_az_eps, {_w_short()}) / (close + 0.001))", grp=grp, transform=transform),
        ),
    ],
    "SENTIMENT_BUZZ_MOMENTUM": [
        lambda grp=None, transform=None: (
            "Sent_Buzz_Mom",
            _wrap_hygiene(f"rank(ts_zscore(scl12_buzz, {_w_med()})) * rank(ts_delta(close, {_w_short()}) / (close + 0.001))", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Sent_Buzz_Stab",
            _wrap_hygiene(f"-1 * ts_std_dev(ts_backfill(scl12_buzz, 5), {_w_short()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Sent_Buzz_Resid",
            _wrap_hygiene(f"ts_regression(ts_backfill(scl12_buzz, 5), returns, {_w_med()}, rettype=0)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Sent_Buzz_Ir",
            _wrap_hygiene(f"(ts_mean(ts_backfill(scl12_buzz, 5), {_w_short()}) / (ts_std_dev(ts_backfill(scl12_buzz, 5), {_w_short()}) + 0.001)) * rank(volume / (ts_mean(volume, {_w_med()}) + 0.001))", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Sent_Buzz_PriceConfirm",
            _wrap_hygiene(f"rank(ts_delta(ts_backfill(scl12_buzz, 5), {_w_short()})) - rank(ts_delta(close, {_w_short()}) / (close + 0.001))", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Sent_Buzz_VolRatio",
            _wrap_hygiene(f"ts_zscore(ts_backfill(scl12_buzz, 5), {_w_med()}) / (ts_std_dev(returns, {_w_short()}) + 0.001)", grp=grp, transform=transform),
        ),
    ],
    "OPTIONS_IV_SLOPE": [
        lambda grp=None, transform=None: (
            "Opt_IV_Slope",
            _wrap_hygiene(f"rank(ts_zscore(implied_volatility_call_60 - implied_volatility_put_60, {_w_med()})) * rank(implied_volatility_mean_60)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Opt_IV_MeanRev",
            _wrap_hygiene(f"-1 * ts_zscore(implied_volatility_mean_skew_180, {_w_short()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Opt_IV_Gated",
            f"trade_when(ts_mean(parkinson_volatility_60, {_w_med()}) > 0.1, {_wrap_hygiene(f'-1 * ts_zscore(implied_volatility_mean_skew_180, {_w_med()})', grp=grp, transform=(None if str(transform or '').strip().upper() == 'TRADE_WHEN_VOL_EVENT' else transform))}, -1)",
        ),
        lambda grp=None, transform=None: (
            "Opt_IV_Ir",
            _wrap_hygiene(f"(ts_mean(implied_volatility_mean_skew_180, {_w_med()}) / (ts_std_dev(implied_volatility_mean_skew_180, {_w_med()}) + 0.001)) * rank(implied_volatility_mean_60)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Opt_IV_Resid_Ret",
            _wrap_hygiene(f"ts_regression(implied_volatility_call_60 - implied_volatility_put_60, returns, {_w_med()}, rettype=0)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "Opt_IV_Delta_Conf",
            _wrap_hygiene(f"-1 * ts_delta(implied_volatility_mean_skew_180, {_w_short()}) * rank(ts_mean(historical_volatility_60, {_w_short()}))", grp=grp, transform=transform),
        ),
    ],
    "PV_RESIDUAL_HUMP": [
        lambda grp=None, transform=None: (
            "PV_Resid_Mean",
            _wrap_hygiene(f"-1 * ts_regression(returns, ts_mean(returns, 5), {_w_med()}, rettype=0)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "PV_Vwap_Reversion",
            _wrap_hygiene(f"-1 * ts_corr(open, volume, {_w_short()}) * rank((close - vwap) / (vwap + 0.0001))", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "PV_Intraday_Eff",
            _wrap_hygiene(f"-1 * ts_mean((close - open) / (high - low + 0.001), {_w_short()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "PV_Vol_Price_Div",
            _wrap_hygiene(f"-1 * ts_corr(ts_delta(close, 1), ts_delta(volume, 1), {_w_med()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "PV_Range_Break",
            _wrap_hygiene(f"ts_scale(close, {_w_med()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "PV_Ir_VolConfirm",
            _wrap_hygiene(f"rank(ts_mean(returns, {_w_short()}) / (ts_std_dev(returns, {_w_short()}) + 0.001)) * rank(volume / (ts_mean(volume, {_w_med()}) + 0.001))", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "PV_CloseVwap_Reg",
            _wrap_hygiene(f"-1 * ts_regression((close - vwap) / (vwap + 0.0001), returns, {_w_short()}, rettype=0)", grp=grp, transform=transform),
        ),
    ],
    "VOLATILITY_LIQ_DECAY": [
        lambda grp=None, transform=None: (
            "VolLiq_AvDiff",
            _wrap_hygiene(f"rank(ts_av_diff(close, {_w_med()})) * rank(volume * close)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "VolLiq_LowVol_Anomaly",
            _wrap_hygiene(f"-1 * ts_std_dev(returns, {_w_med()}) / (ts_mean(abs(returns), {_w_long()}) + 0.0001)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "VolLiq_Amihud_Illiq",
            _wrap_hygiene(f"-1 * ts_mean(abs(returns) / (volume * close + 1.0), {_w_med()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "VolLiq_Skew_Rev",
            _wrap_hygiene(f"-1 * ts_quantile(returns, {_w_med()})", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "VolLiq_Turn_Stability",
            _wrap_hygiene(f"-1 * ts_std_dev(volume * close, {_w_short()}) / (ts_mean(volume * close, {_w_med()}) + 1.0)", grp=grp, transform=transform),
        ),
        lambda grp=None, transform=None: (
            "VolLiq_UpDown_VolRatio",
            _wrap_hygiene(f"-1 * ts_corr(abs(returns), volume, {_w_short()}) * rank(ts_av_diff(close, {_w_med()}))", grp=grp, transform=transform),
        ),
    ],
    "OPTIONS_ORTHOGONAL": [
        lambda grp=None, transform=None: (
            "Opt_IV_RV_Spread",
            _wrap_hygiene(
                "implied_volatility_call_120 / (parkinson_volatility_120 + 0.001)",
                grp=grp,
                transform=transform or "REGRESSION_NEUT_CAP",
            ),
        ),
        lambda grp=None, transform=None: (
            "Opt_CP_Skew_TradeWhen",
            f"trade_when(pcr_oi_270 < 1, group_neutralize(rank(implied_volatility_call_60 - implied_volatility_put_60), {grp or _grp()}), -1)",
        ),
        lambda grp=None, transform=None: (
            "Opt_IV_Delta_Spread",
            _wrap_hygiene(
                f"ts_delta(implied_volatility_call_60, {_w_short()}) - ts_delta(implied_volatility_put_60, {_w_short()})",
                grp=grp,
                transform=transform or "REGRESSION_NEUT_VOL",
            ),
        ),
    ],
    "FUND_ANALYST_ORTHO": [
        lambda grp=None, transform=None: (
            "Retained_Earnings_PerShare_Delta",
            _wrap_hygiene(
                f"ts_delta(retained_earnings / (sharesout + 0.001), {_w_med()})",
                grp=grp,
                transform=transform or "REGRESSION_NEUT_CAP",
            ),
        ),
        lambda grp=None, transform=None: (
            "OpInc_Over_Close_Ortho",
            _wrap_hygiene(
                f"ts_rank(operating_income / (close + 0.001), {_w_long()})",
                grp=grp,
                transform=transform or "REGRESSION_NEUT_VOL",
            ),
        ),
    ],
    "OFFICIAL_KB_LOW_CORR": [
        lambda grp=None, transform=None: (
            "KB_Paper09_InvisibleBurden",
            _wrap_hygiene(
                "-1 * ts_backfill(goodwill, 60) / (ts_backfill(sales, 60) + 0.001)",
                grp=grp,
                transform=transform or "WINSORIZE_BEFORE_RANK",
            ),
        ),
        lambda grp=None, transform=None: (
            "KB_Paper08_GoodBadVol",
            _wrap_hygiene(
                f"ts_mean(if_else(returns > 0, returns * returns, 0), {_w_med()}) - ts_mean(if_else(returns < 0, returns * returns, 0), {_w_med()})",
                grp=grp,
                transform=transform,
            ),
        ),
        lambda grp=None, transform=None: (
            "KB_TW_OptionIVRatio",
            f"-1 * ts_decay_linear(group_zscore(ts_backfill(implied_volatility_put_120, 10) / (ts_backfill(implied_volatility_call_120, 10) + 0.001), {grp or 'industry'}), 21)",
        ),
        lambda grp=None, transform=None: (
            "KB_TW_OpCF_NetDebtDelta",
            f"ts_decay_linear(group_zscore(ts_delta(ts_backfill(fnd6_fopo, 10) - ts_backfill(anl4_netdebt_mean, 10), 21), {grp or 'sector'}), 21)",
        ),
        lambda grp=None, transform=None: (
            "KB_IntPack3_VolBreakoutRev",
            f"group_neutralize(rank(trade_when(volume > adv20, -1 * ts_delta(close, {_w_short()}), -1)), {grp or _grp()})",
        ),
        lambda grp=None, transform=None: (
            "KB_SentPrice_RankDiv",
            _wrap_hygiene(
                f"rank(ts_mean(ts_backfill(scl12_buzz, 5), 5)) - rank(ts_delta(close, 5) / (close + 0.001))",
                grp=grp,
                transform=transform,
            ),
        ),
        lambda grp=None, transform=None: (
            "KB_Opt_CallPut_HV_Spread",
            _wrap_hygiene(
                "rank(ts_backfill(implied_volatility_call_60 - implied_volatility_put_60, 5)) - rank(ts_backfill(historical_volatility_60 - implied_volatility_mean_60, 5))",
                grp=grp,
                transform=transform or "LIQUIDITY_TIERED_DECAY",
            ),
        ),
    ],
    "PEER_SUPPLY_CHAIN_LEADLAG": [
        lambda grp=None, transform=None: (
            "V154_PeerLeadLag_RetSpillover",
            f"group_rank(ts_mean(returns, 5) - group_mean(ts_mean(returns, 5), 1, industry), {grp or 'subindustry'})",
        ),
        lambda grp=None, transform=None: (
            "V154_SupplyChain_RevSpillover",
            f"group_rank(ts_delta(ts_backfill(est_eps, 10), 20) - group_mean(ts_backfill(est_eps, 10), 1, sector), {grp or 'industry'})",
        ),
    ],
    "INTRADAY_OVERNIGHT_DECOMP": [
        lambda grp=None, transform=None: (
            "V154_IntradayVsOvernight_Decomp",
            f"group_rank(ts_mean(close / (open + 0.0001) - 1, 20) - ts_mean(open / (ts_delay(close, 1) + 0.0001) - 1, 20), {_normalize_group(grp, 'country')})",
        ),
        lambda grp=None, transform=None: (
            "V154_OvernightGapReversal",
            f"group_rank(ts_sum(open / (ts_delay(close, 1) + 0.0001) - close / (open + 0.0001), 15), {_normalize_group(grp, 'industry')})",
        ),
    ],
    "OPTIONS_IV_SKEW_VRP_PEAD": [
        lambda grp=None, transform=None: (
            "V154_Options_IV_Skew",
            f"group_rank(ts_backfill(implied_volatility_put_60, 10) - ts_backfill(implied_volatility_call_60, 10), {grp or 'industry'})",
        ),
        lambda grp=None, transform=None: (
            "V154_Options_VRP",
            f"group_rank(ts_mean(historical_volatility_60 - implied_volatility_mean_60, 10), {grp or 'sector'})",
        ),
        lambda grp=None, transform=None: (
            "V154_PEAD_SurpriseDecay",
            f"group_rank(ts_decay_linear(ts_delta(est_eps, 10) / (close + 0.001), 6), {grp or 'subindustry'})",
        ),
    ],
    "LOTTERY_MAX_EFFECT": [
        lambda grp=None, transform=None: (
            "P83_Lottery_Max_Reversal",
            "-rank(ts_skewness(returns, 20))",
        ),
        lambda grp=None, transform=None: (
            "P83_Lottery_Max_Group",
            f"group_rank(-ts_skewness(returns, 20), {grp or 'industry'})",
        ),
    ],
    "IDIOSYNCRATIC_VOL_IVOL": [
        lambda grp=None, transform=None: (
            "P83_IVOL_Residual",
            f"-rank(ts_std_dev(group_neutralize(returns, {grp or 'subindustry'}), 60))",
        ),
    ],
    "AMIHUD_ILLIQUIDITY": [
        lambda grp=None, transform=None: (
            "P83_Amihud_Illiq",
            "rank(ts_mean(abs(returns) / (volume * close + 0.0001), 20))",
        ),
        lambda grp=None, transform=None: (
            "P83_Amihud_Illiq_Sector",
            f"group_rank(ts_mean(abs(returns) / (volume * close + 0.0001), 20), {grp or 'sector'})",
        ),
    ],
    "HIGHER_MOMENTS_SKEWNESS": [
        lambda grp=None, transform=None: (
            "P83_Higher_Moments_Skew",
            "-rank(ts_skewness(returns, 60))",
        ),
    ],
    "ACCRUALS_X_REVISION": [
        lambda grp=None, transform=None: (
            "P83_Accruals_x_Revision",
            "rank(ts_backfill((cashflow_op - net_income) / (cap + 0.001), 60)) + rank(ts_delta(ts_backfill(est_eps, 20), 20) / (close + 0.001))",
        ),
    ],
    "VECTOR_BACKFILL_COVERAGE": [
        lambda grp=None, transform=None: (
            "P83_VecAvg_TsBackfill",
            f"group_rank(ts_backfill(vec_avg(anl4_afv4_eps_mean), 20), {grp or 'sector'})",
        ),
        lambda grp=None, transform=None: (
            "P83_VecStddev_GroupBackfill",
            f"-group_rank(group_backfill(vec_stddev(anl4_afv4_eps_mean), {grp or 'subindustry'}, 20), {grp or 'subindustry'})",
        ),
    ],
    "CRYPTO_PV1_NON_US_PYRAMID": [
        lambda grp=None, transform=None: (
            "P91_GK_Range_Vol_Stability_PV1",
            f"group_neutralize(-rank(ts_std_dev(log((high + 0.0001) / (low + 0.0001)), 20)), {_normalize_group(grp, 'subindustry')})",
        ),
        lambda grp=None, transform=None: (
            "P91_Intraday_Buying_Pressure_PV1",
            f"group_neutralize(rank(((close - low) - (high - close)) / (high - low + 0.001) * (volume / (adv20 + 0.0001))), {_normalize_group(grp, 'subindustry')})",
        ),
    ],
}


_CONSULTANT_ONLY_FAMILIES: frozenset[str] = frozenset({
    "LOTTERY_MAX_EFFECT",
    "HIGHER_MOMENTS_SKEWNESS",
    "VECTOR_BACKFILL_COVERAGE",
    "CRYPTO_PV1_NON_US_PYRAMID",
    "POWER_POOL_CLEAN_P99",
    "GOLD_UNUSED_OPS_P99",
    "REGION_AGNOSTIC_PV",
})


def generate_diverse_domain_candidate(
    domain: str | None = None,
    *,
    neutralization: str | None = None,
    transform: str | None = None,
    region: str | None = None,
) -> dict[str, str]:
    """Generate a structurally diverse FASTEXPR candidate across 40+ sub-families."""
    from worldquant_brain.multi_sim_client import is_consultant_mode

    dom_req = str(domain).strip().upper() if domain is not None else None
    if str(region or "").strip().upper() == "ALL" and not dom_req:
        dom = "REGION_AGNOSTIC_PV"
    elif dom_req and dom_req in _TEMPLATE_FAMILIES:
        dom = dom_req
    else:
        domains = list(_TEMPLATE_FAMILIES.keys())
        if not is_consultant_mode():
            domains = [d for d in domains if d not in _CONSULTANT_ONLY_FAMILIES]
        if not domains:
            domains = list(_TEMPLATE_FAMILIES.keys())
        dom = random.choice(domains)
    builder = random.choice(_TEMPLATE_FAMILIES[dom])
    neut_norm = str(neutralization or "").strip().lower()
    grp = neut_norm if neut_norm in ("subindustry", "industry", "sector", "country") else None
    name, expr = builder(grp=grp, transform=transform)
    out = {"name": f"Exp_{name}_{random.randint(100, 999)}", "expression": expr, "domain": dom}
    if dom == "REGION_AGNOSTIC_PV":
        out["region"] = "ALL"
    return out


def list_template_family_count() -> int:
    return sum(len(v) for v in _TEMPLATE_FAMILIES.values())


_TEMPLATE_FAMILIES["POWER_POOL_CLEAN_P99"] = [
    lambda grp=None, transform=None: ("p99_pp_clean_vwap_z60", "group_rank(ts_zscore(vwap / (close + 0.0001), 60), subindustry)"),
    lambda grp=None, transform=None: ("p99_pp_clean_tvr_decay15", "ts_target_tvr_decay(group_neutralize(rank(-returns), industry), lambda_min=0, lambda_max=1, target_tvr=0.15)"),
    lambda grp=None, transform=None: ("p99_pp_clean_delta_std", "group_rank(ts_delta(close, 20) / (ts_std_dev(close, 60) + 0.001), subindustry)"),
]

_TEMPLATE_FAMILIES["GOLD_UNUSED_OPS_P99"] = [
    lambda grp=None, transform=None: ("p99_gold_vector_neut", "group_neutralize(vector_neut(rank(ts_delta(close, 5)), rank(volume)), subindustry)"),
    lambda grp=None, transform=None: ("p99_gold_regression_proj", "group_rank(regression_proj(rank(returns), rank(ts_std_dev(returns, 60))), industry)"),
    lambda grp=None, transform=None: ("p99_gold_ts_entropy", "group_rank(-ts_entropy(returns, 20) * ts_rank(close / (vwap + 0.0001), 63), industry)"),
    lambda grp=None, transform=None: ("p99_gold_arg_max_min", "group_rank(ts_arg_max(high, 60) - ts_arg_min(low, 60), subindustry)"),
    lambda grp=None, transform=None: ("p99_gold_ts_cov", "group_rank(ts_covariance(returns, log(volume + 1), 60), subindustry)"),
]

_REGION_AGNOSTIC_FAMILIES: tuple[str, ...] = (
    "-ts_rank(ts_delta(close, 5) / (ts_std_dev(returns, 20) + 0.000001), 20)",
    "group_neutralize(-rank(ts_sum(returns, 5)) * rank(adv20 / (cap + 0.000001)), subindustry)",
    "ts_decay_linear(rank(vwap / (close + 0.000001) - 1.0), 10)",
)

_TEMPLATE_FAMILIES["REGION_AGNOSTIC_PV"] = [
    lambda grp=None, transform=None, _idx=i, _expr=e: (f"ra_pv_{_idx}", _expr)
    for i, e in enumerate(_REGION_AGNOSTIC_FAMILIES)
]


def get_region_agnostic_templates() -> list[dict[str, str]]:
    """Return scheduled Region-Agnostic (region='ALL') candidate templates."""
    return [
        {"name": f"ra_pv_{i}", "expression": expr, "domain": "REGION_AGNOSTIC_PV", "region": "ALL"}
        for i, expr in enumerate(_REGION_AGNOSTIC_FAMILIES)
    ]
