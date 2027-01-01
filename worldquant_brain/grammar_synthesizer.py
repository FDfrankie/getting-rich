"""Compositional economic grammar AST synthesizer for structurally diverse BRAIN alphas."""
from __future__ import annotations

import math
import os
import re
from typing import Any, Sequence

from worldquant_brain.shared_constants import (
    VECTOR_PREFIX_RE as _VECTOR_PREFIX_RE,
    get_orthogonal_operator,
    wrap_chn_limit_guard as _wrap_chn,
    wrap_field_with_vec_and_backfill as _wrap_field,
)
from worldquant_brain.throughput_and_prescreen import PreFlightAlphaScreener

_SPACE_RE = re.compile(r"\s+")
_NUM_LIT_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_P636_GRAMMAR_SYNTHESIZER_HARDENING = True
_P687_GRAMMAR_SYNTHESIZER_PP_CHN_AND_FINGERPRINT = True


def _safe_variant_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return int(f)


def _pp_ok(expr: str) -> bool:
    ok, _, _ = PreFlightAlphaScreener.check_expression(expr, require_power_pool=True)
    return ok


def structural_fingerprint(expr: str) -> str:
    """Collapse numeric constants and field tokens to inspect true AST operator diversity."""
    s = _NUM_LIT_RE.sub("N", str(expr or "").strip())
    s = re.sub(r"\b(?!rank|group_rank|group_neutralize|group_zscore|group_scale|group_mean|group_cartesian_product|winsorize|quantile|hump|ts_zscore|ts_rank|ts_delta|ts_mean|ts_sum|ts_std_dev|ts_decay_linear|ts_target_tvr_decay|ts_backfill|ts_av_diff|ts_corr|ts_covariance|ts_regression|ts_skewness|ts_quantile|ts_entropy|ts_delay|vector_neut|regression_neut|signed_power|sign|trade_when|if_else|greater|less|and|abs|log|tanh|bucket|densify|vec_avg|vec_stddev|vec_sum|returns|close|vwap|volume|cap|adv20|sector|industry|subindustry|country|market|driver|gaussian|sigma|std|lag|rettype|lambda_min|lambda_max|target_tvr|range|N)[a-z_][a-z0-9_]*\b", "FLD", s, flags=re.IGNORECASE)
    return _SPACE_RE.sub(" ", s).strip()


def synthesize_power_pool_single(
    raw_field: str,
    *,
    region: str = "USA",
    grp: str = "industry",
    variant: int = 0,
) -> tuple[str, int, str]:
    """Generate compact (<=8 ops, <=3 fields) structurally diverse Power Pool 1-field alphas."""
    reg_u = str(region or "USA").strip().upper() or "USA"
    f_raw = str(raw_field or "").strip() or "close"
    m_vec = _VECTOR_PREFIX_RE.match(f_raw)
    is_vec = m_vec is not None
    fx = _wrap_field(f_raw, backfill=60)
    bare = (m_vec.group(1).strip() or "close") if m_vec is not None else f_raw
    eff_grp = str(grp or "industry").strip().lower() or "industry"
    broad_grp = "country" if reg_u in ("EUR", "GLB", "ASI", "AMR") else ("sector" if eff_grp == "subindustry" else eff_grp)
    var_i = _safe_variant_int(variant, 0)
    w_fast = (20, 40)[var_i % 2]
    w_slow = (126, 252)[(var_i // 2) % 2]
    decay_out = (4, 6, 8)[var_i % 3]

    v = var_i % 16
    if is_vec:
        if v == 0:
            expr, dec = f"group_rank(vector_neut(ts_zscore({fx}, {w_slow}), returns), {broad_grp})", decay_out
        elif v == 1:
            expr, dec = f"hump(group_rank(ts_rank({fx}, {w_slow}), {broad_grp}), hump=0.002)", decay_out
        elif v == 2:
            expr, dec = f"ts_decay_linear(quantile(ts_zscore({fx}, {w_fast}), driver=gaussian, sigma=1.0), {decay_out})", decay_out
        elif v == 3:
            expr, dec = f"winsorize(group_rank(vec_avg({bare}), {broad_grp}), std=2.5)", decay_out
        elif v == 4:
            expr, dec = f"ts_target_tvr_decay(group_neutralize(vec_avg({bare}), {broad_grp}), lambda_min=0, lambda_max=1, target_tvr=0.14)", 0
        elif v == 5:
            expr, dec = f"trade_when(greater(volume, adv20), group_rank(vec_avg({bare}), {broad_grp}), -1)", decay_out
        elif v == 6:
            expr, dec = f"group_zscore(ts_av_diff(vec_avg({bare}), {w_slow}), {broad_grp})", decay_out
        elif v == 7:
            expr, dec = f"group_neutralize(signed_power(rank({fx}), 0.7), {broad_grp})", decay_out
        elif v == 8:
            expr, dec = f"ts_decay_linear(vector_neut(ts_rank(vec_avg({bare}), {w_slow}), returns), 6)", 4
        elif v == 9:
            expr, dec = f"quantile(group_rank(vec_stddev({bare}), {broad_grp}), driver=gaussian, sigma=1.0)", decay_out
        elif v == 10:
            expr, dec = f"hump(vector_neut(group_rank(vec_avg({bare}), {broad_grp}), returns), hump=0.002)", decay_out
        elif v == 11:
            expr, dec = f"group_rank(ts_regression(vec_avg({bare}), returns, {w_slow}, lag=0, rettype=0), {broad_grp})", decay_out
        elif v == 12:
            expr, dec = f"group_neutralize(ts_skewness(vec_avg({bare}), {w_slow}), {broad_grp})", decay_out
        elif v == 13:
            expr, dec = f"winsorize(group_neutralize(tanh(vec_avg({bare})), {broad_grp}), std=2.5)", decay_out
        elif v == 14:
            expr, dec = f"group_rank(ts_quantile(vec_avg({bare}), {w_slow}), {broad_grp})", decay_out
        else:
            expr, dec = f"ts_decay_linear(group_neutralize(ts_delta(vec_avg({bare}), 20), {broad_grp}), 6)", 4
    else:
        if v == 0:
            expr, dec = f"group_rank(ts_zscore({fx}, {w_fast}) + ts_zscore({fx}, {w_slow}), {broad_grp})", decay_out
        elif v == 1:
            expr, dec = f"group_neutralize(ts_rank({fx}, {w_fast}) - ts_rank({fx}, {w_slow}), {broad_grp})", decay_out
        elif v == 2:
            expr, dec = f"group_rank(vector_neut(ts_zscore({fx}, {w_slow}), returns), {broad_grp})", decay_out
        elif v == 3:
            expr, dec = f"hump(quantile(group_rank({fx}, {broad_grp}), driver=gaussian, sigma=1.0), hump=0.002)", decay_out
        elif v == 4:
            expr, dec = f"winsorize(group_rank(ts_av_diff({fx}, {w_slow}), {broad_grp}), std=2.5)", decay_out
        elif v == 5:
            expr, dec = f"group_rank({fx} - group_mean({fx}, 1.0, {broad_grp}), {broad_grp})", decay_out
        elif v == 6:
            expr, dec = f"ts_target_tvr_decay(group_neutralize(vector_neut(rank({fx}), returns), {broad_grp}), lambda_min=0, lambda_max=1, target_tvr=0.14)", 0
        elif v == 7:
            expr, dec = f"group_neutralize(ts_regression(rank({fx}), returns, {w_slow}, lag=0, rettype=0), {broad_grp})", decay_out
        elif v == 8:
            expr, dec = f"trade_when(greater(volume, adv20), group_rank(ts_zscore({fx}, {w_slow}), {broad_grp}), -1)", decay_out
        elif v == 9:
            expr, dec = f"group_zscore(signed_power(rank({fx}) - 0.5, 1.5), {broad_grp})", decay_out
        elif v == 10:
            expr, dec = f"ts_decay_linear(group_rank({fx} / (cap + 1.0), {broad_grp}), {decay_out})", decay_out
        elif v == 11:
            expr, dec = f"hump(group_neutralize(ts_quantile({fx}, {w_slow}), {broad_grp}), hump=0.002)", decay_out
        elif v == 12:
            expr, dec = f"group_rank(ts_delta({fx}, 20) / (ts_std_dev(returns, 20) + 0.0001), {broad_grp})", decay_out
        elif v == 13:
            expr, dec = f"winsorize(group_rank(ts_skewness({fx}, {w_slow}), {broad_grp}), std=2.5)", decay_out
        elif v == 14:
            expr, dec = f'group_neutralize(rank({fx}), densify(bucket(rank(cap), range="0,1,0.2")))', decay_out
        else:
            expr, dec = f"ts_decay_linear(vector_neut(group_rank({fx}, {broad_grp}), log(cap + 1.0)), {decay_out})", decay_out

    wrapped = _wrap_chn(expr, reg_u)
    if not _pp_ok(wrapped):
        fb1 = _wrap_chn(f"winsorize(group_rank({fx}, {broad_grp}), std=2.5)", reg_u)
        wrapped = fb1 if _pp_ok(fb1) else _wrap_chn(f"group_rank({fx}, {broad_grp})", reg_u)
        dec = decay_out
    return wrapped, dec, f"G_PP1_{v:02d}"


def synthesize_power_pool_pairwise(
    raw_x: str,
    raw_y: str,
    *,
    region: str = "USA",
    grp: str = "industry",
    variant: int = 0,
) -> tuple[str, int, str]:
    """Generate compact (<=8 ops, <=3 fields) 2-field Power Pool economic synergies."""
    reg_u = str(region or "USA").strip().upper() or "USA"
    eff_grp = str(grp or "industry").strip().lower() or "industry"
    broad_grp = "country" if reg_u in ("EUR", "GLB", "ASI", "AMR") else ("sector" if eff_grp == "subindustry" else eff_grp)
    var_i = _safe_variant_int(variant, 0)
    w = (40, 63, 126)[var_i % 3]
    decay_out = (4, 6, 8)[var_i % 3]

    def _wrap_pair(raw_field: str, fallback: str) -> str:
        cleaned = str(raw_field or "").strip() or fallback
        mv = _VECTOR_PREFIX_RE.match(cleaned)
        if mv:
            bare_f = mv.group(1).strip() or fallback
            return f"vec_avg({bare_f})"
        if cleaned.startswith(("ts_backfill(", "vec_avg(", "vec_stddev(", "vec_sum(")):
            return cleaned
        return f"ts_backfill({cleaned}, 60)"

    fx = _wrap_pair(raw_x, "close")
    fy = _wrap_pair(raw_y, "returns")

    v = var_i % 12
    if v == 0:
        expr, dec = f"group_rank(rank({fx}) - rank({fy}), {broad_grp})", decay_out
    elif v == 1:
        expr, dec = f"group_neutralize(ts_rank({fx}, {w}) - ts_rank({fy}, {w}), {broad_grp})", decay_out
    elif v == 2:
        expr, dec = f"hump(group_rank(ts_zscore({fx}, {w}) + ts_zscore({fy}, {w}), {broad_grp}), hump=0.002)", decay_out
    elif v == 3:
        expr, dec = f"winsorize(group_rank(ts_regression({fx}, {fy}, {w}, lag=0, rettype=0), {broad_grp}), std=2.5)", decay_out
    elif v == 4:
        expr, dec = f"ts_decay_linear(group_neutralize(-ts_corr({fx}, {fy}, {w}), {broad_grp}), {decay_out})", decay_out
    elif v == 5:
        expr, dec = f"group_rank(({fx} - {fy}) / (abs({fx}) + abs({fy}) + 0.0001), {broad_grp})", decay_out
    elif v == 6:
        expr, dec = f"trade_when(greater(ts_rank({fy}, {w}), 0.4), group_rank({fx}, {broad_grp}), -1)", decay_out
    elif v == 7:
        expr, dec = f"quantile(group_rank(rank({fx}) * rank({fy}), {broad_grp}), driver=gaussian, sigma=1.0)", decay_out
    elif v == 8:
        expr, dec = f"group_neutralize(vector_neut(ts_rank({fx}, {w}), ts_rank({fy}, {w})), {broad_grp})", decay_out
    elif v == 9:
        expr, dec = f"ts_target_tvr_decay(group_rank({fx} / (abs({fy}) + 0.0001), {broad_grp}), lambda_min=0, lambda_max=1, target_tvr=0.14)", 0
    elif v == 10:
        expr, dec = f"group_zscore(ts_av_diff({fx}, {w}) - ts_av_diff({fy}, {w}), {broad_grp})", decay_out
    else:
        expr, dec = f"if_else(greater(rank({fy}), 0.5), group_rank({fx}, {broad_grp}), -group_rank({fx}, {broad_grp}))", decay_out

    wrapped = _wrap_chn(expr, reg_u)
    if not _pp_ok(wrapped):
        wrapped = _wrap_chn(f"group_rank(rank({fx}) - rank({fy}), {broad_grp})", reg_u)
        dec = decay_out
    return wrapped, dec, f"G_PP2_{v:02d}"


def synthesize_regular_grammar(
    raw_x: str,
    raw_y: str | None = None,
    *,
    region: str = "USA",
    variant: int = 0,
) -> tuple[str, int, str]:
    """Compose 5 orthogonal economic axes into 10,000+ non-cookie-cutter Gold-Safe Regular ASTs."""
    reg_u = str(region or "USA").strip().upper() or "USA"
    rx_clean = str(raw_x or "").strip() or "close"
    ry_clean = str(raw_y or "").strip() if raw_y is not None else ""
    fx = _wrap_field(rx_clean, backfill=60)
    fy = _wrap_field(ry_clean, backfill=60) if ry_clean else _wrap_field("close", backfill=0)
    use_expert = os.getenv("BRAIN_UNLOCK_EXPERT", "false").strip().lower() in ("1", "true", "yes")

    var_i = _safe_variant_int(variant, 0)
    w_fast = (10, 20, 40)[var_i % 3]
    w_slow = (126, 252)[(var_i // 3) % 2]
    kernel_idx = var_i % 10
    if ry_clean and kernel_idx in (0, 2, 4, 6, 8):
        if kernel_idx == 0:
            core = f"(0.5 * ts_zscore({fx}, {w_fast}) + 0.5 * ts_zscore({fx}, {w_slow})) - rank(ts_zscore({fy}, {w_slow}))"
        elif kernel_idx == 2:
            core = f"ts_regression(winsorize(rank({fx}), std=3.5), rank({fy}), {w_slow}, lag=0, rettype=0)"
        elif kernel_idx == 4:
            core = f"-ts_corr(ts_rank({fx}, {w_fast}), ts_rank({fy}, {w_slow}), 60)"
        elif kernel_idx == 6:
            core = f"if_else(greater(ts_rank(ts_std_dev(returns, 20), 126), 0.5), rank(ts_zscore({fx}, {w_slow})), rank(ts_zscore({fy}, {w_fast})))"
        else:
            core = f"trade_when(greater(ts_rank({fy}, 63), 0.45), (rank({fx}) - rank({fy})) / (1.0 + ts_rank(ts_std_dev(returns, 20), 126)), -1)"
    else:
        if kernel_idx == 0:
            core = f"0.5 * ts_zscore({fx}, {w_fast}) + 0.5 * ts_zscore({fx}, {w_slow})"
        elif kernel_idx == 1:
            core = f"ts_rank({fx}, {w_slow}) - ts_rank({fx}, {w_fast})"
        elif kernel_idx == 2:
            core = f"ts_av_diff({fx}, {w_slow}) / (ts_std_dev({fx}, {w_slow}) + 0.0001)"
        elif kernel_idx == 3:
            core = f"signed_power(rank({fx}) - 0.5, 1.5) / (1.0 + ts_rank(ts_std_dev(returns, 20), 126))"
        elif kernel_idx == 4:
            core = f"ts_delta({fx}, {w_fast}) / (ts_std_dev({fx}, {w_slow}) + 0.0001)"
        elif kernel_idx == 5:
            core = f"ts_quantile({fx}, {w_slow}) - 0.5"
        elif kernel_idx == 6:
            core = f"tanh(ts_zscore({fx}, {w_slow})) * (0.5 + 0.5 * rank(log(adv20 + 1.0)))"
        elif kernel_idx == 7:
            core = f"({fx} - group_mean({fx}, log(cap + 1.0), sector)) / (ts_std_dev({fx}, 63) + 0.0001)"
        elif kernel_idx == 8:
            core = f"ts_skewness({fx}, {w_slow}) + 0.5 * ts_zscore({fx}, {w_fast})"
        else:
            core = f"ts_entropy({fx}, 63) * sign(ts_delta({fx}, 20))"

    orth_targets = (
        "rank(returns)",
        "rank(ts_mean(returns, 20))",
        "rank(ts_std_dev(returns, 20))",
        "rank(log(cap + 1.0))",
        "rank(adv20)",
        "rank(close / (ts_delay(close, 126) + 0.0001))",
    )
    o1 = orth_targets[(var_i // 10) % len(orth_targets)]
    o2 = orth_targets[((var_i // 10) + 2) % len(orth_targets)]
    orth_mode = (var_i // 3) % 3
    if orth_mode == 0:
        orth_op = get_orthogonal_operator() if use_expert else "vector_neut"
        orth_expr = f"{orth_op}(winsorize(rank({core}), std=3.0), {o1})"
    elif orth_mode == 1:
        orth_expr = f"vector_neut(vector_neut(winsorize(rank({core}), std=3.0), {o1}), {o2})"
    else:
        orth_expr = f"ts_regression(winsorize(rank({core}), std=3.0), {o1}, 126, lag=0, rettype=0)"

    hier_pool = (
        "industry",
        "sector",
        "country" if reg_u in ("EUR", "GLB", "ASI", "AMR") else "sector",
        'densify(bucket(rank(cap), range="0,1,0.1"))',
        'densify(bucket(rank(adv20), range="0,1,0.2"))',
        "subindustry",
    )
    grp_spec = hier_pool[(var_i // 7) % len(hier_pool)]
    grp_op = ("group_rank", "group_neutralize", "group_zscore")[(var_i // 5) % 3]
    grouped = f"{grp_op}({orth_expr}, {grp_spec})"

    tail_mode = (var_i // 11) % 5
    if tail_mode == 0:
        final_expr, dec = f"quantile(winsorize({grouped}, std=2.5), driver=gaussian, sigma=1.0)", 6
    elif tail_mode == 1:
        final_expr, dec = f"hump(winsorize({grouped}, std=2.5), hump=0.003)", 6
    elif tail_mode == 2:
        final_expr, dec = f"ts_decay_linear(winsorize({grouped}, std=2.5), 8)", 4
    elif tail_mode == 3:
        final_expr, dec = f"ts_target_tvr_decay({grouped}, lambda_min=0, lambda_max=1, target_tvr=0.14)", 0
    else:
        final_expr, dec = f"ts_mean(quantile({grouped}, driver=gaussian, sigma=1.0), 5)", 4

    tag = f"G_REG_K{kernel_idx}_O{orth_mode}_H{(var_i // 7) % len(hier_pool)}_T{tail_mode}"
    return _wrap_chn(final_expr, reg_u), dec, tag


def grammar_cardinality_estimate() -> dict[str, int]:
    """Report distinct structural combination capacity across Power Pool and Regular grammar."""
    pp1_skels = {structural_fingerprint(synthesize_power_pool_single("fnd_a", variant=i)[0]) for i in range(16)}
    pp2_skels = {structural_fingerprint(synthesize_power_pool_pairwise("fnd_a", "anl_b", variant=i)[0]) for i in range(12)}
    reg_skels = {structural_fingerprint(synthesize_regular_grammar("fnd_a", "anl_b" if i % 2 == 0 else None, variant=i)[0]) for i in range(420)}
    return {
        "power_pool_1f_skeletons": len(pp1_skels),
        "power_pool_2f_skeletons": len(pp2_skels),
        "regular_sampled_skeletons": len(reg_skels),
        "theoretical_combinations": 10 * 3 * 2 * 3 * 6 * 6 * 5,
    }
