"""Autonomous Grammar-Evolution FastExpr Synthesizer & Cross-Region Porter (P352).

Replaces fixed string-template filling with:
1. Typed Gold-safe FastExpr grammar synthesis bounded to Power-Pool simplicity (<=8 ops, <=3 fields).
2. SQLite-backed Hall of Fame (`afv2_gp_elites`) for genetic crossover & structural mutation of winners.
3. Autonomous cross-region porting cloning strong/passing low-corr signals to unlocked blue-ocean regions.
"""
from __future__ import annotations

import math
import random
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

_FUNC_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
_IDENT_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b")

_GOLD_KEYWORDS = frozenset({
    "abs", "add", "and", "bucket", "days_from_last_change", "densify", "divide",
    "equal", "greater", "greater_equal", "group_backfill", "group_mean",
    "group_neutralize", "group_rank", "group_scale", "group_zscore", "hump",
    "if_else", "inverse", "is_nan", "kth_element", "last_diff_value", "less",
    "less_equal", "log", "max", "min", "multiply", "normalize", "not",
    "not_equal", "or", "power", "quantile", "rank", "reverse", "scale", "sign",
    "signed_power", "sqrt", "subtract", "trade_when", "ts_arg_max",
    "ts_arg_min", "ts_av_diff", "ts_backfill", "ts_corr", "ts_count_nans",
    "ts_covariance", "ts_decay_linear", "ts_delay", "ts_delta", "ts_mean",
    "ts_product", "ts_quantile", "ts_rank", "ts_regression", "ts_scale",
    "ts_std_dev", "ts_step", "ts_sum", "ts_zscore", "vec_avg", "vec_sum",
    "winsorize", "zscore", "sigmoid", "tanh", "ts_entropy", "ts_min_diff",
    "ts_min_max_cps", "ts_min_max_diff", "ts_skewness", "ts_target_tvr_decay",
    "regression_proj", "vector_neut", "vector_proj", "vec_count", "vec_max",
    "vec_min", "vec_range", "vec_stddev", "group_cartesian_product",
    "group_extra", "inst_pnl",
    "subindustry", "industry", "sector", "market", "country", "exchange",
    "currency", "driver", "gaussian", "uniform", "cauchy", "sigma", "std",
    "lag", "rettype", "hump", "lambda_min", "lambda_max", "target_tvr",
    "range", "buckets", "skip", "true", "false", "nan",
})

_TS_UNARY_OPS: tuple[str, ...] = (
    "ts_zscore",
    "ts_rank",
    "ts_delta",
    "ts_av_diff",
    "ts_decay_linear",
    "ts_scale",
    "ts_skewness",
)
_TS_WINDOWS: tuple[int, ...] = (5, 10, 20, 40, 63, 126)
_CS_OPS: tuple[str, ...] = ("group_rank", "group_zscore", "group_neutralize")
_GROUPS_DEFAULT: tuple[str, ...] = ("subindustry", "industry", "sector")
_GROUPS_MULTI_COUNTRY: tuple[str, ...] = ("country", "sector", "industry", "subindustry")
_PORT_TARGET_ORDER: tuple[str, ...] = ("EUR", "GBR", "IND", "GLB", "ASI", "JPN", "DEU", "USA")
_UNIVERSAL_PV_FIELDS = frozenset({
    "close", "open", "high", "low", "volume", "vwap", "returns", "cap", "adv20", "sharesout",
})


def count_power_pool_ops(expr: str) -> int:
    """Count functional operators excluding ts_backfill/vec_avg/vec_sum data-prep wrappers."""
    calls = [m.lower() for m in _FUNC_CALL_RE.findall(str(expr or ""))]
    return sum(1 for c in calls if c not in ("ts_backfill", "vec_avg", "vec_sum"))


def extract_non_keyword_fields(expr: str) -> set[str]:
    """Extract raw data field identifiers referenced in a FastExpr expression."""
    out: set[str] = set()
    for tok in _IDENT_RE.findall(str(expr or "")):
        low = tok.lower()
        if low in _GOLD_KEYWORDS or low.isdigit():
            continue
        out.add(low)
    return out


def ensure_gp_elites_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS afv2_gp_elites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            region TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            expression TEXT NOT NULL UNIQUE,
            sharpe REAL NOT NULL,
            fitness REAL NOT NULL,
            prod_corr REAL,
            op_count INTEGER NOT NULL,
            generation INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_afv2_gp_elites_reg_sh ON afv2_gp_elites (region, sharpe DESC)"
    )


def record_gp_elite(
    conn: sqlite3.Connection,
    *,
    region: str,
    dataset_id: str,
    expression: str,
    sharpe: float,
    fitness: float,
    prod_corr: float | None = None,
    generation: int = 0,
) -> bool:
    """Persist a strong low-corr expression into the GP Hall of Fame."""
    expr = str(expression or "").strip()
    if not expr or not math.isfinite(sharpe) or not math.isfinite(fitness):
        return False
    if abs(sharpe) < 1.38 or abs(fitness) < 0.75:
        return False
    if prod_corr is not None and math.isfinite(prod_corr) and prod_corr >= 0.70:
        return False
    op_cnt = count_power_pool_ops(expr)
    if op_cnt > 12:
        return False
    ensure_gp_elites_table(conn)
    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT OR REPLACE INTO afv2_gp_elites
            (region, dataset_id, expression, sharpe, fitness, prod_corr, op_count, generation, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(region or "USA").upper(),
            str(dataset_id or "unknown"),
            expr,
            float(sharpe),
            float(fitness),
            float(prod_corr) if (prod_corr is not None and math.isfinite(prod_corr)) else None,
            int(op_cnt),
            int(generation),
            now_iso,
        ),
    )
    return True


def _wrap_atom(raw_field: str, rng: random.Random) -> str:
    rf = str(raw_field or "").strip()
    if rf.lower().startswith("vec:"):
        base = rf.split(":", 1)[1].strip()
        vop = rng.choice(("vec_avg", "vec_sum"))
        return f"ts_backfill({vop}({base}), 60)"
    if rf.lower() in _UNIVERSAL_PV_FIELDS:
        return rf
    return f"ts_backfill({rf}, 60)"


def _pick_group(region: str, rng: random.Random) -> str:
    pool = _GROUPS_MULTI_COUNTRY if str(region).upper() in ("EUR", "GLB", "ASI") else _GROUPS_DEFAULT
    return rng.choice(pool)


def _synth_one_grammar_expr(
    region: str,
    field_specs: Sequence[tuple[str, str]],
    rng: random.Random,
    *,
    max_ops: int = 8,
) -> tuple[str, str, str] | None:
    """Synthesize a novel typed FastExpr tree from 1-3 fields strictly within max_ops."""
    if not field_specs:
        return None
    n_fields = rng.choices([2, 3, 1], weights=[55, 25, 20], k=1)[0]
    n_fields = min(n_fields, len(field_specs))
    picked = rng.sample(list(field_specs), k=n_fields)
    ds_tags = list(dict.fromkeys(ds for ds, _ in picked))
    ds_label = "_x_".join(ds_tags[:2])
    atoms = [_wrap_atom(f, rng) for _, f in picked]
    grp = _pick_group(region, rng)
    cs_op = rng.choice(_CS_OPS)

    if n_fields == 1:
        a = atoms[0]
        ts1 = rng.choice(_TS_UNARY_OPS)
        w1 = rng.choice(_TS_WINDOWS)
        core = f"{ts1}({a}, {w1})"
        mode = rng.choice(("signed_pow", "vneut_ret", "vneut_vol", "gauss_cs"))
        if mode == "signed_pow":
            expr = f"signed_power({cs_op}({core}, {grp}) - 0.5, 2)"
            tag = f"GP1_{ts1}_spow"
        elif mode == "vneut_ret":
            expr = f"{cs_op}(vector_neut(rank({core}), rank(ts_mean(returns, 20))), {grp})"
            tag = f"GP1_{ts1}_vnret"
        elif mode == "vneut_vol":
            expr = f"{cs_op}(vector_neut(rank({core}), rank(ts_std_dev(returns, 20))), {grp})"
            tag = f"GP1_{ts1}_vnvol"
        else:
            expr = f"quantile({cs_op}({core}, {grp}), driver=gaussian, sigma=1.0)"
            tag = f"GP1_{ts1}_gauss"
    elif n_fields == 2:
        a, b = atoms[0], atoms[1]
        w1 = rng.choice(_TS_WINDOWS)
        w2 = rng.choice((20, 40, 63, 126))
        comb = rng.choice(("vneut_pair", "ts_reg_resid", "ts_corr_pair", "rank_diff", "rank_ratio", "rank_prod"))
        if comb == "vneut_pair":
            ts_a = rng.choice(("ts_zscore", "ts_rank", "ts_av_diff"))
            expr = f"{cs_op}(vector_neut(rank({ts_a}({a}, {w1})), rank({b})), {grp})"
            tag = f"GP2_vneut_{ts_a}"
        elif comb == "ts_reg_resid":
            expr = f"{cs_op}(ts_regression(rank({a}), rank({b}), {w2}, lag=0, rettype=0), {grp})"
            tag = f"GP2_tsreg_{w2}"
        elif comb == "ts_corr_pair":
            sign = rng.choice(("", "-"))
            expr = f"{sign}{cs_op}(ts_corr({a}, {b}, {w2}), {grp})"
            tag = f"GP2_tscorr_{w2}"
        elif comb == "rank_diff":
            ts_a = rng.choice(("ts_rank", "ts_zscore"))
            expr = f"{cs_op}(rank({ts_a}({a}, {w1})) - rank({b}), {grp})"
            tag = f"GP2_rdiff_{ts_a}"
        elif comb == "rank_ratio":
            expr = f"{cs_op}(ts_zscore(divide({a}, abs({b}) + 0.0001), {w1}), {grp})"
            tag = f"GP2_ratio_{w1}"
        else:
            expr = f"{cs_op}(multiply(rank({a}) - 0.5, rank({b}) - 0.5), {grp})"
            tag = "GP2_rprod"
    else:
        a, b, c = atoms[0], atoms[1], atoms[2]
        w1 = rng.choice((20, 40, 63))
        comb3 = rng.choice(("double_vneut", "blend_vneut", "ratio_vneut"))
        if comb3 == "double_vneut":
            expr = f"{cs_op}(vector_neut(vector_neut(rank({a}), rank({b})), rank({c})), {grp})"
            tag = "GP3_2vneut"
        elif comb3 == "blend_vneut":
            expr = f"{cs_op}(vector_neut(rank({a}) + rank({b}), rank({c})), {grp})"
            tag = "GP3_blend_vn"
        else:
            expr = f"{cs_op}(vector_neut(ts_rank(divide({a}, abs({b}) + 0.0001), {w1}), rank({c})), {grp})"
            tag = f"GP3_rat_vn_{w1}"

    if rng.random() < 0.35 and count_power_pool_ops(expr) + 1 <= max_ops:
        expr = f"ts_decay_linear({expr}, {rng.choice((4, 6, 8))})"
    if count_power_pool_ops(expr) > max_ops:
        return None
    return expr, ds_label, tag


def _mutate_or_crossover_elite(
    conn: sqlite3.Connection,
    region: str,
    rng: random.Random,
    *,
    max_ops: int = 8,
) -> tuple[str, str, str] | None:
    """Genetically mutate a winning elite or crossover two distinct-dataset elites."""
    ensure_gp_elites_table(conn)
    rows = conn.execute(
        """
        SELECT dataset_id, expression, sharpe, generation
        FROM afv2_gp_elites
        WHERE region = ? OR op_count <= ?
        ORDER BY sharpe DESC
        LIMIT 30
        """,
        (str(region).upper(), max_ops),
    ).fetchall()
    if not rows:
        return None

    # 50% crossover if >=2 distinct datasets exist
    if len(rows) >= 2 and rng.random() < 0.50:
        p1 = rng.choice(rows[:12])
        others = [r for r in rows if r[0] != p1[0] and r[1] != p1[1]]
        if others:
            p2 = rng.choice(others[:12])
            grp = _pick_group(region, rng)
            cand = f"group_rank(vector_neut(rank({p1[1]}), rank({p2[1]})), {grp})"
            if count_power_pool_ops(cand) <= max_ops + 2 and len(extract_non_keyword_fields(cand)) <= 4:
                return cand, f"{p1[0]}_x_{p2[0]}", "GP_XOVER_VNEUT"

    # Structural mutation on a single elite
    p = rng.choice(rows[:15])
    expr = str(p[1])
    mut_kind = rng.choice(("swap_window", "swap_cs", "swap_group", "add_decay"))
    if mut_kind == "swap_window":
        def _rep_win(m: re.Match[str]) -> str:
            cur = int(m.group(1))
            alts = [w for w in _TS_WINDOWS if w != cur]
            return f", {rng.choice(alts)})"
        mut = re.sub(r",\s*(5|10|20|40|60|63|120|126|252)\)", _rep_win, expr, count=1)
        tag = "GP_MUT_WIN"
    elif mut_kind == "swap_cs":
        mut = expr
        for src_op in _CS_OPS:
            if src_op + "(" in mut:
                dst_op = rng.choice([o for o in _CS_OPS if o != src_op])
                mut = mut.replace(src_op + "(", dst_op + "(", 1)
                break
        tag = "GP_MUT_CS"
    elif mut_kind == "swap_group":
        mut = expr
        gpool = _GROUPS_MULTI_COUNTRY if str(region).upper() in ("EUR", "GLB", "ASI") else _GROUPS_DEFAULT
        for g in ("subindustry", "industry", "sector", "country"):
            if f", {g})" in mut:
                dst_g = rng.choice([x for x in gpool if x != g])
                mut = mut.replace(f", {g})", f", {dst_g})", 1)
                break
        tag = "GP_MUT_GRP"
    else:
        if "ts_decay_linear(" not in expr and count_power_pool_ops(expr) + 1 <= max_ops:
            mut = f"ts_decay_linear({expr}, {rng.choice((4, 6, 8))})"
        else:
            mut = f"winsorize({expr}, std=3.0)"
        tag = "GP_MUT_WRAP"

    if mut == expr or count_power_pool_ops(mut) > max_ops + 2:
        return None
    return mut, str(p[0]), tag


def synthesize_gp_candidates(
    conn: sqlite3.Connection | None,
    *,
    region: str,
    datasets_fields: Mapping[str, Sequence[str]],
    count: int = 6,
    max_ops: int = 8,
    seed: int | None = None,
) -> list[tuple[str, str, str]]:
    """Generate up to `count` novel grammar-synthesized + genetically-evolved FastExpr candidates."""
    rng = random.Random(seed)
    # Build stratified field pool favoring scarce non-PV datasets
    scarce_specs: list[tuple[str, str]] = []
    other_specs: list[tuple[str, str]] = []
    for ds, flist in (datasets_fields or {}).items():
        if not flist:
            continue
        sample_fl = list(flist)
        rng.shuffle(sample_fl)
        is_pv = str(ds).lower().startswith("pv")
        for f in sample_fl[:6]:
            (other_specs if is_pv else scarce_specs).append((str(ds), str(f)))
    field_specs = (scarce_specs[:36] + other_specs[:12]) if scarce_specs else other_specs[:36]

    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = max(24, count * 8)
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        cand = None
        if conn is not None and rng.random() < 0.35:
            cand = _mutate_or_crossover_elite(conn, region, rng, max_ops=max_ops)
        if cand is None:
            cand = _synth_one_grammar_expr(region, field_specs, rng, max_ops=max_ops)
        if cand is None:
            continue
        expr, ds_lbl, tag = cand
        if expr in seen:
            continue
        seen.add(expr)
        out.append((expr, ds_lbl, tag))
    return out


def build_cross_region_port_specs(
    *,
    source_region: str,
    expression: str,
    dataset_id: str,
    region_catalog: Mapping[str, Mapping[str, Sequence[str]]] | None,
    active_regions: Sequence[str],
    max_ports: int = 4,
) -> list[dict[str, Any]]:
    """Plan autonomous cross-region ports for a strong/passing expression."""
    src_u = str(source_region or "USA").upper()
    req_fields = extract_non_keyword_fields(expression)
    active_set = {str(r).upper() for r in active_regions}
    ports: list[dict[str, Any]] = []

    for tgt_reg in _PORT_TARGET_ORDER:
        if len(ports) >= max_ports:
            break
        if tgt_reg == src_u or tgt_reg not in active_set:
            continue
        # Verify fields exist in target region catalog (if catalog available and fields non-universal)
        non_univ = req_fields - _UNIVERSAL_PV_FIELDS
        if non_univ and region_catalog and tgt_reg in region_catalog:
            tgt_fields = {
                str(f).lower().replace("vec:", "").strip()
                for fl in (region_catalog.get(tgt_reg) or {}).values()
                for f in (fl or ())
            }
            if tgt_fields and not non_univ.issubset(tgt_fields):
                continue
        neut = "COUNTRY" if tgt_reg in ("EUR", "GLB") else "SUBINDUSTRY"
        ports.append({
            "region": tgt_reg,
            "expression": expression,
            "dataset_id": dataset_id,
            "neutralization": neut,
            "archetype": f"XPORT_{src_u}_TO_{tgt_reg}",
        })
    return ports
