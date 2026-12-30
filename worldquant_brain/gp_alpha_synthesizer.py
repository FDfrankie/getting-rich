from __future__ import annotations

import json
import math
import os
import random
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from worldquant_brain.shared_constants import (
    APAC_MAX_TRADE_REGIONS as _APAC_MAX_TRADE_REGIONS,
    LOW_TO_DECAY_REGIONS as _LOW_TO_DECAY_REGIONS,
    NO_SIGN_FLIP_REGIONS as _NO_SIGN_FLIP_REGIONS,
    NON_FIELD_TOKENS as _NON_FIELD_TOKENS,
    POWER_POOL_COUNTED_OP_IGNORE as _COUNTED_OP_IGNORE,
    SURVEY_REGION_NEUTRALIZATIONS,
    UNIVERSAL_PV_FIELDS as _UNIVERSAL_PV_FIELDS,
    count_power_pool_ops,
    extract_non_keyword_fields,
    get_orthogonal_operator as _ortho_op,
)

_SAFE_TS_UNARY = (
    ("ts_zscore", (10, 20, 40, 63, 120)),
    ("ts_rank", (10, 20, 40, 63, 120)),
    ("ts_delta", (5, 10, 20, 60)),
    ("ts_decay_linear", (5, 10, 20)),
    ("ts_std_dev", (20, 40, 63)),
)

_SAFE_CS_WRAP = (
    "rank",
    "zscore",
    "group_rank",
    "group_zscore",
    "group_neutralize",
)

_SAFE_BINARY_OPS = (
    "vector_neut",
    "sub",
    "mul",
)

_GROUPS = ("subindustry", "industry", "sector")

_PORT_TARGET_ORDER = ("EUR", "GBR", "IND", "GLB", "ASI", "JPN", "DEU", "USA", "KOR", "TWN", "HKG")

_KB_SEEDS_CACHE: list[tuple[str, set[str], int]] | None = None


def pick_survey_neutralization(region: str, rng: random.Random | None = None) -> str:
    """Pick a Survey-verified risk-handled neutralization for the given region."""
    reg_u = str(region or "USA").upper()
    choices = SURVEY_REGION_NEUTRALIZATIONS.get(reg_u, ("CROWDING", "SUBINDUSTRY"))
    if rng is None:
        return choices[0]
    return rng.choice(choices)


def apply_survey_regional_guardrails(region: str, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Apply Survey-grounded truncation, decay, neutralization, and APAC maxTrade guardrails."""
    reg_u = str(region or "USA").upper()
    out = dict(settings or {})
    if reg_u in _APAC_MAX_TRADE_REGIONS:
        out["maxTrade"] = "ON"
    try:
        cur_trunc = float(out.get("truncation", 0.08))
    except (TypeError, ValueError):
        cur_trunc = 0.08
    if not math.isfinite(cur_trunc) or cur_trunc > 0.05 or cur_trunc <= 0.0:
        out["truncation"] = 0.05
    try:
        _raw_decay = out.get("decay", 4)
        cur_decay = int(_raw_decay) if _raw_decay is not None and not isinstance(_raw_decay, bool) else 4
    except (TypeError, ValueError):
        cur_decay = 4
    if cur_decay < 0:
        cur_decay = 0
        out["decay"] = 0
    if reg_u in _LOW_TO_DECAY_REGIONS and cur_decay < 6:
        out["decay"] = 6
    if reg_u == "CHN" and str(out.get("neutralization", "")).upper() in ("COUNTRY", "STATISTICAL"):
        out["neutralization"] = "SUBINDUSTRY"
    return out


def load_survey_kb_seeds(
    available_fields: set[str] | None = None,
    *,
    max_ops: int = 8,
    seeds_path: Path | None = None,
) -> list[str]:
    """Load and filter Power-Pool-eligible KB/Survey seeds compatible with available fields."""
    global _KB_SEEDS_CACHE
    if seeds_path is None:
        seeds_path = Path(__file__).resolve().parent.parent / "data_persistence" / "kb_runtime_seeds.json"
    default_seeds_path = Path(__file__).resolve().parent.parent / "data_persistence" / "kb_runtime_seeds.json"
    if _KB_SEEDS_CACHE is None or seeds_path != default_seeds_path:
        parsed: list[tuple[str, set[str], int]] = []
        if seeds_path.exists():
            try:
                raw = json.loads(seeds_path.read_text(encoding="utf-8"))
                for item in raw.get("seeds", []):
                    if not item.get("power_pool_op_ok"):
                        continue
                    expr = str(item.get("expression", "")).strip()
                    if not expr or len(expr) > 260:
                        continue
                    op_cnt = count_power_pool_ops(expr)
                    flds = extract_non_keyword_fields(expr)
                    if not flds or len(flds) > 3:
                        continue
                    parsed.append((expr, flds, op_cnt))
            except Exception:
                parsed = []
        if seeds_path == default_seeds_path:
            _KB_SEEDS_CACHE = parsed
        source_pool = parsed
    else:
        source_pool = _KB_SEEDS_CACHE

    filtered_pool = [(e, flds) for e, flds, op_cnt in source_pool if op_cnt <= max_ops]
    if not available_fields:
        return [e for e, _ in filtered_pool]
    allowed = {f.lower().replace("vec:", "").strip() for f in available_fields} | _UNIVERSAL_PV_FIELDS
    return [e for e, flds in filtered_pool if flds.issubset(allowed)]


def ensure_gp_elites_table(conn: sqlite3.Connection) -> None:
    """Create the afv2_gp_elites Hall-of-Fame table if missing."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS afv2_gp_elites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            region TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            expression TEXT NOT NULL,
            sharpe REAL NOT NULL,
            fitness REAL NOT NULL,
            prod_corr REAL,
            op_count INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(region, expression)
        )
        """
    )
    conn.commit()


def record_gp_elite(
    conn: sqlite3.Connection | None,
    *,
    region: str,
    dataset_id: str,
    expression: str,
    sharpe: float,
    fitness: float,
    prod_corr: float | None = None,
) -> bool:
    """Persist a high-Sharpe candidate into the GP Hall of Fame for genetic evolution."""
    expr_clean = str(expression or "").strip()
    if conn is None or not expr_clean:
        return False
    try:
        sharpe_f = float(sharpe)
        fitness_f = float(fitness)
        pc_f = None if prod_corr is None else float(prod_corr)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(sharpe_f) or not math.isfinite(fitness_f) or sharpe_f < 1.35:
        return False
    if pc_f is not None and (not math.isfinite(pc_f) or abs(pc_f) >= 0.70):
        return False
    op_cnt = count_power_pool_ops(expr_clean)
    if op_cnt > 12:
        return False
    ensure_gp_elites_table(conn)
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        conn.execute(
            """
            INSERT INTO afv2_gp_elites (region, dataset_id, expression, sharpe, fitness, prod_corr, op_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(region, expression) DO UPDATE SET
                sharpe = MAX(sharpe, excluded.sharpe),
                fitness = MAX(fitness, excluded.fitness),
                prod_corr = COALESCE(excluded.prod_corr, prod_corr)
            """,
            (
                str(region).upper(),
                str(dataset_id or "mixed"),
                expr_clean,
                sharpe_f,
                fitness_f,
                pc_f,
                int(op_cnt),
                now_iso,
            ),
        )
        conn.commit()
        return True
    except Exception:
        return False


def _wrap_atom(raw_field: str, rng: random.Random) -> str:
    """Wrap a raw field (handling vec: prefix) with optional ts_backfill."""
    f = str(raw_field or "").strip()
    if f.lower().startswith("vec:"):
        base = f[4:].strip()
        red = rng.choice(("vec_avg", "vec_sum", "vec_max", "vec_stddev"))
        return f"ts_backfill({red}({base}), 60)"
    if f.lower() in _UNIVERSAL_PV_FIELDS:
        return f
    return f"ts_backfill({f}, 60)"


def _pick_group(region: str, rng: random.Random) -> str:
    reg_u = str(region or "USA").upper()
    if reg_u in ("EUR", "GLB"):
        return rng.choice(("subindustry", "industry", "country"))
    return rng.choice(_GROUPS)


def _split_top_level_semicolon(expr: str) -> tuple[str, str]:
    text = str(expr or "").strip()
    depth = 0
    quote = ""
    escaped = False
    last_semi = -1
    for idx, ch in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = ""
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == ";" and depth == 0:
            last_semi = idx
    if last_semi < 0:
        return "", text
    return text[: last_semi + 1].strip(), text[last_semi + 1 :].strip()


def _swap_group_token(expr: str, target_group: str) -> str:
    for g in ("subindustry", "industry", "sector", "country"):
        if g == target_group:
            continue
        pattern = rf"\b{re.escape(g)}\b"
        if re.search(pattern, expr):
            return re.sub(pattern, target_group, expr, count=1)
    return expr


def _synth_survey_motif(
    region: str,
    scarce_specs: Sequence[tuple[str, str]],
    other_specs: Sequence[tuple[str, str]],
    rng: random.Random,
    *,
    max_ops: int = 8,
) -> tuple[str, str, str] | None:
    """Synthesize a Survey-grounded alpha motif targeting Prod-Corr, 2Y Sharpe, and Sub-Universe Sharpe."""
    all_specs = list(scarce_specs) + list(other_specs)
    if not all_specs:
        return None
    grp = _pick_group(region, rng)
    motif = rng.choice((
        "GP_SURVEY_SYNC_INTERSECT",
        "GP_SURVEY_DUAL_HORIZON",
        "GP_SURVEY_VOL_REGIME_GATED",
        "GP_SURVEY_SIZE_RESIDUAL_WINSOR",
    ))

    if motif == "GP_SURVEY_SYNC_INTERSECT":
        ds1, f1 = rng.choice(scarce_specs) if scarce_specs else rng.choice(all_specs)
        ds2, f2 = rng.choice(other_specs) if other_specs else rng.choice(all_specs)
        if f1 == f2 and len(all_specs) >= 2:
            diff_specs = [x for x in all_specs if x[1] != f1]
            if diff_specs:
                ds2, f2 = rng.choice(diff_specs)
        a1 = _wrap_atom(f1, rng)
        a2 = _wrap_atom(f2, rng)
        w_slow = rng.choice((63, 120))
        w_fast = rng.choice((5, 10))
        if rng.random() < 0.5:
            expr = f"group_neutralize(winsorize({_ortho_op()}(ts_zscore({a1}, {w_slow}), rank(ts_delta({a2}, {w_fast}))), std=4), {grp})"
        else:
            expr = f"group_rank(winsorize(ts_rank({a1}, {w_slow}) * rank(-ts_delta({a2}, {w_fast})), std=4), {grp})"
        ds_lbl = ds1 if ds1 == ds2 else f"{ds1}+{ds2}"
    elif motif == "GP_SURVEY_DUAL_HORIZON":
        ds1, f1 = rng.choice(all_specs)
        a1 = _wrap_atom(f1, rng)
        w_long = rng.choice((60, 120))
        w_short = rng.choice((5, 10))
        expr = f"group_rank(winsorize(ts_rank({a1}, {w_long}) - ts_rank({a1}, {w_short}), std=4), {grp})"
        ds_lbl = ds1
    elif motif == "GP_SURVEY_VOL_REGIME_GATED":
        ds1, f1 = rng.choice(all_specs)
        a1 = _wrap_atom(f1, rng)
        w = rng.choice((20, 40, 63))
        if rng.random() < 0.5:
            expr = f"group_neutralize(winsorize(ts_zscore({a1}, {w}) / (ts_std_dev(returns, 20) + 0.01), std=4), {grp})"
        else:
            expr = f"trade_when(less(ts_std_dev(returns, 20), ts_mean(ts_std_dev(returns, 20), 120)), group_rank(ts_delta({a1}, {w}), {grp}), -1)"
        ds_lbl = ds1
    else:
        ds1, f1 = rng.choice(all_specs)
        a1 = _wrap_atom(f1, rng)
        w = rng.choice((20, 40, 63))
        expr = f"group_rank({_ortho_op()}(winsorize(ts_zscore({a1}, {w}), std=4), log(cap + 1)), {grp})"
        ds_lbl = ds1

    if count_power_pool_ops(expr) > max_ops or len(extract_non_keyword_fields(expr)) > 3:
        return None
    return expr, ds_lbl, motif


def _synth_one_grammar_expr(
    region: str,
    field_specs: Sequence[tuple[str, str]],
    rng: random.Random,
    *,
    max_ops: int = 8,
) -> tuple[str, str, str] | None:
    """Synthesize one novel typed AST expression strictly <= max_ops and <= 3 fields."""
    if not field_specs:
        return None
    grp = _pick_group(region, rng)
    mode = rng.choice(("ortho_2f", "ratio_2f", "ts_nonlinear_1f", "group_diff_2f"))

    if mode == "ts_nonlinear_1f" or len(field_specs) < 2:
        ds1, f1 = rng.choice(field_specs)
        a1 = _wrap_atom(f1, rng)
        op1, wins1 = rng.choice(_SAFE_TS_UNARY)
        w1 = rng.choice(wins1)
        inner = f"{op1}({a1}, {w1})"
        if rng.random() < 0.5:
            inner = f"signed_power(rank({inner}), 0.5)"
        wrap = rng.choice(_SAFE_CS_WRAP)
        expr = f"{wrap}({inner}, {grp})" if wrap.startswith("group_") else f"{wrap}({inner})"
        tag = "GP_SYNTH_1F"
        ds_lbl = ds1
    elif mode == "ortho_2f":
        (ds1, f1), (ds2, f2) = rng.sample(list(field_specs), 2)
        a1, a2 = _wrap_atom(f1, rng), _wrap_atom(f2, rng)
        op1, wins1 = rng.choice(_SAFE_TS_UNARY)
        op2, wins2 = rng.choice(_SAFE_TS_UNARY)
        w1, w2 = rng.choice(wins1), rng.choice(wins2)
        bin_op = _ortho_op()
        core = f"{bin_op}(rank({op1}({a1}, {w1})), rank({op2}({a2}, {w2})))"
        expr = f"group_neutralize({core}, {grp})" if rng.random() < 0.6 else f"group_rank({core}, {grp})"
        tag = "GP_SYNTH_ORTHO2F"
        ds_lbl = ds1 if ds1 == ds2 else f"{ds1}+{ds2}"
    elif mode == "ratio_2f":
        (ds1, f1), (ds2, f2) = rng.sample(list(field_specs), 2)
        a1, a2 = _wrap_atom(f1, rng), _wrap_atom(f2, rng)
        w1 = rng.choice((10, 20, 40, 63))
        op_b = rng.choice(("sub", "mul"))
        if op_b == "sub":
            core = f"rank(ts_zscore({a1}, {w1})) - rank(ts_zscore({a2}, {w1}))"
        else:
            core = f"rank(ts_zscore({a1}, {w1})) * rank(ts_rank({a2}, {w1}))"
        expr = f"group_neutralize({core}, {grp})"
        tag = "GP_SYNTH_INTERACT2F"
        ds_lbl = ds1 if ds1 == ds2 else f"{ds1}+{ds2}"
    else:
        (ds1, f1), (ds2, f2) = rng.sample(list(field_specs), 2)
        a1, a2 = _wrap_atom(f1, rng), _wrap_atom(f2, rng)
        w1 = rng.choice((5, 10, 20, 40))
        core = f"ts_delta(group_zscore({a1}, {grp}), {w1}) - ts_delta(group_zscore({a2}, {grp}), {w1})"
        expr = f"rank({core})"
        tag = "GP_SYNTH_GDIFF2F"
        ds_lbl = ds1 if ds1 == ds2 else f"{ds1}+{ds2}"

    if count_power_pool_ops(expr) > max_ops:
        return None
    if len(extract_non_keyword_fields(expr)) > 3:
        return None
    return expr, ds_lbl, tag


def _mutate_seed_expression(
    expr: str,
    region: str,
    scarce_specs: Sequence[tuple[str, str]],
    rng: random.Random,
    *,
    max_ops: int = 8,
    base_tag: str = "GP_KB_SEED",
) -> tuple[str, str, str] | None:
    """Mutate or orthogonalize a verified KB/Survey seed while enforcing regional guardrails."""
    reg_u = str(region or "USA").upper()
    grp = _pick_group(reg_u, rng)
    ops_now = count_power_pool_ops(expr)
    flds_now = extract_non_keyword_fields(expr)
    actions = ["window_shift", "group_swap", "winsor_wrap"]
    if ops_now + 2 <= max_ops and len(flds_now) <= 2 and scarce_specs:
        actions.append("ortho_scarce")
    action = rng.choice(actions)
    mut = expr
    tag = f"{base_tag}_MUT"

    if action == "window_shift":
        nums = list(re.finditer(r",\s*(\d+)\s*\)", expr))
        if nums:
            m = rng.choice(nums)
            old_w = int(m.group(1))
            cand_ws = [w for w in (5, 10, 20, 40, 63, 120) if w != old_w]
            new_w = rng.choice(cand_ws)
            mut = expr[: m.start(1)] + str(new_w) + expr[m.end(1) :]
            tag = f"{base_tag}_WIN"
    elif action == "group_swap":
        swapped = _swap_group_token(expr, grp)
        if swapped != expr:
            mut = swapped
            tag = f"{base_tag}_GRP"
    elif action == "winsor_wrap":
        prefix, tail = _split_top_level_semicolon(expr)
        if tail and "winsorize(" not in tail and ops_now + 1 <= max_ops:
            wrapped = f"winsorize({tail}, std=4)"
            mut = f"{prefix} {wrapped}" if prefix else wrapped
            tag = f"{base_tag}_WINSOR"
    elif action == "ortho_scarce":
        ds_s, f_s = rng.choice(scarce_specs)
        a_s = _wrap_atom(f_s, rng)
        prefix, tail = _split_top_level_semicolon(expr)
        if tail and f_s.lower().replace("vec:", "") not in flds_now:
            wrapped = f"{_ortho_op()}({tail}, rank({a_s}))"
            mut = f"{prefix} {wrapped}" if prefix else wrapped
            tag = f"{base_tag}_ORTHO"
            if count_power_pool_ops(mut) <= max_ops and len(extract_non_keyword_fields(mut)) <= 3:
                return mut, ds_s, tag
            return None

    if mut == expr or count_power_pool_ops(mut) > max_ops or len(extract_non_keyword_fields(mut)) > 3:
        return None
    return mut, "kb_seed", tag


def _mutate_or_crossover_elite(
    conn: sqlite3.Connection,
    region: str,
    rng: random.Random,
    *,
    max_ops: int = 8,
) -> tuple[str, str, str] | None:
    """Evolve a new candidate from the GP Hall of Fame via mutation or crossover."""
    ensure_gp_elites_table(conn)
    reg_u = str(region or "USA").upper()
    rows = conn.execute(
        """
        SELECT dataset_id, expression, sharpe
        FROM afv2_gp_elites
        WHERE (region = ? OR region = 'USA')
          AND (prod_corr IS NULL OR ABS(prod_corr) < 0.70)
        ORDER BY sharpe DESC
        LIMIT 30
        """,
        (reg_u,),
    ).fetchall()
    if not rows:
        return None

    p = rng.choice(rows)
    expr = str(p[1])
    grp = _pick_group(reg_u, rng)

    mutation_choices = ["window_shift", "group_swap", "op_swap", "crossover"]
    if reg_u not in _NO_SIGN_FLIP_REGIONS:
        mutation_choices.append("sign_flip")
    mutation = rng.choice(mutation_choices)

    mut = expr
    tag = "GP_MUT_BASE"

    if mutation == "window_shift":
        nums = list(re.finditer(r",\s*(\d+)\s*\)", expr))
        if nums:
            m = rng.choice(nums)
            old_w = int(m.group(1))
            cand_ws = [w for w in (5, 10, 20, 40, 63, 120) if w != old_w]
            new_w = rng.choice(cand_ws)
            mut = expr[: m.start(1)] + str(new_w) + expr[m.end(1) :]
            tag = "GP_MUT_WIN"
    elif mutation == "group_swap":
        swapped = _swap_group_token(expr, grp)
        if swapped != expr:
            mut = swapped
            tag = "GP_MUT_GRP"
    elif mutation == "op_swap":
        swaps = [
            ("ts_zscore(", "ts_rank("),
            ("ts_rank(", "ts_zscore("),
            ("group_neutralize(", "group_rank("),
            ("group_rank(", "group_zscore("),
            ("regression_neut(", "vector_neut("),
        ]
        rng.shuffle(swaps)
        for src_op, dst_op in swaps:
            if src_op in expr:
                mut = expr.replace(src_op, dst_op, 1)
                tag = "GP_MUT_OP"
                break
    elif mutation == "sign_flip":
        prefix, tail = _split_top_level_semicolon(expr)
        if tail:
            flipped = tail[1:].strip() if tail.startswith("-") else f"-({tail})"
            mut = f"{prefix} {flipped}" if prefix else flipped
            tag = "GP_MUT_SIGN"
    elif mutation == "crossover" and len(rows) >= 2:
        p2 = rng.choice([r for r in rows if str(r[1]) != expr] or rows)
        expr2 = str(p2[1])
        p1_pre, p1_tail = _split_top_level_semicolon(expr)
        p2_pre, p2_tail = _split_top_level_semicolon(expr2)
        if not p1_pre and not p2_pre and p1_tail and p2_tail:
            combined = f"{_ortho_op()}(rank({p1_tail}), rank({p2_tail}))"
            if count_power_pool_ops(combined) <= max_ops + 2 and len(extract_non_keyword_fields(combined)) <= 4:
                mut = combined
                tag = "GP_XOVER_ORTHO"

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
    seeds_path: Path | None = None,
) -> list[tuple[str, str, str]]:
    """Generate up to `count` Survey-grounded, KB-seeded, and genetically-evolved FastExpr candidates."""
    rng = random.Random(seed)
    scarce_specs: list[tuple[str, str]] = []
    other_specs: list[tuple[str, str]] = []
    avail_fields: set[str] = set()
    for ds, flist in (datasets_fields or {}).items():
        if not flist:
            continue
        sample_fl = list(flist)
        for f in sample_fl:
            avail_fields.add(str(f))
        rng.shuffle(sample_fl)
        is_pv = str(ds).lower().startswith("pv")
        for f in sample_fl[:6]:
            (other_specs if is_pv else scarce_specs).append((str(ds), str(f)))
    field_specs = (scarce_specs[:36] + other_specs[:12]) if scarce_specs else other_specs[:36]

    kb_pool = load_survey_kb_seeds(avail_fields if avail_fields else None, max_ops=max_ops, seeds_path=seeds_path)

    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = max(32, count * 10)
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        cand = None
        roll = rng.random()
        if conn is not None and roll < 0.25:
            cand = _mutate_or_crossover_elite(conn, region, rng, max_ops=max_ops)
        elif kb_pool and roll < 0.50:
            seed_expr = rng.choice(kb_pool)
            cand = _mutate_seed_expression(seed_expr, region, scarce_specs, rng, max_ops=max_ops)
        elif roll < 0.80:
            cand = _synth_survey_motif(region, scarce_specs, other_specs, rng, max_ops=max_ops)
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
    """Plan autonomous cross-region ports with Survey risk-handled neutralizations and regional guardrails."""
    src_u = str(source_region or "USA").upper()
    req_fields = extract_non_keyword_fields(expression)
    active_set = {str(r).upper() for r in active_regions}
    ports: list[dict[str, Any]] = []

    for tgt_reg in _PORT_TARGET_ORDER:
        if len(ports) >= max_ports:
            break
        if tgt_reg == src_u or tgt_reg not in active_set:
            continue
        non_univ = req_fields - _UNIVERSAL_PV_FIELDS
        if non_univ and region_catalog and tgt_reg in region_catalog:
            tgt_fields = {
                str(f).lower().replace("vec:", "").strip()
                for fl in (region_catalog.get(tgt_reg) or {}).values()
                for f in (fl or ())
            }
            if tgt_fields and not non_univ.issubset(tgt_fields):
                continue
        neut = pick_survey_neutralization(tgt_reg)
        decay = 6 if tgt_reg in _LOW_TO_DECAY_REGIONS else 4
        max_trade = "ON" if tgt_reg in _APAC_MAX_TRADE_REGIONS else "OFF"
        ports.append({
            "region": tgt_reg,
            "expression": expression,
            "dataset_id": dataset_id,
            "neutralization": neut,
            "truncation": 0.05,
            "decay": decay,
            "maxTrade": max_trade,
            "archetype": f"XPORT_{src_u}_TO_{tgt_reg}",
        })
    return ports
