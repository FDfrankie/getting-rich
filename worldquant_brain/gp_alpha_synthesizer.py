from __future__ import annotations

import json
import os
import random
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_COUNTED_OP_IGNORE = frozenset({
    "ts_backfill",
    "group_backfill",
    "vec_avg",
    "vec_sum",
    "vec_max",
    "vec_min",
    "vec_stddev",
    "vec_count",
})

_NON_FIELD_TOKENS = frozenset({
    "true", "false", "nan", "inf", "subindustry", "industry", "sector", "market",
    "country", "exchange", "currency", "std", "driver", "hump", "constant",
    "filter", "scale", "range", "buckets", "skip", "dense", "gaussian", "uniform",
    "cauchy", "limit", "mode", "power", "sigma", "threshold",
})

_UNIVERSAL_PV_FIELDS = frozenset({
    "close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "cap", "sharesout",
})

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


def _ortho_op() -> str:
    if os.getenv("BRAIN_UNLOCK_EXPERT", "false").strip().lower() in ("1", "true", "yes"):
        return "regression_neut"
    return "vector_neut"

_GROUPS = ("subindustry", "industry", "sector")

_PORT_TARGET_ORDER = ("EUR", "GBR", "IND", "GLB", "ASI", "JPN", "DEU", "USA", "KOR", "TWN", "HKG")

SURVEY_REGION_NEUTRALIZATIONS: dict[str, tuple[str, ...]] = {
    "GLB": ("FAST", "CROWDING", "COUNTRY"),
    "ASI": ("CROWDING", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY"),
    "USA": ("CROWDING", "SLOW_AND_FAST", "SUBINDUSTRY"),
    "EUR": ("COUNTRY", "CROWDING", "SLOW_AND_FAST"),
    "GBR": ("SUBINDUSTRY", "CROWDING", "SLOW_AND_FAST"),
    "DEU": ("CROWDING", "SLOW_AND_FAST", "SUBINDUSTRY"),
    "JPN": ("CROWDING", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY"),
    "IND": ("CROWDING", "SUBINDUSTRY", "INDUSTRY"),
    "AMR": ("CROWDING", "SUBINDUSTRY", "INDUSTRY"),
    "CHN": ("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
    "KOR": ("SUBINDUSTRY", "INDUSTRY", "CROWDING"),
    "TWN": ("SUBINDUSTRY", "INDUSTRY", "CROWDING"),
    "HKG": ("SUBINDUSTRY", "INDUSTRY", "CROWDING"),
}

_APAC_MAX_TRADE_REGIONS = frozenset({"ASI", "JPN", "HKG", "KOR", "TWN"})
_NO_SIGN_FLIP_REGIONS = frozenset({"TWN", "KOR"})
_LOW_TO_DECAY_REGIONS = frozenset({"TWN", "ASI", "JPN"})

_KB_SEEDS_CACHE: list[tuple[str, set[str]]] | None = None


def count_power_pool_ops(expr: str) -> int:
    """Count BRAIN Power-Pool counted operators (excluding backfill/vec reducers)."""
    ops = re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr or "")
    return sum(1 for op in ops if op.lower() not in _COUNTED_OP_IGNORE)


def extract_non_keyword_fields(expr: str) -> set[str]:
    """Extract unique non-operator, non-keyword field identifiers from a FastExpr."""
    op_names = {m.lower() for m in re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr or "")}
    tokens = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", expr or "")
    return {
        t.lower()
        for t in tokens
        if t.lower() not in op_names and t.lower() not in _NON_FIELD_TOKENS
    }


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
    if cur_trunc > 0.05 or cur_trunc <= 0.0:
        out["truncation"] = 0.05
    try:
        cur_decay = int(out.get("decay", 4))
    except (TypeError, ValueError):
        cur_decay = 4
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
    if _KB_SEEDS_CACHE is None or seeds_path != (Path(__file__).resolve().parent.parent / "data_persistence" / "kb_runtime_seeds.json"):
        parsed: list[tuple[str, set[str]]] = []
        if seeds_path.exists():
            try:
                raw = json.loads(seeds_path.read_text(encoding="utf-8"))
                for item in raw.get("seeds", []):
                    if not item.get("power_pool_op_ok"):
                        continue
                    expr = str(item.get("expression", "")).strip()
                    if not expr or len(expr) > 260:
                        continue
                    if count_power_pool_ops(expr) > max_ops:
                        continue
                    flds = extract_non_keyword_fields(expr)
                    if not flds or len(flds) > 3:
                        continue
                    parsed.append((expr, flds))
            except Exception:
                parsed = []
        if seeds_path == (Path(__file__).resolve().parent.parent / "data_persistence" / "kb_runtime_seeds.json"):
            _KB_SEEDS_CACHE = parsed
        source_pool = parsed
    else:
        source_pool = _KB_SEEDS_CACHE

    if not available_fields:
        return [e for e, _ in source_pool]
    allowed = {f.lower().replace("vec:", "").strip() for f in available_fields} | _UNIVERSAL_PV_FIELDS
    return [e for e, flds in source_pool if flds.issubset(allowed)]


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
    if conn is None or not expression or sharpe < 1.35:
        return False
    if prod_corr is not None and float(prod_corr) >= 0.70:
        return False
    op_cnt = count_power_pool_ops(expression)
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
                expression.strip(),
                float(sharpe),
                float(fitness),
                None if prod_corr is None else float(prod_corr),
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
    if f.startswith("vec:"):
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
            ds2, f2 = rng.choice([x for x in all_specs if x[1] != f1])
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
        for g in ("subindustry", "industry", "sector"):
            if g in expr and g != grp:
                mut = expr.replace(g, grp, 1)
                tag = f"{base_tag}_GRP"
                break
    elif action == "winsor_wrap":
        if "winsorize(" not in expr and ops_now + 1 <= max_ops:
            mut = f"winsorize({expr}, std=4)"
            tag = f"{base_tag}_WINSOR"
    elif action == "ortho_scarce":
        ds_s, f_s = rng.choice(scarce_specs)
        a_s = _wrap_atom(f_s, rng)
        if f_s.lower().replace("vec:", "") not in flds_now:
            mut = f"{_ortho_op()}({expr}, rank({a_s}))"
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
        WHERE region = ? OR region = 'USA'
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
        for g in ("subindustry", "industry", "sector"):
            if g in expr and g != grp:
                mut = expr.replace(g, grp, 1)
                tag = "GP_MUT_GRP"
                break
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
        mut = expr[1:].strip() if expr.startswith("-") else f"-({expr})"
        tag = "GP_MUT_SIGN"
    elif mutation == "crossover" and len(rows) >= 2:
        p2 = rng.choice([r for r in rows if str(r[1]) != expr] or rows)
        expr2 = str(p2[1])
        combined = f"{_ortho_op()}(rank({expr}), rank({expr2}))"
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
