"""Three-layer Alpha Novelty, Public Expression Denylist, and Conservative Self-Correlation Buffer."""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

_P614_NOVELTY_NAN_GUARD_AND_DEDUP = True


@dataclass(frozen=True, slots=True)
class AlphaFingerprint:
    exact_hash: str
    normalized_hash: str
    structural_hash: str
    fields: tuple[str, ...]
    operators: tuple[str, ...]
    family: str


@dataclass(frozen=True, slots=True)
class DuplicateDecision:
    blocked: bool
    reason: str
    similarity: float
    matched_alpha_id: str | None = None


@dataclass(frozen=True, slots=True)
class CorrelationPrecheckDecision:
    decision: str
    allowed_for_brain: bool
    local_corr: float
    effective_threshold_note: str


DEFAULT_PUBLIC_FORMULAS: tuple[dict[str, str], ...] = (
    {
        "source_title": "101 Formulaic Alphas #101",
        "source_url": "https://arxiv.org/abs/1601.00991",
        "license": "Academic Reference",
        "expression": "(close - open) / ((high - low) + 0.001)",
    },
    {
        "source_title": "101 Formulaic Alphas #12",
        "source_url": "https://arxiv.org/abs/1601.00991",
        "license": "Academic Reference",
        "expression": "sign(delta(volume, 1)) * (-1 * delta(close, 1))",
    },
    {
        "source_title": "101 Formulaic Alphas #6",
        "source_url": "https://arxiv.org/abs/1601.00991",
        "license": "Academic Reference",
        "expression": "-1 * correlation(open, volume, 10)",
    },
    {
        "source_title": "Basic Price Reversal",
        "source_url": "https://platform.worldquantbrain.com/",
        "license": "Public Example",
        "expression": "rank(ts_delta(close, 20))",
    },
)


def _family_signature(fields: Iterable[str], operators: Iterable[str]) -> str:
    f_str = ",".join(sorted(set(fields)))
    o_str = ",".join(sorted(set(operators)))
    return f"F[{f_str}]|O[{o_str}]"


def fingerprint(expression: str) -> AlphaFingerprint:
    from worldquant_brain.canonical_ast import parse_fastexpr
    from worldquant_brain.expr_kernel import (
        extract_data_fields as _ek_fields,
        extract_operator_counts as _ek_ops,
        structural_hash as _ek_shash,
    )

    parsed = parse_fastexpr(expression)
    flds = parsed.fields or tuple(_ek_fields(expression))
    ops = parsed.operators or tuple(sorted(_ek_ops(expression).keys()))
    fam = _family_signature(flds, ops)
    return AlphaFingerprint(
        exact_hash=parsed.exact_hash,
        normalized_hash=parsed.normalized_hash,
        structural_hash=parsed.structural_hash or _ek_shash(expression),
        fields=flds,
        operators=ops,
        family=fam,
    )


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def near_duplicate_score(a: AlphaFingerprint, b: AlphaFingerprint) -> float:
    if a.exact_hash == b.exact_hash:
        return 1.0
    if a.normalized_hash == b.normalized_hash or a.structural_hash == b.structural_hash:
        return 0.96
    f_sim = jaccard(a.fields, b.fields)
    o_sim = jaccard(a.operators, b.operators)
    return round(0.65 * f_sim + 0.35 * o_sim, 4)


def find_duplicate(
    expression: str,
    existing: Iterable[Mapping[str, Any]],
    *,
    public_denylist: Iterable[Mapping[str, Any]] | None = None,
    threshold: float = 0.86,
) -> DuplicateDecision:
    fp = fingerprint(expression)
    if isinstance(threshold, bool):
        eff_thr = 0.86
    else:
        try:
            _thr_f = float(threshold)
            eff_thr = min(1.0, max(0.0, _thr_f)) if math.isfinite(_thr_f) else 0.86
        except (TypeError, ValueError):
            eff_thr = 0.86
    deny_iter = DEFAULT_PUBLIC_FORMULAS if public_denylist is None else public_denylist
    for pub in deny_iter:
        if not isinstance(pub, Mapping):
            continue
        pub_expr = str(pub.get("expression") or "")
        if not pub_expr:
            continue
        pfp = fingerprint(pub_expr)
        if fp.exact_hash == pfp.exact_hash or fp.normalized_hash == pfp.normalized_hash:
            return DuplicateDecision(True, "PUBLIC_EXPRESSION_DENYLIST", 1.0, str(pub.get("source_title") or "PUBLIC"))

    best_sim = 0.0
    best_id: str | None = None
    for item in existing:
        if not isinstance(item, Mapping):
            continue
        ex_expr = str(item.get("expression") or "")
        if not ex_expr:
            continue
        efp = fingerprint(ex_expr)
        aid = str(item.get("alpha_id") or item.get("id") or "")
        if fp.exact_hash == efp.exact_hash:
            return DuplicateDecision(True, "EXACT_EXPRESSION", 1.0, aid or None)
        if fp.normalized_hash == efp.normalized_hash or fp.structural_hash == efp.structural_hash:
            return DuplicateDecision(True, "PARAMETER_ONLY_VARIANT", 0.96, aid or None)
        sim = near_duplicate_score(fp, efp)
        if sim > best_sim:
            best_sim = sim
            best_id = aid or None
    if best_sim >= eff_thr:
        return DuplicateDecision(True, "SEMANTIC_NEAR_DUPLICATE", best_sim, best_id)
    return DuplicateDecision(False, "NOVEL", best_sim, best_id)


def evaluate_correlation_buffer(
    local_corr: float,
    *,
    shares_raw_fields: bool = False,
) -> CorrelationPrecheckDecision:
    """Conservative self-correlation buffer (< 0.45 PRIORITY, 0.45-0.50 ACCEPT_LOW, 0.50-0.60 QUARANTINE, >= 0.60 REJECT_BEFORE_BRAIN).
    Applies an extra 0.05 safety margin when sharing raw fields with an existing alpha.
    """
    if isinstance(local_corr, bool):
        return CorrelationPrecheckDecision("QUARANTINE", False, 1.0, "invalid_corr_value")
    try:
        raw_c = float(local_corr)
    except (TypeError, ValueError):
        return CorrelationPrecheckDecision("QUARANTINE", False, 1.0, "invalid_corr_value")
    if not math.isfinite(raw_c):
        return CorrelationPrecheckDecision("QUARANTINE", False, 1.0, "non_finite_corr_value")
    c = abs(raw_c)
    margin = 0.05 if shares_raw_fields else 0.0
    eff = c + margin
    note = "shared_raw_fields_margin=+0.05" if shares_raw_fields else "standard_buffer"
    if eff >= 0.60:
        return CorrelationPrecheckDecision("REJECT_BEFORE_BRAIN", False, c, note)
    if eff >= 0.50:
        return CorrelationPrecheckDecision("QUARANTINE", True, c, note)
    if eff >= 0.45:
        return CorrelationPrecheckDecision("ACCEPT_LOW_PRIORITY", True, c, note)
    return CorrelationPrecheckDecision("PRIORITY", True, c, note)


def seed_public_denylist(conn: sqlite3.Connection) -> None:
    now = datetime.now(timezone.utc).isoformat()
    for pub in DEFAULT_PUBLIC_FORMULAS:
        fp = fingerprint(pub["expression"])
        conn.execute(
            """
            INSERT OR IGNORE INTO public_expression_denylist (
                exact_hash, normalized_hash, structural_hash, expression,
                source_title, source_url, license, fields_json, operators_json, family, imported_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fp.exact_hash,
                fp.normalized_hash,
                fp.structural_hash,
                pub["expression"],
                pub["source_title"],
                pub["source_url"],
                pub["license"],
                json.dumps(list(fp.fields)),
                json.dumps(list(fp.operators)),
                fp.family,
                now,
            ),
        )
