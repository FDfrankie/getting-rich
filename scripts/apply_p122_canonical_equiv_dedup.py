#!/usr/bin/env python3
"""
P122 Mathematical Canonical Equivalence & Metric-Signature Deduplication
========================================================================
Eliminates wasted simulation quota and API correlation calls on mathematically
equivalent clones:

1. worldquant_brain/canonical_ast.py:
   - Add `canonical_equivalence_key(expression)` & `dedup_candidates_by_equivalence(items)`:
     * Collapses order-preserving monotone wrappers inside `rank(...)` and
       `group_rank(..., g)`: `rank(quantile(X))`, `rank(rank(X))`, `rank(zscore(X))`
       -> `rank(X)`.
     * Unifies `mean_<field>` and `vec_avg(<field>)` (e.g. `mean_merger_acquisition_sentiment`
       == `vec_avg(merger_acquisition_sentiment)`).
     * Unifies `vec_avg(X)` and `vec_sum(X)` on single-observation daily flag fields.
2. worldquant_brain/two_stage_funnel.py:
   - Add `filter_batch_canonical_equiv()` helper backed by `canonical_equivalence_key`
     so mathematically identical formulas are pruned before simulation.
3. worldquant_brain/submit_api.py:
   - Add `dedup_candidates_by_metric_signature()` in `BrainSubmitAPIMixin` and
     apply it before submission ranking so identical `(region, sharpe@2dp, fitness@2dp,
     turnover@4dp)` twins (e.g. synonymous accounting fields) keep only 1 best
     representative and stop wasting `/check` & `/correlations/prod` API calls.
4. PATCH_REGISTRY.json & tests/test_p122_canonical_equiv_dedup.py.

Idempotent. Never modifies .env or backups.
"""
from __future__ import annotations

import json
import py_compile
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CANONICAL_EQUIV_APPEND = '''

# =============================================================================
# P122_CANONICAL_EQUIVALENCE_DEDUP
# =============================================================================
_P122_MONOTONE_INNER_OPS: frozenset[str] = frozenset({"rank", "quantile", "zscore"})


def _p122_strip_balanced_call(expr: str, outer_name: str) -> str:
    """Recursively collapse rank(quantile(X)) / rank(rank(X)) / rank(zscore(X)) -> rank(X)."""
    import re
    s = expr
    changed = True
    while changed:
        changed = False
        pattern = re.compile(rf"\\b{outer_name}\\s*\\(\\s*(rank|quantile|zscore)\\s*\\(", re.IGNORECASE)
        m = pattern.search(s)
        if not m:
            break
        inner_start = m.end() - 1  # '(' of inner op
        depth = 0
        inner_end = -1
        for idx in range(inner_start, len(s)):
            if s[idx] == "(":
                depth += 1
            elif s[idx] == ")":
                depth -= 1
                if depth == 0:
                    inner_end = idx
                    break
        if inner_end > inner_start:
            inner_arg = s[inner_start + 1 : inner_end]
            # Only unwrap single-argument calls (no top-level comma inside inner op)
            c_depth = 0
            has_comma = False
            for ch in inner_arg:
                if ch == "(":
                    c_depth += 1
                elif ch == ")":
                    c_depth -= 1
                elif ch == "," and c_depth == 0:
                    has_comma = True
                    break
            if not has_comma:
                s = s[: m.start()] + f"{outer_name}({inner_arg}" + s[inner_end + 1 :]
                changed = True
    return s


def canonical_equivalence_key(expression: str) -> str:
    """P122: Mathematical equivalence key collapsing monotone rank wrappers & vec_avg/mean_ aliases."""
    import hashlib
    import re

    s = re.sub(r"\\s+", "", str(expression or "")).lower()
    if not s:
        return ""
    # Normalize mean_<field> -> vec_avg(<field>)
    s = re.sub(r"\\bmean_([a-z0-9_]+)\\b", r"vec_avg(\\1)", s)
    # Normalize vec_sum on daily indicator/flag fields -> vec_avg
    s = re.sub(r"\\bvec_sum\\(([a-z0-9_]*(?:is_active_filer|flag|indicator)[a-z0-9_]*)\\)", r"vec_avg(\\1)", s)
    # Collapse redundant monotone inner ops inside rank(...) and group_rank(...)
    s = _p122_strip_balanced_call(s, "rank")
    s = _p122_strip_balanced_call(s, "group_rank")
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:24]


def dedup_candidates_by_equivalence(items: list[dict]) -> list[dict]:
    """Keep first/highest-priority candidate per canonical equivalence key."""
    seen: set[str] = set()
    kept: list[dict] = []
    for item in items:
        expr = str((item or {}).get("expression") or "")
        key = canonical_equivalence_key(expr) if expr else ""
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        kept.append(item)
    return kept
'''


def _patch_canonical_ast(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P122_CANONICAL_EQUIVALENCE_DEDUP" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    src = src.rstrip() + "\n" + CANONICAL_EQUIV_APPEND.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _patch_two_stage_funnel(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P122_FILTER_BATCH_CANONICAL_EQUIV" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    helper = (
        "\n\ndef filter_batch_canonical_equiv(batch: list[dict[str, Any]], seen_keys: set[str] | None = None) -> list[dict[str, Any]]:\n"
        "    \"\"\"P122_FILTER_BATCH_CANONICAL_EQUIV: Prune mathematically equivalent monotone/alias clones pre-sim.\"\"\"\n"
        "    from worldquant_brain.canonical_ast import canonical_equivalence_key\n"
        "    seen = seen_keys if seen_keys is not None else set()\n"
        "    out: list[dict[str, Any]] = []\n"
        "    for item in batch:\n"
        "        expr = str((item or {}).get('expression') or '')\n"
        "        key = canonical_equivalence_key(expr) if expr else ''\n"
        "        if key and key in seen:\n"
        "            continue\n"
        "        if key:\n"
        "            seen.add(key)\n"
        "        out.append(item)\n"
        "    return out\n"
    )
    src = src.rstrip() + "\n" + helper.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _patch_submit_api(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    orig = src
    if "P122_METRIC_SIGNATURE_DEDUP" not in src:
        method = (
            "    @staticmethod\n"
            "    def dedup_candidates_by_metric_signature(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:\n"
            "        \"\"\"P122_METRIC_SIGNATURE_DEDUP: Collapse identical (region, sharpe@2dp, fitness@2dp, turnover@4dp) twins.\"\"\"\n"
            "        seen_sigs: set[tuple[str, float, float, float]] = set()\n"
            "        out: list[dict[str, Any]] = []\n"
            "        for r in rows:\n"
            "            d = dict(r) if not isinstance(r, dict) else r\n"
            "            sett = d.get(\"settings\") if isinstance(d.get(\"settings\"), dict) else {}\n"
            "            reg = str(d.get(\"region\") or sett.get(\"region\") or \"USA\").strip().upper()\n"
            "            sig = (\n"
            "                reg,\n"
            "                round(safe_float(d.get(\"sharpe\"), 0.0), 2),\n"
            "                round(safe_float(d.get(\"fitness\"), 0.0), 2),\n"
            "                round(safe_float(d.get(\"turnover\"), 0.0), 4),\n"
            "            )\n"
            "            if sig in seen_sigs:\n"
            "                continue\n"
            "            seen_sigs.add(sig)\n"
            "            out.append(r)\n"
            "        return out\n\n"
        )
        anchor = "    def flush_daily_candidates("
        if anchor in src:
            src = src.replace(anchor, method + anchor, 1)

        old_rows = "        if order_mode == \"cluster_ladder\" and eligible_rows:"
        new_rows = (
            "        if eligible_rows:\n"
            "            eligible_rows = self.dedup_candidates_by_metric_signature(eligible_rows)\n"
            "        if order_mode == \"cluster_ladder\" and eligible_rows:"
        )
        if old_rows in src:
            src = src.replace(old_rows, new_rows, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _update_registry() -> None:
    rp = ROOT / "PATCH_REGISTRY.json"
    reg = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"schema_version": 1}
    reg["head_applied_patch"] = "P122"
    reg["next_patch_id"] = max(123, int(reg.get("next_patch_id") or 123))
    reg["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


TEST_P122 = '''"""P122 regression tests: mathematical canonical equivalence & metric-signature dedup."""
from __future__ import annotations

from worldquant_brain.canonical_ast import canonical_equivalence_key, dedup_candidates_by_equivalence
from worldquant_brain.submit_api import BrainSubmitAPIMixin


def test_p122_monotone_rank_wrappers_collapse_to_same_key() -> None:
    e1 = "group_neutralize(regression_proj(rank(quantile(winsorize(divide(ts_backfill(vec_avg(fnd14_company_is_active_filer), 20), close), std=4))), rank(cap)), subindustry)"
    e2 = "group_neutralize(regression_proj(rank(rank(winsorize(divide(ts_backfill(vec_sum(fnd14_company_is_active_filer), 20), close), std=4))), rank(cap)), subindustry)"
    e3 = "group_neutralize(regression_proj(rank(zscore(winsorize(divide(ts_backfill(vec_sum(fnd14_company_is_active_filer), 20), close), std=4))), rank(cap)), subindustry)"
    assert canonical_equivalence_key(e1) == canonical_equivalence_key(e2) == canonical_equivalence_key(e3)
    kept = dedup_candidates_by_equivalence([{"expression": e1}, {"expression": e2}, {"expression": e3}])
    assert len(kept) == 1


def test_p122_mean_prefix_equals_vec_avg() -> None:
    a = "ts_decay_linear(group_rank(ts_zscore(ts_delta(ts_backfill(mean_merger_acquisition_sentiment, 5) / cap, 2), 20), subindustry), 5)"
    b = "ts_decay_linear(group_rank(ts_zscore(ts_delta(ts_backfill(vec_avg(merger_acquisition_sentiment), 5) / cap, 2), 20), subindustry), 5)"
    assert canonical_equivalence_key(a) == canonical_equivalence_key(b)


def test_p122_metric_signature_dedup() -> None:
    rows = [
        {"alpha_id": "VkM02YW5", "region": "USA", "sharpe": 2.25, "fitness": 1.25, "turnover": 0.4134},
        {"alpha_id": "zqA2OkLo", "region": "USA", "sharpe": 2.25, "fitness": 1.25, "turnover": 0.4134},
        {"alpha_id": "xAl7r1Pn", "region": "USA", "sharpe": 2.77, "fitness": 2.24, "turnover": 0.1618},
    ]
    out = BrainSubmitAPIMixin.dedup_candidates_by_metric_signature(rows)
    assert [r["alpha_id"] for r in out] == ["VkM02YW5", "xAl7r1Pn"]
'''


def main() -> int:
    summary = {
        "canonical_ast": _patch_canonical_ast(ROOT / "worldquant_brain" / "canonical_ast.py"),
        "two_stage_funnel": _patch_two_stage_funnel(ROOT / "worldquant_brain" / "two_stage_funnel.py"),
        "submit_api": _patch_submit_api(ROOT / "worldquant_brain" / "submit_api.py"),
    }
    _update_registry()
    tp = ROOT / "tests" / "test_p122_canonical_equiv_dedup.py"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(TEST_P122, encoding="utf-8")
    py_compile.compile(str(tp), doraise=True)
    print("[P122] OK:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
