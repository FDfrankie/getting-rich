#!/usr/bin/env python3
"""
Instant AI & Runtime Query Tool for Antigravity Quant Unified Index (P126)
==========================================================================
Queries 100% of ALL project data in `<QUANT_LOCAL_STATE_DIR>/kb_search_index.sqlite`
across all 5 namespaces in <50 ms with token-budgeted output:
  - `brain`   : WorldQuant BRAIN Official KB (`v211+`)
  - `crypto`  : Crypto Quant KB (`v67+`, 10,589 papers)
  - `catalog` : Authenticated BRAIN 85 operators, regional datasets, Alphas=0 free-sim fields
  - `vault`   : 1,579+ Consultant Retest Master Vault + live unsubmitted sweep v3
  - `reports` : Crypto walk-forward/prejudge reports, approved profiles, governance docs

Examples:
  python scripts/query_kb_index.py --q "KOR neutralization" --kb brain --top 5
  python scripts/query_kb_index.py --q "group_backfill" --kb catalog --top 5
  python scripts/query_kb_index.py --q "POWER_POOL_COMBINED" --kb vault --top 5
  python scripts/query_kb_index.py --q "funding liquidation" --kb crypto --top 5
  python scripts/query_kb_index.py --q "walkforward" --kb reports --top 5
  python scripts/query_kb_index.py --stats
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

VALID_KBS = ("all", "brain", "crypto", "catalog", "vault", "reports")


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA query_only=ON")
    return conn


def get_local_index_path() -> Path:
    # P127_UNIFIED_STATE_DIR
    env_dir = os.environ.get("QUANT_LOCAL_STATE_DIR", "").strip()
    if env_dir:
        base = Path(env_dir)
    elif os.name == "nt" and Path(r"C:\quant_envs\state").exists():
        base = Path(r"C:\quant_envs\state")
    else:
        base = Path.home() / ".antigravity_quant_state"
    return base / "kb_search_index.sqlite"


def _sanitize_fts_query(q: str, *, use_or: bool = False) -> str:
    tokens = re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]+", q or "")
    if not tokens:
        return ""
    joined = (" OR " if use_or else " ").join(f'"{t}"' for t in tokens[:12])
    return joined


def search_kb(
    query: str,
    *,
    kb: str = "all",
    top: int = 8,
    index_path: Path | None = None,
) -> list[dict[str, Any]]:
    db_path = index_path or get_local_index_path()
    if not db_path.exists():
        raise FileNotFoundError(
            f"Local KB FTS5 index not found at {db_path}. "
            "Run `python scripts/compile_kb_for_ai_and_runtime.py` and `python scripts/index_all_project_data.py` first."
        )
    fts_and = _sanitize_fts_query(query, use_or=False)
    if not fts_and:
        return []
    fts_or = _sanitize_fts_query(query, use_or=True)

    conn = _connect_ro(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cap = max(1, min(int(top), 50))
        where_kb = " AND d.source_kb = ?" if (kb != "all" and kb in VALID_KBS) else ""

        def _run_fts(expr_q: str, lim: int) -> list[sqlite3.Row]:
            params: list[Any] = [expr_q]
            if where_kb:
                params.append(kb)
            params.append(lim)
            sql = f"""
                SELECT d.id AS doc_id, d.source_kb, d.section_key, d.title, d.tags, d.formula, d.body,
                       bm25(kb_fts) AS score
                FROM kb_fts
                JOIN kb_docs d ON kb_fts.rowid = d.id
                WHERE kb_fts MATCH ? {where_kb}
                ORDER BY score ASC
                LIMIT ?
            """
            return conn.execute(sql, params).fetchall()

        rows = _run_fts(fts_and, cap)
        seen_ids = {int(r["doc_id"]) for r in rows}
        out = [{k: r[k] for k in r.keys() if k != "doc_id"} for r in rows]
        if len(out) < cap and fts_or != fts_and:
            for r in _run_fts(fts_or, cap * 2):
                did = int(r["doc_id"])
                if did not in seen_ids:
                    seen_ids.add(did)
                    out.append({k: r[k] for k in r.keys() if k != "doc_id"})
                    if len(out) >= cap:
                        break
        return out
    finally:
        conn.close()


def list_kb_sections(kb: str = "all", index_path: Path | None = None) -> list[dict[str, Any]]:
    db_path = index_path or get_local_index_path()
    if not db_path.exists():
        return []
    conn = _connect_ro(db_path)
    try:
        where_kb = "WHERE source_kb = ?" if (kb != "all" and kb in VALID_KBS) else ""
        params = (kb,) if where_kb else ()
        rows = conn.execute(
            f"SELECT source_kb, section_key, COUNT(*) AS cnt FROM kb_docs {where_kb} GROUP BY source_kb, section_key ORDER BY cnt DESC",
            params,
        ).fetchall()
        return [{"source_kb": r[0], "section_key": r[1], "count": int(r[2])} for r in rows]
    finally:
        conn.close()


def get_index_stats(index_path: Path | None = None) -> dict[str, Any]:
    db_path = index_path or get_local_index_path()
    if not db_path.exists():
        return {"exists": False, "path": str(db_path)}
    conn = _connect_ro(db_path)
    try:
        rows = conn.execute(
            "SELECT source_kb, COUNT(*) FROM kb_docs GROUP BY source_kb"
        ).fetchall()
        counts = {r[0]: r[1] for r in rows}
        return {
            "exists": True,
            "path": str(db_path),
            "size_mb": round(db_path.stat().st_size / (1024 * 1024), 2),
            "total_docs": sum(counts.values()),
            "by_kb": counts,
        }
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search Antigravity Quant 5-Namespace Unified FTS5 Index")
    parser.add_argument("--q", "--query", dest="query", default="", help="Search keywords")
    parser.add_argument("--kb", choices=VALID_KBS, default="all")
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=3500)
    parser.add_argument("--json", dest="as_json", action="store_true")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--list-sections", action="store_true")
    args = parser.parse_args(argv)

    if args.stats:
        print(json.dumps(get_index_stats(), ensure_ascii=False, indent=2))
        return 0
    if args.list_sections:
        print(json.dumps(list_kb_sections(kb=args.kb), ensure_ascii=False, indent=2))
        return 0

    if not args.query.strip():
        parser.print_help()
        return 1

    results = search_kb(args.query, kb=args.kb, top=args.top)
    if args.as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print(f"No matches for query: {args.query!r} (kb={args.kb})")
        return 0

    out_lines: list[str] = [f"Matches ({len(results)}) for `{args.query}` [kb={args.kb}]:"]
    used = len(out_lines[0])
    for idx, r in enumerate(results, 1):
        block = f"\n[{idx}] ({r['source_kb']} | {r['section_key']}) {r['title']}"
        if r["formula"]:
            block += f"\n    Formula/Ref: {r['formula'][:240]}"
        block += f"\n    {(r['body'] or '')[:360]}"
        if used + len(block) > args.max_chars and idx > 1:
            break
        out_lines.append(block)
        used += len(block)
    print("\n".join(out_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
