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


def _sanitize_fts_query(q: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]+", q or "")
    if not tokens:
        return ""
    return " ".join(f'"{t}"' for t in tokens[:12])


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
    fts_q = _sanitize_fts_query(query)
    if not fts_q:
        return []

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        where_kb = ""
        params: list[Any] = [fts_q]
        if kb != "all" and kb in VALID_KBS:
            where_kb = " AND d.source_kb = ?"
            params.append(kb)
        params.append(max(1, min(int(top), 50)))

        sql = f"""
            SELECT d.source_kb, d.section_key, d.title, d.tags, d.formula, d.body,
                   bm25(kb_fts) AS score
            FROM kb_fts
            JOIN kb_docs d ON kb_fts.rowid = d.id
            WHERE kb_fts MATCH ? {where_kb}
            ORDER BY score ASC
            LIMIT ?
        """
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_index_stats(index_path: Path | None = None) -> dict[str, Any]:
    db_path = index_path or get_local_index_path()
    if not db_path.exists():
        return {"exists": False, "path": str(db_path)}
    conn = sqlite3.connect(str(db_path))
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
    args = parser.parse_args(argv)

    if args.stats:
        print(json.dumps(get_index_stats(), ensure_ascii=False, indent=2))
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
        block += f"\n    {r['body'][:360]}"
        if used + len(block) > args.max_chars and idx > 1:
            break
        out_lines.append(block)
        used += len(block)
    print("\n".join(out_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
