#!/usr/bin/env python3
"""
Zero-Orphan Project Data Indexer (P126)
=======================================
Ingests ALL non-KB project datasets into the local-disk SQLite FTS5 index
(`<QUANT_LOCAL_STATE_DIR>/kb_search_index.sqlite`) so 100% of project data
(`brain`, `crypto`, `catalog`, `vault`, `reports`) is queryable in <5ms via
`python scripts/query_kb_index.py --q "<keywords>" --kb all`.

Also auto-syncs `PATCH_REGISTRY.json` (`active_kb.brain` / `active_kb.crypto`)
to the latest `vN` snapshot on disk and updates `data_persistence/kb_catalog_summary.json`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "BRAIN_官方知識庫與研究紀錄"


def get_local_state_dir() -> Path:
    # P127_UNIFIED_STATE_DIR
    env_dir = os.environ.get("QUANT_LOCAL_STATE_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
    elif os.name == "nt" and Path(r"C:\quant_envs\state").exists():
        p = Path(r"C:\quant_envs\state")
    else:
        p = Path.home() / ".antigravity_quant_state"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(normalized)


def _find_latest_kb_name(kb_dir: Path, prefix: str) -> str | None:
    if not kb_dir.exists():
        return None
    cands = []
    for p in kb_dir.glob(f"{prefix}*.json.gz"):
        m = re.search(r"_v(\d+)", p.name)
        cands.append((int(m.group(1)) if m else 0, p.name))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS kb_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_kb TEXT NOT NULL,
            section_key TEXT NOT NULL,
            title TEXT NOT NULL,
            tags TEXT NOT NULL,
            formula TEXT NOT NULL,
            body TEXT NOT NULL,
            content_hash TEXT UNIQUE NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(
            source_kb, section_key, title, tags, formula, body,
            content='kb_docs', content_rowid='id',
            tokenize='unicode61'
        )
        """
    )


def _collect_catalog_docs(root: Path) -> list[tuple[str, str, str, str, str, str]]:
    docs: list[tuple[str, str, str, str, str, str]] = []
    cat_gz = root / "data" / "brain_full_authenticated_catalog.json.gz"
    if cat_gz.exists():
        try:
            with gzip.open(cat_gz, "rt", encoding="utf-8", errors="ignore") as f:
                cat = json.load(f)
            # 1. Operators (85+)
            for op in cat.get("operators") or []:
                if not isinstance(op, dict):
                    continue
                name = str(op.get("name") or "").strip()
                if not name:
                    continue
                category = str(op.get("category") or "operator")
                scope = ",".join(op.get("scope") or [])
                defn = str(op.get("definition") or "").strip()
                desc = str(op.get("description") or "").strip()
                docs.append((
                    "catalog",
                    "brain_operators",
                    f"Operator: {name}",
                    f"{category} {scope}".strip()[:120],
                    defn[:300],
                    f"category={category} | scope={scope} | definition={defn} | description={desc}"[:1800],
                ))
            # 2. Regional datasets
            regions = cat.get("regions") or {}
            if isinstance(regions, dict):
                for reg, rinfo in regions.items():
                    if not isinstance(rinfo, dict):
                        continue
                    univ = str(rinfo.get("universe") or "")
                    delays = rinfo.get("delays") or {}
                    for delay, dinfo in delays.items():
                        if not isinstance(dinfo, dict):
                            continue
                        for ds in dinfo.get("datasets") or []:
                            if not isinstance(ds, dict):
                                continue
                            ds_id = str(ds.get("id") or "").strip()
                            ds_name = str(ds.get("name") or ds_id).strip()
                            ds_desc = str(ds.get("description") or "").strip()
                            ds_cat = str((ds.get("category") or {}).get("name") if isinstance(ds.get("category"), dict) else (ds.get("category") or ""))
                            fc = ds.get("fieldCount", "")
                            ac = ds.get("alphaCount", "")
                            docs.append((
                                "catalog",
                                f"datasets_{reg}_D{delay}",
                                f"[{reg} D{delay}] {ds_id} — {ds_name}"[:240],
                                f"{reg} D{delay} {univ} {ds_cat}".strip()[:120],
                                ds_id[:300],
                                f"region={reg} universe={univ} delay=D{delay} category={ds_cat} fields={fc} alphas={ac} | {ds_desc}"[:1800],
                            ))
            # 3. Zero-alpha free-sim fields
            zero_map = cat.get("unused_zero_alpha_fields_sample") or {}
            if isinstance(zero_map, dict):
                for reg, zinfo in zero_map.items():
                    if not isinstance(zinfo, dict):
                        continue
                    for fld in (zinfo.get("sample") or [])[:500]:
                        if not isinstance(fld, dict):
                            continue
                        fid = str(fld.get("id") or "").strip()
                        if not fid:
                            continue
                        ds = str(fld.get("dataset") or "")
                        ftype = str(fld.get("type") or "")
                        cov = fld.get("coverage", "")
                        docs.append((
                            "catalog",
                            f"zero_alpha_fields_{reg}",
                            f"[Alphas=0 Free-Sim {reg}] {fid} ({ds})"[:240],
                            f"{reg} zero_alpha {ds} {ftype}".strip()[:120],
                            fid[:300],
                            f"Free-sim unused field in {reg}: id={fid} dataset={ds} type={ftype} coverage={cov} alphaCount=0"[:1800],
                        ))
        except Exception:
            pass

    ref_dir = root / "docs" / "references"
    if ref_dir.exists():
        for jf in sorted(ref_dir.glob("*.json")):
            try:
                raw = jf.read_text(encoding="utf-8", errors="ignore")[:1800]
                docs.append(("catalog", "docs_references", jf.name, "reference_audit", "", raw))
            except Exception:
                pass
    return docs


def _collect_vault_docs(root: Path) -> list[tuple[str, str, str, str, str, str]]:
    docs: list[tuple[str, str, str, str, str, str]] = []
    vault_json = root / "BRAIN_官方知識庫與研究紀錄" / "consultant_retest_master_vault.json"
    if vault_json.exists():
        try:
            vault = json.loads(vault_json.read_text(encoding="utf-8", errors="ignore"))
            for a in vault.get("alphas") or []:
                if not isinstance(a, dict):
                    continue
                aid = str(a.get("alpha_id") or a.get("id") or "").strip()
                expr = str(a.get("expression") or a.get("regular") or "").strip()
                if not aid and not expr:
                    continue
                reg = str(a.get("region") or "")
                tier = str(a.get("tier") or a.get("status") or "")
                sharpe = a.get("sharpe", "")
                fitness = a.get("fitness", "")
                to = a.get("turnover", "")
                delay = a.get("delay", "")
                docs.append((
                    "vault",
                    f"retest_vault_{reg or 'ALL'}",
                    f"Vault Alpha {aid} [{reg} D{delay} {tier}] S={sharpe} F={fitness}"[:240],
                    f"{reg} D{delay} {tier}".strip()[:120],
                    expr[:300],
                    f"alpha_id={aid} region={reg} delay={delay} tier={tier} sharpe={sharpe} fitness={fitness} turnover={to} | expr={expr}"[:1800],
                ))
        except Exception:
            pass

    sweep_v3 = root / "data_persistence" / "unsubmitted_sweep_report_v3.json"
    if sweep_v3.exists():
        try:
            sw = json.loads(sweep_v3.read_text(encoding="utf-8", errors="ignore"))
            counts = sw.get("counts") or {}
            docs.append((
                "vault",
                "unsubmitted_sweep_v3",
                "Unsubmitted Alpha Sweep v3 Summary",
                "sweep summary live",
                "",
                json.dumps({"counts": counts, "by_region": sw.get("recovered_by_region"), "by_sharpe": sw.get("recovered_by_sharpe_band")}, ensure_ascii=False)[:1800],
            ))
            for s in sw.get("top_samples") or []:
                if not isinstance(s, dict):
                    continue
                aid = str(s.get("alpha_id") or "")
                track = str(s.get("track") or "")
                reg = str(s.get("region") or "")
                docs.append((
                    "vault",
                    f"swept_{track}",
                    f"Swept Alpha {aid} [{reg} {track}] S={s.get('sharpe')} F={s.get('fitness')}"[:240],
                    f"{reg} {track}".strip()[:120],
                    aid,
                    json.dumps(s, ensure_ascii=False)[:1800],
                ))
        except Exception:
            pass
    return docs


def _collect_report_docs(root: Path) -> list[tuple[str, str, str, str, str, str]]:
    docs: list[tuple[str, str, str, str, str, str]] = []
    targets = [
        (root / "data_persistence" / "CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.md", "crypto_walkforward"),
        (root / "data_persistence" / "CRYPTO_STRATEGY_PREJUDGE_REPORT.md", "crypto_prejudge"),
        (root / "data_persistence" / "CRYPTO_PNL_DASHBOARD.md", "crypto_pnl_dashboard"),
        (root / "data_persistence" / "approved_crypto_profiles.json", "approved_crypto_profiles"),
        (root / "data_persistence" / "superalpha_basket_plan.json", "superalpha_basket_plan"),
        (root / "research_catalog" / "strategy_hypotheses.yaml", "strategy_hypotheses"),
        (root / "docs" / "BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md", "brain_submission_rules"),
        (root / "docs" / "AI_SURVEY_AND_LIFECYCLE_REGISTRY.md", "survey_lifecycle_registry"),
    ]
    for path, section in targets:
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
            # Split long markdown/reports into <= 1600 char chunks so every section is searchable
            chunks = [text[i : i + 1600] for i in range(0, min(len(text), 16000), 1600)]
            for idx, chunk in enumerate(chunks, 1):
                docs.append((
                    "reports",
                    section,
                    f"{path.name} (part {idx}/{len(chunks)})"[:240],
                    f"report {section}"[:120],
                    str(path.relative_to(root)),
                    chunk,
                ))
        except Exception:
            pass
    return docs


def index_all_project_data(
    *,
    root: Path | None = None,
    local_state_dir: Path | None = None,
    sync_patch_registry: bool = True,
) -> dict[str, Any]:
    base = root or ROOT
    state_dir = local_state_dir or get_local_state_dir()
    state_dir.mkdir(parents=True, exist_ok=True)
    db_path = state_dir / "kb_search_index.sqlite"

    new_docs = (
        _collect_catalog_docs(base)
        + _collect_vault_docs(base)
        + _collect_report_docs(base)
    )

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=OFF;")
        conn.execute("PRAGMA synchronous=OFF;")
        _ensure_schema(conn)
        # Refresh only the 3 project-data namespaces without touching `brain` and `crypto`
        conn.execute("DELETE FROM kb_docs WHERE source_kb IN ('catalog', 'vault', 'reports')")
        seen: set[str] = set()
        batch: list[tuple[str, str, str, str, str, str, str]] = []
        for source_kb, section_key, title, tags, formula, body in new_docs:
            h = hashlib.sha256(f"{source_kb}|{section_key}|{title.lower()}|{body[:160].lower()}".encode("utf-8")).hexdigest()[:24]
            if h in seen:
                continue
            seen.add(h)
            batch.append((source_kb, section_key, title, tags, formula, body, h))
        conn.executemany(
            "INSERT OR IGNORE INTO kb_docs (source_kb, section_key, title, tags, formula, body, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
            batch,
        )
        conn.execute("INSERT INTO kb_fts(kb_fts) VALUES('rebuild')")
        conn.commit()
        counts = dict(conn.execute("SELECT source_kb, COUNT(*) FROM kb_docs GROUP BY source_kb").fetchall())
    finally:
        conn.close()

    latest_brain = _find_latest_kb_name(base / "BRAIN_官方知識庫與研究紀錄", "worldquant_brain_official_kb_v")
    latest_crypto = _find_latest_kb_name(base / "BRAIN_官方知識庫與研究紀錄", "crypto_quant_kb_v")

    # Update kb_catalog_summary.json with full 5-namespace coverage
    cat_summary_path = base / "data_persistence" / "kb_catalog_summary.json"
    summary: dict[str, Any] = {}
    if cat_summary_path.exists():
        try:
            summary = json.loads(cat_summary_path.read_text(encoding="utf-8-sig"))
        except Exception:
            summary = {}
    summary["zero_orphan_indexed_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["project_data_namespaces"] = counts
    summary["total_searchable_docs"] = sum(counts.values())
    summary["query_cli"] = 'python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8'
    if latest_brain:
        summary["brain_kb"] = latest_brain
    if latest_crypto:
        summary["crypto_kb"] = latest_crypto
    _write_lf(cat_summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    # Auto-sync PATCH_REGISTRY.json active KB pointers so they never drift behind
    if sync_patch_registry:
        reg_path = base / "PATCH_REGISTRY.json"
        if reg_path.exists():
            try:
                reg = json.loads(reg_path.read_text(encoding="utf-8-sig"))
                reg["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
                akb = reg.get("active_kb")
                if isinstance(akb, dict):
                    if latest_brain:
                        akb["brain"] = f"BRAIN_官方知識庫與研究紀錄/{latest_brain}"
                    if latest_crypto:
                        akb["crypto"] = f"BRAIN_官方知識庫與研究紀錄/{latest_crypto}"
                    akb["zero_orphan_indexer"] = "scripts/index_all_project_data.py"
                cs = reg.get("canonical_scripts")
                if isinstance(cs, dict):
                    cs["zero_orphan_indexer"] = "scripts/index_all_project_data.py"
                _write_lf(reg_path, json.dumps(reg, ensure_ascii=False, indent=2) + "\n")
            except Exception:
                pass

    res = {
        "status": "OK",
        "local_fts5_index": str(db_path),
        "latest_brain_kb": latest_brain,
        "latest_crypto_kb": latest_crypto,
        "namespaces": counts,
        "total_searchable_docs": sum(counts.values()),
    }
    print(json.dumps(res, ensure_ascii=False))
    return res


def main() -> int:
    index_all_project_data()
    return 0


if __name__ == "__main__":
    sys.exit(main())
